//! T2 PortSweep (TRD 3.6.3).
//!
//! For each host every port of the plan is probed with a plain TCP connect. The permit is acquired
//! **before** the probe task is spawned (rule P4), so the number of probe tasks never exceeds the
//! number of permits, whatever the port plan or host count. Host drivers are bounded by their own
//! small pool, so the total is `permits + HOST_DRIVERS + a constant`.
//!
//! Connect outcomes:
//!
//! - success: `PortOpen{rtt_ms}`, and the socket is closed at once;
//! - refused: the port is closed, and the time is an RTT sample (a refusal is an answer);
//! - timeout: `timed_out += 1`;
//! - `EMFILE` / `ENFILE`: the probe pauses 50 to 200 ms and tries again, the pool shrinks by 10%
//!   (floor 16), `emfile` is counted and one `FdLimitClamped` warning is emitted;
//! - host or network unreachable (`EHOSTUNREACH`, `ENETUNREACH`): that port only is counted as
//!   filtered (in `errors`) and is not re-tested. The host's other ports are still probed, because a
//!   reject-style firewall (firewalld's default) answers one closed port with this error while
//!   another port of the same host is open (PR #18 review H1).
//!
//! A probe or host-driver task that panics is reported as an internal error (PR #18 review M5); the
//! sweep needs a runtime with the I/O and time drivers enabled (`enable_all`), or every connect
//! panics.
//!
//! Once a host is known to be alive (another port answered, or HostAlive confirmed it) each port
//! that timed out is re-tested once with the `max` timeout (`retested`, `recovered`). Sweeps never
//! retry anything else.
//!
//! Connecting goes through the [`Connector`] seam so tests can inject every outcome.

use std::future::Future;
use std::io;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use tokio::net::TcpStream;
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc};
use tokio::task::JoinSet;

use super::limits::shrink_pool;
use super::rtt::RttTable;
use super::stage::{EventSink, StageCtx, StageStatsHandle, report_join_error};
use crate::cancel::CancelToken;
use crate::capability::Capability;
use crate::event::{ScanEvent, ScanWarning};
use crate::http::fetch::emfile_backoff;
use crate::outcome::OpenPort;
use crate::target::HostRef;

#[cfg(test)]
mod tests;

/// How many hosts are swept at the same time. Each host driver is one task on top of the probes.
pub(crate) const HOST_DRIVERS: usize = 64;

/// How many times one probe waits out `EMFILE` before giving up on its port.
const MAX_EMFILE_PAUSES: u32 = 40;

/// The result of one connect attempt.
// `Emfile` is made from an errno value, which only unix has.
#[cfg_attr(
    not(any(unix, test)),
    allow(dead_code, reason = "Windows has no EMFILE to classify")
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ConnectResult {
    /// The port accepted the connection.
    Open { rtt: Duration },
    /// The host answered with a refusal.
    Refused { rtt: Duration },
    /// No answer within the timeout.
    TimedOut,
    /// Out of file descriptors (`EMFILE` or `ENFILE`).
    Emfile,
    /// `EHOSTUNREACH` or `ENETUNREACH`.
    Unreachable,
    /// Any other failure.
    Failed,
}

/// The future returned by [`Connector::connect`].
pub(crate) type ConnectFuture<'a> = Pin<Box<dyn Future<Output = ConnectResult> + Send + 'a>>;

/// The connect seam. The real one opens a TCP connection and drops it; tests inject outcomes.
pub(crate) trait Connector: Send + Sync {
    /// Connects to `addr`, giving up after `timeout`.
    fn connect(&self, addr: SocketAddr, timeout: Duration) -> ConnectFuture<'_>;
}

/// The real connector: a TCP connect that is closed immediately.
#[derive(Debug, Default)]
pub(crate) struct TcpConnector;

impl Connector for TcpConnector {
    fn connect(&self, addr: SocketAddr, timeout: Duration) -> ConnectFuture<'_> {
        Box::pin(async move {
            let started = Instant::now();
            match tokio::time::timeout(timeout, TcpStream::connect(addr)).await {
                Err(_) => ConnectResult::TimedOut,
                Ok(Ok(stream)) => {
                    drop(stream);
                    ConnectResult::Open {
                        rtt: started.elapsed(),
                    }
                }
                Ok(Err(e)) => classify_io(&e, started.elapsed()),
            }
        })
    }
}

/// Maps a connect error to an outcome.
pub(crate) fn classify_io(e: &io::Error, elapsed: Duration) -> ConnectResult {
    #[cfg(unix)]
    if matches!(e.raw_os_error(), Some(libc::EMFILE | libc::ENFILE)) {
        return ConnectResult::Emfile;
    }
    match e.kind() {
        io::ErrorKind::ConnectionRefused => ConnectResult::Refused { rtt: elapsed },
        io::ErrorKind::HostUnreachable | io::ErrorKind::NetworkUnreachable => {
            ConnectResult::Unreachable
        }
        io::ErrorKind::TimedOut => ConnectResult::TimedOut,
        _ => ConnectResult::Failed,
    }
}

/// What the driver passes to the sweep besides the stage channels.
pub(crate) struct SweepConfig {
    /// The port plan: the deduplicated union of the enabled providers' ports.
    pub(crate) ports: Vec<u16>,
    /// The adaptive timeout estimators.
    pub(crate) rtt: Arc<RttTable>,
    /// The connect pool.
    pub(crate) pool: Arc<Semaphore>,
    /// The pool's nominal size, kept in step with the permits that were forgotten.
    pub(crate) pool_size: Arc<AtomicUsize>,
    /// How connections are made.
    pub(crate) connector: Arc<dyn Connector>,
    /// True when HostAlive ran, so every host that arrives is already known to be alive.
    pub(crate) hosts_known_alive: bool,
    /// The connect concurrency that was asked for, for the `FdLimitClamped` warning.
    pub(crate) requested: usize,
    /// The soft file-descriptor limit, for the warning.
    pub(crate) soft_limit: u64,
    /// Descriptors open when the scan started, for the warning.
    pub(crate) open_fds: u64,
}

/// State shared by the host drivers and the probes of one sweep.
pub(crate) struct SweepShared {
    ports: Vec<u16>,
    rtt: Arc<RttTable>,
    pool: Arc<Semaphore>,
    pool_size: Arc<AtomicUsize>,
    connector: Arc<dyn Connector>,
    hosts_known_alive: bool,
    requested: usize,
    soft_limit: u64,
    open_fds: u64,
    stats: StageStatsHandle,
    cancel: CancelToken,
    events: EventSink,
    output: mpsc::Sender<OpenPort>,
    /// Set the first time `EMFILE` is seen; guards the one warning.
    clamp_noted: AtomicBool,
    /// The warning waiting to be sent by a task that holds no permit (rule P1).
    pending_warning: Mutex<Option<ScanWarning>>,
}

/// How the probe of one port ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Probe {
    Open(Duration),
    /// Refused: the host answered.
    Closed,
    TimedOut,
    /// Host or network unreachable: this port is filtered.
    Filtered,
    Failed,
    /// Cancelled.
    Stopped,
}

/// Whether a probe is the first pass or the single re-test.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Pass {
    First,
    Retest,
}

/// What one pass over a host's ports found.
#[derive(Debug, Default)]
struct Tally {
    /// Another port opened or refused, so the host is alive.
    alive: bool,
    /// Ports that did not answer in time.
    timed_out: Vec<u16>,
    /// The scan was cancelled or the output is gone.
    stop: bool,
}

impl SweepShared {
    /// Builds the shared state from the stage channels and the configuration.
    pub(crate) fn new<In>(ctx: &StageCtx<In, OpenPort>, config: SweepConfig) -> Self {
        Self {
            ports: config.ports,
            rtt: config.rtt,
            pool: config.pool,
            pool_size: config.pool_size,
            connector: config.connector,
            hosts_known_alive: config.hosts_known_alive,
            requested: config.requested,
            soft_limit: config.soft_limit,
            open_fds: config.open_fds,
            stats: ctx.stats.clone(),
            cancel: ctx.cancel.clone(),
            events: ctx.events.clone(),
            output: ctx.output.clone(),
            clamp_noted: AtomicBool::new(false),
            pending_warning: Mutex::new(None),
        }
    }

    /// Takes a connect permit, or `None` when the scan is cancelled.
    async fn acquire(&self) -> Option<OwnedSemaphorePermit> {
        tokio::select! {
            permit = Arc::clone(&self.pool).acquire_owned() => permit.ok(),
            () = self.cancel.cancelled() => None,
        }
    }

    /// Counts an `EMFILE`, shrinks the pool and queues the one warning.
    fn on_emfile(&self) {
        self.stats.update(|s| s.emfile += 1);
        let _ = shrink_pool(&self.pool, &self.pool_size);
        if !self.clamp_noted.swap(true, Ordering::SeqCst) {
            let warning = ScanWarning::FdLimitClamped {
                requested: self.requested,
                effective: self.pool_size.load(Ordering::Acquire),
                soft_limit: self.soft_limit,
                open_fds: self.open_fds,
            };
            *self
                .pending_warning
                .lock()
                .unwrap_or_else(PoisonError::into_inner) = Some(warning);
        }
    }

    /// Sends the queued warning, if any. Called only where no permit is held.
    async fn flush_warning(&self) {
        let pending = self
            .pending_warning
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        if let Some(warning) = pending {
            let _ = self.events.send(ScanEvent::Warning(warning)).await;
        }
    }

    /// Probes one port while holding `permit`. The permit is released when this returns.
    async fn probe(&self, _permit: OwnedSemaphorePermit, addr: SocketAddr, pass: Pass) -> Probe {
        let mut pauses = 0u32;
        loop {
            if self.cancel.is_cancelled() {
                return Probe::Stopped;
            }
            let timeout = match pass {
                Pass::First => self.rtt.timeout(addr.ip()),
                Pass::Retest => self.rtt.retest_timeout(),
            };
            let result = tokio::select! {
                r = self.connector.connect(addr, timeout) => r,
                () = self.cancel.cancelled() => return Probe::Stopped,
            };
            match result {
                ConnectResult::Open { rtt } => {
                    self.rtt.record(addr.ip(), rtt);
                    return Probe::Open(rtt);
                }
                ConnectResult::Refused { rtt } => {
                    self.rtt.record(addr.ip(), rtt);
                    return Probe::Closed;
                }
                ConnectResult::TimedOut => return Probe::TimedOut,
                ConnectResult::Unreachable => return Probe::Filtered,
                ConnectResult::Failed => return Probe::Failed,
                ConnectResult::Emfile => {
                    self.on_emfile();
                    pauses += 1;
                    if pauses > MAX_EMFILE_PAUSES {
                        return Probe::Failed;
                    }
                    // The permit is kept through the pause: it is not a second resource, and it
                    // keeps the task count bounded by the pool.
                    tokio::select! {
                        () = tokio::time::sleep(emfile_backoff()) => {}
                        () = self.cancel.cancelled() => return Probe::Stopped,
                    }
                }
            }
        }
    }

    /// Emits one open port. Returns `false` when the scan is cancelled or the output is gone.
    async fn emit_open(&self, host: &HostRef, port: u16, rtt: Duration) -> bool {
        let rtt_ms = u32::try_from(rtt.as_millis()).unwrap_or(u32::MAX);
        let open = OpenPort {
            host: host.clone(),
            port,
            rtt_ms,
        };
        self.stats.update(|s| s.items_out += 1);
        if !self
            .events
            .send(ScanEvent::PortOpen { open: open.clone() })
            .await
        {
            return false;
        }
        tokio::select! {
            sent = self.output.send(open) => sent.is_ok(),
            () = self.cancel.cancelled() => false,
        }
    }

    /// Probes `ports` on `host`, all at once, bounded by the pool.
    async fn run_pass(self: &Arc<Self>, host: &HostRef, ports: &[u16], pass: Pass) -> Tally {
        let mut tally = Tally::default();
        let mut set: JoinSet<(u16, Probe)> = JoinSet::new();
        for &port in ports {
            if tally.stop {
                break;
            }
            // P4: the permit is held before the task exists.
            let Some(permit) = self.acquire().await else {
                tally.stop = true;
                break;
            };
            match pass {
                Pass::First => self.stats.update(|s| s.items_in += 1),
                Pass::Retest => self.stats.update(|s| s.retested += 1),
            }
            let shared = Arc::clone(self);
            let addr = SocketAddr::new(host.ip, port);
            set.spawn(async move { (port, shared.probe(permit, addr, pass).await) });
            while let Some(done) = set.try_join_next() {
                self.settle(host, pass, done, &mut tally).await;
            }
        }
        while let Some(done) = set.join_next().await {
            self.settle(host, pass, done, &mut tally).await;
        }
        tally
    }

    /// Records one finished probe. No permit is held here (rule P1).
    async fn settle(
        &self,
        host: &HostRef,
        pass: Pass,
        done: Result<(u16, Probe), tokio::task::JoinError>,
        tally: &mut Tally,
    ) {
        self.flush_warning().await;
        let (port, probe) = match done {
            Ok(finished) => finished,
            Err(error) => {
                self.stats.update(|s| s.errors += 1);
                report_join_error(&self.events, Capability::PortSweep, Some(host.ip), &error).await;
                return;
            }
        };
        match probe {
            Probe::Open(rtt) => {
                tally.alive = true;
                if pass == Pass::Retest {
                    self.stats.update(|s| s.recovered += 1);
                }
                if !self.emit_open(host, port, rtt).await {
                    tally.stop = true;
                }
            }
            Probe::Closed => tally.alive = true,
            Probe::TimedOut => {
                if pass == Pass::First {
                    self.stats.update(|s| s.timed_out += 1);
                    tally.timed_out.push(port);
                }
            }
            // A filtered port says nothing about the host's other ports, so it is only counted.
            Probe::Filtered | Probe::Failed => self.stats.update(|s| s.errors += 1),
            Probe::Stopped => {}
        }
    }

    /// Sweeps one host: all ports concurrently, then one re-test of the ports that timed out when
    /// the host is known to be alive.
    pub(crate) async fn sweep_host(self: &Arc<Self>, host: &HostRef) {
        let first = self.run_pass(host, &self.ports, Pass::First).await;
        let alive = first.alive || self.hosts_known_alive;
        if first.stop || !alive || first.timed_out.is_empty() || self.cancel.is_cancelled() {
            return;
        }
        let _ = self.run_pass(host, &first.timed_out, Pass::Retest).await;
    }

    /// Sweeps a single port of `host` (a hint endpoint when Identify is off).
    pub(crate) async fn sweep_port(self: &Arc<Self>, host: &HostRef, port: u16) {
        let first = self.run_pass(host, &[port], Pass::First).await;
        if first.stop || first.timed_out.is_empty() || !self.hosts_known_alive {
            return;
        }
        let _ = self.run_pass(host, &first.timed_out, Pass::Retest).await;
    }
}

/// T2: sweeps the port plan on every host that arrives, then closes its output.
pub(crate) async fn run_sweep(mut ctx: StageCtx<HostRef, OpenPort>, config: SweepConfig) {
    let shared = Arc::new(SweepShared::new(&ctx, config));
    let slots = Arc::new(Semaphore::new(HOST_DRIVERS));
    let mut drivers: JoinSet<()> = JoinSet::new();
    loop {
        let host = tokio::select! {
            biased;
            () = ctx.cancel.cancelled() => break,
            next = ctx.input.recv() => match next {
                Some(host) => host,
                None => break,
            },
        };
        let slot = tokio::select! {
            slot = Arc::clone(&slots).acquire_owned() => match slot {
                Ok(slot) => slot,
                Err(_) => break,
            },
            () = ctx.cancel.cancelled() => break,
        };
        let task_shared = Arc::clone(&shared);
        drivers.spawn(async move {
            let _slot = slot;
            task_shared.sweep_host(&host).await;
        });
        while let Some(done) = drivers.try_join_next() {
            settle_driver(&shared, done).await;
        }
    }
    while let Some(done) = drivers.join_next().await {
        settle_driver(&shared, done).await;
    }
}

/// Counts a host driver that panicked as an internal error.
async fn settle_driver(shared: &SweepShared, done: Result<(), tokio::task::JoinError>) {
    if let Err(error) = done {
        shared.stats.update(|s| s.errors += 1);
        report_join_error(&shared.events, Capability::PortSweep, None, &error).await;
    }
}
