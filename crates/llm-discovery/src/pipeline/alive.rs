//! T1 HostAlive (TRD 3.6.2, plan step 3.4).
//!
//! Each host is checked with ICMP first and, when it does not answer, with TCP.
//!
//! - **ICMP** goes through the [`PingBackend`] seam. The real backend (`alive/icmp.rs`, feature
//!   `ping`) opens an unprivileged DGRAM socket and never a RAW one; when it cannot, the stage emits
//!   one `IcmpUnavailable` warning and runs TCP-only. Tests plug in a fake.
//! - **Echoes.** Two per host, 250 ms apart, each waiting up to `ping_timeout`. The first reply
//!   ends the check. Sends are paced by a [`TokenBucket`] (`ping_rate_per_sec`), and at most
//!   `ping_concurrency` hosts are in flight.
//! - **TCP fallback.** A host with no echo reply gets a connect to every `alive_ports` entry, under
//!   the connect pool and the adaptive timeout. A connection **or a refusal** counts as alive,
//!   because either one is an answer from the host.
//!
//! Rule P4 holds throughout: the in-flight slot is taken before a host task exists, and a connect
//! permit before a probe task exists. Rule P1: no permit is held while an event is sent.

use std::future::Future;
use std::net::{IpAddr, SocketAddr};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use futures_util::future::{BoxFuture, Either, select};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use tokio::task::JoinSet;
use tokio::time::Instant;

use super::rtt::RttTable;
use super::stage::{
    EventSink, StageCtx, StageStatsHandle, internal_error_warning, report_join_error,
};
use super::sweep::{ConnectResult, Connector};
use crate::cancel::CancelToken;
use crate::capability::Capability;
use crate::event::{AliveMethod, ScanEvent, ScanWarning};
use crate::target::HostRef;

#[cfg(feature = "ping")]
pub(crate) mod icmp;
#[cfg(test)]
mod tests;

/// The gap between the two echoes of one host.
pub(crate) const ECHO_SPACING: Duration = Duration::from_millis(250);
/// The least a single echo may wait. The options validation enforces the same floor.
pub(crate) const MIN_PING_TIMEOUT: Duration = Duration::from_millis(200);

/// How one echo ended.
// Only the ICMP backend (feature `ping`) and the tests construct these; the stage matches on them
// in every build.
#[cfg_attr(
    not(any(feature = "ping", test)),
    allow(
        dead_code,
        reason = "constructed by the ICMP backend, which needs the `ping` feature"
    )
)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum EchoOutcome {
    /// A reply that matched the request (identifier, sequence and source).
    Reply,
    /// No matching reply in time, or only a stray one.
    Silent,
    /// ICMP cannot be used on this machine, for this address family. Not tried again.
    Unavailable(String),
}

/// The future returned by [`PingBackend::echo`].
pub(crate) type EchoFuture<'a> = Pin<Box<dyn Future<Output = EchoOutcome> + Send + 'a>>;

/// The ICMP seam. The real one is `icmp::SurgeBackend`; tests inject outcomes.
pub(crate) trait PingBackend: Send + Sync {
    /// Sends one echo request to `target` with sequence number `seq` and waits up to `timeout`.
    ///
    /// Only a reply from `target` itself, to this request, may give [`EchoOutcome::Reply`].
    fn echo(&self, target: IpAddr, seq: u16, timeout: Duration) -> EchoFuture<'_>;
}

/// An echo reply as the wire gave it, for [`is_reply_to`]. Only the ICMP backend uses it.
#[cfg(any(feature = "ping", test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct EchoReply {
    /// The address the packet came from.
    pub(crate) source: IpAddr,
    /// The identifier it carries.
    pub(crate) ident: u16,
    /// The sequence number it carries.
    pub(crate) seq: u16,
    /// True for an echo reply, false for anything else (an ICMP error quoting the request).
    pub(crate) is_echo_reply: bool,
}

/// Whether `reply` answers the request sent to `target` with `seq`.
///
/// `ident` is `None` where the kernel owns the identifier (Linux DGRAM ICMP sockets rewrite it), and
/// then it is not compared. A reply from any other address, with another sequence number, or that is
/// not an echo reply, is a stray and does not count.
#[cfg(any(feature = "ping", test))]
pub(crate) fn is_reply_to(target: IpAddr, ident: Option<u16>, seq: u16, reply: &EchoReply) -> bool {
    reply.is_echo_reply
        && reply.source.to_canonical() == target.to_canonical()
        && reply.seq == seq
        && ident.is_none_or(|want| want == reply.ident)
}

/// A token bucket: `rate` tokens a second, with a burst of about 50 ms worth.
#[derive(Debug)]
pub(crate) struct TokenBucket {
    rate: f64,
    capacity: f64,
    state: Mutex<(f64, Instant)>,
}

impl TokenBucket {
    /// A bucket that starts full.
    pub(crate) fn new(per_sec: u32) -> Self {
        let rate = f64::from(per_sec.max(1));
        let capacity = (rate / 20.0).max(1.0);
        Self {
            rate,
            capacity,
            state: Mutex::new((capacity, Instant::now())),
        }
    }

    /// Takes a token at `now`. `None` means it was taken; `Some(wait)` is how long until one is due.
    pub(crate) fn take_at(&self, now: Instant) -> Option<Duration> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let (tokens, at) = *state;
        let earned = now.saturating_duration_since(at).as_secs_f64() * self.rate;
        let tokens = (tokens + earned).min(self.capacity);
        let at = at.max(now);
        if tokens >= 1.0 {
            *state = (tokens - 1.0, at);
            None
        } else {
            *state = (tokens, at);
            Some(Duration::from_secs_f64((1.0 - tokens) / self.rate))
        }
    }

    /// Waits for a token.
    pub(crate) async fn acquire(&self) {
        while let Some(wait) = self.take_at(Instant::now()) {
            tokio::time::sleep(wait).await;
        }
    }
}

/// Sends the two echoes of one host and returns as soon as one answers.
///
/// The second echo goes `spacing` ([`ECHO_SPACING`] in a real scan) after the first, whether or not
/// the first has timed out. Each send takes a token from `bucket`. `Unavailable` from either echo
/// ends the check at once. No echo waits less than [`MIN_PING_TIMEOUT`].
pub(crate) async fn ping_host(
    backend: &dyn PingBackend,
    bucket: &TokenBucket,
    target: IpAddr,
    timeout: Duration,
    spacing: Duration,
) -> EchoOutcome {
    let timeout = timeout.max(MIN_PING_TIMEOUT);
    let first: BoxFuture<'_, EchoOutcome> = Box::pin(async move {
        bucket.acquire().await;
        backend.echo(target, 0, timeout).await
    });
    let second: BoxFuture<'_, EchoOutcome> = Box::pin(async move {
        tokio::time::sleep(spacing).await;
        bucket.acquire().await;
        backend.echo(target, 1, timeout).await
    });
    match select(first, second).await {
        Either::Left((EchoOutcome::Silent, rest)) | Either::Right((EchoOutcome::Silent, rest)) => {
            rest.await
        }
        Either::Left((done, _)) | Either::Right((done, _)) => done,
    }
}

/// What a scan gives T1 besides the stage channels.
pub(crate) struct AliveConfig {
    /// `alive_ports`: the TCP fallback ports.
    pub(crate) ports: Vec<u16>,
    /// `ping_timeout`.
    pub(crate) ping_timeout: Duration,
    /// `ping_concurrency`: hosts in flight.
    pub(crate) ping_concurrency: usize,
    /// `ping_rate_per_sec`.
    pub(crate) ping_rate_per_sec: u32,
    /// The gap between a host's two echoes: [`ECHO_SPACING`] in a scan, shorter in tests, which
    /// run on real time.
    pub(crate) echo_spacing: Duration,
    /// The adaptive timeout estimators, shared with the sweep.
    pub(crate) rtt: Arc<RttTable>,
    /// The connect pool, shared with the sweep.
    pub(crate) pool: Arc<Semaphore>,
    /// How connections are made.
    pub(crate) connector: Arc<dyn Connector>,
    /// The ICMP backend, or `None` when this build has none.
    pub(crate) ping: Option<Arc<dyn PingBackend>>,
}

/// State shared by the host tasks of one run.
struct AliveShared {
    config: AliveConfig,
    bucket: TokenBucket,
    stats: StageStatsHandle,
    cancel: CancelToken,
    events: EventSink,
    /// Set per address family (v4, v6) once the backend said it is unavailable.
    icmp_off: [AtomicBool; 2],
    /// Warnings waiting for a task that holds no permit (rule P1).
    pending: Mutex<Vec<ScanWarning>>,
}

fn family(ip: IpAddr) -> usize {
    usize::from(ip.to_canonical().is_ipv6())
}

impl AliveShared {
    fn new(ctx: &StageCtx<IpAddr, HostRef>, config: AliveConfig) -> Self {
        Self {
            bucket: TokenBucket::new(config.ping_rate_per_sec),
            config,
            stats: ctx.stats.clone(),
            cancel: ctx.cancel.clone(),
            events: ctx.events.clone(),
            icmp_off: [AtomicBool::new(false), AtomicBool::new(false)],
            pending: Mutex::new(Vec::new()),
        }
    }

    async fn flush_warnings(&self) {
        let warnings =
            std::mem::take(&mut *self.pending.lock().unwrap_or_else(PoisonError::into_inner));
        for warning in warnings {
            let _ = self.events.send(ScanEvent::Warning(warning)).await;
        }
    }

    /// Notes that ICMP cannot be used for `ip`'s family, queueing one warning per family.
    fn disable_icmp(&self, ip: IpAddr, reason: String) {
        let flag = self.icmp_off.get(family(ip));
        if flag.is_some_and(|f| !f.swap(true, Ordering::SeqCst)) {
            self.pending
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(ScanWarning::IcmpUnavailable { reason });
        }
    }

    fn icmp_usable(&self, ip: IpAddr) -> bool {
        self.config.ping.is_some()
            && self
                .icmp_off
                .get(family(ip))
                .is_some_and(|f| !f.load(Ordering::Acquire))
    }

    /// Takes a connect permit, or `None` when the scan is cancelled.
    async fn permit(&self) -> Option<OwnedSemaphorePermit> {
        tokio::select! {
            permit = Arc::clone(&self.config.pool).acquire_owned() => permit.ok(),
            () = self.cancel.cancelled() => None,
        }
    }

    /// Settles one finished TCP probe. `Some(port)` when the host answered.
    fn judge(
        &self,
        ip: IpAddr,
        done: Result<(u16, ConnectResult), tokio::task::JoinError>,
    ) -> Option<u16> {
        match done {
            Ok((port, ConnectResult::Open { rtt } | ConnectResult::Refused { rtt })) => {
                self.config.rtt.record(ip, rtt);
                Some(port)
            }
            Ok((_, ConnectResult::TimedOut)) => {
                self.stats.update(|s| s.timed_out += 1);
                None
            }
            Ok((_, ConnectResult::Emfile)) => {
                self.stats.update(|s| {
                    s.emfile += 1;
                    s.errors += 1;
                });
                None
            }
            Ok((_, ConnectResult::Unreachable | ConnectResult::Failed)) => {
                self.stats.update(|s| s.errors += 1);
                None
            }
            Err(error) => {
                self.stats.update(|s| s.errors += 1);
                if error.is_panic() {
                    tracing::error!(%ip, "a HostAlive probe panicked");
                    if let Some(warning) = internal_error_warning(Capability::HostAlive, Some(ip)) {
                        self.pending
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner)
                            .push(warning);
                    }
                }
                None
            }
        }
    }

    /// The TCP fallback: the first port that connects or refuses. The rest are abandoned.
    async fn tcp_alive(&self, ip: IpAddr) -> Option<u16> {
        let mut set: JoinSet<(u16, ConnectResult)> = JoinSet::new();
        for &port in &self.config.ports {
            // P4: the permit is held before the task exists.
            let permit = self.permit().await?;
            let connector = Arc::clone(&self.config.connector);
            let timeout = self.config.rtt.timeout(ip);
            set.spawn(async move {
                let _permit = permit;
                (
                    port,
                    connector.connect(SocketAddr::new(ip, port), timeout).await,
                )
            });
            while let Some(done) = set.try_join_next() {
                if let Some(port) = self.judge(ip, done) {
                    return Some(port);
                }
            }
        }
        loop {
            let done = tokio::select! {
                done = set.join_next() => done,
                () = self.cancel.cancelled() => return None,
            };
            match done {
                Some(done) => {
                    if let Some(port) = self.judge(ip, done) {
                        return Some(port);
                    }
                }
                None => return None,
            }
        }
    }

    /// How `ip` answered, or `None` when it did not.
    async fn check(&self, ip: IpAddr) -> Option<AliveMethod> {
        if let (true, Some(backend)) = (self.icmp_usable(ip), &self.config.ping) {
            let outcome = ping_host(
                backend.as_ref(),
                &self.bucket,
                ip,
                self.config.ping_timeout,
                self.config.echo_spacing,
            )
            .await;
            match outcome {
                EchoOutcome::Reply => return Some(AliveMethod::Icmp),
                EchoOutcome::Unavailable(reason) => self.disable_icmp(ip, reason),
                EchoOutcome::Silent => {}
            }
        }
        self.tcp_alive(ip)
            .await
            .map(|port| AliveMethod::Tcp { port })
    }
}

/// T1: checks which hosts answer, reports each as `HostAlive` and passes it on.
pub(crate) async fn run_alive(mut ctx: StageCtx<IpAddr, HostRef>, config: AliveConfig) {
    let flight = config.ping_concurrency.max(1);
    let shared = Arc::new(AliveShared::new(&ctx, config));
    if shared.config.ping.is_none() {
        let reason = "this build has no ICMP support (the `ping` feature is off)".to_owned();
        let _ = shared
            .events
            .send(ScanEvent::Warning(ScanWarning::IcmpUnavailable { reason }))
            .await;
    }
    let slots = Arc::new(Semaphore::new(flight));
    let mut tasks: JoinSet<()> = JoinSet::new();
    loop {
        let ip = tokio::select! {
            biased;
            () = ctx.cancel.cancelled() => break,
            next = ctx.input.recv() => match next {
                Some(ip) => ip,
                None => break,
            },
        };
        shared.stats.update(|s| s.items_in += 1);
        // P4: the in-flight slot is held before the task exists.
        let slot = tokio::select! {
            slot = Arc::clone(&slots).acquire_owned() => match slot {
                Ok(slot) => slot,
                Err(_) => break,
            },
            () = ctx.cancel.cancelled() => break,
        };
        let task_shared = Arc::clone(&shared);
        let output = ctx.output.clone();
        tasks.spawn(async move {
            let shared = task_shared;
            let method = tokio::select! {
                method = shared.check(ip) => method,
                () = shared.cancel.cancelled() => None,
            };
            // P1: the slot is released before anything is sent.
            drop(slot);
            shared.flush_warnings().await;
            let Some(method) = method else { return };
            let host = HostRef::from_ip(ip);
            shared.stats.update(|s| s.items_out += 1);
            let event = ScanEvent::HostAlive {
                host: host.clone(),
                method,
            };
            if !shared.events.send(event).await {
                return;
            }
            tokio::select! {
                _ = output.send(host) => {}
                () = shared.cancel.cancelled() => {}
            }
        });
        while let Some(done) = tasks.try_join_next() {
            settle_host_task(&shared, done).await;
        }
    }
    while let Some(done) = tasks.join_next().await {
        settle_host_task(&shared, done).await;
    }
}

/// Counts a host task that panicked as an internal error.
async fn settle_host_task(shared: &AliveShared, done: Result<(), tokio::task::JoinError>) {
    if let Err(error) = done {
        shared.stats.update(|s| s.errors += 1);
        report_join_error(&shared.events, Capability::HostAlive, None, &error).await;
    }
}
