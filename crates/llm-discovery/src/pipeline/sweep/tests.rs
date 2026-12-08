use std::collections::HashMap;
use std::net::{IpAddr, Ipv4Addr};
use std::sync::Arc;
use std::sync::atomic::AtomicUsize;
use std::sync::{Mutex, PoisonError};

use tokio::net::TcpListener;
use tokio::sync::{Semaphore, mpsc};

use super::*;
use crate::event::StageStats;
use crate::pipeline::stage::HostMap;
use crate::test_support::gauges::Gauge;

const LOCAL: IpAddr = IpAddr::V4(Ipv4Addr::LOCALHOST);

fn ms(n: u64) -> Duration {
    Duration::from_millis(n)
}

fn host(last: u8) -> HostRef {
    HostRef::from_ip(IpAddr::V4(Ipv4Addr::new(10, 0, 0, last)))
}

type Script = dyn Fn(SocketAddr, Duration, usize) -> ConnectResult + Send + Sync;

/// A connector that answers from a script, records every call and can hold calls at a gate.
struct Scripted {
    script: Box<Script>,
    calls: Mutex<Vec<(SocketAddr, Duration)>>,
    in_flight: Arc<Gauge>,
    gate: Option<Arc<Semaphore>>,
}

impl Scripted {
    fn new(
        script: impl Fn(SocketAddr, Duration, usize) -> ConnectResult + Send + Sync + 'static,
    ) -> Arc<Self> {
        Arc::new(Self {
            script: Box::new(script),
            calls: Mutex::new(Vec::new()),
            in_flight: Gauge::new(),
            gate: None,
        })
    }

    fn gated(gate: &Arc<Semaphore>) -> Arc<Self> {
        Arc::new(Self {
            script: Box::new(|_, _, _| ConnectResult::Refused { rtt: ms(1) }),
            calls: Mutex::new(Vec::new()),
            in_flight: Gauge::new(),
            gate: Some(Arc::clone(gate)),
        })
    }

    fn calls(&self) -> Vec<(SocketAddr, Duration)> {
        self.calls
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    fn calls_to(&self, port: u16) -> Vec<Duration> {
        self.calls()
            .into_iter()
            .filter(|(a, _)| a.port() == port)
            .map(|(_, t)| t)
            .collect()
    }
}

impl Connector for Scripted {
    fn connect(&self, addr: SocketAddr, timeout: Duration) -> ConnectFuture<'_> {
        Box::pin(async move {
            let _guard = self.in_flight.enter();
            let index = {
                let mut calls = self.calls.lock().unwrap_or_else(PoisonError::into_inner);
                calls.push((addr, timeout));
                calls.len() - 1
            };
            if let Some(gate) = &self.gate {
                if let Ok(permit) = gate.acquire().await {
                    permit.forget();
                }
            }
            (self.script)(addr, timeout, index)
        })
    }
}

struct Rig {
    shared: Arc<SweepShared>,
    open_rx: mpsc::Receiver<OpenPort>,
    event_rx: mpsc::Receiver<ScanEvent>,
    input_tx: mpsc::Sender<HostRef>,
    ctx: Option<StageCtx<HostRef, OpenPort>>,
    stats: StageStatsHandle,
    cancel: CancelToken,
    pool: Arc<Semaphore>,
    pool_size: Arc<AtomicUsize>,
    rtt: Arc<RttTable>,
    config: Option<SweepConfig>,
}

fn rig(
    ports: &[u16],
    connector: Arc<dyn Connector>,
    permits: usize,
    hosts_known_alive: bool,
) -> Rig {
    let (input_tx, input_rx) = mpsc::channel(16);
    let (out_tx, open_rx) = mpsc::channel(4096);
    let (ev_tx, event_rx) = mpsc::channel(4096);
    let cancel = CancelToken::new();
    let stats = StageStatsHandle::new();
    let ctx = StageCtx {
        input: input_rx,
        output: out_tx,
        stats: stats.clone(),
        hosts: Arc::new(HostMap::default()),
        cancel: cancel.clone(),
        events: EventSink::new(ev_tx, cancel.clone()),
    };
    let pool = Arc::new(Semaphore::new(permits));
    let pool_size = Arc::new(AtomicUsize::new(permits));
    let rtt = Arc::new(RttTable::new(ms(1000), ms(1), ms(2000)));
    let make = || SweepConfig {
        ports: ports.to_vec(),
        rtt: Arc::clone(&rtt),
        pool: Arc::clone(&pool),
        pool_size: Arc::clone(&pool_size),
        connector: Arc::clone(&connector),
        hosts_known_alive,
        requested: permits,
        soft_limit: 1024,
        open_fds: 40,
    };
    let shared = Arc::new(SweepShared::new(&ctx, make()));
    let config = make();
    Rig {
        shared,
        open_rx,
        event_rx,
        input_tx,
        ctx: Some(ctx),
        stats,
        cancel,
        pool,
        pool_size,
        rtt,
        config: Some(config),
    }
}

impl Rig {
    fn stats(&self) -> StageStats {
        self.stats.snapshot()
    }

    /// Everything the sweep sent so far, as (port, host) pairs on the output channel.
    fn opens(&mut self) -> Vec<(IpAddr, u16)> {
        let mut out = Vec::new();
        while let Ok(open) = self.open_rx.try_recv() {
            out.push((open.host.ip, open.port));
        }
        out
    }

    fn events(&mut self) -> Vec<ScanEvent> {
        let mut out = Vec::new();
        while let Ok(event) = self.event_rx.try_recv() {
            out.push(event);
        }
        out
    }
}

fn open_ok() -> ConnectResult {
    ConnectResult::Open { rtt: ms(2) }
}

// ---- real sockets ----

#[tokio::test]
async fn open_and_refused_ports_on_real_loopback_listeners_are_classified() {
    let open = TcpListener::bind((LOCAL, 0)).await.expect("bind");
    let open_port = open.local_addr().expect("addr").port();
    // A port that was bound and then closed refuses connections.
    let closed_port = {
        let l = TcpListener::bind((LOCAL, 0)).await.expect("bind");
        l.local_addr().expect("addr").port()
    };
    let mut rig = rig(&[open_port, closed_port], Arc::new(TcpConnector), 8, false);
    let target = HostRef::from_ip(LOCAL);
    rig.shared.sweep_host(&target).await;

    assert_eq!(rig.opens(), vec![(LOCAL, open_port)]);
    let stats = rig.stats();
    assert_eq!(stats.items_in, 2);
    assert_eq!(stats.items_out, 1);
    assert_eq!(stats.errors, 0);
    // Windows takes about a second to refuse a loopback connect, so the closed port may time out
    // there instead (see the classifier table in the Gate 0 notes); elsewhere it is refused fast.
    #[cfg(not(windows))]
    assert_eq!(stats.timed_out, 0);
    let events = rig.events();
    assert!(
        matches!(events.as_slice(), [ScanEvent::PortOpen { open }] if open.port == open_port),
        "{events:?}"
    );
}

#[tokio::test]
async fn the_real_connector_reports_open_and_refused() {
    let l = TcpListener::bind((LOCAL, 0)).await.expect("bind");
    let open_addr = l.local_addr().expect("addr");
    assert!(matches!(
        TcpConnector.connect(open_addr, ms(1000)).await,
        ConnectResult::Open { .. }
    ));
    drop(l);
    let closed = TcpConnector.connect(open_addr, ms(1000)).await;
    // Windows may take longer than the timeout to refuse a loopback connect.
    if cfg!(windows) {
        assert!(
            matches!(
                closed,
                ConnectResult::Refused { .. } | ConnectResult::TimedOut
            ),
            "{closed:?}"
        );
    } else {
        assert!(
            matches!(closed, ConnectResult::Refused { .. }),
            "{closed:?}"
        );
    }
}

// ---- outcomes through the seam ----

#[tokio::test]
async fn a_refusal_is_an_rtt_sample_and_an_open_port_is_reported_with_its_rtt() {
    let connector = Scripted::new(|addr, _, _| {
        if addr.port() == 80 {
            ConnectResult::Open { rtt: ms(7) }
        } else {
            ConnectResult::Refused { rtt: ms(20) }
        }
    });
    let mut rig = rig(&[80, 81], connector, 4, false);
    let target = host(1);
    assert_eq!(rig.rtt.timeout(target.ip), ms(1000), "no samples yet");
    rig.shared.sweep_host(&target).await;
    // Two samples (7 ms and 20 ms) now drive this host's timeout, far below `initial`.
    assert!(rig.rtt.timeout(target.ip) < ms(200));
    let events = rig.events();
    let rtts: Vec<u32> = events
        .iter()
        .filter_map(|e| match e {
            ScanEvent::PortOpen { open } => Some(open.rtt_ms),
            _ => None,
        })
        .collect();
    assert_eq!(rtts, vec![7]);
}

#[tokio::test]
async fn timeouts_on_a_live_host_are_retested_once_at_the_max_timeout() {
    // Port 1 and 2 time out first. Port 3 answers, so the host is alive. On the re-test port 1
    // opens (recovered) and port 2 times out again.
    let connector = Scripted::new(|addr, timeout, _| match addr.port() {
        3 => ConnectResult::Refused { rtt: ms(1) },
        1 if timeout == ms(2000) => open_ok(),
        _ => ConnectResult::TimedOut,
    });
    let mut rig = rig(&[1, 2, 3], Arc::clone(&connector) as _, 4, false);
    rig.shared.sweep_host(&host(1)).await;

    let stats = rig.stats();
    assert_eq!(stats.items_in, 3);
    assert_eq!(stats.timed_out, 2);
    assert_eq!(stats.retested, 2);
    assert_eq!(stats.recovered, 1);
    assert_eq!(stats.items_out, 1);
    assert_eq!(rig.opens(), vec![(host(1).ip, 1)]);
    // One re-test each, at `max`; the first pass used the adaptive timeout.
    assert_eq!(connector.calls_to(1).len(), 2);
    assert_eq!(connector.calls_to(2).len(), 2);
    assert_eq!(connector.calls_to(2).last(), Some(&ms(2000)));
    assert_eq!(
        connector.calls_to(3).len(),
        1,
        "answered ports are not retested"
    );
}

#[tokio::test]
async fn a_host_that_never_answers_is_not_retested() {
    let connector = Scripted::new(|_, _, _| ConnectResult::TimedOut);
    let mut rig = rig(&[1, 2, 3], Arc::clone(&connector) as _, 4, false);
    rig.shared.sweep_host(&host(1)).await;
    let stats = rig.stats();
    assert_eq!(
        (stats.timed_out, stats.retested, stats.recovered),
        (3, 0, 0)
    );
    assert_eq!(connector.calls().len(), 3);
    assert!(rig.opens().is_empty());
}

#[tokio::test]
async fn a_host_confirmed_alive_by_host_alive_is_retested_even_if_no_port_answers() {
    let connector = Scripted::new(|_, timeout, _| {
        if timeout == ms(2000) {
            open_ok()
        } else {
            ConnectResult::TimedOut
        }
    });
    let mut rig = rig(&[1, 2], Arc::clone(&connector) as _, 4, true);
    rig.shared.sweep_host(&host(1)).await;
    let stats = rig.stats();
    assert_eq!(
        (stats.timed_out, stats.retested, stats.recovered),
        (2, 2, 2)
    );
    assert_eq!(rig.opens().len(), 2);
}

#[tokio::test]
async fn other_connect_errors_are_counted_and_not_retried() {
    let connector = Scripted::new(|addr, _, _| {
        if addr.port() == 1 {
            ConnectResult::Failed
        } else {
            open_ok()
        }
    });
    let rig = rig(&[1, 2], Arc::clone(&connector) as _, 4, false);
    rig.shared.sweep_host(&host(1)).await;
    let stats = rig.stats();
    assert_eq!((stats.errors, stats.retested, stats.items_out), (1, 0, 1));
    assert_eq!(connector.calls_to(1).len(), 1, "a sweep retries nothing");
}

#[tokio::test]
async fn an_unreachable_port_does_not_stop_an_open_port_on_the_same_host() {
    // PR #18 review H1. One permit makes the order deterministic: port 1 is reported unreachable
    // (a reject-style firewall) before ports 2 to 5 are launched. They must still be probed, and
    // the open ones found.
    let connector = Scripted::new(|addr, _, _| {
        if addr.port() == 1 {
            ConnectResult::Unreachable
        } else {
            open_ok()
        }
    });
    let mut rig = rig(&[1, 2, 3, 4, 5], Arc::clone(&connector) as _, 1, false);
    rig.shared.sweep_host(&host(1)).await;
    assert_eq!(connector.calls().len(), 5, "every port is probed");
    assert_eq!(rig.stats().errors, 1, "only the filtered port is counted");
    let ports: Vec<u16> = rig.opens().into_iter().map(|(_, p)| p).collect();
    assert_eq!(ports, vec![2, 3, 4, 5]);
}

#[tokio::test]
async fn an_unreachable_port_is_not_retested() {
    let connector = Scripted::new(|_, _, _| ConnectResult::Unreachable);
    let mut rig = rig(&[1, 2], Arc::clone(&connector) as _, 4, true);
    rig.shared.sweep_host(&host(1)).await;
    let stats = rig.stats();
    assert_eq!((stats.errors, stats.retested, stats.timed_out), (2, 0, 0));
    assert_eq!(connector.calls().len(), 2);
    assert!(rig.opens().is_empty());
}

fn is_internal_error(event: &ScanEvent) -> bool {
    matches!(
        event,
        ScanEvent::Warning(ScanWarning::EndpointError { message, .. })
            if message == crate::event::INTERNAL_ERROR
    )
}

#[tokio::test]
async fn a_panicking_probe_is_an_internal_error() {
    // PR #18 review M5: a panic in a probe task is reported, not counted as an ordinary error.
    let connector = Scripted::new(|_, _, _| panic!("connector bug"));
    let mut rig = rig(&[1], Arc::clone(&connector) as _, 1, false);
    rig.shared.sweep_host(&host(1)).await;
    let events = rig.events();
    assert!(events.iter().any(is_internal_error), "{events:?}");
}

#[tokio::test]
async fn a_panicking_host_driver_is_an_internal_error() {
    let connector = Scripted::new(|_, _, _| open_ok());
    let mut rig = rig(&[1], Arc::clone(&connector) as _, 1, false);
    let mut drivers: JoinSet<()> = JoinSet::new();
    drivers.spawn(async { panic!("driver bug") });
    while let Some(done) = drivers.join_next().await {
        settle_driver(&rig.shared, done).await;
    }
    assert_eq!(rig.stats().errors, 1);
    let events = rig.events();
    assert!(events.iter().any(is_internal_error), "{events:?}");
}

#[tokio::test]
async fn unreachable_on_one_host_leaves_the_next_host_alone() {
    let connector = Scripted::new(|addr, _, _| {
        if addr.ip() == host(1).ip {
            ConnectResult::Unreachable
        } else {
            open_ok()
        }
    });
    let mut rig = rig(&[1, 2, 3], Arc::clone(&connector) as _, 1, false);
    rig.shared.sweep_host(&host(1)).await;
    rig.shared.sweep_host(&host(2)).await;
    let opens = rig.opens();
    assert_eq!(opens.len(), 3);
    assert!(opens.iter().all(|(ip, _)| *ip == host(2).ip));
}

// ---- EMFILE ----

#[tokio::test]
async fn emfile_backs_off_shrinks_the_pool_and_warns_once() {
    // Each of ports 1 and 2 hits EMFILE on its first connect and then succeeds.
    let seen: Arc<Mutex<HashMap<u16, u32>>> = Arc::default();
    let table = Arc::clone(&seen);
    let connector = Scripted::new(move |addr, _, _| {
        let mut table = table.lock().unwrap_or_else(PoisonError::into_inner);
        let n = table.entry(addr.port()).or_insert(0);
        *n += 1;
        if *n == 1 {
            ConnectResult::Emfile
        } else {
            open_ok()
        }
    });
    let mut rig = rig(&[1, 2], Arc::clone(&connector) as _, 20, false);
    let started = Instant::now();
    rig.shared.sweep_host(&host(1)).await;
    assert!(started.elapsed() >= ms(50), "backed off before retrying");

    let stats = rig.stats();
    assert_eq!(stats.emfile, 2);
    assert_eq!(stats.items_out, 2, "both ports were retried and found open");
    assert_eq!(stats.errors, 0, "an EMFILE retry is not an error");
    assert_eq!(connector.calls().len(), 4);
    // 20 permits shrink by 10% = 2 on the first EMFILE (floor 16), and the second shrinks no
    // further than the floor allows.
    assert!(rig.pool_size.load(Ordering::SeqCst) < 20);
    assert!(rig.pool_size.load(Ordering::SeqCst) >= 16);
    let warnings: Vec<_> = rig
        .events()
        .into_iter()
        .filter_map(|e| match e {
            ScanEvent::Warning(w @ ScanWarning::FdLimitClamped { .. }) => Some(w),
            _ => None,
        })
        .collect();
    assert_eq!(
        warnings.len(),
        1,
        "FdLimitClamped is emitted once: {warnings:?}"
    );
    assert!(matches!(
        warnings.first(),
        Some(ScanWarning::FdLimitClamped {
            requested: 20,
            soft_limit: 1024,
            open_fds: 40,
            ..
        })
    ));
}

#[tokio::test]
async fn the_pool_never_shrinks_below_the_floor() {
    let connector = Scripted::new(|_, _, i| {
        if i < 6 {
            ConnectResult::Emfile
        } else {
            open_ok()
        }
    });
    let rig = rig(&[1], connector, 16, false);
    rig.shared.sweep_host(&host(1)).await;
    assert_eq!(rig.pool_size.load(Ordering::SeqCst), 16);
    assert_eq!(rig.stats().emfile, 6);
}

// ---- classification ----

#[test]
fn io_errors_map_to_outcomes() {
    use std::io::{Error, ErrorKind};
    let e = |kind| classify_io(&Error::from(kind), ms(5));
    assert_eq!(
        e(ErrorKind::ConnectionRefused),
        ConnectResult::Refused { rtt: ms(5) }
    );
    assert_eq!(e(ErrorKind::HostUnreachable), ConnectResult::Unreachable);
    assert_eq!(e(ErrorKind::NetworkUnreachable), ConnectResult::Unreachable);
    assert_eq!(e(ErrorKind::TimedOut), ConnectResult::TimedOut);
    assert_eq!(e(ErrorKind::PermissionDenied), ConnectResult::Failed);
    assert_eq!(e(ErrorKind::ConnectionReset), ConnectResult::Failed);
}

#[cfg(unix)]
#[test]
fn emfile_and_enfile_are_recognised_from_the_os_error() {
    use std::io::Error;
    for code in [libc::EMFILE, libc::ENFILE] {
        assert_eq!(
            classify_io(&Error::from_raw_os_error(code), ms(1)),
            ConnectResult::Emfile
        );
    }
    assert_eq!(
        classify_io(&Error::from_raw_os_error(libc::EHOSTUNREACH), ms(1)),
        ConnectResult::Unreachable
    );
    assert_eq!(
        classify_io(&Error::from_raw_os_error(libc::ENETUNREACH), ms(1)),
        ConnectResult::Unreachable
    );
}

// ---- boundedness and cancellation ----

#[tokio::test]
async fn tasks_never_exceed_permits_plus_a_constant() {
    const PERMITS: usize = 8;
    let gate = Arc::new(Semaphore::new(0));
    let connector = Scripted::gated(&gate);
    let ports: Vec<u16> = (1..=2000).collect();
    let mut rig = rig(&ports, Arc::clone(&connector) as _, PERMITS, false);
    let shared = Arc::clone(&rig.shared);
    let driver = tokio::spawn(async move { shared.sweep_host(&host(1)).await });

    // Wait until every permit is in use, then look at the runtime: the driver plus one task per
    // permit, however many ports are waiting.
    let deadline = Instant::now() + Duration::from_secs(5);
    while connector.in_flight.current() < PERMITS {
        assert!(Instant::now() < deadline, "probes never started");
        tokio::task::yield_now().await;
    }
    for _ in 0..20 {
        tokio::task::yield_now().await;
    }
    let alive = tokio::runtime::Handle::current()
        .metrics()
        .num_alive_tasks();
    assert!(
        alive <= PERMITS + 2,
        "{alive} tasks alive for {PERMITS} permits and 2000 ports"
    );
    assert_eq!(rig.pool.available_permits(), 0);

    gate.add_permits(10_000);
    driver.await.expect("driver");
    assert_eq!(connector.in_flight.peak(), PERMITS);
    assert_eq!(connector.calls().len(), 2000);
    assert_eq!(rig.stats().items_in, 2000);
    assert!(rig.opens().is_empty(), "every port refused");
    assert_eq!(
        rig.pool.available_permits(),
        PERMITS,
        "all permits came back"
    );
}

#[tokio::test]
async fn cancelling_stops_the_sweep_and_returns_every_permit() {
    let gate = Arc::new(Semaphore::new(0));
    let connector = Scripted::gated(&gate);
    let ports: Vec<u16> = (1..=500).collect();
    let rig = rig(&ports, Arc::clone(&connector) as _, 4, false);
    let shared = Arc::clone(&rig.shared);
    let driver = tokio::spawn(async move { shared.sweep_host(&host(1)).await });
    while connector.in_flight.current() < 4 {
        tokio::task::yield_now().await;
    }
    rig.cancel.cancel();
    tokio::time::timeout(Duration::from_secs(5), driver)
        .await
        .expect("the sweep stops promptly after cancel")
        .expect("driver");
    assert_eq!(rig.pool.available_permits(), 4);
    assert!(connector.calls().len() < 500, "the rest never connected");
}

// ---- the whole stage ----

#[tokio::test]
async fn run_sweep_sweeps_every_host_and_closes_its_output() {
    let connector = Scripted::new(|addr, _, _| {
        if addr.port() % 2 == 0 {
            open_ok()
        } else {
            ConnectResult::Refused { rtt: ms(1) }
        }
    });
    let mut rig = rig(&[1, 2, 3, 4], Arc::clone(&connector) as _, 8, true);
    let ctx = rig.ctx.take().expect("ctx");
    let config = rig.config.take().expect("config");
    for last in 1..=3u8 {
        rig.input_tx.send(host(last)).await.expect("send");
    }
    let (input_tx, stage) = (rig.input_tx.clone(), tokio::spawn(run_sweep(ctx, config)));
    drop(input_tx);
    // `rig` still holds a sender; dropping it closes the input.
    let Rig {
        mut open_rx,
        input_tx,
        shared,
        stats,
        ..
    } = rig;
    drop(input_tx);
    tokio::time::timeout(Duration::from_secs(5), stage)
        .await
        .expect("the stage ends when its input closes")
        .expect("stage");
    drop(shared);

    let mut opens = Vec::new();
    while let Some(open) = open_rx.recv().await {
        opens.push((open.host.ip, open.port));
    }
    opens.sort();
    let mut expected: Vec<(IpAddr, u16)> = (1..=3u8)
        .flat_map(|last| [2u16, 4].map(|port| (host(last).ip, port)))
        .collect();
    expected.sort();
    assert_eq!(opens, expected);
    assert_eq!(stats.snapshot().items_in, 12);
    assert_eq!(stats.snapshot().items_out, 6);
}

#[tokio::test]
async fn run_sweep_stops_on_cancel_while_waiting_for_hosts() {
    let connector = Scripted::new(|_, _, _| open_ok());
    let mut rig = rig(&[1], connector, 2, false);
    let ctx = rig.ctx.take().expect("ctx");
    let config = rig.config.take().expect("config");
    let stage = tokio::spawn(run_sweep(ctx, config));
    tokio::task::yield_now().await;
    rig.cancel.cancel();
    tokio::time::timeout(Duration::from_secs(5), stage)
        .await
        .expect("cancel ends an idle stage")
        .expect("stage");
}

// ---- EMFILE with a real, lowered descriptor limit ----

#[cfg(unix)]
mod emfile_process {
    use std::fs::File;

    use super::*;
    use crate::test_support::child::{assert_child_ok, in_child, run_child};

    #[test]
    fn a_lowered_descriptor_limit_is_survived_with_one_warning() {
        let outcome = run_child(
            "pipeline::sweep::tests::emfile_process::emfile_child",
            "sweep-emfile",
            &[],
        );
        assert_child_ok(&outcome, "sweep-emfile");
    }

    /// Runs only inside the child process. It lowers the soft limit, uses up every descriptor, and
    /// lets the sweep run into `EMFILE` for real. The descriptors are freed after a while, so the
    /// sweep must back off, retry and find the open port.
    #[tokio::test]
    async fn emfile_child() {
        if !in_child("sweep-emfile") {
            return;
        }
        let listener = TcpListener::bind((LOCAL, 0)).await.expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let open_now = crate::pipeline::limits::open_fd_count().expect("fd count");
        let (_, hard) = rlimit::Resource::NOFILE.get().expect("getrlimit");
        rlimit::Resource::NOFILE
            .set(open_now + 12, hard)
            .expect("setrlimit");

        let mut hoard = Vec::new();
        while let Ok(file) = File::open("/dev/null") {
            hoard.push(file);
        }
        assert!(!hoard.is_empty());
        let target = SocketAddr::new(LOCAL, port);
        assert_eq!(
            TcpConnector.connect(target, ms(1000)).await,
            ConnectResult::Emfile,
            "a connect with no descriptors left reports EMFILE"
        );

        let mut rig = rig(&[port], Arc::new(TcpConnector), 20, false);
        let hoard = Arc::new(Mutex::new(hoard));
        let release = Arc::clone(&hoard);
        tokio::spawn(async move {
            tokio::time::sleep(ms(400)).await;
            release
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clear();
        });
        rig.shared.sweep_host(&HostRef::from_ip(LOCAL)).await;

        assert_eq!(rig.opens(), vec![(LOCAL, port)]);
        assert!(rig.stats().emfile >= 1);
        let warnings = rig
            .events()
            .into_iter()
            .filter(|e| matches!(e, ScanEvent::Warning(ScanWarning::FdLimitClamped { .. })))
            .count();
        assert_eq!(warnings, 1);
        println!("CHILD_OK sweep-emfile");
    }
}
