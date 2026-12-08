use std::collections::HashSet;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use tokio::sync::mpsc;

use super::*;
use crate::pipeline::stage::{HostMap, StageCtx};
use crate::pipeline::sweep::ConnectFuture;
use crate::test_support::gauges::Gauge;

fn ms(n: u64) -> Duration {
    Duration::from_millis(n)
}

fn ip(last: u8) -> IpAddr {
    IpAddr::V4(Ipv4Addr::new(10, 0, 0, last))
}

// ---- reply matching --------------------------------------------------------------------------

fn reply(source: IpAddr, ident: u16, seq: u16) -> EchoReply {
    EchoReply {
        source,
        ident,
        seq,
        is_echo_reply: true,
    }
}

#[test]
fn a_reply_to_this_request_counts() {
    assert!(is_reply_to(ip(1), Some(7), 1, &reply(ip(1), 7, 1)));
}

#[test]
fn a_stray_reply_counts_as_none() {
    let want = |r: EchoReply| is_reply_to(ip(1), Some(7), 1, &r);
    assert!(!want(reply(ip(2), 7, 1)), "wrong source");
    assert!(!want(reply(ip(1), 7, 0)), "wrong sequence");
    assert!(!want(reply(ip(1), 8, 1)), "wrong identifier");
    // An ICMP error quoting the request is not an answer from the host.
    let mut error = reply(ip(1), 7, 1);
    error.is_echo_reply = false;
    assert!(!want(error), "not an echo reply");
}

#[test]
fn the_identifier_is_not_compared_where_the_kernel_owns_it() {
    assert!(is_reply_to(ip(1), None, 1, &reply(ip(1), 4242, 1)));
    assert!(!is_reply_to(ip(1), None, 1, &reply(ip(1), 4242, 2)));
    assert!(!is_reply_to(ip(1), None, 1, &reply(ip(2), 4242, 1)));
}

#[test]
fn addresses_are_compared_in_canonical_form() {
    let mapped = IpAddr::V6(Ipv4Addr::new(10, 0, 0, 1).to_ipv6_mapped());
    assert!(is_reply_to(ip(1), None, 0, &reply(mapped, 0, 0)));
    assert!(!is_reply_to(
        IpAddr::V6(Ipv6Addr::LOCALHOST),
        None,
        0,
        &reply(ip(1), 0, 0)
    ));
}

// ---- the token bucket ------------------------------------------------------------------------

#[tokio::test]
async fn a_bucket_allows_a_short_burst_then_makes_senders_wait() {
    // 100 a second, burst 5.
    let bucket = TokenBucket::new(100);
    let now = Instant::now();
    for n in 0..5 {
        assert_eq!(bucket.take_at(now), None, "token {n} of the burst");
    }
    let wait = bucket.take_at(now).expect("the sixth must wait");
    assert!(wait >= ms(9) && wait <= ms(11), "{wait:?}");
    // After the wait one token is there.
    assert_eq!(bucket.take_at(now + wait + ms(1)), None);
}

#[tokio::test]
async fn the_bucket_rate_holds_over_time() {
    // 500 a second, burst 25. Walk two seconds of simulated time, waiting whenever told to.
    let bucket = TokenBucket::new(500);
    let start = Instant::now();
    let mut now = start;
    let mut taken = 0u32;
    while now.duration_since(start) < Duration::from_secs(2) {
        match bucket.take_at(now) {
            None => taken += 1,
            Some(wait) => now += wait,
        }
    }
    // The burst plus two seconds at 500 a second, give or take a token at each edge.
    assert!((1023..=1027).contains(&taken), "took {taken}");
}

#[tokio::test]
async fn an_idle_bucket_never_stores_more_than_its_burst() {
    let bucket = TokenBucket::new(100);
    let later = Instant::now() + Duration::from_secs(60);
    let granted = (0..20).filter(|_| bucket.take_at(later).is_none()).count();
    assert_eq!(granted, 5);
}

#[tokio::test]
async fn a_rate_of_zero_is_treated_as_one() {
    let bucket = TokenBucket::new(0);
    assert_eq!(bucket.take_at(Instant::now()), None);
    let wait = bucket.take_at(Instant::now()).unwrap();
    assert!(wait <= Duration::from_secs(1));
}

#[tokio::test]
async fn acquire_waits_for_a_token() {
    let bucket = TokenBucket::new(10); // burst 1, one more every 100 ms
    let start = Instant::now();
    bucket.acquire().await;
    bucket.acquire().await;
    bucket.acquire().await;
    let waited = start.elapsed();
    // Two waits of 100 ms; the ceiling is loose because this runs on real time.
    assert!(waited >= ms(190) && waited <= ms(1500), "{waited:?}");
}

// ---- a scripted ICMP backend -----------------------------------------------------------------

type EchoScript = dyn Fn(IpAddr, u16) -> (Duration, EchoOutcome) + Send + Sync;

struct FakePing {
    script: Box<EchoScript>,
    calls: Mutex<Vec<(IpAddr, u16, Duration, Instant)>>,
    in_flight: Arc<Gauge>,
}

impl FakePing {
    fn new(
        script: impl Fn(IpAddr, u16) -> (Duration, EchoOutcome) + Send + Sync + 'static,
    ) -> Arc<Self> {
        Arc::new(Self {
            script: Box::new(script),
            calls: Mutex::new(Vec::new()),
            in_flight: Gauge::new(),
        })
    }

    fn calls(&self) -> Vec<(IpAddr, u16, Duration, Instant)> {
        self.calls
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl PingBackend for FakePing {
    fn echo(&self, target: IpAddr, seq: u16, timeout: Duration) -> EchoFuture<'_> {
        self.calls
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push((target, seq, timeout, Instant::now()));
        let (delay, outcome) = (self.script)(target, seq);
        Box::pin(async move {
            let _guard = self.in_flight.enter();
            tokio::time::sleep(delay).await;
            outcome
        })
    }
}

/// The time between the first and the second send in `calls`.
fn gap_between_echoes(calls: &[(IpAddr, u16, Duration, Instant)]) -> Duration {
    let (Some(first), Some(second)) = (calls.first(), calls.get(1)) else {
        panic!("two echoes were sent");
    };
    second.3.duration_since(first.3)
}

/// The gap between echoes in these tests. A scan uses [`ECHO_SPACING`]; tests run on real time.
const SPACING: Duration = Duration::from_millis(40);

fn fast_bucket() -> TokenBucket {
    TokenBucket::new(1_000_000)
}

// ---- the two echoes --------------------------------------------------------------------------

#[tokio::test]
async fn the_first_reply_ends_the_check() {
    let ping = FakePing::new(|_, _| (ms(5), EchoOutcome::Reply));
    let out = ping_host(ping.as_ref(), &fast_bucket(), ip(1), ms(800), SPACING).await;
    assert_eq!(out, EchoOutcome::Reply);
    assert_eq!(ping.calls().len(), 1, "the second echo was never sent");
}

#[tokio::test]
async fn the_second_echo_goes_after_the_spacing_and_can_answer_alone() {
    let ping = FakePing::new(|_, seq| {
        if seq == 0 {
            (ms(2000), EchoOutcome::Silent)
        } else {
            (ms(10), EchoOutcome::Reply)
        }
    });
    let start = Instant::now();
    let out = ping_host(ping.as_ref(), &fast_bucket(), ip(1), ms(800), SPACING).await;
    assert_eq!(out, EchoOutcome::Reply);
    let calls = ping.calls();
    assert_eq!(calls.len(), 2);
    assert!(gap_between_echoes(&calls) >= SPACING);
    // The first echo was still outstanding for two seconds; the host did not wait for it.
    assert!(start.elapsed() < ms(1500), "{:?}", start.elapsed());
    assert_eq!(
        calls.iter().map(|c| c.1).collect::<Vec<_>>(),
        [0, 1],
        "sequence numbers"
    );
}

#[tokio::test]
async fn two_silent_echoes_are_silence() {
    let ping = FakePing::new(|_, _| (ms(100), EchoOutcome::Silent));
    let start = Instant::now();
    let out = ping_host(ping.as_ref(), &fast_bucket(), ip(1), ms(800), SPACING).await;
    assert_eq!(out, EchoOutcome::Silent);
    assert!(
        start.elapsed() >= SPACING + ms(100),
        "{:?}",
        start.elapsed()
    );
}

#[tokio::test]
async fn an_unavailable_backend_ends_the_check_at_once() {
    let ping = FakePing::new(|_, _| (ms(1), EchoOutcome::Unavailable("no socket".into())));
    let out = ping_host(ping.as_ref(), &fast_bucket(), ip(1), ms(800), SPACING).await;
    assert_eq!(out, EchoOutcome::Unavailable("no socket".into()));
    assert_eq!(ping.calls().len(), 1);
}

#[tokio::test]
async fn an_echo_never_waits_less_than_200_ms() {
    let ping = FakePing::new(|_, _| (ms(1), EchoOutcome::Reply));
    let _ = ping_host(ping.as_ref(), &fast_bucket(), ip(1), ms(10), SPACING).await;
    assert_eq!(ping.calls().first().map(|c| c.2), Some(MIN_PING_TIMEOUT));
}

#[tokio::test]
async fn every_send_takes_a_token() {
    // 2 a second, burst 1: the first echo is free, the second waits for a token (500 ms), which is
    // later than its own spacing.
    let bucket = TokenBucket::new(2);
    let ping = FakePing::new(|_, _| (ms(100), EchoOutcome::Silent));
    let _ = ping_host(ping.as_ref(), &bucket, ip(1), ms(800), SPACING).await;
    let calls = ping.calls();
    assert_eq!(calls.len(), 2);
    let gap = gap_between_echoes(&calls);
    assert!(gap >= ms(480), "{gap:?}");
}

// ---- the stage -------------------------------------------------------------------------------

type ConnectScript = dyn Fn(IpAddr, u16) -> ConnectResult + Send + Sync;

struct Scripted {
    script: Box<ConnectScript>,
    calls: Mutex<Vec<(IpAddr, u16)>>,
    in_flight: Arc<Gauge>,
    delay: Duration,
}

impl Scripted {
    fn new(script: impl Fn(IpAddr, u16) -> ConnectResult + Send + Sync + 'static) -> Arc<Self> {
        Self::slow(Duration::ZERO, script)
    }

    fn slow(
        delay: Duration,
        script: impl Fn(IpAddr, u16) -> ConnectResult + Send + Sync + 'static,
    ) -> Arc<Self> {
        Arc::new(Self {
            script: Box::new(script),
            calls: Mutex::new(Vec::new()),
            in_flight: Gauge::new(),
            delay,
        })
    }

    fn calls(&self) -> Vec<(IpAddr, u16)> {
        self.calls
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl Connector for Scripted {
    fn connect(&self, addr: SocketAddr, _timeout: Duration) -> ConnectFuture<'_> {
        self.calls
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push((addr.ip(), addr.port()));
        let result = (self.script)(addr.ip(), addr.port());
        Box::pin(async move {
            let _guard = self.in_flight.enter();
            if !self.delay.is_zero() {
                tokio::time::sleep(self.delay).await;
            }
            result
        })
    }
}

fn open() -> ConnectResult {
    ConnectResult::Open { rtt: ms(1) }
}

fn refused() -> ConnectResult {
    ConnectResult::Refused { rtt: ms(1) }
}

struct Rig {
    input: mpsc::Sender<IpAddr>,
    output: mpsc::Receiver<HostRef>,
    events: mpsc::Receiver<ScanEvent>,
    stats: StageStatsHandle,
    cancel: CancelToken,
    ctx: StageCtx<IpAddr, HostRef>,
}

fn rig() -> Rig {
    let (input, in_rx) = mpsc::channel(256);
    let (out_tx, output) = mpsc::channel(256);
    let (ev_tx, events) = mpsc::channel(256);
    let cancel = CancelToken::new();
    let stats = StageStatsHandle::new();
    let ctx = StageCtx {
        input: in_rx,
        output: out_tx,
        stats: stats.clone(),
        hosts: Arc::new(HostMap::default()),
        cancel: cancel.clone(),
        events: EventSink::new(ev_tx, cancel.clone()),
    };
    Rig {
        input,
        output,
        events,
        stats,
        cancel,
        ctx,
    }
}

fn config(
    ping: Option<Arc<dyn PingBackend>>,
    connector: Arc<dyn Connector>,
    ports: &[u16],
) -> AliveConfig {
    AliveConfig {
        ports: ports.to_vec(),
        ping_timeout: ms(800),
        ping_concurrency: 128,
        ping_rate_per_sec: 1_000_000,
        echo_spacing: ms(10),
        rtt: Arc::new(RttTable::new(ms(1000), ms(1), ms(2000))),
        pool: Arc::new(Semaphore::new(64)),
        connector,
        ping,
    }
}

struct Outcome {
    alive: Vec<(IpAddr, AliveMethod)>,
    forwarded: Vec<IpAddr>,
    warnings: Vec<ScanWarning>,
    stats: crate::event::StageStats,
}

/// Runs the stage over `ips` to the end.
async fn run(ips: &[IpAddr], config: AliveConfig) -> Outcome {
    let mut r = rig();
    for ip in ips {
        r.input.send(*ip).await.unwrap();
    }
    drop(r.input);
    run_alive(r.ctx, config).await;
    let mut alive = Vec::new();
    let mut warnings = Vec::new();
    while let Ok(event) = r.events.try_recv() {
        match event {
            ScanEvent::HostAlive { host, method } => alive.push((host.ip, method)),
            ScanEvent::Warning(w) => warnings.push(w),
            other => panic!("unexpected event {other:?}"),
        }
    }
    let mut forwarded = Vec::new();
    while let Ok(host) = r.output.try_recv() {
        forwarded.push(host.ip);
    }
    Outcome {
        alive,
        forwarded,
        warnings,
        stats: r.stats.snapshot(),
    }
}

fn icmp_warnings(o: &Outcome) -> Vec<&str> {
    o.warnings
        .iter()
        .filter_map(|w| match w {
            ScanWarning::IcmpUnavailable { reason } => Some(reason.as_str()),
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn an_echo_reply_makes_a_host_alive_with_no_connection() {
    let ping: Arc<dyn PingBackend> = FakePing::new(|a, _| match a {
        a if a == ip(1) => (ms(2), EchoOutcome::Reply),
        _ => (ms(2), EchoOutcome::Silent),
    });
    let tcp = Scripted::new(|_, _| ConnectResult::TimedOut);
    let o = run(&[ip(1)], config(Some(ping), tcp.clone(), &[22, 80])).await;
    assert_eq!(o.alive, [(ip(1), AliveMethod::Icmp)]);
    assert_eq!(o.forwarded, [ip(1)]);
    assert!(tcp.calls().is_empty(), "a reply needs no TCP probe");
    assert_eq!((o.stats.items_in, o.stats.items_out), (1, 1));
    assert!(o.warnings.is_empty());
}

#[tokio::test]
async fn a_silent_host_is_tried_on_the_alive_ports_and_a_connect_counts() {
    let ping: Arc<dyn PingBackend> = FakePing::new(|_, _| (ms(2), EchoOutcome::Silent));
    let tcp = Scripted::new(|_, port| {
        if port == 443 {
            open()
        } else {
            ConnectResult::TimedOut
        }
    });
    let o = run(&[ip(1)], config(Some(ping), tcp, &[22, 80, 443, 445])).await;
    assert_eq!(o.alive, [(ip(1), AliveMethod::Tcp { port: 443 })]);
    assert_eq!(o.stats.items_out, 1);
}

#[tokio::test]
async fn a_refusal_counts_as_alive() {
    let ping: Arc<dyn PingBackend> = FakePing::new(|_, _| (ms(2), EchoOutcome::Silent));
    let tcp = Scripted::new(|_, _| refused());
    let o = run(&[ip(1)], config(Some(ping), tcp, &[22, 80])).await;
    assert_eq!(o.alive.len(), 1);
    assert!(matches!(
        o.alive.first(),
        Some((_, AliveMethod::Tcp { port: 22 | 80 }))
    ));
}

#[tokio::test]
async fn a_host_that_answers_nothing_is_dropped_and_counted() {
    let ping: Arc<dyn PingBackend> = FakePing::new(|_, _| (ms(2), EchoOutcome::Silent));
    let tcp = Scripted::new(|_, _| ConnectResult::TimedOut);
    let o = run(&[ip(1), ip(2)], config(Some(ping), tcp, &[22, 80, 443])).await;
    assert!(o.alive.is_empty() && o.forwarded.is_empty());
    assert_eq!(o.stats.items_in, 2);
    assert_eq!(o.stats.items_out, 0);
    assert_eq!(o.stats.timed_out, 6, "three ports on two hosts");
}

#[tokio::test]
async fn unreachable_failed_and_emfile_probes_are_errors_not_answers() {
    let ping: Arc<dyn PingBackend> = FakePing::new(|_, _| (ms(2), EchoOutcome::Silent));
    let tcp = Scripted::new(|_, port| match port {
        22 => ConnectResult::Unreachable,
        80 => ConnectResult::Failed,
        _ => ConnectResult::Emfile,
    });
    let o = run(&[ip(1)], config(Some(ping), tcp, &[22, 80, 443])).await;
    assert!(o.alive.is_empty());
    assert_eq!(o.stats.errors, 3);
    assert_eq!(o.stats.emfile, 1);
}

#[tokio::test]
async fn a_panicking_probe_is_an_internal_error() {
    // PR #18 review M5: the join error of a probe task is not just an ordinary error.
    let ping: Arc<dyn PingBackend> = FakePing::new(|_, _| (ms(2), EchoOutcome::Silent));
    let tcp = Scripted::new(|_, _| panic!("connector bug"));
    let o = run(&[ip(1)], config(Some(ping), tcp, &[22])).await;
    assert!(o.alive.is_empty());
    assert_eq!(o.stats.errors, 1);
    let internal = o.warnings.iter().filter(|w| {
        matches!(w, ScanWarning::EndpointError { stage: Capability::HostAlive, message, .. }
            if message == crate::event::INTERNAL_ERROR)
    });
    assert_eq!(internal.count(), 1, "{:?}", o.warnings);
}

#[tokio::test]
async fn a_panicking_host_task_is_an_internal_error() {
    struct PanicPing;
    impl PingBackend for PanicPing {
        fn echo(&self, _target: IpAddr, _seq: u16, _timeout: Duration) -> EchoFuture<'_> {
            panic!("ping backend bug")
        }
    }
    let ping: Arc<dyn PingBackend> = Arc::new(PanicPing);
    let tcp = Scripted::new(|_, _| open());
    let o = run(&[ip(1)], config(Some(ping), tcp, &[22])).await;
    assert!(o.alive.is_empty());
    assert!(
        o.warnings.iter().any(|w| matches!(
            w,
            ScanWarning::EndpointError { message, .. } if message == crate::event::INTERNAL_ERROR
        )),
        "{:?}",
        o.warnings
    );
}

#[tokio::test]
async fn an_unavailable_backend_warns_once_and_the_scan_goes_on_over_tcp() {
    let ping: Arc<dyn PingBackend> = FakePing::new(|_, _| {
        (
            ms(1),
            EchoOutcome::Unavailable("permission denied".to_owned()),
        )
    });
    let tcp = Scripted::new(|_, _| open());
    let hosts: Vec<IpAddr> = (1..=20).map(ip).collect();
    let o = run(&hosts, config(Some(ping), tcp, &[22])).await;
    assert_eq!(icmp_warnings(&o), ["permission denied"], "one warning");
    assert_eq!(o.alive.len(), 20);
    assert!(
        o.alive
            .iter()
            .all(|(_, m)| matches!(m, AliveMethod::Tcp { port: 22 }))
    );
}

#[tokio::test]
async fn each_address_family_is_disabled_and_reported_on_its_own() {
    // IPv6 has no ICMP socket here, IPv4 does.
    let ping: Arc<dyn PingBackend> = FakePing::new(|a, _| {
        if a.is_ipv6() {
            (ms(1), EchoOutcome::Unavailable("no v6".to_owned()))
        } else {
            (ms(1), EchoOutcome::Reply)
        }
    });
    let tcp = Scripted::new(|_, _| open());
    let v6: IpAddr = "fd00::5".parse().unwrap();
    let o = run(&[ip(1), v6], config(Some(ping), tcp, &[22])).await;
    assert_eq!(icmp_warnings(&o), ["no v6"]);
    let methods: Vec<_> = o.alive.iter().map(|(i, m)| (*i, m.clone())).collect();
    assert!(methods.contains(&(ip(1), AliveMethod::Icmp)));
    assert!(methods.contains(&(v6, AliveMethod::Tcp { port: 22 })));
}

#[tokio::test]
async fn a_build_without_icmp_says_so_once_and_runs_tcp_only() {
    let tcp = Scripted::new(|_, _| open());
    let o = run(&[ip(1), ip(2), ip(3)], config(None, tcp, &[22])).await;
    let reasons = icmp_warnings(&o);
    assert_eq!(reasons.len(), 1);
    assert!(reasons.first().is_some_and(|r| r.contains("ping")));
    assert_eq!(o.alive.len(), 3);
}

#[tokio::test]
async fn at_most_ping_concurrency_hosts_are_in_flight() {
    // Every echo takes 100 ms and finds nothing, so a host holds its slot for 110 ms, with two
    // echoes in flight at once for most of that.
    let ping = FakePing::new(|_, _| (ms(100), EchoOutcome::Silent));
    let tcp = Scripted::new(|_, _| ConnectResult::TimedOut);
    let mut cfg = config(Some(ping.clone()), tcp, &[22]);
    cfg.ping_concurrency = 3;
    let hosts: Vec<IpAddr> = (1..=12).map(ip).collect();
    let o = run(&hosts, cfg).await;
    assert_eq!(o.stats.items_in, 12);
    assert!(
        ping.in_flight.peak() <= 6,
        "3 hosts, 2 echoes each, saw {}",
        ping.in_flight.peak()
    );
    assert!(ping.in_flight.peak() >= 4, "the slots were used");
}

#[tokio::test]
async fn tcp_probes_share_the_connect_pool() {
    let tcp = Scripted::slow(ms(20), |_, _| ConnectResult::TimedOut);
    let mut cfg = config(None, tcp.clone(), &[22, 80, 443, 445]);
    cfg.pool = Arc::new(Semaphore::new(2));
    let hosts: Vec<IpAddr> = (1..=6).map(ip).collect();
    let o = run(&hosts, cfg).await;
    assert_eq!(o.stats.items_in, 6);
    assert_eq!(tcp.in_flight.peak(), 2, "never more probes than permits");
    assert_eq!(tcp.calls().len(), 24);
}

#[tokio::test]
async fn the_first_answer_abandons_the_other_probes() {
    // Port 22 answers at once; the rest would take a second.
    struct Mixed(Arc<Gauge>);
    impl Connector for Mixed {
        fn connect(&self, addr: SocketAddr, _t: Duration) -> ConnectFuture<'_> {
            let port = addr.port();
            Box::pin(async move {
                let _g = self.0.enter();
                if port == 22 {
                    open()
                } else {
                    tokio::time::sleep(Duration::from_secs(30)).await;
                    ConnectResult::TimedOut
                }
            })
        }
    }
    let gauge = Gauge::new();
    let connector: Arc<dyn Connector> = Arc::new(Mixed(Arc::clone(&gauge)));
    let start = Instant::now();
    let o = run(&[ip(1)], config(None, connector, &[22, 80, 443])).await;
    assert_eq!(o.alive, [(ip(1), AliveMethod::Tcp { port: 22 })]);
    assert!(
        start.elapsed() < Duration::from_secs(10),
        "did not wait for the slow ports: {:?}",
        start.elapsed()
    );
    assert_eq!(gauge.current(), 0, "the abandoned probes were dropped");
}

#[tokio::test]
async fn a_cancelled_scan_ends_the_stage_with_probes_outstanding() {
    let ping: Arc<dyn PingBackend> =
        FakePing::new(|_, _| (Duration::from_secs(3600), EchoOutcome::Silent));
    let tcp = Scripted::new(|_, _| ConnectResult::TimedOut);
    let r = rig();
    for n in 1..=5 {
        r.input.send(ip(n)).await.unwrap();
    }
    let cancel = r.cancel.clone();
    let stage = tokio::spawn(run_alive(r.ctx, config(Some(ping), tcp, &[22])));
    tokio::time::sleep(ms(100)).await;
    cancel.cancel();
    tokio::time::timeout(Duration::from_secs(5), stage)
        .await
        .expect("the stage ended after cancel")
        .unwrap();
    drop(r.input);
}

#[tokio::test]
async fn an_event_for_each_alive_host_precedes_its_forwarding() {
    let tcp = Scripted::new(|_, _| open());
    let hosts: Vec<IpAddr> = (1..=5).map(ip).collect();
    let o = run(&hosts, config(None, tcp, &[22])).await;
    let reported: HashSet<IpAddr> = o.alive.iter().map(|(i, _)| *i).collect();
    let forwarded: HashSet<IpAddr> = o.forwarded.iter().copied().collect();
    assert_eq!(reported, forwarded);
    assert_eq!(reported.len(), 5);
}

// ---- sources ---------------------------------------------------------------------------------

/// Never a RAW socket (Sec L2): neither source file names the raw socket type or opens one.
#[test]
fn the_icmp_sources_never_open_a_raw_socket() {
    let sources = [
        ("alive.rs", include_str!("../alive.rs")),
        #[cfg(feature = "ping")]
        ("alive/icmp.rs", include_str!("icmp.rs")),
    ];
    for (name, text) in sources {
        for forbidden in ["Type::RAW", "SOCK_RAW", "socket2::Type::RAW", "IPPROTO_RAW"] {
            assert!(!text.contains(forbidden), "{name} mentions {forbidden}");
        }
    }
}

#[cfg(feature = "ping")]
mod real {
    use super::*;
    use crate::pipeline::alive::icmp::SurgeBackend;

    /// Loopback answers an echo when ICMP datagram sockets are allowed, and the backend says so
    /// when they are not. Either is a pass; what must never happen is a hang or a raw socket.
    ///
    /// With `LLM_DISCOVERY_REQUIRE_ICMP=1` (the nightly workflow, after it enabled
    /// `ping_group_range`) only `Reply` passes, so a wrong identifier or sequence match in the
    /// reply path, which would show up as `Silent`, or a socket that cannot be opened, fails it.
    #[tokio::test]
    #[ignore = "needs ICMP datagram sockets (net.ipv4.ping_group_range)"]
    async fn loopback_answers_or_the_backend_is_unavailable() {
        let backend = SurgeBackend::new();
        let outcome = backend
            .echo(IpAddr::V4(Ipv4Addr::LOCALHOST), 0, Duration::from_secs(2))
            .await;
        if std::env::var_os("LLM_DISCOVERY_REQUIRE_ICMP").is_some_and(|v| v == "1") {
            assert!(matches!(outcome, EchoOutcome::Reply), "{outcome:?}");
        } else {
            assert!(
                matches!(outcome, EchoOutcome::Reply | EchoOutcome::Unavailable(_)),
                "{outcome:?}"
            );
        }
        println!("real ICMP loopback: {outcome:?}");
    }

    /// IPv6 has its own socket, which may be unavailable on its own.
    #[tokio::test]
    #[ignore = "needs ICMP datagram sockets (net.ipv6.ping_group_range)"]
    async fn the_ipv6_loopback_answers_or_that_family_is_unavailable() {
        let backend = SurgeBackend::new();
        let outcome = backend
            .echo(IpAddr::V6(Ipv6Addr::LOCALHOST), 0, Duration::from_secs(2))
            .await;
        assert!(
            matches!(
                outcome,
                EchoOutcome::Reply | EchoOutcome::Silent | EchoOutcome::Unavailable(_)
            ),
            "{outcome:?}"
        );
        println!("real ICMPv6 loopback: {outcome:?}");
    }
}
