//! Driver tests: the whole pipeline over a fake transport, a scripted connector and stand-ins for
//! the two stages (Hints, HostAlive) that land in plan step 3.4.

#![allow(clippy::indexing_slicing)]

use std::collections::HashSet;
use std::net::{IpAddr, SocketAddr};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use serde_json::json;
use tokio::sync::mpsc;

use super::*;
use crate::capability::Capabilities;
use crate::credentials::Credentials;
use crate::error::NoHostsReason;
use crate::event::{AliveMethod, ScanWarning};
use crate::http::client::{HttpTransport, TransportConfig};
use crate::http::tls::TrustMode;
use crate::http::transport::{
    BodyClass, FetchFuture, Origin, RequestSpec, Transport as TransportTrait,
};
use crate::model::AuthStatus;
use crate::options::HostOrder;
use crate::pipeline::limits::MemoryBudget;
use crate::pipeline::stage::EVENT_CHANNEL;
use crate::pipeline::sweep::{ConnectFuture, ConnectResult};
use crate::pipeline::test_rig::{HOST, Rig};
use crate::provider::ProviderId;
use crate::target::resolve::fake::FakeResolver;
use crate::test_support::fake_transport::{Canned, FakeTransport, RouteBuilder};
use crate::test_support::gauges::Gauge;
use crate::test_support::raw::{Behaviour, RawServer, http_response};

const OLLAMA: u16 = 11434;

fn ms(n: u64) -> Duration {
    Duration::from_millis(n)
}

fn ip(s: &str) -> IpAddr {
    s.parse().unwrap()
}

// ---- stand-ins -------------------------------------------------------------------------------

/// A transport that delegates to a fake after an optional delay, and counts requests in flight.
struct Slow {
    inner: Arc<FakeTransport>,
    delay: Duration,
    in_flight: Arc<Gauge>,
}

impl TransportTrait for Slow {
    fn fetch<'a>(
        &'a self,
        origin: &'a Origin,
        req: &'a RequestSpec,
        class: BodyClass,
        auth: Option<&'a crate::credentials::Credential>,
        timeout: Duration,
    ) -> FetchFuture<'a> {
        Box::pin(async move {
            let _guard = self.in_flight.enter();
            if !self.delay.is_zero() {
                tokio::time::sleep(self.delay).await;
            }
            self.inner.fetch(origin, req, class, auth, timeout).await
        })
    }
}

/// A connector with a fixed set of open ports that records every connect.
struct Scripted {
    open: HashSet<(IpAddr, u16)>,
    calls: Mutex<Vec<SocketAddr>>,
}

impl Connector for Scripted {
    fn connect(&self, addr: SocketAddr, _timeout: Duration) -> ConnectFuture<'_> {
        self.calls
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(addr);
        let open = self.open.contains(&(addr.ip(), addr.port()));
        Box::pin(async move {
            if open {
                ConnectResult::Open { rtt: ms(1) }
            } else {
                ConnectResult::Refused { rtt: ms(1) }
            }
        })
    }
}

/// The real T0 stage.
fn real_hints() -> HintsFn {
    Arc::new(|ctx| Box::pin(run_hints(ctx)))
}

/// T1 stand-in: every address answers on port 22.
fn fake_alive() -> AliveFn {
    Arc::new(|mut ctx, _config| {
        Box::pin(async move {
            while let Some(addr) = ctx.input.recv().await {
                ctx.stats.update(|s| s.items_in += 1);
                let host = HostRef::from_ip(addr);
                let event = ScanEvent::HostAlive {
                    host: host.clone(),
                    method: AliveMethod::Tcp { port: 22 },
                };
                if !ctx.events.send(event).await {
                    return;
                }
                ctx.stats.update(|s| s.items_out += 1);
                if ctx.output.send(host).await.is_err() {
                    return;
                }
            }
        })
    })
}

struct Harness {
    ft: Arc<FakeTransport>,
    connector: Arc<Scripted>,
    delay: Duration,
    in_flight: Arc<Gauge>,
}

impl Harness {
    /// An Ollama (with its enrichment routes) open at `HOST:OLLAMA`, and nothing else.
    fn new() -> Self {
        Self::with_tags(None)
    }

    /// Like [`Harness::new`], listing `tags` (an `/api/tags` body) instead of the one model.
    fn with_tags(tags: Option<serde_json::Value>) -> Self {
        Self::build(|rig| {
            if let Some(body) = tags {
                rig.json(OLLAMA, "/api/tags", body);
            }
        })
    }

    /// Like [`Harness::new`], with the transport panicking on a GET of `path`.
    fn panicking_on(path: &str) -> Self {
        Self::build(|rig| {
            rig.ft.route(
                RouteBuilder::get(HOST, OLLAMA, path)
                    .fail(crate::test_support::fake_transport::Failure::Panic),
            );
        })
    }

    /// Like [`Harness::new`], with the first `times` GETs of `/api/tags` given up on for want of
    /// memory budget, as a full budget does.
    fn memory_pressure_on_tags(times: u32) -> Self {
        Self::build(|rig| {
            rig.ft.route(
                RouteBuilder::get(HOST, OLLAMA, "/api/tags")
                    .fail_first(
                        times,
                        crate::test_support::fake_transport::Failure::BudgetExhausted,
                    )
                    .respond(Canned::json(
                        200,
                        json!({"models": [{"name": "llama3.2:latest"}]}),
                    )),
            );
        })
    }

    fn build(overrides: impl FnOnce(&Rig)) -> Self {
        let rig = Rig::new();
        // Earlier routes win, so the overrides go in first.
        overrides(&rig);
        rig.ollama(OLLAMA);
        rig.json(OLLAMA, "/api/ps", json!({"models": []}));
        rig.ft.route(
            RouteBuilder::post(HOST, OLLAMA, "/api/show").respond(Canned::json(
                200,
                json!({"model_info": {"llama.context_length": 8192}, "capabilities": ["completion"]}),
            )),
        );
        Self {
            ft: Arc::new(rig.ft),
            connector: Arc::new(Scripted {
                open: HashSet::from([(ip(HOST), OLLAMA)]),
                calls: Mutex::new(Vec::new()),
            }),
            delay: Duration::ZERO,
            in_flight: Gauge::new(),
        }
    }

    fn backends(&self) -> Backends {
        let connector: Arc<dyn Connector> = self.connector.clone();
        Backends {
            transport: Arc::new(Slow {
                inner: Arc::clone(&self.ft),
                delay: self.delay,
                in_flight: Arc::clone(&self.in_flight),
            }),
            connector,
            hints: real_hints(),
            alive: fake_alive(),
            ping: None,
            hint_lane_delay: Duration::ZERO,
        }
    }

    fn connects(&self) -> usize {
        self.connector
            .calls
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
    }
}

fn options(caps: Capabilities) -> ScanOptions {
    let mut o = ScanOptions::standard();
    o.capabilities = caps;
    o.limits.host_order = HostOrder::Sequential;
    o
}

struct Run {
    events: Vec<ScanEvent>,
    summary: ScanSummary,
    error: Option<ScanError>,
}

async fn run_with(
    h: &Harness,
    options: ScanOptions,
    targets: &str,
    cancel: CancelToken,
    resolver: &FakeResolver,
) -> Run {
    let (tx, mut rx) = mpsc::channel(EVENT_CHANNEL);
    let state = Arc::new(SummaryState::default());
    let input = ScanInput {
        providers: Providers::builtin(),
        options,
        targets: Targets::parse(targets).unwrap(),
    };
    let collect = async {
        let mut events = Vec::new();
        while let Some(event) = rx.recv().await {
            events.push(event);
        }
        events
    };
    let scan = run_scan(
        input,
        h.backends(),
        resolver,
        tx,
        cancel,
        Arc::clone(&state),
    );
    let (events, ()) = tokio::time::timeout(Duration::from_secs(30), async {
        let (_, events) = tokio::join!(scan, collect);
        (events, ())
    })
    .await
    .expect("the scan finished");
    Run {
        events,
        summary: state.take_summary().expect("a summary was recorded"),
        error: state.take_error(),
    }
}

async fn run(h: &Harness, options: ScanOptions, targets: &str) -> Run {
    run_with(
        h,
        options,
        targets,
        CancelToken::new(),
        &FakeResolver::with(&[]),
    )
    .await
}

fn kind(e: &ScanEvent) -> &'static str {
    match e {
        ScanEvent::Started { .. } => "started",
        ScanEvent::HintFound { .. } => "hint",
        ScanEvent::HostAlive { .. } => "alive",
        ScanEvent::PortOpen { .. } => "port_open",
        ScanEvent::ProviderIdentified { .. } => "identified",
        ScanEvent::EndpointAliased { .. } => "aliased",
        ScanEvent::ModelFound { .. } => "found",
        ScanEvent::ModelEnriched { .. } => "enriched",
        ScanEvent::Progress(_) => "progress",
        ScanEvent::StageComplete { .. } => "stage_complete",
        ScanEvent::Warning(_) => "warning",
        ScanEvent::Finished(_) => "finished",
    }
}

fn kinds(run: &Run) -> Vec<&'static str> {
    run.events.iter().map(kind).collect()
}

fn count_of(run: &Run, k: &str) -> usize {
    kinds(run).iter().filter(|x| **x == k).count()
}

fn completed(run: &Run) -> Vec<Capability> {
    run.events
        .iter()
        .filter_map(|e| match e {
            ScanEvent::StageComplete { stage, .. } => Some(*stage),
            _ => None,
        })
        .collect()
}

fn hint(origin: &str) -> Hint {
    Hint::new(Url::parse(origin).unwrap()).unwrap()
}

// ---- a whole scan ----------------------------------------------------------------------------

#[tokio::test]
async fn a_panicking_endpoint_task_is_reported_not_swallowed() {
    // The transport panics while Identify fetches the model list. The scan still finishes, and
    // says so: one internal-error warning for the endpoint, counted in the summary.
    let h = Harness::panicking_on("/api/tags");
    let r = run(&h, options(Capabilities::STANDARD), HOST).await;
    let internal: Vec<&ScanWarning> = r
        .events
        .iter()
        .filter_map(|e| match e {
            ScanEvent::Warning(w) => Some(w),
            _ => None,
        })
        .filter(|w| matches!(w, ScanWarning::EndpointError { message, .. } if message == "internal error"))
        .collect();
    assert_eq!(internal.len(), 1, "{:?}", kinds(&r));
    assert!(matches!(
        internal[0],
        ScanWarning::EndpointError { stage: Capability::Identify, url, .. } if url.port() == Some(OLLAMA)
    ));
    assert_eq!(r.summary.internal_errors, 1);
    assert!(r.summary.warnings >= 1);
}

#[tokio::test]
async fn a_panicking_stage_task_is_reported_by_the_driver_not_swallowed() {
    // A whole stage task panics, not an endpoint task inside one. The driver's join loop reports it
    // against the last stage that is on, with the internal URL, and the summary counts it.
    let h = Harness::new();
    let (tx, mut rx) = mpsc::channel(EVENT_CHANNEL);
    let state = Arc::new(SummaryState::default());
    let input = ScanInput {
        providers: Providers::builtin(),
        options: options(Capabilities::NONE.with(Capability::HostAlive)),
        targets: Targets::parse(HOST).unwrap(),
    };
    let mut backends = h.backends();
    backends.alive = Arc::new(|_ctx, _config| Box::pin(async { panic!("a stage bug") }));
    let resolver = FakeResolver::with(&[]);
    let collect = async {
        let mut events = Vec::new();
        while let Some(e) = rx.recv().await {
            events.push(e);
        }
        events
    };
    let scan = run_scan(
        input,
        backends,
        &resolver,
        tx,
        CancelToken::new(),
        Arc::clone(&state),
    );
    let (_, events) = tokio::time::timeout(Duration::from_secs(30), async {
        tokio::join!(scan, collect)
    })
    .await
    .expect("the scan finishes");
    let reported = events.iter().any(|e| {
        matches!(
            e,
            ScanEvent::Warning(ScanWarning::EndpointError { url, stage: Capability::HostAlive, message })
                if url.scheme() == "llm-discovery-internal" && message == "internal error"
        )
    });
    assert!(
        reported,
        "{:?}",
        events.iter().map(kind).collect::<Vec<_>>()
    );
    assert_eq!(state.take_summary().unwrap().internal_errors, 1);
}

fn memory_warnings(r: &Run) -> usize {
    r.events
        .iter()
        .filter(|e| matches!(e, ScanEvent::Warning(w) if w.kind() == "memory_budget_exhausted"))
        .count()
}

fn tag_requests(h: &Harness) -> usize {
    h.ft.requests()
        .iter()
        .filter(|r| r.path == "/api/tags")
        .count()
}

fn identify_budget_exhausted(r: &Run) -> Option<u64> {
    r.events.iter().find_map(|e| match e {
        ScanEvent::StageComplete {
            stage: Capability::Identify,
            stats,
            ..
        } => Some(stats.budget_exhausted),
        _ => None,
    })
}

#[tokio::test]
async fn an_endpoint_that_hit_memory_pressure_is_retried_once_and_found() {
    // PR #18 review M4: the model list was given up on for want of memory budget. The endpoint is
    // tried once more when the stage has drained, and then it has its model and no warning.
    let h = Harness::memory_pressure_on_tags(1);
    let r = run(&h, options(Capabilities::STANDARD), HOST).await;
    assert_eq!(memory_warnings(&r), 0, "{:?}", kinds(&r));
    assert_eq!(count_of(&r, "identified"), 1, "{:?}", kinds(&r));
    assert_eq!(count_of(&r, "found"), 1, "the model arrived with the retry");
    assert_eq!(r.summary.models, 1);
    assert_eq!(tag_requests(&h), 2, "one failed ask and one retry");
    assert_eq!(
        identify_budget_exhausted(&r),
        Some(0),
        "an endpoint the retry rescued is not counted as exhausted"
    );
}

#[tokio::test]
async fn an_endpoint_that_hits_memory_pressure_twice_warns_once_and_is_not_retried_again() {
    let h = Harness::memory_pressure_on_tags(10);
    let r = run(&h, options(Capabilities::STANDARD), HOST).await;
    assert_eq!(memory_warnings(&r), 1, "{:?}", kinds(&r));
    assert_eq!(
        count_of(&r, "identified"),
        1,
        "still reported, without models"
    );
    assert_eq!(count_of(&r, "found"), 0);
    assert_eq!(
        tag_requests(&h),
        2,
        "the first attempt and exactly one retry"
    );
    assert_eq!(identify_budget_exhausted(&r), Some(1));
}

#[tokio::test]
async fn a_scan_without_a_panic_reports_no_internal_errors() {
    let h = Harness::new();
    let r = run(&h, options(Capabilities::STANDARD), HOST).await;
    assert_eq!(r.summary.internal_errors, 0);
    let json = serde_json::to_value(&r.summary).unwrap();
    assert!(json.get("internal_errors").is_none(), "absent when zero");
}
#[tokio::test]
async fn a_standard_scan_runs_the_stages_and_reports_in_contract_order() {
    let h = Harness::new();
    let r = run(&h, options(Capabilities::STANDARD), HOST).await;

    assert!(r.error.is_none());
    let k = kinds(&r);
    assert_eq!(k.first(), Some(&"started"));
    let pos = |name: &str| k.iter().position(|x| *x == name).unwrap();
    assert!(pos("port_open") < pos("identified"));
    assert!(pos("identified") < pos("found"));
    assert!(pos("found") < pos("enriched"));
    assert_eq!(
        completed(&r),
        [
            Capability::PortSweep,
            Capability::Identify,
            Capability::Enrich
        ]
    );

    let s = &r.summary;
    assert_eq!((s.hosts, s.ports_open, s.endpoints, s.models), (1, 1, 1, 1));
    assert_eq!(s.hosts_alive, None);
    assert!(s.ports_probed >= 11, "every port of the plan was probed");
    assert!(!s.cancelled && !s.deadline_exceeded && s.error.is_none());
    match &r.events[0] {
        ScanEvent::Started {
            scan_id,
            hosts,
            ports,
            capabilities,
            permits,
            targets,
        } => {
            assert_eq!(scan_id, &s.scan_id);
            assert_eq!(scan_id.len(), 16);
            assert_eq!(*hosts, 1);
            assert!(ports.contains(&OLLAMA));
            assert_eq!(*capabilities, Capabilities::STANDARD);
            assert_eq!(
                (permits.connect, permits.http),
                (s.permits.connect, s.permits.http)
            );
            assert_eq!(targets, &[HOST.to_owned()]);
        }
        other => panic!("{other:?}"),
    }
}

#[tokio::test]
async fn stage_complete_comes_after_that_stages_last_item() {
    let h = Harness::new();
    let r = run(&h, options(Capabilities::STANDARD), HOST).await;
    let after = |stage: Capability, banned: &[&str]| {
        let at = r
            .events
            .iter()
            .position(|e| matches!(e, ScanEvent::StageComplete { stage: s, .. } if *s == stage))
            .unwrap();
        for e in &r.events[at + 1..] {
            assert!(
                !banned.contains(&kind(e)),
                "{} after StageComplete({stage:?})",
                kind(e)
            );
        }
    };
    after(Capability::PortSweep, &["port_open"]);
    after(Capability::Identify, &["identified", "found"]);
    after(Capability::Enrich, &["enriched"]);
}

#[tokio::test]
async fn a_failure_before_started_stores_the_typed_error_and_emits_nothing() {
    let h = Harness::new();
    let r = run(&h, options(Capabilities::STANDARD), "8.8.8.8").await;
    assert!(r.events.is_empty(), "no Started and no other event");
    assert_eq!(r.error.as_ref().map(ScanError::code), Some("out_of_scope"));
    let failure = r.summary.error.expect("the summary carries the error");
    assert_eq!(failure.code, "out_of_scope");
    assert_eq!((r.summary.hosts, r.summary.endpoints), (0, 0));
    assert_eq!(h.connects(), 0);
    assert!(h.ft.requests().is_empty());

    let r = run_with(
        &h,
        options(Capabilities::STANDARD),
        "nowhere.invalid",
        CancelToken::new(),
        &FakeResolver::with(&[("nowhere.invalid", Err("no such host"))]),
    )
    .await;
    assert!(r.events.is_empty());
    assert!(matches!(
        r.error,
        Some(ScanError::NoHosts {
            reason: NoHostsReason::AllDnsFailed { .. }
        })
    ));
}

#[tokio::test]
async fn resolution_warnings_follow_started_immediately() {
    let h = Harness::new();
    let r = run_with(
        &h,
        options(Capabilities::STANDARD),
        &format!("{HOST}, gone.example"),
        CancelToken::new(),
        &FakeResolver::with(&[("gone.example", Err("no such host"))]),
    )
    .await;
    assert_eq!(&kinds(&r)[..2], ["started", "warning"]);
    assert!(matches!(
        &r.events[1],
        ScanEvent::Warning(ScanWarning::DnsFailed { name, .. }) if name == "gone.example"
    ));
    assert_eq!(r.summary.warnings, 1);
}

// ---- capability sets -------------------------------------------------------------------------

fn valid_sets() -> Vec<Capabilities> {
    let all = [
        Capability::Hints,
        Capability::HostAlive,
        Capability::PortSweep,
        Capability::Identify,
        Capability::Enrich,
    ];
    (1u8..32)
        .map(|mask| {
            all.iter()
                .enumerate()
                .filter(|(i, _)| mask & (1 << i) != 0)
                .map(|(_, c)| *c)
                .collect::<Capabilities>()
        })
        .filter(|c| c.validate().is_ok())
        .collect()
}

#[tokio::test]
async fn every_valid_capability_set_opens_only_what_it_authorises() {
    let sets = valid_sets();
    assert_eq!(sets.len(), 23, "the 23 valid sets");
    for caps in sets {
        let w = wiring(caps);
        let h = Harness::new();
        let mut o = options(caps);
        // A hint at the same endpoint the targets cover, and one outside them.
        o.hints = vec![hint(&format!("http://{HOST}:{OLLAMA}"))];
        let r = run(&h, o, HOST).await;
        let label = format!("{caps:?}");

        // Connections: only a sweep (or the hint lane into a sweep) opens sockets.
        assert_eq!(h.connects() > 0, w.sweep, "connects for {label}");
        // HTTP: only Identify sends requests.
        assert_eq!(
            !h.ft.requests().is_empty(),
            w.identify,
            "requests for {label}"
        );
        // Events: each kind exists exactly when the stage that produces it runs.
        assert_eq!(count_of(&r, "hint") > 0, w.hints, "hint events for {label}");
        assert_eq!(
            count_of(&r, "alive") > 0,
            w.alive,
            "alive events for {label}"
        );
        assert_eq!(
            count_of(&r, "port_open") > 0,
            w.sweep,
            "port_open for {label}"
        );
        assert_eq!(
            count_of(&r, "identified") > 0,
            w.identify,
            "identified for {label}"
        );
        assert_eq!(
            count_of(&r, "enriched") > 0,
            w.enrich,
            "enriched for {label}"
        );
        assert_eq!(completed(&r), w.stages(), "StageComplete for {label}");
        assert_eq!(count_of(&r, "started"), 1, "{label}");
        assert_eq!(kinds(&r).first(), Some(&"started"), "{label}");

        // Rule 1: HintFound comes before any network event.
        if w.hints {
            let k = kinds(&r);
            let last_hint = k.iter().rposition(|x| *x == "hint").unwrap();
            for network in ["alive", "port_open", "identified"] {
                if let Some(at) = k.iter().position(|x| *x == network) {
                    assert!(last_hint < at, "{network} before HintFound for {label}");
                }
            }
        } else {
            // Hints supplied while the stage is off are ignored, with a warning.
            assert!(
                r.events.iter().any(|e| matches!(
                    e,
                    ScanEvent::Warning(ScanWarning::HintsIgnored { count: 1 })
                )),
                "HintsIgnored for {label}"
            );
        }
        // The same endpoint through a hint and through a target is identified once.
        assert!(count_of(&r, "identified") <= 1, "{label}");
    }
}

#[tokio::test]
async fn hosts_only_reach_a_stage_that_is_on() {
    // {Hints} alone consumes no hosts at all.
    let h = Harness::new();
    let r = run(
        &h,
        options(Capabilities::NONE.with(Capability::Hints)),
        HOST,
    )
    .await;
    assert_eq!(h.connects(), 0);
    assert!(h.ft.requests().is_empty());
    assert_eq!(completed(&r), [Capability::Hints]);

    // {HostAlive} yields only HostAlive events.
    let h = Harness::new();
    let r = run(
        &h,
        options(Capabilities::NONE.with(Capability::HostAlive)),
        HOST,
    )
    .await;
    assert_eq!(count_of(&r, "alive"), 1);
    assert_eq!(count_of(&r, "port_open") + count_of(&r, "identified"), 0);
    assert_eq!(r.summary.hosts_alive, Some(1));
}

#[tokio::test]
async fn without_a_sweep_identify_gets_host_by_port_pairs() {
    let h = Harness::new();
    let caps = Capabilities::NONE.with(Capability::Identify);
    let r = run(&h, options(caps), HOST).await;
    assert_eq!(h.connects(), 0, "the expander connects to nothing");
    assert_eq!(count_of(&r, "port_open"), 0, "nothing is known to be open");
    assert_eq!(count_of(&r, "identified"), 1, "ollama answers on its port");
    assert_eq!(r.summary.endpoints, 1);
}

#[tokio::test]
async fn with_host_alive_the_sweep_knows_its_hosts_are_up() {
    let h = Harness::new();
    let caps = Capabilities::STANDARD.with(Capability::HostAlive);
    let r = run(&h, options(caps), HOST).await;
    assert_eq!(r.summary.hosts_alive, Some(1));
    assert_eq!(r.summary.ports_open, 1);
    assert_eq!(completed(&r)[0], Capability::HostAlive);
}

#[tokio::test]
async fn the_real_host_alive_stage_counts_a_listener_and_a_refusal_as_alive() {
    // One port with a listener, one that was open a moment ago and now refuses.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let listening = listener.local_addr().unwrap().port();
    let closed = {
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        l.local_addr().unwrap().port()
    };
    // Windows does not answer a refused loopback connect promptly, so it reads as a timeout there
    // (the S06 classifier table records this variance). Only the listener is asserted on Windows.
    let cases: &[(u16, bool)] = if cfg!(windows) {
        &[(listening, true)]
    } else {
        &[(listening, true), (closed, false)]
    };
    for &(port, expect_listener) in cases {
        let h = Harness::new();
        let mut o = options(Capabilities::NONE.with(Capability::HostAlive));
        o.limits.alive_ports = vec![port];
        let (tx, mut rx) = mpsc::channel(EVENT_CHANNEL);
        let state = Arc::new(SummaryState::default());
        let input = ScanInput {
            providers: Providers::builtin(),
            options: o,
            targets: Targets::parse("127.0.0.1").unwrap(),
        };
        let mut backends = Backends::real(h.ft.clone());
        backends.ping = None;
        let resolver = FakeResolver::with(&[]);
        let collect = async {
            let mut events = Vec::new();
            while let Some(e) = rx.recv().await {
                events.push(e);
            }
            events
        };
        let scan = run_scan(
            input,
            backends,
            &resolver,
            tx,
            CancelToken::new(),
            Arc::clone(&state),
        );
        let (_, events) = tokio::join!(scan, collect);
        let alive: Vec<_> = events
            .iter()
            .filter_map(|e| match e {
                ScanEvent::HostAlive { host, method } => Some((host.ip, method.clone())),
                _ => None,
            })
            .collect();
        assert_eq!(
            alive,
            [(ip("127.0.0.1"), AliveMethod::Tcp { port })],
            "listener={expect_listener}"
        );
        assert!(
            events
                .iter()
                .any(|e| matches!(e, ScanEvent::Warning(ScanWarning::IcmpUnavailable { .. }))),
            "no ICMP backend, so TCP-only is announced"
        );
        assert_eq!(state.take_summary().unwrap().hosts_alive, Some(1));
    }
    drop(listener);
}

// ---- hints -----------------------------------------------------------------------------------

#[tokio::test]
async fn a_hint_outside_the_targets_is_identified_and_marked_out_of_target() {
    let h = Harness::new();
    // The target is another host; the hinted endpoint is at HOST.
    let mut o = options(Capabilities::ALL.without(Capability::HostAlive));
    o.hints = vec![hint(&format!("http://{HOST}:{OLLAMA}"))];
    let r = run(&h, o, "10.0.0.6").await;
    assert_eq!(count_of(&r, "hint"), 1);
    assert_eq!(
        count_of(&r, "identified"),
        1,
        "the hinted endpoint was identified"
    );
    assert_eq!(r.summary.endpoints, 1);
    assert!(
        h.ft.requests().iter().all(|q| q.host == HOST),
        "nothing was asked of the target host that does not answer"
    );
}

#[tokio::test]
async fn a_hint_is_identified_once_even_when_the_sweep_finds_it_too() {
    let h = Harness::new();
    let mut o = options(Capabilities::STANDARD.with(Capability::Hints));
    o.hints = vec![hint(&format!("http://{HOST}:{OLLAMA}"))];
    let r = run(&h, o, HOST).await;
    assert_eq!(count_of(&r, "identified"), 1);
    assert_eq!(count_of(&r, "found"), 1);
}

#[tokio::test]
async fn a_hint_by_name_for_two_swept_addresses_is_identified_once() {
    let h = Harness::new();
    // The name resolves to the host that answers and to a second, silent one; both are swept.
    let mut o = options(Capabilities::STANDARD.with(Capability::Hints));
    o.hints = vec![hint(&format!("http://box.lan:{OLLAMA}"))];
    let resolver = FakeResolver::with(&[("box.lan", Ok(vec![HOST, "10.0.0.6"]))]);
    let r = run_with(&h, o, "10.0.0.5-10.0.0.6", CancelToken::new(), &resolver).await;
    assert_eq!(count_of(&r, "hint"), 1);
    assert_eq!(count_of(&r, "identified"), 1, "{:?}", kinds(&r));
    assert_eq!(r.summary.endpoints, 1);
}

#[tokio::test]
async fn with_identify_off_a_hint_is_a_single_port_sweep_job() {
    let h = Harness::new();
    let mut o = options(
        Capabilities::NONE
            .with(Capability::Hints)
            .with(Capability::PortSweep),
    );
    // The target is elsewhere, so only the hint can reach HOST.
    o.hints = vec![hint(&format!("http://{HOST}:{OLLAMA}"))];
    let r = run(&h, o, "10.0.0.6").await;
    let calls = h.connector.calls.lock().unwrap().clone();
    let hinted: Vec<_> = calls.iter().filter(|a| a.ip() == ip(HOST)).collect();
    assert_eq!(
        hinted.len(),
        1,
        "one connect, to the hint's port only: {hinted:?}"
    );
    assert_eq!(hinted[0].port(), OLLAMA);
    assert_eq!(count_of(&r, "port_open"), 1);
    assert!(h.ft.requests().is_empty(), "no HTTP without Identify");
}

#[tokio::test]
async fn hint_preparation_tags_guards_and_resolves() {
    let o = {
        let mut o = options(Capabilities::ALL);
        o.hints = vec![
            hint("http://10.0.0.5:11434"),
            hint("https://10.0.0.7:8443"),
            hint("http://169.254.169.254:80"),
            hint("http://box.lan:8000"),
            hint("http://gone.lan:8000"),
        ];
        // Cached wins when an origin is in both lists.
        o.cached_hints = vec![hint("http://10.0.0.5:11434"), hint("http://10.0.0.8:3000")];
        o
    };
    let plan = prepare(
        &Targets::parse("10.0.0.5").unwrap(),
        &o,
        &FakeResolver::with(&[]),
    )
    .await
    .unwrap();
    let resolver = FakeResolver::with(&[
        ("box.lan", Ok(vec!["10.0.0.5"])),
        ("gone.lan", Err("no such host")),
    ]);
    let p = prepare_hints(&o, &plan, &resolver, true).await.unwrap();

    // Only accepted hints are reported: the metadata address and the failed name are not.
    let origins: Vec<&str> = p.feed.iter().map(|h| h.origin().as_str()).collect();
    assert_eq!(
        origins,
        [
            "http://10.0.0.5:11434/",
            "https://10.0.0.7:8443/",
            "http://box.lan:8000/",
            "http://10.0.0.8:3000/"
        ]
    );
    let target = |origin: &str| p.targets.get(&Url::parse(origin).unwrap()).unwrap();

    assert_eq!(target("http://10.0.0.5:11434").hint_kind, HintKind::Cached);
    assert_eq!(target("http://10.0.0.8:3000").hint_kind, HintKind::Cached);
    assert_eq!(
        target("https://10.0.0.7:8443").hint_kind,
        HintKind::Explicit
    );
    assert_eq!(target("https://10.0.0.7:8443").scheme, Some(Scheme::Https));
    assert_eq!(target("https://10.0.0.7:8443").source, Source::Hint);

    // Covered by the targets, or outside them.
    assert!(!target("http://10.0.0.5:11434").out_of_target);
    assert!(target("https://10.0.0.7:8443").out_of_target);

    // A name reaches its hint through the address, and keeps the name.
    let named = target("http://box.lan:8000");
    assert_eq!(named.host.hostname.as_deref(), Some("box.lan"));
    assert_eq!(named.pin, [ip("10.0.0.5")]);

    // The metadata address and the failed name have no target, and say why.
    assert!(
        !p.targets
            .contains_key(&Url::parse("http://169.254.169.254").unwrap())
    );
    assert!(p.warnings.iter().any(|w| matches!(
        w,
        ScanWarning::OutOfScope { target, .. } if target.contains("169.254.169.254")
    )));
    assert!(p.warnings.iter().any(|w| matches!(
        w,
        ScanWarning::DnsFailed { name, .. } if name == "gone.lan"
    )));
}

#[tokio::test]
async fn a_name_resolving_partly_outside_the_targets_is_pinned_to_the_covered_addresses() {
    let mut o = options(Capabilities::ALL);
    o.hints = vec![
        hint("http://a.lan:1"),
        hint("http://b.lan:1"),
        hint("http://c.lan:1"),
    ];
    let plan = prepare(
        &Targets::parse("10.0.0.5").unwrap(),
        &o,
        &FakeResolver::with(&[]),
    )
    .await
    .unwrap();
    let resolver = FakeResolver::with(&[
        ("a.lan", Ok(vec!["10.0.0.5", "10.0.0.9"])),
        ("b.lan", Ok(vec!["10.0.0.9", "10.0.0.5"])),
        ("c.lan", Ok(vec!["10.0.0.9", "10.0.0.10"])),
    ]);
    let p = prepare_hints(&o, &plan, &resolver, true).await.unwrap();
    let target = |origin: &str| p.targets.get(&Url::parse(origin).unwrap()).unwrap();

    for name in ["http://a.lan:1", "http://b.lan:1"] {
        let t = target(name);
        assert_eq!(t.pin, [ip("10.0.0.5")], "{name}: only the covered address");
        assert_eq!(t.host.ip, ip("10.0.0.5"));
        assert!(!t.out_of_target && t.in_scope);
    }
    let none = target("http://c.lan:1");
    assert!(none.out_of_target);
    assert_eq!(none.pin, [ip("10.0.0.9"), ip("10.0.0.10")]);
}

#[tokio::test]
async fn hint_preparation_does_not_resolve_when_no_stage_will_connect() {
    let mut o = options(Capabilities::ALL);
    o.hints = vec![hint("http://box.lan:8000")];
    let plan = prepare(
        &Targets::parse("10.0.0.5").unwrap(),
        &o,
        &FakeResolver::with(&[]),
    )
    .await
    .unwrap();
    let resolver = FakeResolver::with(&[("box.lan", Ok(vec!["10.0.0.5"]))]);
    let p = prepare_hints(&o, &plan, &resolver, false).await.unwrap();
    assert_eq!(p.feed.len(), 1);
    assert!(p.targets.is_empty());
    assert!(resolver.calls.lock().unwrap().is_empty());
}

#[tokio::test]
async fn hints_count_toward_max_hosts() {
    // Two target hosts, a cap of three, and two hint hosts outside the targets: five.
    let mut o = options(Capabilities::ALL);
    o.max_hosts = 3;
    o.hints = vec![hint("http://10.0.1.1:8000"), hint("http://10.0.1.2:8000")];
    let plan = prepare(
        &Targets::parse("10.0.0.5,10.0.0.6").unwrap(),
        &o,
        &FakeResolver::with(&[]),
    )
    .await
    .unwrap();
    let err = prepare_hints(&o, &plan, &FakeResolver::with(&[]), true)
        .await
        .unwrap_err();
    assert!(
        matches!(
            err,
            ScanError::TooManyHosts {
                requested: 4,
                max: 3
            }
        ),
        "{err:?}"
    );

    // One hint host fits, and a hint inside the targets adds nothing.
    o.hints = vec![hint("http://10.0.1.1:8000"), hint("http://10.0.0.5:9000")];
    assert!(
        prepare_hints(&o, &plan, &FakeResolver::with(&[]), true)
            .await
            .is_ok()
    );
}

#[tokio::test]
async fn more_hints_than_max_hosts_fail_before_any_lookup() {
    let mut o = options(Capabilities::ALL);
    o.max_hosts = 4;
    o.hints = (0..3)
        .map(|n| hint(&format!("http://h{n}.lan:80")))
        .collect();
    o.cached_hints = (3..6)
        .map(|n| hint(&format!("http://h{n}.lan:80")))
        .collect();
    let plan = prepare(
        &Targets::parse("10.0.0.5").unwrap(),
        &o,
        &FakeResolver::with(&[]),
    )
    .await
    .unwrap();
    let resolver = FakeResolver::with(&[]);
    let err = prepare_hints(&o, &plan, &resolver, true).await.unwrap_err();
    assert!(
        matches!(err, ScanError::TooManyHosts { max: 4, .. }),
        "{err:?}"
    );
    assert!(
        resolver.calls.lock().unwrap().is_empty(),
        "no lookup was made"
    );
}

#[tokio::test]
async fn an_address_literal_hint_still_meets_the_guard_when_nothing_connects() {
    let mut o = options(Capabilities::NONE.with(Capability::Hints));
    o.hints = vec![
        hint("http://10.0.0.5:8000"),
        hint("http://8.8.8.8:8000"),
        hint("http://169.254.169.254:80"),
        hint("http://box.lan:8000"),
    ];
    let plan = prepare(
        &Targets::parse("10.0.0.5").unwrap(),
        &options(Capabilities::ALL),
        &FakeResolver::with(&[]),
    )
    .await
    .unwrap();
    let resolver = FakeResolver::with(&[]);
    let p = prepare_hints(&o, &plan, &resolver, false).await.unwrap();
    let origins: Vec<&str> = p.feed.iter().map(|h| h.origin().as_str()).collect();
    assert_eq!(origins, ["http://10.0.0.5:8000/", "http://box.lan:8000/"]);
    let refused: Vec<&str> = p
        .warnings
        .iter()
        .filter_map(|w| match w {
            ScanWarning::OutOfScope { target, .. } => Some(target.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(refused, ["http://8.8.8.8:8000/", "http://169.254.169.254/"]);
    assert!(
        resolver.calls.lock().unwrap().is_empty(),
        "the name was not looked up"
    );
}

#[tokio::test]
async fn a_public_hint_is_dropped_before_any_hint_event() {
    let h = Harness::new();
    let mut o = options(Capabilities::NONE.with(Capability::Hints));
    o.hints = vec![hint("http://8.8.8.8:8000"), hint("http://10.0.0.5:8000")];
    let r = run(&h, o, HOST).await;
    assert_eq!(count_of(&r, "hint"), 1);
    assert!(r.events.iter().any(|e| matches!(
        e,
        ScanEvent::Warning(ScanWarning::OutOfScope { target, .. }) if target.contains("8.8.8.8")
    )));
    assert_eq!(h.connects(), 0, "a terminal hint opens no connection");
}

// ---- limits ----------------------------------------------------------------------------------

#[tokio::test]
async fn hostile_padded_cards_stop_at_the_retained_cap_with_one_warning() {
    let big: Vec<_> = (0..300)
        .map(|i| {
            json!({"name": format!("model-{i}"), "size": 1,
                   "details": {"family": "f".repeat(900)}})
        })
        .collect();
    let h = Harness::with_tags(Some(json!({ "models": big })));
    let mut o = options(Capabilities::QUICK);
    o.limits.max_retained_bytes = 16 * 1024;
    let r = run(&h, o, HOST).await;
    let found = count_of(&r, "found");
    assert!(
        (5..300).contains(&found),
        "some models fit and not all: {found}"
    );
    let truncated: Vec<_> = r
        .events
        .iter()
        .filter_map(|e| match e {
            ScanEvent::Warning(ScanWarning::ModelsTruncated { kept, .. }) => Some(*kept),
            _ => None,
        })
        .collect();
    assert_eq!(truncated, [found], "one warning, saying how many were kept");
    assert_eq!(r.summary.models, found as u64);
    assert_eq!(r.summary.warnings, 1);
    // The warning comes after the last model that was kept.
    let k = kinds(&r);
    assert!(k.iter().rposition(|x| *x == "found") < k.iter().position(|x| *x == "warning"));
}

#[tokio::test]
async fn progress_is_limited_to_ten_per_second_per_stage() {
    let mut h = Harness::new();
    h.delay = ms(50);
    let r = run(&h, options(Capabilities::STANDARD), HOST).await;
    for stage in [
        Capability::PortSweep,
        Capability::Identify,
        Capability::Enrich,
    ] {
        let n = r
            .events
            .iter()
            .filter(|e| matches!(e, ScanEvent::Progress(p) if p.stage == stage))
            .count();
        let secs = (r.summary.duration_ms as f64 / 1000.0).max(0.1);
        assert!(
            n as f64 <= secs * 10.0 + 1.0,
            "{n} progress events for {stage:?} in {secs}s"
        );
    }
}

// ---- cancellation, deadlines, back-pressure --------------------------------------------------

#[tokio::test]
async fn cancelling_ends_the_scan_and_marks_the_summary() {
    let mut h = Harness::new();
    h.delay = Duration::from_secs(30);
    let cancel = CancelToken::new();
    let trigger = cancel.clone();
    tokio::spawn(async move {
        tokio::time::sleep(ms(200)).await;
        trigger.cancel();
    });
    let started = Instant::now();
    let r = run_with(
        &h,
        options(Capabilities::STANDARD),
        HOST,
        cancel,
        &FakeResolver::with(&[]),
    )
    .await;
    assert!(started.elapsed() < Duration::from_secs(5), "ended promptly");
    assert!(r.summary.cancelled);
    assert!(!r.summary.deadline_exceeded);
    assert!(r.error.is_none());
    assert_eq!(r.summary.models, 0);
}

#[tokio::test]
async fn cancelling_before_the_scan_starts_still_yields_a_summary() {
    let h = Harness::new();
    let cancel = CancelToken::new();
    cancel.cancel();
    let r = run_with(
        &h,
        options(Capabilities::STANDARD),
        HOST,
        cancel,
        &FakeResolver::with(&[]),
    )
    .await;
    assert!(r.summary.cancelled);
    assert_eq!(h.connects(), 0);
    assert!(h.ft.requests().is_empty());
}

#[tokio::test]
async fn cancelling_during_name_resolution_ends_the_scan_without_waiting_for_the_resolver() {
    let h = Harness::new();
    let resolver = FakeResolver {
        delay: Some(Duration::from_secs(2)),
        ..FakeResolver::with(&[("slow.test", Ok(vec![HOST]))])
    };
    let cancel = CancelToken::new();
    let canceller = {
        let cancel = cancel.clone();
        tokio::spawn(async move {
            tokio::time::sleep(ms(100)).await;
            cancel.cancel();
        })
    };
    let began = std::time::Instant::now();
    let r = run_with(
        &h,
        options(Capabilities::STANDARD),
        "slow.test",
        cancel,
        &resolver,
    )
    .await;
    canceller.await.unwrap();
    assert!(
        began.elapsed() < Duration::from_millis(1500),
        "{:?}",
        began.elapsed()
    );
    assert!(r.events.is_empty(), "no Started: {:?}", kinds(&r));
    assert!(
        matches!(r.error, Some(ScanError::Cancelled { .. })),
        "{:?}",
        r.error
    );
    assert!(r.summary.cancelled && !r.summary.deadline_exceeded);
    assert_eq!(h.connects(), 0);
}

#[tokio::test]
async fn the_scan_deadline_also_covers_name_resolution() {
    let h = Harness::new();
    let resolver = FakeResolver {
        delay: Some(Duration::from_secs(2)),
        ..FakeResolver::with(&[("slow.test", Ok(vec![HOST]))])
    };
    let mut o = options(Capabilities::STANDARD);
    o.scan_deadline = Some(ms(150));
    let began = std::time::Instant::now();
    let r = run_with(&h, o, "slow.test", CancelToken::new(), &resolver).await;
    assert!(
        began.elapsed() < Duration::from_millis(1500),
        "{:?}",
        began.elapsed()
    );
    assert!(
        matches!(r.error, Some(ScanError::DeadlineExceeded { .. })),
        "{:?}",
        r.error
    );
    assert!(r.summary.deadline_exceeded && !r.summary.cancelled);
}
#[tokio::test]
async fn the_scan_deadline_fires_the_token_and_is_reported_as_a_deadline() {
    let mut h = Harness::new();
    h.delay = Duration::from_secs(30);
    let mut o = options(Capabilities::STANDARD);
    o.scan_deadline = Some(ms(200));
    let started = Instant::now();
    let r = run(&h, o, HOST).await;
    assert!(started.elapsed() < Duration::from_secs(5));
    assert!(r.summary.deadline_exceeded);
    assert!(!r.summary.cancelled, "a deadline is not a cancellation");
}

#[tokio::test]
async fn a_stalled_consumer_pauses_the_scan_without_holding_requests() {
    let h = Harness::new();
    let (tx, mut rx) = mpsc::channel(1);
    let state = Arc::new(SummaryState::default());
    let input = ScanInput {
        providers: Providers::builtin(),
        options: options(Capabilities::STANDARD),
        targets: Targets::parse(HOST).unwrap(),
    };
    let resolver = FakeResolver::with(&[]);
    let scan = run_scan(
        input,
        h.backends(),
        &resolver,
        tx,
        CancelToken::new(),
        state,
    );
    tokio::pin!(scan);

    // Nobody reads: the scan runs until every sender is blocked, and no further.
    let stalled = tokio::time::timeout(ms(600), &mut scan).await;
    assert!(stalled.is_err(), "the scan is waiting for the consumer");
    assert_eq!(
        h.in_flight.current(),
        0,
        "no request (and so no permit) is held while events wait"
    );

    // Reading resumes it, and it finishes.
    let drain = async { while rx.recv().await.is_some() {} };
    let (_, ()) =
        tokio::time::timeout(Duration::from_secs(20), async { tokio::join!(scan, drain) })
            .await
            .expect("the scan resumed and finished");
}

#[tokio::test]
async fn dropping_the_receiver_stops_the_scan() {
    let mut h = Harness::new();
    h.delay = ms(20);
    let (tx, rx) = mpsc::channel(1);
    drop(rx);
    let state = Arc::new(SummaryState::default());
    let input = ScanInput {
        providers: Providers::builtin(),
        options: options(Capabilities::STANDARD),
        targets: Targets::parse(HOST).unwrap(),
    };
    let resolver = FakeResolver::with(&[]);
    tokio::time::timeout(
        Duration::from_secs(10),
        run_scan(
            input,
            h.backends(),
            &resolver,
            tx,
            CancelToken::new(),
            state,
        ),
    )
    .await
    .expect("a scan whose receiver is gone ends");
}

// ---- the memory budget, over the real transport and real sockets -----------------------------

/// `n` Ollama-like servers on loopback, each listing one model in a body of about `body` bytes.
async fn big_servers(n: usize, body: usize) -> Vec<RawServer> {
    let text = [("content-type", "text/plain; charset=utf-8")];
    let json = [("content-type", "application/json")];
    let tags = format!(
        r#"{{"models":[{{"name":"m","size":1,"pad":"{}"}}]}}"#,
        "x".repeat(body)
    );
    let routes = vec![
        (
            "/".to_owned(),
            http_response("200 OK", &text, b"Ollama is running"),
        ),
        (
            "/api/version".to_owned(),
            http_response("200 OK", &json, br#"{"version":"0.5.1"}"#),
        ),
        (
            "/api/tags".to_owned(),
            http_response("200 OK", &json, tags.as_bytes()),
        ),
    ];
    let mut servers = Vec::new();
    for _ in 0..n {
        servers.push(RawServer::start(Behaviour::Routes(routes.clone())).await);
    }
    servers
}

/// A real transport whose bodies are charged to `budget`.
fn real_backends(budget: &MemoryBudget, body_cap: usize) -> Backends {
    let http = HttpTransport::new(
        &TrustMode::AcceptInvalid,
        TransportConfig {
            max_bytes: body_cap,
            ..TransportConfig::default()
        },
    )
    .unwrap();
    let scan = http
        .begin_scan()
        .with_caps(64 * 1024, body_cap)
        .with_memory_budget(budget.clone());
    let mut backends = Backends::real(Arc::new(scan));
    backends.hints = real_hints();
    backends
}

fn hint_options(servers: &[RawServer]) -> ScanOptions {
    let mut o = options(
        Capabilities::NONE
            .with(Capability::Hints)
            .with(Capability::Identify),
    );
    o.hints = servers
        .iter()
        .map(|s| hint(&format!("http://127.0.0.1:{}", s.addr.port())))
        .collect();
    o
}

#[tokio::test]
async fn sixty_four_large_endpoints_stay_within_the_memory_budget_and_finish() {
    const BODY: usize = 1024 * 1024;
    let servers = big_servers(64, BODY).await;
    let budget = MemoryBudget::new(8 * BODY);
    let total = budget.total_bytes();

    let (tx, mut rx) = mpsc::channel(EVENT_CHANNEL);
    let state = Arc::new(SummaryState::default());
    let input = ScanInput {
        providers: Providers::builtin(),
        options: hint_options(&servers),
        targets: Targets::parse("127.0.0.1").unwrap(),
    };
    let resolver = FakeResolver::with(&[]);
    let collect = async {
        let mut n = 0usize;
        while rx.recv().await.is_some() {
            n += 1;
        }
        n
    };
    let scan = run_scan(
        input,
        real_backends(&budget, 2 * BODY),
        &resolver,
        tx,
        CancelToken::new(),
        Arc::clone(&state),
    );
    let (_, events) = tokio::time::timeout(Duration::from_secs(60), async {
        tokio::join!(scan, collect)
    })
    .await
    .expect("64 endpoints with large bodies finish: no task waits holding byte permits");

    let summary = state.take_summary().unwrap();
    assert!(events > 64);
    assert_eq!(summary.endpoints, 64, "{summary:?}");
    assert_eq!(summary.models, 64);
    let peak = budget.peak_charged_bytes();
    assert!(peak <= total, "peak charged {peak} of {total}");
    assert!(peak >= BODY, "the bodies were charged: peak {peak}");
    assert_eq!(budget.available_bytes(), total, "nothing is left charged");
}

#[tokio::test]
async fn a_stalled_consumer_holds_no_memory_permit() {
    const BODY: usize = 256 * 1024;
    let servers = big_servers(8, BODY).await;
    let budget = MemoryBudget::new(8 * BODY);
    let total = budget.total_bytes();

    let (tx, mut rx) = mpsc::channel(1);
    let state = Arc::new(SummaryState::default());
    let input = ScanInput {
        providers: Providers::builtin(),
        options: hint_options(&servers),
        targets: Targets::parse("127.0.0.1").unwrap(),
    };
    let resolver = FakeResolver::with(&[]);
    let scan = run_scan(
        input,
        real_backends(&budget, 2 * BODY),
        &resolver,
        tx,
        CancelToken::new(),
        state,
    );
    tokio::pin!(scan);
    let stalled = tokio::time::timeout(ms(1500), &mut scan).await;
    assert!(stalled.is_err(), "the scan waits for the consumer");
    assert_eq!(
        budget.available_bytes(),
        total,
        "every response was read and released; events waiting hold no bytes"
    );
    let drain = async { while rx.recv().await.is_some() {} };
    tokio::time::timeout(Duration::from_secs(30), async { tokio::join!(scan, drain) })
        .await
        .expect("reading resumes the scan");
}

// ---- credentials on the wire -----------------------------------------------------------------

/// Whether any request head carries an `Authorization` header.
fn sent_authorization(server: &RawServer) -> bool {
    server.requests().iter().any(|head| {
        head.lines()
            .skip(1)
            .any(|l| l.to_ascii_lowercase().starts_with("authorization:"))
    })
}

/// A scan of one hinted server that answers 401 to everything, with a global key set.
async fn scan_gated(cached: bool) -> (RawServer, Vec<ScanEvent>) {
    scan_gated_with(cached, false, true, Duration::ZERO, false).await
}

/// T1 stand-in for a host that drops ICMP and has none of the alive ports open: every address is
/// read and none goes on, so the sweep never sees the host.
fn silent_alive() -> AliveFn {
    Arc::new(|mut ctx, _config| {
        Box::pin(async move {
            while let Some(_addr) = ctx.input.recv().await {
                ctx.stats.update(|s| s.items_in += 1);
            }
        })
    })
}

/// As [`scan_gated`], and with the sweep on when `sweep` is set, so it finds the hinted server too.
/// When `in_plan` is false the server's port is not in the sweep's port plan, so the sweep does not
/// cover it. The hint lane waits `hint_delay` before it sends. With `host_drops_alive` HostAlive is
/// on and drops the host ([`silent_alive`]), so the sweep never probes it.
async fn scan_gated_with(
    cached: bool,
    sweep: bool,
    in_plan: bool,
    hint_delay: Duration,
    host_drops_alive: bool,
) -> (RawServer, Vec<ScanEvent>) {
    let gate = http_response(
        "401 Unauthorized",
        &[("www-authenticate", "Bearer")],
        br#"{"error":"unauthorized"}"#,
    );
    let server = RawServer::start(Behaviour::Static(gate)).await;
    let origin = hint(&format!("http://127.0.0.1:{}", server.addr.port()));
    let mut caps = Capabilities::NONE
        .with(Capability::Hints)
        .with(Capability::Identify);
    if sweep {
        caps = caps.with(Capability::PortSweep);
    }
    if host_drops_alive {
        caps = caps.with(Capability::HostAlive);
    }
    let mut o = options(caps);
    o.credentials = Credentials::bearer("tok-cached-hint");
    if cached {
        o.cached_hints = vec![origin];
    } else {
        o.hints = vec![origin];
    }
    let plan_port = if in_plan {
        server.addr.port()
    } else {
        // A port nothing listens on: the sweep is on, and it does not look at the server's. Not the
        // next port up, which another test's server may hold.
        let closed = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        closed.local_addr().unwrap().port()
    };
    let providers = Providers::builtin()
        .set_ports(ProviderId::LITELLM, [plan_port])
        .unwrap();
    let budget = MemoryBudget::new(8 * 1024 * 1024);
    let (tx, mut rx) = mpsc::channel(EVENT_CHANNEL);
    let input = ScanInput {
        providers,
        options: o,
        targets: Targets::parse("127.0.0.1").unwrap(),
    };
    let resolver = FakeResolver::with(&[]);
    let collect = async {
        let mut events = Vec::new();
        while let Some(e) = rx.recv().await {
            events.push(e);
        }
        events
    };
    let mut backends = real_backends(&budget, 1024 * 1024);
    backends.hint_lane_delay = hint_delay;
    if host_drops_alive {
        backends.alive = silent_alive();
    }
    let scan = run_scan(
        input,
        backends,
        &resolver,
        tx,
        CancelToken::new(),
        Arc::new(SummaryState::default()),
    );
    let (_, events) = tokio::time::timeout(Duration::from_secs(30), async {
        tokio::join!(scan, collect)
    })
    .await
    .expect("the scan finishes");
    (server, events)
}

fn endpoint_auth(events: &[ScanEvent]) -> Vec<AuthStatus> {
    events
        .iter()
        .filter_map(|e| match e {
            ScanEvent::ProviderIdentified { endpoint } => Some(endpoint.auth),
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn a_cached_hint_inside_the_targets_never_gets_a_credential_on_the_wire() {
    // Positive control: the same server as an explicit hint is offered the global key.
    let (explicit, events) = scan_gated(false).await;
    assert!(
        sent_authorization(&explicit),
        "an explicit hint inside the targets gets the key"
    );
    assert!(!endpoint_auth(&events).is_empty());

    // As a cached hint, no request carries any Authorization, and the endpoint says why.
    let (cached, events) = scan_gated(true).await;
    assert!(!sent_authorization(&cached), "{:?}", cached.requests());
    assert_eq!(endpoint_auth(&events), [AuthStatus::Required]);
}

#[tokio::test]
async fn a_cached_hint_the_sweep_also_covers_is_owned_by_the_sweep_and_gets_credentials() {
    // PR #18 review M8 (TRD 3.6.4, amended): the sweep covers 127.0.0.1 and the server's port, so
    // the cached entry is dropped and the sweep lane identifies the endpoint, exactly as in a scan
    // with no cache. It is offered the key once the server answers 401, and it is identified once,
    // whichever lane is faster.
    for late in [Duration::ZERO, Duration::from_millis(500)] {
        let (cached, events) = scan_gated_with(true, true, true, late, false).await;
        assert!(sent_authorization(&cached), "{:?}", cached.requests());
        assert_eq!(endpoint_auth(&events).len(), 1, "identified once");
    }
}

#[tokio::test]
async fn a_cached_hint_the_sweep_never_reaches_is_still_identified_without_a_credential() {
    // The regression of the first M8 fix: HostAlive is on and drops the host (no ICMP, none of the
    // alive ports open), so the sweep never probes it. The covered cached hint must still find the
    // endpoint, as before M8, and with the hint lane's no-credentials rule.
    for late in [Duration::ZERO, Duration::from_millis(300)] {
        let (cached, events) = scan_gated_with(true, true, true, late, true).await;
        assert!(!sent_authorization(&cached), "{:?}", cached.requests());
        assert_eq!(endpoint_auth(&events), [AuthStatus::Required]);
    }
}

#[tokio::test]
async fn cancelling_ends_a_deferred_cached_hint_cleanly() {
    // The hint waits for a sweep that never finishes (the host feed is held open): cancelling must
    // end the scan, with the hint never run.
    let gate = http_response("401 Unauthorized", &[], b"{}");
    let server = RawServer::start(Behaviour::Static(gate)).await;
    let mut o = options(
        Capabilities::NONE
            .with(Capability::Hints)
            .with(Capability::HostAlive)
            .with(Capability::PortSweep)
            .with(Capability::Identify),
    );
    o.cached_hints = vec![hint(&format!("http://127.0.0.1:{}", server.addr.port()))];
    let providers = Providers::builtin()
        .set_ports(ProviderId::LITELLM, [server.addr.port()])
        .unwrap();
    let budget = MemoryBudget::new(8 * 1024 * 1024);
    let (tx, mut rx) = mpsc::channel(EVENT_CHANNEL);
    let input = ScanInput {
        providers,
        options: o,
        targets: Targets::parse("127.0.0.1").unwrap(),
    };
    let resolver = FakeResolver::with(&[]);
    let cancel = CancelToken::new();
    let mut backends = real_backends(&budget, 1024 * 1024);
    // A sweep that does not end until the scan is cancelled.
    backends.alive = Arc::new(|ctx, _config| {
        Box::pin(async move {
            ctx.cancel.cancelled().await;
            drop(ctx);
        })
    });
    let scan = run_scan(
        input,
        backends,
        &resolver,
        tx,
        cancel.clone(),
        Arc::new(SummaryState::default()),
    );
    let stop = async {
        tokio::time::sleep(ms(200)).await;
        cancel.cancel();
    };
    let drain = async { while rx.recv().await.is_some() {} };
    tokio::time::timeout(Duration::from_secs(10), async {
        tokio::join!(scan, stop, drain)
    })
    .await
    .expect("cancelling ends the scan");
    assert!(server.requests().is_empty(), "{:?}", server.requests());
}

#[tokio::test]
async fn a_cached_hint_outside_the_sweeps_coverage_still_gets_no_credential() {
    // The sweep is on, but the server's port is not in its plan, so the cached hint is the only
    // way the endpoint is found. D3 holds: no request carries an Authorization header.
    let late = Duration::from_millis(500);
    let (cached, events) = scan_gated_with(true, true, false, late, false).await;
    assert!(!sent_authorization(&cached), "{:?}", cached.requests());
    assert_eq!(endpoint_auth(&events), [AuthStatus::Required]);

    // Control: as an explicit hint the same server is offered the key.
    let (explicit, events) = scan_gated_with(false, true, false, late, false).await;
    assert!(sent_authorization(&explicit));
    assert_eq!(endpoint_auth(&events).len(), 1);
}
