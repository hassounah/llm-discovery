//! `ScanStream`, the collectors and the entry points, over a fake transport and a scripted
//! connector (the real transport is covered by the end-to-end suite).

use std::collections::HashSet;
use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;

use super::*;
use crate::capability::Capabilities;
use crate::error::NoHostsReason;
use crate::pipeline::driver::HintsFn;
use crate::pipeline::hints::run_hints;
use crate::pipeline::stage::EVENT_CHANNEL;
use crate::pipeline::sweep::{ConnectFuture, ConnectResult, Connector};
use crate::pipeline::test_rig::{HOST, Rig};
use crate::target::resolve::fake::FakeResolver;
use crate::test_support::fake_transport::RouteBuilder;

const OLLAMA: u16 = 11434;

struct Open(HashSet<(IpAddr, u16)>);

impl Connector for Open {
    fn connect(&self, addr: SocketAddr, _timeout: Duration) -> ConnectFuture<'_> {
        let open = self.0.contains(&(addr.ip(), addr.port()));
        Box::pin(async move {
            if open {
                ConnectResult::Open {
                    rtt: Duration::from_millis(1),
                }
            } else {
                ConnectResult::Refused {
                    rtt: Duration::from_millis(1),
                }
            }
        })
    }
}

fn backends(rig: Rig) -> Backends {
    let hints: HintsFn = Arc::new(|ctx| Box::pin(run_hints(ctx)));
    Backends {
        transport: Arc::new(rig.ft),
        connector: Arc::new(Open(HashSet::from([(HOST.parse().unwrap(), OLLAMA)]))),
        hints,
        alive: Arc::new(|_ctx, _config| Box::pin(async {})),
        ping: None,
        hint_lane_delay: Duration::ZERO,
    }
}

fn input(targets: &str) -> ScanInput {
    let mut options = ScanOptions::standard();
    options.capabilities = Capabilities::QUICK;
    ScanInput {
        providers: Providers::builtin(),
        options,
        targets: Targets::parse(targets).unwrap(),
    }
}

fn ollama_rig() -> Rig {
    let rig = Rig::new();
    rig.ollama(OLLAMA);
    rig
}

fn start(rig: Rig, targets: &str, parent: Option<&CancelToken>) -> ScanStream {
    ScanStream::spawn(
        input(targets),
        backends(rig),
        FakeResolver::with(&[]),
        parent,
    )
    .unwrap()
}

async fn drain(stream: &mut ScanStream) -> Vec<ScanEvent> {
    let mut out = Vec::new();
    while let Some(event) = tokio::time::timeout(Duration::from_secs(30), stream.next_event())
        .await
        .expect("the stream ended")
    {
        out.push(event);
    }
    out
}

fn finished(events: &[ScanEvent]) -> Vec<&ScanSummary> {
    events
        .iter()
        .filter_map(|e| match e {
            ScanEvent::Finished(s) => Some(s),
            _ => None,
        })
        .collect()
}

// ---- the stream ------------------------------------------------------------------------------

#[tokio::test]
async fn finished_is_last_and_unique_and_the_stream_then_ends() {
    let mut stream = start(ollama_rig(), HOST, None);
    let events = drain(&mut stream).await;
    assert!(matches!(events.first(), Some(ScanEvent::Started { .. })));
    assert!(matches!(events.last(), Some(ScanEvent::Finished(_))));
    assert_eq!(finished(&events).len(), 1);
    assert!(stream.next_event().await.is_none());
    assert!(stream.next_event().await.is_none());
}

#[tokio::test]
async fn a_failure_before_started_yields_a_lone_finished_and_a_typed_error() {
    let stream = ScanStream::spawn(
        input("nowhere.invalid"),
        backends(Rig::new()),
        FakeResolver::with(&[("nowhere.invalid", Err("no such host"))]),
        None,
    )
    .unwrap();
    let mut stream = stream;
    let events = drain(&mut stream).await;
    assert_eq!(events.len(), 1, "{events:?}");
    let summary = finished(&events)[0];
    assert_eq!(summary.error.as_ref().unwrap().code, "no_hosts");

    let stream = ScanStream::spawn(
        input("nowhere.invalid"),
        backends(Rig::new()),
        FakeResolver::with(&[("nowhere.invalid", Err("no such host"))]),
        None,
    )
    .unwrap();
    let err = stream.collect_models().await.unwrap_err();
    assert_eq!(err.code(), "no_hosts", "{err}");
}

#[tokio::test]
async fn an_empty_scope_after_resolution_is_an_error_never_an_empty_list() {
    let stream = ScanStream::spawn(
        input("public.example"),
        backends(Rig::new()),
        FakeResolver::with(&[("public.example", Ok(vec!["8.8.8.8"]))]),
        None,
    )
    .unwrap();
    let err = stream.collect_models().await.unwrap_err();
    assert_eq!(err.code(), "out_of_scope", "{err}");
}

#[tokio::test]
async fn collect_models_returns_the_models_and_collect_all_the_rest() {
    let models = start(ollama_rig(), HOST, None)
        .collect_models()
        .await
        .unwrap();
    assert!(!models.is_empty());
    assert!(models.iter().all(|m| m.endpoint.port == OLLAMA));

    let outcome = start(ollama_rig(), HOST, None).collect_all().await.unwrap();
    assert_eq!(outcome.models, models);
    assert_eq!(outcome.endpoints.len(), 1);
    assert_eq!(outcome.open_ports.len(), 1);
    assert_eq!(outcome.summary.models, models.len() as u64);
    assert!(outcome.summary.error.is_none());
}

#[tokio::test]
async fn cancelling_ends_the_stream_with_finished_last_and_collect_returns_cancelled() {
    let rig = Rig::new();
    rig.ft
        .route(RouteBuilder::get(HOST, OLLAMA, "/").latency(Duration::from_secs(600)));
    let mut stream = start(rig, HOST, None);
    let first = stream.next_event().await.unwrap();
    assert!(matches!(first, ScanEvent::Started { .. }));
    stream.cancel();
    let events = drain(&mut stream).await;
    assert!(matches!(events.last(), Some(ScanEvent::Finished(s)) if s.cancelled));
    assert_eq!(finished(&events).len(), 1);

    let rig = Rig::new();
    rig.ft
        .route(RouteBuilder::get(HOST, OLLAMA, "/").latency(Duration::from_secs(600)));
    let stream = start(rig, HOST, None);
    stream.cancel();
    let err = stream.collect_models().await.unwrap_err();
    assert!(matches!(err, ScanError::Cancelled { .. }), "{err}");
}

#[tokio::test]
async fn a_parent_token_cancels_the_scan_and_the_scan_never_cancels_the_parent() {
    let parent = CancelToken::new();
    let rig = Rig::new();
    rig.ft
        .route(RouteBuilder::get(HOST, OLLAMA, "/").latency(Duration::from_secs(600)));
    let stream = start(rig, HOST, Some(&parent));
    stream.cancel();
    assert!(!parent.is_cancelled());
    let _ = stream.collect_all().await;

    let parent = CancelToken::new();
    let rig = Rig::new();
    rig.ft
        .route(RouteBuilder::get(HOST, OLLAMA, "/").latency(Duration::from_secs(600)));
    let stream = start(rig, HOST, Some(&parent));
    parent.cancel();
    let err = stream.collect_models().await.unwrap_err();
    assert!(matches!(err, ScanError::Cancelled { .. }), "{err}");
}

#[tokio::test]
async fn dropping_the_stream_cancels_the_scan() {
    let rig = Rig::new();
    rig.ft
        .route(RouteBuilder::get(HOST, OLLAMA, "/").latency(Duration::from_secs(600)));
    let stream = start(rig, HOST, None);
    let token = stream.cancel_token();
    drop(stream);
    assert!(token.is_cancelled());
}

#[tokio::test]
async fn next_event_is_cancel_safe_no_event_is_lost_to_a_dropped_future() {
    let mut stream = start(ollama_rig(), HOST, None);
    let mut events = Vec::new();
    loop {
        // A zero timeout drops the `next_event` future at every opportunity.
        match tokio::time::timeout(Duration::ZERO, stream.next_event()).await {
            Ok(Some(event)) => events.push(event),
            Ok(None) => break,
            Err(_) => tokio::task::yield_now().await,
        }
    }
    assert!(matches!(events.first(), Some(ScanEvent::Started { .. })));
    assert!(matches!(events.last(), Some(ScanEvent::Finished(_))));
    assert_eq!(finished(&events).len(), 1);
    let whole = start(ollama_rig(), HOST, None)
        .collect_models()
        .await
        .unwrap();
    let mut acc = ModelAccumulator::default();
    for event in &events {
        acc.push(event);
    }
    assert_eq!(acc.models(), whole);
}

#[tokio::test]
async fn the_stream_polls_as_a_futures_stream() {
    use futures_util::StreamExt;
    let events: Vec<ScanEvent> = start(ollama_rig(), HOST, None).collect().await;
    assert!(matches!(events.last(), Some(ScanEvent::Finished(_))));
}

// ---- entry points ----------------------------------------------------------------------------

#[tokio::test]
async fn scan_without_identify_is_refused_before_any_work() {
    let mut options = ScanOptions::standard();
    options.capabilities = Capabilities::NONE.with(Capability::PortSweep);
    let err = scan_with(&Providers::builtin(), Targets::default(), &options)
        .await
        .unwrap_err();
    assert!(matches!(err, ScanError::IdentifyRequired), "{err}");
    let scanner = Scanner::new(Providers::builtin(), options).unwrap();
    let err = scanner.scan(Targets::default()).await.unwrap_err();
    assert!(matches!(err, ScanError::IdentifyRequired), "{err}");
    let err = scanner
        .scan_with_cancel(Targets::default(), &CancelToken::new())
        .await
        .unwrap_err();
    assert!(matches!(err, ScanError::IdentifyRequired), "{err}");
}

#[tokio::test]
async fn an_empty_target_list_is_no_hosts_not_an_empty_result() {
    let err = scan(&Providers::builtin(), Targets::default())
        .await
        .unwrap_err();
    assert!(
        matches!(
            err,
            ScanError::NoHosts {
                reason: NoHostsReason::EmptyTargets
            }
        ),
        "{err}"
    );
}

#[test]
fn scan_stream_outside_a_runtime_is_no_runtime() {
    let err = scan_stream(&Providers::builtin(), Targets::default())
        .err()
        .expect("no runtime");
    assert!(matches!(err, ScanError::NoRuntime), "{err}");
}

#[test]
fn the_default_client_is_built_once_and_a_custom_trust_gets_its_own() {
    let providers = Providers::builtin();
    let a = Scanner::for_free_function(&providers, &ScanOptions::default()).unwrap();
    let b = Scanner::for_free_function(&providers, &ScanOptions::default()).unwrap();
    assert!(Arc::ptr_eq(&a.inner.transport, &b.inner.transport));
    let custom = ScanOptions {
        accept_invalid_certs: true,
        ..ScanOptions::default()
    };
    let c = Scanner::for_free_function(&providers, &custom).unwrap();
    assert!(!Arc::ptr_eq(&a.inner.transport, &c.inner.transport));
    // A scanner built with `new` never shares.
    let d = Scanner::new(providers, ScanOptions::default()).unwrap();
    assert!(!Arc::ptr_eq(&a.inner.transport, &d.inner.transport));
}

#[tokio::test]
async fn dropping_the_last_scanner_clone_while_a_stream_is_live_is_safe() {
    let scanner = Scanner::new(Providers::builtin(), ScanOptions::default()).unwrap();
    let mut stream = scanner.scan_stream(Targets::default()).unwrap();
    drop(scanner);
    let events = drain(&mut stream).await;
    assert_eq!(finished(&events).len(), 1);
}

#[tokio::test]
async fn concurrent_scans_on_one_scanner_cancel_independently() {
    let scanner = Scanner::new(Providers::builtin(), ScanOptions::default()).unwrap();
    let a = scanner.scan_stream(Targets::default()).unwrap();
    let b = scanner.scan_stream(Targets::default()).unwrap();
    a.cancel();
    assert!(a.cancel_token().is_cancelled());
    assert!(!b.cancel_token().is_cancelled());
}

// ---- the collector ---------------------------------------------------------------------------

mod collector {
    use super::*;
    use crate::event::ScanWarning;
    use crate::model::tests::sample_model;
    use crate::outcome::OpenPort;
    use crate::target::HostRef;

    fn summary() -> ScanSummary {
        empty_summary("s".into(), Instant::now(), None)
    }

    fn model_at(ip: &str, id: &str) -> DiscoveredModel {
        let mut m = sample_model();
        m.endpoint.host = HostRef::from_ip(ip.parse().unwrap());
        m.endpoint.base_url = Url::parse(&format!("http://{ip}:11434")).unwrap();
        m.card.id = id.to_owned();
        m
    }

    fn feed(events: &[ScanEvent], end: ScanSummary) -> Collector {
        let mut c = Collector::default();
        for e in events {
            c.push(e);
        }
        c.push(&ScanEvent::Finished(end));
        c
    }

    #[test]
    fn a_stored_error_wins_over_an_empty_result() {
        let c = feed(&[], summary());
        let err = c
            .finish(Some(ScanError::OutOfScope {
                example: "8.8.8.8".into(),
            }))
            .unwrap_err();
        assert_eq!(err.code(), "out_of_scope");
    }

    #[test]
    fn zero_models_with_gated_endpoints_warns_and_still_succeeds() {
        let mut end = summary();
        end.endpoints_auth_required = 2;
        end.endpoints_tls_failed = 1;
        let outcome = feed(&[], end).finish(None).unwrap();
        assert!(outcome.models.is_empty());
        assert!(outcome.warnings.iter().any(|w| matches!(
            w,
            ScanWarning::NoModelsButEndpoints {
                auth_required: 2,
                tls_failed: 1
            }
        )));
    }

    #[test]
    fn a_scan_with_nothing_to_report_adds_no_warning() {
        let outcome = feed(&[], summary()).finish(None).unwrap();
        assert!(outcome.warnings.is_empty());
    }

    #[test]
    fn cancel_and_deadline_carry_the_models_and_warnings_so_far() {
        let m = model_at("10.0.0.1", "a");
        let events = [
            ScanEvent::ModelFound { model: m.clone() },
            ScanEvent::Warning(ScanWarning::HintsIgnored { count: 1 }),
        ];
        let mut end = summary();
        end.cancelled = true;
        let err = feed(&events, end).finish(None).unwrap_err();
        match err {
            ScanError::Cancelled { models, warnings } => {
                assert_eq!(models, vec![m.clone()]);
                assert_eq!(warnings.len(), 1);
            }
            other => panic!("{other}"),
        }
        let mut end = summary();
        end.deadline_exceeded = true;
        let err = feed(&events, end).finish(None).unwrap_err();
        assert!(matches!(err, ScanError::DeadlineExceeded { models, .. } if models == vec![m]));
    }

    #[test]
    fn a_missing_summary_is_never_an_empty_success() {
        let mut c = Collector::default();
        c.push(&ScanEvent::Warning(ScanWarning::HintsIgnored { count: 1 }));
        assert!(matches!(
            c.finish(None).unwrap_err(),
            ScanError::Cancelled { .. }
        ));
    }

    #[test]
    fn aliases_fold_into_the_canonical_endpoint_and_chains_follow() {
        let canon = model_at("127.0.0.1", "m");
        let lan = model_at("192.168.1.20", "m");
        let other = model_at("10.1.1.1", "m");
        let ep = |m: &DiscoveredModel| ScanEvent::ProviderIdentified {
            endpoint: m.endpoint.clone(),
        };
        let aliased = |c: &DiscoveredModel, a: &DiscoveredModel| ScanEvent::EndpointAliased {
            canonical: c.base_url().clone(),
            alias: a.base_url().clone(),
        };
        // `lan` is folded into `other`, and then `other` into `canon`.
        let events = [
            ep(&lan),
            ScanEvent::ModelFound { model: lan.clone() },
            ep(&other),
            ScanEvent::ModelFound {
                model: other.clone(),
            },
            aliased(&other, &lan),
            ep(&canon),
            ScanEvent::ModelFound {
                model: canon.clone(),
            },
            aliased(&canon, &other),
        ];
        let outcome = feed(&events, summary()).finish(None).unwrap();
        assert_eq!(outcome.endpoints.len(), 1);
        let kept = &outcome.endpoints[0];
        assert_eq!(kept.base_url, *canon.base_url());
        assert_eq!(
            kept.also_reachable_at,
            vec![other.base_url().clone(), lan.base_url().clone()]
        );
        assert_eq!(outcome.models.len(), 1);
        assert_eq!(
            outcome.models[0].endpoint.also_reachable_at,
            kept.also_reachable_at
        );
    }

    #[test]
    fn open_ports_and_alive_hosts_are_deduplicated_and_sorted() {
        let port = |ip: &str, port: u16| ScanEvent::PortOpen {
            open: OpenPort {
                host: HostRef::from_ip(ip.parse().unwrap()),
                port,
                rtt_ms: 1,
            },
        };
        let events = [
            port("10.0.0.9", 80),
            port("10.0.0.1", 90),
            port("10.0.0.1", 90),
        ];
        let outcome = feed(&events, summary()).finish(None).unwrap();
        let got: Vec<_> = outcome
            .open_ports
            .iter()
            .map(|p| (p.host.ip.to_string(), p.port))
            .collect();
        assert_eq!(
            got,
            [("10.0.0.1".to_owned(), 90), ("10.0.0.9".to_owned(), 80)]
        );
    }
}

// ---- backpressure ----------------------------------------------------------------------------

/// A consumer that falls behind leaves at most `EVENT_CHANNEL` events buffered, loses none of them
/// when it catches up, and the scan simply waits. (In-crate: it needs the buffer's length.)
#[tokio::test]
async fn a_slow_consumer_leaves_at_most_the_channel_capacity_buffered_and_loses_nothing() {
    let alive: crate::pipeline::driver::AliveFn = Arc::new(|mut ctx, _config| {
        Box::pin(async move {
            while let Some(addr) = ctx.input.recv().await {
                let host = crate::target::HostRef::from_ip(addr);
                let event = ScanEvent::HostAlive {
                    host: host.clone(),
                    method: crate::event::AliveMethod::Tcp { port: 22 },
                };
                if !ctx.events.send(event).await {
                    return;
                }
                if ctx.output.send(host).await.is_err() {
                    return;
                }
            }
        })
    });
    let mut backends = backends(Rig::new());
    backends.alive = alive;
    let mut options = ScanOptions::standard();
    options.capabilities = Capabilities::NONE.with(Capability::HostAlive);
    let input = ScanInput {
        providers: Providers::builtin(),
        options,
        targets: Targets::parse("10.0.0.0/21").unwrap(),
    };
    let mut stream = ScanStream::spawn(input, backends, FakeResolver::with(&[]), None).unwrap();

    // Consume slowly for a while, then check what is buffered.
    let mut seen = 0_u64;
    for _ in 0..20 {
        if let Some(ScanEvent::HostAlive { .. }) = stream.next_event().await {
            seen += 1;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert!(
        stream.events.len() <= EVENT_CHANNEL,
        "{}",
        stream.events.len()
    );
    assert!(
        stream.events.len() >= EVENT_CHANNEL / 2,
        "the scan ran ahead and then paused: {}",
        stream.events.len()
    );

    // Catch up: every host is delivered exactly once.
    let events = drain(&mut stream).await;
    let delivered = seen
        + events
            .iter()
            .filter(|e| matches!(e, ScanEvent::HostAlive { .. }))
            .count() as u64;
    let Some(ScanEvent::Finished(summary)) = events.last() else {
        panic!("no Finished")
    };
    assert_eq!(delivered, summary.hosts);
    assert!(summary.hosts > EVENT_CHANNEL as u64);
    assert!(matches!(events.last(), Some(ScanEvent::Finished(_))));
}
