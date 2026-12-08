//! Loopback scans end to end (plan step 3.6): `127.0.0.1` with Ollama re-pointed to raw listeners,
//! through the public API only.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

mod support;

use std::collections::HashSet;

use llm_discovery::{
    AuthStatus, Capabilities, Capability, Credentials, Hint, ProviderId, ScanError, ScanEvent,
    ScanOptions, ScanWarning, TlsStatus, scan, scan_stream_with, scan_with,
};
use support::{
    Behaviour, RawServer, Responder, TlsServer, drain, gated_routes, loopback, ollama, ollama_on,
    ollama_routes, self_signed,
};

const KEY: &str = "tok-e2e-5d21";

fn options() -> ScanOptions {
    ScanOptions::default()
}

fn position(events: &[ScanEvent], pred: impl Fn(&ScanEvent) -> bool) -> Option<usize> {
    events.iter().position(pred)
}

#[tokio::test]
async fn a_loopback_scan_reports_the_port_the_endpoint_the_models_and_a_clean_summary() {
    let server = RawServer::start(ollama()).await;
    let providers = ollama_on([server.addr.port()]);
    let outcome = scan_stream_with(&providers, loopback(), &options())
        .unwrap()
        .collect_all()
        .await
        .unwrap();

    assert_eq!(outcome.open_ports.len(), 1);
    assert_eq!(outcome.open_ports[0].port, server.addr.port());
    assert_eq!(outcome.endpoints.len(), 1);
    let endpoint = &outcome.endpoints[0];
    assert_eq!(endpoint.provider, Some(ProviderId::OLLAMA));
    assert_eq!(endpoint.auth, AuthStatus::NotRequired);
    assert_eq!(outcome.models.len(), 1);
    assert_eq!(outcome.models[0].id(), "qwen2.5:7b");
    assert!(outcome.warnings.is_empty(), "{:?}", outcome.warnings);
    let summary = &outcome.summary;
    assert!(summary.error.is_none() && !summary.cancelled && !summary.deadline_exceeded);
    assert_eq!(summary.hosts, 1);
    assert_eq!(summary.ports_open, 1);
    assert_eq!(summary.endpoints, 1);
    assert_eq!(summary.models, 1);
}

#[tokio::test]
async fn the_ordering_contract_holds() {
    let server = RawServer::start(ollama()).await;
    let providers = ollama_on([server.addr.port()]);
    let mut stream = scan_stream_with(&providers, loopback(), &options()).unwrap();
    let events = drain(&mut stream).await;

    assert!(matches!(events.first(), Some(ScanEvent::Started { .. })));
    assert!(matches!(events.last(), Some(ScanEvent::Finished(_))));
    let finished = events
        .iter()
        .filter(|e| matches!(e, ScanEvent::Finished(_)))
        .count();
    assert_eq!(finished, 1);

    let open = position(&events, |e| matches!(e, ScanEvent::PortOpen { .. })).unwrap();
    let identified = position(&events, |e| {
        matches!(e, ScanEvent::ProviderIdentified { .. })
    })
    .unwrap();
    let found = position(&events, |e| matches!(e, ScanEvent::ModelFound { .. })).unwrap();
    assert!(
        open < identified && identified < found,
        "{open} {identified} {found}"
    );

    // A stage completes after its own last item.
    let sweep_done = position(&events, |e| {
        matches!(
            e,
            ScanEvent::StageComplete {
                stage: Capability::PortSweep,
                ..
            }
        )
    })
    .unwrap();
    assert!(open < sweep_done);
    let identify_done = position(&events, |e| {
        matches!(
            e,
            ScanEvent::StageComplete {
                stage: Capability::Identify,
                ..
            }
        )
    })
    .unwrap();
    assert!(identified < identify_done);
}

#[tokio::test]
async fn an_endpoint_that_wants_credentials_is_reported_with_no_models_and_a_warning() {
    let server = RawServer::start(Behaviour::Respond(Responder::new(gated_routes(
        KEY,
        &[],
        ollama_routes(),
    ))))
    .await;
    let providers = ollama_on([server.addr.port()]);
    let outcome = scan_stream_with(&providers, loopback(), &options())
        .unwrap()
        .collect_all()
        .await
        .unwrap();

    assert!(outcome.models.is_empty());
    assert_eq!(outcome.endpoints.len(), 1);
    assert_eq!(outcome.endpoints[0].auth, AuthStatus::Required);
    assert!(outcome.warnings.iter().any(|w| matches!(
        w,
        ScanWarning::NoModelsButEndpoints {
            auth_required: 1,
            tls_failed: 0
        }
    )));
    assert_eq!(outcome.summary.endpoints_auth_required, 1);
    // The same scan through `scan()` is an empty list, which is why the warning exists.
    assert!(
        scan_with(&providers, loopback(), &options())
            .await
            .unwrap()
            .is_empty()
    );
}

#[tokio::test]
async fn a_server_with_an_untrusted_certificate_is_reported_with_the_tls_failure() {
    let leaf = self_signed(&["127.0.0.1"]);
    let tls = TlsServer::start_responding(&leaf, |_: &str| {
        support::http_response("200 OK", &[], b"Ollama is running")
    })
    .await;
    let providers = ollama_on([tls.addr.port()]);
    let outcome = scan_stream_with(&providers, loopback(), &options())
        .unwrap()
        .collect_all()
        .await
        .unwrap();

    assert!(outcome.models.is_empty());
    assert_eq!(outcome.endpoints.len(), 1, "{:?}", outcome.endpoints);
    assert!(matches!(outcome.endpoints[0].tls, TlsStatus::Failed { .. }));
    assert_eq!(outcome.summary.endpoints_tls_failed, 1);
    assert!(
        outcome
            .warnings
            .iter()
            .any(|w| matches!(w, ScanWarning::NoModelsButEndpoints { tls_failed: 1, .. }))
    );
}

#[tokio::test]
async fn a_cached_hint_inside_the_targets_receives_no_credentials() {
    let server = RawServer::start(Behaviour::Respond(Responder::new(gated_routes(
        KEY,
        &[],
        ollama_routes(),
    ))))
    .await;
    let providers = ollama_on([server.addr.port()]);
    let hint: Hint = format!("http://127.0.0.1:{}", server.addr.port())
        .parse()
        .unwrap();
    let options = ScanOptions::builder()
        .capabilities(
            Capabilities::NONE
                .with(Capability::Hints)
                .with(Capability::Identify),
        )
        .cached_hints([hint])
        .credentials(Credentials::bearer(KEY))
        .build()
        .unwrap();
    let outcome = scan_stream_with(&providers, loopback(), &options)
        .unwrap()
        .collect_all()
        .await
        .unwrap();

    assert!(
        server
            .requests()
            .iter()
            .all(|head| support::authorization(head).is_none()),
        "a cached hint got a credential: {:?}",
        server.requests()
    );
    assert!(outcome.models.is_empty());
    assert_eq!(outcome.endpoints[0].auth, AuthStatus::Required);
}

#[tokio::test]
async fn identify_required_is_refused_with_zero_accepted_connections() {
    let server = RawServer::start(ollama()).await;
    let providers = ollama_on([server.addr.port()]);
    let options = ScanOptions::builder()
        .capabilities(Capabilities::NONE.with(Capability::PortSweep))
        .build()
        .unwrap();
    let err = scan_with(&providers, loopback(), &options)
        .await
        .unwrap_err();
    assert!(matches!(err, ScanError::IdentifyRequired), "{err}");
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    assert!(server.accepts().is_empty(), "{:?}", server.accepts());
}

#[tokio::test]
async fn back_to_back_free_function_scans_share_no_connection() {
    let server = RawServer::start(ollama()).await;
    let providers = ollama_on([server.addr.port()]);
    let first = scan(&providers, loopback()).await.unwrap();
    let after_first: HashSet<_> = server.accepts().into_iter().collect();
    assert!(!after_first.is_empty());
    let second = scan(&providers, loopback()).await.unwrap();
    assert_eq!(first, second);
    let all = server.accepts();
    // Every connection of the second scan is a new one: nothing was pooled across scans.
    let fresh: Vec<_> = all.iter().filter(|p| !after_first.contains(p)).collect();
    assert!(
        fresh.len() >= after_first.len(),
        "the second scan reused a connection: first {after_first:?}, all {all:?}"
    );
}

#[tokio::test]
async fn out_of_scope_after_resolution_is_an_error_and_never_an_empty_list() {
    let err = scan(
        &llm_discovery::Providers::builtin(),
        "8.8.8.8".parse::<llm_discovery::Targets>().unwrap(),
    )
    .await
    .unwrap_err();
    assert!(matches!(err, ScanError::OutOfScope { .. }), "{err}");
}

/// Writes the events of a loopback scan as NDJSON for the TUI's tests. Only synthetic loopback data
/// is ever written, never anything from a real network. Run with `LLMD_WRITE_NDJSON=1`.
#[tokio::test]
#[ignore = "writes fixture files; run with LLMD_WRITE_NDJSON=1 --ignored"]
async fn write_the_tui_ndjson_from_a_loopback_scan() {
    if std::env::var_os("LLMD_WRITE_NDJSON").is_none() {
        return;
    }
    let server = RawServer::start(ollama()).await;
    let providers = ollama_on([server.addr.port()]);
    let mut stream = scan_stream_with(&providers, loopback(), &options()).unwrap();
    let events = drain(&mut stream).await;
    let lines: Vec<String> = events
        .iter()
        .map(|e| serde_json::to_string(e).unwrap())
        .collect();
    let dir =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../llm-discovery-tui/tests/data");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("loopback_scan.ndjson"), lines.join("\n") + "\n").unwrap();
}
