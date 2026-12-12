use std::time::Duration;

use serde_json::json;

use super::*;
use crate::credentials::{CredentialTier, Credentials, HostMatcher};
use crate::event::CredentialOutcome;
use crate::options::Limits;
use crate::pipeline::test_rig::{HOST, Rig, seen, target};
use crate::test_support::fake_transport::{Canned, Failure as Scripted, RouteBuilder};

async fn identify(rig: &Rig, t: &Target) -> IdentifyReport {
    identify_endpoint(&rig.env(), t, rig.host_ctx()).await
}

fn found(report: &IdentifyReport) -> &Identified {
    report.result.as_ref().expect("an endpoint was reported")
}

fn warnings(report: &IdentifyReport) -> Vec<&ScanWarning> {
    report
        .events
        .iter()
        .filter_map(|e| match e {
            ScanEvent::Warning(w) => Some(w),
            _ => None,
        })
        .collect()
}

fn count(rig: &Rig, path: &str) -> usize {
    rig.ft.requests().iter().filter(|r| r.path == path).count()
}

// ---- the common path -------------------------------------------------------------------------

#[tokio::test]
async fn ollama_on_its_port_is_identified_with_version_and_models() {
    let rig = Rig::new();
    rig.ollama(11434);
    let report = identify(&rig, &target(11434)).await;
    let got = found(&report);
    let ep = &got.endpoint;
    assert_eq!(ep.provider, Some(ProviderId::OLLAMA));
    assert_eq!(ep.provider_name.as_deref(), Some("Ollama"));
    assert_eq!(ep.version.as_deref(), Some("0.5.1"));
    assert_eq!(ep.base_url.as_str(), "http://10.0.0.5:11434/");
    assert_eq!(
        ep.openai_base_url.as_ref().map(Url::as_str),
        Some("http://10.0.0.5:11434/v1")
    );
    // A weak rule alone is Probable; both guards answered 404, so nothing is ambiguous.
    assert_eq!(ep.identification.confidence, Confidence::Probable);
    assert!(!ep.identification.ambiguous && ep.identification.alternatives.is_empty());
    assert_eq!(ep.auth, AuthStatus::NotRequired);
    assert_eq!(ep.tls, TlsStatus::None);
    assert_eq!(ep.source, Source::Target);

    let card = got.models.first().expect("one model");
    assert_eq!(card.id, "llama3.2:latest");
    assert_eq!(card.quantization.as_deref(), Some("Q4_K_M"));
    assert_eq!(card.parameter_size.as_deref(), Some("3.2B"));
    assert_eq!(card.size_bytes, Some(2_019_393_189));
    assert!(!card.enriched);
    assert!(!report.counters.budget_exhausted && !report.counters.deadline_hit);
}

#[tokio::test]
async fn the_version_is_on_the_event_and_the_event_comes_before_the_models() {
    let rig = Rig::new();
    rig.ollama(11434);
    let report = identify(&rig, &target(11434)).await;
    let mut events = report.events.iter();
    let Some(ScanEvent::ProviderIdentified { endpoint }) = events.next() else {
        panic!("the first event is ProviderIdentified: {:?}", report.events);
    };
    assert_eq!(endpoint.version.as_deref(), Some("0.5.1"));
    let Some(ScanEvent::ModelFound { model }) = events.next() else {
        panic!("then the models: {:?}", report.events);
    };
    assert_eq!(model.card.id, "llama3.2:latest");
    assert_eq!(model.endpoint.version.as_deref(), Some("0.5.1"));
    assert!(events.next().is_none());
}

#[tokio::test]
async fn a_shared_get_is_made_once_and_guard_requests_run_together() {
    let rig = Rig::new();
    rig.ollama(11434);
    identify(&rig, &target(11434)).await;
    // `/` serves the gate, Ollama's rule and SGLang's guard rule.
    assert_eq!(count(&rig, "/"), 1);
    // The guards' requests overlap (the fake yields between requests).
    assert!(rig.ft.peak_in_flight() >= 2, "{}", rig.ft.peak_in_flight());
}

#[tokio::test]
async fn an_affine_port_tries_its_own_provider_before_the_others() {
    let rig = Rig::new();
    rig.ollama(11434);
    identify(&rig, &target(11434)).await;
    let order = seen(&rig.ft);
    let at = |p: &str| order.iter().position(|r| r == &format!("Get {p}"));
    // Ollama's second check comes before any other provider's first check.
    assert!(
        at("/api/version") < at("/.well-known/serviceinfo"),
        "{order:?}"
    );
}

/// An LM Studio `/api/v1/models` body of at least `min_bytes`.
fn big_lm_studio_list(min_bytes: usize) -> serde_json::Value {
    let padding = "x".repeat(900);
    let mut models = Vec::new();
    let mut size = 0;
    let mut n = 0;
    while size < min_bytes {
        let model = json!({
            "key": format!("publisher/model-{n}"),
            "type": "llm",
            "display_name": format!("Model {n}"),
            "description": padding,
            "loaded_instances": [],
        });
        size += model.to_string().len();
        models.push(model);
        n += 1;
    }
    json!({ "models": models })
}

#[tokio::test]
async fn lm_studio_with_a_list_over_the_fingerprint_cap_is_still_identified() {
    // PR #18 review M2: both LM Studio rules read a model list. Fetched at the 64 KiB fingerprint
    // cap, a long list was `BodyTooLarge`, so the server was reported as generic OpenAI-compatible.
    let rig = Rig::new();
    let body = big_lm_studio_list(100 * 1024);
    assert!(body.to_string().len() >= 100 * 1024);
    rig.json(1234, "/api/v1/models", body);
    let report = identify(&rig, &target(1234)).await;
    let got = found(&report);
    assert_eq!(got.endpoint.provider, Some(ProviderId::LM_STUDIO));
    assert!(!got.models.is_empty());
    // The rule and the model-list fetch are one request, answered from the cache the second time.
    assert_eq!(count(&rig, "/api/v1/models"), 1);
    assert!(
        rig.ft
            .requests()
            .iter()
            .filter(|r| r.path == "/api/v1/models")
            .all(|r| r.class == BodyClass::List)
    );
}

#[tokio::test]
async fn an_unclaimed_port_runs_every_strong_rule_before_any_weak_rule() {
    let rig = Rig::new();
    rig.ollama(9999);
    let report = identify(&rig, &target(9999)).await;
    assert_eq!(found(&report).endpoint.provider, Some(ProviderId::OLLAMA));
    let order = seen(&rig.ft);
    let at = |p: &str| order.iter().position(|r| r == &format!("Get {p}"));
    // TabbyAPI's strong serviceinfo check precedes Ollama's weak `/api/version`.
    assert!(
        at("/.well-known/serviceinfo") < at("/api/version"),
        "{order:?}"
    );
}

#[tokio::test]
async fn an_unidentified_openai_compatible_server_gets_the_fallback() {
    let rig = Rig::new();
    rig.json(
        9999,
        "/v1/models",
        json!({"data": [{"id": "mine", "object": "model"}]}),
    );
    rig.get(9999, "/", Canned::text(200, "hi"));
    let report = identify(&rig, &target(9999)).await;
    let got = found(&report);
    assert_eq!(got.endpoint.provider, Some(ProviderId::OPENAI_COMPATIBLE));
    assert_eq!(got.endpoint.identification.confidence, Confidence::Probable);
    assert_eq!(got.models.len(), 1);
}

#[tokio::test]
async fn a_server_that_answers_but_matches_nothing_reports_no_endpoint() {
    let rig = Rig::new();
    rig.get(9999, "/", Canned::text(200, "<html>nginx</html>"));
    let report = identify(&rig, &target(9999)).await;
    assert_eq!(report.result.unwrap_err(), Ended::NotIdentified);
    assert!(report.events.is_empty());
}

#[tokio::test]
async fn the_endpoint_url_uses_the_host_name_and_brackets_ipv6() {
    let rig = Rig::new();
    rig.ft.route(
        RouteBuilder::get("gpu1", 11434, "/").respond(Canned::text(200, "Ollama is running")),
    );
    rig.ft.route(
        RouteBuilder::get("gpu1", 11434, "/api/version")
            .respond(Canned::json(200, json!({"version": "1"}))),
    );
    rig.ft.route(
        RouteBuilder::get("gpu1", 11434, "/api/tags")
            .respond(Canned::json(200, json!({"models": []}))),
    );
    let mut t = target(11434);
    t.host.hostname = Some("gpu1".into());
    let report = identify(&rig, &t).await;
    assert_eq!(
        found(&report).endpoint.base_url.as_str(),
        "http://gpu1:11434/"
    );

    let v6 = Origin {
        scheme: Scheme::Https,
        host: "::1".into(),
        port: 8443,
        pin: vec![],
    };
    assert_eq!(origin_url(&v6).unwrap().as_str(), "https://[::1]:8443/");
}

// ---- the liveness gate -----------------------------------------------------------------------

#[tokio::test]
async fn nothing_answering_ends_the_endpoint_after_one_request() {
    let rig = Rig::new();
    let report = identify(&rig, &target(11434)).await;
    assert_eq!(
        report.result.unwrap_err(),
        Ended::NoResponse(Failure::Connect(
            crate::http::transport::ConnectKind::Refused
        ))
    );
    assert_eq!(rig.ft.requests().len(), 1);
}

#[tokio::test]
async fn a_port_that_never_answers_costs_two_requests_at_most() {
    let rig = Rig::new();
    rig.ft
        .route(RouteBuilder::get(HOST, 8000, "/").latency(Duration::from_secs(600)));
    let report = identify(&rig, &target(8000)).await;
    assert_eq!(
        report.result.unwrap_err(),
        Ended::NoResponse(Failure::Timeout)
    );
    // One plain attempt and exactly one https attempt: 2 x identify_timeout, no endpoint.
    assert_eq!(rig.ft.requests().len(), 2);
    assert_eq!(report.counters.timed_out, 2);
}

#[tokio::test]
async fn memory_pressure_never_reads_as_a_closed_or_non_provider_endpoint() {
    let rig = Rig::new();
    rig.ft
        .route(RouteBuilder::get(HOST, 8000, "/").fail(Scripted::BudgetExhausted));
    let report = identify(&rig, &target(8000)).await;
    // Inconclusive: the endpoint is neither "nothing answered" nor "answered, not a provider".
    // Mapping this back to `Closed` would make a busy scan call a live provider absent.
    let ended = report.result.unwrap_err();
    assert!(
        !matches!(ended, Ended::NoResponse(_) | Ended::NotIdentified),
        "{ended:?}"
    );
    assert!(report.counters.budget_exhausted);
    // No https fallback was tried on pressure, and nothing was retried.
    assert_eq!(rig.ft.requests().len(), 1);
    // And it is visible: one warning names the endpoint and the stage.
    let warnings: Vec<&str> = report
        .events
        .iter()
        .filter_map(|e| match e {
            ScanEvent::Warning(w) => Some(w.kind()),
            _ => None,
        })
        .collect();
    assert_eq!(warnings, ["memory_budget_exhausted"]);
}

#[tokio::test]
async fn a_protocol_error_or_a_400_triggers_one_https_attempt() {
    let rig = Rig::new();
    rig.ft
        .route(RouteBuilder::get(HOST, 8000, "/").fail(Scripted::Protocol));
    let report = identify(&rig, &target(8000)).await;
    assert!(matches!(
        report.result,
        Err(Ended::NoResponse(Failure::Protocol))
    ));
    assert_eq!(rig.ft.requests().len(), 2);

    for status in [400, 426] {
        let rig = Rig::new();
        rig.get(8000, "/", Canned::status(status));
        let report = identify(&rig, &target(8000)).await;
        // The plain answer is kept when https gets nowhere better: it is an HTTP answer.
        assert_eq!(report.result.unwrap_err(), Ended::NotIdentified);
        assert_eq!(count(&rig, "/"), 2, "status {status}");
    }
}

#[tokio::test]
async fn an_explicit_scheme_or_port_443_disables_the_fallback() {
    let rig = Rig::new();
    rig.ft
        .route(RouteBuilder::get(HOST, 8000, "/").fail(Scripted::Protocol));
    let mut t = target(8000);
    t.scheme = Some(Scheme::Http);
    identify(&rig, &t).await;
    assert_eq!(rig.ft.requests().len(), 1);

    let rig = Rig::new();
    rig.ft
        .route(RouteBuilder::get(HOST, 443, "/").fail(Scripted::Protocol));
    identify(&rig, &target(443)).await;
    assert_eq!(rig.ft.requests().len(), 1);
}

#[tokio::test]
async fn a_tls_failure_reports_an_unidentified_endpoint_and_stops() {
    let rig = Rig::new();
    rig.ft
        .route(RouteBuilder::get(HOST, 8443, "/").fail(Scripted::Tls(TlsFailure::UnknownIssuer)));
    let mut t = target(8443);
    t.scheme = Some(Scheme::Https);
    let report = identify(&rig, &t).await;
    let ep = &found(&report).endpoint;
    assert_eq!(ep.provider, None);
    assert_eq!(ep.identification.confidence, Confidence::Unidentified);
    assert!(matches!(ep.tls, TlsStatus::Failed { .. }));
    assert_eq!(ep.base_url.as_str(), "https://10.0.0.5:8443/");
    let w = warnings(&report);
    assert!(
        matches!(w.as_slice(), [ScanWarning::TlsFailed { reason, .. }] if reason.contains("not trusted")),
        "{w:?}"
    );
    // No further requests, so no credentials went anywhere.
    assert_eq!(rig.ft.requests().len(), 1);
}

#[tokio::test]
async fn a_tls_failure_on_the_https_fallback_is_reported_too() {
    let rig = Rig::new();
    // Plain http gets a 400, so https is tried and fails verification.
    rig.ft
        .route(RouteBuilder::get(HOST, 8000, "/").fail(Scripted::Protocol));
    let first = identify(&rig, &target(8000)).await;
    assert!(first.result.is_err());

    let rig = Rig::new();
    rig.ft
        .route(RouteBuilder::get(HOST, 8000, "/").fail(Scripted::Tls(TlsFailure::Expired)));
    let report = identify(&rig, &target(8000)).await;
    assert!(matches!(
        found(&report).endpoint.tls,
        TlsStatus::Failed { .. }
    ));
}

// ---- bounds ----------------------------------------------------------------------------------

#[tokio::test]
async fn an_exhausted_budget_makes_outcomes_unknown_and_is_counted() {
    let mut rig = Rig::new();
    rig.options.limits = Limits::default().identify_request_budget(3).retries(0);
    rig.ollama(11434);
    let report = identify(&rig, &target(11434)).await;
    // The gate, Ollama's second check and one guard request spend the budget; every later
    // request is refused before it is sent, and an unjudged guard makes the answer ambiguous.
    assert!(report.counters.budget_exhausted);
    assert_eq!(report.counters.requests, 3);
    assert_eq!(rig.ft.requests().len(), 3);
    let got = found(&report);
    assert!(got.endpoint.identification.ambiguous);
    assert_eq!(got.endpoint.identification.confidence, Confidence::Probable);
    // The version was already in the cache, so it still resolves; the model list cannot be asked.
    assert_eq!(got.endpoint.version.as_deref(), Some("0.5.1"));
    assert!(got.models.is_empty());
}

#[tokio::test]
async fn the_deadline_ends_the_endpoint_with_a_deadline_error() {
    let mut rig = Rig::new();
    rig.options.identify_deadline = Duration::from_millis(40);
    rig.ft
        .route(RouteBuilder::get(HOST, 8000, "/").fail(Scripted::Emfile));
    let report = identify(&rig, &target(8000)).await;
    assert_eq!(report.result.as_ref().unwrap_err(), &Ended::Deadline);
    assert!(report.counters.deadline_hit);
    let w = warnings(&report);
    assert!(
        matches!(w.as_slice(), [ScanWarning::EndpointError { stage: Capability::Identify, message, .. }] if message == "deadline"),
        "{w:?}"
    );
}

#[tokio::test]
async fn a_cancelled_scan_ends_without_a_request() {
    let rig = Rig::new();
    rig.ollama(11434);
    rig.cancel.cancel();
    let report = identify(&rig, &target(11434)).await;
    assert_eq!(report.result.unwrap_err(), Ended::Cancelled);
    assert!(rig.ft.requests().is_empty());
}

// ---- guards ----------------------------------------------------------------------------------

fn kobold_serviceinfo(rig: &Rig, port: u16) {
    rig.json(
        port,
        "/.well-known/serviceinfo",
        json!({"software": {"name": "KoboldCpp"}}),
    );
}

#[tokio::test]
async fn an_enabled_guard_that_matches_replaces_the_provider() {
    let rig = Rig::new();
    rig.ollama(11434);
    kobold_serviceinfo(&rig, 11434);
    let report = identify(&rig, &target(11434)).await;
    let ep = &found(&report).endpoint;
    assert_eq!(ep.provider, Some(ProviderId::KOBOLDCPP));
    assert_eq!(ep.identification.confidence, Confidence::Confirmed);
}

#[tokio::test]
async fn a_disabled_guard_that_matches_suppresses_the_endpoint() {
    let mut rig = Rig::new();
    rig.providers = Providers::builtin().without(ProviderId::KOBOLDCPP).unwrap();
    rig.ollama(11434);
    kobold_serviceinfo(&rig, 11434);
    let report = identify(&rig, &target(11434)).await;
    assert_eq!(
        report.result.unwrap_err(),
        Ended::Suppressed(ProviderId::KOBOLDCPP)
    );
    assert!(report.events.is_empty());
}

#[tokio::test]
async fn a_blocked_guard_makes_the_identification_ambiguous() {
    let rig = Rig::new();
    rig.ollama(11434);
    rig.get(11434, "/.well-known/serviceinfo", Canned::status(401));
    let report = identify(&rig, &target(11434)).await;
    let ident = &found(&report).endpoint.identification;
    assert_eq!(ident.confidence, Confidence::Probable);
    assert!(ident.ambiguous);
    assert_eq!(ident.alternatives, vec![ProviderId::KOBOLDCPP]);
}

#[tokio::test]
async fn an_unknown_guard_makes_the_identification_ambiguous() {
    let rig = Rig::new();
    rig.ollama(11434);
    rig.ft
        .route(RouteBuilder::get(HOST, 11434, "/.well-known/serviceinfo").fail(Scripted::Protocol));
    let report = identify(&rig, &target(11434)).await;
    let ident = &found(&report).endpoint.identification;
    assert!(ident.ambiguous && ident.alternatives.contains(&ProviderId::KOBOLDCPP));
}

#[tokio::test]
async fn a_strong_match_with_no_doubt_is_confirmed() {
    let rig = Rig::new();
    rig.get(8080, "/", Canned::text(200, "ok"));
    rig.json(
        8080,
        "/info",
        json!({"router": "text-generation-router", "version": "3.0.1"}),
    );
    rig.json(8080, "/v1/models", json!({"data": [{"id": "tgi-model"}]}));
    let report = identify(&rig, &target(8080)).await;
    let ep = &found(&report).endpoint;
    assert_eq!(ep.provider, Some(ProviderId::TGI));
    assert_eq!(ep.identification.confidence, Confidence::Confirmed);
    assert_eq!(ep.version.as_deref(), Some("3.0.1"));
}

// ---- model lists -----------------------------------------------------------------------------

fn tgi(rig: &Rig) {
    rig.get(8080, "/", Canned::text(200, "ok"));
    rig.json(8080, "/info", json!({"router": "text-generation-router"}));
}

#[tokio::test]
async fn the_first_list_with_an_array_wins_and_later_ones_are_not_asked() {
    let rig = Rig::new();
    // llama.cpp lists `/models` first, then `/v1/models`.
    rig.get(8080, "/", Canned::text(200, "ok"));
    rig.get(
        8080,
        "/health",
        Canned::json(200, json!({"status": "ok"})).header("Server", "llama.cpp"),
    );
    rig.json(
        8080,
        "/models",
        json!({"data": [{"id": "from-models", "status": {"value": "loaded"}}]}),
    );
    rig.json(8080, "/v1/models", json!({"data": [{"id": "from-v1"}]}));
    let report = identify(&rig, &target(8080)).await;
    let got = found(&report);
    assert_eq!(got.endpoint.provider, Some(ProviderId::LLAMA_CPP));
    assert_eq!(
        got.models.iter().map(|m| m.id.as_str()).collect::<Vec<_>>(),
        ["from-models"]
    );
    assert_eq!(
        got.models.first().map(|m| m.load_state),
        Some(LoadState::Loaded)
    );
}

#[tokio::test]
async fn a_list_that_is_not_an_array_falls_through_to_the_next() {
    let rig = Rig::new();
    rig.get(8080, "/", Canned::text(200, "ok"));
    rig.get(
        8080,
        "/health",
        Canned::json(200, json!({"status": "ok"})).header("Server", "llama.cpp"),
    );
    rig.json(8080, "/models", json!({"data": "nope"}));
    rig.json(8080, "/v1/models", json!({"data": [{"id": "from-v1"}]}));
    let report = identify(&rig, &target(8080)).await;
    assert_eq!(
        found(&report)
            .models
            .iter()
            .map(|m| m.id.as_str())
            .collect::<Vec<_>>(),
        ["from-v1"]
    );
}

#[tokio::test]
async fn too_many_models_are_truncated_and_bad_ids_are_dropped_with_warnings() {
    let mut rig = Rig::new();
    rig.options.limits = Limits::default().max_models_per_endpoint(2);
    tgi(&rig);
    rig.json(
        8080,
        "/v1/models",
        json!({"data": [{"id": "a"}, {"id": "bad\u{202e}id"}, {"id": "b"}, {"id": "c"}, {"id": ""}]}),
    );
    let report = identify(&rig, &target(8080)).await;
    assert_eq!(
        found(&report)
            .models
            .iter()
            .map(|m| m.id.as_str())
            .collect::<Vec<_>>(),
        ["a", "b"]
    );
    let w = warnings(&report);
    assert!(
        w.iter()
            .any(|w| matches!(w, ScanWarning::ModelsTruncated { kept: 2, .. })),
        "{w:?}"
    );
    assert!(
        w.iter()
            .any(|w| matches!(w, ScanWarning::ModelsDropped { count: 1, .. })),
        "{w:?}"
    );
}

#[tokio::test]
async fn duplicate_ids_collapse_and_model_ids_keep_their_exact_text() {
    let rig = Rig::new();
    tgi(&rig);
    rig.json(
        8080,
        "/v1/models",
        json!({"data": [{"id": "org/model:Q4"}, {"id": "org/model:Q4"}, {"id": "ORG/Model:q4"}]}),
    );
    let report = identify(&rig, &target(8080)).await;
    assert_eq!(
        found(&report)
            .models
            .iter()
            .map(|m| m.id.as_str())
            .collect::<Vec<_>>(),
        ["org/model:Q4", "ORG/Model:q4"]
    );
}

// ---- the KoboldCpp auth hint -----------------------------------------------------------------

fn kobold(rig: &Rig, protected: serde_json::Value) {
    kobold_serviceinfo(rig, 5001);
    rig.get(5001, "/", Canned::text(200, "ok"));
    rig.json(
        5001,
        "/api/extra/version",
        json!({"result": "KoboldCpp", "version": "1.80", "protected": protected}),
    );
    rig.json(
        5001,
        "/v1/models",
        json!({"data": [{"id": "koboldcpp/model"}]}),
    );
}

#[tokio::test]
async fn protected_koboldcpp_is_auth_required_although_every_get_succeeds() {
    let rig = Rig::new();
    kobold(&rig, json!(true));
    let report = identify(&rig, &target(5001)).await;
    let got = found(&report);
    assert_eq!(got.endpoint.provider, Some(ProviderId::KOBOLDCPP));
    assert_eq!(got.endpoint.auth, AuthStatus::Required);
    assert_eq!(got.endpoint.version.as_deref(), Some("1.80"));
    // The models were listed anyway: the GETs are open.
    assert_eq!(got.models.len(), 1);
    // The flag rides on ProviderIdentified, so the stream shows it before any model.
    assert!(matches!(
        report.events.first(),
        Some(ScanEvent::ProviderIdentified { endpoint }) if endpoint.auth == AuthStatus::Required
    ));
}

#[tokio::test]
async fn an_unprotected_koboldcpp_needs_no_credentials() {
    for flag in [json!(false), json!("true"), json!(1)] {
        let rig = Rig::new();
        kobold(&rig, flag.clone());
        let report = identify(&rig, &target(5001)).await;
        // `"true"` and `1` are not `true`: the comparison is strict, as in `JsonEquals`.
        assert_eq!(
            found(&report).endpoint.auth,
            AuthStatus::NotRequired,
            "{flag}"
        );
    }
}

#[tokio::test]
async fn the_auth_hint_reads_the_cached_version_response() {
    let rig = Rig::new();
    kobold(&rig, json!(true));
    identify(&rig, &target(5001)).await;
    // The rule, the version source and the hint all read the same response.
    assert_eq!(count(&rig, "/api/extra/version"), 1);
}

// ---- the credential path ---------------------------------------------------------------------

fn gated_litellm(rig: &Rig, secret: &Credential) {
    rig.get(4000, "/", Canned::text(200, "ok"));
    rig.ft.route(
        RouteBuilder::get(HOST, 4000, "/health/liveliness")
            .requires(secret)
            .respond(Canned::json(200, json!("I'm alive!"))),
    );
    rig.ft.route(
        RouteBuilder::get(HOST, 4000, "/v1/models")
            .requires(secret)
            .respond(Canned::json(200, json!({"data": [{"id": "gpt-x"}]}))),
    );
}

#[tokio::test]
async fn a_blocked_port_guess_without_credentials_is_auth_required() {
    let rig = Rig::new();
    gated_litellm(&rig, &Credential::bearer("tok-test"));
    let report = identify(&rig, &target(4000)).await;
    let got = found(&report);
    assert_eq!(got.endpoint.provider, Some(ProviderId::LITELLM));
    assert_eq!(
        got.endpoint.identification.confidence,
        Confidence::PortGuess
    );
    assert_eq!(got.endpoint.auth, AuthStatus::Required);
    assert!(got.models.is_empty() && got.credential.is_none());
    assert!(rig.ft.requests().iter().all(|r| r.auth.is_none()));
}

#[tokio::test]
async fn a_blocked_port_with_no_affinity_reports_no_provider() {
    let rig = Rig::new();
    rig.get(9999, "/", Canned::text(200, "ok"));
    rig.get(9999, "/v1/models", Canned::status(401));
    let report = identify(&rig, &target(9999)).await;
    let ep = &found(&report).endpoint;
    assert_eq!(ep.provider, None);
    assert_eq!(ep.auth, AuthStatus::Required);
    assert_eq!(ep.identification.confidence, Confidence::Unidentified);
}

#[tokio::test]
async fn a_challenge_with_a_credential_retries_authenticated_and_keeps_the_session() {
    let secret = Credential::bearer("tok-test");
    let mut rig = Rig::new();
    rig.options.credentials = Credentials::bearer("tok-test");
    gated_litellm(&rig, &secret);
    let report = identify(&rig, &target(4000)).await;
    let got = found(&report);
    assert_eq!(got.endpoint.provider, Some(ProviderId::LITELLM));
    assert_eq!(got.endpoint.auth, AuthStatus::Authenticated);
    assert_eq!(got.models.len(), 1);
    assert!(got.credential.is_some());
    // A rule that matched only with a credential is not public, so the Provider tier stays off.
    assert!(
        warnings(&report).iter().any(|w| matches!(
            w,
            ScanWarning::CredentialPresented {
                outcome: CredentialOutcome::Authenticated,
                plaintext: true,
                ..
            }
        )),
        "{:?}",
        report.events
    );
    // The first request to the gated path carried no credential: it was challenge-only.
    let gated: Vec<_> = rig
        .ft
        .requests()
        .into_iter()
        .filter(|r| r.path == "/health/liveliness")
        .collect();
    assert!(gated.first().is_some_and(|r| r.auth.is_none()));
    assert!(gated.iter().any(|r| r.auth.is_some()));
}

#[tokio::test]
async fn a_rejected_credential_is_reported_and_not_repeated() {
    let mut rig = Rig::new();
    rig.options.credentials = Credentials::bearer("wrong-tok");
    gated_litellm(&rig, &Credential::bearer("tok-test"));
    let report = identify(&rig, &target(4000)).await;
    let ep = &found(&report).endpoint;
    assert_eq!(ep.auth, AuthStatus::Rejected);
    assert!(warnings(&report).iter().any(|w| matches!(
        w,
        ScanWarning::CredentialPresented {
            outcome: CredentialOutcome::Rejected,
            ..
        }
    )));
    // The blocked providers' rules run once with the credential: no path is sent twice.
    let authed: Vec<String> = rig
        .ft
        .requests()
        .iter()
        .filter(|r| r.auth.is_some())
        .map(|r| r.path.clone())
        .collect();
    let unique: std::collections::BTreeSet<_> = authed.iter().collect();
    assert!(
        !authed.is_empty() && authed.len() == unique.len(),
        "{authed:?}"
    );
}

#[tokio::test]
async fn a_cached_hint_never_gets_a_credential() {
    let mut rig = Rig::new();
    rig.options.credentials = Credentials::bearer("tok-test");
    gated_litellm(&rig, &Credential::bearer("tok-test"));
    let mut t = target(4000);
    t.hint_kind = HintKind::Cached;
    let report = identify(&rig, &t).await;
    assert_eq!(found(&report).endpoint.auth, AuthStatus::Required);
    assert!(rig.ft.requests().iter().all(|r| r.auth.is_none()));
}

#[tokio::test]
async fn an_out_of_scope_endpoint_never_gets_a_global_credential() {
    let mut rig = Rig::new();
    rig.options.credentials = Credentials::bearer("tok-test");
    gated_litellm(&rig, &Credential::bearer("tok-test"));
    let mut t = target(4000);
    t.in_scope = false;
    let report = identify(&rig, &t).await;
    assert_eq!(found(&report).endpoint.auth, AuthStatus::Required);
    assert!(rig.ft.requests().iter().all(|r| r.auth.is_none()));
}

#[tokio::test]
async fn a_challenged_model_list_follows_the_credential_rules() {
    // The provider is identified without credentials; only its model list is gated.
    let secret = Credential::bearer("tok-test");
    let build = |creds: Credentials| {
        let mut rig = Rig::new();
        rig.options.credentials = creds;
        tgi(&rig);
        rig.ft.route(
            RouteBuilder::get(HOST, 8080, "/v1/models")
                .requires(&secret)
                .respond(Canned::json(200, json!({"data": [{"id": "gated"}]}))),
        );
        rig
    };

    let rig = build(Credentials::new());
    let report = identify(&rig, &target(8080)).await;
    let got = found(&report);
    assert_eq!(got.endpoint.auth, AuthStatus::Required);
    assert!(got.models.is_empty());

    // The `/info` rule is public, so the Provider tier is eligible for a Confirmed match.
    let rig =
        build(Credentials::new().for_provider(ProviderId::TGI, Credential::bearer("tok-test")));
    let report = identify(&rig, &target(8080)).await;
    let got = found(&report);
    assert_eq!(got.endpoint.auth, AuthStatus::Authenticated);
    assert_eq!(got.models.len(), 1);
}

fn presentations(report: &IdentifyReport) -> Vec<CredentialOutcome> {
    report
        .events
        .iter()
        .filter_map(|e| match e {
            ScanEvent::Warning(ScanWarning::CredentialPresented { outcome, .. }) => Some(*outcome),
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn an_inconclusive_authenticated_list_is_reported_once_and_never_resent() {
    // llama.cpp has two model lists; both want the credential, and the first one errors with it.
    let secret = Credential::bearer("tok-test");
    let mut rig = Rig::new();
    rig.options.credentials = Credentials::bearer("tok-test");
    rig.get(
        8080,
        "/health",
        Canned::json(200, json!({"status": "ok"})).header("Server", "llama.cpp"),
    );
    rig.get(8080, "/", Canned::text(200, "ok"));
    for (path, canned) in [
        ("/models", Canned::status(500)),
        (
            "/v1/models",
            Canned::json(200, json!({"data": [{"id": "m"}]})),
        ),
    ] {
        rig.ft.route(
            RouteBuilder::get(HOST, 8080, path)
                .requires(&secret)
                .respond(canned),
        );
    }
    let report = identify(&rig, &target(8080)).await;
    let got = found(&report);
    assert_eq!(got.endpoint.provider, Some(ProviderId::LLAMA_CPP));
    assert_eq!(got.endpoint.auth, AuthStatus::Required);
    assert!(got.models.is_empty());
    // One presentation, reported once, and the credential never went to the second list.
    assert_eq!(presentations(&report), [CredentialOutcome::Rejected]);
    let authed: Vec<String> = rig
        .ft
        .requests()
        .into_iter()
        .filter(|r| r.auth.is_some())
        .map(|r| r.path)
        .collect();
    assert_eq!(authed, ["/models"], "{authed:?}");
}

#[tokio::test]
async fn a_credential_sent_on_the_auth_path_is_reported_even_when_nothing_is_identified() {
    let secret = Credential::bearer("tok-test");
    let mut rig = Rig::new();
    rig.options.credentials = Credentials::bearer("tok-test");
    rig.get(4000, "/", Canned::text(200, "ok"));
    for path in ["/health/liveliness", "/v1/models"] {
        // Blocked without the credential, an ordinary 404 with it.
        rig.ft.route(
            RouteBuilder::get(HOST, 4000, path)
                .requires(&secret)
                .respond(Canned::status(404)),
        );
    }
    let report = identify(&rig, &target(4000)).await;
    assert_eq!(report.result.as_ref().unwrap_err(), &Ended::NotIdentified);
    assert!(rig.ft.requests().iter().any(|r| r.auth.is_some()));
    assert_eq!(presentations(&report), [CredentialOutcome::Rejected]);
}

#[tokio::test]
async fn a_hint_request_that_is_itself_challenged_means_auth_required() {
    for status in [401, 403] {
        let rig = Rig::new();
        kobold_serviceinfo(&rig, 5001);
        rig.get(5001, "/", Canned::text(200, "ok"));
        rig.get(5001, "/api/extra/version", Canned::status(status));
        rig.json(
            5001,
            "/v1/models",
            json!({"data": [{"id": "koboldcpp/model"}]}),
        );
        let report = identify(&rig, &target(5001)).await;
        let got = found(&report);
        assert_eq!(
            got.endpoint.provider,
            Some(ProviderId::KOBOLDCPP),
            "{status}"
        );
        assert_eq!(got.endpoint.auth, AuthStatus::Required, "{status}");
        assert_eq!(got.models.len(), 1);
    }
}

// ---- helpers ---------------------------------------------------------------------------------

#[test]
fn tls_reasons_are_short_and_sanitized() {
    assert!(tls_reason(&TlsFailure::NameMismatch).contains("host name"));
    assert!(tls_reason(&TlsFailure::Expired).contains("expired"));
    let hostile = tls_reason(&TlsFailure::Other(format!(
        "bad\u{202e}cert{}",
        "x".repeat(2000)
    )));
    assert!(!hostile.contains('\u{202e}'));
    assert!(hostile.len() <= 1100, "{}", hostile.len());
}

#[test]
fn dsl_requests_become_transport_requests() {
    let get = request_spec(&Request::get("/a"));
    assert_eq!(
        (get.method, get.path.as_str(), get.body.as_ref()),
        (Method::Get, "/a", None)
    );
    let post = request_spec(&Request::post_json("/b", json!({"k": 1})));
    assert_eq!(post.method, Method::PostJson);
    assert_eq!(post.body.as_deref(), Some(br#"{"k":1}"#.as_slice()));
}

#[tokio::test]
async fn a_transport_error_after_the_credential_went_out_is_reported_once_and_never_resent() {
    // The credential is sent to the gated list and the connection then fails: that is as
    // inconclusive as a 500, so it is one Rejected presentation and the key is not sent again.
    let secret = Credential::bearer("tok-test");
    let mut rig = Rig::new();
    rig.options.credentials = Credentials::bearer("tok-test");
    rig.options.limits = Limits::default().retries(0);
    rig.get(
        8080,
        "/health",
        Canned::json(200, json!({"status": "ok"})).header("Server", "llama.cpp"),
    );
    rig.get(8080, "/", Canned::text(200, "ok"));
    rig.ft.route(
        RouteBuilder::get(HOST, 8080, "/models")
            .requires(&secret)
            .fail(Scripted::Protocol),
    );
    rig.ft.route(
        RouteBuilder::get(HOST, 8080, "/v1/models")
            .requires(&secret)
            .respond(Canned::json(200, json!({"data": [{"id": "m"}]}))),
    );
    let report = identify(&rig, &target(8080)).await;
    let got = found(&report);
    assert_eq!(got.endpoint.auth, AuthStatus::Required);
    assert!(got.models.is_empty());
    assert_eq!(presentations(&report), [CredentialOutcome::Rejected]);
    let authed: Vec<String> = rig
        .ft
        .requests()
        .into_iter()
        .filter(|r| r.auth.is_some())
        .map(|r| r.path)
        .collect();
    assert_eq!(authed, ["/models"], "{authed:?}");
}

// ---- The credential tier the scan used (D57) ----

/// Builds the credentials for one tier from a credential.
type TierCredentials = fn(Credential) -> Credentials;

fn net(cidr: &str) -> HostMatcher {
    HostMatcher::Net(cidr.parse().expect("cidr"))
}

#[tokio::test]
async fn every_programmatic_tier_is_recorded_for_authenticated_and_rejected() {
    let cases: [(CredentialTier, TierCredentials); 4] = [
        (CredentialTier::Endpoint, |c| {
            Credentials::new().for_host(
                HostMatcher::Endpoint {
                    host: HOST.to_owned(),
                    port: 4000,
                },
                c,
            )
        }),
        (CredentialTier::Host, |c| {
            Credentials::new().for_host(HostMatcher::Host(HOST.to_owned()), c)
        }),
        (CredentialTier::Net, |c| {
            Credentials::new().for_host(net("10.0.0.0/8"), c)
        }),
        (CredentialTier::Global, |c| Credentials::new().global(c)),
    ];
    for (tier, credentials) in cases {
        for (offered, auth) in [
            ("tok-test", AuthStatus::Authenticated),
            ("wrong-tok", AuthStatus::Rejected),
        ] {
            let mut rig = Rig::new();
            rig.options.credentials = credentials(Credential::bearer(offered));
            gated_litellm(&rig, &Credential::bearer("tok-test"));
            let report = identify(&rig, &target(4000)).await;
            let ep = &found(&report).endpoint;
            assert_eq!(ep.auth, auth, "{tier:?}");
            assert_eq!(ep.credential_tier, Some(tier), "{tier:?} {auth:?}");
        }
    }
}

#[tokio::test]
async fn the_provider_tier_is_recorded_when_a_public_endpoint_gates_its_model_list() {
    for (offered, auth) in [
        ("tok-test", AuthStatus::Authenticated),
        ("wrong-tok", AuthStatus::Rejected),
    ] {
        let secret = Credential::bearer("tok-test");
        let mut rig = Rig::new();
        rig.options.credentials =
            Credentials::new().for_provider(ProviderId::OLLAMA, Credential::bearer(offered));
        rig.get(11434, "/", Canned::text(200, "Ollama is running"));
        rig.json(11434, "/api/version", json!({"version": "0.5.1"}));
        rig.ft.route(
            RouteBuilder::get(HOST, 11434, "/api/tags")
                .requires(&secret)
                .respond(Canned::json(200, json!({"models": [{"name": "m"}]}))),
        );
        let report = identify(&rig, &target(11434)).await;
        let ep = &found(&report).endpoint;
        assert_eq!(ep.auth, auth);
        assert_eq!(
            ep.credential_tier,
            Some(CredentialTier::Provider),
            "{auth:?}"
        );
    }
}

#[tokio::test]
async fn open_required_and_inconclusive_endpoints_record_no_tier() {
    // NotRequired.
    let rig = Rig::new();
    rig.get(9999, "/", Canned::text(200, "ok"));
    rig.get(
        9999,
        "/v1/models",
        Canned::json(200, json!({"data": [{"id": "m"}]})),
    );
    let report = identify(&rig, &target(9999)).await;
    let ep = &found(&report).endpoint;
    assert_eq!(ep.auth, AuthStatus::NotRequired);
    assert_eq!(ep.credential_tier, None);
    // Required: gated, and no credential to offer.
    let rig = Rig::new();
    gated_litellm(&rig, &Credential::bearer("tok-test"));
    let report = identify(&rig, &target(4000)).await;
    let ep = &found(&report).endpoint;
    assert_eq!(ep.auth, AuthStatus::Required);
    assert_eq!(ep.credential_tier, None);
}

/// A gated LiteLLM on port 4000 scanned with a hint for `hinted`: the auth path guesses `hinted`, and the
/// re-search with that provider's key settles on LiteLLM.
async fn gated_litellm_with_provider_key(hinted: ProviderId) -> (IdentifyReport, Rig) {
    let secret = Credential::bearer("tok-test");
    let mut rig = Rig::new();
    rig.options.credentials = Credentials::new()
        .for_provider(hinted.clone(), Credential::bearer("tok-test"))
        .allow_provider_key_on_port_guess(hinted.clone());
    gated_litellm(&rig, &secret);
    let mut scan_target = target(4000);
    scan_target.provider_hint = Some(hinted);
    let report = identify(&rig, &scan_target).await;
    (report, rig)
}

#[tokio::test]
async fn a_provider_key_for_a_guess_that_settles_on_another_provider_records_no_tier() {
    let (report, rig) = gated_litellm_with_provider_key(ProviderId::VLLM).await;
    let ep = &found(&report).endpoint;
    assert_eq!(ep.provider, Some(ProviderId::LITELLM), "settled on LiteLLM");
    assert_eq!(ep.auth, AuthStatus::Authenticated);
    assert!(
        rig.ft.requests().iter().any(|r| r.auth.is_some()),
        "the guessed provider's key went out during the scan"
    );
    // The tier would name LiteLLM's variable for a key that was the vLLM one: a record must not say so.
    assert_eq!(ep.credential_tier, None);
}

#[tokio::test]
async fn a_provider_key_for_a_guess_that_settles_on_the_same_provider_keeps_the_tier() {
    let (report, _rig) = gated_litellm_with_provider_key(ProviderId::LITELLM).await;
    let ep = &found(&report).endpoint;
    assert_eq!(ep.provider, Some(ProviderId::LITELLM));
    assert_eq!(ep.auth, AuthStatus::Authenticated);
    assert_eq!(ep.credential_tier, Some(CredentialTier::Provider));
}

#[tokio::test]
async fn a_global_key_keeps_its_tier_whichever_provider_the_guess_settles_on() {
    let secret = Credential::bearer("tok-test");
    let mut rig = Rig::new();
    rig.options.credentials = Credentials::new().global(Credential::bearer("tok-test"));
    gated_litellm(&rig, &secret);
    let mut scan_target = target(4000);
    scan_target.provider_hint = Some(ProviderId::VLLM);
    let report = identify(&rig, &scan_target).await;
    let ep = &found(&report).endpoint;
    assert_eq!(ep.auth, AuthStatus::Authenticated);
    assert_eq!(ep.credential_tier, Some(CredentialTier::Global));
}

#[tokio::test]
async fn an_inconclusive_answer_to_an_offered_key_records_no_tier() {
    let secret = Credential::bearer("tok-test");
    let mut rig = Rig::new();
    rig.options.credentials = Credentials::bearer("tok-test");
    rig.options.limits = Limits::default().retries(0);
    rig.get(
        8080,
        "/health",
        Canned::json(200, json!({"status": "ok"})).header("Server", "llama.cpp"),
    );
    rig.get(8080, "/", Canned::text(200, "ok"));
    rig.ft.route(
        RouteBuilder::get(HOST, 8080, "/models")
            .requires(&secret)
            .fail(Scripted::Protocol),
    );
    let report = identify(&rig, &target(8080)).await;
    let ep = &found(&report).endpoint;
    assert_eq!(ep.auth, AuthStatus::Required);
    assert_eq!(ep.credential_tier, None);
}
