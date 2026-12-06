use std::fmt::Write as _;
use std::time::Duration;

use serde_json::json;

use super::*;
use crate::credentials::{Credential, Credentials};
use crate::http::transport::TlsFailure;
use crate::pipeline::test_rig::{HOST, Rig};
use crate::provider::ProviderId;
use crate::target::resolve::fake::FakeResolver;
use crate::test_support::fake_transport::{Canned, Failure as Scripted, RouteBuilder};

fn no_dns() -> FakeResolver {
    FakeResolver::with(&[])
}

async fn probe(rig: &Rig, input: &str) -> Result<ProbeReport, ProbeError> {
    probe_url(&rig.env(), &no_dns(), input).await
}

fn gated_litellm(rig: &Rig) {
    let secret = Credential::bearer("tok-test");
    rig.get(4000, "/", Canned::text(200, "ok"));
    rig.ft.route(
        RouteBuilder::get(HOST, 4000, "/health/liveliness")
            .requires(&secret)
            .respond(Canned::json(200, json!("I'm alive!"))),
    );
    rig.ft.route(
        RouteBuilder::get(HOST, 4000, "/v1/models")
            .requires(&secret)
            .respond(Canned::json(200, json!({"data": [{"id": "gpt-x"}]}))),
    );
}

// ---- parsing ---------------------------------------------------------------------------------

fn parsed(input: &str) -> ParsedProbe {
    parse_probe_url(input).unwrap_or_else(|e| panic!("{input}: {e}"))
}

fn rejected(input: &str) -> (String, &'static str) {
    match parse_probe_url(input) {
        Err(ProbeError::InvalidUrl { input, reason }) => (input, reason),
        other => panic!("{input}: {other:?}"),
    }
}

#[test]
fn both_documented_forms_parse() {
    let p = parsed("http://192.168.1.20:11434");
    assert_eq!(
        p.host,
        Host::<String>::Ipv4("192.168.1.20".parse().unwrap())
    );
    assert_eq!(
        (p.port, p.scheme, p.stripped_path),
        (11434, Some(Scheme::Http), None)
    );

    let p = parsed("https://gpu1.lan");
    assert_eq!(p.host, Host::Domain("gpu1.lan".to_owned()));
    assert_eq!((p.port, p.scheme), (443, Some(Scheme::Https)));

    let p = parsed("http://gpu1");
    assert_eq!(p.port, 80);

    // `host:port` is http with the https fallback left open: no explicit scheme.
    let p = parsed("gpu1:8000");
    assert_eq!((p.port, p.scheme), (8000, None));
    let p = parsed("10.0.0.5:80");
    assert_eq!((p.port, p.scheme), (80, None));
    let p = parsed("[::1]:11434");
    assert_eq!(p.host, Host::<String>::Ipv6("::1".parse().unwrap()));
    assert_eq!(p.port, 11434);
    let p = parsed("  http://10.0.0.5:8000/  ");
    assert_eq!(p.stripped_path, None);
}

#[test]
fn a_path_is_recorded_and_ignored() {
    let p = parsed("http://10.0.0.5:8000/v1/chat/completions");
    assert_eq!(p.stripped_path.as_deref(), Some("/v1/chat/completions"));
    assert_eq!(p.port, 8000);
}

#[test]
fn everything_else_is_rejected_with_a_reason() {
    assert_eq!(rejected("").1, "the URL is empty");
    assert_eq!(rejected("   ").1, "the URL is empty");
    assert!(
        rejected("ftp://10.0.0.5:21")
            .1
            .contains("only http and https")
    );
    assert!(
        rejected("ws://10.0.0.5:21")
            .1
            .contains("only http and https")
    );
    assert!(rejected("http://10.0.0.5:8000/?a=1").1.contains("query"));
    assert!(
        rejected("http://10.0.0.5:8000/#frag")
            .1
            .contains("fragment")
    );
    assert!(rejected("gpu1").1.contains("missing port"));
    assert!(rejected("10.0.0.5").1.contains("missing port"));
    assert!(rejected("10.0.0.5:8000/v1").1.contains("path"));
    assert!(rejected("http://").1.contains("not a valid URL"));
    assert!(rejected("http://exa mple:80").1.contains("not a valid URL"));
    assert!(
        rejected("http://10.0.0.5:99999")
            .1
            .contains("not a valid URL")
    );
}

#[test]
fn userinfo_is_rejected_and_redacted_in_the_error() {
    const CANARY: &str = "canary-pw-9f3a";
    for input in [
        format!("http://user:{CANARY}@10.0.0.5:8000"),
        format!("https://user:{CANARY}@gpu1/v1"),
        format!("http://:{CANARY}@10.0.0.5:8000"),
        format!("user:{CANARY}@10.0.0.5:8000"),
        // Passwords holding URL delimiters, and a second `://` later in the input.
        format!("http://admin:{CANARY}#ss@host:8080"),
        format!("http://admin:{CANARY}/x?y@host:8080/p"),
        format!("http://admin:{CANARY}?q=1@host:8080"),
        format!("user:{CANARY}@host:80/r?u=http://x"),
        format!("http://a:{CANARY}@@host:80"),
        format!("ftp://user:{CANARY}@host:21"),
        format!("{CANARY}@host:99999"),
    ] {
        let err = parse_probe_url(&input).unwrap_err();
        let shown = format!("{err} | {err:?}");
        assert!(!shown.contains(CANARY), "{input}: {shown}");
        assert!(shown.contains("***@"), "{input}: {shown}");
        assert!(matches!(err, ProbeError::InvalidUrl { .. }));
    }
}

// ---- running a probe -------------------------------------------------------------------------

#[tokio::test]
async fn a_probe_identifies_enriches_and_reports_the_stripped_path() {
    let rig = Rig::new();
    rig.ollama(11434);
    rig.json(
        11434,
        "/api/ps",
        json!({"models": [{"name": "llama3.2:latest", "context_length": 8192}]}),
    );
    rig.ft.route(
        RouteBuilder::post(HOST, 11434, "/api/show")
            .respond(Canned::json(200, json!({"capabilities": ["tools"]}))),
    );
    let report = probe(&rig, "http://10.0.0.5:11434/v1/models")
        .await
        .unwrap();
    assert_eq!(report.endpoint.provider, Some(ProviderId::OLLAMA));
    assert_eq!(report.endpoint.source, Source::Probe);
    let model = report.models.first().unwrap();
    assert_eq!(model.card.served_context_length, Some(8192));
    assert!(model.card.enriched);
    assert_eq!(model.endpoint.base_url, report.endpoint.base_url);
    assert!(
        report.warnings.iter().any(|w| matches!(
            w,
            ScanWarning::EndpointError { message, .. } if message.contains("/v1/models") && message.contains("ignored")
        )),
        "{:?}",
        report.warnings
    );
}

#[tokio::test]
async fn a_host_name_is_resolved_and_kept_as_the_origin_name() {
    let rig = Rig::new();
    for (path, canned) in [
        ("/", Canned::text(200, "Ollama is running")),
        ("/api/version", Canned::json(200, json!({"version": "1"}))),
        ("/api/tags", Canned::json(200, json!({"models": []}))),
    ] {
        rig.ft
            .route(RouteBuilder::get("gpu1", 11434, path).respond(canned));
    }
    let resolver = FakeResolver::with(&[("gpu1", Ok(vec!["10.0.0.5", "8.8.8.8"]))]);
    let report = probe_url(&rig.env(), &resolver, "gpu1:11434")
        .await
        .unwrap();
    assert_eq!(report.endpoint.base_url.as_str(), "http://gpu1:11434/");
    assert_eq!(report.endpoint.host.hostname.as_deref(), Some("gpu1"));
    // The public address in the answer is dropped, never connected to.
    assert_eq!(
        report.endpoint.host.ip,
        "10.0.0.5".parse::<IpAddr>().unwrap()
    );
    assert_eq!(resolver.calls(), ["gpu1"]);
}

#[tokio::test]
async fn host_port_allows_the_https_fallback_and_an_explicit_scheme_does_not() {
    let rig = Rig::new();
    rig.ft
        .route(RouteBuilder::get(HOST, 8000, "/").fail(Scripted::Protocol));
    assert!(probe(&rig, "10.0.0.5:8000").await.is_err());
    assert_eq!(rig.ft.requests().len(), 2);

    let rig = Rig::new();
    rig.ft
        .route(RouteBuilder::get(HOST, 8000, "/").fail(Scripted::Protocol));
    assert!(probe(&rig, "http://10.0.0.5:8000").await.is_err());
    assert_eq!(rig.ft.requests().len(), 1);
}

#[tokio::test]
async fn the_probe_uses_the_scans_own_budgets() {
    let mut rig = Rig::new();
    rig.options.limits = crate::options::Limits::default().identify_request_budget(2);
    rig.ollama(11434);
    // The gate and one check spend the budget: the guards are never asked, so the match stays
    // ambiguous and no model list is fetched.
    let report = probe(&rig, "10.0.0.5:11434").await.unwrap();
    assert_eq!(rig.ft.requests().len(), 2);
    assert!(report.endpoint.identification.ambiguous);
    assert!(report.models.is_empty());
}

// ---- scope -----------------------------------------------------------------------------------

#[tokio::test]
async fn the_metadata_address_is_out_of_scope_even_with_public_targets_allowed() {
    for allow in [false, true] {
        let mut rig = Rig::new();
        rig.options.allow_public_targets = allow;
        rig.ft.route(
            RouteBuilder::get("169.254.169.254", 11434, "/").respond(Canned::text(200, "x")),
        );
        let err = probe(&rig, "http://169.254.169.254:11434")
            .await
            .unwrap_err();
        assert!(
            matches!(err, ProbeError::OutOfScope { .. }),
            "{allow}: {err:?}"
        );
        assert!(rig.ft.requests().is_empty());
    }
}

#[tokio::test]
async fn a_host_name_that_resolves_to_a_public_address_is_out_of_scope() {
    let rig = Rig::new();
    rig.ft
        .route(RouteBuilder::get("example.test", 80, "/").respond(Canned::text(200, "x")));
    let resolver = FakeResolver::with(&[("example.test", Ok(vec!["93.184.216.34"]))]);
    let err = probe_url(&rig.env(), &resolver, "http://example.test")
        .await
        .unwrap_err();
    assert!(matches!(err, ProbeError::OutOfScope { .. }), "{err:?}");
    assert!(rig.ft.requests().is_empty());

    // The same name is fine once public targets are allowed.
    let mut rig = Rig::new();
    rig.options.allow_public_targets = true;
    rig.ft
        .route(RouteBuilder::get("example.test", 80, "/").respond(Canned::text(200, "x")));
    let err = probe_url(&rig.env(), &resolver, "http://example.test")
        .await
        .unwrap_err();
    assert!(matches!(err, ProbeError::NotIdentified { .. }), "{err:?}");
}

#[tokio::test]
async fn a_name_that_does_not_resolve_is_unreachable() {
    let rig = Rig::new();
    let resolver = FakeResolver::with(&[("gone", Err("no such host"))]);
    let err = probe_url(&rig.env(), &resolver, "gone:80")
        .await
        .unwrap_err();
    assert!(
        matches!(
            &err,
            ProbeError::Unreachable {
                kind: UnreachableKind::DnsFailed,
                ..
            }
        ),
        "{err:?}"
    );
    assert!(rig.ft.requests().is_empty());
}

// ---- every ProbeError ------------------------------------------------------------------------

/// One probe for each `ProbeError` a probe can end in, with its `Display` text.
async fn every_error() -> Vec<(&'static str, ProbeError)> {
    let mut out = Vec::new();

    out.push((
        "invalid_url",
        probe(&Rig::new(), "ftp://10.0.0.5:21").await.unwrap_err(),
    ));

    let rig = Rig::new();
    out.push((
        "out_of_scope",
        probe(&rig, "http://169.254.169.254:11434")
            .await
            .unwrap_err(),
    ));

    out.push((
        "unreachable",
        probe(&Rig::new(), "10.0.0.5:11434").await.unwrap_err(),
    ));

    let rig = Rig::new();
    rig.ft
        .route(RouteBuilder::get(HOST, 8443, "/").fail(Scripted::Tls(TlsFailure::UnknownIssuer)));
    out.push((
        "tls",
        probe(&rig, "https://10.0.0.5:8443").await.unwrap_err(),
    ));

    let rig = Rig::new();
    gated_litellm(&rig);
    out.push((
        "auth_required",
        probe(&rig, "10.0.0.5:4000").await.unwrap_err(),
    ));

    let mut rig = Rig::new();
    rig.options.credentials = Credentials::bearer("wrong-tok");
    gated_litellm(&rig);
    out.push((
        "credentials_rejected",
        probe(&rig, "10.0.0.5:4000").await.unwrap_err(),
    ));

    let rig = Rig::new();
    rig.get(9999, "/", Canned::text(200, "<html></html>"));
    out.push((
        "not_identified",
        probe(&rig, "10.0.0.5:9999").await.unwrap_err(),
    ));

    let mut rig = Rig::new();
    rig.options.identify_deadline = Duration::from_millis(40);
    rig.ft
        .route(RouteBuilder::get(HOST, 8000, "/").fail(Scripted::Emfile));
    out.push((
        "deadline_exceeded",
        probe(&rig, "10.0.0.5:8000").await.unwrap_err(),
    ));

    let rig = Rig::new();
    rig.cancel.cancel();
    out.push((
        "cancelled",
        probe(&rig, "10.0.0.5:11434").await.unwrap_err(),
    ));
    out
}

#[tokio::test]
async fn every_probe_error_is_reachable_with_a_stable_message() {
    let errors = every_error().await;
    let mut text = String::new();
    for (name, err) in &errors {
        writeln!(text, "{name}: {err}").unwrap();
    }
    insta::assert_snapshot!("every_probe_error", text);

    // Each variant of the enum (bar `Options`, which only the options builder produces) is here.
    let variants: Vec<&str> = errors
        .iter()
        .map(|(_, e)| match e {
            ProbeError::InvalidUrl { .. } => "InvalidUrl",
            ProbeError::OutOfScope { .. } => "OutOfScope",
            ProbeError::Unreachable { .. } => "Unreachable",
            ProbeError::Tls { .. } => "Tls",
            ProbeError::AuthRequired { .. } => "AuthRequired",
            ProbeError::CredentialsRejected { .. } => "CredentialsRejected",
            ProbeError::NotIdentified { .. } => "NotIdentified",
            ProbeError::DeadlineExceeded { .. } => "DeadlineExceeded",
            ProbeError::Cancelled => "Cancelled",
            other => panic!("unexpected {other:?}"),
        })
        .collect();
    assert_eq!(variants.len(), 9);
    assert_eq!(
        variants
            .iter()
            .collect::<std::collections::BTreeSet<_>>()
            .len(),
        9
    );
}

#[tokio::test]
async fn auth_required_names_the_provider_it_looks_like() {
    let rig = Rig::new();
    gated_litellm(&rig);
    let err = probe(&rig, "10.0.0.5:4000").await.unwrap_err();
    assert!(
        matches!(&err, ProbeError::AuthRequired { provider_guess: Some(p), .. } if *p == ProviderId::LITELLM),
        "{err:?}"
    );
    assert!(err.to_string().contains("looks like litellm"));
}

#[tokio::test]
async fn the_probe_url_password_never_reaches_an_error_or_a_request() {
    const CANARY: &str = "canary-pw-9f3a";
    let rig = Rig::new();
    rig.ollama(11434);
    for input in [
        format!("http://user:{CANARY}@10.0.0.5:11434"),
        format!("user:{CANARY}@10.0.0.5:11434"),
    ] {
        let err = probe(&rig, &input).await.unwrap_err();
        let shown = format!("{err} {err:?}");
        assert!(!shown.contains(CANARY), "{shown}");
    }
    // The URL was refused before anything was sent.
    assert!(rig.ft.requests().is_empty());
}

#[tokio::test]
async fn a_protected_koboldcpp_probe_still_reports_its_models_with_auth_required() {
    let rig = Rig::new();
    rig.json(
        5001,
        "/.well-known/serviceinfo",
        json!({"software": {"name": "KoboldCpp"}}),
    );
    rig.get(5001, "/", Canned::text(200, "ok"));
    rig.json(
        5001,
        "/api/extra/version",
        json!({"result": "KoboldCpp", "version": "1.80", "protected": true}),
    );
    rig.json(5001, "/v1/models", json!({"data": [{"id": "m"}]}));
    let report = probe(&rig, "10.0.0.5:5001").await.unwrap();
    assert_eq!(report.endpoint.auth, crate::model::AuthStatus::Required);
    assert_eq!(report.models.len(), 1);
}

#[test]
fn a_client_that_cannot_be_built_is_reported_after_the_url_is_checked() {
    use crate::error::ScanError;

    let cause = ScanError::HttpClient("root store unavailable".into());

    // A bad URL wins, with the password still redacted.
    let err = client_error("ftp://user:pw-canary@10.0.0.5:21", &cause);
    assert!(matches!(err, ProbeError::InvalidUrl { .. }), "{err:?}");
    assert!(!format!("{err} {err:?}").contains("pw-canary"));

    // A good URL gets a TLS error for its origin that carries the cause.
    for (input, origin) in [
        ("10.0.0.5:11434", "http://10.0.0.5:11434/"),
        ("https://10.0.0.5:8443/v1", "https://10.0.0.5:8443/"),
        ("[::1]:11434", "http://[::1]:11434/"),
    ] {
        match client_error(input, &cause) {
            ProbeError::Tls { url, reason } => {
                assert_eq!(url.as_str(), origin);
                assert!(reason.contains("root store unavailable"), "{reason}");
                assert!(
                    !reason.contains("failed to initialise"),
                    "no doubled prefix: {reason}"
                );
            }
            other => panic!("{input}: {other:?}"),
        }
    }
}
