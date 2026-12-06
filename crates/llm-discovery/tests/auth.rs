//! The credential flow on the wire (plan step 2.5).
//!
//! Everything goes through `probe_with` over the real HTTP client against raw loopback servers
//! that keep a log of every request head, so each case reads what a server actually received.
//! A server that gates its routes answers `401` until it sees the right `Authorization` header.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

mod support;

use std::sync::Arc;

use llm_discovery::{
    AuthStatus, Confidence, Credential, CredentialOutcome, CredentialTier, Credentials, Limits,
    ProbeError, ProbeReport, ProviderId, Providers, ScanOptions, ScanWarning, TlsStatus,
    probe_with,
};
use support::{
    Behaviour, RawServer, Responder, TestPki, TlsServer, answer, authorization, gated_routes,
    has_bearer, head_method, head_path, http_response, ollama_routes, redirect, self_signed,
    unauthorized,
};

const KEY: &str = "tok-global-7f3a";
const PROVIDER_KEY: &str = "tok-provider-91c2";

/// Options for these tests. The default budget is enough: the authenticated pass has its own pool (#109).
fn options(
    f: impl FnOnce(llm_discovery::ScanOptionsBuilder) -> llm_discovery::ScanOptionsBuilder,
) -> ScanOptions {
    f(ScanOptions::builder()).build().unwrap()
}

/// Built-ins with `id` claiming the server's port, so the server is a port guess for it.
fn providers_on(id: ProviderId, server: &RawServer) -> Providers {
    Providers::builtin()
        .set_ports(id, [server.addr.port()])
        .unwrap()
}

fn url(server: &RawServer) -> String {
    format!("127.0.0.1:{}", server.addr.port())
}

fn presentations(report: &ProbeReport) -> Vec<(CredentialTier, bool, CredentialOutcome)> {
    report
        .warnings
        .iter()
        .filter_map(|w| match w {
            ScanWarning::CredentialPresented {
                tier,
                plaintext,
                outcome,
                ..
            } => Some((*tier, *plaintext, *outcome)),
            _ => None,
        })
        .collect()
}

/// Every `Authorization` value the server received, in order.
fn sent(server: &RawServer) -> Vec<String> {
    server
        .requests()
        .iter()
        .filter_map(|head| authorization(head))
        .collect()
}

/// An Ollama that answers only to `Bearer KEY`.
async fn gated_ollama() -> RawServer {
    RawServer::start(Behaviour::Respond(Responder::new(gated_routes(
        KEY,
        &[],
        ollama_routes(),
    ))))
    .await
}

#[tokio::test]
async fn nothing_is_sent_before_a_401_and_a_key_that_works_authenticates() {
    let server = gated_ollama().await;
    let providers = providers_on(ProviderId::OLLAMA, &server);
    let opts = options(|b| b.credentials(Credentials::bearer(KEY)));

    let report = probe_with(&url(&server), &providers, &opts).await.unwrap();
    assert_eq!(report.endpoint.auth, AuthStatus::Authenticated);
    assert_eq!(report.endpoint.provider, Some(ProviderId::OLLAMA));
    assert!(
        !report.models.is_empty(),
        "the gated list was read: {:?}",
        server
            .requests()
            .iter()
            .map(|h| format!(
                "{} {}{}",
                head_method(h),
                head_path(h),
                if authorization(h).is_some() {
                    " +auth"
                } else {
                    ""
                }
            ))
            .collect::<Vec<_>>()
    );

    let heads = server.requests();
    assert!(
        authorization(&heads[0]).is_none(),
        "the first request is anonymous: {:?}",
        heads[0]
    );
    assert!(sent(&server).iter().all(|a| a == &format!("Bearer {KEY}")));
    assert!(!sent(&server).is_empty());
    assert_eq!(
        presentations(&report),
        [(
            CredentialTier::Global,
            true,
            CredentialOutcome::Authenticated
        )],
        "presented once, over plain http"
    );
}

#[tokio::test]
async fn without_credentials_the_endpoint_is_auth_required_and_nothing_is_sent() {
    let server = gated_ollama().await;
    let providers = providers_on(ProviderId::OLLAMA, &server);
    let err = probe_with(&url(&server), &providers, &ScanOptions::default())
        .await
        .unwrap_err();
    match err {
        ProbeError::AuthRequired { provider_guess, .. } => {
            assert_eq!(provider_guess, Some(ProviderId::OLLAMA));
        }
        other => panic!("{other:?}"),
    }
    assert!(sent(&server).is_empty());
}

#[tokio::test]
async fn a_rejected_key_is_presented_once_and_then_never_again() {
    let server = gated_ollama().await;
    let providers = providers_on(ProviderId::OLLAMA, &server);
    let opts = options(|b| b.credentials(Credentials::bearer("not-the-key")));

    let err = probe_with(&url(&server), &providers, &opts)
        .await
        .unwrap_err();
    assert!(
        matches!(err, ProbeError::CredentialsRejected { .. }),
        "{err:?}"
    );

    // Each blocked rule is retried with the key once; no path is sent twice.
    let authed: Vec<String> = server
        .requests()
        .iter()
        .filter(|h| authorization(h).is_some())
        .map(|h| format!("{} {}", head_method(h), head_path(h)))
        .collect();
    assert!(!authed.is_empty());
    let mut unique = authed.clone();
    unique.sort();
    unique.dedup();
    assert_eq!(unique.len(), authed.len(), "{authed:?}");
}

#[tokio::test]
async fn an_impostor_on_the_litellm_port_gets_the_global_key_and_never_the_litellm_key() {
    // A server that answers 401 to everything claims nothing: LiteLLM is only a port guess.
    let server = RawServer::start(Behaviour::Static(unauthorized())).await;
    let providers = providers_on(ProviderId::LITELLM, &server);

    let both = Credentials::bearer(KEY)
        .for_provider(ProviderId::LITELLM, Credential::bearer(PROVIDER_KEY));
    let _ = probe_with(&url(&server), &providers, &options(|b| b.credentials(both))).await;
    let got = sent(&server);
    assert!(!got.is_empty(), "the in-scope global key is offered");
    assert!(
        got.iter().all(|a| a == &format!("Bearer {KEY}")),
        "only the global key, never the provider key: {got:?}"
    );

    // With the provider key alone, nothing is sent at all.
    let other = RawServer::start(Behaviour::Static(unauthorized())).await;
    let providers = providers_on(ProviderId::LITELLM, &other);
    let only =
        Credentials::new().for_provider(ProviderId::LITELLM, Credential::bearer(PROVIDER_KEY));
    let err = probe_with(&url(&other), &providers, &options(|b| b.credentials(only)))
        .await
        .unwrap_err();
    assert!(matches!(err, ProbeError::AuthRequired { .. }), "{err:?}");
    assert!(sent(&other).is_empty());
}

#[tokio::test]
async fn an_authenticated_request_answered_with_a_redirect_is_not_followed() {
    let routes = ollama_routes();
    let server = RawServer::start(Behaviour::Respond(Responder::new(move |head: &str| {
        let path = head_path(head);
        if !has_bearer(head, KEY) {
            return unauthorized();
        }
        if path == "/api/tags" {
            return redirect("/moved");
        }
        answer(&routes, &path)
    })))
    .await;
    let providers = providers_on(ProviderId::OLLAMA, &server);
    let opts = options(|b| b.credentials(Credentials::bearer(KEY)));

    let result = probe_with(&url(&server), &providers, &opts).await;
    assert!(
        server.requests().iter().all(|h| head_path(h) != "/moved"),
        "the redirect target was requested: {:?}",
        server.requests()
    );
    // Whatever the verdict, the redirected list cannot have produced models.
    if let Ok(report) = result {
        assert!(report.models.is_empty(), "{report:?}");
    }
}

#[tokio::test]
async fn a_model_list_challenged_after_identification_is_retried_without_following_redirects() {
    // Ollama is public; only its model list is gated, and the gated list redirects.
    let routes = ollama_routes();
    let server = RawServer::start(Behaviour::Respond(Responder::new(move |head: &str| {
        let path = head_path(head);
        if path == "/api/tags" {
            return if has_bearer(head, KEY) {
                redirect("/moved")
            } else {
                unauthorized()
            };
        }
        answer(&routes, &path)
    })))
    .await;
    let opts = options(|b| b.credentials(Credentials::bearer(KEY)));
    let providers = providers_on(ProviderId::OLLAMA, &server);

    let result = probe_with(&url(&server), &providers, &opts).await;
    assert!(server.requests().iter().all(|h| head_path(h) != "/moved"));
    let tag_requests: Vec<_> = server
        .requests()
        .into_iter()
        .filter(|h| head_path(h) == "/api/tags")
        .collect();
    assert!(tag_requests.len() >= 2, "challenged, then retried once");
    assert_eq!(
        tag_requests
            .iter()
            .filter(|h| authorization(h).is_some())
            .count(),
        1,
        "the credential is presented to the list once"
    );
    drop(result);
}

#[tokio::test]
async fn an_https_to_http_redirect_is_refused() {
    let plain = RawServer::start(Behaviour::Static(http_response("200 OK", &[], b"hi"))).await;
    let target = format!("http://127.0.0.1:{}/", plain.addr.port());
    let leaf = self_signed(&["127.0.0.1"]);
    let tls = TlsServer::start_responding(&leaf, move |_: &str| redirect(&target)).await;
    let opts = options(|b| b.accept_invalid_certs(true));

    let _ = probe_with(
        &format!("https://127.0.0.1:{}", tls.addr.port()),
        &Providers::builtin(),
        &opts,
    )
    .await;
    assert!(!tls.requests().is_empty(), "the https server was asked");
    assert!(
        plain.requests().is_empty(),
        "nothing followed the redirect to http: {:?}",
        plain.requests()
    );
}

#[tokio::test]
async fn an_enrich_401_follows_the_same_eligibility_as_every_other_request() {
    // Ollama is public and so is its list; only the per-model detail call wants a key.
    let build = || {
        let routes = ollama_routes();
        Responder::new(move |head: &str| {
            let path = head_path(head);
            if path == "/api/show" && !has_bearer(head, KEY) {
                return unauthorized();
            }
            if path == "/api/show" {
                return http_response(
                    "200 OK",
                    &[("content-type", "application/json")],
                    br#"{"model_info":{"llama.context_length":4096},"capabilities":["completion"]}"#,
                );
            }
            answer(&routes, &path)
        })
    };

    // An eligible global key is configured, but the endpoint never challenged identification, so
    // there is no session: Enrich presents nothing of its own, and the endpoint stands.
    let server = RawServer::start(Behaviour::Respond(build())).await;
    let opts = options(|b| b.credentials(Credentials::bearer(KEY)));
    let report = probe_with(&url(&server), &Providers::builtin(), &opts)
        .await
        .unwrap();
    assert_eq!(report.models.len(), 1);
    assert!(sent(&server).is_empty(), "{:?}", sent(&server));
    assert!(presentations(&report).is_empty());
    assert_eq!(report.endpoint.auth, AuthStatus::NotRequired);
    assert_eq!(
        report.endpoint.identification.confidence,
        Confidence::Probable,
        "an enrich 401 does not change how the endpoint was identified"
    );
    // The detail call was refused once per model, not retried.
    let shows = server
        .requests()
        .iter()
        .filter(|h| head_path(h) == "/api/show")
        .count();
    assert_eq!(shows, 1);
}

#[tokio::test]
async fn enrich_requests_carry_the_session_the_model_list_established() {
    // The model list is gated, so identification authenticates; the detail call then rides
    // that session and is answered.
    let routes = ollama_routes();
    let server = RawServer::start(Behaviour::Respond(Responder::new(move |head: &str| {
        let path = head_path(head);
        if (path == "/api/tags" || path == "/api/show") && !has_bearer(head, KEY) {
            return unauthorized();
        }
        if path == "/api/show" {
            return http_response(
                "200 OK",
                &[("content-type", "application/json")],
                br#"{"model_info":{"llama.context_length":4096},"capabilities":["completion"]}"#,
            );
        }
        answer(&routes, &path)
    })))
    .await;
    let opts = options(|b| b.credentials(Credentials::bearer(KEY)));
    let report = probe_with(&url(&server), &Providers::builtin(), &opts)
        .await
        .unwrap();
    assert_eq!(report.endpoint.auth, AuthStatus::Authenticated);
    assert_eq!(report.models.len(), 1);
    let shows: Vec<_> = server
        .requests()
        .into_iter()
        .filter(|h| head_path(h) == "/api/show")
        .collect();
    assert!(
        shows.iter().all(|h| has_bearer(h, KEY)),
        "the session is used from the first detail call: {shows:?}"
    );
    assert_eq!(
        presentations(&report).len(),
        1,
        "one presentation per endpoint"
    );
}

#[tokio::test]
async fn an_ambiguous_endpoint_never_receives_the_provider_key() {
    // Ollama answers publicly, but KoboldCpp's guard is blocked, so the identification is
    // ambiguous; its model list wants a key.
    let build = || {
        let routes = ollama_routes();
        Responder::new(move |head: &str| {
            let path = head_path(head);
            match path.as_str() {
                "/.well-known/serviceinfo" => unauthorized(),
                "/api/tags" if !has_bearer(head, KEY) && !has_bearer(head, PROVIDER_KEY) => {
                    unauthorized()
                }
                _ => answer(&routes, &path),
            }
        })
    };

    // The provider key alone: withheld.
    let server = RawServer::start(Behaviour::Respond(build())).await;
    let only =
        Credentials::new().for_provider(ProviderId::OLLAMA, Credential::bearer(PROVIDER_KEY));
    let err = probe_with(
        &url(&server),
        &Providers::builtin(),
        &options(|b| b.credentials(only)),
    )
    .await
    .unwrap_err();
    assert!(matches!(err, ProbeError::AuthRequired { .. }), "{err:?}");
    assert!(sent(&server).is_empty(), "{:?}", sent(&server));

    // With a global key as well, the global key is what goes out.
    let server = RawServer::start(Behaviour::Respond(build())).await;
    let both =
        Credentials::bearer(KEY).for_provider(ProviderId::OLLAMA, Credential::bearer(PROVIDER_KEY));
    let report = probe_with(
        &url(&server),
        &Providers::builtin(),
        &options(|b| b.credentials(both)),
    )
    .await
    .unwrap();
    let got = sent(&server);
    assert!(!got.is_empty());
    assert!(got.iter().all(|a| a == &format!("Bearer {KEY}")), "{got:?}");
    assert_eq!(
        presentations(&report).first().map(|p| p.0),
        Some(CredentialTier::Global)
    );
}

async fn tls_gated() -> TlsServer {
    let routes = ollama_routes();
    let gate = gated_routes(KEY, &[], routes);
    TlsServer::start_responding(&self_signed(&["127.0.0.1"]), gate).await
}

#[tokio::test]
async fn credentials_are_withheld_over_unverified_tls_unless_the_caller_allows_them() {
    let server = tls_gated().await;
    let url = format!("https://127.0.0.1:{}", server.addr.port());
    let providers = Providers::builtin()
        .set_ports(ProviderId::OLLAMA, [server.addr.port()])
        .unwrap();

    // Default: the certificate is accepted but the key is not sent.
    let opts = options(|b| {
        b.accept_invalid_certs(true)
            .credentials(Credentials::bearer(KEY))
    });
    let err = probe_with(&url, &providers, &opts).await.unwrap_err();
    assert!(matches!(err, ProbeError::AuthRequired { .. }), "{err:?}");
    assert!(
        server.requests().iter().all(|h| authorization(h).is_none()),
        "{:?}",
        server.requests()
    );

    // Positive control: with the explicit opt-in, the same server authenticates.
    let opts = options(|b| {
        b.accept_invalid_certs(true)
            .send_credentials_over_unverified_tls(true)
            .credentials(Credentials::bearer(KEY))
    });
    let report = probe_with(&url, &providers, &opts).await.unwrap();
    assert_eq!(report.endpoint.tls, TlsStatus::Unverified);
    assert_eq!(report.endpoint.auth, AuthStatus::Authenticated);
    assert_eq!(
        presentations(&report),
        [(
            CredentialTier::Global,
            false,
            CredentialOutcome::Authenticated
        )],
        "https is not plaintext"
    );
}

#[tokio::test]
async fn a_successful_accept_invalid_probe_reports_unverified_tls() {
    // No credentials involved: the endpoint is reached over a certificate nobody verified.
    let leaf = self_signed(&["127.0.0.1"]);
    let routes = ollama_routes();
    let server =
        TlsServer::start_responding(&leaf, move |head: &str| answer(&routes, &head_path(head)))
            .await;
    let opts = options(|b| b.accept_invalid_certs(true));
    let report = probe_with(
        &format!("https://127.0.0.1:{}", server.addr.port()),
        &Providers::builtin(),
        &opts,
    )
    .await
    .unwrap();
    assert_eq!(report.endpoint.tls, TlsStatus::Unverified);
    assert_eq!(report.endpoint.provider, Some(ProviderId::OLLAMA));
    drop((Arc::new(()), TestPki::new()));
}

#[tokio::test]
async fn a_server_that_gates_everything_is_read_at_the_default_budget() {
    // The anonymous pass runs every provider's rules (about 17 of the default 24 requests); the
    // authenticated pass draws from its own pool, so the version and the model list still fit.
    let server = gated_ollama().await;
    let providers = providers_on(ProviderId::OLLAMA, &server);
    let opts = ScanOptions::builder()
        .credentials(Credentials::bearer(KEY))
        .build()
        .unwrap();

    let report = probe_with(&url(&server), &providers, &opts).await.unwrap();
    assert_eq!(report.endpoint.auth, AuthStatus::Authenticated);
    assert_eq!(report.models.len(), 1, "{report:?}");
    assert_eq!(report.endpoint.version.as_deref(), Some("0.12.6"));
    let total = server.requests().len();
    assert!(total <= 48, "at most twice the budget: {total}");
}

#[tokio::test]
async fn an_endpoint_that_challenges_every_request_gets_at_most_twice_the_budget() {
    // A hostile server answers 401 to everything, credential or not. Whatever the pools do, the
    // requests one endpoint receives stay within two budgets.
    const BUDGET: u16 = 24;
    let server = RawServer::start(Behaviour::Static(unauthorized())).await;
    let providers = providers_on(ProviderId::OLLAMA, &server);
    let opts = ScanOptions::builder()
        .limits(Limits::default().identify_request_budget(BUDGET))
        .credentials(Credentials::bearer(KEY))
        .build()
        .unwrap();

    let _ = probe_with(&url(&server), &providers, &opts).await;
    let total = server.requests().len();
    assert!(total > 0);
    assert!(
        total <= 2 * usize::from(BUDGET),
        "at most twice the budget: {total}"
    );
}
