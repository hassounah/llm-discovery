//! Black-box TLS tests through the public options (plan step 2.1, run against `probe`).
//!
//! The server answers every request with a page no provider recognises. That is enough: a probe
//! that gets as far as `NotIdentified` has completed a verified (or deliberately unverified) TLS
//! handshake, and a TLS failure shows up as `ProbeError::Tls`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

mod support;

use llm_discovery::{ProbeError, Providers, ScanOptions, probe_with};
use support::{TestPki, TlsServer, http_response, self_signed};

fn page() -> Vec<u8> {
    http_response(
        "200 OK",
        &[("content-type", "text/html")],
        b"<html>hello</html>",
    )
}

fn url(server: &TlsServer) -> String {
    format!("https://127.0.0.1:{}", server.addr.port())
}

fn options(
    f: impl FnOnce(llm_discovery::ScanOptionsBuilder) -> llm_discovery::ScanOptionsBuilder,
) -> ScanOptions {
    f(ScanOptions::builder()).build().unwrap()
}

#[tokio::test]
async fn an_untrusted_certificate_is_a_tls_error_that_names_the_remedy() {
    let leaf = self_signed(&["127.0.0.1"]);
    let server = TlsServer::start(&leaf, page()).await;
    let err = probe_with(
        &url(&server),
        &Providers::builtin(),
        &ScanOptions::default(),
    )
    .await
    .unwrap_err();
    assert!(matches!(err, ProbeError::Tls { .. }), "{err:?}");
    let shown = err.to_string();
    assert!(
        shown.contains("ca_pem(..)") && shown.contains("ca_file(..)"),
        "{shown}"
    );
    assert!(shown.contains("accept_invalid_certs"), "{shown}");
    // The client refused the certificate, so no request was ever sent over it.
    assert!(server.requests().is_empty(), "{:?}", server.requests());
}

#[tokio::test]
async fn a_configured_ca_makes_the_same_server_trusted() {
    let pki = TestPki::new();
    let leaf = pki.issue(&["127.0.0.1"]);
    let server = TlsServer::start(&leaf, page()).await;

    let err = probe_with(
        &url(&server),
        &Providers::builtin(),
        &ScanOptions::default(),
    )
    .await
    .unwrap_err();
    assert!(
        matches!(err, ProbeError::Tls { .. }),
        "without the CA: {err:?}"
    );

    let trusting = options(|b| b.ca_pem(pki.root_pem()));
    let err = probe_with(&url(&server), &Providers::builtin(), &trusting)
        .await
        .unwrap_err();
    assert!(
        matches!(err, ProbeError::NotIdentified { .. }),
        "with the CA the handshake passes and the page is simply unknown: {err:?}"
    );
    assert!(!server.requests().is_empty());
}

#[tokio::test]
async fn an_expired_certificate_is_rejected_even_with_its_ca_configured() {
    let pki = TestPki::new();
    let leaf = pki.issue_expired(&["127.0.0.1"]);
    let server = TlsServer::start(&leaf, page()).await;
    let trusting = options(|b| b.ca_pem(pki.root_pem()));
    let err = probe_with(&url(&server), &Providers::builtin(), &trusting)
        .await
        .unwrap_err();
    assert!(matches!(err, ProbeError::Tls { .. }), "{err:?}");
}

#[tokio::test]
async fn a_certificate_for_another_name_is_rejected_even_with_its_ca_configured() {
    let pki = TestPki::new();
    let leaf = pki.issue(&["other.example"]);
    let server = TlsServer::start(&leaf, page()).await;
    let trusting = options(|b| b.ca_pem(pki.root_pem()));
    let err = probe_with(&url(&server), &Providers::builtin(), &trusting)
        .await
        .unwrap_err();
    assert!(matches!(err, ProbeError::Tls { .. }), "{err:?}");
}

#[tokio::test]
async fn accept_invalid_certs_gets_past_any_certificate() {
    let insecure = options(|b| b.accept_invalid_certs(true));
    for leaf in [
        self_signed(&["127.0.0.1"]),
        TestPki::new().issue_expired(&["127.0.0.1"]),
        TestPki::new().issue(&["other.example"]),
    ] {
        let server = TlsServer::start(&leaf, page()).await;
        let err = probe_with(&url(&server), &Providers::builtin(), &insecure)
            .await
            .unwrap_err();
        assert!(matches!(err, ProbeError::NotIdentified { .. }), "{err:?}");
    }
}

#[tokio::test]
async fn a_hostile_certificate_name_cannot_inject_terminal_escapes_into_the_error() {
    let pki = TestPki::new();
    let leaf = pki.issue(&["evil\u{1b}[31mred.example"]);
    let server = TlsServer::start(&leaf, page()).await;
    let trusting = options(|b| b.ca_pem(pki.root_pem()));
    let err = probe_with(&url(&server), &Providers::builtin(), &trusting)
        .await
        .unwrap_err();
    let shown = format!("{err} | {err:?}");
    assert!(!shown.contains('\u{1b}'), "{shown:?}");
}

#[tokio::test]
async fn a_malformed_ca_is_an_options_error_not_a_probe_failure() {
    let err = ScanOptions::builder()
        .ca_pem(b"not a certificate".to_vec())
        .build()
        .unwrap_err();
    assert!(!err.to_string().is_empty());
}
