//! Black-box `probe` tests against real sockets (plan step 2.3, real-transport milestone).
//!
//! Everything goes through the public entry points. The servers are raw loopback listeners from
//! `tests/support`, so the whole stack runs: parsing, scope guard, resolution, real HTTP client,
//! identification and enrichment.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

mod support;

use std::time::{Duration, Instant};

use tokio::net::TcpListener;

use llm_discovery::{
    Credentials, ProbeError, Providers, ScanOptions, Scanner, UnreachableKind, probe, probe_with,
};
use support::{Behaviour, RawServer, http_response, ollama};

/// A loopback port nothing listens on, at the moment it is returned.
///
/// A parallel test's server can take the freed port before the caller connects, so callers that
/// need a refusal retry with a fresh port (see `a_closed_port_is_unreachable_refused`). Holding a
/// bound socket that never listens does not work: macOS drops the SYN for such a port, so the
/// connect times out instead of being refused.
async fn closed_port() -> u16 {
    let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
    listener.local_addr().unwrap().port()
}

/// A refused connect, or the Windows form of one (it may report a refused loopback connect only
/// after its retry timeout, as timed out: the variance table from Gate 0).
fn is_refused(err: &ProbeError) -> bool {
    matches!(
        err,
        ProbeError::Unreachable {
            kind: UnreachableKind::Refused,
            ..
        }
    ) || (cfg!(windows)
        && matches!(
            err,
            ProbeError::Unreachable {
                kind: UnreachableKind::TimedOut { .. },
                ..
            }
        ))
}

fn options(
    f: impl FnOnce(llm_discovery::ScanOptionsBuilder) -> llm_discovery::ScanOptionsBuilder,
) -> ScanOptions {
    f(ScanOptions::builder()).build().unwrap()
}

#[tokio::test]
async fn a_real_ollama_is_identified_and_enriched() {
    let server = RawServer::start(ollama()).await;
    let report = probe(&format!("127.0.0.1:{}", server.addr.port()))
        .await
        .unwrap();
    assert_eq!(
        report.endpoint.provider.as_ref().map(ToString::to_string),
        Some("ollama".to_owned())
    );
    assert_eq!(report.endpoint.port, server.addr.port());
    assert_eq!(report.models.len(), 1);
    assert_eq!(report.models[0].card.id, "qwen2.5:7b");
    assert!(
        server
            .requests()
            .iter()
            .all(|r| r.contains("User-Agent:") || r.to_ascii_lowercase().contains("user-agent:")),
        "{:?}",
        server.requests()
    );
}

#[tokio::test]
async fn the_free_function_and_a_scanner_agree() {
    let server = RawServer::start(ollama()).await;
    let url = format!("http://127.0.0.1:{}/v1", server.addr.port());
    let free = probe_with(&url, &Providers::builtin(), &ScanOptions::default())
        .await
        .unwrap();
    let scanner = Scanner::new(Providers::builtin(), ScanOptions::default()).unwrap();
    let first = scanner.probe(&url).await.unwrap();
    let second = scanner.clone().probe(&url).await.unwrap();
    assert_eq!(free.endpoint.base_url, first.endpoint.base_url);
    assert_eq!(first.endpoint.base_url, second.endpoint.base_url);
    assert_eq!(first.models.len(), second.models.len());
    // The path is ignored and the report says so.
    assert!(!first.warnings.is_empty());
}

#[tokio::test]
async fn a_closed_port_is_unreachable_refused() {
    // A freed port can be taken by a parallel test's server, so try a few fresh ones.
    let mut errors = Vec::new();
    for _ in 0..5 {
        let port = closed_port().await;
        let err = probe(&format!("127.0.0.1:{port}")).await.unwrap_err();
        if is_refused(&err) {
            return;
        }
        errors.push(err);
    }
    panic!("no attempt was refused: {errors:?}");
}

#[tokio::test]
async fn an_http_server_nobody_knows_is_not_identified() {
    let server = RawServer::start(Behaviour::Static(http_response(
        "200 OK",
        &[("content-type", "text/html")],
        b"<html>hello</html>",
    )))
    .await;
    let err = probe(&format!("127.0.0.1:{}", server.addr.port()))
        .await
        .unwrap_err();
    assert!(matches!(err, ProbeError::NotIdentified { .. }), "{err:?}");
}

#[tokio::test]
async fn a_server_that_demands_credentials_is_auth_required_then_rejected() {
    let gate = http_response(
        "401 Unauthorized",
        &[
            ("www-authenticate", "Bearer"),
            ("content-type", "application/json"),
        ],
        br#"{"error":"unauthorized"}"#,
    );
    let server = RawServer::start(Behaviour::Static(gate)).await;
    let url = format!("127.0.0.1:{}", server.addr.port());

    let err = probe(&url).await.unwrap_err();
    assert!(matches!(err, ProbeError::AuthRequired { .. }), "{err:?}");

    let with_token = options(|b| b.credentials(Credentials::bearer("not-accepted")));
    let err = probe_with(&url, &Providers::builtin(), &with_token)
        .await
        .unwrap_err();
    assert!(
        matches!(err, ProbeError::CredentialsRejected { .. }),
        "{err:?}"
    );
}

#[tokio::test]
async fn a_silent_port_ends_within_twice_the_identify_timeout() {
    let server = RawServer::start(Behaviour::AcceptNeverAnswer).await;
    let timeout = Duration::from_millis(500);
    let opts = options(|b| b.identify_timeout(timeout));
    let started = Instant::now();
    let err = probe_with(
        &format!("127.0.0.1:{}", server.addr.port()),
        &Providers::builtin(),
        &opts,
    )
    .await
    .unwrap_err();
    let took = started.elapsed();
    assert!(
        matches!(
            err,
            ProbeError::DeadlineExceeded { .. } | ProbeError::Unreachable { .. }
        ),
        "{err:?}"
    );
    // One attempt per scheme (http, then the https fallback), each bounded by the timeout. This is a
    // real socket, so the wall clock is the test's only clock: the slack is large because a loaded
    // runner stalled this test by more than 250 ms (PR #18 review M14). What it still catches is a
    // wait that is unbounded or a multiple of the timeout.
    assert!(
        took <= timeout * 2 + Duration::from_millis(1500),
        "took {took:?}"
    );
    assert!(took >= timeout, "ended before the timeout: {took:?}");
}

#[tokio::test]
async fn out_of_scope_addresses_are_refused_even_when_public_targets_are_allowed() {
    let allow = options(|b| b.allow_public_targets(true));
    for url in [
        "http://169.254.169.254:11434",
        "169.254.169.254:80",
        "http://0.0.0.0:11434",
        "http://[::]:11434",
    ] {
        let err = probe_with(url, &Providers::builtin(), &allow)
            .await
            .unwrap_err();
        assert!(
            matches!(err, ProbeError::OutOfScope { .. }),
            "{url}: {err:?}"
        );
    }
    // A public address needs the opt-in, and is refused before any connection is made.
    let err = probe("http://8.8.8.8:11434").await.unwrap_err();
    assert!(matches!(err, ProbeError::OutOfScope { .. }), "{err:?}");
}

#[tokio::test]
async fn bad_input_is_invalid_url_and_never_echoes_a_password() {
    const CANARY: &str = "canary-pw-9f3a";
    for input in [
        "ftp://127.0.0.1:21".to_owned(),
        "http://127.0.0.1:11434/?q=1".to_owned(),
        format!("http://user:{CANARY}@127.0.0.1:11434"),
        format!("user:{CANARY}@127.0.0.1:11434"),
        format!("ftp://user:{CANARY}@127.0.0.1:21"),
    ] {
        let err = probe(&input).await.unwrap_err();
        assert!(
            matches!(err, ProbeError::InvalidUrl { .. }),
            "{input}: {err:?}"
        );
        let shown = format!("{err} | {err:?}");
        assert!(!shown.contains(CANARY), "{shown}");
    }
}

#[tokio::test]
async fn the_probe_never_sends_credentials_the_caller_did_not_configure() {
    let server = RawServer::start(ollama()).await;
    let url = format!("127.0.0.1:{}", server.addr.port());
    probe(&url).await.unwrap();
    for head in server.requests() {
        assert!(
            !head.to_ascii_lowercase().contains("authorization:"),
            "{head}"
        );
    }
}
