//! TLS matrix: extra roots, custom CA via PEM, self-signed fails, accept-invalid gives `Unverified`.

use std::collections::HashMap;
use std::net::{IpAddr, Ipv4Addr};
use std::time::Duration;

use transport_spike::classify::{FetchError, TlsFailure};
use transport_spike::option_a::{Origin, TlsStatus, Transport};
use transport_spike::raw::http_response;
use transport_spike::tls::{TestPki, TlsServer, self_signed};
use transport_spike::tls_config::{TrustMode, parse_pem};

const LOCAL: IpAddr = IpAddr::V4(Ipv4Addr::LOCALHOST);
const CAP: usize = 64 * 1024;

async fn fetch_with(mode: &TrustMode, server: &TlsServer) -> Result<TlsStatus, FetchError> {
    let transport = Transport::new(mode, Duration::from_secs(2)).expect("transport");
    let scan = transport.begin_scan(HashMap::from([("gpu1.test".to_owned(), vec![LOCAL])]));
    let origin = Origin {
        https: true,
        host: "gpu1.test".to_owned(),
        port: server.addr.port(),
    };
    scan.fetch(&origin, "/", None, CAP, Duration::from_secs(5))
        .await
        .map(|f| f.tls)
}

fn ok() -> Vec<u8> {
    http_response("200 OK", &[], b"ok")
}

/// Sec L4: building a transport and fetching over TLS never installs a process-global rustls
/// provider. Nothing in this test binary installs one, so the state is checked both before and
/// after a full handshake.
#[tokio::test]
async fn process_default_crypto_provider_stays_unset() {
    assert!(rustls::crypto::CryptoProvider::get_default().is_none());
    let pki = TestPki::new();
    let server = TlsServer::start(&pki.issue(&["gpu1.test"]), ok()).await;
    let mode = TrustMode::WebpkiPlusCustom(vec![pki.root_der()]);
    let status = fetch_with(&mode, &server).await.expect("fetch");
    assert_eq!(status, TlsStatus::Verified);
    assert!(
        rustls::crypto::CryptoProvider::get_default().is_none(),
        "a global default provider was installed"
    );
}

#[tokio::test]
async fn custom_ca_via_pem_blob_verifies() {
    let pki = TestPki::new();
    let server = TlsServer::start(&pki.issue(&["gpu1.test"]), ok()).await;
    let roots = parse_pem(pki.root_pem().as_bytes()).expect("pem");
    assert_eq!(roots.len(), 1);
    let got = fetch_with(&TrustMode::WebpkiPlusCustom(roots), &server).await;
    assert_eq!(got, Ok(TlsStatus::Verified));
}

#[tokio::test]
async fn unknown_root_is_rejected_without_the_custom_ca() {
    let pki = TestPki::new();
    let server = TlsServer::start(&pki.issue(&["gpu1.test"]), ok()).await;
    let got = fetch_with(&TrustMode::WebpkiPlusCustom(vec![]), &server).await;
    assert_eq!(got, Err(FetchError::Tls(TlsFailure::UnknownIssuer)));
}

#[tokio::test]
async fn self_signed_certificate_fails() {
    let pki = TestPki::new();
    let server = TlsServer::start(&self_signed(&["gpu1.test"]), ok()).await;
    let got = fetch_with(&TrustMode::WebpkiPlusCustom(vec![pki.root_der()]), &server).await;
    assert_eq!(got, Err(FetchError::Tls(TlsFailure::UnknownIssuer)));
}

#[tokio::test]
async fn accept_invalid_succeeds_and_is_marked_unverified() {
    let server = TlsServer::start(&self_signed(&["gpu1.test"]), ok()).await;
    let got = fetch_with(&TrustMode::AcceptInvalid, &server).await;
    assert_eq!(got, Ok(TlsStatus::Unverified));
}

#[tokio::test]
async fn accept_invalid_still_accepts_a_name_mismatch_but_marks_it() {
    let server = TlsServer::start(&self_signed(&["other.test"]), ok()).await;
    let got = fetch_with(&TrustMode::AcceptInvalid, &server).await;
    assert_eq!(got, Ok(TlsStatus::Unverified));
}

/// Records, per OS, whether the platform verifier honours injected extra roots (the "public CA"
/// case). Where it does not, the library relies on the webpki path (OI-10). The result is printed as
/// `EXTRA_ROOT_SUPPORT` for the Gate 0 outcome; Linux is additionally asserted.
#[tokio::test]
async fn platform_verifier_extra_root_support_is_recorded() {
    let pki = TestPki::new();
    let server = TlsServer::start(&pki.issue(&["gpu1.test"]), ok()).await;
    let mode = TrustMode::PlatformWithExtraRoots(vec![pki.root_der()]);
    let outcome = match Transport::new(&mode, Duration::from_secs(2)) {
        Err(e) => format!("unsupported (verifier construction failed: {e})"),
        Ok(_) => match fetch_with(&mode, &server).await {
            Ok(TlsStatus::Verified) => "supported".to_owned(),
            other => format!("unsupported ({other:?})"),
        },
    };
    eprintln!("EXTRA_ROOT_SUPPORT os={} {outcome}", std::env::consts::OS);
    if cfg!(target_os = "linux") {
        assert_eq!(outcome, "supported");
    }
}
