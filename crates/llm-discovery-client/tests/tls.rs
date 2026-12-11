//! T10, the TLS parity matrix (S-M3): the client and the core build their TLS trust separately (K11), so the
//! same certificate chains are served to both and the outcomes must match, cell by cell.
//!
//! Chains: valid (with its CA), an unknown CA, expired, wrong host name, and a leaf whose handshake signature
//! is made by a different key. Modes: the options default, `ca_pem` (the valid CA) and `accept_invalid_certs`.

#![allow(clippy::expect_used, deprecated)] // test helpers outside `#[test]` fns; rustls' ring provider

use std::sync::{Arc, Mutex, PoisonError};

use llm_discovery::{ProbeError, Providers, ScanOptions, probe_with};
use llm_discovery_client::{
    ApiKey, ChatClient, ChatRequest, ClientError, ClientOptions, DiscoveredModel, ErrorKind,
    ProviderId, Url, chat_model_with,
};
use rcgen::{BasicConstraints, CertificateParams, IsCa, KeyPair, KeyUsagePurpose, date_time_ymd};
use rustls::ServerConfig;
use rustls::crypto::ring;
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};
use rustls::server::{ClientHello, ResolvesServerCert};
use rustls::sign::CertifiedKey;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio_rustls::TlsAcceptor;

const CHAT_OK: &str = r#"{"id":"c","object":"chat.completion","created":1,"model":"tiny","choices":[{"index":0,"message":{"role":"assistant","content":"hello"},"finish_reason":"stop"}]}"#;

struct Ca {
    pem: String,
    cert: rcgen::Certificate,
    key: KeyPair,
}

fn ca() -> Ca {
    let mut params = CertificateParams::new(Vec::<String>::new()).expect("params");
    params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
    params.key_usages = vec![KeyUsagePurpose::KeyCertSign];
    let key = KeyPair::generate().expect("key");
    let cert = params.self_signed(&key).expect("root");
    Ca {
        pem: cert.pem(),
        cert,
        key,
    }
}

/// A leaf for `name`, signed by `ca`; `expired` backdates its validity. Returns the certificate and its key.
fn leaf(ca: &Ca, name: &str, expired: bool) -> (CertificateDer<'static>, KeyPair) {
    let mut params = CertificateParams::new(vec![name.to_owned()]).expect("params");
    if expired {
        params.not_before = date_time_ymd(2000, 1, 1);
        params.not_after = date_time_ymd(2001, 1, 1);
    }
    let key = KeyPair::generate().expect("key");
    let cert = params
        .signed_by(&key, &ca.cert, &ca.key)
        .expect("a signed leaf");
    (cert.der().clone(), key)
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Chain {
    Valid,
    UnknownCa,
    Expired,
    WrongHost,
    BadSignature,
}

const CHAINS: [Chain; 5] = [
    Chain::Valid,
    Chain::UnknownCa,
    Chain::Expired,
    Chain::WrongHost,
    Chain::BadSignature,
];

/// Presents a certificate whose key is not the one the handshake is signed with.
#[derive(Debug)]
struct Resolver(Arc<CertifiedKey>);

impl ResolvesServerCert for Resolver {
    fn resolve(&self, _: ClientHello<'_>) -> Option<Arc<CertifiedKey>> {
        Some(Arc::clone(&self.0))
    }
}

/// The request heads a server received.
type Heads = Arc<Mutex<Vec<String>>>;

/// An https server for `chain` (signed by `trusted` unless it is `UnknownCa`). Returns the base URL.
async fn serve(chain: Chain, trusted: &Ca) -> (String, Heads) {
    let other = ca();
    let (der, key) = match chain {
        Chain::Valid | Chain::BadSignature => leaf(trusted, "127.0.0.1", false),
        Chain::UnknownCa => leaf(&other, "127.0.0.1", false),
        Chain::Expired => leaf(trusted, "127.0.0.1", true),
        Chain::WrongHost => leaf(trusted, "elsewhere.example", false),
    };
    let provider = Arc::new(ring::default_provider());
    let builder = ServerConfig::builder_with_provider(Arc::clone(&provider))
        .with_safe_default_protocol_versions()
        .expect("versions")
        .with_no_client_auth();
    let config = if chain == Chain::BadSignature {
        let unrelated = KeyPair::generate().expect("key");
        let signing = ring::sign::any_supported_type(&PrivateKeyDer::Pkcs8(
            PrivatePkcs8KeyDer::from(unrelated.serialize_der()),
        ))
        .expect("a signing key");
        builder.with_cert_resolver(Arc::new(Resolver(Arc::new(CertifiedKey::new(
            vec![der],
            signing,
        )))))
    } else {
        builder
            .with_single_cert(
                vec![der],
                PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(key.serialize_der())),
            )
            .expect("server config")
    };
    let acceptor = TlsAcceptor::from(Arc::new(config));
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let base = format!(
        "https://127.0.0.1:{}",
        listener.local_addr().expect("addr").port()
    );
    let heads: Heads = Arc::default();
    let seen = Arc::clone(&heads);
    tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                return;
            };
            let acceptor = acceptor.clone();
            let seen = Arc::clone(&seen);
            tokio::spawn(async move {
                let Ok(mut tls) = acceptor.accept(stream).await else {
                    return;
                };
                let mut head = Vec::new();
                let mut buf = [0_u8; 1024];
                while !head.windows(4).any(|w| w == b"\r\n\r\n") {
                    match tls.read(&mut buf).await {
                        Ok(0) | Err(_) => break,
                        Ok(n) => head.extend_from_slice(&buf[..n]),
                    }
                }
                seen.lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .push(String::from_utf8_lossy(&head).into_owned());
                let reply = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{CHAT_OK}",
                    CHAT_OK.len()
                );
                let _ = tls.write_all(reply.as_bytes()).await;
                let _ = tls.shutdown().await;
            });
        }
    });
    (base, heads)
}

fn record(base: &str) -> DiscoveredModel {
    let mut record = DiscoveredModel::at(base, "tiny").expect("a record");
    record.endpoint = record.endpoint.with_provider(ProviderId::VLLM);
    record.endpoint.openai_base_url =
        Some(Url::parse(&format!("{base}/v1")).expect("the OpenAI base URL"));
    record
}

#[derive(Clone, Copy, Debug)]
enum Mode {
    Default,
    CustomCa,
    AcceptInvalid,
}

fn client_options(mode: Mode, ca: &Ca) -> ClientOptions {
    let builder = ClientOptions::builder();
    match mode {
        Mode::Default => builder,
        Mode::CustomCa => builder.ca_pem(ca.pem.clone().into_bytes()),
        Mode::AcceptInvalid => builder.accept_invalid_certs(true),
    }
    .build()
    .expect("options")
}

fn core_options(mode: Mode, ca: &Ca) -> ScanOptions {
    let builder = ScanOptions::builder();
    match mode {
        Mode::Default => builder,
        Mode::CustomCa => builder.ca_pem(ca.pem.clone().into_bytes()),
        Mode::AcceptInvalid => builder.accept_invalid_certs(true),
    }
    .build()
    .expect("options")
}

/// Whether the client's handshake with `base` failed, and the error when something else went wrong.
async fn client_tls_failed(base: &str, options: &ClientOptions) -> bool {
    let client = chat_model_with(&record(base), None, options).expect("a client");
    match client.chat(ChatRequest::from("hi")).await {
        Ok(_) => false,
        Err(error) if error.kind() == ErrorKind::Tls => true,
        Err(other) => panic!("neither a reply nor a TLS error: {other}"),
    }
}

/// Whether the core's handshake with `base` failed.
async fn core_tls_failed(base: &str, options: &ScanOptions) -> bool {
    matches!(
        probe_with(base, &Providers::builtin(), options).await,
        Err(ProbeError::Tls { .. })
    )
}

/// What a correct verifier does with `chain` in `mode`: fail the handshake or complete it.
fn expected_failure(chain: Chain, mode: Mode) -> bool {
    match (mode, chain) {
        // A handshake signature is checked even when certificates are not.
        (_, Chain::BadSignature) => true,
        (Mode::AcceptInvalid, _) => false,
        (Mode::CustomCa, Chain::Valid) => false,
        // The default trusts the platform roots only: our test CA is not one of them.
        _ => true,
    }
}

/// How many request heads `heads` holds: a request only arrives once a handshake has completed.
fn arrived(heads: &Heads) -> usize {
    heads.lock().unwrap_or_else(PoisonError::into_inner).len()
}

#[tokio::test]
async fn the_client_and_the_core_agree_on_every_chain_and_mode() {
    let trusted = ca();
    let mut cells = Vec::new();
    for chain in CHAINS {
        let (base, heads) = serve(chain, &trusted).await;
        for mode in [Mode::Default, Mode::CustomCa, Mode::AcceptInvalid] {
            let before = arrived(&heads);
            let ours = client_tls_failed(&base, &client_options(mode, &trusted)).await;
            let after_client = arrived(&heads);
            let core = core_tls_failed(&base, &core_options(mode, &trusted)).await;
            let after_core = arrived(&heads);
            // Each side must have reached the server exactly when its handshake completed: a refused
            // connect or a DNS failure would otherwise pass as "not a TLS error".
            assert_eq!(
                after_client > before,
                !ours,
                "client: {chain:?} under {mode:?}: handshake and request evidence disagree"
            );
            assert_eq!(
                after_core > after_client,
                !core,
                "core: {chain:?} under {mode:?}: handshake and request evidence disagree"
            );
            cells.push((chain, mode, ours, core));
        }
    }
    for (chain, mode, ours, core) in &cells {
        let wanted = expected_failure(*chain, *mode);
        assert_eq!(
            *ours,
            wanted,
            "client: {chain:?} under {mode:?} should {} the handshake",
            if wanted { "fail" } else { "complete" }
        );
        assert_eq!(
            ours, core,
            "client and core disagree on {chain:?} under {mode:?}"
        );
    }
    assert_eq!(cells.len(), 15);
}

#[tokio::test]
async fn a_tls_error_names_no_path_and_no_certificate_bytes() {
    let trusted = ca();
    let (base, _) = serve(Chain::UnknownCa, &trusted).await;
    let client = chat_model_with(
        &record(&base),
        None,
        &ClientOptions::builder().build().expect("options"),
    )
    .expect("a client");
    let error: ClientError = client
        .chat(ChatRequest::from("hi"))
        .await
        .expect_err("an unknown CA");
    let shown = format!("{error} {error:?}");
    assert_eq!(error.kind(), ErrorKind::Tls);
    assert!(!shown.contains("/v1/chat"), "{shown}");
    assert!(!shown.contains("BEGIN CERTIFICATE"), "{shown}");
    assert!(!shown.contains('\n'), "{shown:?}");
}

#[test]
fn a_ca_over_one_mebibyte_is_refused_when_the_options_are_built() {
    let error = ClientOptions::builder()
        .ca_pem(vec![b'#'; 1024 * 1024 + 1])
        .build()
        .expect_err("too large");
    assert_eq!(error.kind(), ErrorKind::Config, "{error}");
    // Exactly the cap is not refused for its size (it is refused as not holding a certificate).
    let at_the_cap = ClientOptions::builder()
        .ca_pem(vec![b'#'; 1024 * 1024])
        .build();
    let error = at_the_cap.expect_err("not a certificate");
    assert!(!error.to_string().contains("1 MiB"), "{error}");
}

#[test]
fn ca_bytes_never_appear_in_debug() {
    let trusted = ca();
    let options = client_options(Mode::CustomCa, &trusted);
    let shown = format!("{options:?}");
    let body = trusted
        .pem
        .lines()
        .nth(1)
        .expect("a PEM body line")
        .to_owned();
    assert!(!shown.contains("BEGIN CERTIFICATE"), "{shown}");
    assert!(!shown.contains(&body), "{shown}");
}

const KEY: &str = "sk-tls-canary-0f8e7d6c5b";

fn keyed(options: &ClientOptions) -> Result<ChatClient, ClientError> {
    let record = record("https://127.0.0.1:9");
    chat_model_with(&record, Some(ApiKey::new(KEY).expect("a key")), options)
}

#[test]
fn a_key_over_unverified_tls_is_refused_unless_both_options_say_so() {
    // accept_invalid_certs alone: refused, and the error names neither the key nor a remedy that leaks it.
    let refused = keyed(
        &ClientOptions::builder()
            .accept_invalid_certs(true)
            .build()
            .expect("options"),
    )
    .expect_err("refused");
    assert!(
        matches!(refused, ClientError::KeyOverUnverifiedTls { .. }),
        "{refused:?}"
    );
    assert!(!format!("{refused} {refused:?}").contains(KEY));
    // With the explicit opt-in: allowed.
    assert!(
        keyed(
            &ClientOptions::builder()
                .accept_invalid_certs(true)
                .send_key_over_unverified_tls(true)
                .build()
                .expect("options"),
        )
        .is_ok()
    );
    // The opt-in without unverified TLS changes nothing: the key is fine on a verified connection.
    assert!(
        keyed(
            &ClientOptions::builder()
                .send_key_over_unverified_tls(true)
                .build()
                .expect("options")
        )
        .is_ok()
    );
    // Verified TLS, no opt-in: allowed.
    assert!(keyed(&ClientOptions::builder().build().expect("options")).is_ok());
}

#[tokio::test]
async fn the_key_reaches_an_unverified_server_only_after_the_opt_in() {
    let trusted = ca();
    let (base, heads) = serve(Chain::UnknownCa, &trusted).await;
    let options = ClientOptions::builder()
        .accept_invalid_certs(true)
        .send_key_over_unverified_tls(true)
        .build()
        .expect("options");
    let client = chat_model_with(
        &record(&base),
        Some(ApiKey::new(KEY).expect("a key")),
        &options,
    )
    .expect("a client");
    client.chat(ChatRequest::from("hi")).await.expect("a reply");
    let seen = heads.lock().unwrap_or_else(PoisonError::into_inner).clone();
    assert_eq!(seen.len(), 1);
    assert!(
        seen[0]
            .to_ascii_lowercase()
            .contains(&format!("authorization: bearer {KEY}").to_ascii_lowercase()),
        "{}",
        seen[0]
    );

    // Refused without the opt-in, so nothing is ever sent.
    let (base, heads) = serve(Chain::UnknownCa, &trusted).await;
    let refused = chat_model_with(
        &record(&base),
        Some(ApiKey::new(KEY).expect("a key")),
        &ClientOptions::builder()
            .accept_invalid_certs(true)
            .build()
            .expect("options"),
    );
    assert!(
        matches!(refused, Err(ClientError::KeyOverUnverifiedTls { .. })),
        "{refused:?}"
    );
    assert!(
        heads
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_empty()
    );
}
