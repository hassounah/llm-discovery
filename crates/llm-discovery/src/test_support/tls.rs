//! An in-test rustls server and an rcgen PKI (ring provider). Promoted from the Gate 0 spike.

use std::net::SocketAddr;
use std::sync::{Arc, Mutex, PoisonError};

use rcgen::{
    BasicConstraints, Certificate, CertificateParams, DnType, IsCa, KeyPair, KeyUsagePurpose,
    date_time_ymd,
};
use rustls::ServerConfig;
use rustls::crypto::{CryptoProvider, ring};
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};
use tokio::io::AsyncWriteExt;
use tokio::net::TcpListener;
use tokio::task::JoinHandle;
use tokio_rustls::TlsAcceptor;

use super::raw::{Reply, read_head};

/// The ring provider. This file is also included by `tests/support`, so it uses no crate items.
#[allow(deprecated)]
fn provider() -> Arc<CryptoProvider> {
    Arc::new(ring::default_provider())
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A leaf certificate with its key.
pub(crate) struct Leaf {
    pub(crate) cert: CertificateDer<'static>,
    pub(crate) key: PrivatePkcs8KeyDer<'static>,
}

/// A throwaway root CA that signs leaves.
pub(crate) struct TestPki {
    root: Certificate,
    root_key: KeyPair,
}

impl TestPki {
    /// Creates a fresh root.
    pub(crate) fn new() -> Self {
        let mut params = CertificateParams::new(Vec::<String>::new()).expect("params");
        params
            .distinguished_name
            .push(DnType::CommonName, "llm-discovery Test Root");
        params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
        params.key_usages = vec![KeyUsagePurpose::KeyCertSign, KeyUsagePurpose::CrlSign];
        let root_key = KeyPair::generate().expect("key");
        let root = params.self_signed(&root_key).expect("self-signed root");
        Self { root, root_key }
    }

    /// The root certificate in DER.
    pub(crate) fn root_der(&self) -> CertificateDer<'static> {
        self.root.der().clone()
    }

    /// The root certificate as a PEM blob.
    pub(crate) fn root_pem(&self) -> String {
        self.root.pem()
    }

    /// A leaf for `names`, signed by the root.
    pub(crate) fn issue(&self, names: &[&str]) -> Leaf {
        self.issue_inner(names, false)
    }

    /// A leaf for `names`, signed by the root, that expired in 2001.
    pub(crate) fn issue_expired(&self, names: &[&str]) -> Leaf {
        self.issue_inner(names, true)
    }

    fn issue_inner(&self, names: &[&str], expired: bool) -> Leaf {
        let mut params =
            CertificateParams::new(names.iter().map(|n| (*n).to_owned()).collect::<Vec<_>>())
                .expect("params");
        if expired {
            params.not_before = date_time_ymd(2000, 1, 1);
            params.not_after = date_time_ymd(2001, 1, 1);
        }
        let key = KeyPair::generate().expect("key");
        let cert = params
            .signed_by(&key, &self.root, &self.root_key)
            .expect("leaf");
        Leaf {
            cert: cert.der().clone(),
            key: PrivatePkcs8KeyDer::from(key.serialize_der()),
        }
    }
}

impl Default for TestPki {
    fn default() -> Self {
        Self::new()
    }
}

/// A self-signed leaf (not chained to any root).
pub(crate) fn self_signed(names: &[&str]) -> Leaf {
    let params = CertificateParams::new(names.iter().map(|n| (*n).to_owned()).collect::<Vec<_>>())
        .expect("params");
    let key = KeyPair::generate().expect("key");
    let cert = params.self_signed(&key).expect("self-signed");
    Leaf {
        cert: cert.der().clone(),
        key: PrivatePkcs8KeyDer::from(key.serialize_der()),
    }
}

/// One accepted TLS connection.
#[derive(Clone, Debug)]
pub(crate) struct TlsAccept {
    pub(crate) peer: SocketAddr,
    /// The SNI the client sent, if the handshake got that far.
    pub(crate) sni: Option<String>,
}

/// A running TLS server answering every request with a fixed raw HTTP response.
pub(crate) struct TlsServer {
    /// Bound address.
    pub(crate) addr: SocketAddr,
    accepts: Arc<Mutex<Vec<TlsAccept>>>,
    requests: Arc<Mutex<Vec<String>>>,
    task: JoinHandle<()>,
}

impl TlsServer {
    /// Starts on `127.0.0.1` with an ephemeral port.
    pub(crate) async fn start(leaf: &Leaf, response: Vec<u8>) -> Self {
        let listener = TcpListener::bind(("127.0.0.1", 0)).await.expect("bind");
        Self::start_on(listener, leaf, response)
    }

    /// Starts on an already bound listener.
    pub(crate) fn start_on(listener: TcpListener, leaf: &Leaf, response: Vec<u8>) -> Self {
        Self::start_with(listener, leaf, Arc::new(move |_: &str| response.clone()))
    }

    /// Starts on `127.0.0.1` answering each request with what `respond` builds from its head, so
    /// a response can depend on a header (such as `Authorization`).
    pub(crate) async fn start_responding(
        leaf: &Leaf,
        respond: impl Fn(&str) -> Vec<u8> + Send + Sync + 'static,
    ) -> Self {
        let listener = TcpListener::bind(("127.0.0.1", 0)).await.expect("bind");
        Self::start_with(listener, leaf, Arc::new(respond))
    }

    fn start_with(listener: TcpListener, leaf: &Leaf, response: Reply) -> Self {
        let addr = listener.local_addr().expect("local_addr");
        let config = ServerConfig::builder_with_provider(provider())
            .with_safe_default_protocol_versions()
            .expect("versions")
            .with_no_client_auth()
            .with_single_cert(
                vec![leaf.cert.clone()],
                PrivateKeyDer::Pkcs8(leaf.key.clone_key()),
            )
            .expect("server config");
        let acceptor = TlsAcceptor::from(Arc::new(config));
        let accepts = Arc::new(Mutex::new(Vec::new()));
        let requests = Arc::new(Mutex::new(Vec::new()));
        let task = tokio::spawn({
            let accepts = Arc::clone(&accepts);
            let requests = Arc::clone(&requests);
            async move {
                loop {
                    let Ok((stream, peer)) = listener.accept().await else {
                        return;
                    };
                    let acceptor = acceptor.clone();
                    let accepts = Arc::clone(&accepts);
                    let requests = Arc::clone(&requests);
                    let response = Arc::clone(&response);
                    tokio::spawn(async move {
                        let Ok(mut tls) = acceptor.accept(stream).await else {
                            lock(&accepts).push(TlsAccept { peer, sni: None });
                            return;
                        };
                        let sni = tls.get_ref().1.server_name().map(str::to_owned);
                        lock(&accepts).push(TlsAccept { peer, sni });
                        while let Some(head) = read_head(&mut tls).await {
                            let reply = response(&head);
                            lock(&requests).push(head);
                            if tls.write_all(&reply).await.is_err() {
                                return;
                            }
                        }
                    });
                }
            }
        });
        Self {
            addr,
            accepts,
            requests,
            task,
        }
    }

    /// Every accepted connection, in order.
    pub(crate) fn accepts(&self) -> Vec<TlsAccept> {
        lock(&self.accepts).clone()
    }

    /// Request heads received over completed handshakes.
    pub(crate) fn requests(&self) -> Vec<String> {
        lock(&self.requests).clone()
    }
}

impl Drop for TlsServer {
    fn drop(&mut self) {
        self.task.abort();
    }
}
