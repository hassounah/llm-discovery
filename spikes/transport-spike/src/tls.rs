//! In-test rustls server and rcgen PKI. Uses only std, tokio, tokio-rustls, rustls and rcgen
//! (ring provider) so it can be promoted unchanged into the library's `test_support`.

use std::net::SocketAddr;
use std::sync::{Arc, Mutex};

use rcgen::{
    BasicConstraints, Certificate, CertificateParams, DnType, IsCa, KeyPair, KeyUsagePurpose,
    date_time_ymd,
};
use rustls::ServerConfig;
use rustls::crypto::ring;
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};
use tokio::io::AsyncWriteExt;
use tokio::net::TcpListener;
use tokio::task::JoinHandle;
use tokio_rustls::TlsAcceptor;

use super::raw::read_head;

/// A leaf certificate with its key.
pub struct Leaf {
    /// DER certificate.
    pub cert: CertificateDer<'static>,
    /// PKCS#8 private key.
    pub key: PrivatePkcs8KeyDer<'static>,
}

/// A throwaway root CA that signs leaves.
pub struct TestPki {
    root: Certificate,
    root_key: KeyPair,
}

impl TestPki {
    /// Create a fresh root.
    pub fn new() -> TestPki {
        let mut params = CertificateParams::new(Vec::<String>::new()).expect("params");
        params
            .distinguished_name
            .push(DnType::CommonName, "Spike Test Root");
        params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
        params.key_usages = vec![KeyUsagePurpose::KeyCertSign, KeyUsagePurpose::CrlSign];
        let root_key = KeyPair::generate().expect("key");
        let root = params.self_signed(&root_key).expect("self-signed root");
        TestPki { root, root_key }
    }

    /// Root certificate in DER.
    pub fn root_der(&self) -> CertificateDer<'static> {
        self.root.der().clone()
    }

    /// Root certificate as a PEM blob.
    pub fn root_pem(&self) -> String {
        self.root.pem()
    }

    /// A leaf for `names`, signed by the root.
    pub fn issue(&self, names: &[&str]) -> Leaf {
        self.issue_inner(names, false)
    }

    /// A leaf for `names`, signed by the root, that expired in 2001.
    pub fn issue_expired(&self, names: &[&str]) -> Leaf {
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
pub fn self_signed(names: &[&str]) -> Leaf {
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
pub struct TlsAccept {
    /// Peer address.
    pub peer: SocketAddr,
    /// SNI sent by the client, if the handshake got that far.
    pub sni: Option<String>,
}

/// A running TLS server answering every request with a fixed raw HTTP response.
pub struct TlsServer {
    /// Bound address.
    pub addr: SocketAddr,
    accepts: Arc<Mutex<Vec<TlsAccept>>>,
    requests: Arc<Mutex<Vec<String>>>,
    task: JoinHandle<()>,
}

impl TlsServer {
    /// Start on `127.0.0.1` with an ephemeral port.
    pub async fn start(leaf: &Leaf, response: Vec<u8>) -> TlsServer {
        let listener = TcpListener::bind(("127.0.0.1", 0)).await.expect("bind");
        Self::start_on(listener, leaf, response)
    }

    /// Start on an already bound listener.
    #[allow(deprecated)] // ring::default_provider, see tls_config::provider
    pub fn start_on(listener: TcpListener, leaf: &Leaf, response: Vec<u8>) -> TlsServer {
        let response = Arc::new(response);
        let addr = listener.local_addr().expect("local_addr");
        let config = ServerConfig::builder_with_provider(Arc::new(ring::default_provider()))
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
            let accepts = accepts.clone();
            let requests = requests.clone();
            async move {
                loop {
                    let Ok((stream, peer)) = listener.accept().await else {
                        return;
                    };
                    let acceptor = acceptor.clone();
                    let accepts = accepts.clone();
                    let requests = requests.clone();
                    let response = response.clone();
                    tokio::spawn(async move {
                        let Ok(mut tls) = acceptor.accept(stream).await else {
                            accepts
                                .lock()
                                .expect("lock")
                                .push(TlsAccept { peer, sni: None });
                            return;
                        };
                        let sni = tls.get_ref().1.server_name().map(str::to_owned);
                        accepts.lock().expect("lock").push(TlsAccept { peer, sni });
                        while let Some(head) = read_head(&mut tls).await {
                            requests.lock().expect("lock").push(head);
                            if tls.write_all(&response).await.is_err() {
                                return;
                            }
                        }
                    });
                }
            }
        });
        TlsServer {
            addr,
            accepts,
            requests,
            task,
        }
    }

    /// Every accepted connection, in order.
    pub fn accepts(&self) -> Vec<TlsAccept> {
        self.accepts.lock().expect("lock").clone()
    }

    /// Request heads received over completed handshakes.
    pub fn requests(&self) -> Vec<String> {
        self.requests.lock().expect("lock").clone()
    }
}

impl Drop for TlsServer {
    fn drop(&mut self) {
        self.task.abort();
    }
}
