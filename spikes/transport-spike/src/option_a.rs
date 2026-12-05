//! Transport option A: reqwest 0.13 (`rustls-no-provider`) with a pinning resolver.
//!
//! Property 1b design (recorded for the Gate 0 outcome): the `Transport` owns one shared
//! `rustls::ClientConfig` (so no root reload), and every scan gets its own `reqwest::Client` with its
//! own pin map. Different scans therefore never share a pool. Pin-map entries are removed when the
//! scan ends, and a gauge counts live entries.

use std::collections::HashMap;
use std::net::{IpAddr, SocketAddr};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use reqwest::dns::{Addrs, Name, Resolve, Resolving};
use reqwest::header::{ACCEPT_ENCODING, HeaderMap, LOCATION};
use reqwest::redirect::Policy;
use rustls::ClientConfig;
use url::Url;

use crate::classify::{FetchError, UnpinnedHost, classify};
use crate::tls_config::{TrustMode, build};

/// Maximum redirect hops for anonymous requests.
pub const MAX_HOPS: usize = 3;

/// Scheme, host and port of a target. `host` is the name used for SNI and verification.
#[derive(Clone, Debug)]
pub struct Origin {
    /// `https` when true.
    pub https: bool,
    /// Host name or IP literal.
    pub host: String,
    /// Port.
    pub port: u16,
}

impl Origin {
    fn url(&self, path: &str) -> Result<Url, FetchError> {
        let scheme = if self.https { "https" } else { "http" };
        let host = if self.host.contains(':') {
            format!("[{}]", self.host)
        } else {
            self.host.clone()
        };
        // A path that does not start with `/` could be parsed as part of the authority (userinfo).
        if !path.starts_with('/') {
            return Err(FetchError::Other(
                "request path must start with '/'".to_owned(),
            ));
        }
        Url::parse(&format!("{scheme}://{host}:{}{path}", self.port))
            .map_err(|e| FetchError::Other(e.to_string()))
    }
}

/// Whether the TLS peer was verified.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TlsStatus {
    /// Plain HTTP.
    NotTls,
    /// Certificate verified.
    Verified,
    /// Handshake completed with `accept_invalid_certs`.
    Unverified,
}

/// A completed fetch.
#[derive(Debug)]
pub struct Fetched {
    /// Final status.
    pub status: u16,
    /// Response headers.
    pub headers: HeaderMap,
    /// Body, at most `cap` bytes.
    pub body: Vec<u8>,
    /// TLS status of the connection.
    pub tls: TlsStatus,
    /// Redirect hops followed.
    pub hops: usize,
}

/// Per-scan pin map with a global gauge of live entries.
pub struct PinMap {
    map: Mutex<HashMap<String, Vec<IpAddr>>>,
    gauge: Arc<AtomicUsize>,
    unpinned_lookups: AtomicUsize,
}

impl PinMap {
    fn new(gauge: Arc<AtomicUsize>) -> Arc<PinMap> {
        Arc::new(PinMap {
            map: Mutex::new(HashMap::new()),
            gauge,
            unpinned_lookups: AtomicUsize::new(0),
        })
    }

    fn set(&self, new: HashMap<String, Vec<IpAddr>>) {
        let mut map = self.map.lock().expect("lock");
        self.gauge.fetch_sub(map.len(), Ordering::SeqCst);
        self.gauge.fetch_add(new.len(), Ordering::SeqCst);
        *map = new;
    }

    fn clear(&self) {
        self.set(HashMap::new());
    }

    fn lookup(&self, name: &str) -> Option<Vec<IpAddr>> {
        let found = self
            .map
            .lock()
            .expect("lock")
            .get(&name.to_ascii_lowercase())
            .cloned();
        if found.is_none() {
            self.unpinned_lookups.fetch_add(1, Ordering::SeqCst);
        }
        found
    }
}

struct PinningResolver(Arc<PinMap>);

impl Resolve for PinningResolver {
    fn resolve(&self, name: Name) -> Resolving {
        let found = self.0.lookup(name.as_str());
        let host = name.as_str().to_owned();
        Box::pin(async move {
            match found {
                // Port 0 is replaced by the URL's explicit port.
                Some(ips) => {
                    Ok(Box::new(ips.into_iter().map(|ip| SocketAddr::new(ip, 0))) as Addrs)
                }
                // Fail closed: never fall back to system DNS.
                None => {
                    Err(Box::new(UnpinnedHost(host)) as Box<dyn std::error::Error + Send + Sync>)
                }
            }
        })
    }
}

/// The scanner-wide transport: shared TLS config, no per-scan state.
pub struct Transport {
    config: Arc<ClientConfig>,
    unverified: bool,
    connect_timeout_max: Duration,
    gauge: Arc<AtomicUsize>,
}

impl Transport {
    /// Build the shared TLS config for `mode`.
    pub fn new(
        mode: &TrustMode,
        connect_timeout_max: Duration,
    ) -> Result<Transport, rustls::Error> {
        Ok(Transport {
            config: Arc::new(build(mode)?),
            unverified: mode.is_unverified(),
            connect_timeout_max,
            gauge: Arc::new(AtomicUsize::new(0)),
        })
    }

    /// Number of live pin-map entries across all scans (must be zero after scans end).
    pub fn pin_entries(&self) -> usize {
        self.gauge.load(Ordering::SeqCst)
    }

    /// Start a scan with its own client and pin map.
    pub fn begin_scan(&self, pins: HashMap<String, Vec<IpAddr>>) -> Scan {
        let pin_map = PinMap::new(self.gauge.clone());
        pin_map.set(
            pins.into_iter()
                .map(|(k, v)| (k.to_ascii_lowercase(), v))
                .collect(),
        );
        let client = reqwest::Client::builder()
            .redirect(Policy::none())
            .no_proxy()
            .http1_only()
            .tcp_nodelay(true)
            .pool_max_idle_per_host(1)
            .pool_idle_timeout(Duration::from_secs(2))
            .connect_timeout(self.connect_timeout_max)
            .user_agent("llm-discovery-spike")
            .dns_resolver(Arc::new(PinningResolver(pin_map.clone())))
            .tls_backend_preconfigured((*self.config).clone())
            .build()
            .expect("client");
        Scan {
            client,
            pins: pin_map,
            unverified: self.unverified,
        }
    }
}

/// One scan: a client plus its pin map.
pub struct Scan {
    client: reqwest::Client,
    pins: Arc<PinMap>,
    unverified: bool,
}

impl Scan {
    /// Replace the pins of a live scan. Only used by the negative-control test that shows why a
    /// shared client is unsafe.
    pub fn replace_pins(&self, pins: HashMap<String, Vec<IpAddr>>) {
        self.pins.set(
            pins.into_iter()
                .map(|(k, v)| (k.to_ascii_lowercase(), v))
                .collect(),
        );
    }

    /// Lookups of names that were not pinned (each failed closed).
    pub fn unpinned_lookups(&self) -> usize {
        self.pins.unpinned_lookups.load(Ordering::SeqCst)
    }

    /// End the scan: remove its pin entries and drop its client (and pool).
    pub fn end(self) {
        self.pins.clear();
    }

    /// GET `path` on `origin`. `timeout` bounds connect + response + body. Anonymous requests follow
    /// at most [`MAX_HOPS`] same-origin redirects; authenticated requests never follow.
    pub async fn fetch(
        &self,
        origin: &Origin,
        path: &str,
        bearer: Option<&str>,
        cap: usize,
        timeout: Duration,
    ) -> Result<Fetched, FetchError> {
        let deadline = Instant::now() + timeout;
        let mut url = origin.url(path)?;
        let mut hops = 0usize;
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(FetchError::Timeout);
            }
            let mut req = self
                .client
                .get(url.clone())
                .header(ACCEPT_ENCODING, "identity")
                .timeout(remaining);
            if let Some(token) = bearer {
                req = req.bearer_auth(token);
            }
            let mut resp = req.send().await.map_err(|e| classify(&e))?;
            let status = resp.status();
            // Only these statuses carry a followable redirect. Any other 3xx (304, 300, 305, ...) and
            // a followable status without `Location` are returned as ordinary responses.
            let followable = matches!(status.as_u16(), 301 | 302 | 303 | 307 | 308);
            if followable && bearer.is_none() && resp.headers().contains_key(LOCATION) {
                let location = resp
                    .headers()
                    .get(LOCATION)
                    .and_then(|v| v.to_str().ok())
                    .ok_or(FetchError::Redirect)?;
                let next = url.join(location).map_err(|_| FetchError::Redirect)?;
                hops += 1;
                if hops > MAX_HOPS || !same_origin(&url, &next) {
                    return Err(FetchError::Redirect);
                }
                url = next;
                continue;
            }
            if resp.content_length().is_some_and(|n| n > cap as u64) {
                return Err(FetchError::BodyTooLarge);
            }
            let mut body = Vec::new();
            while let Some(chunk) = resp.chunk().await.map_err(|e| classify(&e))? {
                if body.len() + chunk.len() > cap {
                    return Err(FetchError::BodyTooLarge);
                }
                body.extend_from_slice(&chunk);
            }
            let tls = match (url.scheme() == "https", self.unverified) {
                (false, _) => TlsStatus::NotTls,
                (true, true) => TlsStatus::Unverified,
                (true, false) => TlsStatus::Verified,
            };
            return Ok(Fetched {
                status: status.as_u16(),
                headers: resp.headers().clone(),
                body,
                tls,
                hops,
            });
        }
    }
}

impl Drop for Scan {
    fn drop(&mut self) {
        self.pins.clear();
    }
}

/// True same-origin: scheme, host and port equal, and no userinfo.
fn same_origin(a: &Url, b: &Url) -> bool {
    a.scheme() == b.scheme()
        && a.host_str() == b.host_str()
        && a.port_or_known_default() == b.port_or_known_default()
        && b.username().is_empty()
        && b.password().is_none()
}
