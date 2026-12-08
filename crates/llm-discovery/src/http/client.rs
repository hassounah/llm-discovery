//! The real transport: reqwest 0.13 with an explicit ring `ClientConfig` and a pinning resolver
//! (Gate 0, option A).
//!
//! **Property 1b design.** [`HttpTransport`] owns one shared `rustls::ClientConfig` (so roots are
//! loaded once). Every scan ([`ScanTransport`]) owns its clients, and within a scan there is one
//! `reqwest::Client` per (host name, pin set), each with a resolver that returns exactly that set.
//! The reqwest pool is keyed by name and port, not address, so separate clients keep separate pools:
//! a pooled connection can never carry a request to an address pinned for another scan or for
//! another endpoint that shares the name. Clients and pin entries are dropped when the scan ends, and
//! a gauge counts live entries.

use std::collections::HashMap;
use std::net::{IpAddr, SocketAddr};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use reqwest::dns::{Addrs, Name, Resolve, Resolving};
use reqwest::redirect::Policy;

use super::classify::UnpinnedHost;
use super::tls::{self, TrustMode};
use super::transport::{BodyClass, FetchError, FetchFuture, Origin, RequestSpec, Transport};
use crate::credentials::Credential;
use crate::pipeline::limits::MemoryBudget;

/// Default `Fingerprint` body cap: 64 KiB.
pub(crate) const DEFAULT_FINGERPRINT_BYTES: usize = 64 * 1024;
/// Default `List` and `Enrich` body cap: 4 MiB.
pub(crate) const DEFAULT_MAX_BYTES: usize = 4 * 1024 * 1024;

/// The address set one client may connect to: a single name pinned to a single set. It lives as long
/// as its client, and a transport-wide gauge counts the live entries.
#[derive(Debug)]
pub(crate) struct PinMap {
    map: Mutex<HashMap<String, Vec<IpAddr>>>,
    gauge: Arc<AtomicUsize>,
    /// Shared by every client of the scan.
    unpinned_lookups: Arc<AtomicUsize>,
}

impl PinMap {
    fn new(gauge: Arc<AtomicUsize>, unpinned_lookups: Arc<AtomicUsize>) -> Arc<Self> {
        Arc::new(Self {
            map: Mutex::new(HashMap::new()),
            gauge,
            unpinned_lookups,
        })
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, HashMap<String, Vec<IpAddr>>> {
        self.map.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Pins `host` to `ips`. A client is built per (name, pin set), so this runs once per client.
    fn insert(&self, host: &str, ips: &[IpAddr]) {
        let mut map = self.lock();
        if map
            .insert(host.to_ascii_lowercase(), ips.to_vec())
            .is_none()
        {
            self.gauge.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn clear(&self) {
        let mut map = self.lock();
        self.gauge.fetch_sub(map.len(), Ordering::SeqCst);
        map.clear();
    }

    fn lookup(&self, name: &str) -> Option<Vec<IpAddr>> {
        let found = self.lock().get(&name.to_ascii_lowercase()).cloned();
        if found.is_none() {
            self.unpinned_lookups.fetch_add(1, Ordering::SeqCst);
        }
        found
    }
}

/// Which client serves an origin: the lower-cased host and its sorted, de-duplicated pin set. The
/// reqwest pool is keyed by name and port, not address, so every distinct pin set needs its own
/// client (and pool) or a pooled connection could carry a request to another endpoint's address.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ClientKey {
    host: String,
    pins: Vec<IpAddr>,
}

impl ClientKey {
    fn of(origin: &Origin) -> Self {
        // IP literals never resolve and the pool is keyed by address and port, so every literal
        // shares one client instead of one per scanned host.
        if origin
            .host
            .trim_matches(['[', ']'])
            .parse::<IpAddr>()
            .is_ok()
        {
            return Self {
                host: String::new(),
                pins: Vec::new(),
            };
        }
        let mut pins = origin.pin.clone();
        pins.sort_unstable();
        pins.dedup();
        Self {
            host: origin.host.to_ascii_lowercase(),
            pins,
        }
    }
}

/// One client with the pins it resolves from.
#[derive(Debug)]
struct PinnedClient {
    client: reqwest::Client,
    pins: Arc<PinMap>,
}

/// Resolves only from the pin map. A name that is not pinned fails closed: system DNS is never used.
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
                None => {
                    Err(Box::new(UnpinnedHost(host)) as Box<dyn std::error::Error + Send + Sync>)
                }
            }
        })
    }
}

/// Settings for building a [`HttpTransport`].
#[derive(Debug, Clone)]
pub(crate) struct TransportConfig {
    /// The client's TCP connect timeout (`connect_timeout.max`).
    pub(crate) connect_timeout_max: Duration,
    /// The `User-Agent` header.
    pub(crate) user_agent: String,
    /// The `Fingerprint` body cap.
    pub(crate) fingerprint_bytes: usize,
    /// The `List` and `Enrich` body cap.
    pub(crate) max_bytes: usize,
}

impl Default for TransportConfig {
    fn default() -> Self {
        Self {
            connect_timeout_max: Duration::from_secs(2),
            user_agent: format!("llm-discovery/{}", env!("CARGO_PKG_VERSION")),
            fingerprint_bytes: DEFAULT_FINGERPRINT_BYTES,
            max_bytes: DEFAULT_MAX_BYTES,
        }
    }
}

/// The library-wide transport: the shared TLS configuration. It holds no per-scan state.
#[derive(Debug)]
pub(crate) struct HttpTransport {
    config: Arc<rustls::ClientConfig>,
    unverified: bool,
    settings: TransportConfig,
    gauge: Arc<AtomicUsize>,
}

impl HttpTransport {
    /// Builds the shared TLS configuration for `mode`.
    ///
    /// # Errors
    ///
    /// A rustls error from building the verifier or adding a root.
    pub(crate) fn new(mode: &TrustMode, settings: TransportConfig) -> Result<Self, rustls::Error> {
        Ok(Self {
            config: Arc::new(tls::build(mode)?),
            unverified: mode.is_unverified(),
            settings,
            gauge: Arc::new(AtomicUsize::new(0)),
        })
    }

    /// The number of live pin-map entries across all scans. Zero once every scan has ended.
    #[cfg(test)]
    pub(crate) fn pin_entries(&self) -> usize {
        self.gauge.load(Ordering::SeqCst)
    }

    /// Starts a scan. Its clients, pools and pin maps are its own and are created on demand, one per
    /// (name, pin set).
    pub(crate) fn begin_scan(&self) -> ScanTransport {
        ScanTransport {
            clients: Mutex::new(HashMap::new()),
            config: Arc::clone(&self.config),
            settings: self.settings.clone(),
            gauge: Arc::clone(&self.gauge),
            unpinned: Arc::new(AtomicUsize::new(0)),
            unverified: self.unverified,
            fingerprint_bytes: self.settings.fingerprint_bytes,
            max_bytes: self.settings.max_bytes,
            memory: None,
        }
    }
}

/// One scan's transport: a client, pool and pin map per (name, pin set), all dropped at scan end.
#[derive(Debug)]
pub(crate) struct ScanTransport {
    clients: Mutex<HashMap<ClientKey, PinnedClient>>,
    config: Arc<rustls::ClientConfig>,
    settings: TransportConfig,
    gauge: Arc<AtomicUsize>,
    unpinned: Arc<AtomicUsize>,
    pub(super) unverified: bool,
    pub(super) fingerprint_bytes: usize,
    pub(super) max_bytes: usize,
    pub(super) memory: Option<MemoryBudget>,
}

impl ScanTransport {
    /// Overrides the body caps.
    #[must_use]
    pub(crate) fn with_caps(mut self, fingerprint_bytes: usize, max_bytes: usize) -> Self {
        self.fingerprint_bytes = fingerprint_bytes;
        self.max_bytes = max_bytes;
        self
    }

    /// Ties JSON parsing to the scan's memory budget: a body whose parse charge (length plus 48 bytes
    /// per structural token) cannot fit the budget is refused as too large.
    #[must_use]
    pub(crate) fn with_memory_budget(mut self, budget: MemoryBudget) -> Self {
        self.memory = Some(budget);
        self
    }

    pub(super) fn cap(&self, class: BodyClass) -> usize {
        match class {
            BodyClass::Fingerprint => self.fingerprint_bytes,
            BodyClass::List | BodyClass::Enrich => self.max_bytes,
        }
    }

    /// Lookups of names that were not pinned (each one failed closed).
    #[cfg(test)]
    pub(crate) fn unpinned_lookups(&self) -> usize {
        self.unpinned.load(Ordering::SeqCst)
    }

    /// The number of clients (and so pools) this scan has created.
    #[cfg(test)]
    pub(crate) fn client_count(&self) -> usize {
        self.lock_clients().len()
    }

    fn lock_clients(&self) -> std::sync::MutexGuard<'_, HashMap<ClientKey, PinnedClient>> {
        self.clients.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The client for `origin`'s name and pin set, built on first use. A hostname with no addresses
    /// gets a client with no pin, so its connect fails closed; IP literals never resolve.
    pub(super) fn client_for(&self, origin: &Origin) -> Result<reqwest::Client, FetchError> {
        let key = ClientKey::of(origin);
        let mut clients = self.lock_clients();
        if let Some(found) = clients.get(&key) {
            return Ok(found.client.clone());
        }
        let pins = PinMap::new(Arc::clone(&self.gauge), Arc::clone(&self.unpinned));
        if !key.host.is_empty() && !key.pins.is_empty() {
            pins.insert(&key.host, &key.pins);
        }
        let built = reqwest::Client::builder()
            .redirect(Policy::none())
            .no_proxy()
            .http1_only()
            .tcp_nodelay(true)
            .pool_max_idle_per_host(1)
            .pool_idle_timeout(Duration::from_secs(2))
            .connect_timeout(self.settings.connect_timeout_max)
            .user_agent(self.settings.user_agent.as_str())
            .dns_resolver(Arc::new(PinningResolver(Arc::clone(&pins))))
            .tls_backend_preconfigured((*self.config).clone())
            .build();
        // The builder only fails for a TLS backend it cannot use or an invalid user agent, neither
        // reachable with the fixed configuration; a failure is reported as a fetch error.
        let client = match built {
            Ok(c) => c,
            Err(e) => {
                pins.clear();
                return Err(FetchError::Other(e.to_string().into()));
            }
        };
        clients.insert(
            key,
            PinnedClient {
                client: client.clone(),
                pins,
            },
        );
        Ok(client)
    }

    fn clear(&self) {
        let mut clients = self.lock_clients();
        for pinned in clients.values() {
            pinned.pins.clear();
        }
        clients.clear();
    }

    /// Ends the scan: removes its pin entries and drops its clients and pools.
    pub(crate) fn end(self) {
        self.clear();
    }
}

impl Drop for ScanTransport {
    fn drop(&mut self) {
        self.clear();
    }
}

impl Transport for ScanTransport {
    fn fetch<'a>(
        &'a self,
        origin: &'a Origin,
        req: &'a RequestSpec,
        class: BodyClass,
        auth: Option<&'a Credential>,
        timeout: Duration,
    ) -> FetchFuture<'a> {
        Box::pin(self.run(origin, req, class, auth, timeout))
    }
}
