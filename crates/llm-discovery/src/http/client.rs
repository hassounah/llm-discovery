//! The real transport: reqwest 0.13 with an explicit ring `ClientConfig` and a pinning resolver
//! (Gate 0, option A).
//!
//! **Property 1b design.** [`HttpTransport`] owns one shared `rustls::ClientConfig` (so roots are
//! loaded once), and every scan gets its own `reqwest::Client` with its own pin map
//! ([`ScanTransport`]). Different scans therefore never share a connection pool, so a pooled connection
//! can never carry a request to an address that was pinned for another scan. Pin-map entries are removed
//! when the scan ends, and a gauge counts live entries.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::net::{IpAddr, SocketAddr};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use reqwest::dns::{Addrs, Name, Resolve, Resolving};
use reqwest::redirect::Policy;

use super::classify::UnpinnedHost;
use super::tls::{self, TrustMode};
use super::transport::{BodyClass, FetchFuture, Origin, RequestSpec, Transport};
use crate::credentials::Credential;
use crate::pipeline::limits::MemoryBudget;

/// Default `Fingerprint` body cap: 64 KiB.
pub(crate) const DEFAULT_FINGERPRINT_BYTES: usize = 64 * 1024;
/// Default `List` and `Enrich` body cap: 4 MiB.
pub(crate) const DEFAULT_MAX_BYTES: usize = 4 * 1024 * 1024;

/// Per-scan pin map, with a transport-wide gauge of live entries.
#[derive(Debug)]
pub(crate) struct PinMap {
    map: Mutex<HashMap<String, Vec<IpAddr>>>,
    gauge: Arc<AtomicUsize>,
    unpinned_lookups: AtomicUsize,
}

impl PinMap {
    fn new(gauge: Arc<AtomicUsize>) -> Arc<Self> {
        Arc::new(Self {
            map: Mutex::new(HashMap::new()),
            gauge,
            unpinned_lookups: AtomicUsize::new(0),
        })
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, HashMap<String, Vec<IpAddr>>> {
        self.map.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Pins `host` to `ips` for the rest of the scan. Repeating the same address set (in any order)
    /// is a no-op. Pinning a name to a *different* set is refused and returns `false`: the pool is
    /// keyed by name, not address, so a re-pin could reuse a connection to the old address.
    #[must_use]
    pub(crate) fn insert(&self, host: &str, ips: &[IpAddr]) -> bool {
        let mut wanted = ips.to_vec();
        wanted.sort_unstable();
        wanted.dedup();
        let mut map = self.lock();
        match map.entry(host.to_ascii_lowercase()) {
            Entry::Occupied(existing) => {
                let mut have = existing.get().clone();
                have.sort_unstable();
                have.dedup();
                have == wanted
            }
            Entry::Vacant(slot) => {
                slot.insert(ips.to_vec());
                self.gauge.fetch_add(1, Ordering::SeqCst);
                true
            }
        }
    }

    fn replace_all(&self, new: HashMap<String, Vec<IpAddr>>) {
        let mut map = self.lock();
        self.gauge.fetch_sub(map.len(), Ordering::SeqCst);
        self.gauge.fetch_add(new.len(), Ordering::SeqCst);
        *map = new;
    }

    fn clear(&self) {
        self.replace_all(HashMap::new());
    }

    fn lookup(&self, name: &str) -> Option<Vec<IpAddr>> {
        let found = self.lock().get(&name.to_ascii_lowercase()).cloned();
        if found.is_none() {
            self.unpinned_lookups.fetch_add(1, Ordering::SeqCst);
        }
        found
    }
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
    pub(crate) fn pin_entries(&self) -> usize {
        self.gauge.load(Ordering::SeqCst)
    }

    /// Starts a scan with its own client, pool and pin map.
    ///
    /// # Panics
    ///
    /// Never in practice: the client builder only fails for an invalid TLS backend or resolver
    /// configuration, which are fixed here.
    pub(crate) fn begin_scan(&self) -> ScanTransport {
        let pins = PinMap::new(Arc::clone(&self.gauge));
        let builder = reqwest::Client::builder()
            .redirect(Policy::none())
            .no_proxy()
            .http1_only()
            .tcp_nodelay(true)
            .pool_max_idle_per_host(1)
            .pool_idle_timeout(Duration::from_secs(2))
            .connect_timeout(self.settings.connect_timeout_max)
            .user_agent(self.settings.user_agent.as_str())
            .dns_resolver(Arc::new(PinningResolver(Arc::clone(&pins))))
            .tls_backend_preconfigured((*self.config).clone());
        // The builder's only failure modes are a TLS backend it cannot use and an invalid user
        // agent; neither is reachable with the fixed configuration above, and a failure would mean no
        // request can ever be sent, so it is reported at the first fetch rather than by panicking.
        let client = builder.build().map_err(|e| e.to_string());
        ScanTransport {
            client,
            pins,
            unverified: self.unverified,
            fingerprint_bytes: self.settings.fingerprint_bytes,
            max_bytes: self.settings.max_bytes,
            memory: None,
        }
    }
}

/// One scan's transport: a client, its pool and its pin map.
#[derive(Debug)]
pub(crate) struct ScanTransport {
    pub(super) client: Result<reqwest::Client, String>,
    pub(super) pins: Arc<PinMap>,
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
    pub(crate) fn unpinned_lookups(&self) -> usize {
        self.pins.unpinned_lookups.load(Ordering::SeqCst)
    }

    /// Ends the scan: removes its pin entries and drops its client and pool.
    pub(crate) fn end(self) {
        self.pins.clear();
    }
}

impl Drop for ScanTransport {
    fn drop(&mut self) {
        self.pins.clear();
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
