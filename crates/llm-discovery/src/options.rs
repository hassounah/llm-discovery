//! Scan options, builder and limits.
//!
//! All validation happens in [`ScanOptionsBuilder::build`]. The presets are constant and valid by
//! construction (a test checks that).

use std::fs::File;
use std::io::Read;
#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::time::Duration;

use rustls_pki_types::CertificateDer;
use rustls_pki_types::pem::PemObject;

use crate::capability::Capabilities;
use crate::credentials::Credentials;
use crate::target::Hint;

const KIB: usize = 1024;
const MIB: usize = 1024 * KIB;
/// The largest `memory_budget_bytes`: 4 GiB.
const MAX_MEMORY_BUDGET: u64 = 4 * 1024 * 1024 * 1024;

/// A CA file or PEM blob larger than this is rejected.
const MAX_CA_BYTES: usize = MIB;

/// The default `User-Agent`: `llm-discovery/<version> (+<repository>)`. It contains no email.
pub(crate) const DEFAULT_USER_AGENT: &str = concat!(
    "llm-discovery/",
    env!("CARGO_PKG_VERSION"),
    " (+",
    env!("CARGO_PKG_REPOSITORY"),
    ")"
);

/// Everything that configures a scan. Build one with [`ScanOptions::builder`].
#[derive(Debug, Clone)]
pub struct ScanOptions {
    pub(crate) capabilities: Capabilities,
    pub(crate) hints: Vec<Hint>,
    pub(crate) cached_hints: Vec<Hint>,
    pub(crate) credentials: Credentials,
    pub(crate) allow_public_targets: bool,
    pub(crate) max_hosts: u32,
    pub(crate) connect_concurrency: usize,
    pub(crate) identify_concurrency: usize,
    pub(crate) enrich_concurrency: usize,
    pub(crate) per_host_concurrency: usize,
    pub(crate) connect_timeout: ConnectTimeout,
    pub(crate) ping_timeout: Duration,
    pub(crate) identify_timeout: Duration,
    pub(crate) enrich_timeout: Duration,
    pub(crate) identify_deadline: Duration,
    pub(crate) enrich_deadline: Duration,
    pub(crate) scan_deadline: Option<Duration>,
    pub(crate) ca_certs: Vec<CertificateDer<'static>>,
    pub(crate) accept_invalid_certs: bool,
    pub(crate) send_credentials_over_unverified_tls: bool,
    pub(crate) raise_fd_limit: bool,
    pub(crate) limits: Limits,
}

impl Default for ScanOptions {
    /// The `STANDARD` preset with the default values from the design's safe-defaults table.
    fn default() -> Self {
        Self::standard()
    }
}

impl ScanOptions {
    /// The documented defaults with the given capabilities.
    fn defaults_with(capabilities: Capabilities) -> Self {
        Self {
            capabilities,
            hints: Vec::new(),
            cached_hints: Vec::new(),
            credentials: Credentials::default(),
            allow_public_targets: false,
            max_hosts: 4096,
            connect_concurrency: 512,
            identify_concurrency: 64,
            enrich_concurrency: 16,
            per_host_concurrency: 4,
            connect_timeout: ConnectTimeout::Adaptive {
                initial: Duration::from_millis(1000),
                min: Duration::from_millis(300),
                max: Duration::from_millis(2000),
            },
            ping_timeout: Duration::from_millis(800),
            identify_timeout: Duration::from_secs(3),
            enrich_timeout: Duration::from_secs(10),
            identify_deadline: Duration::from_secs(10),
            enrich_deadline: Duration::from_secs(60),
            scan_deadline: None,
            ca_certs: Vec::new(),
            accept_invalid_certs: false,
            send_credentials_over_unverified_tls: false,
            raise_fd_limit: false,
            limits: Limits::default(),
        }
    }

    /// Starts building options.
    #[must_use]
    pub fn builder() -> ScanOptionsBuilder {
        ScanOptionsBuilder::default()
    }

    /// Port sweep and identification only.
    #[must_use]
    pub fn quick() -> Self {
        Self::defaults_with(Capabilities::QUICK)
    }

    /// Port sweep, identification and enrichment.
    #[must_use]
    pub fn standard() -> Self {
        Self::defaults_with(Capabilities::STANDARD)
    }

    /// Every capability, including hints and host liveness.
    #[must_use]
    pub fn all() -> Self {
        Self::defaults_with(Capabilities::ALL)
    }

    /// The stages that run.
    #[must_use]
    pub fn capabilities(&self) -> Capabilities {
        self.capabilities
    }

    /// Hints probed first.
    #[must_use]
    pub fn hints(&self) -> &[Hint] {
        &self.hints
    }

    /// Hints restored from a cache. They receive no credentials.
    #[must_use]
    pub fn cached_hints(&self) -> &[Hint] {
        &self.cached_hints
    }

    /// Whether public (non-private, non-local) addresses may be scanned.
    #[must_use]
    pub fn allow_public_targets(&self) -> bool {
        self.allow_public_targets
    }

    /// The cap on the deduplicated number of hosts.
    #[must_use]
    pub fn max_hosts(&self) -> u32 {
        self.max_hosts
    }

    /// Concurrent TCP connects.
    #[must_use]
    pub fn connect_concurrency(&self) -> usize {
        self.connect_concurrency
    }

    /// The size of the HTTP pool shared by Identify and Enrich.
    #[must_use]
    pub fn identify_concurrency(&self) -> usize {
        self.identify_concurrency
    }

    /// The Enrich sub-limit of the HTTP pool.
    #[must_use]
    pub fn enrich_concurrency(&self) -> usize {
        self.enrich_concurrency
    }

    /// Concurrent HTTP requests per host.
    #[must_use]
    pub fn per_host_concurrency(&self) -> usize {
        self.per_host_concurrency
    }

    /// The TCP connect timeout policy.
    #[must_use]
    pub fn connect_timeout(&self) -> ConnectTimeout {
        self.connect_timeout
    }

    /// The ICMP echo timeout.
    #[must_use]
    pub fn ping_timeout(&self) -> Duration {
        self.ping_timeout
    }

    /// The per-request timeout during Identify.
    #[must_use]
    pub fn identify_timeout(&self) -> Duration {
        self.identify_timeout
    }

    /// The per-request timeout during Enrich.
    #[must_use]
    pub fn enrich_timeout(&self) -> Duration {
        self.enrich_timeout
    }

    /// The whole-Identify deadline per endpoint.
    #[must_use]
    pub fn identify_deadline(&self) -> Duration {
        self.identify_deadline
    }

    /// The whole-Enrich deadline per endpoint.
    #[must_use]
    pub fn enrich_deadline(&self) -> Duration {
        self.enrich_deadline
    }

    /// The whole-scan deadline, if one is set.
    #[must_use]
    pub fn scan_deadline(&self) -> Option<Duration> {
        self.scan_deadline
    }

    /// Whether any server certificate is accepted.
    #[must_use]
    pub fn accept_invalid_certs(&self) -> bool {
        self.accept_invalid_certs
    }

    /// Whether credentials may be sent over unverified TLS.
    #[must_use]
    pub fn send_credentials_over_unverified_tls(&self) -> bool {
        self.send_credentials_over_unverified_tls
    }

    /// Whether the file-descriptor soft limit is raised.
    #[must_use]
    pub fn raise_fd_limit(&self) -> bool {
        self.raise_fd_limit
    }

    /// The advanced limits.
    #[must_use]
    pub fn limits(&self) -> &Limits {
        &self.limits
    }

    /// The `User-Agent` header value.
    #[must_use]
    pub fn user_agent(&self) -> &str {
        &self.limits.user_agent
    }
}

/// How the TCP connect timeout is chosen.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ConnectTimeout {
    /// Always wait this long.
    Fixed(Duration),
    /// Start at `initial` and adapt to observed round-trip times between `min` and `max`.
    Adaptive {
        /// The starting timeout.
        initial: Duration,
        /// The smallest timeout the estimator may choose.
        min: Duration,
        /// The largest timeout the estimator may choose.
        max: Duration,
    },
}

impl ConnectTimeout {
    /// The longest connect timeout this policy can choose. It also bounds HTTP connects.
    #[must_use]
    pub(crate) fn max(&self) -> Duration {
        match self {
            Self::Fixed(d) => *d,
            Self::Adaptive { max, .. } => *max,
        }
    }
}

/// The order in which hosts are visited.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum HostOrder {
    /// Randomised, to spread load across a network.
    #[default]
    Shuffled,
    /// Ascending address order.
    Sequential,
}

/// Builds [`ScanOptions`]. All validation happens in [`build`](ScanOptionsBuilder::build).
#[derive(Default)]
pub struct ScanOptionsBuilder {
    capabilities: Option<Capabilities>,
    hints: Vec<Hint>,
    cached_hints: Vec<Hint>,
    credentials: Option<Credentials>,
    allow_public_targets: Option<bool>,
    max_hosts: Option<u32>,
    connect_concurrency: Option<usize>,
    identify_concurrency: Option<usize>,
    enrich_concurrency: Option<usize>,
    per_host_concurrency: Option<usize>,
    connect_timeout: Option<ConnectTimeout>,
    ping_timeout: Option<Duration>,
    identify_timeout: Option<Duration>,
    enrich_timeout: Option<Duration>,
    identify_deadline: Option<Duration>,
    enrich_deadline: Option<Duration>,
    scan_deadline: Option<Option<Duration>>,
    ca_file: Option<PathBuf>,
    ca_pem: Option<Vec<u8>>,
    accept_invalid_certs: Option<bool>,
    send_credentials_over_unverified_tls: Option<bool>,
    raise_fd_limit: Option<bool>,
    limits: Option<Limits>,
}

impl std::fmt::Debug for ScanOptionsBuilder {
    /// Prints every setting except the contents of `ca_pem`, which show only as a byte count.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ScanOptionsBuilder")
            .field("capabilities", &self.capabilities)
            .field("hints", &self.hints)
            .field("cached_hints", &self.cached_hints)
            .field("credentials", &self.credentials)
            .field("allow_public_targets", &self.allow_public_targets)
            .field("max_hosts", &self.max_hosts)
            .field("connect_concurrency", &self.connect_concurrency)
            .field("identify_concurrency", &self.identify_concurrency)
            .field("enrich_concurrency", &self.enrich_concurrency)
            .field("per_host_concurrency", &self.per_host_concurrency)
            .field("connect_timeout", &self.connect_timeout)
            .field("ping_timeout", &self.ping_timeout)
            .field("identify_timeout", &self.identify_timeout)
            .field("enrich_timeout", &self.enrich_timeout)
            .field("identify_deadline", &self.identify_deadline)
            .field("enrich_deadline", &self.enrich_deadline)
            .field("scan_deadline", &self.scan_deadline)
            .field("ca_file", &self.ca_file)
            .field(
                "ca_pem",
                &self.ca_pem.as_ref().map(|b| format!("<{} bytes>", b.len())),
            )
            .field("accept_invalid_certs", &self.accept_invalid_certs)
            .field(
                "send_credentials_over_unverified_tls",
                &self.send_credentials_over_unverified_tls,
            )
            .field("raise_fd_limit", &self.raise_fd_limit)
            .field("limits", &self.limits)
            .finish()
    }
}

impl ScanOptionsBuilder {
    /// Chooses which stages run.
    #[must_use]
    pub fn capabilities(mut self, c: Capabilities) -> Self {
        self.capabilities = Some(c);
        self
    }

    /// Adds known endpoint origins to probe first.
    #[must_use]
    pub fn hints(mut self, hints: impl IntoIterator<Item = Hint>) -> Self {
        self.hints.extend(hints);
        self
    }

    /// Adds hints restored from a cache (for example the TUI hint cache).
    ///
    /// They are probed like hints, but they receive **no** credentials from any tier. If an origin is
    /// in both `hints` and `cached_hints`, it is treated as cached.
    ///
    /// There is one exception. When `PortSweep` is on and the hint's address is inside your targets
    /// and its port is in the sweep's port plan, the cached entry waits until the sweep has finished.
    /// If the sweep found the endpoint, the entry is dropped and the endpoint is treated as in a scan
    /// with no cache: it gets the sweep's credential tiers and the https fallback. If the sweep did
    /// not (HostAlive dropped the host, say), the entry runs as above, with no credentials.
    #[must_use]
    pub fn cached_hints(mut self, hints: impl IntoIterator<Item = Hint>) -> Self {
        self.cached_hints.extend(hints);
        self
    }

    /// Sets the credentials offered to endpoints that challenge for them.
    #[must_use]
    pub fn credentials(mut self, c: Credentials) -> Self {
        self.credentials = Some(c);
        self
    }

    /// Allows scanning public (non-private, non-local) addresses. Default `false`.
    #[must_use]
    pub fn allow_public_targets(mut self, yes: bool) -> Self {
        self.allow_public_targets = Some(yes);
        self
    }

    /// Sets the cap on the deduplicated number of hosts. Default 4096.
    #[must_use]
    pub fn max_hosts(mut self, n: u32) -> Self {
        self.max_hosts = Some(n);
        self
    }

    /// Sets the number of concurrent TCP connects (HostAlive fallback and PortSweep). Valid range
    /// `1..=65536`, like every concurrency setting.
    ///
    /// Scans that run at the same time do not share this number. Each sizes its pools from the
    /// whole file-descriptor budget of the process, so two scans together can open about twice as
    /// many sockets as one. When you run scans concurrently, give each a share of the descriptors
    /// you can spare, here and in [`identify_concurrency`](Self::identify_concurrency).
    #[must_use]
    pub fn connect_concurrency(mut self, n: usize) -> Self {
        self.connect_concurrency = Some(n);
        self
    }

    /// Sets the size of the HTTP pool shared by Identify and Enrich.
    #[must_use]
    pub fn identify_concurrency(mut self, n: usize) -> Self {
        self.identify_concurrency = Some(n);
        self
    }

    /// Sets the Enrich sub-limit of the HTTP pool.
    #[must_use]
    pub fn enrich_concurrency(mut self, n: usize) -> Self {
        self.enrich_concurrency = Some(n);
        self
    }

    /// Sets the number of concurrent HTTP requests per host.
    #[must_use]
    pub fn per_host_concurrency(mut self, n: usize) -> Self {
        self.per_host_concurrency = Some(n);
        self
    }

    /// Sets the TCP connect timeout policy. Its maximum also bounds HTTP connects.
    #[must_use]
    pub fn connect_timeout(mut self, t: ConnectTimeout) -> Self {
        self.connect_timeout = Some(t);
        self
    }

    /// Sets the ICMP echo timeout.
    #[must_use]
    pub fn ping_timeout(mut self, d: Duration) -> Self {
        self.ping_timeout = Some(d);
        self
    }

    /// Sets the per-request timeout during Identify.
    #[must_use]
    pub fn identify_timeout(mut self, d: Duration) -> Self {
        self.identify_timeout = Some(d);
        self
    }

    /// Sets the per-request timeout during Enrich.
    #[must_use]
    pub fn enrich_timeout(mut self, d: Duration) -> Self {
        self.enrich_timeout = Some(d);
        self
    }

    /// Sets the whole-Identify deadline per endpoint.
    #[must_use]
    pub fn identify_deadline(mut self, d: Duration) -> Self {
        self.identify_deadline = Some(d);
        self
    }

    /// Sets the whole-Enrich deadline per endpoint.
    #[must_use]
    pub fn enrich_deadline(mut self, d: Duration) -> Self {
        self.enrich_deadline = Some(d);
        self
    }

    /// Sets the whole-scan deadline. Default `None`.
    #[must_use]
    pub fn scan_deadline(mut self, d: Option<Duration>) -> Self {
        self.scan_deadline = Some(d);
        self
    }

    /// Trusts the CA certificates in this PEM file, in addition to the public roots.
    ///
    /// The file is read in [`build`](Self::build), capped at 1 MiB. Only `CERTIFICATE` blocks are
    /// used; other blocks, such as private keys, are ignored.
    #[must_use]
    pub fn ca_file(mut self, path: impl Into<PathBuf>) -> Self {
        self.ca_file = Some(path.into());
        self
    }

    /// Trusts the CA certificates in this PEM data, in addition to the public roots.
    #[must_use]
    pub fn ca_pem(mut self, pem: impl Into<Vec<u8>>) -> Self {
        self.ca_pem = Some(pem.into());
        self
    }

    /// Accepts any server certificate. Affected endpoints are marked `TlsStatus::Unverified`.
    #[must_use]
    pub fn accept_invalid_certs(mut self, yes: bool) -> Self {
        self.accept_invalid_certs = Some(yes);
        self
    }

    /// Allows provider and global credentials to be sent over unverified TLS. Default `false`.
    #[must_use]
    pub fn send_credentials_over_unverified_tls(mut self, yes: bool) -> Self {
        self.send_credentials_over_unverified_tls = Some(yes);
        self
    }

    /// Raises the process file-descriptor soft limit towards the hard limit. Default `false`.
    #[must_use]
    pub fn raise_fd_limit(mut self, yes: bool) -> Self {
        self.raise_fd_limit = Some(yes);
        self
    }

    /// Sets the advanced limits.
    #[must_use]
    pub fn limits(mut self, l: Limits) -> Self {
        self.limits = Some(l);
        self
    }

    /// Validates every setting and produces the options.
    ///
    /// # Errors
    ///
    /// Returns an [`OptionsError`] naming the first invalid setting.
    pub fn build(self) -> Result<ScanOptions, OptionsError> {
        let mut o = ScanOptions::defaults_with(self.capabilities.unwrap_or_default());
        if let Some(v) = self.credentials {
            o.credentials = v;
        }
        if let Some(v) = self.allow_public_targets {
            o.allow_public_targets = v;
        }
        if let Some(v) = self.max_hosts {
            o.max_hosts = v;
        }
        if let Some(v) = self.connect_concurrency {
            o.connect_concurrency = v;
        }
        if let Some(v) = self.identify_concurrency {
            o.identify_concurrency = v;
        }
        if let Some(v) = self.enrich_concurrency {
            o.enrich_concurrency = v;
        }
        if let Some(v) = self.per_host_concurrency {
            o.per_host_concurrency = v;
        }
        if let Some(v) = self.connect_timeout {
            o.connect_timeout = v;
        }
        if let Some(v) = self.ping_timeout {
            o.ping_timeout = v;
        }
        if let Some(v) = self.identify_timeout {
            o.identify_timeout = v;
        }
        if let Some(v) = self.enrich_timeout {
            o.enrich_timeout = v;
        }
        if let Some(v) = self.identify_deadline {
            o.identify_deadline = v;
        }
        if let Some(v) = self.enrich_deadline {
            o.enrich_deadline = v;
        }
        if let Some(v) = self.scan_deadline {
            o.scan_deadline = v;
        }
        if let Some(v) = self.accept_invalid_certs {
            o.accept_invalid_certs = v;
        }
        if let Some(v) = self.send_credentials_over_unverified_tls {
            o.send_credentials_over_unverified_tls = v;
        }
        if let Some(v) = self.raise_fd_limit {
            o.raise_fd_limit = v;
        }
        if let Some(v) = self.limits {
            o.limits = v;
        }

        // A hint whose origin is also cached is treated as cached (it gets no credentials).
        o.hints = self
            .hints
            .into_iter()
            .filter(|h| !self.cached_hints.iter().any(|c| c.origin() == h.origin()))
            .collect();
        o.cached_hints = self.cached_hints;

        o.capabilities.validate()?;
        validate(&o)?;

        if let Some(path) = &self.ca_file {
            o.ca_certs.extend(load_ca_file(path)?);
        }
        if let Some(pem) = &self.ca_pem {
            o.ca_certs.extend(parse_ca_pem(pem, Path::new("<ca_pem>"))?);
        }
        Ok(o)
    }
}

const fn range_err(name: &'static str, reason: &'static str, valid: &'static str) -> OptionsError {
    OptionsError::InvalidValue {
        name,
        reason,
        valid,
    }
}

/// The largest value of any concurrency setting. tokio's `Semaphore::new` panics above
/// `usize::MAX >> 3`, so every concurrency that becomes a permit count needs a bound far below it.
const MAX_CONCURRENCY: usize = 65_536;

/// Checks a concurrency is within `1..=MAX_CONCURRENCY`.
fn check_concurrency(name: &'static str, n: usize) -> Result<(), OptionsError> {
    require_nonzero(name, n)?;
    if n > MAX_CONCURRENCY {
        return Err(range_err(name, "too large", "1..=65536"));
    }
    Ok(())
}

fn require_nonzero(name: &'static str, n: usize) -> Result<(), OptionsError> {
    if n == 0 {
        Err(OptionsError::ZeroLimit { name })
    } else {
        Ok(())
    }
}

fn in_range(
    name: &'static str,
    d: Duration,
    (lo, hi): (Duration, Duration),
    valid: &'static str,
) -> Result<(), OptionsError> {
    if d < lo {
        Err(range_err(name, "too short", valid))
    } else if d > hi {
        Err(range_err(name, "too long", valid))
    } else {
        Ok(())
    }
}

/// Checks every invariant of the options (OI-15). The numeric ranges are part of the contract.
fn validate(o: &ScanOptions) -> Result<(), OptionsError> {
    let ms = Duration::from_millis;
    let s = Duration::from_secs;

    require_nonzero("max_hosts", o.max_hosts as usize)?;
    check_concurrency("connect_concurrency", o.connect_concurrency)?;
    check_concurrency("identify_concurrency", o.identify_concurrency)?;
    check_concurrency("enrich_concurrency", o.enrich_concurrency)?;
    check_concurrency("per_host_concurrency", o.per_host_concurrency)?;
    if o.per_host_concurrency > o.identify_concurrency {
        return Err(range_err(
            "per_host_concurrency",
            "exceeds identify_concurrency",
            "1..=identify_concurrency",
        ));
    }
    if o.enrich_concurrency > o.identify_concurrency {
        return Err(range_err(
            "enrich_concurrency",
            "exceeds identify_concurrency",
            "1..=identify_concurrency",
        ));
    }

    const CONNECT_VALID: &str = "50ms..=30s";
    let connect = (ms(50), s(30));
    match o.connect_timeout {
        ConnectTimeout::Fixed(d) => in_range("connect_timeout", d, connect, CONNECT_VALID)?,
        ConnectTimeout::Adaptive { initial, min, max } => {
            in_range("connect_timeout.min", min, connect, CONNECT_VALID)?;
            in_range("connect_timeout.initial", initial, connect, CONNECT_VALID)?;
            in_range("connect_timeout.max", max, connect, CONNECT_VALID)?;
            if min > initial {
                return Err(range_err(
                    "connect_timeout.initial",
                    "below min",
                    "min <= initial <= max",
                ));
            }
            if initial > max {
                return Err(range_err(
                    "connect_timeout.initial",
                    "above max",
                    "min <= initial <= max",
                ));
            }
        }
    }
    in_range(
        "ping_timeout",
        o.ping_timeout,
        (ms(200), s(10)),
        "200ms..=10s",
    )?;

    const REQUEST_VALID: &str = "100ms..=120s";
    let request = (ms(100), s(120));
    in_range(
        "identify_timeout",
        o.identify_timeout,
        request,
        REQUEST_VALID,
    )?;
    in_range("enrich_timeout", o.enrich_timeout, request, REQUEST_VALID)?;
    let deadline = (ms(100), s(3600));
    in_range(
        "identify_deadline",
        o.identify_deadline,
        deadline,
        "100ms..=1h",
    )?;
    in_range("enrich_deadline", o.enrich_deadline, deadline, "100ms..=1h")?;
    if o.identify_timeout > o.identify_deadline {
        return Err(range_err(
            "identify_timeout",
            "exceeds identify_deadline",
            "<= identify_deadline",
        ));
    }
    if o.enrich_timeout > o.enrich_deadline {
        return Err(range_err(
            "enrich_timeout",
            "exceeds enrich_deadline",
            "<= enrich_deadline",
        ));
    }
    if o.scan_deadline.is_some_and(|d| d.is_zero()) {
        return Err(range_err("scan_deadline", "must not be zero", "> 0"));
    }
    o.limits.validate()
}

impl Limits {
    fn validate(&self) -> Result<(), OptionsError> {
        if self.retries > 3 {
            return Err(range_err("retries", "too many", "0..=3"));
        }
        require_nonzero("max_models_per_endpoint", self.max_models_per_endpoint)?;
        require_nonzero(
            "identify_request_budget",
            usize::from(self.identify_request_budget),
        )?;
        require_nonzero(
            "enrich_request_budget",
            usize::from(self.enrich_request_budget),
        )?;
        check_concurrency("ping_concurrency", self.ping_concurrency)?;
        require_nonzero("ping_rate_per_sec", self.ping_rate_per_sec as usize)?;
        require_nonzero("alive_ports", self.alive_ports.len())?;
        if self.alive_ports.contains(&0) {
            return Err(range_err("alive_ports", "port 0 is not valid", "1..=65535"));
        }

        require_nonzero(
            "fingerprint_response_bytes",
            self.fingerprint_response_bytes,
        )?;
        // Compared as u64: 4 GiB does not fit a 32-bit usize.
        let budget = u64::try_from(self.memory_budget_bytes).unwrap_or(u64::MAX);
        if !(MIB as u64..=MAX_MEMORY_BUDGET).contains(&budget) {
            return Err(range_err(
                "memory_budget_bytes",
                "out of range",
                "1 MiB..=4 GiB",
            ));
        }
        if self.fingerprint_response_bytes > self.max_response_bytes
            || self.max_response_bytes > self.endpoint_cache_bytes
            || self.endpoint_cache_bytes > self.memory_budget_bytes
        {
            return Err(range_err(
                "response byte limits",
                "out of order",
                "fingerprint_response_bytes <= max_response_bytes <= endpoint_cache_bytes <= memory_budget_bytes",
            ));
        }
        if self.max_response_bytes > self.memory_budget_bytes / 2 {
            return Err(range_err(
                "max_response_bytes",
                "exceeds half of memory_budget_bytes",
                "<= memory_budget_bytes / 2",
            ));
        }
        if self.max_retained_bytes < MIB {
            return Err(range_err("max_retained_bytes", "too small", ">= 1 MiB"));
        }
        validate_user_agent(&self.user_agent)
    }
}

/// A user agent must be non-empty printable ASCII: no CR, LF, NUL, tab or other controls.
fn validate_user_agent(ua: &str) -> Result<(), OptionsError> {
    const VALID: &str = "printable ASCII (0x20..=0x7E), no control characters";
    if ua.is_empty() {
        return Err(range_err("user_agent", "must not be empty", VALID));
    }
    if !ua.bytes().all(|b| (0x20..=0x7e).contains(&b)) {
        return Err(range_err(
            "user_agent",
            "contains control or non-ASCII characters",
            VALID,
        ));
    }
    Ok(())
}

/// Reads a CA file (at most 1 MiB) and returns its certificates.
fn load_ca_file(path: &Path) -> Result<Vec<CertificateDer<'static>>, OptionsError> {
    let io_err = |source| OptionsError::CaFile {
        path: path.to_path_buf(),
        source,
    };
    let not_regular = || {
        io_err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "not a regular file",
        ))
    };
    // A FIFO or device would block `open` or never end, so only regular files are read. The check
    // follows symlinks, and the open below is non-blocking on unix in case the path is swapped for a
    // FIFO between the two steps.
    if !std::fs::metadata(path).map_err(io_err)?.is_file() {
        return Err(not_regular());
    }
    let file = open_nonblocking(path).map_err(io_err)?;
    if !file.metadata().map_err(io_err)?.is_file() {
        return Err(not_regular());
    }
    let mut bytes = Vec::new();
    file.take(MAX_CA_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(io_err)?;
    if bytes.len() > MAX_CA_BYTES {
        return Err(OptionsError::CaFile {
            path: path.to_path_buf(),
            source: std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "file is larger than 1 MiB",
            ),
        });
    }
    parse_ca_pem(&bytes, path)
}

/// Opens `path` for reading without blocking on a FIFO (unix); plain `File::open` elsewhere.
#[cfg(unix)]
fn open_nonblocking(path: &Path) -> std::io::Result<File> {
    std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NONBLOCK)
        .open(path)
}

#[cfg(not(unix))]
fn open_nonblocking(path: &Path) -> std::io::Result<File> {
    File::open(path)
}

/// Keeps only `CERTIFICATE` PEM blocks. Zero certificates, or a malformed one, is `CaInvalid`.
fn parse_ca_pem(pem: &[u8], path: &Path) -> Result<Vec<CertificateDer<'static>>, OptionsError> {
    let invalid = || OptionsError::CaInvalid {
        path: path.to_path_buf(),
    };
    if pem.len() > MAX_CA_BYTES {
        return Err(invalid());
    }
    let certs = CertificateDer::pem_slice_iter(pem)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| invalid())?;
    if certs.is_empty() {
        return Err(invalid());
    }
    Ok(certs)
}

/// Advanced limits. [`Limits::default`] holds the design's default values.
#[derive(Debug, Clone)]
pub struct Limits {
    pub(crate) retries: u8,
    pub(crate) max_response_bytes: usize,
    pub(crate) fingerprint_response_bytes: usize,
    pub(crate) endpoint_cache_bytes: usize,
    pub(crate) memory_budget_bytes: usize,
    pub(crate) max_retained_bytes: usize,
    pub(crate) max_models_per_endpoint: usize,
    pub(crate) identify_request_budget: u16,
    pub(crate) enrich_request_budget: u16,
    pub(crate) ping_concurrency: usize,
    pub(crate) ping_rate_per_sec: u32,
    pub(crate) alive_ports: Vec<u16>,
    pub(crate) host_order: HostOrder,
    pub(crate) user_agent: String,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            retries: 1,
            max_response_bytes: 4 * MIB,
            fingerprint_response_bytes: 64 * KIB,
            endpoint_cache_bytes: 8 * MIB,
            memory_budget_bytes: 64 * MIB,
            max_retained_bytes: 32 * MIB,
            max_models_per_endpoint: 4096,
            identify_request_budget: 24,
            enrich_request_budget: 256,
            ping_concurrency: 128,
            ping_rate_per_sec: 500,
            alive_ports: vec![22, 80, 443, 445],
            host_order: HostOrder::Shuffled,
            user_agent: DEFAULT_USER_AGENT.to_owned(),
        }
    }
}

impl Limits {
    /// Sets HTTP retries for transport errors and timeouts only (0 to 3). Retries count against
    /// budgets.
    #[must_use]
    pub fn retries(mut self, n: u8) -> Self {
        self.retries = n;
        self
    }

    /// Sets the byte cap for model-list and enrich bodies (default 4 MiB).
    ///
    /// A body with no declared length is charged against the memory budget as its chunks arrive,
    /// and one that is read whole can briefly be charged twice its length, so this must be at most
    /// half of [`memory_budget_bytes`](Self::memory_budget_bytes).
    #[must_use]
    pub fn max_response_bytes(mut self, n: usize) -> Self {
        self.max_response_bytes = n;
        self
    }

    /// Sets the byte cap for identify bodies (except model lists).
    #[must_use]
    pub fn fingerprint_response_bytes(mut self, n: usize) -> Self {
        self.fingerprint_response_bytes = n;
        self
    }

    /// Sets the most bytes of responses kept in one endpoint's cache (default 8 MiB).
    ///
    /// A response that would pass it is still used, but not kept, so asking for it again costs one
    /// more request. It stops a single endpoint from holding the scan's whole
    /// [`memory_budget_bytes`](Self::memory_budget_bytes). Must be at least `max_response_bytes`.
    #[must_use]
    pub fn endpoint_cache_bytes(mut self, n: usize) -> Self {
        self.endpoint_cache_bytes = n;
        self
    }

    /// Sets the global per-scan memory budget (1 MiB to 4 GiB; default 64 MiB).
    ///
    /// A body with a declared length is charged for it when its headers arrive. A body without one is
    /// charged as its chunks arrive, never past `max_response_bytes`. While a body is parsed it is charged a second time for
    /// the parsed form (about three times its length for text that is not UTF-8). Charges never
    /// wait. When the budget has no room, that request ends as inconclusive and the endpoint is not
    /// reported as absent. Identify tries such an endpoint once more after the other endpoints are
    /// done, and when that also finds no room one `MemoryBudgetExhausted` warning names it. A scan of many large
    /// endpoints therefore reads fewer of them at once rather than using more memory. Peak memory
    /// is about this budget plus connection buffers and the retained results
    /// (`max_retained_bytes`).
    #[must_use]
    pub fn memory_budget_bytes(mut self, n: usize) -> Self {
        self.memory_budget_bytes = n;
        self
    }

    /// Sets the cap on retained results per scan (at least 1 MiB). Default 32 MiB.
    #[must_use]
    pub fn max_retained_bytes(mut self, n: usize) -> Self {
        self.max_retained_bytes = n;
        self
    }

    /// Sets the maximum number of models kept per endpoint.
    #[must_use]
    pub fn max_models_per_endpoint(mut self, n: usize) -> Self {
        self.max_models_per_endpoint = n;
        self
    }

    /// Sets the per-endpoint request budget for Identify.
    ///
    /// Requests that carry a credential draw from a second pool of the same size, so an endpoint
    /// that gates everything (and uses much of the first pool on the anonymous pass) can still be
    /// read once a credential is accepted. An endpoint therefore sends at most twice this many
    /// requests.
    #[must_use]
    pub fn identify_request_budget(mut self, n: u16) -> Self {
        self.identify_request_budget = n;
        self
    }

    /// Sets the per-endpoint request budget for Enrich.
    #[must_use]
    pub fn enrich_request_budget(mut self, n: u16) -> Self {
        self.enrich_request_budget = n;
        self
    }

    /// Sets the number of concurrent ICMP pings. Valid range `1..=65536`, like every concurrency
    /// setting.
    #[must_use]
    pub fn ping_concurrency(mut self, n: usize) -> Self {
        self.ping_concurrency = n;
        self
    }

    /// Sets the ICMP send rate cap.
    #[must_use]
    pub fn ping_rate_per_sec(mut self, n: u32) -> Self {
        self.ping_rate_per_sec = n;
        self
    }

    /// Sets the TCP ports used for the HostAlive fallback.
    #[must_use]
    pub fn alive_ports(mut self, ports: impl IntoIterator<Item = u16>) -> Self {
        self.alive_ports = ports.into_iter().collect();
        self
    }

    /// Sets the host visiting order.
    #[must_use]
    pub fn host_order(mut self, o: HostOrder) -> Self {
        self.host_order = o;
        self
    }

    /// Sets the User-Agent header. It must be printable ASCII without control characters; this is
    /// checked in `build()`.
    #[must_use]
    pub fn user_agent(mut self, ua: impl Into<String>) -> Self {
        self.user_agent = ua.into();
        self
    }
}

/// Why [`ScanOptionsBuilder::build`] rejected the options.
#[non_exhaustive]
#[derive(Debug, thiserror::Error)]
pub enum OptionsError {
    /// Enrich was selected without Identify.
    #[error("Enrich requires Identify; enable Capability::Identify or remove Capability::Enrich")]
    EnrichRequiresIdentify,
    /// The capability set was empty.
    #[error("no capabilities selected; use Capabilities::STANDARD or another preset")]
    NoCapabilities,
    /// A count, budget or concurrency was zero.
    #[error("{name} must be at least 1 (use 1 for serial execution)")]
    ZeroLimit {
        /// The setting's name.
        name: &'static str,
    },
    /// A timeout, deadline, concurrency, byte limit or other setting was outside its valid range,
    /// or two settings contradict each other.
    #[error("invalid {name}: {reason} (valid range: {valid})")]
    InvalidValue {
        /// The setting's name.
        name: &'static str,
        /// What is wrong with the value.
        reason: &'static str,
        /// The valid range, for display.
        valid: &'static str,
    },
    /// The CA file could not be read.
    #[error("failed to read CA file {path}: {source}")]
    CaFile {
        /// The path that failed.
        path: PathBuf,
        /// The I/O error.
        #[source]
        source: std::io::Error,
    },
    /// The CA data contained no valid PEM certificates.
    #[error("CA file {path} contains no valid PEM certificates")]
    CaInvalid {
        /// The path that was parsed.
        path: PathBuf,
    },
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capability::Capability;

    /// Builds with the default options after applying `f`.
    fn build(
        f: impl FnOnce(ScanOptionsBuilder) -> ScanOptionsBuilder,
    ) -> Result<ScanOptions, OptionsError> {
        f(ScanOptions::builder()).build()
    }

    fn assert_invalid(r: Result<ScanOptions, OptionsError>, name: &str) {
        match r {
            Err(OptionsError::InvalidValue { name: n, .. }) => assert_eq!(n, name),
            other => panic!("expected InvalidValue for {name}, got {other:?}"),
        }
    }

    fn assert_zero(r: Result<ScanOptions, OptionsError>, name: &str) {
        match r {
            Err(OptionsError::ZeroLimit { name: n }) => assert_eq!(n, name),
            other => panic!("expected ZeroLimit for {name}, got {other:?}"),
        }
    }

    const MS: fn(u64) -> Duration = Duration::from_millis;

    #[test]
    fn options_error_messages_are_verbatim() {
        assert_eq!(
            OptionsError::EnrichRequiresIdentify.to_string(),
            "Enrich requires Identify; enable Capability::Identify or remove Capability::Enrich"
        );
        assert_eq!(
            OptionsError::NoCapabilities.to_string(),
            "no capabilities selected; use Capabilities::STANDARD or another preset"
        );
        assert_eq!(
            OptionsError::ZeroLimit { name: "max_hosts" }.to_string(),
            "max_hosts must be at least 1 (use 1 for serial execution)"
        );
        assert_eq!(
            OptionsError::InvalidValue {
                name: "ping_timeout",
                reason: "too short",
                valid: "200ms..=10s"
            }
            .to_string(),
            "invalid ping_timeout: too short (valid range: 200ms..=10s)"
        );
        assert_eq!(
            OptionsError::CaInvalid {
                path: "ca.pem".into()
            }
            .to_string(),
            "CA file ca.pem contains no valid PEM certificates"
        );
    }

    #[test]
    fn presets_are_valid_and_match_the_safe_defaults_table() {
        for preset in [
            ScanOptions::quick(),
            ScanOptions::standard(),
            ScanOptions::all(),
        ] {
            preset.capabilities.validate().unwrap();
            validate(&preset).unwrap();
        }
        assert_eq!(ScanOptions::quick().capabilities(), Capabilities::QUICK);
        assert_eq!(
            ScanOptions::default().capabilities(),
            Capabilities::STANDARD
        );
        assert_eq!(ScanOptions::all().capabilities(), Capabilities::ALL);

        let o = ScanOptions::standard();
        assert!(!o.allow_public_targets());
        assert_eq!(o.max_hosts(), 4096);
        assert_eq!(o.connect_concurrency(), 512);
        assert_eq!(o.identify_concurrency(), 64);
        assert_eq!(o.enrich_concurrency(), 16);
        assert_eq!(o.per_host_concurrency(), 4);
        assert_eq!(
            o.connect_timeout(),
            ConnectTimeout::Adaptive {
                initial: MS(1000),
                min: MS(300),
                max: MS(2000)
            }
        );
        assert_eq!(o.connect_timeout().max(), MS(2000));
        assert_eq!(o.ping_timeout(), MS(800));
        assert_eq!(o.identify_timeout(), Duration::from_secs(3));
        assert_eq!(o.enrich_timeout(), Duration::from_secs(10));
        assert_eq!(o.identify_deadline(), Duration::from_secs(10));
        assert_eq!(o.enrich_deadline(), Duration::from_secs(60));
        assert_eq!(o.scan_deadline(), None);
        assert!(!o.accept_invalid_certs());
        assert!(!o.send_credentials_over_unverified_tls());
        assert!(!o.raise_fd_limit());
        assert!(o.hints().is_empty() && o.cached_hints().is_empty());

        let l = o.limits();
        assert_eq!(l.retries, 1);
        assert_eq!(l.identify_request_budget, 24);
        assert_eq!(l.enrich_request_budget, 256);
        assert_eq!(l.fingerprint_response_bytes, 64 * KIB);
        assert_eq!(l.max_response_bytes, 4 * MIB);
        assert_eq!(l.endpoint_cache_bytes, 8 * MIB);
        assert_eq!(l.memory_budget_bytes, 64 * MIB);
        assert_eq!(l.max_retained_bytes, 32 * MIB);
        assert_eq!(l.max_models_per_endpoint, 4096);
        assert_eq!((l.ping_concurrency, l.ping_rate_per_sec), (128, 500));
        assert_eq!(l.alive_ports, vec![22, 80, 443, 445]);
        assert_eq!(l.host_order, HostOrder::Shuffled);
        assert!(build(|b| b).is_ok());
    }

    #[test]
    fn capability_subsets_split_23_valid_1_empty_8_enrich_without_identify() {
        let all = [
            Capability::Hints,
            Capability::HostAlive,
            Capability::PortSweep,
            Capability::Identify,
            Capability::Enrich,
        ];
        let (mut valid, mut none, mut enrich) = (0, 0, 0);
        for mask in 0u32..32 {
            let set: Capabilities = all
                .iter()
                .enumerate()
                .filter(|(i, _)| mask & (1 << i) != 0)
                .map(|(_, c)| *c)
                .collect();
            match build(|b| b.capabilities(set)) {
                Ok(_) => valid += 1,
                Err(OptionsError::NoCapabilities) => none += 1,
                Err(OptionsError::EnrichRequiresIdentify) => enrich += 1,
                Err(other) => panic!("unexpected {other}"),
            }
        }
        assert_eq!((valid, none, enrich), (23, 1, 8));
    }

    #[test]
    fn default_user_agent_names_the_repository_and_has_no_email() {
        assert_eq!(
            ScanOptions::default().user_agent(),
            format!(
                "llm-discovery/{} (+https://github.com/hassounah/llm-discovery)",
                env!("CARGO_PKG_VERSION")
            )
        );
        assert!(!ScanOptions::default().user_agent().contains('@'));
    }

    #[test]
    fn user_agent_rules() {
        assert!(
            build(|b| b.limits(Limits::default().user_agent("my-tool/1.0 (+https://x.test)")))
                .is_ok()
        );
        for bad in [
            "a\r\nX-Evil: 1",
            "a\nb",
            "a\rb",
            "a\0b",
            "a\tb",
            "a\u{7f}b",
            "caf\u{e9}",
            "",
        ] {
            assert_invalid(
                build(|b| b.limits(Limits::default().user_agent(bad))),
                "user_agent",
            );
        }
    }

    #[test]
    fn every_concurrency_has_an_upper_bound_so_nothing_reaches_a_semaphore_panic() {
        // PR #18 review M1: `usize::MAX` used to pass build() and panic in `Semaphore::new`.
        let limits = |f: fn(Limits) -> Limits| build(|b| b.limits(f(Limits::default())));
        assert_invalid(
            build(|b| b.connect_concurrency(usize::MAX)),
            "connect_concurrency",
        );
        assert_invalid(
            build(|b| b.identify_concurrency(usize::MAX)),
            "identify_concurrency",
        );
        assert_invalid(
            build(|b| b.enrich_concurrency(usize::MAX)),
            "enrich_concurrency",
        );
        assert_invalid(
            build(|b| b.per_host_concurrency(usize::MAX)),
            "per_host_concurrency",
        );
        assert_invalid(
            limits(|l| l.ping_concurrency(usize::MAX)),
            "ping_concurrency",
        );
        // Both of the pair named in the review at once, which used to reach the semaphore.
        assert_invalid(
            build(|b| {
                b.identify_concurrency(usize::MAX)
                    .per_host_concurrency(usize::MAX)
            }),
            "identify_concurrency",
        );
        // The bound itself is accepted, one above it is not.
        assert!(
            build(|b| b
                .connect_concurrency(MAX_CONCURRENCY)
                .identify_concurrency(MAX_CONCURRENCY)
                .enrich_concurrency(MAX_CONCURRENCY)
                .per_host_concurrency(MAX_CONCURRENCY))
            .is_ok()
        );
        assert!(build(|b| b.limits(Limits::default().ping_concurrency(MAX_CONCURRENCY))).is_ok());
        assert_invalid(
            build(|b| b.connect_concurrency(MAX_CONCURRENCY + 1)),
            "connect_concurrency",
        );
    }

    #[test]
    fn zero_counts_are_rejected_and_one_is_accepted() {
        assert_zero(build(|b| b.max_hosts(0)), "max_hosts");
        assert_zero(build(|b| b.connect_concurrency(0)), "connect_concurrency");
        assert_zero(build(|b| b.identify_concurrency(0)), "identify_concurrency");
        assert_zero(build(|b| b.enrich_concurrency(0)), "enrich_concurrency");
        assert_zero(build(|b| b.per_host_concurrency(0)), "per_host_concurrency");
        let limits = |f: fn(Limits) -> Limits| build(|b| b.limits(f(Limits::default())));
        assert_zero(
            limits(|l| l.max_models_per_endpoint(0)),
            "max_models_per_endpoint",
        );
        assert_zero(
            limits(|l| l.identify_request_budget(0)),
            "identify_request_budget",
        );
        assert_zero(
            limits(|l| l.enrich_request_budget(0)),
            "enrich_request_budget",
        );
        assert_zero(limits(|l| l.ping_concurrency(0)), "ping_concurrency");
        assert_zero(limits(|l| l.ping_rate_per_sec(0)), "ping_rate_per_sec");
        assert_zero(limits(|l| l.alive_ports([])), "alive_ports");
        assert_zero(
            limits(|l| l.fingerprint_response_bytes(0)),
            "fingerprint_response_bytes",
        );
        assert_invalid(limits(|l| l.alive_ports([22, 0])), "alive_ports");
        assert!(
            build(|b| b
                .max_hosts(1)
                .connect_concurrency(1)
                .identify_concurrency(1)
                .enrich_concurrency(1)
                .per_host_concurrency(1))
            .is_ok()
        );
    }

    #[test]
    fn per_host_and_enrich_concurrency_may_not_exceed_identify() {
        assert!(
            build(|b| b
                .identify_concurrency(8)
                .per_host_concurrency(8)
                .enrich_concurrency(8))
            .is_ok()
        );
        assert_invalid(
            build(|b| b.identify_concurrency(8).per_host_concurrency(9)),
            "per_host_concurrency",
        );
        assert_invalid(
            build(|b| b.identify_concurrency(8).enrich_concurrency(9)),
            "enrich_concurrency",
        );
    }

    #[test]
    fn connect_timeout_ranges() {
        let fixed = |d| build(|b| b.connect_timeout(ConnectTimeout::Fixed(d)));
        assert!(fixed(MS(50)).is_ok() && fixed(Duration::from_secs(30)).is_ok());
        assert_invalid(fixed(MS(49)), "connect_timeout");
        assert_invalid(fixed(Duration::from_secs(31)), "connect_timeout");

        let adaptive = |initial, min, max| {
            build(|b| b.connect_timeout(ConnectTimeout::Adaptive { initial, min, max }))
        };
        assert!(adaptive(MS(100), MS(50), MS(100)).is_ok());
        // Exact boundaries: initial equal to min, to max, and all three equal.
        assert!(adaptive(MS(60), MS(60), MS(200)).is_ok());
        assert!(adaptive(MS(200), MS(60), MS(200)).is_ok());
        assert!(adaptive(MS(50), MS(50), MS(50)).is_ok());
        assert!(adaptive(Duration::from_secs(30), MS(50), Duration::from_secs(30)).is_ok());
        // One tick off each boundary.
        assert_invalid(adaptive(MS(59), MS(60), MS(200)), "connect_timeout.initial");
        assert_invalid(
            adaptive(MS(201), MS(60), MS(200)),
            "connect_timeout.initial",
        );
        // `initial` set alone through the builder: min and max keep their defaults, 300 ms and 2 s.
        assert_invalid(
            adaptive(MS(299), MS(300), MS(2000)),
            "connect_timeout.initial",
        );
        assert_invalid(adaptive(MS(100), MS(49), MS(200)), "connect_timeout.min");
        assert_invalid(
            adaptive(MS(100), MS(60), Duration::from_secs(31)),
            "connect_timeout.max",
        );
        assert_invalid(adaptive(MS(50), MS(60), MS(200)), "connect_timeout.initial");
        assert_invalid(
            adaptive(MS(300), MS(60), MS(200)),
            "connect_timeout.initial",
        );
    }

    #[test]
    fn ping_and_request_timeout_ranges() {
        assert!(build(|b| b.ping_timeout(MS(200))).is_ok());
        assert!(build(|b| b.ping_timeout(Duration::from_secs(10))).is_ok());
        assert_invalid(build(|b| b.ping_timeout(MS(199))), "ping_timeout");
        assert_invalid(
            build(|b| b.ping_timeout(Duration::from_millis(10_001))),
            "ping_timeout",
        );

        let secs = Duration::from_secs;
        assert!(build(|b| b.identify_timeout(MS(100)).identify_deadline(MS(100))).is_ok());
        assert_invalid(build(|b| b.identify_timeout(MS(99))), "identify_timeout");
        assert_invalid(
            build(|b| b.identify_timeout(secs(121)).identify_deadline(secs(200))),
            "identify_timeout",
        );
        assert_invalid(build(|b| b.enrich_timeout(MS(99))), "enrich_timeout");
        assert!(build(|b| b.enrich_timeout(secs(120)).enrich_deadline(secs(120))).is_ok());
        assert_invalid(
            build(|b| b.enrich_timeout(secs(121)).enrich_deadline(secs(200))),
            "enrich_timeout",
        );
    }

    #[test]
    fn deadlines_are_bounded_and_not_below_the_request_timeout() {
        let secs = Duration::from_secs;
        assert!(build(|b| b.identify_deadline(secs(3600))).is_ok());
        assert_invalid(
            build(|b| b.identify_deadline(secs(3601))),
            "identify_deadline",
        );
        assert_invalid(build(|b| b.enrich_deadline(secs(3601))), "enrich_deadline");
        assert_invalid(build(|b| b.identify_deadline(MS(50))), "identify_deadline");
        assert_invalid(
            build(|b| b.identify_timeout(secs(5)).identify_deadline(secs(4))),
            "identify_timeout",
        );
        assert_invalid(
            build(|b| b.enrich_timeout(secs(5)).enrich_deadline(secs(4))),
            "enrich_timeout",
        );
        // The lower bound applies to both deadlines, checked before the timeout comparison.
        assert!(build(|b| b.enrich_deadline(MS(100)).enrich_timeout(MS(100))).is_ok());
        assert_invalid(build(|b| b.enrich_deadline(MS(99))), "enrich_deadline");
        assert!(build(|b| b.identify_deadline(MS(100)).identify_timeout(MS(100))).is_ok());
        assert_invalid(build(|b| b.identify_deadline(MS(99))), "identify_deadline");
        // `scan_deadline` has no upper bound (it is opt-in) but must not be zero.
        assert_invalid(
            build(|b| b.scan_deadline(Some(Duration::ZERO))),
            "scan_deadline",
        );
        assert!(build(|b| b.scan_deadline(Some(Duration::from_secs(86_400)))).is_ok());
        assert!(build(|b| b.scan_deadline(Some(secs(7200)))).is_ok());
        assert!(build(|b| b.scan_deadline(None)).is_ok());
        assert_invalid(
            build(|b| b.scan_deadline(Some(Duration::ZERO))),
            "scan_deadline",
        );
    }

    #[test]
    fn retries_are_between_0_and_3() {
        for n in 0..=3 {
            assert!(build(|b| b.limits(Limits::default().retries(n))).is_ok());
        }
        assert_invalid(build(|b| b.limits(Limits::default().retries(4))), "retries");
    }

    #[test]
    fn byte_limit_chain_and_ranges() {
        let l = Limits::default;
        // memory budget bounds
        assert!(
            build(|b| b.limits(
                l().memory_budget_bytes(MIB)
                    .endpoint_cache_bytes(MIB / 2)
                    .max_response_bytes(MIB / 2)
                    .fingerprint_response_bytes(KIB)
            ))
            .is_ok()
        );
        assert_invalid(
            build(|b| b.limits(l().memory_budget_bytes(MIB - 1))),
            "memory_budget_bytes",
        );
        // 4 GiB + 1 only exists as a usize on 64-bit targets.
        if let Ok(over) = usize::try_from(MAX_MEMORY_BUDGET + 1) {
            assert_invalid(
                build(|b| b.limits(l().memory_budget_bytes(over))),
                "memory_budget_bytes",
            );
        }
        // chain
        assert_invalid(
            build(|b| b.limits(l().fingerprint_response_bytes(5 * MIB))),
            "response byte limits",
        );
        assert_invalid(
            build(|b| b.limits(l().max_response_bytes(9 * MIB))),
            "response byte limits",
        );
        assert_invalid(
            build(|b| b.limits(l().endpoint_cache_bytes(65 * MIB))),
            "response byte limits",
        );
        // half of the budget
        assert_invalid(
            build(|b| {
                b.limits(
                    l().max_response_bytes(40 * MIB)
                        .endpoint_cache_bytes(40 * MIB),
                )
            }),
            "max_response_bytes",
        );
        assert!(
            build(|b| b.limits(
                l().max_response_bytes(32 * MIB)
                    .endpoint_cache_bytes(32 * MIB)
            ))
            .is_ok()
        );
        // retained results
        assert!(build(|b| b.limits(l().max_retained_bytes(MIB))).is_ok());
        assert_invalid(
            build(|b| b.limits(l().max_retained_bytes(MIB - 1))),
            "max_retained_bytes",
        );
    }

    #[test]
    fn hints_that_are_also_cached_are_treated_as_cached() {
        let h = |s: &str| s.parse::<Hint>().unwrap();
        let o = build(|b| {
            b.hints([h("10.0.0.1:8000"), h("10.0.0.2:8000")])
                .cached_hints([h("10.0.0.1:8000")])
        })
        .unwrap();
        assert_eq!(o.hints().len(), 1);
        assert_eq!(o.hints()[0].origin().host_str(), Some("10.0.0.2"));
        assert_eq!(o.cached_hints().len(), 1);
    }

    fn temp_path(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("llm-discovery-test-{}-{name}", std::process::id()))
    }

    fn cert_pem() -> String {
        let params = rcgen::CertificateParams::new(vec!["ca.test".to_owned()]).unwrap();
        let key = rcgen::KeyPair::generate().unwrap();
        params.self_signed(&key).unwrap().pem()
    }

    fn key_pem() -> String {
        rcgen::KeyPair::generate().unwrap().serialize_pem()
    }

    #[test]
    fn ca_pem_keeps_certificates_and_ignores_private_keys() {
        let blob = format!("{}\n{}", key_pem(), cert_pem());
        let o = build(|b| b.ca_pem(blob.into_bytes())).unwrap();
        assert_eq!(o.ca_certs.len(), 1);
    }

    #[test]
    fn key_only_pem_and_garbage_are_ca_invalid() {
        for blob in [key_pem(), String::new(), "not pem at all".to_owned()] {
            match build(|b| b.ca_pem(blob.into_bytes())) {
                Err(OptionsError::CaInvalid { .. }) => {}
                other => panic!("expected CaInvalid, got {other:?}"),
            }
        }
    }

    #[test]
    fn ca_file_is_read_and_capped_at_one_mib() {
        let ok = temp_path("ca-ok.pem");
        std::fs::write(&ok, cert_pem()).unwrap();
        let o = build(|b| b.ca_file(&ok)).unwrap();
        assert_eq!(o.ca_certs.len(), 1);
        std::fs::remove_file(&ok).unwrap();

        // Exactly 1 MiB of padding after a valid certificate is accepted; one byte more is rejected.
        let pem = cert_pem();
        let mut at_limit = pem.clone().into_bytes();
        at_limit.resize(MIB, b'\n');
        let limit = temp_path("ca-limit.pem");
        std::fs::write(&limit, &at_limit).unwrap();
        assert!(build(|b| b.ca_file(&limit)).is_ok());
        at_limit.push(b'\n');
        std::fs::write(&limit, &at_limit).unwrap();
        match build(|b| b.ca_file(&limit)) {
            Err(OptionsError::CaFile { source, .. }) => {
                assert!(source.to_string().contains("larger than 1 MiB"));
            }
            other => panic!("expected CaFile, got {other:?}"),
        }
        std::fs::remove_file(&limit).unwrap();

        match build(|b| b.ca_file(temp_path("does-not-exist.pem"))) {
            Err(OptionsError::CaFile { .. }) => {}
            other => panic!("expected CaFile, got {other:?}"),
        }
        let key_only = temp_path("ca-key.pem");
        std::fs::write(&key_only, key_pem()).unwrap();
        match build(|b| b.ca_file(&key_only)) {
            Err(OptionsError::CaInvalid { path }) => assert_eq!(path, key_only),
            other => panic!("expected CaInvalid, got {other:?}"),
        }
        std::fs::remove_file(&key_only).unwrap();
    }

    #[test]
    fn ca_pem_is_capped_at_one_mib() {
        let mut blob = cert_pem().into_bytes();
        blob.resize(MIB, b'\n');
        assert!(build(|b| b.ca_pem(blob.clone())).is_ok());
        blob.push(b'\n');
        match build(|b| b.ca_pem(blob)) {
            Err(OptionsError::CaInvalid { path }) => assert_eq!(path, Path::new("<ca_pem>")),
            other => panic!("expected CaInvalid, got {other:?}"),
        }
    }

    fn assert_not_regular(path: &Path) {
        match build(|b| b.ca_file(path)) {
            Err(OptionsError::CaFile { source, .. }) => {
                assert!(
                    source.to_string().contains("not a regular file"),
                    "{source}"
                );
            }
            other => panic!("expected CaFile for {path:?}, got {other:?}"),
        }
    }

    #[test]
    fn ca_file_must_be_a_regular_file() {
        let dir = std::env::temp_dir();
        assert_not_regular(&dir);
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            // A symlink to a regular file is fine; one to a directory is not.
            let good = temp_path("ca-link-target.pem");
            std::fs::write(&good, cert_pem()).unwrap();
            let link = temp_path("ca-link.pem");
            let _ = std::fs::remove_file(&link);
            symlink(&good, &link).unwrap();
            assert_eq!(build(|b| b.ca_file(&link)).unwrap().ca_certs.len(), 1);
            let dir_link = temp_path("ca-dir-link");
            let _ = std::fs::remove_file(&dir_link);
            symlink(&dir, &dir_link).unwrap();
            assert_not_regular(&dir_link);
            std::fs::remove_file(&link).unwrap();
            std::fs::remove_file(&dir_link).unwrap();
            std::fs::remove_file(&good).unwrap();
        }
    }

    /// A FIFO with no writer would block `File::open` forever. The build must return, and with an
    /// error, within a few seconds. It runs on a thread so that a regression fails instead of hanging.
    #[cfg(unix)]
    #[test]
    fn a_fifo_as_ca_file_is_rejected_without_hanging() {
        let fifo = temp_path("ca-fifo");
        let _ = std::fs::remove_file(&fifo);
        let made = std::process::Command::new("mkfifo").arg(&fifo).status();
        if !matches!(made, Ok(s) if s.success()) {
            eprintln!("SKIP: mkfifo is not available");
            return;
        }
        let (tx, rx) = std::sync::mpsc::channel();
        let path = fifo.clone();
        std::thread::spawn(move || {
            let _ = tx.send(build(|b| b.ca_file(&path)).is_err());
        });
        let result = rx.recv_timeout(Duration::from_secs(5));
        if result.is_ok() {
            std::fs::remove_file(&fifo).unwrap();
        }
        assert_eq!(result, Ok(true), "a FIFO must be refused promptly");
    }

    #[test]
    fn the_builder_debug_output_hides_ca_pem_bytes() {
        let b = ScanOptions::builder().ca_pem(b"SECRET-PEM-BYTES".to_vec());
        let shown = format!("{b:?} {b:#?}");
        assert!(!shown.contains("SECRET-PEM-BYTES"), "{shown}");
        assert!(shown.contains("<16 bytes>"), "{shown}");
        assert!(shown.contains("ScanOptionsBuilder"));
        let credentialed = ScanOptions::builder().credentials(Credentials::bearer("tok-canary"));
        assert!(!format!("{credentialed:?}").contains("tok-canary"));
    }

    #[test]
    fn builder_setters_apply() {
        let o = build(|b| {
            b.capabilities(Capabilities::QUICK)
                .allow_public_targets(true)
                .max_hosts(10)
                .accept_invalid_certs(true)
                .send_credentials_over_unverified_tls(true)
                .raise_fd_limit(true)
                .scan_deadline(Some(Duration::from_secs(5)))
                .limits(Limits::default().host_order(HostOrder::Sequential))
        })
        .unwrap();
        assert_eq!(o.capabilities(), Capabilities::QUICK);
        assert!(o.allow_public_targets() && o.accept_invalid_certs());
        assert!(o.send_credentials_over_unverified_tls() && o.raise_fd_limit());
        assert_eq!(o.max_hosts(), 10);
        assert_eq!(o.scan_deadline(), Some(Duration::from_secs(5)));
        assert_eq!(o.limits().host_order, HostOrder::Sequential);
        assert_eq!(HostOrder::default(), HostOrder::Shuffled);
        assert_eq!(ConnectTimeout::Fixed(MS(70)).max(), MS(70));
    }
}
