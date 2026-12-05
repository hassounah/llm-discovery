//! Scan options, builder and limits.
//!
//! Step 1.0 declares the public shape. Validation, presets and read-only getters land in step 1.2;
//! until then `ScanOptionsBuilder::build` and the presets are unimplemented.

use std::path::PathBuf;
use std::time::Duration;

use crate::capability::Capabilities;
use crate::credentials::Credentials;
use crate::error::TargetParseError;
use crate::target::Hint;

/// Everything that configures a scan. Build one with [`ScanOptions::builder`].
#[derive(Debug, Clone)]
pub struct ScanOptions {
    _private: (),
}

impl Default for ScanOptions {
    /// The `STANDARD` preset with the default values from the design's safe-defaults table.
    fn default() -> Self {
        Self::standard()
    }
}

impl ScanOptions {
    /// Starts building options.
    #[must_use]
    pub fn builder() -> ScanOptionsBuilder {
        ScanOptionsBuilder::default()
    }

    /// Port sweep and identification only.
    #[must_use]
    pub fn quick() -> Self {
        unimplemented!("ScanOptions presets land in plan step 1.2")
    }

    /// Port sweep, identification and enrichment.
    #[must_use]
    pub fn standard() -> Self {
        unimplemented!("ScanOptions presets land in plan step 1.2")
    }

    /// Every capability, including hints and host liveness.
    #[must_use]
    pub fn all() -> Self {
        unimplemented!("ScanOptions presets land in plan step 1.2")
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
#[derive(Debug, Default)]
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

    /// Caps the number of distinct hosts a scan may cover.
    #[must_use]
    pub fn max_hosts(mut self, n: u32) -> Self {
        self.max_hosts = Some(n);
        self
    }

    /// Sets the number of concurrent TCP connects (HostAlive fallback and PortSweep).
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
        unimplemented!("ScanOptionsBuilder::build lands in plan step 1.2")
    }
}

/// Advanced limits. [`Limits::default`] holds the design's default values.
#[derive(Debug, Clone, Default)]
pub struct Limits {
    retries: Option<u8>,
    max_response_bytes: Option<usize>,
    fingerprint_response_bytes: Option<usize>,
    endpoint_cache_bytes: Option<usize>,
    memory_budget_bytes: Option<usize>,
    max_retained_bytes: Option<usize>,
    max_models_per_endpoint: Option<usize>,
    identify_request_budget: Option<u16>,
    enrich_request_budget: Option<u16>,
    ping_concurrency: Option<usize>,
    ping_rate_per_sec: Option<u32>,
    alive_ports: Option<Vec<u16>>,
    host_order: Option<HostOrder>,
    user_agent: Option<String>,
}

impl Limits {
    /// Sets HTTP retries for transport errors and timeouts only. Retries count against budgets.
    #[must_use]
    pub fn retries(mut self, n: u8) -> Self {
        self.retries = Some(n);
        self
    }

    /// Sets the byte cap for model-list and enrich bodies.
    #[must_use]
    pub fn max_response_bytes(mut self, n: usize) -> Self {
        self.max_response_bytes = Some(n);
        self
    }

    /// Sets the byte cap for identify bodies (except model lists).
    #[must_use]
    pub fn fingerprint_response_bytes(mut self, n: usize) -> Self {
        self.fingerprint_response_bytes = Some(n);
        self
    }

    /// Sets the per-endpoint response cache size.
    #[must_use]
    pub fn endpoint_cache_bytes(mut self, n: usize) -> Self {
        self.endpoint_cache_bytes = Some(n);
        self
    }

    /// Sets the global per-scan memory budget.
    #[must_use]
    pub fn memory_budget_bytes(mut self, n: usize) -> Self {
        self.memory_budget_bytes = Some(n);
        self
    }

    /// Sets the cap on retained results per scan. Default 32 MiB.
    #[must_use]
    pub fn max_retained_bytes(mut self, n: usize) -> Self {
        self.max_retained_bytes = Some(n);
        self
    }

    /// Sets the maximum number of models kept per endpoint.
    #[must_use]
    pub fn max_models_per_endpoint(mut self, n: usize) -> Self {
        self.max_models_per_endpoint = Some(n);
        self
    }

    /// Sets the per-endpoint request budget for Identify.
    #[must_use]
    pub fn identify_request_budget(mut self, n: u16) -> Self {
        self.identify_request_budget = Some(n);
        self
    }

    /// Sets the per-endpoint request budget for Enrich.
    #[must_use]
    pub fn enrich_request_budget(mut self, n: u16) -> Self {
        self.enrich_request_budget = Some(n);
        self
    }

    /// Sets the number of concurrent ICMP pings.
    #[must_use]
    pub fn ping_concurrency(mut self, n: usize) -> Self {
        self.ping_concurrency = Some(n);
        self
    }

    /// Sets the ICMP send rate cap.
    #[must_use]
    pub fn ping_rate_per_sec(mut self, n: u32) -> Self {
        self.ping_rate_per_sec = Some(n);
        self
    }

    /// Sets the TCP ports used for the HostAlive fallback.
    #[must_use]
    pub fn alive_ports(mut self, ports: impl IntoIterator<Item = u16>) -> Self {
        self.alive_ports = Some(ports.into_iter().collect());
        self
    }

    /// Sets the host visiting order.
    #[must_use]
    pub fn host_order(mut self, o: HostOrder) -> Self {
        self.host_order = Some(o);
        self
    }

    /// Sets the User-Agent header. It must be a valid header value; this is checked in `build()`.
    #[must_use]
    pub fn user_agent(mut self, ua: impl Into<String>) -> Self {
        self.user_agent = Some(ua.into());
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
    /// A timeout or deadline was outside its valid range.
    #[error("invalid {name}: {reason} (valid range: {valid})")]
    InvalidTimeout {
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
    /// A hint was invalid.
    #[error("invalid hint: {0}")]
    Hint(#[from] TargetParseError),
}

#[cfg(test)]
mod tests {
    use super::*;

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
            OptionsError::InvalidTimeout {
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
    fn builder_setters_chain_and_host_order_defaults_to_shuffled() {
        let _builder = ScanOptions::builder()
            .capabilities(Capabilities::QUICK)
            .max_hosts(10)
            .scan_deadline(None)
            .limits(
                Limits::default()
                    .retries(1)
                    .host_order(HostOrder::Sequential),
            );
        assert_eq!(HostOrder::default(), HostOrder::Shuffled);
    }
}
