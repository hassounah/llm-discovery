//! Error types for scans, probes and target parsing.

use std::fmt;

use url::Url;

use crate::event::ScanWarning;
use crate::model::DiscoveredModel;
use crate::options::OptionsError;
use crate::provider::ProviderId;

/// Why a target, hint or probe URL could not be parsed.
///
/// Userinfo is always redacted to `***` in the carried text, so a canary password never appears in
/// `Display` or `Debug` output.
#[non_exhaustive]
#[derive(Debug, thiserror::Error)]
pub enum TargetParseError {
    /// The text looked like a CIDR block but is not one.
    #[error("invalid CIDR '{input}': {reason}{}", suggestion_suffix(.suggestion))]
    BadCidr {
        /// The offending text.
        input: String,
        /// Why it was rejected.
        reason: String,
        /// A "did you mean" suggestion, when one is cheap to compute.
        suggestion: Option<String>,
    },
    /// The text looked like an address range but is not one.
    #[error("invalid range '{input}': {reason}{}", suggestion_suffix(.suggestion))]
    BadRange {
        /// The offending text.
        input: String,
        /// Why it was rejected.
        reason: String,
        /// A "did you mean" suggestion, when one is cheap to compute.
        suggestion: Option<String>,
    },
    /// The text is not a valid hostname or IP address.
    #[error("invalid host '{input}': {reason}{}", suggestion_suffix(.suggestion))]
    BadHostname {
        /// The offending text.
        input: String,
        /// Why it was rejected.
        reason: String,
        /// A "did you mean" suggestion, when one is cheap to compute.
        suggestion: Option<String>,
    },
    /// A target carried a port; targets are hosts, not endpoints.
    #[error(
        "`{input}`: targets are hosts, not endpoints; to check one URL use probe(\"http://{input}\"), or add the port with Providers::add_ports"
    )]
    PortNotAllowed {
        /// The offending text, for example `192.168.1.20:11434`.
        input: String,
    },
    /// A single-target parser was given a list.
    #[error("`{input}` is a list; use Targets::parse for comma or space separated targets")]
    UseTargetsForLists {
        /// The offending text.
        input: String,
    },
    /// One element of a list failed to parse.
    #[error("target #{index} '{token}': {source}")]
    InList {
        /// Zero-based position of the element in the list.
        index: usize,
        /// The offending element, with userinfo redacted.
        token: String,
        /// Why the element was rejected.
        #[source]
        source: Box<TargetParseError>,
    },
    /// A hint origin was rejected.
    #[error("invalid hint '{input}': {reason}")]
    InvalidHint {
        /// The offending text, with userinfo redacted.
        input: String,
        /// Why it was rejected, for example "put credentials in Credentials, not the URL".
        reason: String,
    },
}

fn suggestion_suffix(suggestion: &Option<String>) -> String {
    match suggestion {
        Some(s) => format!(" (did you mean {s}?)"),
        None => String::new(),
    }
}

/// Why a scan had no hosts to scan.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NoHostsReason {
    /// The target list was empty.
    EmptyTargets,
    /// Every hostname in the target list failed to resolve.
    AllDnsFailed {
        /// The hostnames that failed.
        names: Vec<String>,
    },
    /// `Target::local()` found no usable interface, and loopback was unusable too.
    NoLocalInterfaces,
}

impl fmt::Display for NoHostsReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyTargets => f.write_str(
                "no targets given; pass Target::local() to scan this machine's networks, or a CIDR/host such as 192.168.1.0/24",
            ),
            Self::AllDnsFailed { names } => {
                write!(f, "none of the hostnames resolved: {}", names.join(", "))
            }
            Self::NoLocalInterfaces => f.write_str(
                "Target::local() found no usable interfaces (only loopback was scanned)",
            ),
        }
    }
}

/// Renders a host count, using `2^N` for large powers of two.
fn fmt_host_count(requested: u128) -> String {
    if requested >= (1u128 << 32) && requested.is_power_of_two() {
        format!("2^{} hosts", requested.trailing_zeros())
    } else {
        format!("{requested} hosts")
    }
}

/// Advice for shrinking an over-large target list.
fn host_cap_hint(requested: u128) -> &'static str {
    if requested > u128::from(u32::MAX) {
        "list specific addresses or use an IPv6 prefix of /116 or longer"
    } else {
        "list specific addresses, use a longer prefix, or raise max_hosts"
    }
}

/// Why a scan failed.
#[non_exhaustive]
#[derive(Debug, thiserror::Error)]
pub enum ScanError {
    /// The scan options were invalid.
    #[error(transparent)]
    Options(#[from] OptionsError),
    /// A target could not be parsed.
    #[error(transparent)]
    Target(#[from] TargetParseError),
    /// There was nothing to scan.
    #[error("{reason}")]
    NoHosts {
        /// Why no hosts were available.
        reason: NoHostsReason,
    },
    /// Every target was outside the private and local address ranges.
    #[error(
        "all targets are outside private/local address ranges (e.g. {example}); to scan public addresses, build options with ScanOptions::builder().allow_public_targets(true) and pass them to scan_with or scan_stream_with"
    )]
    OutOfScope {
        /// One example of an out-of-scope address.
        example: String,
    },
    /// The deduplicated host count exceeded `max_hosts`.
    #[error("{} exceed max_hosts={max}; {}", fmt_host_count(*.requested), host_cap_hint(*.requested))]
    TooManyHosts {
        /// The deduplicated number of hosts requested.
        requested: u128,
        /// The configured cap.
        max: u32,
    },
    /// `scan()` was called with a capability set that lacks Identify.
    #[error(
        "scan() returns models and requires the Identify capability; use scan_stream() for capability sets without Identify"
    )]
    IdentifyRequired,
    /// The HTTP or TLS client could not be built.
    #[error("failed to initialise the HTTP/TLS client: {0}")]
    HttpClient(#[source] Box<dyn std::error::Error + Send + Sync>),
    /// The scan was cancelled.
    #[error("scan cancelled ({} models found before cancellation; see the error's fields)", .models.len())]
    Cancelled {
        /// Models found before cancellation.
        models: Vec<DiscoveredModel>,
        /// Warnings raised before cancellation.
        warnings: Vec<ScanWarning>,
    },
    /// The scan deadline was exceeded.
    #[error("scan deadline exceeded ({} models found; see the error's fields)", .models.len())]
    DeadlineExceeded {
        /// Models found before the deadline.
        models: Vec<DiscoveredModel>,
        /// Warnings raised before the deadline.
        warnings: Vec<ScanWarning>,
    },
    /// An async entry point was called outside a tokio runtime.
    #[error("no tokio runtime; call from within a tokio runtime or enable the `blocking` feature")]
    NoRuntime,
}

impl ScanError {
    /// A stable, machine-readable code for this error, as carried in `ScanFailure::code`.
    #[must_use]
    pub fn code(&self) -> &'static str {
        match self {
            Self::Options(_) => "options",
            Self::Target(_) => "target",
            Self::NoHosts { .. } => "no_hosts",
            Self::OutOfScope { .. } => "out_of_scope",
            Self::TooManyHosts { .. } => "too_many_hosts",
            Self::IdentifyRequired => "identify_required",
            Self::HttpClient(_) => "http_client",
            Self::Cancelled { .. } => "cancelled",
            Self::DeadlineExceeded { .. } => "deadline_exceeded",
            Self::NoRuntime => "no_runtime",
        }
    }
}

/// Why a probe of a single endpoint failed.
#[non_exhaustive]
#[derive(Debug, thiserror::Error)]
pub enum ProbeError {
    /// The URL was rejected. Userinfo in `input` is redacted to `***`.
    #[error("invalid URL {input:?}: {reason}")]
    InvalidUrl {
        /// The offending text, with userinfo redacted.
        input: String,
        /// Why it was rejected.
        reason: &'static str,
    },
    /// The URL is outside the private and local address ranges.
    #[error(
        "{url} is outside private/local address ranges; to allow public addresses, build options with ScanOptions::builder().allow_public_targets(true) and call probe_with"
    )]
    OutOfScope {
        /// The probed URL.
        url: Url,
    },
    /// The endpoint could not be reached.
    #[error("could not connect to {url}: {kind}")]
    Unreachable {
        /// The probed URL.
        url: Url,
        /// How the connection failed.
        kind: UnreachableKind,
        /// The underlying error, when there is one.
        #[source]
        source: Option<Box<dyn std::error::Error + Send + Sync>>,
    },
    /// TLS verification failed.
    ///
    /// This is also what a probe reports when the TLS client itself cannot be set up (for example
    /// the root store or a configured CA cannot be loaded). `reason` then says the client could
    /// not be set up, and `url` is the origin that was to be probed.
    #[error(
        "TLS verification failed for {url}: {reason}; add the CA with ScanOptions::builder().ca_pem(..) or .ca_file(..) (recommended), or use .accept_invalid_certs(true), and call probe_with"
    )]
    Tls {
        /// The probed URL.
        url: Url,
        /// The sanitized failure reason.
        reason: String,
    },
    /// The endpoint requires credentials.
    #[error("{url} requires credentials{}; pass them with ScanOptions::builder().credentials(Credentials::from_env()) and call probe_with", guess_suffix(.provider_guess))]
    AuthRequired {
        /// The probed URL.
        url: Url,
        /// The provider the endpoint looks like, when known.
        provider_guess: Option<ProviderId>,
    },
    /// The supplied credentials were rejected.
    #[error("credentials were rejected by {url}")]
    CredentialsRejected {
        /// The probed URL.
        url: Url,
    },
    /// HTTP answered, but no provider fingerprint matched.
    #[error("no known provider answered at {url} (HTTP responded, but no fingerprint matched)")]
    NotIdentified {
        /// The probed URL.
        url: Url,
    },
    /// The probe deadline was exceeded.
    #[error("probe deadline exceeded for {url}")]
    DeadlineExceeded {
        /// The probed URL.
        url: Url,
    },
    /// The options were invalid.
    #[error(transparent)]
    Options(#[from] OptionsError),
    /// The probe was cancelled.
    #[error("probe cancelled")]
    Cancelled,
}

impl ProbeError {
    /// A stable, machine-readable code for this error, in the same style as [`ScanError::code`].
    #[must_use]
    pub fn code(&self) -> &'static str {
        match self {
            Self::InvalidUrl { .. } => "invalid_url",
            Self::OutOfScope { .. } => "out_of_scope",
            Self::Unreachable { .. } => "unreachable",
            Self::Tls { .. } => "tls",
            Self::AuthRequired { .. } => "auth_required",
            Self::CredentialsRejected { .. } => "credentials_rejected",
            Self::NotIdentified { .. } => "not_identified",
            Self::DeadlineExceeded { .. } => "deadline_exceeded",
            Self::Options(_) => "options",
            Self::Cancelled => "cancelled",
        }
    }
}

fn guess_suffix(guess: &Option<ProviderId>) -> String {
    match guess {
        Some(id) => format!(" (looks like {id})"),
        None => String::new(),
    }
}

/// How a connection attempt failed.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnreachableKind {
    /// The connection was refused.
    Refused,
    /// The connection attempt timed out.
    TimedOut {
        /// Milliseconds waited before giving up.
        after_ms: u32,
    },
    /// The hostname did not resolve.
    DnsFailed,
    /// There is no route to the host.
    NoRoute,
}

impl fmt::Display for UnreachableKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Refused => f.write_str("connection refused"),
            Self::TimedOut { after_ms } => write!(f, "timed out after {after_ms} ms"),
            Self::DnsFailed => f.write_str("DNS lookup failed"),
            Self::NoRoute => f.write_str("no route to host"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_targets_message_is_verbatim() {
        let e = ScanError::NoHosts {
            reason: NoHostsReason::EmptyTargets,
        };
        assert_eq!(
            e.to_string(),
            "no targets given; pass Target::local() to scan this machine's networks, or a CIDR/host such as 192.168.1.0/24"
        );
        assert_eq!(e.code(), "no_hosts");
    }

    #[test]
    fn all_dns_failed_lists_names() {
        let reason = NoHostsReason::AllDnsFailed {
            names: vec!["gpu1".into(), "gpu2".into()],
        };
        assert_eq!(
            reason.to_string(),
            "none of the hostnames resolved: gpu1, gpu2"
        );
        assert!(
            NoHostsReason::NoLocalInterfaces
                .to_string()
                .contains("loopback")
        );
    }

    #[test]
    fn too_many_hosts_uses_power_notation_and_hint() {
        let e = ScanError::TooManyHosts {
            requested: 1u128 << 64,
            max: 4096,
        };
        assert_eq!(
            e.to_string(),
            "2^64 hosts exceed max_hosts=4096; list specific addresses or use an IPv6 prefix of /116 or longer"
        );
        let small = ScanError::TooManyHosts {
            requested: 5000,
            max: 4096,
        };
        assert!(
            small
                .to_string()
                .starts_with("5000 hosts exceed max_hosts=4096")
        );
    }

    #[test]
    fn scan_error_codes_are_stable() {
        let cases: Vec<(ScanError, &str)> = vec![
            (ScanError::IdentifyRequired, "identify_required"),
            (ScanError::NoRuntime, "no_runtime"),
            (
                ScanError::OutOfScope {
                    example: "8.8.8.8".into(),
                },
                "out_of_scope",
            ),
            (
                ScanError::TooManyHosts {
                    requested: 1,
                    max: 1,
                },
                "too_many_hosts",
            ),
            (
                ScanError::Cancelled {
                    models: vec![],
                    warnings: vec![],
                },
                "cancelled",
            ),
            (
                ScanError::DeadlineExceeded {
                    models: vec![],
                    warnings: vec![],
                },
                "deadline_exceeded",
            ),
            (ScanError::HttpClient("boom".into()), "http_client"),
            (ScanError::Options(OptionsError::NoCapabilities), "options"),
            (
                ScanError::Target(TargetParseError::UseTargetsForLists {
                    input: "a,b".into(),
                }),
                "target",
            ),
        ];
        for (err, code) in cases {
            assert_eq!(err.code(), code, "{err}");
        }
    }

    /// The anchors of the packaged troubleshooting guide: the text of each `## ` and `### ` heading.
    fn guide_headings() -> Vec<&'static str> {
        include_str!("../docs/troubleshooting.md")
            .lines()
            .filter_map(|l| l.strip_prefix("### ").or_else(|| l.strip_prefix("## ")))
            .collect()
    }

    /// `InvalidUrl { .. }` is `invalid_url`.
    fn snake_case_variant(debug: &str) -> String {
        let name: String = debug
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric())
            .collect();
        let mut out = String::new();
        for (i, c) in name.chars().enumerate() {
            if c.is_ascii_uppercase() {
                if i > 0 {
                    out.push('_');
                }
                out.push(c.to_ascii_lowercase());
            } else {
                out.push(c);
            }
        }
        out
    }

    #[test]
    fn every_error_code_has_an_anchor_in_the_troubleshooting_guide() {
        let url = Url::parse("http://10.0.0.5:1").unwrap();
        let scan_errors: Vec<ScanError> = vec![
            ScanError::Options(OptionsError::NoCapabilities),
            ScanError::Target(TargetParseError::UseTargetsForLists {
                input: "a,b".into(),
            }),
            ScanError::NoHosts {
                reason: NoHostsReason::EmptyTargets,
            },
            ScanError::OutOfScope {
                example: "8.8.8.8".into(),
            },
            ScanError::TooManyHosts {
                requested: 2,
                max: 1,
            },
            ScanError::IdentifyRequired,
            ScanError::HttpClient("x".into()),
            ScanError::Cancelled {
                models: vec![],
                warnings: vec![],
            },
            ScanError::DeadlineExceeded {
                models: vec![],
                warnings: vec![],
            },
            ScanError::NoRuntime,
        ];
        let probe_errors: Vec<ProbeError> = vec![
            ProbeError::InvalidUrl {
                input: "x".into(),
                reason: "r",
            },
            ProbeError::OutOfScope { url: url.clone() },
            ProbeError::Unreachable {
                url: url.clone(),
                kind: UnreachableKind::Refused,
                source: None,
            },
            ProbeError::Tls {
                url: url.clone(),
                reason: "r".into(),
            },
            ProbeError::AuthRequired {
                url: url.clone(),
                provider_guess: None,
            },
            ProbeError::CredentialsRejected { url: url.clone() },
            ProbeError::NotIdentified { url: url.clone() },
            ProbeError::DeadlineExceeded { url },
            ProbeError::Options(OptionsError::NoCapabilities),
            ProbeError::Cancelled,
        ];
        // A new variant fails to compile here until it is listed above and given an anchor.
        for e in &scan_errors {
            match e {
                ScanError::Options(_)
                | ScanError::Target(_)
                | ScanError::NoHosts { .. }
                | ScanError::OutOfScope { .. }
                | ScanError::TooManyHosts { .. }
                | ScanError::IdentifyRequired
                | ScanError::HttpClient(_)
                | ScanError::Cancelled { .. }
                | ScanError::DeadlineExceeded { .. }
                | ScanError::NoRuntime => {}
            }
        }
        let mut codes: Vec<String> = scan_errors.iter().map(|e| e.code().to_owned()).collect();
        codes.extend(
            probe_errors
                .iter()
                .map(|e| snake_case_variant(&format!("{e:?}"))),
        );
        let headings = guide_headings();
        for code in &codes {
            assert!(
                headings.contains(&code.as_str()),
                "docs/troubleshooting.md has no `## {code}` heading"
            );
        }
        // And each of those is a `##` heading, as linked from elsewhere.
        let text = include_str!("../docs/troubleshooting.md");
        for code in &codes {
            assert!(
                text.lines().any(|l| l.strip_prefix("## ") == Some(code)),
                "`{code}` is not an h2"
            );
        }
    }

    #[test]
    fn cancelled_message_counts_models() {
        let e = ScanError::Cancelled {
            models: vec![],
            warnings: vec![],
        };
        assert!(e.to_string().starts_with("scan cancelled (0 models found"));
    }

    #[test]
    fn target_parse_error_messages() {
        let e = TargetParseError::PortNotAllowed {
            input: "192.168.1.20:11434".into(),
        };
        assert!(
            e.to_string()
                .contains("probe(\"http://192.168.1.20:11434\")")
        );
        let e = TargetParseError::BadCidr {
            input: "10.0.0.x".into(),
            reason: "not an address".into(),
            suggestion: Some("10.0.0.0/24".into()),
        };
        assert!(e.to_string().ends_with("(did you mean 10.0.0.0/24?)"));
        let e = TargetParseError::InList {
            index: 1,
            token: "bad".into(),
            source: Box::new(TargetParseError::UseTargetsForLists {
                input: "a,b".into(),
            }),
        };
        assert!(e.to_string().starts_with("target #1 'bad':"));
        let e = TargetParseError::InvalidHint {
            input: "http://***@h".into(),
            reason: "put credentials in Credentials, not the URL".into(),
        };
        assert!(e.to_string().contains("***"));
    }

    #[test]
    fn probe_error_codes_are_stable() {
        let url = Url::parse("http://10.0.0.1:8000").unwrap();
        let cases: Vec<(ProbeError, &str)> = vec![
            (
                ProbeError::InvalidUrl {
                    input: "x".into(),
                    reason: "r",
                },
                "invalid_url",
            ),
            (ProbeError::OutOfScope { url: url.clone() }, "out_of_scope"),
            (
                ProbeError::Unreachable {
                    url: url.clone(),
                    kind: UnreachableKind::Refused,
                    source: None,
                },
                "unreachable",
            ),
            (
                ProbeError::Tls {
                    url: url.clone(),
                    reason: "r".into(),
                },
                "tls",
            ),
            (
                ProbeError::AuthRequired {
                    url: url.clone(),
                    provider_guess: None,
                },
                "auth_required",
            ),
            (
                ProbeError::CredentialsRejected { url: url.clone() },
                "credentials_rejected",
            ),
            (
                ProbeError::NotIdentified { url: url.clone() },
                "not_identified",
            ),
            (
                ProbeError::DeadlineExceeded { url: url.clone() },
                "deadline_exceeded",
            ),
            (ProbeError::Cancelled, "cancelled"),
        ];
        for (error, code) in cases {
            assert_eq!(error.code(), code, "{error}");
        }
    }
    #[test]
    fn probe_error_messages() {
        let url = Url::parse("http://10.0.0.1:8000").unwrap();
        let e = ProbeError::AuthRequired {
            url: url.clone(),
            provider_guess: None,
        };
        assert!(e.to_string().contains("requires credentials;"));
        let e = ProbeError::AuthRequired {
            url: url.clone(),
            provider_guess: Some(ProviderId::VLLM),
        };
        assert!(
            e.to_string()
                .contains("requires credentials (looks like vllm);")
        );
        let e = ProbeError::Unreachable {
            url,
            kind: UnreachableKind::TimedOut { after_ms: 250 },
            source: None,
        };
        assert!(e.to_string().ends_with("timed out after 250 ms"));
        assert_eq!(UnreachableKind::Refused.to_string(), "connection refused");
        assert_eq!(UnreachableKind::DnsFailed.to_string(), "DNS lookup failed");
        assert_eq!(UnreachableKind::NoRoute.to_string(), "no route to host");
        assert_eq!(ProbeError::Cancelled.to_string(), "probe cancelled");
    }

    /// Fails to compile when a `ScanError` variant is added without a snapshot row.
    fn scan_error_row(e: &ScanError) -> String {
        match e {
            ScanError::Options(_)
            | ScanError::Target(_)
            | ScanError::NoHosts { .. }
            | ScanError::OutOfScope { .. }
            | ScanError::TooManyHosts { .. }
            | ScanError::IdentifyRequired
            | ScanError::HttpClient(_)
            | ScanError::Cancelled { .. }
            | ScanError::DeadlineExceeded { .. }
            | ScanError::NoRuntime => format!("{:<18} {e}", e.code()),
        }
    }

    #[test]
    fn snapshot_scan_error_messages_and_code_table() {
        let errors = vec![
            ScanError::Options(OptionsError::NoCapabilities),
            ScanError::Target(TargetParseError::UseTargetsForLists {
                input: "a,b".into(),
            }),
            ScanError::NoHosts {
                reason: NoHostsReason::EmptyTargets,
            },
            ScanError::NoHosts {
                reason: NoHostsReason::AllDnsFailed {
                    names: vec!["gpu1".into(), "gpu2".into()],
                },
            },
            ScanError::NoHosts {
                reason: NoHostsReason::NoLocalInterfaces,
            },
            ScanError::OutOfScope {
                example: "8.8.8.8".into(),
            },
            ScanError::TooManyHosts {
                requested: 5000,
                max: 4096,
            },
            ScanError::TooManyHosts {
                requested: 1u128 << 64,
                max: 4096,
            },
            ScanError::IdentifyRequired,
            ScanError::HttpClient("root store unavailable".into()),
            ScanError::Cancelled {
                models: vec![],
                warnings: vec![],
            },
            ScanError::DeadlineExceeded {
                models: vec![],
                warnings: vec![],
            },
            ScanError::NoRuntime,
        ];
        let table: Vec<String> = errors.iter().map(scan_error_row).collect();
        insta::assert_snapshot!("scan_errors", table.join("\n"));
    }

    #[test]
    fn snapshot_options_error_messages() {
        let errors = vec![
            OptionsError::EnrichRequiresIdentify,
            OptionsError::NoCapabilities,
            OptionsError::ZeroLimit { name: "max_hosts" },
            OptionsError::InvalidTimeout {
                name: "ping_timeout",
                reason: "too short",
                valid: "200ms..=10s",
            },
            OptionsError::CaFile {
                path: "ca.pem".into(),
                source: std::io::Error::new(std::io::ErrorKind::NotFound, "no such file"),
            },
            OptionsError::CaInvalid {
                path: "ca.pem".into(),
            },
            OptionsError::Hint(TargetParseError::InvalidHint {
                input: "http://***@10.0.0.1:8000".into(),
                reason: "put credentials in Credentials, not the URL".into(),
            }),
        ];
        // Exhaustiveness guard: a new variant must get a row above.
        for e in &errors {
            match e {
                OptionsError::EnrichRequiresIdentify
                | OptionsError::NoCapabilities
                | OptionsError::ZeroLimit { .. }
                | OptionsError::InvalidTimeout { .. }
                | OptionsError::CaFile { .. }
                | OptionsError::CaInvalid { .. }
                | OptionsError::Hint(_) => {}
            }
        }
        let table: Vec<String> = errors.iter().map(ToString::to_string).collect();
        insta::assert_snapshot!("options_errors", table.join("\n"));
    }

    #[test]
    fn snapshot_unreachable_kinds_and_probe_errors() {
        let kinds = [
            UnreachableKind::Refused,
            UnreachableKind::TimedOut { after_ms: 2000 },
            UnreachableKind::DnsFailed,
            UnreachableKind::NoRoute,
        ];
        for k in &kinds {
            match k {
                UnreachableKind::Refused
                | UnreachableKind::TimedOut { .. }
                | UnreachableKind::DnsFailed
                | UnreachableKind::NoRoute => {}
            }
        }
        let url = Url::parse("http://10.0.0.1:8000").unwrap();
        let mut rows: Vec<String> = kinds.iter().map(ToString::to_string).collect();
        rows.push("--".into());
        let probe_errors = vec![
            ProbeError::InvalidUrl {
                input: "http://***@10.0.0.1".into(),
                reason: "userinfo is not allowed",
            },
            ProbeError::OutOfScope { url: url.clone() },
            ProbeError::Unreachable {
                url: url.clone(),
                kind: UnreachableKind::Refused,
                source: None,
            },
            ProbeError::Tls {
                url: url.clone(),
                reason: "unknown issuer".into(),
            },
            ProbeError::AuthRequired {
                url: url.clone(),
                provider_guess: Some(ProviderId::VLLM),
            },
            ProbeError::CredentialsRejected { url: url.clone() },
            ProbeError::NotIdentified { url: url.clone() },
            ProbeError::DeadlineExceeded { url },
            ProbeError::Options(OptionsError::NoCapabilities),
            ProbeError::Cancelled,
        ];
        for e in &probe_errors {
            match e {
                ProbeError::InvalidUrl { .. }
                | ProbeError::OutOfScope { .. }
                | ProbeError::Unreachable { .. }
                | ProbeError::Tls { .. }
                | ProbeError::AuthRequired { .. }
                | ProbeError::CredentialsRejected { .. }
                | ProbeError::NotIdentified { .. }
                | ProbeError::DeadlineExceeded { .. }
                | ProbeError::Options(_)
                | ProbeError::Cancelled => {}
            }
        }
        rows.extend(probe_errors.iter().map(ToString::to_string));
        insta::assert_snapshot!("unreachable_kinds_and_probe_errors", rows.join("\n"));
    }
}
