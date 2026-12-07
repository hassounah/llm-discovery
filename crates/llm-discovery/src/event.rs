//! Scan events, progress, summaries and warnings.
//!
//! # Ordering contract
//!
//! 1. `Started` is first when resolution succeeds. When resolution fails before `Started`, `Started`
//!    is absent and `Finished` with `ScanSummary::error` set is the only event.
//! 2. Warnings produced during resolution come immediately after `Started`.
//! 3. All `HintFound` events come next, before any `HostAlive` or `PortOpen` event.
//! 4. For each endpoint: `ProviderIdentified`, then its `ModelFound`s, then its `ModelEnriched`s.
//! 5. `EndpointAliased` comes after the `ProviderIdentified` of both endpoints involved.
//! 6. `StageComplete` is emitted when a stage has drained.
//! 7. `Finished` is always last, including after cancellation or a deadline.

use std::borrow::Cow;
use std::fmt;

use ipnet::IpNet;
use serde::{Deserialize, Serialize};
use url::Url;

use crate::capability::{Capabilities, Capability};
use crate::credentials::CredentialTier;
use crate::model::{DiscoveredEndpoint, DiscoveredModel, url_serde};
use crate::outcome::OpenPort;
use crate::sanitize::sanitize_warning;
use crate::target::{Hint, HostRef};

/// The message of the `EndpointError` warning raised when a stage task panics. The scan summary
/// counts these in `ScanSummary::internal_errors`.
pub(crate) const INTERNAL_ERROR: &str = "internal error";

/// One event of a running scan.
#[non_exhaustive]
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum ScanEvent {
    /// First event when resolution succeeds. No scan traffic has been sent yet.
    Started {
        /// A unique id for this scan.
        scan_id: String,
        /// The targets as given.
        targets: Vec<String>,
        /// The exact, deduplicated number of hosts.
        hosts: u64,
        /// The ports that will be swept.
        ports: Vec<u16>,
        /// The capabilities that will run.
        capabilities: Capabilities,
        /// The permit pool sizes.
        permits: Permits,
    },
    /// A hint was accepted.
    HintFound {
        /// The hint.
        hint: Hint,
    },
    /// A host answered.
    HostAlive {
        /// The host.
        host: HostRef,
        /// How it answered.
        method: AliveMethod,
    },
    /// A port accepted a connection.
    PortOpen {
        /// The open port.
        open: OpenPort,
    },
    /// A provider was identified. The version is already resolved; there is no model count.
    ProviderIdentified {
        /// The endpoint.
        endpoint: DiscoveredEndpoint,
    },
    /// Two endpoints are the same server on different local addresses.
    EndpointAliased {
        /// The endpoint that is kept.
        #[serde(with = "url_serde")]
        canonical: Url,
        /// The endpoint that is folded into it.
        #[serde(with = "url_serde")]
        alias: Url,
    },
    /// A model was found.
    ModelFound {
        /// The model.
        model: DiscoveredModel,
    },
    /// A model's card was enriched. A full replacement for the same `key()`.
    ModelEnriched {
        /// The enriched model.
        model: DiscoveredModel,
    },
    /// Progress of a stage, at most ten per second per stage. Most consumers ignore it.
    Progress(Progress),
    /// A stage has drained.
    StageComplete {
        /// The stage.
        stage: Capability,
        /// The stage's counters.
        stats: StageStats,
    },
    /// Something worth knowing happened.
    Warning(ScanWarning),
    /// Always last. Synthesized by the stream.
    Finished(ScanSummary),
}

impl ScanEvent {
    /// The model carried by `ModelFound` or `ModelEnriched`.
    #[must_use]
    pub fn as_model(&self) -> Option<&DiscoveredModel> {
        match self {
            Self::ModelFound { model } | Self::ModelEnriched { model } => Some(model),
            _ => None,
        }
    }

    /// Whether this is the final `Finished` event.
    #[must_use]
    pub fn is_final(&self) -> bool {
        matches!(self, Self::Finished(_))
    }
}

/// The sizes of the connect and HTTP permit pools.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Permits {
    /// Concurrent TCP connects.
    pub connect: usize,
    /// Concurrent HTTP requests.
    pub http: usize,
}

/// How a host was found alive.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AliveMethod {
    /// An ICMP echo reply.
    Icmp,
    /// A TCP connection to one of the liveness ports.
    Tcp {
        /// The port that accepted.
        port: u16,
    },
}

/// Progress of one stage.
#[non_exhaustive]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Progress {
    /// The stage.
    pub stage: Capability,
    /// Items processed so far.
    pub done: u64,
    /// Items expected in total, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total: Option<u64>,
}

/// Per-stage counters. Fields that do not apply to a stage are 0.
#[non_exhaustive]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StageStats {
    /// Items the stage received, for example (host, port) pairs for the sweep.
    pub items_in: u64,
    /// Items the stage passed on, for example open ports for the sweep.
    pub items_out: u64,
    /// Items that timed out.
    pub timed_out: u64,
    /// Items that were checked a second time.
    pub retested: u64,
    /// Items that succeeded on the second check.
    pub recovered: u64,
    /// HTTP requests made.
    pub requests: u64,
    /// HTTP retries made.
    pub retries: u64,
    /// Errors seen.
    pub errors: u64,
    /// Times the process ran out of file descriptors.
    pub emfile: u64,
    /// Endpoints that hit their deadline.
    pub deadline_hits: u64,
    /// Endpoints that exhausted their request budget.
    pub budget_exhausted: u64,
    /// Matches suppressed because they were for a disabled provider.
    pub suppressed: u64,
}

impl StageStats {
    /// All counters at zero.
    pub(crate) const fn zeroed() -> Self {
        Self {
            items_in: 0,
            items_out: 0,
            timed_out: 0,
            retested: 0,
            recovered: 0,
            requests: 0,
            retries: 0,
            errors: 0,
            emfile: 0,
            deadline_hits: 0,
            budget_exhausted: 0,
            suppressed: 0,
        }
    }
}

fn is_zero(n: &u64) -> bool {
    *n == 0
}

/// The final summary of a scan.
#[non_exhaustive]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScanSummary {
    /// The scan's unique id.
    pub scan_id: String,
    /// Wall-clock duration in milliseconds.
    pub duration_ms: u64,
    /// Hosts covered.
    pub hosts: u64,
    /// Hosts found alive. `None` when HostAlive was disabled.
    #[serde(default)]
    pub hosts_alive: Option<u64>,
    /// (host, port) pairs probed.
    pub ports_probed: u64,
    /// Ports found open.
    pub ports_open: u64,
    /// Endpoints found.
    pub endpoints: u64,
    /// Endpoints that required credentials.
    pub endpoints_auth_required: u64,
    /// Endpoints whose TLS failed.
    pub endpoints_tls_failed: u64,
    /// Models found.
    pub models: u64,
    /// Warnings raised.
    pub warnings: u64,
    /// Tasks that panicked: endpoint tasks and the tasks of the sweep, liveness and pipeline
    /// stages. Each also raised an `EndpointError` warning whose message is "internal error". Non-zero
    /// means a bug in this library, or a tokio runtime built without the I/O and time drivers (see
    /// [`scan_stream`](crate::scan_stream)): the results may be missing endpoints.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub internal_errors: u64,
    /// Whether the scan was cancelled.
    pub cancelled: bool,
    /// Whether the scan deadline was exceeded.
    pub deadline_exceeded: bool,
    /// The permit pool sizes used.
    pub permits: Permits,
    /// Set when the scan failed before `Started`. `collect_*` maps it back to the typed `ScanError`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<ScanFailure>,
}

/// A scan failure carried in the event stream.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScanFailure {
    /// The stable `ScanError::code()` string.
    pub code: String,
    /// The error's display text.
    pub message: String,
}

/// A non-fatal condition raised during a scan.
///
/// Server-supplied strings inside warnings are sanitized and truncated to 256 bytes.
#[non_exhaustive]
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ScanWarning {
    /// ICMP is unavailable; TCP liveness is used instead.
    IcmpUnavailable {
        /// Why.
        reason: String,
    },
    /// The requested concurrency was lowered to fit the file-descriptor limit.
    FdLimitClamped {
        /// The concurrency asked for.
        requested: usize,
        /// The concurrency used.
        effective: usize,
        /// The soft limit.
        soft_limit: u64,
        /// Descriptors already open.
        open_fds: u64,
    },
    /// A hostname did not resolve.
    DnsFailed {
        /// The hostname.
        name: String,
        /// Why.
        reason: String,
    },
    /// Addresses were dropped by the address-class guard.
    OutOfScope {
        /// The target that was dropped.
        target: String,
        /// How many addresses were dropped.
        count: u64,
    },
    /// A local subnet was clamped to a smaller range.
    LocalSubnetClamped {
        /// The interface name.
        interface: String,
        /// The original network.
        from: IpNet,
        /// The clamped network.
        to: IpNet,
    },
    /// Local interfaces could not be listed; only loopback is scanned.
    LocalSubnetsUnavailable {
        /// Why: the feature is off, or listing failed.
        reason: String,
    },
    /// A TLS handshake or verification failed.
    TlsFailed {
        /// The endpoint.
        #[serde(with = "url_serde")]
        url: Url,
        /// The sanitized reason.
        reason: String,
    },
    /// A response exceeded its byte cap.
    ResponseTooLarge {
        /// The endpoint.
        #[serde(with = "url_serde")]
        url: Url,
        /// The request path.
        path: String,
    },
    /// The scan's memory budget had no room for a response from this endpoint, so the endpoint's
    /// stage ended early. Raised at most once per endpoint and stage. The endpoint is neither
    /// closed nor "not a provider": it was not fully examined.
    MemoryBudgetExhausted {
        /// The endpoint.
        #[serde(with = "url_serde")]
        url: Url,
        /// The stage that was cut short.
        stage: Capability,
    },
    /// The model list was cut short.
    ModelsTruncated {
        /// The endpoint.
        #[serde(with = "url_serde")]
        url: Url,
        /// Models kept.
        kept: usize,
    },
    /// Models with invalid ids were dropped.
    ModelsDropped {
        /// The endpoint.
        #[serde(with = "url_serde")]
        url: Url,
        /// Models dropped.
        count: usize,
        /// Why.
        reason: String,
    },
    /// Enrichment stopped early.
    EnrichTruncated {
        /// The endpoint.
        #[serde(with = "url_serde")]
        url: Url,
        /// Models enriched.
        enriched: usize,
        /// Models left unenriched.
        remaining: usize,
    },
    /// A stage failed on one endpoint.
    EndpointError {
        /// The endpoint.
        #[serde(with = "url_serde")]
        url: Url,
        /// The stage that failed.
        stage: Capability,
        /// The sanitized message.
        message: String,
    },
    /// A credential was presented to an endpoint. Emitted once per endpoint.
    CredentialPresented {
        /// The endpoint.
        #[serde(with = "url_serde")]
        url: Url,
        /// Which tier supplied the credential.
        tier: CredentialTier,
        /// Whether the connection was plain HTTP.
        plaintext: bool,
        /// Whether it was accepted.
        outcome: CredentialOutcome,
    },
    /// The scan found no models, but saw endpoints that require credentials or failed TLS.
    NoModelsButEndpoints {
        /// Endpoints that required credentials.
        auth_required: u64,
        /// Endpoints whose TLS failed.
        tls_failed: u64,
    },
    /// Hints were supplied but the Hints capability was off.
    HintsIgnored {
        /// How many hints were ignored.
        count: usize,
    },
}

impl ScanWarning {
    /// Strips control and format characters from every free-text field and caps each at 256 bytes.
    ///
    /// Applied to every warning built from server-supplied or resolver text before it is emitted.
    #[must_use]
    // Called by the identify and enrich stages (plan step 2.3).
    #[allow(dead_code)]
    pub(crate) fn sanitized(mut self) -> Self {
        fn clean(s: &mut String) {
            if let Cow::Owned(cleaned) = sanitize_warning(s) {
                *s = cleaned;
            }
        }
        match &mut self {
            Self::IcmpUnavailable { reason }
            | Self::LocalSubnetsUnavailable { reason }
            | Self::TlsFailed { reason, .. }
            | Self::ModelsDropped { reason, .. } => clean(reason),
            Self::DnsFailed { name, reason } => {
                clean(name);
                clean(reason);
            }
            Self::OutOfScope { target, .. } => clean(target),
            Self::LocalSubnetClamped { interface, .. } => clean(interface),
            Self::ResponseTooLarge { path, .. } => clean(path),
            Self::EndpointError { message, .. } => clean(message),
            Self::FdLimitClamped { .. }
            | Self::ModelsTruncated { .. }
            | Self::EnrichTruncated { .. }
            | Self::MemoryBudgetExhausted { .. }
            | Self::CredentialPresented { .. }
            | Self::NoModelsButEndpoints { .. }
            | Self::HintsIgnored { .. } => {}
        }
        self
    }

    /// The machine-readable kind of this warning: the `kind` tag of its JSON form.
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            Self::IcmpUnavailable { .. } => "icmp_unavailable",
            Self::FdLimitClamped { .. } => "fd_limit_clamped",
            Self::DnsFailed { .. } => "dns_failed",
            Self::OutOfScope { .. } => "out_of_scope",
            Self::LocalSubnetClamped { .. } => "local_subnet_clamped",
            Self::LocalSubnetsUnavailable { .. } => "local_subnets_unavailable",
            Self::TlsFailed { .. } => "tls_failed",
            Self::ResponseTooLarge { .. } => "response_too_large",
            Self::MemoryBudgetExhausted { .. } => "memory_budget_exhausted",
            Self::ModelsTruncated { .. } => "models_truncated",
            Self::ModelsDropped { .. } => "models_dropped",
            Self::EnrichTruncated { .. } => "enrich_truncated",
            Self::EndpointError { .. } => "endpoint_error",
            Self::CredentialPresented { .. } => "credential_presented",
            Self::NoModelsButEndpoints { .. } => "no_models_but_endpoints",
            Self::HintsIgnored { .. } => "hints_ignored",
        }
    }
}

/// A one-line, human-readable form of the warning, without its kind.
///
/// Free text inside it was sanitized when the warning was built. The text is meant for logs and
/// terminals; match on [`ScanWarning::kind`] or the variant, not on this text.
impl fmt::Display for ScanWarning {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::IcmpUnavailable { reason } => {
                write!(
                    f,
                    "ICMP is unavailable ({reason}); using TCP to check which hosts are alive"
                )
            }
            Self::FdLimitClamped {
                requested,
                effective,
                soft_limit,
                open_fds,
            } => write!(
                f,
                "concurrency lowered from {requested} to {effective} to fit the file-descriptor \
                 limit ({soft_limit}, {open_fds} already open)"
            ),
            Self::DnsFailed { name, reason } => write!(f, "could not resolve {name}: {reason}"),
            Self::OutOfScope { target, count } => write!(
                f,
                "{count} address(es) of {target} are outside the allowed address ranges and were not scanned"
            ),
            Self::LocalSubnetClamped {
                interface,
                from,
                to,
            } => write!(
                f,
                "local network {from} on {interface} was narrowed to {to}"
            ),
            Self::LocalSubnetsUnavailable { reason } => {
                write!(
                    f,
                    "could not list local networks ({reason}); only loopback is scanned"
                )
            }
            Self::TlsFailed { url, reason } => write!(f, "TLS failed for {url}: {reason}"),
            Self::ResponseTooLarge { url, path } => {
                write!(
                    f,
                    "{url}: the response to {path} was larger than the allowed size and was discarded"
                )
            }
            Self::MemoryBudgetExhausted { url, stage } => write!(
                f,
                "{url}: the scan ran out of memory budget during the {stage:?} stage, so this endpoint was not fully examined"
            ),
            Self::ModelsTruncated { url, kept } => {
                write!(f, "{url}: the model list was cut short after {kept} models")
            }
            Self::ModelsDropped { url, count, reason } => {
                write!(f, "{url}: dropped {count} model(s): {reason}")
            }
            Self::EnrichTruncated {
                url,
                enriched,
                remaining,
            } => write!(
                f,
                "{url}: enriched {enriched} model(s); {remaining} left without details"
            ),
            Self::EndpointError {
                url,
                stage,
                message,
            } => write!(f, "{url}: the {stage:?} stage failed: {message}"),
            Self::CredentialPresented {
                url,
                tier,
                plaintext,
                outcome,
            } => {
                let tier = match tier {
                    CredentialTier::Endpoint => "endpoint",
                    CredentialTier::Host => "host",
                    CredentialTier::Net => "network",
                    CredentialTier::Provider => "provider",
                    CredentialTier::Global => "global",
                };
                let outcome = match outcome {
                    CredentialOutcome::Authenticated => "accepted",
                    CredentialOutcome::Rejected => "not accepted",
                };
                let transport = if *plaintext {
                    "sent in cleartext over plain HTTP"
                } else {
                    "sent over TLS"
                };
                write!(
                    f,
                    "a {tier} credential was {transport} to {url} ({outcome})"
                )
            }
            Self::NoModelsButEndpoints {
                auth_required,
                tls_failed,
            } => write!(
                f,
                "no models found, but {auth_required} endpoint(s) require credentials and {tls_failed} failed TLS"
            ),
            Self::HintsIgnored { count } => write!(
                f,
                "{count} hint(s) were ignored because the Hints capability is off"
            ),
        }
    }
}

/// Whether a presented credential was accepted.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CredentialOutcome {
    /// The endpoint accepted the credential.
    Authenticated,
    /// The endpoint did not accept the credential: it answered 401 or 403, or answered the
    /// authenticated request inconclusively (an error status, a redirect, an unusable list, a
    /// transport failure). Either way nothing more is sent to that endpoint.
    Rejected,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn summary() -> ScanSummary {
        ScanSummary {
            scan_id: "s1".into(),
            duration_ms: 5,
            hosts: 1,
            hosts_alive: None,
            ports_probed: 0,
            ports_open: 0,
            endpoints: 0,
            endpoints_auth_required: 0,
            endpoints_tls_failed: 0,
            models: 0,
            warnings: 0,
            internal_errors: 0,
            cancelled: false,
            deadline_exceeded: false,
            permits: Permits {
                connect: 1,
                http: 1,
            },
            error: None,
        }
    }

    #[test]
    fn finished_is_final_and_others_are_not() {
        assert!(ScanEvent::Finished(summary()).is_final());
        let progress = ScanEvent::Progress(Progress {
            stage: Capability::PortSweep,
            done: 1,
            total: None,
        });
        assert!(!progress.is_final());
        assert!(progress.as_model().is_none());
    }

    #[test]
    fn events_are_tagged_snake_case() {
        let ev = ScanEvent::Finished(summary());
        let v = serde_json::to_value(&ev).unwrap();
        assert_eq!(v["event"], "finished");
        assert!(v.get("error").is_none());
        let back: ScanEvent = serde_json::from_value(v).unwrap();
        assert!(back.is_final());
    }

    #[test]
    fn started_carries_capabilities_as_a_list() {
        let ev = ScanEvent::Started {
            scan_id: "s1".into(),
            targets: vec!["@local".into()],
            hosts: 3,
            ports: vec![11434],
            capabilities: Capabilities::QUICK,
            permits: Permits {
                connect: 4,
                http: 2,
            },
        };
        let v = serde_json::to_value(&ev).unwrap();
        assert_eq!(v["event"], "started");
        assert_eq!(
            v["capabilities"],
            serde_json::json!(["port_sweep", "identify"])
        );
    }

    #[test]
    fn summary_error_round_trips_and_required_fields_stay_required() {
        let mut s = summary();
        s.error = Some(ScanFailure {
            code: "no_hosts".into(),
            message: "no targets given".into(),
        });
        let v = serde_json::to_value(&s).unwrap();
        assert_eq!(v["error"]["code"], "no_hosts");
        let back: ScanSummary = serde_json::from_value(v.clone()).unwrap();
        assert_eq!(serde_json::to_value(&back).unwrap(), v);
        let mut missing = v;
        missing.as_object_mut().unwrap().remove("duration_ms");
        assert!(serde_json::from_value::<ScanSummary>(missing).is_err());
    }

    #[test]
    fn warning_kinds_are_snake_case() {
        let w = ScanWarning::LocalSubnetsUnavailable {
            reason: "feature off".into(),
        };
        let v = serde_json::to_value(&w).unwrap();
        assert_eq!(v["kind"], "local_subnets_unavailable");
        let w = ScanWarning::CredentialPresented {
            url: Url::parse("http://10.0.0.1:8000").unwrap(),
            tier: CredentialTier::Global,
            plaintext: true,
            outcome: CredentialOutcome::Rejected,
        };
        let v = serde_json::to_value(&w).unwrap();
        assert_eq!(v["tier"], "global");
        assert_eq!(v["outcome"], "rejected");
    }

    #[test]
    fn alive_method_tags() {
        // Tagged with "kind", snake_case.
        assert_eq!(
            serde_json::to_value(AliveMethod::Tcp { port: 22 }).unwrap(),
            serde_json::json!({"kind": "tcp", "port": 22})
        );
        assert_eq!(
            serde_json::to_value(AliveMethod::Icmp).unwrap(),
            serde_json::json!({"kind": "icmp"})
        );
    }

    fn url(s: &str) -> Url {
        Url::parse(s).unwrap()
    }

    #[test]
    fn kind_matches_the_json_tag_and_display_is_one_line_without_the_kind() {
        for w in every_warning() {
            let v = serde_json::to_value(&w).unwrap();
            assert_eq!(v["kind"], w.kind(), "{w:?}");
            let text = w.to_string();
            assert!(!text.is_empty() && !text.contains('\n'), "{text:?}");
            assert!(!text.contains(w.kind()), "{text:?} repeats its kind");
        }
    }

    #[test]
    fn a_presented_credential_says_cleartext_when_it_was() {
        let mut w = ScanWarning::CredentialPresented {
            url: url("http://10.0.0.1:8000"),
            tier: CredentialTier::Global,
            plaintext: true,
            outcome: CredentialOutcome::Rejected,
        };
        assert!(w.to_string().contains("sent in cleartext"), "{w}");
        assert!(w.to_string().contains("not accepted"), "{w}");
        if let ScanWarning::CredentialPresented { plaintext, .. } = &mut w {
            *plaintext = false;
        }
        assert!(!w.to_string().contains("cleartext"), "{w}");
    }

    fn every_warning() -> Vec<ScanWarning> {
        vec![
            ScanWarning::IcmpUnavailable { reason: "r".into() },
            ScanWarning::FdLimitClamped {
                requested: 9,
                effective: 5,
                soft_limit: 256,
                open_fds: 10,
            },
            ScanWarning::DnsFailed {
                name: "h".into(),
                reason: "r".into(),
            },
            ScanWarning::OutOfScope {
                target: "t".into(),
                count: 3,
            },
            ScanWarning::LocalSubnetClamped {
                interface: "eth0".into(),
                from: "10.0.0.0/8".parse().unwrap(),
                to: "10.0.0.0/24".parse().unwrap(),
            },
            ScanWarning::LocalSubnetsUnavailable { reason: "r".into() },
            ScanWarning::TlsFailed {
                url: url("https://10.0.0.1:8443"),
                reason: "r".into(),
            },
            ScanWarning::ResponseTooLarge {
                url: url("http://10.0.0.1:80"),
                path: "/v1/models".into(),
            },
            ScanWarning::MemoryBudgetExhausted {
                url: url("http://10.0.0.1:80"),
                stage: Capability::Identify,
            },
            ScanWarning::ModelsTruncated {
                url: url("http://10.0.0.1:80"),
                kept: 4,
            },
            ScanWarning::ModelsDropped {
                url: url("http://10.0.0.1:80"),
                count: 2,
                reason: "r".into(),
            },
            ScanWarning::EnrichTruncated {
                url: url("http://10.0.0.1:80"),
                enriched: 1,
                remaining: 2,
            },
            ScanWarning::EndpointError {
                url: url("http://10.0.0.1:80"),
                stage: Capability::Identify,
                message: "m".into(),
            },
            ScanWarning::CredentialPresented {
                url: url("http://10.0.0.1:80"),
                tier: CredentialTier::Host,
                plaintext: false,
                outcome: CredentialOutcome::Authenticated,
            },
            ScanWarning::NoModelsButEndpoints {
                auth_required: 1,
                tls_failed: 2,
            },
            ScanWarning::HintsIgnored { count: 3 },
        ]
    }

    fn every_event() -> Vec<ScanEvent> {
        let model = crate::model::tests::sample_model();
        let mut failed = summary();
        failed.error = Some(ScanFailure {
            code: "all_dns_failed".into(),
            message: "nothing resolved".into(),
        });
        vec![
            ScanEvent::Started {
                scan_id: "s1".into(),
                targets: vec!["10.0.0.0/30".into()],
                hosts: 4,
                ports: vec![11434],
                capabilities: Capabilities::STANDARD,
                permits: Permits {
                    connect: 8,
                    http: 4,
                },
            },
            ScanEvent::HintFound {
                hint: Hint::new(url("http://10.0.0.1:11434")).unwrap(),
            },
            ScanEvent::HostAlive {
                host: HostRef::from_ip("10.0.0.1".parse().unwrap()),
                method: AliveMethod::Icmp,
            },
            ScanEvent::PortOpen {
                open: OpenPort {
                    host: HostRef::from_ip("10.0.0.1".parse().unwrap()),
                    port: 11434,
                    rtt_ms: 3,
                },
            },
            ScanEvent::ProviderIdentified {
                endpoint: model.endpoint.clone(),
            },
            ScanEvent::EndpointAliased {
                canonical: url("http://127.0.0.1:11434"),
                alias: url("http://192.168.1.20:11434"),
            },
            ScanEvent::ModelFound {
                model: model.clone(),
            },
            ScanEvent::ModelEnriched { model },
            ScanEvent::Progress(Progress {
                stage: Capability::PortSweep,
                done: 5,
                total: None,
            }),
            ScanEvent::StageComplete {
                stage: Capability::Identify,
                stats: StageStats::zeroed(),
            },
            ScanEvent::Warning(ScanWarning::HintsIgnored { count: 1 }),
            ScanEvent::Finished(summary()),
            ScanEvent::Finished(failed),
        ]
    }

    #[test]
    fn every_event_and_warning_round_trips() {
        for ev in every_event() {
            let v = serde_json::to_value(&ev).unwrap();
            assert!(v["event"].is_string(), "{v}");
            let back: ScanEvent = serde_json::from_value(v.clone()).unwrap();
            assert_eq!(serde_json::to_value(&back).unwrap(), v);
        }
        for w in every_warning() {
            let v = serde_json::to_value(&w).unwrap();
            assert!(v["kind"].is_string(), "{v}");
            let back: ScanWarning = serde_json::from_value(v.clone()).unwrap();
            assert_eq!(serde_json::to_value(&back).unwrap(), v);
        }
    }

    #[test]
    fn newtype_variants_flatten_into_the_event_object() {
        let v = serde_json::to_value(ScanEvent::Progress(Progress {
            stage: Capability::PortSweep,
            done: 5,
            total: Some(9),
        }))
        .unwrap();
        assert_eq!(v["event"], "progress");
        assert_eq!(v["done"], 5);
        let v = serde_json::to_value(ScanEvent::Warning(ScanWarning::HintsIgnored { count: 1 }))
            .unwrap();
        assert_eq!(
            (&v["event"], &v["kind"]),
            (&"warning".into(), &"hints_ignored".into())
        );
    }

    #[test]
    fn event_urls_have_no_trailing_slash() {
        let v = serde_json::to_value(ScanEvent::EndpointAliased {
            canonical: url("http://127.0.0.1:11434"),
            alias: url("http://192.168.1.20:11434"),
        })
        .unwrap();
        assert_eq!(v["canonical"], "http://127.0.0.1:11434");
        assert_eq!(v["alias"], "http://192.168.1.20:11434");
        let v = serde_json::to_value(ScanWarning::HintsIgnored { count: 0 }).unwrap();
        assert!(v.get("url").is_none());
        let v = serde_json::to_value(ScanWarning::ModelsTruncated {
            url: url("http://10.0.0.1:8080"),
            kept: 1,
        })
        .unwrap();
        assert_eq!(v["url"], "http://10.0.0.1:8080");
    }

    #[test]
    fn unknown_fields_are_accepted_and_missing_required_ones_rejected() {
        let mut v = serde_json::to_value(ScanWarning::OutOfScope {
            target: "t".into(),
            count: 1,
        })
        .unwrap();
        v["extra"] = serde_json::json!(true);
        assert!(serde_json::from_value::<ScanWarning>(v.clone()).is_ok());
        v.as_object_mut().unwrap().remove("count");
        assert!(serde_json::from_value::<ScanWarning>(v).is_err());
        let mut p = serde_json::json!({"event": "progress", "stage": "port_sweep", "done": 1});
        assert!(serde_json::from_value::<ScanEvent>(p.clone()).is_ok());
        p.as_object_mut().unwrap().remove("done");
        assert!(serde_json::from_value::<ScanEvent>(p).is_err());
    }

    #[test]
    fn warnings_are_stripped_and_capped_at_256_bytes() {
        let long = format!("a\u{0}b\u{200b}{}", "é".repeat(300));
        let w = ScanWarning::EndpointError {
            url: url("http://10.0.0.1:80"),
            stage: Capability::Enrich,
            message: long.clone(),
        }
        .sanitized();
        let ScanWarning::EndpointError { message, .. } = w else {
            panic!("variant changed");
        };
        assert!(message.len() <= 256, "{}", message.len());
        assert!(message.starts_with("ab"));
        assert!(message.ends_with('…'));
        assert!(!message.contains('\u{0}') && !message.contains('\u{200b}'));
        // Every text-bearing variant is covered.
        for w in every_warning() {
            let before = serde_json::to_value(&w).unwrap();
            let loud = match w {
                ScanWarning::IcmpUnavailable { .. } => ScanWarning::IcmpUnavailable {
                    reason: long.clone(),
                },
                ScanWarning::DnsFailed { .. } => ScanWarning::DnsFailed {
                    name: long.clone(),
                    reason: long.clone(),
                },
                ScanWarning::OutOfScope { count, .. } => ScanWarning::OutOfScope {
                    target: long.clone(),
                    count,
                },
                ScanWarning::LocalSubnetsUnavailable { .. } => {
                    ScanWarning::LocalSubnetsUnavailable {
                        reason: long.clone(),
                    }
                }
                ScanWarning::TlsFailed { url, .. } => ScanWarning::TlsFailed {
                    url,
                    reason: long.clone(),
                },
                ScanWarning::ResponseTooLarge { url, .. } => ScanWarning::ResponseTooLarge {
                    url,
                    path: long.clone(),
                },
                ScanWarning::ModelsDropped { url, count, .. } => ScanWarning::ModelsDropped {
                    url,
                    count,
                    reason: long.clone(),
                },
                ScanWarning::LocalSubnetClamped { from, to, .. } => {
                    ScanWarning::LocalSubnetClamped {
                        interface: long.clone(),
                        from,
                        to,
                    }
                }
                other => {
                    // No free text: unchanged by sanitizing.
                    assert_eq!(
                        serde_json::to_value(other.clone().sanitized()).unwrap(),
                        before
                    );
                    continue;
                }
            };
            let after = serde_json::to_value(loud.sanitized()).unwrap();
            for (k, val) in after.as_object().unwrap() {
                if let Some(s) = val.as_str() {
                    assert!(s.len() <= 256, "{k} is {} bytes", s.len());
                }
            }
        }
    }

    #[test]
    fn zeroed_stats_are_zero() {
        let s = StageStats::zeroed();
        assert_eq!(s.items_in + s.requests + s.suppressed, 0);
    }
}
