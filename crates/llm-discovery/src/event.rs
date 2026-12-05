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

use ipnet::IpNet;
use serde::{Deserialize, Serialize};
use url::Url;

use crate::capability::{Capabilities, Capability};
use crate::credentials::CredentialTier;
use crate::model::{DiscoveredEndpoint, DiscoveredModel};
use crate::outcome::OpenPort;
use crate::target::{Hint, HostRef};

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
        canonical: Url,
        /// The endpoint that is folded into it.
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
#[derive(Debug, Clone, Serialize, Deserialize)]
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
        url: Url,
        /// The sanitized reason.
        reason: String,
    },
    /// A response exceeded its byte cap.
    ResponseTooLarge {
        /// The endpoint.
        url: Url,
        /// The request path.
        path: String,
    },
    /// The model list was cut short.
    ModelsTruncated {
        /// The endpoint.
        url: Url,
        /// Models kept.
        kept: usize,
    },
    /// Models with invalid ids were dropped.
    ModelsDropped {
        /// The endpoint.
        url: Url,
        /// Models dropped.
        count: usize,
        /// Why.
        reason: String,
    },
    /// Enrichment stopped early.
    EnrichTruncated {
        /// The endpoint.
        url: Url,
        /// Models enriched.
        enriched: usize,
        /// Models left unenriched.
        remaining: usize,
    },
    /// A stage failed on one endpoint.
    EndpointError {
        /// The endpoint.
        url: Url,
        /// The stage that failed.
        stage: Capability,
        /// The sanitized message.
        message: String,
    },
    /// A credential was presented to an endpoint. Emitted once per endpoint.
    CredentialPresented {
        /// The endpoint.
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

/// Whether a presented credential was accepted.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CredentialOutcome {
    /// The endpoint accepted the credential.
    Authenticated,
    /// The endpoint rejected the credential.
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

    #[test]
    fn zeroed_stats_are_zero() {
        let s = StageStats::zeroed();
        assert_eq!(s.items_in + s.requests + s.suppressed, 0);
    }
}
