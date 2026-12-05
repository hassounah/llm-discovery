//! Scan outcomes and probe reports.
//!
//! Collection, sorting and same-machine collapse land in plan step 1.5.

use serde::{Deserialize, Serialize};

use crate::event::{ScanSummary, ScanWarning};
use crate::model::{DiscoveredEndpoint, DiscoveredModel};
use crate::target::HostRef;

/// A TCP port that accepted a connection.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OpenPort {
    /// The host.
    pub host: HostRef,
    /// The port.
    pub port: u16,
    /// The connect round-trip time in milliseconds.
    pub rtt_ms: u32,
}

/// Everything a scan found, with full fidelity.
///
/// Produced by `ScanStream::collect_all`. `scan()` returns only the models.
#[non_exhaustive]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScanOutcome {
    /// The same models `scan()` returns: deduplicated, collapsed and sorted.
    #[serde(default)]
    pub models: Vec<DiscoveredModel>,
    /// Every endpoint, including those with no models (auth-required, TLS-failed, port guesses).
    #[serde(default)]
    pub endpoints: Vec<DiscoveredEndpoint>,
    /// Every open port found.
    #[serde(default)]
    pub open_ports: Vec<OpenPort>,
    /// Every host found alive.
    #[serde(default)]
    pub alive_hosts: Vec<HostRef>,
    /// The warnings raised.
    #[serde(default)]
    pub warnings: Vec<ScanWarning>,
    /// The final summary.
    pub summary: ScanSummary,
}

/// The result of probing one endpoint.
#[non_exhaustive]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProbeReport {
    /// The endpoint that answered.
    pub endpoint: DiscoveredEndpoint,
    /// Its models.
    #[serde(default)]
    pub models: Vec<DiscoveredModel>,
    /// Warnings raised, for example that a URL path was stripped.
    #[serde(default)]
    pub warnings: Vec<ScanWarning>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn open_port_round_trips() {
        let p = OpenPort {
            host: HostRef::from_ip("127.0.0.1".parse().unwrap()),
            port: 11434,
            rtt_ms: 2,
        };
        let back: OpenPort = serde_json::from_str(&serde_json::to_string(&p).unwrap()).unwrap();
        assert_eq!(back, p);
    }

    #[test]
    fn outcome_requires_a_summary_but_collections_may_be_absent() {
        assert!(serde_json::from_str::<ScanOutcome>("{}").is_err());
        let summary = serde_json::json!({
            "scan_id": "s", "duration_ms": 1, "hosts": 1, "ports_probed": 0, "ports_open": 0,
            "endpoints": 0, "endpoints_auth_required": 0, "endpoints_tls_failed": 0,
            "models": 0, "warnings": 0, "cancelled": false, "deadline_exceeded": false,
            "permits": {"connect": 1, "http": 1}
        });
        let outcome: ScanOutcome =
            serde_json::from_value(serde_json::json!({ "summary": summary })).unwrap();
        assert!(outcome.models.is_empty());
        assert!(outcome.summary.hosts_alive.is_none());
    }
}
