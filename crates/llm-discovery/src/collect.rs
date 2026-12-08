//! Folds a scan's events into the models, endpoints, open ports and warnings the collectors
//! (`collect_models`, `collect_all`) return.

use std::collections::{BTreeMap, BTreeSet};
use std::net::IpAddr;

use url::Url;

use crate::error::ScanError;
use crate::event::{ScanEvent, ScanSummary, ScanWarning};
use crate::model::{DiscoveredEndpoint, DiscoveredModel};
use crate::outcome::{OpenPort, ScanOutcome, sort_endpoints, sort_models};
use crate::scanner::ModelAccumulator;
use crate::target::HostRef;

/// Accumulates events, then turns them into the final result.
#[derive(Debug, Default)]
pub(crate) struct Collector {
    models: ModelAccumulator,
    endpoints: BTreeMap<Url, DiscoveredEndpoint>,
    /// `canonical -> aliases` as reported by `EndpointAliased`, with chains already folded.
    reachable: BTreeMap<Url, BTreeSet<Url>>,
    aliases: BTreeSet<Url>,
    open_ports: BTreeMap<(IpAddr, u16), OpenPort>,
    alive: BTreeMap<IpAddr, HostRef>,
    warnings: Vec<ScanWarning>,
    summary: Option<ScanSummary>,
}

impl Collector {
    /// Applies one event.
    pub(crate) fn push(&mut self, event: &ScanEvent) {
        self.models.push(event);
        match event {
            ScanEvent::ProviderIdentified { endpoint } => {
                self.endpoints
                    .entry(endpoint.base_url.clone())
                    .or_insert_with(|| endpoint.clone());
            }
            ScanEvent::EndpointAliased { canonical, alias } => {
                self.aliases.insert(alias.clone());
                let mut folded = self.reachable.remove(alias).unwrap_or_default();
                folded.insert(alias.clone());
                self.reachable
                    .entry(canonical.clone())
                    .or_default()
                    .extend(folded);
            }
            ScanEvent::PortOpen { open } => {
                self.open_ports
                    .entry((open.host.ip, open.port))
                    .or_insert_with(|| open.clone());
            }
            ScanEvent::HostAlive { host, .. } => {
                self.alive.entry(host.ip).or_insert_with(|| host.clone());
            }
            ScanEvent::Warning(w) => self.warnings.push(w.clone()),
            ScanEvent::Finished(summary) => self.summary = Some(summary.clone()),
            _ => {}
        }
    }

    /// The models so far, with the aliases folded into their canonical endpoint.
    fn models(&self) -> Vec<DiscoveredModel> {
        let mut out = self.models.models();
        for model in &mut out {
            if let Some(others) = self.reachable.get(model.base_url()) {
                model.endpoint.also_reachable_at = ordered(others);
            }
        }
        sort_models(&mut out);
        out
    }

    fn endpoints(&self) -> Vec<DiscoveredEndpoint> {
        let mut out: Vec<DiscoveredEndpoint> = self
            .endpoints
            .iter()
            .filter(|(url, _)| !self.aliases.contains(*url))
            .map(|(url, endpoint)| {
                let mut endpoint = endpoint.clone();
                if let Some(others) = self.reachable.get(url) {
                    endpoint.also_reachable_at = ordered(others);
                }
                endpoint
            })
            .collect();
        sort_endpoints(&mut out);
        out
    }

    /// Ends the collection.
    ///
    /// `typed` is the scan's own error when it failed before `Started`: it wins over everything, so a
    /// failed scan never looks like an empty one. A cancelled or timed-out scan returns the models
    /// and warnings gathered so far inside the error.
    pub(crate) fn finish(mut self, typed: Option<ScanError>) -> Result<ScanOutcome, ScanError> {
        if let Some(error) = typed {
            return Err(error);
        }
        let Some(summary) = self.summary.take() else {
            return Err(ScanError::Cancelled {
                models: self.models(),
                warnings: self.warnings,
            });
        };
        let models = self.models();
        if summary.cancelled || summary.deadline_exceeded {
            let (models, warnings) = (models, self.warnings);
            return Err(if summary.deadline_exceeded {
                ScanError::DeadlineExceeded { models, warnings }
            } else {
                ScanError::Cancelled { models, warnings }
            });
        }
        if models.is_empty() && summary.endpoints_auth_required + summary.endpoints_tls_failed > 0 {
            let warning = ScanWarning::NoModelsButEndpoints {
                auth_required: summary.endpoints_auth_required,
                tls_failed: summary.endpoints_tls_failed,
            };
            tracing::warn!(
                auth_required = summary.endpoints_auth_required,
                tls_failed = summary.endpoints_tls_failed,
                "the scan found endpoints but no models"
            );
            self.warnings.push(warning);
        }
        let endpoints = self.endpoints();
        Ok(ScanOutcome {
            models,
            endpoints,
            open_ports: self.open_ports.into_values().collect(),
            alive_hosts: self.alive.into_values().collect(),
            warnings: self.warnings,
            summary,
        })
    }
}

/// The aliases of one endpoint, in (address, URL) order like the endpoint lists themselves.
fn ordered(urls: &BTreeSet<Url>) -> Vec<Url> {
    let mut out: Vec<Url> = urls.iter().cloned().collect();
    out.sort_by_key(|u| {
        let ip = match u.host() {
            Some(url::Host::Ipv4(ip)) => Some(IpAddr::V4(ip)),
            Some(url::Host::Ipv6(ip)) => Some(IpAddr::V6(ip)),
            _ => None,
        };
        (ip, u.clone())
    });
    out
}
