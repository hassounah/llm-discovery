//! Scan outcomes and probe reports, with result ordering, same-machine collapse and the
//! retained-bytes estimate.

use std::collections::{BTreeMap, BTreeSet};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

use serde::{Deserialize, Serialize};
use url::Url;

use crate::event::{ScanSummary, ScanWarning};
use crate::model::{DiscoveredEndpoint, DiscoveredModel, ModelFeature, TlsStatus};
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

// The collapse, endpoint sort and retained-bytes helpers below are consumed by the driver and
// the collectors (plan steps 3.3a and 3.3b); each allow goes when its user lands.

/// Fixed overhead charged per retained model on top of its string lengths.
#[allow(dead_code)]
const RETAINED_OVERHEAD: usize = 256;

/// Sorts models by (host IP, port, model id). IPv4 sorts before IPv6.
pub(crate) fn sort_models(models: &mut [DiscoveredModel]) {
    models.sort_by(|a, b| {
        (
            a.endpoint.host.ip.to_canonical(),
            a.endpoint.port,
            &a.card.id,
        )
            .cmp(&(
                b.endpoint.host.ip.to_canonical(),
                b.endpoint.port,
                &b.card.id,
            ))
    });
}

/// Sorts endpoints by (host IP, port). IPv4 sorts before IPv6.
#[allow(dead_code)]
pub(crate) fn sort_endpoints(endpoints: &mut [DiscoveredEndpoint]) {
    endpoints.sort_by_key(|e| (e.host.ip.to_canonical(), e.port));
}

/// The result of collapsing same-machine endpoints.
#[allow(dead_code)]
#[derive(Debug, Default)]
pub(crate) struct Collapsed {
    /// The endpoints that remain, canonical ones carrying `also_reachable_at`.
    pub(crate) endpoints: Vec<DiscoveredEndpoint>,
    /// `(canonical, alias)` origins, one per dropped endpoint.
    pub(crate) aliases: Vec<(Url, Url)>,
}

/// Preference order for the canonical address: `127.0.0.1`, then `::1`, then the lowest address.
#[allow(dead_code)]
fn canonical_rank(ip: IpAddr) -> (u8, IpAddr) {
    let class = if ip == IpAddr::V4(Ipv4Addr::LOCALHOST) {
        0
    } else if ip == IpAddr::V6(Ipv6Addr::LOCALHOST) {
        1
    } else {
        2
    };
    (class, ip)
}

/// Collapses endpoints that are the same server seen at several of this machine's addresses.
///
/// Only endpoints whose IP is loopback or in `own` take part. A group shares port, provider,
/// version and the sorted set of model ids. Endpoints on other hosts are never collapsed, even when
/// their models are identical.
#[allow(dead_code)]
pub(crate) fn collapse_local(
    endpoints: Vec<DiscoveredEndpoint>,
    models: &[DiscoveredModel],
    own: &BTreeSet<IpAddr>,
) -> Collapsed {
    type GroupKey = (u16, Option<String>, Option<String>, BTreeSet<String>);
    let mut ids: BTreeMap<&Url, BTreeSet<String>> = BTreeMap::new();
    for m in models {
        ids.entry(&m.endpoint.base_url)
            .or_default()
            .insert(m.card.id.clone());
    }
    let is_local = |e: &DiscoveredEndpoint| {
        let ip = e.host.ip.to_canonical();
        ip.is_loopback() || own.contains(&ip)
    };

    let mut groups: BTreeMap<GroupKey, Vec<usize>> = BTreeMap::new();
    for (i, e) in endpoints.iter().enumerate() {
        if !is_local(e) {
            continue;
        }
        let key = (
            e.port,
            e.provider.as_ref().map(|p| p.as_str().to_owned()),
            e.version.clone(),
            ids.get(&e.base_url).cloned().unwrap_or_default(),
        );
        groups.entry(key).or_default().push(i);
    }

    let mut dropped: BTreeSet<usize> = BTreeSet::new();
    let mut reachable: BTreeMap<usize, Vec<(IpAddr, Url)>> = BTreeMap::new();
    let mut aliases = Vec::new();
    for members in groups.into_values().filter(|m| m.len() > 1) {
        let mut ranked: Vec<(usize, (u8, IpAddr))> = members
            .iter()
            .filter_map(|&i| {
                endpoints
                    .get(i)
                    .map(|e| (i, canonical_rank(e.host.ip.to_canonical())))
            })
            .collect();
        ranked.sort_by_key(|&(_, rank)| rank);
        let Some((&(canon, _), rest)) = ranked.split_first() else {
            continue;
        };
        let Some(canon_url) = endpoints.get(canon).map(|e| e.base_url.clone()) else {
            continue;
        };
        for &(i, (_, ip)) in rest {
            if let Some(e) = endpoints.get(i) {
                dropped.insert(i);
                reachable
                    .entry(canon)
                    .or_default()
                    .push((ip, e.base_url.clone()));
                aliases.push((canon_url.clone(), e.base_url.clone()));
            }
        }
    }

    let mut out = Vec::with_capacity(endpoints.len());
    for (i, mut e) in endpoints.into_iter().enumerate() {
        if dropped.contains(&i) {
            continue;
        }
        if let Some(mut others) = reachable.remove(&i) {
            others.sort();
            e.also_reachable_at = others.into_iter().map(|(_, u)| u).collect();
        }
        out.push(e);
    }
    sort_endpoints(&mut out);
    Collapsed {
        endpoints: out,
        aliases,
    }
}

#[allow(dead_code)]
fn opt_len(s: &Option<String>) -> usize {
    s.as_ref().map_or(0, String::len)
}

/// Estimates the bytes a retained model costs, for the per-scan retained-results cap.
///
/// The sum of every string length in the card and its embedded endpoint, plus a fixed 256 bytes
/// for the structs themselves.
#[allow(dead_code)]
pub(crate) fn retained_bytes(model: &DiscoveredModel) -> usize {
    let e = &model.endpoint;
    let c = &model.card;
    let endpoint = e.base_url.as_str().len()
        + e.openai_base_url.as_ref().map_or(0, |u| u.as_str().len())
        + e.host.hostname.as_ref().map_or(0, String::len)
        + e.provider.as_ref().map_or(0, |p| p.as_str().len())
        + opt_len(&e.provider_name)
        + opt_len(&e.version)
        + opt_len(&e.identification.rule)
        + e.identification
            .alternatives
            .iter()
            .map(|p| p.as_str().len())
            .sum::<usize>()
        + match &e.tls {
            TlsStatus::Failed { reason } => reason.len(),
            _ => 0,
        }
        + e.also_reachable_at
            .iter()
            .map(|u| u.as_str().len())
            .sum::<usize>();
    let card = c.id.len()
        + opt_len(&c.display_name)
        + opt_len(&c.quantization)
        + opt_len(&c.parameter_size)
        + opt_len(&c.family)
        + opt_len(&c.format)
        + c.features
            .iter()
            .map(|f| match f {
                ModelFeature::Other(s) => s.len(),
                _ => 0,
            })
            .sum::<usize>();
    endpoint + card + RETAINED_OVERHEAD
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::model::tests::sample_model;
    use crate::provider::ProviderId;

    type Mutator = Box<dyn Fn(&mut DiscoveredModel)>;

    fn model_at(ip: &str, port: u16, id: &str) -> DiscoveredModel {
        let mut m = sample_model();
        let ip: IpAddr = ip.parse().unwrap();
        m.endpoint.host = HostRef::from_ip(ip);
        m.endpoint.port = port;
        let host = match ip {
            IpAddr::V4(v4) => v4.to_string(),
            IpAddr::V6(v6) => format!("[{v6}]"),
        };
        m.endpoint.base_url = Url::parse(&format!("http://{host}:{port}")).unwrap();
        m.endpoint.openai_base_url = None;
        m.card.id = id.to_owned();
        m
    }

    fn own() -> BTreeSet<IpAddr> {
        ["127.0.0.1", "::1", "192.168.1.20"]
            .iter()
            .map(|s| s.parse().unwrap())
            .collect()
    }

    #[test]
    fn models_sort_by_ip_then_port_then_id_with_v4_first() {
        let mut v = vec![
            model_at("::1", 1, "a"),
            model_at("10.0.0.2", 80, "b"),
            model_at("10.0.0.2", 80, "a"),
            model_at("10.0.0.2", 9, "z"),
            model_at("10.0.0.1", 99, "z"),
        ];
        sort_models(&mut v);
        let order: Vec<_> = v
            .iter()
            .map(|m| {
                (
                    m.endpoint.host.ip.to_string(),
                    m.endpoint.port,
                    m.id().to_owned(),
                )
            })
            .collect();
        assert_eq!(
            order,
            [
                ("10.0.0.1".to_owned(), 99, "z".to_owned()),
                ("10.0.0.2".to_owned(), 9, "z".to_owned()),
                ("10.0.0.2".to_owned(), 80, "a".to_owned()),
                ("10.0.0.2".to_owned(), 80, "b".to_owned()),
                ("::1".to_owned(), 1, "a".to_owned()),
            ]
        );
    }

    #[test]
    fn endpoints_sort_by_ip_then_port() {
        let mut v = vec![
            model_at("10.0.0.2", 80, "a").endpoint,
            model_at("10.0.0.2", 8, "a").endpoint,
            model_at("10.0.0.1", 99, "a").endpoint,
        ];
        sort_endpoints(&mut v);
        let order: Vec<_> = v.iter().map(|e| (e.host.ip.to_string(), e.port)).collect();
        assert_eq!(
            order,
            [
                ("10.0.0.1".to_owned(), 99),
                ("10.0.0.2".to_owned(), 8),
                ("10.0.0.2".to_owned(), 80)
            ]
        );
    }

    #[test]
    fn loopback_wins_and_aliases_are_recorded() {
        let models = vec![
            model_at("192.168.1.20", 11434, "m"),
            model_at("::1", 11434, "m"),
            model_at("127.0.0.1", 11434, "m"),
        ];
        let endpoints: Vec<_> = models.iter().map(|m| m.endpoint.clone()).collect();
        let c = collapse_local(endpoints, &models, &own());
        assert_eq!(c.endpoints.len(), 1);
        let kept = &c.endpoints[0];
        assert_eq!(kept.host.ip.to_string(), "127.0.0.1");
        let also: Vec<_> = kept.also_reachable_at.iter().map(Url::as_str).collect();
        // In IpAddr order: IPv4 before IPv6.
        assert_eq!(also, ["http://192.168.1.20:11434/", "http://[::1]:11434/"]);
        assert_eq!(c.aliases.len(), 2);
        assert!(c.aliases.iter().all(|(canon, _)| canon == &kept.base_url));
    }

    #[test]
    fn lowest_lan_ip_is_canonical_without_loopback() {
        let mut own = own();
        own.insert("192.168.1.9".parse().unwrap());
        let models = vec![
            model_at("192.168.1.20", 80, "m"),
            model_at("192.168.1.9", 80, "m"),
        ];
        let endpoints: Vec<_> = models.iter().map(|m| m.endpoint.clone()).collect();
        let c = collapse_local(endpoints, &models, &own);
        assert_eq!(c.endpoints.len(), 1);
        assert_eq!(c.endpoints[0].host.ip.to_string(), "192.168.1.9");
    }

    #[test]
    fn non_local_hosts_with_identical_models_are_never_collapsed() {
        let models = vec![model_at("10.0.0.5", 80, "m"), model_at("10.0.0.6", 80, "m")];
        let endpoints: Vec<_> = models.iter().map(|m| m.endpoint.clone()).collect();
        let c = collapse_local(endpoints, &models, &own());
        assert_eq!(c.endpoints.len(), 2);
        assert!(c.aliases.is_empty());
        assert!(c.endpoints.iter().all(|e| e.also_reachable_at.is_empty()));
    }

    #[test]
    fn local_endpoints_that_differ_are_kept_apart() {
        let base = vec![
            model_at("127.0.0.1", 80, "m"),
            model_at("192.168.1.20", 80, "m"),
        ];
        let differs: [Mutator; 4] = [
            Box::new(|m| m.card.id = "other".into()),
            Box::new(|m| m.endpoint.version = Some("9".into())),
            Box::new(|m| m.endpoint.provider = Some(ProviderId::LOCALAI)),
            Box::new(|m| {
                m.endpoint.port = 81;
                m.endpoint.base_url = Url::parse("http://192.168.1.20:81").unwrap();
            }),
        ];
        for mutate in &differs {
            let mut models = base.clone();
            mutate(&mut models[1]);
            let endpoints: Vec<_> = models.iter().map(|m| m.endpoint.clone()).collect();
            let c = collapse_local(endpoints, &models, &own());
            assert_eq!(c.endpoints.len(), 2);
            assert!(c.aliases.is_empty());
        }
    }

    #[test]
    fn model_sets_compare_as_sets_not_counts() {
        let models = vec![
            model_at("127.0.0.1", 80, "a"),
            model_at("127.0.0.1", 80, "b"),
            model_at("192.168.1.20", 80, "b"),
            model_at("192.168.1.20", 80, "a"),
        ];
        let mut endpoints: Vec<_> = models.iter().map(|m| m.endpoint.clone()).collect();
        endpoints.dedup_by(|x, y| x.base_url == y.base_url);
        let c = collapse_local(endpoints, &models, &own());
        assert_eq!(c.endpoints.len(), 1);
    }

    #[test]
    fn retained_estimate_counts_every_string_and_is_monotonic() {
        let base = sample_model();
        let floor = retained_bytes(&base);
        let grow: Vec<Mutator> = vec![
            Box::new(|m| m.card.id.push_str("xxxx")),
            Box::new(|m| m.card.display_name = Some("xxxx".into())),
            Box::new(|m| m.card.quantization.as_mut().unwrap().push_str("xxxx")),
            Box::new(|m| m.card.parameter_size.as_mut().unwrap().push_str("xxxx")),
            Box::new(|m| m.card.family.as_mut().unwrap().push_str("xxxx")),
            Box::new(|m| m.card.format.as_mut().unwrap().push_str("xxxx")),
            Box::new(|m| {
                m.card.features.insert(ModelFeature::Other("xxxx".into()));
            }),
            Box::new(|m| m.endpoint.provider_name.as_mut().unwrap().push_str("xxxx")),
            Box::new(|m| m.endpoint.version.as_mut().unwrap().push_str("xxxx")),
            Box::new(|m| m.endpoint.host.hostname = Some("xxxx".into())),
            Box::new(|m| {
                m.endpoint
                    .identification
                    .rule
                    .as_mut()
                    .unwrap()
                    .push_str("xxxx")
            }),
            Box::new(|m| {
                m.endpoint
                    .identification
                    .alternatives
                    .push(ProviderId::LOCALAI)
            }),
            Box::new(|m| {
                m.endpoint.tls = TlsStatus::Failed {
                    reason: "xxxx".into(),
                }
            }),
            Box::new(|m| {
                m.endpoint
                    .also_reachable_at
                    .push(Url::parse("http://127.0.0.1:1").unwrap());
            }),
            Box::new(|m| {
                m.endpoint.openai_base_url =
                    Some(Url::parse("http://192.168.1.20:11434/v1/xxxx").unwrap())
            }),
        ];
        for (i, f) in grow.iter().enumerate() {
            let mut m = base.clone();
            f(&mut m);
            assert!(retained_bytes(&m) > floor, "field {i} is not counted");
        }
        assert!(floor >= RETAINED_OVERHEAD + base.card.id.len());
    }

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
