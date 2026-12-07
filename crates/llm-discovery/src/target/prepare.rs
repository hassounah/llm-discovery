//! From a target list to the hosts of one scan.
//!
//! [`literal_plan`] is the DNS-free part. [`Targets::preview`](super::Targets::preview) and
//! [`prepare`] both use it, so a preview cannot disagree with the scan about literal addresses.

use std::collections::BTreeSet;
use std::net::IpAddr;

use ipnet::IpNet;

use super::expand::{AddrSet, HostPlan, nets_addrs, target_addrs};
use super::local::{self, IfaceAddr};
use super::resolve::{Resolve, resolve_all};
use super::scope::{self, guard};
use super::{Target, Targets, TargetsPreview};
use crate::error::{NoHostsReason, ScanError};
use crate::event::ScanWarning;
use crate::options::ScanOptions;

fn count_u64(n: u128) -> u64 {
    u64::try_from(n).unwrap_or(u64::MAX)
}

/// The literal (no DNS) part of a target list, after the scope guard.
#[derive(Debug, Clone, Default)]
pub(crate) struct Literal {
    /// Deduplicated in-scope addresses.
    pub(crate) in_scope: AddrSet,
    /// How many literal addresses the guard dropped, deduplicated.
    pub(crate) dropped: u128,
    /// The lowest dropped address.
    pub(crate) example: Option<IpAddr>,
    /// Local networks after clamping. Empty unless `Target::local()` is in the list.
    pub(crate) local_ranges: Vec<IpNet>,
    /// This machine's own addresses.
    pub(crate) own: BTreeSet<IpAddr>,
    /// Distinct lowercase host names, in first-seen order.
    pub(crate) hostnames: Vec<String>,
    /// Warnings about the literal part.
    pub(crate) warnings: Vec<ScanWarning>,
    /// Whether the list contains `Target::local()`.
    pub(crate) wants_local: bool,
}

/// Plans the literal part of `targets`.
///
/// `ifaces` is the interface listing (or why it failed). It is only consulted for `Target::local()`
/// and for the own-address set.
pub(crate) fn literal_plan(
    targets: &Targets,
    allow_public: bool,
    ifaces: &Result<Vec<IfaceAddr>, String>,
) -> Literal {
    let allowed = scope::allowed(allow_public);
    let wants_local = targets.iter().any(|t| matches!(t, Target::LocalSubnets));
    let local_plan = match ifaces {
        Ok(list) => local::plan(list),
        Err(_) => local::loopback_only(),
    };
    let mut out = Literal {
        own: local_plan.own.clone(),
        wants_local,
        ..Literal::default()
    };
    if wants_local {
        out.warnings.extend(local_plan.warnings.iter().cloned());
        if let Err(reason) = ifaces {
            out.warnings.push(ScanWarning::LocalSubnetsUnavailable {
                reason: reason.clone(),
            });
        }
        out.local_ranges.clone_from(&local_plan.nets);
    }

    let mut raw = AddrSet::default();
    let mut local_done = false;
    for t in targets.iter() {
        let set = match t {
            Target::Hostname(h) => {
                let h = h.to_ascii_lowercase();
                if !out.hostnames.contains(&h) {
                    out.hostnames.push(h);
                }
                continue;
            }
            Target::LocalSubnets => {
                if std::mem::replace(&mut local_done, true) {
                    continue;
                }
                nets_addrs(&local_plan.nets)
            }
            other => match target_addrs(other) {
                Some(s) => s,
                None => continue,
            },
        };
        let g = guard(&set, &allowed);
        if g.dropped > 0 {
            out.warnings.push(ScanWarning::OutOfScope {
                target: t.to_string(),
                count: count_u64(g.dropped),
            });
        }
        raw = raw.union(&set);
    }
    out.in_scope = raw.intersect(&allowed);
    let rest = raw.subtract(&out.in_scope);
    out.dropped = rest.len();
    out.example = rest.first_addr();
    out
}

/// What a scan of `targets` would cover, without DNS or network traffic.
pub(crate) fn preview(targets: &Targets, options: &ScanOptions) -> TargetsPreview {
    let ifaces = if targets.iter().any(|t| matches!(t, Target::LocalSubnets)) {
        local::list_interfaces()
    } else {
        Ok(Vec::new())
    };
    preview_with(targets, options, &ifaces)
}

pub(crate) fn preview_with(
    targets: &Targets,
    options: &ScanOptions,
    ifaces: &Result<Vec<IfaceAddr>, String>,
) -> TargetsPreview {
    let lit = literal_plan(targets, options.allow_public_targets(), ifaces);
    let literal_hosts = lit.in_scope.len();
    TargetsPreview {
        literal_hosts,
        unresolved_hostnames: lit.hostnames,
        local_ranges: lit.local_ranges,
        out_of_scope: lit.dropped,
        exceeds_max_hosts: literal_hosts > u128::from(options.max_hosts()),
    }
}

/// Resolves, scope-guards, deduplicates and caps the hosts of one scan.
///
/// # Errors
///
/// `NoHosts` for an empty list, failed lookups or no local interface; `OutOfScope` when every
/// address was dropped by the guard; `TooManyHosts` when the deduplicated count exceeds `max_hosts`.
pub(crate) async fn prepare<R: Resolve>(
    targets: &Targets,
    options: &ScanOptions,
    resolver: &R,
) -> Result<HostPlan, ScanError> {
    let ifaces = if targets.is_empty() {
        Ok(Vec::new())
    } else {
        local::list_interfaces()
    };
    prepare_with(targets, options, resolver, &ifaces).await
}

pub(crate) async fn prepare_with<R: Resolve>(
    targets: &Targets,
    options: &ScanOptions,
    resolver: &R,
    ifaces: &Result<Vec<IfaceAddr>, String>,
) -> Result<HostPlan, ScanError> {
    if targets.is_empty() {
        return Err(ScanError::NoHosts {
            reason: NoHostsReason::EmptyTargets,
        });
    }
    let max = options.max_hosts();
    let allowed = scope::allowed(options.allow_public_targets());
    let lit = literal_plan(targets, options.allow_public_targets(), ifaces);
    // Fail before any DNS when the literal part alone is too large.
    if lit.in_scope.len() > u128::from(max) {
        return Err(ScanError::TooManyHosts {
            requested: lit.in_scope.len(),
            max,
        });
    }

    let mut plan = HostPlan {
        set: lit.in_scope.clone(),
        own_addrs: lit.own.clone(),
        warnings: lit.warnings.clone(),
        ..HostPlan::default()
    };
    let mut dropped = lit.dropped;
    let mut example = lit.example;
    let mut failed: Vec<String> = Vec::new();

    for r in resolve_all(resolver, &lit.hostnames).await {
        match r.result {
            Err(reason) => {
                plan.warnings.push(ScanWarning::DnsFailed {
                    name: r.name.clone(),
                    reason,
                });
                failed.push(r.name);
            }
            Ok(ips) => {
                let all = ips.iter().fold(AddrSet::default(), |acc, ip| {
                    acc.union(&AddrSet::from_ip(*ip))
                });
                let g = guard(&all, &allowed);
                if g.dropped > 0 {
                    plan.warnings.push(ScanWarning::OutOfScope {
                        target: r.name.clone(),
                        count: count_u64(g.dropped),
                    });
                    dropped = dropped.saturating_add(g.dropped);
                    example = example.or(g.example);
                }
                let kept: Vec<IpAddr> = ips
                    .into_iter()
                    .filter(|ip| g.in_scope.contains(*ip))
                    .collect();
                if kept.is_empty() {
                    continue;
                }
                for ip in &kept {
                    plan.hostnames.entry(*ip).or_insert_with(|| r.name.clone());
                }
                plan.set = plan.set.union(&g.in_scope);
                plan.pins.insert(r.name, kept);
            }
        }
    }

    let total = plan.set.len();
    if total > u128::from(max) {
        return Err(ScanError::TooManyHosts {
            requested: total,
            max,
        });
    }
    if total == 0 {
        return Err(empty_error(&lit, dropped, example, &failed));
    }
    Ok(plan)
}

fn empty_error(
    lit: &Literal,
    dropped: u128,
    example: Option<IpAddr>,
    failed: &[String],
) -> ScanError {
    if dropped > 0 {
        let example = example.map_or_else(|| "an address".to_owned(), |ip| ip.to_string());
        return ScanError::OutOfScope { example };
    }
    if !failed.is_empty() {
        return ScanError::NoHosts {
            reason: NoHostsReason::AllDnsFailed {
                names: failed.to_vec(),
            },
        };
    }
    if lit.wants_local {
        return ScanError::NoHosts {
            reason: NoHostsReason::NoLocalInterfaces,
        };
    }
    ScanError::NoHosts {
        reason: NoHostsReason::EmptyTargets,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;
    use crate::options::{HostOrder, ScanOptions};
    use crate::target::local::IfaceAddr;
    use crate::target::resolve::fake::FakeResolver;

    fn targets(s: &str) -> Targets {
        Targets::parse(s).unwrap()
    }

    fn opts(public: bool, max: u32) -> ScanOptions {
        ScanOptions::builder()
            .allow_public_targets(public)
            .max_hosts(max)
            .build()
            .unwrap()
    }

    fn no_ifaces() -> Result<Vec<IfaceAddr>, String> {
        Ok(Vec::new())
    }

    fn iface(name: &str, ip: &str, prefix: u8) -> IfaceAddr {
        IfaceAddr {
            name: name.into(),
            ip: ip.parse().unwrap(),
            prefix,
            up: true,
            loopback: false,
        }
    }

    async fn run(
        t: &str,
        o: &ScanOptions,
        r: &FakeResolver,
        ifaces: &Result<Vec<IfaceAddr>, String>,
    ) -> Result<HostPlan, ScanError> {
        prepare_with(&targets(t), o, r, ifaces).await
    }

    #[tokio::test]
    async fn empty_target_list_is_no_hosts() {
        let r = FakeResolver::default();
        let e = run("", &opts(false, 4096), &r, &no_ifaces())
            .await
            .unwrap_err();
        assert!(matches!(
            e,
            ScanError::NoHosts {
                reason: NoHostsReason::EmptyTargets
            }
        ));
    }

    #[tokio::test]
    async fn literals_are_deduplicated_and_overlaps_counted_once() {
        let r = FakeResolver::default();
        let plan = run(
            "192.168.1.0/24, 192.168.1.5, 192.168.1.250-192.168.2.4, 192.168.1.0/25",
            &opts(false, 4096),
            &r,
            &no_ifaces(),
        )
        .await
        .unwrap();
        // /24 gives .1-.254; the range adds .255 and 192.168.2.0-4 (5 more); so 254 + 1 + 5.
        assert_eq!(plan.unique(), 254 + 1 + 5);
        assert!(r.calls().is_empty(), "no names, no lookups");
    }

    #[tokio::test]
    async fn out_of_scope_targets_warn_and_the_rest_still_scans() {
        let r = FakeResolver::default();
        let plan = run(
            "10.0.0.0/30, 8.8.8.0/30",
            &opts(false, 4096),
            &r,
            &no_ifaces(),
        )
        .await
        .unwrap();
        assert_eq!(plan.unique(), 2);
        assert!(plan.warnings.iter().any(|w| matches!(
            w,
            ScanWarning::OutOfScope { target, count: 2 } if target == "8.8.8.0/30"
        )));
        let with_public = run(
            "10.0.0.0/30, 8.8.8.0/30",
            &opts(true, 4096),
            &r,
            &no_ifaces(),
        )
        .await
        .unwrap();
        assert_eq!(with_public.unique(), 4);
    }

    #[tokio::test]
    async fn all_out_of_scope_is_an_error_with_an_example() {
        let r = FakeResolver::default();
        let e = run("8.8.8.8", &opts(false, 4096), &r, &no_ifaces())
            .await
            .unwrap_err();
        assert!(
            matches!(&e, ScanError::OutOfScope { example } if example == "8.8.8.8"),
            "{e}"
        );
        // Metadata addresses stay out of scope even with allow_public_targets.
        let e = run("169.254.169.254", &opts(true, 4096), &r, &no_ifaces())
            .await
            .unwrap_err();
        assert!(matches!(e, ScanError::OutOfScope { .. }));
    }

    #[tokio::test]
    async fn too_many_hosts_is_checked_on_the_deduplicated_count_before_dns() {
        let r = FakeResolver::with(&[("gpu1", Ok(vec!["10.0.0.1"]))]);
        let e = run("10.0.0.0/24, gpu1", &opts(false, 100), &r, &no_ifaces())
            .await
            .unwrap_err();
        assert!(
            matches!(
                e,
                ScanError::TooManyHosts {
                    requested: 254,
                    max: 100
                }
            ),
            "{e}"
        );
        assert!(
            r.calls().is_empty(),
            "the literal cap must fail before any lookup"
        );
        // The same count with overlap is fine.
        let ok = run(
            "10.0.0.0/24, 10.0.0.0/24",
            &opts(false, 254),
            &r,
            &no_ifaces(),
        )
        .await;
        assert!(ok.is_ok());
        // The whole IPv6 space cannot overflow the count.
        let e = run("::/0", &opts(true, 4096), &r, &no_ifaces())
            .await
            .unwrap_err();
        assert!(matches!(e, ScanError::TooManyHosts { .. }));
    }

    #[tokio::test]
    async fn resolved_names_count_toward_the_cap() {
        let r = FakeResolver::with(&[("gpu1", Ok(vec!["10.9.0.1", "10.9.0.2"]))]);
        let e = run("10.0.0.0/30, gpu1", &opts(false, 3), &r, &no_ifaces())
            .await
            .unwrap_err();
        assert!(
            matches!(
                e,
                ScanError::TooManyHosts {
                    requested: 4,
                    max: 3
                }
            ),
            "{e}"
        );
    }

    #[tokio::test]
    async fn two_names_for_one_address_keep_the_first_name_only() {
        // PR #18 review M6: this is the documented "first name wins" rule on `HostMatcher::Host`.
        // Both names are pinned, but the endpoint at the shared address carries the first one.
        let r = FakeResolver::with(&[
            ("a.lan", Ok(vec!["10.0.0.5"])),
            ("b.lan", Ok(vec!["10.0.0.5"])),
        ]);
        let plan = run("a.lan, b.lan", &opts(false, 4096), &r, &no_ifaces())
            .await
            .unwrap();
        let ip = "10.0.0.5".parse::<IpAddr>().unwrap();
        assert_eq!(plan.hostnames[&ip], "a.lan");
        assert_eq!(
            plan.pins["b.lan"],
            vec![ip],
            "the second name is still pinned"
        );
        assert_eq!(plan.unique(), 1);
    }

    #[tokio::test]
    async fn names_are_resolved_once_pinned_and_guarded() {
        let r = FakeResolver::with(&[
            ("gpu1", Ok(vec!["10.0.0.7", "8.8.8.8", "::ffff:10.0.0.8"])),
            ("gpu2", Err("no such host")),
        ]);
        let plan = run(
            "gpu1, GPU1, gpu2, 10.0.0.7",
            &opts(false, 4096),
            &r,
            &no_ifaces(),
        )
        .await
        .unwrap();
        assert_eq!(
            r.calls().len(),
            2,
            "each distinct name once: {:?}",
            r.calls()
        );
        assert_eq!(
            plan.pins["gpu1"],
            vec![
                "10.0.0.7".parse::<IpAddr>().unwrap(),
                "10.0.0.8".parse::<IpAddr>().unwrap()
            ],
            "only in-scope, canonical addresses are pinned"
        );
        assert!(!plan.pins.contains_key("gpu2"));
        assert_eq!(
            plan.unique(),
            2,
            "10.0.0.7 is shared by the literal and the name"
        );
        assert_eq!(
            plan.hostnames[&"10.0.0.7".parse::<IpAddr>().unwrap()],
            "gpu1"
        );
        assert!(plan.warnings.iter().any(|w| matches!(
            w,
            ScanWarning::DnsFailed { name, .. } if name == "gpu2"
        )));
        assert!(plan.warnings.iter().any(|w| matches!(
            w,
            ScanWarning::OutOfScope { target, count: 1 } if target == "gpu1"
        )));
    }

    /// An oracle that shares no code with the interval arithmetic: it enumerates addresses one by
    /// one and classifies them with std.
    fn naive_in_scope(ip: std::net::Ipv4Addr, public: bool) -> bool {
        let o = ip.octets();
        if ip.is_unspecified() || ip.is_multicast() || ip.is_broadcast() || o[0] == 0 {
            return false;
        }
        if o == [169, 254, 169, 254] || o == [169, 254, 170, 2] || o == [169, 254, 170, 23] {
            return false;
        }
        public
            || ip.is_loopback()
            || ip.is_private()
            || ip.is_link_local()
            || (o[0] == 100 && (64..128).contains(&o[1]))
    }

    #[test]
    fn preview_matches_a_naive_enumeration_on_random_targets() {
        use std::net::Ipv4Addr;

        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut rnd = move |m: u32| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            u32::try_from(state % u64::from(m)).unwrap()
        };
        // Bases chosen to straddle class boundaries.
        let bases = [
            [10, 0, 0, 0],
            [127, 0, 0, 0],
            [100, 63, 255, 0],
            [100, 127, 255, 0],
            [172, 15, 255, 0],
            [172, 31, 255, 0],
            [169, 254, 169, 200],
            [169, 254, 170, 0],
            [192, 167, 255, 128],
            [8, 8, 8, 0],
            [223, 255, 255, 200],
            [0, 0, 0, 200],
        ];
        for round in 0..300 {
            let mut list: Vec<String> = Vec::new();
            let mut naive: BTreeSet<Ipv4Addr> = BTreeSet::new();
            let mut raw: BTreeSet<Ipv4Addr> = BTreeSet::new();
            for _ in 0..=rnd(3) {
                let b = bases[rnd(u32::try_from(bases.len()).unwrap()) as usize];
                let base = u32::from(Ipv4Addr::from(b));
                let lo = base + rnd(60);
                let hi = lo + rnd(300);
                let (lo_ip, hi_ip) = (Ipv4Addr::from(lo), Ipv4Addr::from(hi));
                match rnd(3) {
                    0 => {
                        list.push(format!("{lo_ip}-{hi_ip}"));
                        for v in lo..=hi {
                            raw.insert(Ipv4Addr::from(v));
                        }
                    }
                    1 => {
                        list.push(lo_ip.to_string());
                        raw.insert(lo_ip);
                    }
                    _ => {
                        let len = 22 + rnd(10) as u8;
                        let net: ipnet::Ipv4Net = format!("{lo_ip}/{len}").parse().unwrap();
                        list.push(net.to_string());
                        let net = net.trunc();
                        for v in u32::from(net.network())..=u32::from(net.broadcast()) {
                            let ip = Ipv4Addr::from(v);
                            if len >= 31 || (ip != net.network() && ip != net.broadcast()) {
                                raw.insert(ip);
                            }
                        }
                    }
                }
            }
            for public in [false, true] {
                naive.clear();
                naive.extend(raw.iter().copied().filter(|ip| naive_in_scope(*ip, public)));
                let t = targets(&list.join(", "));
                let p = preview_with(&t, &opts(public, u32::MAX), &no_ifaces());
                assert_eq!(
                    p.literal_hosts,
                    naive.len() as u128,
                    "round {round} public={public} targets={list:?}"
                );
                assert_eq!(
                    p.out_of_scope,
                    (raw.len() - naive.len()) as u128,
                    "round {round} public={public} targets={list:?}"
                );
                let lit = literal_plan(&t, public, &no_ifaces());
                let plan = HostPlan {
                    set: lit.in_scope,
                    ..HostPlan::default()
                };
                for order in [HostOrder::Sequential, HostOrder::Shuffled] {
                    let got: BTreeSet<IpAddr> = plan.hosts(order).map(|h| h.ip).collect();
                    let want: BTreeSet<IpAddr> = naive.iter().copied().map(IpAddr::V4).collect();
                    assert_eq!(got, want, "round {round} {order:?} targets={list:?}");
                }
            }
        }
    }

    #[tokio::test]
    async fn sec_h5_boundaries_and_metadata_cases() {
        let r = FakeResolver::with(&[
            ("meta", Ok(vec!["169.254.169.254"])),
            (
                "mapped",
                Ok(vec!["::ffff:169.254.169.254", "::ffff:10.0.0.1"]),
            ),
            (
                "mixed",
                Ok(vec!["10.0.0.4", "93.184.216.34", "fd00:ec2::254"]),
            ),
        ]);
        let o = opts(true, 4096);
        // A name that resolves to the metadata address has nothing left to scan.
        let e = run("meta", &o, &r, &no_ifaces()).await.unwrap_err();
        assert!(matches!(e, ScanError::OutOfScope { .. }), "{e}");
        // Canonicalisation: the mapped metadata address is dropped, the mapped private one kept.
        let plan = run("mapped", &o, &r, &no_ifaces()).await.unwrap();
        assert_eq!(
            plan.pins["mapped"],
            vec!["10.0.0.1".parse::<IpAddr>().unwrap()]
        );
        // Mixed answers pin only what the guard allows, with exactly one OutOfScope warning.
        let private_only = opts(false, 4096);
        let plan = run("mixed", &private_only, &r, &no_ifaces()).await.unwrap();
        assert_eq!(
            plan.pins["mixed"],
            vec!["10.0.0.4".parse::<IpAddr>().unwrap()]
        );
        let warned: Vec<_> = plan
            .warnings
            .iter()
            .filter(|w| matches!(w, ScanWarning::OutOfScope { .. }))
            .collect();
        assert_eq!(warned.len(), 1, "{warned:?}");
        assert!(matches!(
            warned[0],
            ScanWarning::OutOfScope { count: 2, .. }
        ));
        // With allow_public the public answer stays and only the metadata address is dropped.
        let plan = run("mixed", &o, &r, &no_ifaces()).await.unwrap();
        assert_eq!(plan.pins["mixed"].len(), 2);

        // A range that starts public and ends private keeps only the private part: 6 hosts.
        let plan = run(
            "192.167.255.250-192.168.0.5",
            &private_only,
            &r,
            &no_ifaces(),
        )
        .await
        .unwrap();
        assert_eq!(plan.unique(), 6);
        // The metadata address is carved out of a link-local /24 even with allow_public.
        let plan = run("169.254.169.0/24", &o, &r, &no_ifaces()).await.unwrap();
        assert_eq!(plan.unique(), 253);
        assert!(!plan.set.contains("169.254.169.254".parse().unwrap()));
        assert!(plan.set.contains("169.254.169.253".parse().unwrap()));
        // CGNAT is in scope, including the Alibaba metadata-adjacent address (D6).
        let plan = run("100.100.100.200", &private_only, &r, &no_ifaces())
            .await
            .unwrap();
        assert_eq!(plan.unique(), 1);
        // Unspecified, multicast and broadcast are rejected even with allow_public.
        for bad in ["0.0.0.0", "224.0.0.1", "255.255.255.255", "::", "ff02::1"] {
            let e = run(bad, &o, &r, &no_ifaces()).await.unwrap_err();
            assert!(matches!(e, ScanError::OutOfScope { .. }), "{bad}: {e}");
        }
    }

    #[tokio::test]
    async fn overlapping_list_counts_254_and_the_cap_uses_the_deduplicated_count() {
        let r = FakeResolver::default();
        let plan = run(
            "192.168.1.0/24 192.168.1.5",
            &opts(false, 254),
            &r,
            &no_ifaces(),
        )
        .await
        .unwrap();
        assert_eq!(plan.unique(), 254);
        let e = run(
            "192.168.1.0/24 192.168.1.5",
            &opts(false, 253),
            &r,
            &no_ifaces(),
        )
        .await
        .unwrap_err();
        assert!(matches!(
            e,
            ScanError::TooManyHosts {
                requested: 254,
                max: 253
            }
        ));
    }

    #[tokio::test]
    async fn every_name_failing_is_all_dns_failed() {
        let r = FakeResolver::default();
        let e = run("gpu1, gpu2", &opts(false, 4096), &r, &no_ifaces())
            .await
            .unwrap_err();
        match e {
            ScanError::NoHosts {
                reason: NoHostsReason::AllDnsFailed { names },
            } => assert_eq!(names, ["gpu1", "gpu2"]),
            other => panic!("unexpected {other}"),
        }
    }

    #[tokio::test]
    async fn a_name_that_only_resolves_out_of_scope_is_out_of_scope() {
        let r = FakeResolver::with(&[("pub", Ok(vec!["1.1.1.1"]))]);
        let e = run("pub", &opts(false, 4096), &r, &no_ifaces())
            .await
            .unwrap_err();
        assert!(
            matches!(&e, ScanError::OutOfScope { example } if example == "1.1.1.1"),
            "{e}"
        );
    }

    #[tokio::test]
    async fn local_expands_interfaces_with_clamp_warnings_and_own_addresses() {
        let r = FakeResolver::default();
        let ifaces = Ok(vec![
            iface("eth0", "10.1.2.3", 16),
            iface("eth1", "192.168.5.5", 24),
        ]);
        let plan = run("@local", &opts(false, 4096), &r, &ifaces)
            .await
            .unwrap();
        // 127.0.0.1, ::1, 254 + 254.
        assert_eq!(plan.unique(), 1 + 1 + 254 + 254);
        assert!(plan.own_addrs.contains(&"10.1.2.3".parse().unwrap()));
        assert!(plan
            .warnings
            .iter()
            .any(|w| matches!(w, ScanWarning::LocalSubnetClamped { interface, .. } if interface == "eth0")));
        // Own addresses and loopback lead a shuffled run.
        let first: Vec<IpAddr> = plan
            .hosts_with_seed(HostOrder::Shuffled, 1)
            .take(4)
            .map(|h| h.ip)
            .collect();
        assert_eq!(first[0], "127.0.0.1".parse::<IpAddr>().unwrap());
        assert_eq!(first[1], "::1".parse::<IpAddr>().unwrap());
        let own_first: BTreeSet<IpAddr> = first[2..].iter().copied().collect();
        assert_eq!(
            own_first,
            BTreeSet::from(["10.1.2.3".parse().unwrap(), "192.168.5.5".parse().unwrap()])
        );
    }

    #[tokio::test]
    async fn local_without_interfaces_scans_loopback_and_warns() {
        let r = FakeResolver::default();
        let ifaces = Err("could not list interfaces: denied".to_owned());
        let plan = run("@local", &opts(false, 4096), &r, &ifaces)
            .await
            .unwrap();
        assert_eq!(plan.unique(), 2);
        assert!(plan.warnings.iter().any(|w| matches!(
            w,
            ScanWarning::LocalSubnetsUnavailable { reason } if reason.contains("denied")
        )));
        // Not asking for local means no warning even when listing fails.
        let plan = run("10.0.0.1", &opts(false, 4096), &r, &ifaces)
            .await
            .unwrap();
        assert!(plan.warnings.is_empty());
    }

    #[test]
    fn preview_equals_the_literal_expansion() {
        let cases = [
            "10.0.0.0/24",
            "10.0.0.0/24, 10.0.0.5, 10.0.0.1-10.0.0.9",
            "10.0.0.0/30, 8.8.8.0/29, 169.254.169.250-169.254.169.255",
            "fd00::/124, ::ffff:10.0.0.1, 10.0.0.1",
            "gpu1, gpu2, GPU1, 192.168.1.5",
            "100.64.0.0/10, 100.100.100.200",
            "@local, 127.0.0.1",
        ];
        let ifaces = Ok(vec![iface("eth0", "172.16.4.9", 12)]);
        for public in [false, true] {
            for c in cases {
                let t = targets(c);
                let o = opts(public, u32::MAX);
                let p = preview_with(&t, &o, &ifaces);
                let lit = literal_plan(&t, public, &ifaces);
                assert_eq!(p.literal_hosts, lit.in_scope.len(), "{c} public={public}");
                assert_eq!(p.out_of_scope, lit.dropped, "{c}");
                // Enumerating the plan visits exactly the counted hosts.
                let plan = HostPlan {
                    set: lit.in_scope.clone(),
                    ..HostPlan::default()
                };
                if p.literal_hosts < 100_000 {
                    assert_eq!(
                        plan.hosts(HostOrder::Sequential).count() as u128,
                        p.literal_hosts,
                        "{c}"
                    );
                }
            }
        }
    }

    #[test]
    fn preview_reports_names_local_ranges_and_the_cap() {
        let ifaces = Ok(vec![iface("eth0", "10.1.2.3", 8)]);
        let t = targets("gpu1, GPU1, gpu2, @local, 8.8.8.8, 10.0.0.0/22");
        let p = preview_with(&t, &opts(false, 1000), &ifaces);
        assert_eq!(p.unresolved_hostnames, ["gpu1", "gpu2"]);
        assert!(
            p.local_ranges
                .iter()
                .any(|n| n.to_string() == "10.1.2.0/24")
        );
        assert_eq!(p.out_of_scope, 1);
        // 2 loopback + /24 (254, overlapping the /22? 10.1.2.0/24 is inside 10.0.0.0/22? no) + /22 (1022).
        assert_eq!(p.literal_hosts, 2 + 254 + 1022);
        assert!(p.exceeds_max_hosts);
        let big = preview_with(&t, &opts(false, 4096), &ifaces);
        assert!(!big.exceeds_max_hosts);
    }

    #[test]
    fn preview_without_local_does_not_list_interfaces() {
        let p = preview(&targets("10.0.0.0/30"), &opts(false, 10));
        assert_eq!(p.literal_hosts, 2);
        assert!(p.local_ranges.is_empty());
    }
}
