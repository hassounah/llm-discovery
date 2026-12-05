//! `Target::local()`: this machine's networks.
//!
//! The interface list is read through `if-addrs` (feature `local-subnets`). Planning is a pure
//! function over [`IfaceAddr`] so it is testable without touching the host. Loopback is always
//! included, because the scan should find a server on this machine even when no interface is up.

use std::collections::BTreeSet;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

use ipnet::{IpNet, Ipv4Net, Ipv6Net};

use crate::event::ScanWarning;

/// IPv4 prefixes shorter than this are clamped to it (a /24 is 254 hosts).
pub(crate) const MAX_V4_PREFIX_SPAN: u8 = 24;

/// One address of one network interface.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct IfaceAddr {
    pub(crate) name: String,
    pub(crate) ip: IpAddr,
    pub(crate) prefix: u8,
    pub(crate) up: bool,
    pub(crate) loopback: bool,
}

/// What `Target::local()` expands to.
#[derive(Debug, Clone, Default)]
pub(crate) struct LocalPlan {
    /// The networks to scan, after clamping. Always contains `127.0.0.1/32` and `::1/128`.
    pub(crate) nets: Vec<IpNet>,
    /// Every address that belongs to this machine (canonical form).
    pub(crate) own: BTreeSet<IpAddr>,
    /// Clamp warnings.
    pub(crate) warnings: Vec<ScanWarning>,
}

fn loopback_nets() -> [IpNet; 2] {
    [
        IpNet::V4(Ipv4Net::from(Ipv4Addr::LOCALHOST)),
        IpNet::V6(Ipv6Net::from(Ipv6Addr::LOCALHOST)),
    ]
}

/// Plans the local scan from an interface list.
pub(crate) fn plan(ifaces: &[IfaceAddr]) -> LocalPlan {
    let mut out = LocalPlan::default();
    out.own.insert(IpAddr::V4(Ipv4Addr::LOCALHOST));
    out.own.insert(IpAddr::V6(Ipv6Addr::LOCALHOST));
    let mut nets: BTreeSet<IpNet> = loopback_nets().into_iter().collect();
    let mut warned: BTreeSet<(String, IpNet)> = BTreeSet::new();

    for i in ifaces {
        let ip = i.ip.to_canonical();
        out.own.insert(ip);
        if !i.up || i.loopback || ip.is_loopback() {
            // Loopback is covered above, and a down interface has nothing to scan.
            continue;
        }
        // Other IPv6 interfaces are not scanned (plan 1.1): only their addresses are recorded as
        // own, so a server bound to one of them is still collapsed with its loopback alias.
        if ip.is_ipv6() {
            continue;
        }
        let prefix = i.prefix.min(32);
        let Ok(original) = IpNet::new(ip, prefix) else {
            continue;
        };
        let original = original.trunc();
        let net = if prefix < MAX_V4_PREFIX_SPAN {
            match IpNet::new(ip, MAX_V4_PREFIX_SPAN) {
                Ok(n) => n.trunc(),
                Err(_) => continue,
            }
        } else {
            original
        };
        if net != original && warned.insert((i.name.clone(), original)) {
            out.warnings.push(ScanWarning::LocalSubnetClamped {
                interface: i.name.clone(),
                from: original,
                to: net,
            });
        }
        nets.insert(net);
    }
    out.nets = nets.into_iter().collect();
    out
}

/// The loopback-only plan used when interfaces cannot be listed.
pub(crate) fn loopback_only() -> LocalPlan {
    plan(&[])
}

/// Lists this machine's interface addresses.
///
/// # Errors
///
/// Returns a short reason when the feature is disabled or the operating system call fails.
#[cfg(feature = "local-subnets")]
pub(crate) fn list_interfaces() -> Result<Vec<IfaceAddr>, String> {
    let all = if_addrs::get_if_addrs().map_err(|e| format!("could not list interfaces: {e}"))?;
    Ok(all
        .into_iter()
        .map(|i| {
            let (ip, prefix) = match &i.addr {
                if_addrs::IfAddr::V4(a) => (IpAddr::V4(a.ip), a.prefixlen),
                if_addrs::IfAddr::V6(a) => (IpAddr::V6(a.ip), a.prefixlen),
            };
            IfaceAddr {
                loopback: i.is_loopback(),
                up: i.is_oper_up(),
                name: i.name,
                ip,
                prefix,
            }
        })
        .collect())
}

/// See the `local-subnets` variant.
#[cfg(not(feature = "local-subnets"))]
pub(crate) fn list_interfaces() -> Result<Vec<IfaceAddr>, String> {
    Err("the `local-subnets` feature is disabled".to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn iface(name: &str, ip: &str, prefix: u8) -> IfaceAddr {
        IfaceAddr {
            name: name.into(),
            ip: ip.parse().unwrap(),
            prefix,
            up: true,
            loopback: false,
        }
    }

    fn net(s: &str) -> IpNet {
        s.parse().unwrap()
    }

    #[test]
    fn loopback_is_always_planned() {
        let p = plan(&[]);
        assert_eq!(p.nets, vec![net("127.0.0.1/32"), net("::1/128")]);
        assert!(p.own.contains(&"127.0.0.1".parse().unwrap()));
        assert!(p.own.contains(&"::1".parse().unwrap()));
        assert!(p.warnings.is_empty());
        assert_eq!(loopback_only().nets, p.nets);
    }

    #[test]
    fn a_24_or_longer_prefix_is_kept() {
        let p = plan(&[
            iface("eth0", "192.168.1.77", 24),
            iface("eth1", "10.0.0.5", 28),
        ]);
        assert!(p.nets.contains(&net("192.168.1.0/24")));
        assert!(p.nets.contains(&net("10.0.0.0/28")));
        assert!(p.warnings.is_empty());
        assert!(p.own.contains(&"192.168.1.77".parse().unwrap()));
    }

    #[test]
    fn shorter_ipv4_prefixes_are_clamped_with_a_warning() {
        let p = plan(&[iface("eth0", "10.1.2.3", 8)]);
        assert!(p.nets.contains(&net("10.1.2.0/24")));
        assert_eq!(p.warnings.len(), 1, "{:?}", p.warnings);
        match &p.warnings[0] {
            ScanWarning::LocalSubnetClamped {
                interface,
                from,
                to,
            } => {
                assert_eq!(interface, "eth0");
                assert_eq!(*from, net("10.0.0.0/8"));
                assert_eq!(*to, net("10.1.2.0/24"));
            }
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn ipv6_interfaces_add_no_networks_but_are_recorded_as_own() {
        let p = plan(&[
            iface("eth0", "fd00::1234", 64),
            iface("eth0", "fe80::1", 64),
        ]);
        assert_eq!(p.nets, vec![net("127.0.0.1/32"), net("::1/128")]);
        assert!(p.own.contains(&"fd00::1234".parse().unwrap()));
        assert!(p.own.contains(&"fe80::1".parse().unwrap()));
        assert!(p.warnings.is_empty());
    }

    #[test]
    fn down_and_loopback_interfaces_add_no_networks_but_do_count_as_own() {
        let mut down = iface("eth9", "172.16.0.9", 24);
        down.up = false;
        let mut lo = iface("lo", "127.0.0.1", 8);
        lo.loopback = true;
        let p = plan(&[down, lo]);
        assert_eq!(p.nets.len(), 2, "{:?}", p.nets);
        assert!(p.own.contains(&"172.16.0.9".parse().unwrap()));
    }

    #[test]
    fn duplicate_interfaces_do_not_duplicate_networks_or_warnings() {
        let p = plan(&[
            iface("eth0", "10.1.2.3", 8),
            iface("eth0", "10.1.2.4", 8),
            iface("eth1", "10.1.2.9", 24),
        ]);
        assert_eq!(
            p.nets.iter().filter(|n| **n == net("10.1.2.0/24")).count(),
            1
        );
        // Two different addresses on one /8 each clamp to a /24 but warn once per (interface, network).
        assert_eq!(p.warnings.len(), 1);
    }

    #[test]
    fn mapped_interface_addresses_are_canonicalised() {
        let p = plan(&[iface("eth0", "::ffff:192.168.5.5", 120)]);
        assert!(p.own.contains(&"192.168.5.5".parse().unwrap()));
    }

    #[test]
    fn listing_the_real_interfaces_does_not_panic() {
        // The result depends on the host, so only the shape is checked.
        match list_interfaces() {
            Ok(list) => {
                let p = plan(&list);
                assert!(p.nets.len() >= 2);
            }
            Err(reason) => assert!(!reason.is_empty()),
        }
    }
}
