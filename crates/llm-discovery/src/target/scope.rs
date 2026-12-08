//! The address-class guard.
//!
//! By default only addresses that are local or private are scanned: loopback, RFC 1918, CGNAT
//! (100.64.0.0/10), IPv6 ULA (fc00::/7) and link-local. `allow_public_targets` widens that to every
//! unicast address. Two things never change:
//!
//! * unspecified, multicast and broadcast addresses are always rejected;
//! * cloud metadata addresses are always excluded, including when embedded in a NAT64
//!   (`64:ff9b::/96`) address or in the local-use prefix `64:ff9b:1::/48` (OI-27). The CGNAT
//!   address `100.100.100.200` stays allowed (D6).
//!
//! Every function canonicalises first (`::ffff:a.b.c.d` is `a.b.c.d`), so a mapped address cannot
//! dodge a v4 rule.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

use crate::target::expand::{AddrSet, Interval, IntervalSet};

/// `64:ff9b::/96` (RFC 6052) embeds an IPv4 address in the low 32 bits.
const NAT64_BASE: u128 = 0x0064_ff9b_0000_0000_0000_0000_0000_0000;
/// `64:ff9b:1::/48` (RFC 8215), the local-use NAT64 prefix.
const NAT64_LOCAL_BASE: u128 = 0x0064_ff9b_0001_0000_0000_0000_0000_0000;

fn v4_block(addr: [u8; 4], prefix: u32) -> Interval {
    let lo = u128::from(u32::from(Ipv4Addr::from(addr)));
    Interval::new(lo, lo + ((1u128 << (32 - prefix)) - 1))
}

fn v6_block(addr: Ipv6Addr, prefix: u32) -> Interval {
    let lo = u128::from(addr);
    let host_bits = 128 - prefix;
    let span = if host_bits == 128 {
        u128::MAX
    } else {
        (1u128 << host_bits) - 1
    };
    Interval::new(lo & !span, (lo & !span) | span)
}

fn v4_set(blocks: &[Interval]) -> AddrSet {
    AddrSet {
        v4: IntervalSet::from_vec(blocks.to_vec()),
        v6: IntervalSet::default(),
    }
}

fn v6_set(blocks: &[Interval]) -> AddrSet {
    AddrSet {
        v4: IntervalSet::default(),
        v6: IntervalSet::from_vec(blocks.to_vec()),
    }
}

/// Metadata endpoints: `169.254.169.254` and `fd00:ec2::254` (the AWS instance metadata services),
/// `169.254.170.2` (ECS task metadata), `169.254.170.23` and `fd00:ec2::23` (EKS Pod Identity), and
/// the IPv6 forms of two other clouds' metadata servers, both ULAs and so in scope by default:
///
/// * `fd20:ce::254`, Google Compute Engine ("IPv6 address (only for IPv6-only VMs):
///   `http://[fd20:ce::254]/computeMetadata/v1`", <https://cloud.google.com/compute/docs/metadata/overview>);
/// * `fd00:c1::a9fe:a9fe`, Oracle Cloud Infrastructure ("listening on `fd00:c1::a9fe:a9fe` on
///   IPv6-only VNICs", <https://docs.oracle.com/en-us/iaas/Content/Compute/Tasks/gettingmetadata.htm>).
///
/// Both pages were read on 2026-12-07. Other clouds' IPv6 forms were not checked.
fn metadata_ips() -> [IpAddr; 7] {
    [
        IpAddr::V4(Ipv4Addr::new(169, 254, 169, 254)),
        IpAddr::V6("fd00:ec2::254".parse().unwrap_or(Ipv6Addr::UNSPECIFIED)),
        IpAddr::V4(Ipv4Addr::new(169, 254, 170, 2)),
        IpAddr::V4(Ipv4Addr::new(169, 254, 170, 23)),
        IpAddr::V6("fd00:ec2::23".parse().unwrap_or(Ipv6Addr::UNSPECIFIED)),
        IpAddr::V6("fd20:ce::254".parse().unwrap_or(Ipv6Addr::UNSPECIFIED)),
        IpAddr::V6(
            "fd00:c1::a9fe:a9fe"
                .parse()
                .unwrap_or(Ipv6Addr::UNSPECIFIED),
        ),
    ]
}

/// The addresses under `64:ff9b:1::/48` (RFC 8215, local-use NAT64) that embed `a`. RFC 6052 puts
/// the IPv4 address around a zero octet at bits 64 to 71 for a /48 prefix, and the remaining 40
/// bits are free, so the embeddings form a block of 2^40 addresses, not one.
fn nat64_local_block(a: Ipv4Addr) -> Interval {
    let [a0, a1, a2, a3] = a.octets();
    let high = (u128::from(a0) << 8) | u128::from(a1);
    let low = (u128::from(a2) << 8) | u128::from(a3);
    let base = NAT64_LOCAL_BASE | (high << 64) | (low << 40);
    Interval::new(base, base | ((1u128 << 40) - 1))
}

/// Addresses that are never scanned, whatever the options say.
pub(crate) fn always_excluded() -> AddrSet {
    let mut out = AddrSet::default();
    for ip in metadata_ips() {
        out = out.union(&AddrSet::from_ip(ip));
        // The same IPv4 address behind the NAT64 prefixes.
        if let IpAddr::V4(a) = ip {
            let v = NAT64_BASE | u128::from(u32::from(a));
            out = out.union(&v6_set(&[Interval::new(v, v), nat64_local_block(a)]));
        }
    }
    out
}

/// Addresses that are never valid scan destinations.
fn never_valid() -> AddrSet {
    let v4 = v4_set(&[
        v4_block([0, 0, 0, 0], 8),          // "this network", including unspecified
        v4_block([224, 0, 0, 0], 4),        // multicast
        v4_block([255, 255, 255, 255], 32), // limited broadcast
    ]);
    let v6 = v6_set(&[
        v6_block(Ipv6Addr::UNSPECIFIED, 128),
        v6_block(Ipv6Addr::new(0xff00, 0, 0, 0, 0, 0, 0, 0), 8), // multicast
    ]);
    v4.union(&v6)
}

/// The private and local classes.
fn private_classes() -> AddrSet {
    let v4 = v4_set(&[
        v4_block([127, 0, 0, 0], 8),    // loopback
        v4_block([10, 0, 0, 0], 8),     // RFC 1918
        v4_block([172, 16, 0, 0], 12),  // RFC 1918
        v4_block([192, 168, 0, 0], 16), // RFC 1918
        v4_block([100, 64, 0, 0], 10),  // CGNAT
        v4_block([169, 254, 0, 0], 16), // link-local
    ]);
    let v6 = v6_set(&[
        v6_block(Ipv6Addr::LOCALHOST, 128),
        v6_block(Ipv6Addr::new(0xfc00, 0, 0, 0, 0, 0, 0, 0), 7), // ULA
        v6_block(Ipv6Addr::new(0xfe80, 0, 0, 0, 0, 0, 0, 0), 10), // link-local
    ]);
    v4.union(&v6)
}

/// Every address the guard lets through under these options.
pub(crate) fn allowed(allow_public: bool) -> AddrSet {
    let base = if allow_public {
        AddrSet {
            v4: IntervalSet::single(0, u128::from(u32::MAX)),
            v6: IntervalSet::single(0, u128::MAX),
        }
    } else {
        private_classes()
    };
    base.subtract(&never_valid()).subtract(&always_excluded())
}

/// Whether one address passes the guard.
pub(crate) fn is_in_scope(ip: IpAddr, allow_public: bool) -> bool {
    allowed(allow_public).contains(ip)
}

/// The outcome of guarding a set.
#[derive(Debug, Clone, Default)]
pub(crate) struct Guarded {
    /// The addresses that passed.
    pub(crate) in_scope: AddrSet,
    /// How many were dropped (saturating).
    pub(crate) dropped: u128,
    /// The lowest dropped address, as an example for messages.
    pub(crate) example: Option<IpAddr>,
}

/// Splits `set` into passed and dropped addresses.
pub(crate) fn guard(set: &AddrSet, allowed: &AddrSet) -> Guarded {
    let in_scope = set.intersect(allowed);
    let rest = set.subtract(&in_scope);
    Guarded {
        dropped: rest.len(),
        example: rest.first_addr(),
        in_scope,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ok(s: &str, public: bool) -> bool {
        is_in_scope(s.parse().unwrap(), public)
    }

    #[test]
    fn private_and_local_classes_are_allowed_by_default() {
        for ip in [
            "127.0.0.1",
            "127.255.255.254",
            "10.1.2.3",
            "172.16.0.1",
            "172.31.255.254",
            "192.168.1.1",
            "100.64.0.1",
            "100.127.255.254",
            "100.100.100.200",
            "169.254.1.1",
            "::1",
            "fc00::1",
            "fd12:3456::1",
            "fe80::1",
            "::ffff:10.0.0.1",
            "::ffff:127.0.0.1",
        ] {
            assert!(ok(ip, false), "{ip}");
        }
    }

    #[test]
    fn public_addresses_need_the_opt_in() {
        for ip in [
            "8.8.8.8",
            "1.1.1.1",
            "172.15.255.255",
            "172.32.0.1",
            "100.63.255.255",
            "100.128.0.1",
            "192.167.255.255",
            "2001:4860:4860::8888",
            "64:ff9b::808:808",
            "::ffff:8.8.8.8",
        ] {
            assert!(!ok(ip, false), "{ip} should be out of scope");
            assert!(ok(ip, true), "{ip} should pass with allow_public");
        }
    }

    #[test]
    fn unspecified_multicast_and_broadcast_are_always_rejected() {
        for ip in [
            "0.0.0.0",
            "0.1.2.3",
            "224.0.0.1",
            "239.255.255.250",
            "255.255.255.255",
            "::",
            "ff02::1",
            "ffff::1",
            "::ffff:0.0.0.0",
            "::ffff:224.0.0.1",
        ] {
            assert!(!ok(ip, false), "{ip}");
            assert!(
                !ok(ip, true),
                "{ip} must be rejected even with allow_public"
            );
        }
    }

    #[test]
    fn gcp_and_oci_ipv6_metadata_addresses_are_excluded() {
        // PR #18 review M7. Both are ULAs, so they were in scope by default before.
        for ip in ["fd20:ce::254", "fd00:c1::a9fe:a9fe"] {
            assert!(!ok(ip, false), "{ip}");
            assert!(!ok(ip, true), "{ip} must stay excluded with allow_public");
        }
        // Neighbours are fine.
        assert!(ok("fd20:ce::253", false));
        assert!(ok("fd20:ce::255", false));
        assert!(ok("fd00:c1::a9fe:a9fd", false));
        assert!(ok("fd00:c1::a9fe:a9ff", false));
    }

    #[test]
    fn metadata_addresses_are_always_excluded() {
        for ip in [
            "169.254.169.254",
            "fd00:ec2::254",
            "169.254.170.2",
            "::ffff:169.254.169.254",
            "64:ff9b::a9fe:a9fe",
            "64:ff9b::a9fe:aa02",
        ] {
            assert!(!ok(ip, false), "{ip}");
            assert!(!ok(ip, true), "{ip} must stay excluded with allow_public");
        }
        // Neighbours are fine.
        assert!(ok("169.254.169.253", false));
        assert!(ok("169.254.170.3", false));
        assert!(ok("fd00:ec2::255", false));
        assert!(ok("64:ff9b::a9fe:a9fd", true));
    }

    #[test]
    fn eks_pod_identity_and_their_nat64_forms_are_excluded() {
        for ip in [
            "169.254.170.23",
            "fd00:ec2::23",
            "::ffff:169.254.170.23",
            "64:ff9b::a9fe:aa17",
            // 64:ff9b:1::/48 embeds the address around a zero octet (RFC 6052): 169.254.169.254
            // is a9fe:a9fe, so a9fe, 00, a9fe, then any suffix.
            "64:ff9b:1:a9fe:a9:fe00::",
            "64:ff9b:1:a9fe:a9:feff:ffff:ffff",
            // 169.254.170.2 and 169.254.170.23.
            "64:ff9b:1:a9fe:aa:0200::",
            "64:ff9b:1:a9fe:aa:1700::1",
        ] {
            assert!(!ok(ip, false), "{ip}");
            assert!(!ok(ip, true), "{ip} must stay excluded with allow_public");
        }
        // Neighbours in the local-use prefix are public addresses and stay allowed.
        assert!(ok("64:ff9b:1:a9fe:a9:fd00::", true));
        assert!(ok("64:ff9b:1:a9fe:a9:ff00::", true));
        assert!(ok("169.254.170.22", false));
        assert!(ok("fd00:ec2::22", false));
    }
    #[test]
    fn nat64_is_public_unless_it_embeds_a_metadata_address() {
        assert!(!ok("64:ff9b::a00:1", false)); // embeds 10.0.0.1 but the prefix is public
        assert!(ok("64:ff9b::a00:1", true));
    }

    #[test]
    fn straddling_intervals_are_intersected_with_the_allowed_classes() {
        // 100.0.0.0 - 100.255.255.255 straddles CGNAT 100.64.0.0/10.
        let set = AddrSet::from_parts(
            IntervalSet::single(
                u128::from(u32::from(Ipv4Addr::new(100, 0, 0, 0))),
                u128::from(u32::from(Ipv4Addr::new(100, 255, 255, 255))),
            ),
            IntervalSet::default(),
        );
        let g = guard(&set, &allowed(false));
        assert_eq!(g.in_scope.len(), 1 << 22);
        assert_eq!(g.dropped, (1 << 24) - (1 << 22));
        assert_eq!(g.example, Some("100.0.0.0".parse().unwrap()));
    }

    #[test]
    fn metadata_inside_a_link_local_range_is_carved_out() {
        let set = AddrSet::from_parts(
            IntervalSet::single(
                u128::from(u32::from(Ipv4Addr::new(169, 254, 169, 250))),
                u128::from(u32::from(Ipv4Addr::new(169, 254, 169, 255))),
            ),
            IntervalSet::default(),
        );
        let g = guard(&set, &allowed(false));
        assert_eq!(g.in_scope.len(), 5);
        assert_eq!(g.dropped, 1);
        assert_eq!(g.example, Some("169.254.169.254".parse().unwrap()));
    }

    #[test]
    fn whole_internet_counts_do_not_overflow() {
        let all = AddrSet {
            v4: IntervalSet::single(0, u128::from(u32::MAX)),
            v6: IntervalSet::single(0, u128::MAX),
        };
        let g = guard(&all, &allowed(false));
        assert!(!g.in_scope.is_empty() && g.dropped > 0);
        let g = guard(&all, &allowed(true));
        assert!(g.in_scope.len() > u128::from(u32::MAX));
    }

    #[test]
    fn allowed_sets_exclude_each_other_correctly() {
        // The private set is a strict subset of the public one.
        let private = allowed(false);
        let public = allowed(true);
        assert_eq!(private.subtract(&public).len(), 0);
        assert!(!public.subtract(&private).is_empty());
    }
}
