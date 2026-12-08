//! Interval arithmetic over IP addresses, target expansion, and host iteration.
//!
//! Addresses become disjoint, sorted `u128` intervals per family, so overlapping targets are counted
//! once, `::/0` cannot overflow a count, and the host iterator needs O(intervals) memory.

use std::collections::{BTreeSet, HashMap};
use std::hash::{BuildHasher, RandomState};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

use ipnet::IpNet;

use crate::event::ScanWarning;
use crate::options::HostOrder;
use crate::target::{HostRef, Target};

/// An inclusive range of address values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Interval {
    pub(crate) lo: u128,
    pub(crate) hi: u128,
}

impl Interval {
    pub(crate) fn new(lo: u128, hi: u128) -> Self {
        Self { lo, hi }
    }

    fn len(self) -> u128 {
        (self.hi - self.lo).saturating_add(1)
    }
}

/// Sorted, disjoint, non-adjacent intervals.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct IntervalSet(Vec<Interval>);

impl IntervalSet {
    /// Sorts and merges the intervals. Reversed intervals (`lo > hi`) are dropped.
    pub(crate) fn from_vec(mut v: Vec<Interval>) -> Self {
        v.retain(|i| i.lo <= i.hi);
        v.sort_by_key(|i| i.lo);
        let mut out: Vec<Interval> = Vec::with_capacity(v.len());
        for i in v {
            match out.last_mut() {
                Some(last) if last.hi.checked_add(1).is_none_or(|next| i.lo <= next) => {
                    last.hi = last.hi.max(i.hi);
                }
                _ => out.push(i),
            }
        }
        Self(out)
    }

    pub(crate) fn single(lo: u128, hi: u128) -> Self {
        Self::from_vec(vec![Interval::new(lo, hi)])
    }

    #[cfg(test)]
    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub(crate) fn intervals(&self) -> &[Interval] {
        &self.0
    }

    /// The number of addresses, saturating at `u128::MAX`.
    pub(crate) fn len(&self) -> u128 {
        self.0
            .iter()
            .fold(0u128, |acc, i| acc.saturating_add(i.len()))
    }

    pub(crate) fn first(&self) -> Option<u128> {
        self.0.first().map(|i| i.lo)
    }

    pub(crate) fn contains(&self, x: u128) -> bool {
        let idx = self.0.partition_point(|i| i.hi < x);
        self.0.get(idx).is_some_and(|i| i.lo <= x)
    }

    pub(crate) fn union(&self, other: &Self) -> Self {
        let mut v = self.0.clone();
        v.extend_from_slice(&other.0);
        Self::from_vec(v)
    }

    pub(crate) fn intersect(&self, other: &Self) -> Self {
        let mut out = Vec::new();
        let (mut a, mut b) = (0, 0);
        while let (Some(x), Some(y)) = (self.0.get(a), other.0.get(b)) {
            let lo = x.lo.max(y.lo);
            let hi = x.hi.min(y.hi);
            if lo <= hi {
                out.push(Interval::new(lo, hi));
            }
            if x.hi < y.hi {
                a += 1;
            } else {
                b += 1;
            }
        }
        Self(out)
    }

    pub(crate) fn subtract(&self, other: &Self) -> Self {
        let mut out = Vec::new();
        for x in &self.0 {
            let mut lo = x.lo;
            let mut done = false;
            for y in &other.0 {
                if y.hi < lo {
                    continue;
                }
                if y.lo > x.hi {
                    break;
                }
                if y.lo > lo {
                    out.push(Interval::new(lo, y.lo - 1));
                }
                match y.hi.checked_add(1) {
                    Some(next) if next <= x.hi => lo = next,
                    _ => {
                        done = true;
                        break;
                    }
                }
            }
            if !done {
                out.push(Interval::new(lo, x.hi));
            }
        }
        Self(out)
    }
}

/// `::ffff:0:0/96`, the IPv4-mapped IPv6 block.
const MAPPED_LO: u128 = 0xffff_0000_0000;
const MAPPED_HI: u128 = MAPPED_LO | 0xffff_ffff;

/// Addresses of both families.
///
/// IPv4-mapped IPv6 addresses are always stored as IPv4, which is what
/// [`IpAddr::to_canonical`] does for single addresses.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct AddrSet {
    pub(crate) v4: IntervalSet,
    pub(crate) v6: IntervalSet,
}

impl AddrSet {
    pub(crate) fn from_parts(v4: IntervalSet, v6: IntervalSet) -> Self {
        // Move the `::ffff:0:0/96` part of the v6 intervals into v4 space.
        let mapped = IntervalSet::single(MAPPED_LO, MAPPED_HI);
        let moved: Vec<Interval> = v6
            .intersect(&mapped)
            .intervals()
            .iter()
            .map(|i| Interval::new(i.lo - MAPPED_LO, i.hi - MAPPED_LO))
            .collect();
        Self {
            v4: v4.union(&IntervalSet::from_vec(moved)),
            v6: v6.subtract(&mapped),
        }
    }

    pub(crate) fn from_ip(ip: IpAddr) -> Self {
        match ip.to_canonical() {
            IpAddr::V4(a) => Self::from_parts(
                IntervalSet::single(u128::from(u32::from(a)), u128::from(u32::from(a))),
                IntervalSet::default(),
            ),
            IpAddr::V6(a) => Self::from_parts(
                IntervalSet::default(),
                IntervalSet::single(u128::from(a), u128::from(a)),
            ),
        }
    }

    #[cfg(test)]
    pub(crate) fn is_empty(&self) -> bool {
        self.v4.is_empty() && self.v6.is_empty()
    }

    pub(crate) fn len(&self) -> u128 {
        self.v4.len().saturating_add(self.v6.len())
    }

    pub(crate) fn contains(&self, ip: IpAddr) -> bool {
        match ip.to_canonical() {
            IpAddr::V4(a) => self.v4.contains(u128::from(u32::from(a))),
            IpAddr::V6(a) => self.v6.contains(u128::from(a)),
        }
    }

    pub(crate) fn union(&self, other: &Self) -> Self {
        Self {
            v4: self.v4.union(&other.v4),
            v6: self.v6.union(&other.v6),
        }
    }

    pub(crate) fn intersect(&self, other: &Self) -> Self {
        Self {
            v4: self.v4.intersect(&other.v4),
            v6: self.v6.intersect(&other.v6),
        }
    }

    pub(crate) fn subtract(&self, other: &Self) -> Self {
        Self {
            v4: self.v4.subtract(&other.v4),
            v6: self.v6.subtract(&other.v6),
        }
    }

    /// The lowest address, IPv4 first.
    pub(crate) fn first_addr(&self) -> Option<IpAddr> {
        self.v4
            .first()
            .map(|v| IpAddr::V4(v4_from(v)))
            .or_else(|| self.v6.first().map(|v| IpAddr::V6(Ipv6Addr::from(v))))
    }
}

fn v4_from(v: u128) -> Ipv4Addr {
    Ipv4Addr::from(u32::try_from(v).unwrap_or(u32::MAX))
}

fn v4_value(a: Ipv4Addr) -> u128 {
    u128::from(u32::from(a))
}

/// The addresses of a network, skipping the network and broadcast addresses of IPv4 prefixes
/// shorter than /31.
pub(crate) fn net_addrs(net: &IpNet) -> AddrSet {
    match net.trunc() {
        IpNet::V4(n) => {
            let (lo, hi) = (v4_value(n.network()), v4_value(n.broadcast()));
            if n.prefix_len() < 31 {
                AddrSet::from_parts(IntervalSet::single(lo + 1, hi - 1), IntervalSet::default())
            } else {
                AddrSet::from_parts(IntervalSet::single(lo, hi), IntervalSet::default())
            }
        }
        IpNet::V6(n) => AddrSet::from_parts(
            IntervalSet::default(),
            IntervalSet::single(u128::from(n.network()), u128::from(n.broadcast())),
        ),
    }
}

/// An inclusive range. Mixed families or a reversed range give the empty set.
pub(crate) fn range_addrs(start: IpAddr, end: IpAddr) -> AddrSet {
    match (start.to_canonical(), end.to_canonical()) {
        (IpAddr::V4(a), IpAddr::V4(b)) if a <= b => AddrSet::from_parts(
            IntervalSet::single(v4_value(a), v4_value(b)),
            IntervalSet::default(),
        ),
        (IpAddr::V6(a), IpAddr::V6(b)) if a <= b => AddrSet::from_parts(
            IntervalSet::default(),
            IntervalSet::single(u128::from(a), u128::from(b)),
        ),
        // A range that starts below ::ffff:0:0/96 and ends inside it (or the reverse) spans families;
        // it is expressed in v6 space.
        (a, b) => {
            let (a, b) = (to_v6_value(a), to_v6_value(b));
            if a <= b {
                AddrSet::from_parts(IntervalSet::default(), IntervalSet::single(a, b))
            } else {
                AddrSet::default()
            }
        }
    }
}

fn to_v6_value(ip: IpAddr) -> u128 {
    match ip {
        IpAddr::V4(a) => MAPPED_LO + v4_value(a),
        IpAddr::V6(a) => u128::from(a),
    }
}

/// The literal addresses a target covers before the scope guard. `None` for hostnames and local
/// subnets, which need DNS or interface listing.
pub(crate) fn target_addrs(t: &Target) -> Option<AddrSet> {
    match t {
        Target::Cidr(net) => Some(net_addrs(net)),
        Target::Range { start, end } => Some(range_addrs(*start, *end)),
        Target::Ip(ip) => Some(AddrSet::from_ip(*ip)),
        Target::Hostname(_) | Target::LocalSubnets => None,
    }
}

/// The result of preparing a scan's hosts: the deduplicated in-scope addresses plus everything the
/// pipeline needs alongside them.
#[derive(Debug, Clone, Default)]
pub(crate) struct HostPlan {
    /// The deduplicated, in-scope addresses.
    pub(crate) set: AddrSet,
    /// Addresses of this machine's interfaces (including loopback), for same-machine collapse.
    pub(crate) own_addrs: BTreeSet<IpAddr>,
    /// Name to in-scope addresses: the per-scan pinning map.
    pub(crate) pins: HashMap<String, Vec<IpAddr>>,
    /// The hostname each resolved address was reached by (the first name wins).
    pub(crate) hostnames: HashMap<IpAddr, String>,
    /// Warnings raised while preparing, in the order they arose.
    pub(crate) warnings: Vec<ScanWarning>,
}

impl HostPlan {
    /// The deduplicated number of hosts.
    pub(crate) fn unique(&self) -> u128 {
        self.set.len()
    }

    /// Iterates every host once. Loopback and own-interface addresses come first when shuffled.
    pub(crate) fn hosts(&self, order: HostOrder) -> HostIter<'_> {
        self.hosts_with_seed(order, RandomState::new().hash_one(0x6c6c_6d64_u64))
    }

    pub(crate) fn hosts_with_seed(&self, order: HostOrder, seed: u64) -> HostIter<'_> {
        let mut first: Vec<IpAddr> = Vec::new();
        if order == HostOrder::Shuffled {
            first = self
                .own_addrs
                .iter()
                .copied()
                .filter(|ip| self.set.contains(*ip))
                .collect();
            first.sort_by_key(|ip| (!ip.is_loopback(), *ip));
        }
        let total = self.set.len();
        let n = u64::try_from(total).unwrap_or(u64::MAX);
        HostIter {
            plan: self,
            v4: Indexed::new(&self.set.v4),
            v6: Indexed::new(&self.set.v6),
            first: first.clone().into_iter(),
            skip: first.into_iter().collect(),
            perm: match order {
                HostOrder::Shuffled => Some(Permutation::new(n, seed)),
                _ => None,
            },
            next_index: 0,
            total: n,
        }
    }
}

/// An interval list with prefix sums, so an index maps to an address in O(log intervals).
struct Indexed {
    ivs: Vec<(Interval, u128)>,
    len: u128,
}

impl Indexed {
    fn new(set: &IntervalSet) -> Self {
        let mut ivs = Vec::with_capacity(set.intervals().len());
        let mut offset = 0u128;
        for i in set.intervals() {
            ivs.push((*i, offset));
            offset = offset.saturating_add(i.len());
        }
        Self { ivs, len: offset }
    }

    fn nth(&self, idx: u128) -> Option<u128> {
        let pos = self.ivs.partition_point(|(_, off)| *off <= idx);
        let (iv, off) = self.ivs.get(pos.checked_sub(1)?)?;
        let value = iv.lo.checked_add(idx - off)?;
        (value <= iv.hi).then_some(value)
    }
}

/// Yields each host of a [`HostPlan`] once.
pub(crate) struct HostIter<'a> {
    plan: &'a HostPlan,
    v4: Indexed,
    v6: Indexed,
    first: std::vec::IntoIter<IpAddr>,
    skip: BTreeSet<IpAddr>,
    perm: Option<Permutation>,
    next_index: u64,
    total: u64,
}

impl HostIter<'_> {
    fn addr_at(&self, idx: u64) -> Option<IpAddr> {
        let idx = u128::from(idx);
        if idx < self.v4.len {
            self.v4.nth(idx).map(|v| IpAddr::V4(v4_from(v)))
        } else {
            self.v6
                .nth(idx - self.v4.len)
                .map(|v| IpAddr::V6(Ipv6Addr::from(v)))
        }
    }

    fn host_ref(&self, ip: IpAddr) -> HostRef {
        HostRef {
            ip,
            hostname: self.plan.hostnames.get(&ip).cloned(),
        }
    }
}

impl Iterator for HostIter<'_> {
    type Item = HostRef;

    fn next(&mut self) -> Option<HostRef> {
        if let Some(ip) = self.first.next() {
            return Some(self.host_ref(ip));
        }
        loop {
            let idx = match self.perm.as_mut() {
                Some(p) => p.next()?,
                None => {
                    if self.next_index >= self.total {
                        return None;
                    }
                    let i = self.next_index;
                    self.next_index += 1;
                    i
                }
            };
            let ip = self.addr_at(idx)?;
            if !self.skip.contains(&ip) {
                return Some(self.host_ref(ip));
            }
        }
    }
}

/// A full-period linear congruential permutation of `[0, n)`.
///
/// The modulus is the next power of two at or above `n`; with `c` odd and `a ≡ 1 (mod 4)` the
/// generator visits every residue once per period (Hull-Dobell), and values `>= n` are skipped.
pub(crate) struct Permutation {
    n: u64,
    mask: u64,
    a: u64,
    c: u64,
    x: u64,
    steps: u64,
    period: u64,
}

impl Permutation {
    pub(crate) fn new(n: u64, seed: u64) -> Self {
        let m = n.max(1).checked_next_power_of_two().unwrap_or(1 << 63);
        let mask = m - 1;
        // Derive three independent-looking words from the seed with splitmix64.
        let mut s = seed;
        let mut next = || {
            s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        let a = ((next() >> 2) << 2) | 1;
        let c = next() | 1;
        let x = next() & mask;
        Self {
            n,
            mask,
            a,
            c,
            x,
            steps: 0,
            period: m,
        }
    }
}

impl Iterator for Permutation {
    type Item = u64;

    fn next(&mut self) -> Option<u64> {
        while self.steps < self.period {
            let value = self.x;
            self.x = self.a.wrapping_mul(self.x).wrapping_add(self.c) & self.mask;
            self.steps += 1;
            if value < self.n {
                return Some(value);
            }
        }
        None
    }
}

/// The networks of a [`IpNet`] list as targets, used for local subnets.
pub(crate) fn nets_addrs(nets: &[IpNet]) -> AddrSet {
    nets.iter()
        .map(net_addrs)
        .fold(AddrSet::default(), |acc, s| acc.union(&s))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn iv(lo: u128, hi: u128) -> Interval {
        Interval::new(lo, hi)
    }

    fn set(v: &[(u128, u128)]) -> IntervalSet {
        IntervalSet::from_vec(v.iter().map(|&(a, b)| iv(a, b)).collect())
    }

    #[test]
    fn from_vec_sorts_merges_and_joins_adjacent() {
        let s = set(&[(10, 12), (1, 3), (4, 5), (11, 20), (30, 30)]);
        assert_eq!(s.intervals(), &[iv(1, 5), iv(10, 20), iv(30, 30)]);
        assert_eq!(s.len(), 5 + 11 + 1);
        assert!(s.contains(5) && s.contains(30) && !s.contains(6) && !s.contains(0));
        assert_eq!(IntervalSet::from_vec(vec![iv(5, 4)]).len(), 0);
    }

    #[test]
    fn max_value_does_not_overflow() {
        let s = set(&[(0, u128::MAX)]);
        assert_eq!(s.len(), u128::MAX);
        let t = set(&[(u128::MAX - 1, u128::MAX), (5, 6)]);
        assert_eq!(t.intervals().len(), 2);
        assert_eq!(s.subtract(&set(&[(0, 0)])).first(), Some(1));
        assert_eq!(s.subtract(&set(&[(0, u128::MAX)])).len(), 0);
    }

    #[test]
    fn intersect_and_subtract_agree_with_a_brute_force_model() {
        let mut state = 0x1234_5678_9abc_def0_u64;
        let mut rnd = |m: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % m
        };
        for _ in 0..300 {
            let mk = |rnd: &mut dyn FnMut(u64) -> u64| {
                let mut v = Vec::new();
                for _ in 0..rnd(5) {
                    let lo = u128::from(rnd(40));
                    v.push(iv(lo, lo + u128::from(rnd(8))));
                }
                IntervalSet::from_vec(v)
            };
            let (a, b) = (mk(&mut rnd), mk(&mut rnd));
            let (i, d, u) = (a.intersect(&b), a.subtract(&b), a.union(&b));
            for x in 0..60u128 {
                assert_eq!(i.contains(x), a.contains(x) && b.contains(x), "∩ {x}");
                assert_eq!(d.contains(x), a.contains(x) && !b.contains(x), "- {x}");
                assert_eq!(u.contains(x), a.contains(x) || b.contains(x), "∪ {x}");
            }
        }
    }

    fn net(s: &str) -> IpNet {
        s.parse().unwrap()
    }

    #[test]
    fn ipv4_prefixes_shorter_than_31_skip_network_and_broadcast() {
        assert_eq!(net_addrs(&net("192.168.1.0/24")).len(), 254);
        assert_eq!(net_addrs(&net("192.168.1.0/31")).len(), 2);
        assert_eq!(net_addrs(&net("192.168.1.7/32")).len(), 1);
        assert_eq!(net_addrs(&net("10.0.0.0/8")).len(), (1 << 24) - 2);
        // Host bits in the input are truncated.
        assert_eq!(net_addrs(&net("192.168.1.77/24")).len(), 254);
        // IPv6 blocks are not trimmed.
        assert_eq!(net_addrs(&net("fd00::/120")).len(), 256);
    }

    #[test]
    fn overlapping_targets_count_once() {
        let a = net_addrs(&net("192.168.1.0/24"));
        let b = AddrSet::from_ip("192.168.1.5".parse().unwrap());
        assert_eq!(a.union(&b).len(), 254);
    }

    #[test]
    fn mapped_addresses_are_stored_as_ipv4() {
        let s = AddrSet::from_ip("::ffff:10.0.0.1".parse().unwrap());
        assert!(s.v6.is_empty());
        assert!(s.contains("10.0.0.1".parse().unwrap()));
        let r = net_addrs(&net("::ffff:10.0.0.0/120"));
        assert!(r.v6.is_empty());
        assert_eq!(r.v4.len(), 254 + 2);
        // A v6 block straddling the mapped range is split.
        let wide = AddrSet::from_parts(
            IntervalSet::default(),
            set(&[(MAPPED_LO - 1, MAPPED_LO + 1)]),
        );
        assert_eq!(wide.v6.len(), 1);
        assert_eq!(wide.v4.len(), 2);
    }

    #[test]
    fn ranges_cover_both_ends() {
        let r = range_addrs("10.0.0.10".parse().unwrap(), "10.0.0.40".parse().unwrap());
        assert_eq!(r.len(), 31);
        let reversed = range_addrs("10.0.0.40".parse().unwrap(), "10.0.0.10".parse().unwrap());
        assert!(reversed.is_empty());
        let mixed = range_addrs("10.0.0.1".parse().unwrap(), "fd00::1".parse().unwrap());
        // Mixed families are rejected by the parser; expansion stays total and spans both spaces.
        assert!(!mixed.is_empty());
    }

    #[test]
    fn target_addrs_is_none_for_names_and_local() {
        assert!(target_addrs(&Target::Hostname("gpu1".into())).is_none());
        assert!(target_addrs(&Target::LocalSubnets).is_none());
        assert_eq!(
            target_addrs(&Target::Ip("10.0.0.1".parse().unwrap()))
                .unwrap()
                .len(),
            1
        );
    }

    fn plan_of(cidr: &str) -> HostPlan {
        HostPlan {
            set: net_addrs(&net(cidr)),
            ..HostPlan::default()
        }
    }

    #[test]
    fn permutation_is_exhaustive_for_small_sizes() {
        for n in 0u64..=70 {
            for seed in [0u64, 1, 7, 0xdead_beef] {
                let mut got: Vec<u64> = Permutation::new(n, seed).collect();
                assert_eq!(got.len() as u64, n, "n={n} seed={seed}");
                got.sort_unstable();
                assert!(got.iter().copied().eq(0..n), "n={n} seed={seed}");
            }
        }
    }

    #[test]
    fn permutation_is_a_permutation_for_a_slash_16_and_not_the_identity() {
        let n = 65_534u64;
        let got: Vec<u64> = Permutation::new(n, 42).collect();
        assert_eq!(got.len() as u64, n);
        let mut seen = vec![false; usize::try_from(n).unwrap()];
        for v in &got {
            let slot = &mut seen[usize::try_from(*v).unwrap()];
            assert!(!*slot, "duplicate {v}");
            *slot = true;
        }
        assert_ne!(got, (0..n).collect::<Vec<_>>());
        // Different seeds give different orders.
        let other: Vec<u64> = Permutation::new(n, 43).take(16).collect();
        assert_ne!(&got[..16], &other[..]);
    }

    #[test]
    fn sequential_order_is_ascending_and_complete() {
        let plan = plan_of("192.168.1.0/28");
        let hosts: Vec<IpAddr> = plan.hosts(HostOrder::Sequential).map(|h| h.ip).collect();
        assert_eq!(hosts.len(), 14);
        let mut sorted = hosts.clone();
        sorted.sort();
        assert_eq!(hosts, sorted);
        assert_eq!(hosts[0], "192.168.1.1".parse::<IpAddr>().unwrap());
    }

    #[test]
    fn shuffled_order_visits_each_host_once_and_loopback_and_own_addresses_first() {
        let mut plan = plan_of("192.168.1.0/24");
        plan.set = plan
            .set
            .union(&AddrSet::from_ip("127.0.0.1".parse().unwrap()));
        plan.own_addrs.insert("127.0.0.1".parse().unwrap());
        plan.own_addrs.insert("192.168.1.77".parse().unwrap());
        plan.own_addrs.insert("10.9.9.9".parse().unwrap()); // not in the set: never emitted
        plan.hostnames
            .insert("192.168.1.5".parse().unwrap(), "gpu1".into());
        let hosts: Vec<HostRef> = plan.hosts_with_seed(HostOrder::Shuffled, 9).collect();
        assert_eq!(hosts.len(), 255);
        assert_eq!(hosts[0].ip, "127.0.0.1".parse::<IpAddr>().unwrap());
        assert_eq!(hosts[1].ip, "192.168.1.77".parse::<IpAddr>().unwrap());
        let unique: BTreeSet<IpAddr> = hosts.iter().map(|h| h.ip).collect();
        assert_eq!(unique.len(), 255);
        let named = hosts
            .iter()
            .find(|h| h.ip == "192.168.1.5".parse::<IpAddr>().unwrap());
        assert_eq!(named.unwrap().hostname.as_deref(), Some("gpu1"));
    }

    #[test]
    fn hosts_span_both_families_and_several_intervals() {
        let mut plan = plan_of("10.0.0.0/30");
        plan.set = plan
            .set
            .union(&net_addrs(&net("192.168.0.0/30")))
            .union(&net_addrs(&net("fd00::/126")));
        assert_eq!(plan.unique(), 2 + 2 + 4);
        for order in [HostOrder::Sequential, HostOrder::Shuffled] {
            let got: BTreeSet<IpAddr> = plan.hosts(order).map(|h| h.ip).collect();
            assert_eq!(got.len(), 8, "{order:?}");
            assert!(got.iter().all(|ip| plan.set.contains(*ip)));
        }
    }

    #[test]
    fn empty_plan_yields_nothing() {
        let plan = HostPlan::default();
        assert_eq!(plan.hosts(HostOrder::Shuffled).count(), 0);
        assert_eq!(plan.hosts(HostOrder::Sequential).count(), 0);
    }

    #[test]
    fn first_addr_prefers_ipv4() {
        let s = AddrSet::from_ip("fd00::1".parse().unwrap())
            .union(&AddrSet::from_ip("10.0.0.1".parse().unwrap()));
        assert_eq!(s.first_addr(), Some("10.0.0.1".parse().unwrap()));
        assert_eq!(AddrSet::default().first_addr(), None);
    }
}
