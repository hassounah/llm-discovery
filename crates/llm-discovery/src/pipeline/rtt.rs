//! Adaptive connect timeouts (TRD 3.6.3).
//!
//! An RFC 6298 estimator of the smoothed round-trip time (SRTT) and its variation (RTTVAR), kept per
//! host and globally. The timeout is `clamp(SRTT + 4 * RTTVAR, min, max)`. A host with samples uses
//! its own estimator; other hosts use the global one once it has [`GLOBAL_WARMUP`] samples, and
//! `initial` before that.

use std::collections::HashMap;
use std::net::IpAddr;
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

/// RFC 6298 gain for SRTT.
const ALPHA: f64 = 1.0 / 8.0;
/// RFC 6298 gain for RTTVAR.
const BETA: f64 = 1.0 / 4.0;
/// RFC 6298 variance multiplier.
const K: f64 = 4.0;
/// Global samples needed before the global estimator replaces `initial`.
pub(crate) const GLOBAL_WARMUP: u32 = 8;

/// One RFC 6298 estimator. Times are seconds.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct Estimator {
    srtt: f64,
    rttvar: f64,
    samples: u32,
}

impl Estimator {
    /// Folds one round-trip measurement in.
    pub(crate) fn sample(&mut self, rtt: Duration) {
        let r = rtt.as_secs_f64();
        if self.samples == 0 {
            self.srtt = r;
            self.rttvar = r / 2.0;
        } else {
            // RTTVAR is updated first, against the previous SRTT.
            self.rttvar = (1.0 - BETA) * self.rttvar + BETA * (self.srtt - r).abs();
            self.srtt = (1.0 - ALPHA) * self.srtt + ALPHA * r;
        }
        self.samples = self.samples.saturating_add(1);
    }

    /// The number of samples seen.
    pub(crate) fn samples(&self) -> u32 {
        self.samples
    }

    /// `SRTT + 4 * RTTVAR`, or `None` before the first sample.
    pub(crate) fn rto(&self) -> Option<Duration> {
        if self.samples == 0 {
            return None;
        }
        Duration::try_from_secs_f64(self.srtt + K * self.rttvar).ok()
    }
}

#[derive(Debug, Default)]
struct Inner {
    global: Estimator,
    hosts: HashMap<IpAddr, Estimator>,
}

/// The per-scan table of estimators.
#[derive(Debug)]
pub(crate) struct RttTable {
    initial: Duration,
    min: Duration,
    max: Duration,
    inner: Mutex<Inner>,
}

impl RttTable {
    /// A table for `ConnectTimeout::Adaptive { initial, min, max }`.
    pub(crate) fn new(initial: Duration, min: Duration, max: Duration) -> Self {
        Self {
            initial,
            min,
            max,
            inner: Mutex::new(Inner::default()),
        }
    }

    fn clamp(&self, d: Duration) -> Duration {
        d.max(self.min).min(self.max)
    }

    /// Records a round trip to `ip`. Connection refusals count: a refusal is an answer.
    pub(crate) fn record(&self, ip: IpAddr, rtt: Duration) {
        let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        inner.global.sample(rtt);
        inner.hosts.entry(ip).or_default().sample(rtt);
    }

    /// The connect timeout to use for `ip` right now.
    pub(crate) fn timeout(&self, ip: IpAddr) -> Duration {
        let inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        let chosen = inner
            .hosts
            .get(&ip)
            .and_then(Estimator::rto)
            .or_else(|| {
                (inner.global.samples() >= GLOBAL_WARMUP)
                    .then(|| inner.global.rto())
                    .flatten()
            })
            .unwrap_or(self.initial);
        self.clamp(chosen)
    }

    /// The timeout for a re-test of a host known to be alive.
    pub(crate) fn retest_timeout(&self) -> Duration {
        self.max
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    fn close(a: Duration, b: f64) {
        assert!(
            (a.as_secs_f64() - b).abs() < 1e-9,
            "{} vs {b}",
            a.as_secs_f64()
        );
    }

    /// Hand computed. R1 = 100 ms: SRTT 0.100, RTTVAR 0.050, RTO 0.300.
    /// R2 = 140 ms: RTTVAR = 0.75*0.050 + 0.25*|0.100-0.140| = 0.0475; SRTT = 0.875*0.100 + 0.125*0.140 = 0.105;
    /// RTO = 0.105 + 4*0.0475 = 0.295.
    /// R3 = 60 ms: RTTVAR = 0.75*0.0475 + 0.25*|0.105-0.060| = 0.046875; SRTT = 0.875*0.105 + 0.125*0.060 = 0.099375;
    /// RTO = 0.099375 + 0.1875 = 0.286875.
    #[test]
    fn matches_hand_computed_rfc_6298_values() {
        let mut e = Estimator::default();
        assert_eq!(e.rto(), None);
        e.sample(ms(100));
        close(e.rto().unwrap(), 0.300);
        e.sample(ms(140));
        assert!((e.srtt - 0.105).abs() < 1e-12);
        assert!((e.rttvar - 0.0475).abs() < 1e-12);
        close(e.rto().unwrap(), 0.295);
        e.sample(ms(60));
        assert!((e.srtt - 0.099_375).abs() < 1e-12);
        assert!((e.rttvar - 0.046_875).abs() < 1e-12);
        close(e.rto().unwrap(), 0.286_875);
        assert_eq!(e.samples(), 3);
    }

    #[test]
    fn constant_samples_converge_to_the_sample() {
        let mut e = Estimator::default();
        for _ in 0..200 {
            e.sample(ms(50));
        }
        assert!((e.srtt - 0.050).abs() < 1e-9);
        assert!(e.rttvar < 1e-9);
    }

    fn ip(s: &str) -> IpAddr {
        s.parse().unwrap()
    }

    #[test]
    fn initial_is_used_for_the_first_eight_global_samples() {
        let t = RttTable::new(ms(1000), ms(300), ms(2000));
        assert_eq!(t.timeout(ip("10.0.0.1")), ms(1000));
        for i in 0..7 {
            t.record(ip(&format!("10.0.1.{i}")), ms(10));
        }
        // Another, unseen host still gets `initial` with seven global samples.
        assert_eq!(t.timeout(ip("10.0.9.9")), ms(1000));
        t.record(ip("10.0.1.8"), ms(10));
        // The eighth sample switches to the global estimator, clamped up to `min`.
        assert_eq!(t.timeout(ip("10.0.9.9")), ms(300));
    }

    #[test]
    fn a_host_with_samples_uses_its_own_estimator() {
        let t = RttTable::new(ms(1000), ms(10), ms(2000));
        t.record(ip("10.0.0.1"), ms(100));
        // First sample: SRTT 100, RTTVAR 50, RTO 300.
        assert_eq!(t.timeout(ip("10.0.0.1")), ms(300));
        // A different host is not affected until the global estimator is warm.
        assert_eq!(t.timeout(ip("10.0.0.2")), ms(1000));
    }

    #[test]
    fn the_timeout_is_clamped_to_min_and_max() {
        let t = RttTable::new(ms(1000), ms(300), ms(2000));
        t.record(ip("10.0.0.1"), ms(1));
        assert_eq!(t.timeout(ip("10.0.0.1")), ms(300));
        t.record(ip("10.0.0.2"), Duration::from_secs(5));
        assert_eq!(t.timeout(ip("10.0.0.2")), ms(2000));
        assert_eq!(t.retest_timeout(), ms(2000));
        // `initial` outside the range is clamped too.
        let odd = RttTable::new(ms(50), ms(300), ms(2000));
        assert_eq!(odd.timeout(ip("10.0.0.3")), ms(300));
    }
}
