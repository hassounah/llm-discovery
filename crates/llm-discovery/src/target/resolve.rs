//! Hostname resolution for scan targets.
//!
//! Each name is resolved once per scan, at most [`MAX_CONCURRENT_LOOKUPS`] at a time, each with a
//! [`LOOKUP_TIMEOUT`]. The answers are pinned for the whole scan: nothing is resolved again at
//! request time (TRD 3.6.7, property 1). The [`Resolve`] trait is the test seam.

use std::future::Future;
use std::net::IpAddr;
use std::time::Duration;

use futures_util::StreamExt;
use futures_util::stream;

/// How many lookups run at once.
pub(crate) const MAX_CONCURRENT_LOOKUPS: usize = 16;
/// The most names looked up in one list (targets, or hints). The rest are reported as failed, so a
/// hostile or careless list cannot start thousands of lookups.
pub(crate) const MAX_NAMES: usize = 256;
/// The most addresses kept from one answer, in sorted order. A name that resolves to more is
/// pinned to the first of them only, so an answer cannot grow the pin lists without bound.
pub(crate) const MAX_ADDRS_PER_NAME: usize = 32;
/// How long one lookup may take.
pub(crate) const LOOKUP_TIMEOUT: Duration = Duration::from_secs(3);
/// The longest failure reason kept.
const MAX_REASON_CHARS: usize = 200;

/// Resolves a host name to its addresses.
pub(crate) trait Resolve: Send + Sync {
    /// Looks `name` up. The error is a short human-readable reason.
    fn lookup(&self, name: &str) -> impl Future<Output = Result<Vec<IpAddr>, String>> + Send;
}

/// The system resolver (`getaddrinfo` on tokio's blocking pool).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct SystemResolver;

impl Resolve for SystemResolver {
    async fn lookup(&self, name: &str) -> Result<Vec<IpAddr>, String> {
        let addrs = tokio::net::lookup_host((name, 0))
            .await
            .map_err(|e| clean_reason(&e.to_string()))?;
        Ok(addrs.map(|a| a.ip()).collect())
    }
}

/// The result for one name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Resolution {
    /// The name as given.
    pub(crate) name: String,
    /// Canonical, sorted, deduplicated addresses, or why the lookup failed.
    pub(crate) result: Result<Vec<IpAddr>, String>,
}

/// Replaces control characters and caps the length, because the text can come from a network peer.
pub(crate) fn clean_reason(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .take(MAX_REASON_CHARS)
        .collect();
    if cleaned.trim().is_empty() {
        "lookup failed".to_owned()
    } else {
        cleaned.trim().to_owned()
    }
}

/// Resolves every distinct name once, in the order given. Results come back in that order.
pub(crate) async fn resolve_all<R: Resolve>(resolver: &R, names: &[String]) -> Vec<Resolution> {
    resolve_with_timeout(resolver, names, LOOKUP_TIMEOUT).await
}

async fn resolve_with_timeout<R: Resolve>(
    resolver: &R,
    names: &[String],
    timeout: Duration,
) -> Vec<Resolution> {
    let (lookups, skipped) = names.split_at(names.len().min(MAX_NAMES));
    let mut out: Vec<Resolution> = stream::iter(lookups.iter().cloned())
        .map(|name| async move {
            let outcome = tokio::time::timeout(timeout, resolver.lookup(&name)).await;
            let result = match outcome {
                Err(_) => Err(format!("timed out after {} ms", timeout.as_millis())),
                Ok(Err(reason)) => Err(clean_reason(&reason)),
                Ok(Ok(ips)) => {
                    let mut ips: Vec<IpAddr> =
                        ips.into_iter().map(|ip| ip.to_canonical()).collect();
                    ips.sort();
                    ips.dedup();
                    ips.truncate(MAX_ADDRS_PER_NAME);
                    if ips.is_empty() {
                        Err("no addresses returned".to_owned())
                    } else {
                        Ok(ips)
                    }
                }
            };
            Resolution { name, result }
        })
        .buffered(MAX_CONCURRENT_LOOKUPS)
        .collect()
        .await;
    out.extend(skipped.iter().map(|name| Resolution {
        name: name.clone(),
        result: Err(format!(
            "not looked up: more than {MAX_NAMES} host names in one list"
        )),
    }));
    out
}

#[cfg(test)]
pub(crate) mod fake {
    use std::collections::HashMap;
    use std::sync::Mutex;

    use super::*;

    /// A scripted resolver that records every lookup.
    #[derive(Default)]
    pub(crate) struct FakeResolver {
        pub(crate) answers: HashMap<String, Result<Vec<IpAddr>, String>>,
        pub(crate) delay: Option<Duration>,
        pub(crate) calls: Mutex<Vec<String>>,
        pub(crate) in_flight: std::sync::atomic::AtomicUsize,
        pub(crate) max_in_flight: std::sync::atomic::AtomicUsize,
    }

    impl FakeResolver {
        pub(crate) fn with(answers: &[(&str, Result<Vec<&str>, &str>)]) -> Self {
            let answers = answers
                .iter()
                .map(|(n, r)| {
                    let r = match r {
                        Ok(ips) => Ok(ips.iter().map(|i| i.parse().unwrap()).collect()),
                        Err(e) => Err((*e).to_owned()),
                    };
                    ((*n).to_owned(), r)
                })
                .collect();
            Self {
                answers,
                ..Self::default()
            }
        }

        pub(crate) fn calls(&self) -> Vec<String> {
            self.calls.lock().unwrap().clone()
        }
    }

    impl Resolve for FakeResolver {
        async fn lookup(&self, name: &str) -> Result<Vec<IpAddr>, String> {
            use std::sync::atomic::Ordering;
            self.calls.lock().unwrap().push(name.to_owned());
            let now = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            self.max_in_flight.fetch_max(now, Ordering::SeqCst);
            if let Some(d) = self.delay {
                tokio::time::sleep(d).await;
            }
            self.in_flight.fetch_sub(1, Ordering::SeqCst);
            self.answers
                .get(name)
                .cloned()
                .unwrap_or_else(|| Err("no such host".to_owned()))
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::Ordering;

    use super::fake::FakeResolver;
    use super::*;

    fn names(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| (*s).to_owned()).collect()
    }

    #[tokio::test]
    async fn results_keep_input_order_and_are_canonical_sorted_and_deduplicated() {
        let r = FakeResolver::with(&[
            (
                "a",
                Ok(vec!["10.0.0.9", "::ffff:10.0.0.2", "10.0.0.2", "10.0.0.9"]),
            ),
            ("b", Err("no such host")),
            ("c", Ok(vec![])),
        ]);
        let out = resolve_all(&r, &names(&["a", "b", "c"])).await;
        assert_eq!(out[0].name, "a");
        assert_eq!(
            out[0].result,
            Ok(vec![
                "10.0.0.2".parse().unwrap(),
                "10.0.0.9".parse().unwrap()
            ])
        );
        assert_eq!(out[1].result, Err("no such host".to_owned()));
        assert_eq!(out[2].result, Err("no addresses returned".to_owned()));
    }

    #[tokio::test]
    async fn at_most_sixteen_lookups_run_at_once() {
        let mut r = FakeResolver::with(&[]);
        r.delay = Some(Duration::from_millis(20));
        let many: Vec<String> = (0..50).map(|i| format!("h{i}")).collect();
        let out = resolve_all(&r, &many).await;
        assert_eq!(out.len(), 50);
        let peak = r.max_in_flight.load(Ordering::SeqCst);
        assert!(peak <= MAX_CONCURRENT_LOOKUPS, "peak {peak}");
        assert!(peak > 1, "lookups should overlap, peak {peak}");
        assert_eq!(r.calls().len(), 50);
    }

    /// On paused time: the fake resolver only sleeps, so the clock advances exactly by the timeouts
    /// and the assertion cannot flake on a loaded machine (PR #18 review M14).
    #[tokio::test(start_paused = true)]
    async fn a_slow_lookup_times_out_and_lookups_overlap() {
        let mut r = FakeResolver::with(&[]);
        r.delay = Some(Duration::from_millis(400));
        let started = tokio::time::Instant::now();
        let out =
            resolve_with_timeout(&r, &names(&["slow1", "slow2"]), Duration::from_millis(50)).await;
        // Overlapping lookups end together after one timeout; one after the other would take two.
        assert_eq!(
            started.elapsed(),
            Duration::from_millis(50),
            "lookups must overlap"
        );
        for o in out {
            assert_eq!(o.result.unwrap_err(), "timed out after 50 ms");
        }
    }

    #[test]
    fn the_documented_limits_are_16_lookups_and_3_seconds() {
        assert_eq!(MAX_CONCURRENT_LOOKUPS, 16);
        assert_eq!(LOOKUP_TIMEOUT, Duration::from_secs(3));
    }

    #[tokio::test]
    async fn names_beyond_the_cap_are_not_looked_up_and_say_so() {
        let names: Vec<String> = (0..MAX_NAMES + 3).map(|i| format!("h{i}.test")).collect();
        let answers: Vec<(&str, Result<Vec<&str>, &str>)> = names
            .iter()
            .map(|n| (n.as_str(), Ok(vec!["10.0.0.1"])))
            .collect();
        let resolver = FakeResolver::with(&answers);
        let got = resolve_all(&resolver, &names).await;
        assert_eq!(
            got.len(),
            names.len(),
            "every name gets an answer, in order"
        );
        assert_eq!(resolver.calls().len(), MAX_NAMES);
        for r in got.iter().take(MAX_NAMES) {
            assert!(r.result.is_ok(), "{r:?}");
        }
        for r in got.iter().skip(MAX_NAMES) {
            let reason = r.result.as_ref().unwrap_err();
            assert!(reason.contains("more than 256 host names"), "{reason}");
        }
    }

    #[tokio::test]
    async fn one_answer_is_kept_to_the_first_addresses_in_sorted_order() {
        let many: Vec<String> = (1..=MAX_ADDRS_PER_NAME + 10)
            .map(|i| format!("10.0.0.{i}"))
            .collect();
        let refs: Vec<&str> = many.iter().map(String::as_str).collect();
        let resolver = FakeResolver::with(&[("wide.test", Ok(refs))]);
        let got = resolve_all(&resolver, &["wide.test".to_owned()]).await;
        let ips = got[0].result.as_ref().unwrap();
        assert_eq!(ips.len(), MAX_ADDRS_PER_NAME);
        assert!(ips.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn failure_text_is_cleaned_and_capped() {
        assert_eq!(clean_reason("bad\x1b[31m\nname"), "bad [31m name");
        assert_eq!(clean_reason(""), "lookup failed");
        assert_eq!(clean_reason(&"x".repeat(1000)).len(), MAX_REASON_CHARS);
    }

    #[tokio::test]
    async fn the_system_resolver_resolves_localhost_and_rejects_nonsense() {
        let ok = SystemResolver.lookup("localhost").await.unwrap();
        assert!(
            ok.iter().any(|ip| ip.to_canonical().is_loopback()),
            "{ok:?}"
        );
        let bad = SystemResolver.lookup("no-such-host.invalid").await;
        assert!(bad.is_err());
    }
}
