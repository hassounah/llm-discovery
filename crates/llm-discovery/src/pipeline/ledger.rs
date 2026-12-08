//! The scan ledger: what the driver counts and charges as events pass through the event sink.
//!
//! Every stage sends its events through an `EventSink`. The sink hands each event to the ledger
//! first, so that these hold however many stages produce events:
//!
//! - **Retained-results cap (D4).** `ModelFound` and `ModelEnriched` are charged against
//!   `max_retained_bytes` at emission. Once the cap is reached, new models are not emitted and the
//!   endpoint gets one `ModelsTruncated`. An enriched replacement is charged by its delta, and one
//!   that does not fit is skipped with one `EnrichTruncated`. Every consumer is bounded this way,
//!   because the bound applies at the source.
//! - **Progress.** At most 10 per second per stage.
//! - **Summary totals.** Endpoints, auth-required and TLS-failed endpoints, models and warnings.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use url::Url;

use crate::capability::Capability;
use crate::event::{INTERNAL_ERROR, ScanEvent, ScanWarning};
use crate::model::{AuthStatus, TlsStatus};
use crate::outcome::retained_bytes;

/// The shortest gap between two `Progress` events of one stage (10 per second).
pub(crate) const PROGRESS_INTERVAL: Duration = Duration::from_millis(100);

/// Looks at every event on its way out and may drop it or add events after it.
pub(crate) trait EventTap: Send + Sync + std::fmt::Debug {
    /// The events to send in place of `event`, in order.
    fn observe(&self, event: ScanEvent) -> Vec<ScanEvent>;
}

/// The totals the summary needs from the ledger.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Totals {
    pub(crate) endpoints: u64,
    pub(crate) auth_required: u64,
    pub(crate) tls_failed: u64,
    pub(crate) models: u64,
    pub(crate) warnings: u64,
    pub(crate) internal_errors: u64,
    /// Bytes charged against the retained-results cap.
    pub(crate) retained: usize,
}

#[derive(Debug, Default)]
struct State {
    totals: Totals,
    /// The charge of each retained model, by endpoint and id.
    costs: HashMap<(Url, String), usize>,
    /// Models kept per endpoint, for `ModelsTruncated`.
    kept: HashMap<Url, usize>,
    /// Models enriched per endpoint, for `EnrichTruncated`.
    enriched: HashMap<Url, usize>,
    truncated: HashSet<Url>,
    enrich_truncated: HashSet<Url>,
    last_progress: HashMap<Capability, Instant>,
}

/// The ledger of one scan.
#[derive(Debug)]
pub(crate) struct Ledger {
    cap: usize,
    state: Mutex<State>,
}

impl Ledger {
    /// A ledger that allows `max_retained_bytes` of retained models.
    pub(crate) fn new(max_retained_bytes: usize) -> Arc<Self> {
        Arc::new(Self {
            cap: max_retained_bytes,
            state: Mutex::new(State::default()),
        })
    }

    /// The totals so far.
    pub(crate) fn totals(&self) -> Totals {
        self.lock().totals
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

fn warning(w: ScanWarning) -> ScanEvent {
    ScanEvent::Warning(w.sanitized())
}

impl EventTap for Ledger {
    fn observe(&self, event: ScanEvent) -> Vec<ScanEvent> {
        let mut st = self.lock();
        match event {
            ScanEvent::Warning(w) => {
                st.totals.warnings += 1;
                if let ScanWarning::EndpointError { message, .. } = &w {
                    if message == INTERNAL_ERROR {
                        st.totals.internal_errors += 1;
                    }
                }
                vec![warning(w)]
            }
            ScanEvent::ProviderIdentified { endpoint } => {
                st.totals.endpoints += 1;
                if endpoint.auth == AuthStatus::Required {
                    st.totals.auth_required += 1;
                }
                if matches!(endpoint.tls, TlsStatus::Failed { .. }) {
                    st.totals.tls_failed += 1;
                }
                vec![ScanEvent::ProviderIdentified { endpoint }]
            }
            ScanEvent::ModelFound { model } => {
                let url = model.endpoint.base_url.clone();
                let cost = retained_bytes(&model);
                if st.truncated.contains(&url) || st.totals.retained.saturating_add(cost) > self.cap
                {
                    // Nothing more is kept for this endpoint, and it is said once.
                    if !st.truncated.insert(url.clone()) {
                        return Vec::new();
                    }
                    let kept = st.kept.get(&url).copied().unwrap_or(0);
                    st.totals.warnings += 1;
                    tracing::warn!(%url, kept, "retained-results cap reached; models truncated");
                    return vec![warning(ScanWarning::ModelsTruncated { url, kept })];
                }
                st.totals.retained += cost;
                st.totals.models += 1;
                *st.kept.entry(url.clone()).or_default() += 1;
                st.costs.insert((url, model.card.id.clone()), cost);
                vec![ScanEvent::ModelFound { model }]
            }
            ScanEvent::ModelEnriched { model } => {
                let url = model.endpoint.base_url.clone();
                let key = (url.clone(), model.card.id.clone());
                // A model that was never emitted has nothing to replace.
                let Some(old) = st.costs.get(&key).copied() else {
                    return Vec::new();
                };
                let new = retained_bytes(&model);
                let delta = new.saturating_sub(old);
                if st.totals.retained.saturating_add(delta) > self.cap {
                    if !st.enrich_truncated.insert(url.clone()) {
                        return Vec::new();
                    }
                    let enriched = st.enriched.get(&url).copied().unwrap_or(0);
                    let remaining = st
                        .kept
                        .get(&url)
                        .copied()
                        .unwrap_or(0)
                        .saturating_sub(enriched);
                    st.totals.warnings += 1;
                    return vec![warning(ScanWarning::EnrichTruncated {
                        url,
                        enriched,
                        remaining,
                    })];
                }
                st.totals.retained += delta;
                st.costs.insert(key, new.max(old));
                *st.enriched.entry(url).or_default() += 1;
                vec![ScanEvent::ModelEnriched { model }]
            }
            ScanEvent::Progress(p) => {
                let now = Instant::now();
                let due = st
                    .last_progress
                    .get(&p.stage)
                    .is_none_or(|last| now.duration_since(*last) >= PROGRESS_INTERVAL);
                if !due {
                    return Vec::new();
                }
                st.last_progress.insert(p.stage, now);
                vec![ScanEvent::Progress(p)]
            }
            other => vec![other],
        }
    }
}

#[cfg(test)]
#[allow(clippy::indexing_slicing)]
mod tests {
    use super::*;
    use crate::event::Progress;
    use crate::model::tests::sample_model;

    fn found(id: &str, pad: usize) -> ScanEvent {
        let mut m = sample_model();
        m.card.id = id.to_owned();
        m.card.display_name = Some("x".repeat(pad));
        ScanEvent::ModelFound { model: m }
    }

    fn enriched(id: &str, pad: usize) -> ScanEvent {
        let ScanEvent::ModelFound { model } = found(id, pad) else {
            unreachable!()
        };
        ScanEvent::ModelEnriched { model }
    }

    fn kinds(events: &[ScanEvent]) -> Vec<&'static str> {
        events
            .iter()
            .map(|e| match e {
                ScanEvent::ModelFound { .. } => "found",
                ScanEvent::ModelEnriched { .. } => "enriched",
                ScanEvent::Warning(ScanWarning::ModelsTruncated { .. }) => "models_truncated",
                ScanEvent::Warning(ScanWarning::EnrichTruncated { .. }) => "enrich_truncated",
                ScanEvent::Progress(_) => "progress",
                _ => "other",
            })
            .collect()
    }

    #[test]
    fn every_warning_that_passes_the_ledger_is_sanitized() {
        let ledger = Ledger::new(1 << 20);
        let hostile = "bad\n\u{1b}[31mred\u{200b}";
        let sent = [
            ScanWarning::DnsFailed {
                name: hostile.into(),
                reason: hostile.into(),
            },
            ScanWarning::IcmpUnavailable {
                reason: hostile.into(),
            },
        ];
        for w in sent {
            let out = ledger.observe(ScanEvent::Warning(w));
            let [ScanEvent::Warning(clean)] = out.as_slice() else {
                panic!("{out:?}");
            };
            let text = format!("{clean}");
            assert!(
                !text.contains('\n') && !text.contains('\u{1b}') && !text.contains('\u{200b}'),
                "{text:?}"
            );
        }
        assert_eq!(ledger.totals().warnings, 2);
    }

    #[test]
    fn models_are_charged_and_stop_at_the_cap_with_one_warning() {
        let one = match found("a", 100) {
            ScanEvent::ModelFound { model } => retained_bytes(&model),
            _ => unreachable!(),
        };
        let ledger = Ledger::new(one * 3 + one / 2);
        let mut out = Vec::new();
        for i in 0..6 {
            out.extend(ledger.observe(found(&format!("m{i}"), 100)));
        }
        assert_eq!(
            kinds(&out),
            ["found", "found", "found", "models_truncated"],
            "three fit, then one warning and silence"
        );
        let totals = ledger.totals();
        assert_eq!(totals.models, 3);
        assert_eq!(totals.warnings, 1);
        assert!(totals.retained <= one * 3 + one / 2);
        match &out[3] {
            ScanEvent::Warning(ScanWarning::ModelsTruncated { kept, .. }) => assert_eq!(*kept, 3),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn the_retained_total_never_exceeds_the_cap_for_hostile_padding() {
        let cap = 64 * 1024;
        let ledger = Ledger::new(cap);
        for i in 0..500 {
            let _ = ledger.observe(found(&format!("m{i}"), 8 * 1024));
            assert!(ledger.totals().retained <= cap);
        }
        assert!(ledger.totals().models >= 1);
        assert!(ledger.totals().models < 20);
    }

    #[test]
    fn an_enriched_replacement_is_charged_by_its_delta() {
        let ledger = Ledger::new(1_000_000);
        let _ = ledger.observe(found("a", 100));
        let before = ledger.totals().retained;
        let out = ledger.observe(enriched("a", 300));
        assert_eq!(kinds(&out), ["enriched"]);
        assert_eq!(ledger.totals().retained, before + 200);
        // A same-size replacement costs nothing more.
        let _ = ledger.observe(enriched("a", 300));
        assert_eq!(ledger.totals().retained, before + 200);
    }

    #[test]
    fn a_replacement_that_does_not_fit_is_skipped_once_with_a_warning() {
        let ScanEvent::ModelFound { model } = found("a", 100) else {
            unreachable!()
        };
        let cost = retained_bytes(&model);
        let ledger = Ledger::new(cost + 50);
        assert_eq!(kinds(&ledger.observe(found("a", 100))), ["found"]);
        let out = ledger.observe(enriched("a", 1000));
        assert_eq!(kinds(&out), ["enrich_truncated"]);
        assert!(ledger.observe(enriched("a", 1000)).is_empty());
        assert_eq!(ledger.totals().retained, cost);
    }

    #[test]
    fn an_enrichment_of_a_model_that_was_never_emitted_is_dropped() {
        let ledger = Ledger::new(1_000_000);
        assert!(ledger.observe(enriched("ghost", 10)).is_empty());
        assert_eq!(ledger.totals().models, 0);
    }

    #[test]
    fn progress_is_limited_to_ten_per_second_per_stage() {
        let ledger = Ledger::new(1);
        let p = |stage| {
            ScanEvent::Progress(Progress {
                stage,
                done: 1,
                total: None,
            })
        };
        assert_eq!(
            kinds(&ledger.observe(p(Capability::PortSweep))),
            ["progress"]
        );
        assert!(ledger.observe(p(Capability::PortSweep)).is_empty());
        // Another stage has its own allowance.
        assert_eq!(
            kinds(&ledger.observe(p(Capability::Identify))),
            ["progress"]
        );
    }

    #[test]
    fn warnings_are_counted_and_cleaned() {
        let ledger = Ledger::new(1);
        let out = ledger.observe(ScanEvent::Warning(ScanWarning::HintsIgnored { count: 2 }));
        assert_eq!(out.len(), 1);
        assert_eq!(ledger.totals().warnings, 1);
    }
}
