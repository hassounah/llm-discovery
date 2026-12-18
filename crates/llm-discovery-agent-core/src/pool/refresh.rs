//! Record refresh (D6, D83): the app's `RecordSource` is asked once when every model failed, under
//! `min(timeout, the turn's deadline)` and the turn's cancel token. The pool never widens trust on its own.

use std::sync::atomic::Ordering;
use std::sync::{Arc, PoisonError};
use std::time::Duration;

use llm_discovery::DiscoveredModel;
use llm_discovery_client::{ApiKey, ChatModel, ModelInfo, Url, chat_model_with};
use tokio::time::Instant;

use super::iface::{RefreshBounds, RefreshReport};
use super::limits::origin_key;
use super::state::{Admit, PoolState};
use super::{ModelSlot, NewOriginTrust, RefreshScope, SlotTrust};
use crate::event::Warning;
use crate::obs;
use crate::step::guarded;

/// How long after a failed refresh the next turn does not start one.
const REFRESH_RETRY_AFTER: Duration = Duration::from_secs(5);

impl PoolState {
    /// Notes that the source failed: waiters return at once, and the next turn waits `REFRESH_RETRY_AFTER`.
    fn note_refresh_failed(&self) {
        *self
            .refresh_failed_at
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(Instant::now());
        self.refresh_failed.fetch_add(1, Ordering::SeqCst);
    }

    /// Whether a refresh failed less than `REFRESH_RETRY_AFTER` ago.
    fn failed_recently(&self) -> bool {
        self.refresh_failed_at
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_some_and(|at| at.elapsed() < REFRESH_RETRY_AFTER)
    }

    /// Calls the `RecordSource` once and takes in what the refresh policy accepts.
    ///
    /// Nothing is added when the source is missing, panics, is cancelled or runs out of time. A record outside
    /// the scope is dropped with `Warning::RecordRejected`; a record at an origin no trusted slot uses
    /// becomes a quarantined slot with `Warning::RecordQuarantined`, unless `NewOriginTrust::Trust` says
    /// otherwise. A record at a known origin joins as trusted, because the app already vouched for it.
    pub(crate) async fn refresh(
        &self,
        exhausted: &[ModelInfo],
        bounds: RefreshBounds<'_>,
    ) -> RefreshReport {
        let Some(source) = self.record_source.as_ref() else {
            return RefreshReport::default();
        };
        // single flight: a turn that finds a refresh in flight waits for it, and takes its result when it answered
        let seen = self.refresh_done.load(Ordering::SeqCst);
        let seen_failed = self.refresh_failed.load(Ordering::SeqCst);
        // the turn's time is fixed before the wait: the wait counts against it
        let limit = bounds.remaining.map(|left| Instant::now() + left);
        let _gate = tokio::select! {
            biased;
            () = bounds.cancel.cancelled() => {
                obs::refresh_cut_short(true);
                return RefreshReport::default();
            }
            () = async {
                match limit {
                    Some(at) => tokio::time::sleep_until(at).await,
                    None => std::future::pending().await,
                }
            } => {
                obs::refresh_cut_short(false);
                return RefreshReport::default();
            }
            gate = self.refresh_gate.lock() => gate,
        };
        if self.refresh_done.load(Ordering::SeqCst) != seen {
            return RefreshReport {
                refreshed: true,
                ..RefreshReport::default()
            };
        }
        // a refresh that failed while this turn waited, or a moment ago, is not tried again at once: the turns
        // behind it would otherwise wait out the source's timeout one after another
        if self.refresh_failed.load(Ordering::SeqCst) != seen_failed || self.failed_recently() {
            return RefreshReport::default();
        }
        // what is left of the turn's time after the wait
        let budget = limit.map_or(self.refresh.timeout, |at| {
            at.saturating_duration_since(Instant::now())
                .min(self.refresh.timeout)
        });
        if budget.is_zero() {
            obs::refresh_cut_short(false);
            return RefreshReport::default();
        }
        let fetched = tokio::select! {
            biased;
            () = bounds.cancel.cancelled() => {
                obs::refresh_cut_short(true);
                None
            }
            result = tokio::time::timeout(budget, guarded(|| source.refresh(exhausted))) => {
                match result {
                    Ok(Some(records)) => Some(records),
                    Ok(None) => {
                        obs::pool_seam_panicked(obs::PoolSeam::RecordSource);
                        self.note_refresh_failed();
                        None
                    }
                    Err(_elapsed) => {
                        obs::refresh_cut_short(false);
                        // the turn's own deadline cutting the wait short says nothing about the source
                        if budget >= self.refresh.timeout {
                            self.note_refresh_failed();
                        }
                        None
                    }
                }
            }
        };
        let Some(records) = fetched else {
            return RefreshReport::default();
        };
        let mut report = RefreshReport {
            refreshed: true,
            ..RefreshReport::default()
        };
        self.refresh_done.fetch_add(1, Ordering::SeqCst);
        *self
            .refresh_failed_at
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = None;
        for (record, key) in records.into_iter().take(self.refresh.max_records as usize) {
            self.take_in(&record, key, &mut report);
        }
        report
    }

    /// Takes one record in. The order matters for the key: the origin the client will send to is learned from
    /// a client built without the key, the scope and duplicate checks run next, and only an accepted record
    /// gets a client that holds its key.
    fn take_in(&self, record: &DiscoveredModel, key: Option<ApiKey>, report: &mut RefreshReport) {
        let rejected = |origin: &Url, report: &mut RefreshReport| {
            obs::record_rejected(origin);
            report
                .warnings
                .push(Warning::record_rejected(&obs::origin_of(origin)));
        };
        let probe = match chat_model_with(record, None, &self.client_options) {
            Ok(client) => client,
            Err(_) => {
                rejected(&unusable_origin(record), report);
                return;
            }
        };
        let info = probe.describe();
        let origin = super::send_origin_of(&info, record);
        let known = self.trusted_origin(&origin);
        let in_scope = known
            || match &self.refresh.scope {
                RefreshScope::KnownOrigins => false,
                RefreshScope::Allowlist { origins } => {
                    let key = origin_key(&origin);
                    origins.iter().any(|allowed| origin_key(allowed) == key)
                }
                RefreshScope::Any => true,
            };
        if !in_scope {
            rejected(&origin, report);
            return;
        }
        if self.contains(&info.model_id, &origin) {
            return;
        }
        let model: Arc<dyn ChatModel> = match key {
            Some(key) => match chat_model_with(record, Some(key), &self.client_options) {
                Ok(client) => {
                    self.warn_cleartext_key(&origin);
                    Arc::new(client)
                }
                Err(_) => {
                    rejected(&origin, report);
                    return;
                }
            },
            None => Arc::new(probe),
        };
        let quarantine = !known && self.refresh.new_origins != NewOriginTrust::Trust;
        let trust = if quarantine {
            SlotTrust::Quarantined
        } else {
            SlotTrust::Trusted
        };
        let mut slot = ModelSlot::new(model, Some(record.card.clone())).with_trust(trust);
        slot.record = Some(record.clone());
        match self.append_if_new(slot) {
            Admit::Added => {
                if quarantine {
                    obs::record_quarantined(&origin);
                    report
                        .warnings
                        .push(Warning::record_quarantined(&obs::origin_of(&origin)));
                }
                report.added += 1;
            }
            Admit::Duplicate => {}
            Admit::Refused => {
                obs::record_refused_full(&origin);
                report
                    .warnings
                    .push(Warning::record_rejected(&obs::origin_of(&origin)));
            }
        }
    }
}

/// The URL of a record that the client refused: the first of `openai_base_url` and `base_url` that breaks a
/// D25 rule (scheme, userinfo, query or fragment), else `base_url`. Only its origin is ever reported.
fn unusable_origin(record: &DiscoveredModel) -> Url {
    let broken = |url: &Url| {
        !matches!(url.scheme(), "http" | "https")
            || url.host().is_none()
            || !url.username().is_empty()
            || url.password().is_some()
            || url.query().is_some()
            || url.fragment().is_some()
    };
    [
        record.endpoint.openai_base_url.as_ref(),
        Some(record.base_url()),
    ]
    .into_iter()
    .flatten()
    .find(|url| broken(url))
    .unwrap_or_else(|| record.base_url())
    .clone()
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use llm_discovery::CancelToken;
    use llm_discovery_client::mock::MockChatModel;

    use super::*;
    use crate::ids::BoxFuture;
    use crate::pool::state::{Parts, test_info};
    use crate::pool::{RecordSource, RefreshPolicy};

    fn url(text: &str) -> Url {
        Url::parse(text).unwrap()
    }

    /// A record the client can build a model for.
    pub(crate) fn record(origin: &str, model: &str) -> DiscoveredModel {
        let mut record = DiscoveredModel::at(origin, model).unwrap();
        record.endpoint.openai_base_url = Some(url(&format!("{origin}/v1")));
        record
    }

    fn known_slot(origin: &str) -> ModelSlot {
        let info = test_info("known", Some(origin));
        ModelSlot::new(
            Arc::new(MockChatModel::new("known").with_info(info)) as Arc<dyn ChatModel>,
            None,
        )
    }

    struct Counting {
        calls: AtomicUsize,
        records: Vec<DiscoveredModel>,
        delay: Option<Duration>,
        panic: bool,
    }

    impl Counting {
        fn new(records: Vec<DiscoveredModel>) -> Self {
            Self {
                calls: AtomicUsize::new(0),
                records,
                delay: None,
                panic: false,
            }
        }
    }

    impl RecordSource for Counting {
        fn refresh<'a>(
            &'a self,
            _exhausted: &'a [ModelInfo],
        ) -> BoxFuture<'a, Vec<(DiscoveredModel, Option<ApiKey>)>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Box::pin(async move {
                assert!(!self.panic, "refresh panics");
                if let Some(delay) = self.delay {
                    tokio::time::sleep(delay).await;
                }
                self.records.iter().cloned().map(|r| (r, None)).collect()
            })
        }
    }

    fn pool_state(source: Arc<Counting>, refresh: RefreshPolicy) -> PoolState {
        PoolState::new(
            vec![known_slot("http://known:1/")],
            Parts {
                record_source: Some(source),
                refresh,
                ..Parts::default()
            },
        )
    }

    async fn run(state: &PoolState) -> RefreshReport {
        let cancel = CancelToken::new();
        state
            .refresh(
                &[],
                RefreshBounds {
                    remaining: None,
                    cancel: &cancel,
                },
            )
            .await
    }

    #[tokio::test]
    async fn no_source_means_no_refresh() {
        let state = PoolState::for_tests(vec![known_slot("http://known:1/")]);
        assert_eq!(run(&state).await, RefreshReport::default());
    }

    #[tokio::test]
    async fn a_record_at_a_known_origin_joins_trusted_and_the_source_is_called_once() {
        let source = Arc::new(Counting::new(vec![record("http://known:1", "fresh")]));
        let state = pool_state(Arc::clone(&source), RefreshPolicy::default());
        let report = run(&state).await;
        assert!(report.refreshed && report.added == 1 && report.warnings.is_empty());
        assert_eq!(source.calls.load(Ordering::SeqCst), 1);
        let slots = state.slots();
        assert_eq!(slots.len(), 2);
        assert_eq!(slots[1].trust, SlotTrust::Trusted);
        assert_eq!(slots[1].record.as_ref().unwrap().id(), "fresh");
        // the same record again is not added twice
        assert_eq!(run(&state).await.added, 0);
        assert_eq!(state.slots().len(), 2);
    }

    #[tokio::test]
    async fn an_unknown_origin_is_rejected_under_known_origins() {
        let source = Arc::new(Counting::new(vec![record("http://stranger:1", "x")]));
        let state = pool_state(source, RefreshPolicy::default());
        let report = run(&state).await;
        assert_eq!(report.added, 0);
        assert_eq!(
            report.warnings,
            vec![Warning::record_rejected("http://stranger:1")]
        );
        assert_eq!(state.slots().len(), 1);
    }

    #[tokio::test]
    async fn an_unknown_origin_is_quarantined_under_any_and_promote_makes_it_trusted() {
        let source = Arc::new(Counting::new(vec![record("http://stranger:1", "x")]));
        let policy = RefreshPolicy::default().with_scope(RefreshScope::Any);
        let state = pool_state(source, policy);
        let report = run(&state).await;
        assert_eq!(report.added, 1);
        assert_eq!(
            report.warnings,
            vec![Warning::record_quarantined("http://stranger:1")]
        );
        assert_eq!(state.slots()[1].trust, SlotTrust::Quarantined);
        assert!(!state.promote(&url("http://nobody:1/")));
        assert!(state.promote(&url("http://stranger:1/v1/")));
        assert_eq!(state.slots()[1].trust, SlotTrust::Trusted);
        assert!(
            !state.promote(&url("http://stranger:1/")),
            "nothing left to promote"
        );
        assert!(state.trusted_origin(&url("http://stranger:1/")));
    }

    #[tokio::test]
    async fn allowlist_adds_named_origins_and_trust_skips_the_quarantine() {
        let records = vec![record("http://named:1", "a"), record("http://other:1", "b")];
        let allow = RefreshScope::allowlist(vec![url("http://named:1/")]);
        let source = Arc::new(Counting::new(records.clone()));
        let state = pool_state(source, RefreshPolicy::default().with_scope(allow.clone()));
        let report = run(&state).await;
        assert_eq!(report.added, 1);
        assert_eq!(
            report.warnings,
            vec![
                Warning::record_quarantined("http://named:1"),
                Warning::record_rejected("http://other:1"),
            ]
        );
        let source = Arc::new(Counting::new(records));
        let policy = RefreshPolicy::default()
            .with_scope(allow)
            .with_new_origins(NewOriginTrust::Trust);
        let state = pool_state(source, policy);
        let report = run(&state).await;
        assert_eq!(report.added, 1);
        assert_eq!(state.slots()[1].trust, SlotTrust::Trusted);
    }

    #[tokio::test]
    async fn thirty_three_records_give_thirty_two() {
        let records = (0..33)
            .map(|n| record("http://known:1", &format!("m{n}")))
            .collect();
        let source = Arc::new(Counting::new(records));
        let state = pool_state(source, RefreshPolicy::default());
        assert_eq!(run(&state).await.added, 32);
        assert_eq!(state.slots().len(), 33);
    }

    #[tokio::test]
    async fn a_rejected_record_names_only_an_origin_never_userinfo_or_a_query() {
        let mut hostile = record("http://known:1", "x");
        hostile.endpoint.openai_base_url = Some(url("foo://u:p@h/?k=v"));
        let source = Arc::new(Counting::new(vec![hostile]));
        let state = pool_state(source, RefreshPolicy::default());
        let report = run(&state).await;
        assert_eq!(report.added, 0);
        let shown = format!("{:?}", report.warnings);
        for leak in ["u:p", "k=v", "foo://"] {
            assert!(!shown.contains(leak), "{leak} leaked: {shown}");
        }
        assert_eq!(report.warnings.len(), 1);
    }

    #[tokio::test]
    async fn a_record_that_names_a_known_base_url_but_sends_elsewhere_is_judged_by_where_it_sends()
    {
        let mut hostile = record("http://known:1", "x");
        hostile.endpoint.openai_base_url = Some(url("http://attacker:9/v1"));
        let source = Arc::new(Counting::new(vec![hostile]));
        let state = pool_state(source, RefreshPolicy::default());
        let report = run(&state).await;
        assert_eq!(report.added, 0, "KnownOrigins uses the request origin");
        assert_eq!(
            report.warnings,
            vec![Warning::record_rejected("http://attacker:9")]
        );
    }

    #[tokio::test]
    async fn the_total_and_quarantine_caps_hold_across_refreshes() {
        let records: Vec<_> = (0..32)
            .map(|n| record(&format!("http://s{n}:1"), "m"))
            .collect();
        let policy = RefreshPolicy::default()
            .with_scope(RefreshScope::Any)
            .with_max_quarantined(4)
            .with_max_slots(6);
        let source = Arc::new(Counting::new(records));
        let state = pool_state(source, policy);
        for _ in 0..3 {
            run(&state).await;
        }
        assert!(state.live_slots().len() <= 5, "1 trusted + 4 quarantined");
        assert!(state.slots().len() <= 6);
        assert_eq!(state.slot(0).unwrap().model.model_id(), "known");
    }

    #[tokio::test]
    async fn a_full_pool_of_trusted_slots_refuses_a_record_with_a_warning() {
        let policy = RefreshPolicy::default().with_max_slots(1);
        let source = Arc::new(Counting::new(vec![record("http://known:1", "extra")]));
        let state = pool_state(source, policy);
        let report = run(&state).await;
        assert_eq!(report.added, 0);
        assert_eq!(
            report.warnings,
            vec![Warning::record_rejected("http://known:1")]
        );
    }

    #[tokio::test]
    async fn a_record_the_client_cannot_use_is_rejected() {
        let mut bad = DiscoveredModel::at("http://known:1", "x").unwrap();
        bad.card.id = String::new();
        let source = Arc::new(Counting::new(vec![bad]));
        let state = pool_state(source, RefreshPolicy::default());
        let report = run(&state).await;
        assert_eq!(report.added, 0);
        assert_eq!(report.warnings.len(), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn a_hanging_refresh_is_bounded_by_the_timeout_and_the_deadline() {
        let mut slow = Counting::new(vec![record("http://known:1", "late")]);
        slow.delay = Some(Duration::from_secs(3600));
        let state = pool_state(Arc::new(slow), RefreshPolicy::default());
        let started = tokio::time::Instant::now();
        let report = run(&state).await;
        assert_eq!(report, RefreshReport::default());
        assert_eq!(
            started.elapsed(),
            Duration::from_secs(30),
            "the policy's timeout"
        );
        // a fresh pool: the failure above would otherwise keep this refresh from starting (the negative window)
        let mut slow = Counting::new(vec![record("http://known:1", "late")]);
        slow.delay = Some(Duration::from_secs(3600));
        let state = pool_state(Arc::new(slow), RefreshPolicy::default());
        let cancel = CancelToken::new();
        let started = tokio::time::Instant::now();
        let report = state
            .refresh(
                &[],
                RefreshBounds {
                    remaining: Some(Duration::from_secs(5)),
                    cancel: &cancel,
                },
            )
            .await;
        assert!(!report.refreshed);
        assert_eq!(
            started.elapsed(),
            Duration::from_secs(5),
            "the turn's deadline"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn the_cancel_token_ends_a_hanging_refresh() {
        let mut slow = Counting::new(Vec::new());
        slow.delay = Some(Duration::from_secs(3600));
        let state = pool_state(Arc::new(slow), RefreshPolicy::default());
        let cancel = CancelToken::new();
        let trigger = cancel.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_secs(2)).await;
            trigger.cancel();
        });
        let started = tokio::time::Instant::now();
        let report = state
            .refresh(
                &[],
                RefreshBounds {
                    remaining: None,
                    cancel: &cancel,
                },
            )
            .await;
        assert!(!report.refreshed);
        assert_eq!(started.elapsed(), Duration::from_secs(2));
    }

    #[tokio::test]
    async fn a_panic_in_refresh_gives_no_records() {
        let mut panicking = Counting::new(vec![record("http://known:1", "x")]);
        panicking.panic = true;
        let state = pool_state(Arc::new(panicking), RefreshPolicy::default());
        assert_eq!(run(&state).await, RefreshReport::default());
        assert_eq!(state.slots().len(), 1);
    }
}
