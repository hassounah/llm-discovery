//! Record refresh (D6, D83): the app's `RecordSource` is asked once when every model failed, under
//! `min(timeout, the turn's deadline)` and the turn's cancel token. The pool never widens trust on its own.

use std::sync::Arc;

use llm_discovery::DiscoveredModel;
use llm_discovery_client::{ApiKey, ChatModel, ModelInfo, Url, chat_model_with};

use super::iface::{RefreshBounds, RefreshReport};
use super::limits::origin_key;
use super::state::{PoolState, slot_origin};
use super::{ModelSlot, NewOriginTrust, RefreshScope, SlotTrust};
use crate::event::Warning;
use crate::obs;
use crate::step::guarded;

impl PoolState {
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
        let budget = bounds
            .remaining
            .map_or(self.refresh.timeout, |left| left.min(self.refresh.timeout));
        let fetched = tokio::select! {
            biased;
            () = bounds.cancel.cancelled() => None,
            result = tokio::time::timeout(budget, guarded(|| source.refresh(exhausted))) => {
                match result {
                    Ok(Some(records)) => Some(records),
                    Ok(None) => {
                        obs::pool_seam_panicked(obs::PoolSeam::RecordSource);
                        None
                    }
                    Err(_elapsed) => None,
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
        for (record, key) in records.into_iter().take(self.refresh.max_records as usize) {
            self.take_in(&record, key, &mut report);
        }
        report
    }

    fn take_in(&self, record: &DiscoveredModel, key: Option<ApiKey>, report: &mut RefreshReport) {
        let rejected = |origin: &Url, report: &mut RefreshReport| {
            obs::record_rejected(origin);
            report
                .warnings
                .push(Warning::record_rejected(&origin_key(origin)));
        };
        let client = match chat_model_with(record, key, &self.client_options) {
            Ok(client) => client,
            Err(_) => {
                rejected(record.base_url(), report);
                return;
            }
        };
        let model: Arc<dyn ChatModel> = Arc::new(client);
        let info = model.describe();
        let origin = info
            .origin
            .clone()
            .unwrap_or_else(|| record.base_url().clone());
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
        let duplicate = self.slots().iter().any(|slot| {
            slot.model.model_id() == info.model_id
                && slot_origin(slot).is_some_and(|o| origin_key(&o) == origin_key(&origin))
        });
        if duplicate {
            return;
        }
        let trust = if known || self.refresh.new_origins == NewOriginTrust::Trust {
            SlotTrust::Trusted
        } else {
            obs::record_quarantined(&origin);
            report
                .warnings
                .push(Warning::record_quarantined(&origin_key(&origin)));
            SlotTrust::Quarantined
        };
        let mut slot = ModelSlot::new(model, Some(record.card.clone())).with_trust(trust);
        slot.record = Some(record.clone());
        self.append(vec![slot]);
        report.added += 1;
    }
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
