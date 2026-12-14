//! Health (D108) and the real `SlotSource` of a pool built with the builder (D32, D34, D83).
//!
//! A slot that used up its retries on an error that moves the turn on rests for `FallbackPolicy.cooldown`:
//! it ranks after every healthy slot and is still used when nothing healthy remains. A success ends the rest.
//! The state is shared by the clones of a pool.

use std::sync::Arc;

use tokio::time::Instant;

use super::ModelRequirements;
use super::iface::{
    Outcome, Permit, RefreshBounds, RefreshReport, SelectScope, SlotRef, SlotSource,
};
use super::select;
use super::state::{PoolState, slot_origin};
use crate::config::Priority;
use crate::error::AgentError;
use crate::ids::BoxFuture;
use llm_discovery_client::ModelInfo;

impl PoolState {
    /// Notes how a call to `slot` went.
    pub(crate) fn record(&self, slot: SlotRef, outcome: Outcome) {
        let mut cooling = self.cooling();
        match outcome {
            Outcome::Success => {
                cooling.remove(&slot.index());
            }
            Outcome::Exhausted { cooldown } => {
                cooling.insert(slot.index(), Instant::now() + cooldown);
            }
            Outcome::Failure | Outcome::AuthFailure => {}
        }
    }

    /// Whether `slot` is resting now.
    #[cfg(test)]
    pub(crate) fn is_resting(&self, slot: SlotRef) -> bool {
        let now = Instant::now();
        self.cooling()
            .get(&slot.index())
            .is_some_and(|until| *until > now)
    }
}

/// The real source behind a built pool (step 2.4b swaps it in for the single-slot stub).
pub(crate) struct PoolSource {
    state: Arc<PoolState>,
}

impl PoolSource {
    pub(crate) fn new(state: Arc<PoolState>) -> Self {
        Self { state }
    }
}

impl SlotSource for PoolSource {
    fn select(&self, need: &ModelRequirements) -> Vec<SlotRef> {
        select::rank(&self.state, need, &SelectScope::default())
    }

    fn select_scoped(&self, need: &ModelRequirements, scope: &SelectScope<'_>) -> Vec<SlotRef> {
        select::rank(&self.state, need, scope)
    }

    fn acquire<'a>(
        &'a self,
        slot: SlotRef,
        priority: Priority,
    ) -> BoxFuture<'a, Result<Permit, AgentError>> {
        let Some(slot) = self.state.slot(slot.index()) else {
            return Box::pin(std::future::ready(Err(AgentError::internal(
                "the pool lost a selected slot",
            ))));
        };
        let origin = slot_origin(&slot);
        let limits = self.state.limits.clone();
        Box::pin(async move {
            let permit = limits.acquire(origin.as_ref(), priority).await;
            Ok(Permit::from_limit(permit))
        })
    }

    fn report(&self, slot: SlotRef, outcome: Outcome) {
        self.state.record(slot, outcome);
    }

    fn refresh<'a>(
        &'a self,
        exhausted: &'a [ModelInfo],
        bounds: RefreshBounds<'a>,
    ) -> BoxFuture<'a, RefreshReport> {
        Box::pin(self.state.refresh(exhausted, bounds))
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use llm_discovery_client::ChatModel;
    use llm_discovery_client::mock::MockChatModel;

    use super::*;
    use crate::pool::ModelSlot;
    use crate::pool::state::test_info;

    fn slot_at(origin: &str) -> ModelSlot {
        let info = test_info("m", Some(origin));
        ModelSlot::new(
            Arc::new(MockChatModel::new("m").with_info(info)) as Arc<dyn ChatModel>,
            None,
        )
    }

    #[tokio::test(start_paused = true)]
    async fn exhaustion_starts_a_cooldown_that_a_success_ends() {
        let state = PoolState::for_tests(vec![slot_at("http://h:1/")]);
        let first = SlotRef::new(0);
        state.record(first, Outcome::Failure);
        state.record(first, Outcome::AuthFailure);
        assert!(!state.is_resting(first), "only exhaustion rests a slot");
        state.record(
            first,
            Outcome::Exhausted {
                cooldown: Duration::from_secs(30),
            },
        );
        assert!(state.is_resting(first));
        tokio::time::advance(Duration::from_secs(29)).await;
        assert!(state.is_resting(first));
        tokio::time::advance(Duration::from_secs(2)).await;
        assert!(!state.is_resting(first), "30 s passed");
        state.record(
            first,
            Outcome::Exhausted {
                cooldown: Duration::from_secs(30),
            },
        );
        state.record(first, Outcome::Success);
        assert!(!state.is_resting(first), "a success ends it");
    }

    #[tokio::test]
    async fn the_real_source_serializes_calls_to_one_origin_and_reports() {
        let state = Arc::new(PoolState::for_tests(vec![
            slot_at("http://h:1/"),
            slot_at("http://h:1/other"),
            slot_at("http://elsewhere:1/"),
        ]));
        let source = PoolSource::new(Arc::clone(&state));
        let ranked = source.select(&ModelRequirements::default());
        assert_eq!(ranked.len(), 3);
        let held = source
            .acquire(ranked[0], Priority::Interactive)
            .await
            .unwrap();
        // the same origin (a path does not matter) waits; another origin does not
        let mut same = source.acquire(ranked[1], Priority::Interactive);
        let poll = std::future::poll_fn(|cx| std::task::Poll::Ready(same.as_mut().poll(cx))).await;
        assert!(poll.is_pending());
        let other = source.acquire(ranked[2], Priority::Interactive).await;
        assert!(other.is_ok());
        drop(held);
        assert!(same.await.is_ok());
        let missing = source.acquire(SlotRef::new(9), Priority::Interactive).await;
        assert!(matches!(missing, Err(AgentError::Internal { .. })));
        source.report(
            ranked[0],
            Outcome::Exhausted {
                cooldown: Duration::from_secs(5),
            },
        );
        assert!(state.is_resting(ranked[0]));
    }

    #[tokio::test(start_paused = true)]
    async fn clones_of_a_pool_share_health_and_slots() {
        let model: Arc<dyn ChatModel> = Arc::new(MockChatModel::new("m"));
        let pool = crate::pool::ModelPool::builder()
            .model(Arc::clone(&model), None)
            .model(model, None)
            .build()
            .unwrap();
        let clone = pool.clone();
        let first = SlotRef::new(0);
        pool.source().report(
            first,
            Outcome::Exhausted {
                cooldown: Duration::from_secs(30),
            },
        );
        let need = ModelRequirements::default();
        let seen = |p: &crate::pool::ModelPool| p.source().select(&need);
        assert_eq!(seen(&clone), vec![SlotRef::new(1), first]);
        assert_eq!(seen(&pool), seen(&clone));
    }

    #[tokio::test]
    async fn a_slot_with_no_known_origin_is_not_limited() {
        let model: Arc<dyn ChatModel> = Arc::new(MockChatModel::new("m"));
        let state = Arc::new(PoolState::for_tests(vec![ModelSlot::new(model, None)]));
        let source = PoolSource::new(state);
        let first = source.acquire(SlotRef::new(0), Priority::Interactive).await;
        let second = source.acquire(SlotRef::new(0), Priority::Interactive).await;
        assert!(first.is_ok() && second.is_ok());
    }
}
