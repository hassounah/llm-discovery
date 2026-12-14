//! The crate-private seam between the loop and the pool (D111, plan 2.1b). The loop calls `SlotSource`; the
//! single-slot stub below serves it until step 2.4b swaps in the real pool.

use std::sync::Arc;

use crate::config::Priority;
use crate::error::AgentError;
use crate::ids::BoxFuture;
use crate::pool::{ModelRequirements, ModelSlot, SlotTrust};

/// A reference to one slot of a pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SlotRef(usize);

impl SlotRef {
    pub(crate) fn new(index: usize) -> Self {
        Self(index)
    }

    pub(crate) fn index(self) -> usize {
        self.0
    }
}

/// What a model call came to, for the pool's health tracking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))] // reported by the loop in step 2.2
pub(crate) enum Outcome {
    /// The call worked.
    Success,
    /// The call failed in a way that counts against the slot.
    Failure,
    /// The server rejected the credentials.
    AuthFailure,
}

/// The right to make one call to a slot's origin. Dropping it frees the permit.
#[derive(Debug)]
#[cfg_attr(not(test), allow(dead_code))] // acquired by the loop in step 2.2
pub(crate) struct Permit {
    _guard: Option<tokio::sync::OwnedSemaphorePermit>,
}

#[cfg_attr(not(test), allow(dead_code))]
impl Permit {
    /// A permit that holds nothing (the single-slot stub does not limit).
    pub(crate) fn unlimited() -> Self {
        Self { _guard: None }
    }

    /// A permit that holds `guard` until it is dropped (tests of the stream pump use it; the real limiter
    /// of step 2.4 builds its permits the same way).
    pub(crate) fn holding(guard: tokio::sync::OwnedSemaphorePermit) -> Self {
        Self {
            _guard: Some(guard),
        }
    }
}

/// What the loop needs from a pool.
#[cfg_attr(not(test), allow(dead_code))] // `acquire` and `report` are called by the loop in step 2.2
pub(crate) trait SlotSource: Send + Sync {
    /// The acceptable slots for `need`, best first.
    fn select(&self, need: &ModelRequirements) -> Vec<SlotRef>;
    /// Waits for the right to call `slot`. Errors only when the pool is closed.
    fn acquire<'a>(
        &'a self,
        slot: SlotRef,
        priority: Priority,
    ) -> BoxFuture<'a, Result<Permit, AgentError>>;
    /// Reports how a call to `slot` went.
    fn report(&self, slot: SlotRef, outcome: Outcome);
}

/// The stub: every trusted slot is acceptable in order, permits are unlimited, reports are ignored.
pub(crate) struct SingleSlot {
    slots: Arc<Vec<ModelSlot>>,
}

impl SingleSlot {
    pub(crate) fn new(slots: Arc<Vec<ModelSlot>>) -> Self {
        Self { slots }
    }
}

impl SlotSource for SingleSlot {
    fn select(&self, _need: &ModelRequirements) -> Vec<SlotRef> {
        self.slots
            .iter()
            .enumerate()
            .filter(|(_, slot)| slot.trust == SlotTrust::Trusted)
            .map(|(index, _)| SlotRef::new(index))
            .collect()
    }

    fn acquire<'a>(
        &'a self,
        _slot: SlotRef,
        _priority: Priority,
    ) -> BoxFuture<'a, Result<Permit, AgentError>> {
        Box::pin(std::future::ready(Ok(Permit::unlimited())))
    }

    fn report(&self, _slot: SlotRef, _outcome: Outcome) {}
}

#[cfg(test)]
mod tests {
    use llm_discovery_client::mock::MockChatModel;

    use super::*;
    use crate::pool::ModelPool;

    #[tokio::test]
    async fn the_stub_selects_trusted_slots_and_never_blocks() {
        let pool = ModelPool::single(MockChatModel::new("m"));
        let source = pool.source();
        let ranked = source.select(&ModelRequirements::default());
        assert_eq!(ranked, vec![SlotRef::new(0)]);
        assert_eq!(pool.slot(&ranked[0]).unwrap().info().model_id, "m");
        let permit = source.acquire(ranked[0], Priority::Interactive).await;
        assert!(permit.is_ok());
        source.report(ranked[0], Outcome::Success);
        source.report(ranked[0], Outcome::Failure);
        source.report(ranked[0], Outcome::AuthFailure);
    }

    #[test]
    fn a_quarantined_slot_is_not_selected() {
        let model: Arc<dyn llm_discovery_client::ChatModel> = Arc::new(MockChatModel::new("m"));
        let slots = Arc::new(vec![
            ModelSlot::new(model, None).with_trust(SlotTrust::Quarantined),
        ]);
        assert!(
            SingleSlot::new(slots)
                .select(&ModelRequirements::default())
                .is_empty()
        );
    }
}
