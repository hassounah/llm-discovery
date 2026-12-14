//! The crate-private seam between the loop and the pool (D111, plan 2.1b, extended in 2.4). The loop calls
//! `SlotSource`; the single-slot stub below serves it until step 2.4b swaps in the real pool (`health.rs`).

use std::sync::Arc;
use std::time::Duration;

use llm_discovery::CancelToken;
use llm_discovery_client::ModelInfo;

use super::limits::LimitPermit;
use super::state::PoolState;
use super::{ModelRequirements, ModelSlot, SlotTier, SlotTrust};
use crate::config::Priority;
use crate::error::AgentError;
use crate::event::Warning;
use crate::ids::BoxFuture;

/// A reference to one slot of a pool. A pool only ever appends slots, so a reference stays valid (D83).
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
    /// The call worked: the slot's cool-down ends (D108).
    Success,
    /// The call failed in a way that does not count against the slot (config, unsupported, overflow).
    Failure,
    /// The server rejected the credentials. Not a cool-down by itself; the loop reports `Exhausted` when
    /// `FallbackPolicy::on_auth` moves on.
    AuthFailure,
    /// The slot used up its retries on an error that moves the turn on: it rests for `cooldown` (D108).
    Exhausted {
        /// `FallbackPolicy.cooldown`.
        cooldown: Duration,
    },
}

/// What a turn may not use: slots it already tried, and, with `same_tier_only`, other tiers (D32, D83).
#[derive(Debug, Clone, Copy, Default)]
#[cfg_attr(not(test), allow(dead_code))] // used by the loop in step 2.4b
pub(crate) struct SelectScope<'a> {
    /// Slots the turn has already tried.
    pub(crate) exclude: &'a [SlotRef],
    /// With `Some`, only slots of this tier are acceptable (`None` inside is the untiered group).
    pub(crate) tier: Option<&'a Option<SlotTier>>,
}

/// How long a refresh may take and what ends it (D83).
#[derive(Debug, Clone, Copy)]
#[cfg_attr(not(test), allow(dead_code))] // used by the loop in step 2.4b
pub(crate) struct RefreshBounds<'a> {
    /// What is left of the turn's deadline.
    pub(crate) remaining: Option<Duration>,
    /// The turn's cancel token.
    pub(crate) cancel: &'a CancelToken,
}

/// What a refresh did.
#[derive(Debug, Clone, Default, PartialEq)]
#[cfg_attr(not(test), allow(dead_code))] // used by the loop in step 2.4b
pub(crate) struct RefreshReport {
    /// The source answered (the loop emits `ModelPoolRefreshed` and retries the step once).
    pub(crate) refreshed: bool,
    /// How many slots were added.
    pub(crate) added: u32,
    /// `RecordRejected` and `RecordQuarantined`, for the turn's event stream.
    pub(crate) warnings: Vec<Warning>,
}

enum Guard {
    Semaphore(#[allow(dead_code)] tokio::sync::OwnedSemaphorePermit),
    Origin(#[allow(dead_code)] LimitPermit),
}

impl std::fmt::Debug for Guard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Semaphore(_) => "Semaphore",
            Self::Origin(_) => "Origin",
        })
    }
}

/// The right to make one call to a slot's origin. Dropping it frees the permit.
#[derive(Debug)]
#[cfg_attr(not(test), allow(dead_code))] // acquired by the loop in step 2.2
pub(crate) struct Permit {
    _guard: Option<Guard>,
}

#[cfg_attr(not(test), allow(dead_code))]
impl Permit {
    /// A permit that holds nothing (the single-slot stub does not limit).
    pub(crate) fn unlimited() -> Self {
        Self { _guard: None }
    }

    /// A permit that holds `guard` until it is dropped (tests of the stream pump use it).
    pub(crate) fn holding(guard: tokio::sync::OwnedSemaphorePermit) -> Self {
        Self {
            _guard: Some(Guard::Semaphore(guard)),
        }
    }

    /// A permit of an origin's limiter (D34, D94).
    pub(super) fn from_limit(permit: LimitPermit) -> Self {
        Self {
            _guard: Some(Guard::Origin(permit)),
        }
    }
}

/// What the loop needs from a pool.
#[cfg_attr(not(test), allow(dead_code))] // `acquire` and `report` are called by the loop in step 2.2
pub(crate) trait SlotSource: Send + Sync {
    /// The acceptable slots for `need`, best first.
    fn select(&self, need: &ModelRequirements) -> Vec<SlotRef>;

    /// [`select`](Self::select) without the slots in `scope.exclude` and, with `scope.tier`, only that tier
    /// (fallback, D32).
    fn select_scoped(&self, need: &ModelRequirements, scope: &SelectScope<'_>) -> Vec<SlotRef> {
        self.select(need)
            .into_iter()
            .filter(|slot| !scope.exclude.contains(slot))
            .collect()
    }

    /// Waits for the right to call `slot`. The future is ready on its first poll when the origin has room, so
    /// the loop can tell that it is waiting (`Phase::WaitingForSlot`). Errors only when the pool is closed.
    fn acquire<'a>(
        &'a self,
        slot: SlotRef,
        priority: Priority,
    ) -> BoxFuture<'a, Result<Permit, AgentError>>;

    /// Reports how a call to `slot` went.
    fn report(&self, slot: SlotRef, outcome: Outcome);

    /// Asks the app's `RecordSource` for fresh records, once per turn (D6, D83). The loop calls it when every
    /// candidate failed. The default has no source.
    fn refresh<'a>(
        &'a self,
        exhausted: &'a [ModelInfo],
        bounds: RefreshBounds<'a>,
    ) -> BoxFuture<'a, RefreshReport> {
        let _ = (exhausted, bounds);
        Box::pin(std::future::ready(RefreshReport::default()))
    }
}

/// The stub: every trusted slot is acceptable in order, permits are unlimited, reports are ignored.
pub(crate) struct SingleSlot {
    state: Arc<PoolState>,
}

impl SingleSlot {
    pub(crate) fn new(state: Arc<PoolState>) -> Self {
        Self { state }
    }
}

impl SlotSource for SingleSlot {
    fn select(&self, _need: &ModelRequirements) -> Vec<SlotRef> {
        self.state
            .slots()
            .iter()
            .enumerate()
            .filter(|(_, slot): &(usize, &ModelSlot)| slot.trust == SlotTrust::Trusted)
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
        source.report(
            ranked[0],
            Outcome::Exhausted {
                cooldown: Duration::from_secs(1),
            },
        );
    }

    #[tokio::test]
    async fn the_default_scope_and_refresh_of_the_seam_do_nothing() {
        let pool = ModelPool::single(MockChatModel::new("m"));
        let source = pool.source();
        let need = ModelRequirements::default();
        let first = SlotRef::new(0);
        let scope = SelectScope {
            exclude: &[first],
            tier: None,
        };
        assert!(source.select_scoped(&need, &scope).is_empty());
        assert_eq!(
            source.select_scoped(&need, &SelectScope::default()),
            vec![first]
        );
        let cancel = CancelToken::new();
        let report = source
            .refresh(
                &[],
                RefreshBounds {
                    remaining: None,
                    cancel: &cancel,
                },
            )
            .await;
        assert_eq!(report, RefreshReport::default());
        assert!(format!("{:?}", Permit::unlimited()).contains("Permit"));
        let semaphore = Arc::new(tokio::sync::Semaphore::new(1));
        let held = Permit::holding(Arc::clone(&semaphore).acquire_owned().await.unwrap());
        assert!(format!("{held:?}").contains("Semaphore"));
    }

    #[test]
    fn a_quarantined_slot_is_not_selected() {
        let model: Arc<dyn llm_discovery_client::ChatModel> = Arc::new(MockChatModel::new("m"));
        let state = Arc::new(PoolState::for_tests(vec![
            ModelSlot::new(model, None).with_trust(SlotTrust::Quarantined),
        ]));
        assert!(
            SingleSlot::new(state)
                .select(&ModelRequirements::default())
                .is_empty()
        );
    }
}
