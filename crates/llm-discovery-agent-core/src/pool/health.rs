//! Health (D108) and the real `SlotSource` of a pool built with the builder (D32, D34, D83).
//!
//! A slot that used up its retries on an error that moves the turn on rests for `FallbackPolicy.cooldown`:
//! it ranks after every healthy slot and is still used when nothing healthy remains. A success ends the rest.
//! The state is shared by the clones of a pool.

use std::sync::Arc;

use tokio::time::Instant;

use super::iface::{
    Outcome, Permit, RefreshBounds, RefreshReport, SelectScope, SlotRef, SlotSource,
};
use super::select;
use super::state::{PoolState, slot_origin};
use super::{FallbackPolicy, MAX_COOLDOWN, ModelRequirements};
use crate::config::Priority;
use crate::error::AgentError;
use crate::ids::BoxFuture;
use llm_discovery_client::{ErrorKind, ModelInfo};

/// Whether a failed slot, after its retries, moves the turn on to the next ranked slot (D32).
///
/// By default there is no fallback on `Auth`, `Config`, `Unsupported` or a context overflow; `on_auth(true)`
/// adds `Auth`. Every other class (connect, TLS, timeout, server, protocol, limit, output) is transient and
/// moves on. `same_tier_only` does not change this answer: it limits which slots the next one may come from,
/// through `SelectScope::tier`.
#[must_use]
pub(crate) fn moves_on(policy: &FallbackPolicy, kind: ErrorKind, overflow: bool) -> bool {
    if overflow {
        return false;
    }
    match kind {
        ErrorKind::Auth => policy.on_auth,
        ErrorKind::Config | ErrorKind::Unsupported => false,
        _ => true,
    }
}

impl PoolState {
    /// Notes how a call to `slot` went.
    pub(crate) fn record(&self, slot: SlotRef, outcome: Outcome) {
        // read before the cooling map is locked, so the two locks are never held together
        let same = match outcome {
            Outcome::OriginExhausted { .. } => self.same_origin(slot),
            _ => Vec::new(),
        };
        let mut cooling = self.cooling();
        match outcome {
            Outcome::Success => {
                cooling.remove(&slot.index());
            }
            Outcome::Exhausted { cooldown } => {
                // clamped, so a huge configured cool-down cannot overflow the clock
                let now = Instant::now();
                let until = now.checked_add(cooldown.min(MAX_COOLDOWN)).unwrap_or(now);
                cooling.insert(slot.index(), until);
            }
            Outcome::OriginExhausted { cooldown } => {
                let now = Instant::now();
                let until = now.checked_add(cooldown.min(MAX_COOLDOWN)).unwrap_or(now);
                for each in same {
                    cooling.insert(each.index(), until);
                }
            }
            Outcome::Failure | Outcome::AuthFailure => {}
        }
    }

    /// Every live slot at `slot`'s origin, `slot` included. A slot with no known origin is alone.
    pub(crate) fn same_origin(&self, slot: SlotRef) -> Vec<SlotRef> {
        let Some(origin) = self.slot(slot.index()).and_then(|s| slot_origin(&s)) else {
            return vec![slot];
        };
        (0..self.slots().len())
            .filter(|at| {
                *at == slot.index()
                    || self
                        .slot(*at)
                        .is_some_and(|other| slot_origin(&other).as_ref() == Some(&origin))
            })
            .map(SlotRef::new)
            .collect()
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

/// The source behind every pool.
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

    fn same_origin(&self, slot: SlotRef) -> Vec<SlotRef> {
        self.state.same_origin(slot)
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

    /// Polls `future` once: whether it was ready, and the future back.
    async fn poll_once<'a>(
        mut future: BoxFuture<'a, Result<Permit, AgentError>>,
    ) -> (bool, BoxFuture<'a, Result<Permit, AgentError>>) {
        let ready =
            std::future::poll_fn(|cx| std::task::Poll::Ready(future.as_mut().poll(cx).is_ready()))
                .await;
        (ready, future)
    }

    #[test]
    fn moves_on_follows_the_d32_table() {
        let default = FallbackPolicy::default();
        let on_auth = FallbackPolicy::default().with_on_auth(true);
        for kind in [
            ErrorKind::Connect,
            ErrorKind::Tls,
            ErrorKind::Timeout,
            ErrorKind::Server,
            ErrorKind::Protocol,
            ErrorKind::Limit,
            ErrorKind::Output,
        ] {
            assert!(moves_on(&default, kind, false), "{kind:?} is transient");
            assert!(moves_on(&on_auth, kind, false));
            assert!(!moves_on(&default, kind, true), "overflow never moves on");
        }
        for kind in [ErrorKind::Config, ErrorKind::Unsupported] {
            assert!(!moves_on(&default, kind, false));
            assert!(!moves_on(&on_auth, kind, false), "on_auth adds only Auth");
        }
        assert!(!moves_on(&default, ErrorKind::Auth, false));
        assert!(moves_on(&on_auth, ErrorKind::Auth, false));
        assert!(!moves_on(&on_auth, ErrorKind::Auth, true));
        // same_tier_only does not change the answer: it limits the scope
        let tiered = FallbackPolicy::default().with_same_tier_only(true);
        assert!(moves_on(&tiered, ErrorKind::Server, false));
    }

    #[tokio::test(start_paused = true)]
    async fn a_huge_cooldown_is_clamped_and_cannot_overflow() {
        let state = PoolState::for_tests(vec![slot_at("http://h:1/")]);
        state.record(
            SlotRef::new(0),
            Outcome::Exhausted {
                cooldown: Duration::MAX,
            },
        );
        assert!(state.is_resting(SlotRef::new(0)));
        tokio::time::advance(MAX_COOLDOWN + Duration::from_secs(1)).await;
        assert!(!state.is_resting(SlotRef::new(0)));
    }

    #[tokio::test(start_paused = true)]
    async fn two_pools_with_one_limits_handle_serialize_and_separate_handles_do_not() {
        let shared = crate::pool::OriginLimits::new();
        let build = |limits: Option<&crate::pool::OriginLimits>| {
            let mut builder = crate::pool::ModelPool::builder().model(
                Arc::new(MockChatModel::new("m").with_info(test_info("m", Some("http://h:1/"))))
                    as Arc<dyn ChatModel>,
                None,
            );
            if let Some(limits) = limits {
                builder = builder.origin_limits(limits.clone());
            }
            builder.build().unwrap()
        };
        let first = SlotRef::new(0);

        let (a, b) = (build(Some(&shared)), build(Some(&shared)));
        let held = a
            .source()
            .acquire(first, Priority::Interactive)
            .await
            .unwrap();
        let (ready, waiting) = poll_once(b.source().acquire(first, Priority::Interactive)).await;
        assert!(!ready, "one handle, one permit: the second pool waits");
        drop(held);
        assert!(waiting.await.is_ok());

        // the control: separate handles do not block each other
        let (c, d) = (build(None), build(None));
        let _held = c
            .source()
            .acquire(first, Priority::Interactive)
            .await
            .unwrap();
        let (ready, other) = poll_once(d.source().acquire(first, Priority::Interactive)).await;
        assert!(ready, "separate handles are independent");
        drop(other);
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
