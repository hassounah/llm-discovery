//! The filter and the ranking (D31, D108), with the app's `ModelSelector` guarded against panics (D90).

use std::cmp::Reverse;
use std::collections::BTreeSet;
use std::panic::AssertUnwindSafe;

use llm_discovery::{LoadState, ModelFeature};
use tokio::time::Instant;

use super::iface::{SelectScope, SlotRef};
use super::state::PoolState;
use super::{ModelRequirements, ModelSlot, SlotTrust};
use crate::obs;

/// The requirements of a step: `need`, and `ModelFeature::Tools` when the step offers tools (D31).
#[cfg_attr(not(test), allow(dead_code))] // used by the loop in step 2.4b
pub(crate) fn for_step(need: &ModelRequirements, tools_offered: bool) -> ModelRequirements {
    let mut need = need.clone();
    if tools_offered {
        need.features.insert(ModelFeature::Tools);
    }
    need
}

/// Whether `slot` passes the filter of `need`: trusted, a wanted provider and model, every required feature
/// at least possibly supported, and a served context that is not known to be too small.
fn passes(slot: &ModelSlot, need: &ModelRequirements) -> bool {
    if slot.trust != SlotTrust::Trusted {
        return false;
    }
    if !need.providers.is_empty() || !need.models.is_empty() {
        let info = slot.model.describe();
        if !need.providers.is_empty()
            && !info
                .provider
                .as_ref()
                .is_some_and(|p| need.providers.contains(p))
        {
            return false;
        }
        if !need.models.is_empty() && !need.models.contains(&info.model_id) {
            return false;
        }
    }
    if !need
        .features
        .iter()
        .all(|feature| slot.model.supports(feature).maybe())
    {
        return false;
    }
    match (need.min_context, served_context(slot)) {
        (Some(min), Some(served)) => served >= min,
        _ => true,
    }
}

/// The context the slot's server will accept, when known: the app's window, then the card's served length.
fn served_context(slot: &ModelSlot) -> Option<u64> {
    slot.options
        .window
        .or_else(|| slot.card.as_ref().and_then(|c| c.served_context_length))
}

/// The built-in order (D31): more required features `Reported`, then loaded (with `prefer_loaded`), then a
/// larger known served context; the builder order breaks ties because the sort is stable.
fn key(
    slot: &ModelSlot,
    need: &ModelRequirements,
) -> (Reverse<usize>, Reverse<bool>, Reverse<Option<u64>>) {
    let reported = need
        .features
        .iter()
        .filter(|feature| slot.model.supports(feature).is_reported())
        .count();
    let loaded = need.prefer_loaded
        && slot
            .card
            .as_ref()
            .is_some_and(|card| card.load_state == LoadState::Loaded);
    (
        Reverse(reported),
        Reverse(loaded),
        Reverse(served_context(slot)),
    )
}

/// The slots that may serve `need` in `scope`, best first.
///
/// The filter always applies. A `ModelSelector` replaces the built-in order only: it sees the slots that
/// passed the filter, and its out-of-range and repeated indices are dropped. A slot in its cool-down goes
/// after every healthy one in either order (D108).
pub(crate) fn rank(
    state: &PoolState,
    need: &ModelRequirements,
    scope: &SelectScope<'_>,
) -> Vec<SlotRef> {
    let slots = state.slots();
    let candidates: Vec<usize> = slots
        .iter()
        .enumerate()
        .filter(|(index, slot)| {
            !scope.exclude.iter().any(|r| r.index() == *index)
                && scope
                    .tier
                    .is_none_or(|tier| slot.options.tier.as_ref() == tier.as_ref())
                && passes(slot, need)
        })
        .map(|(index, _)| index)
        .collect();
    let ordered = match &state.selector {
        Some(selector) => custom(selector.as_ref(), &slots, &candidates, need)
            .unwrap_or_else(|| builtin(&slots, candidates, need)),
        None => builtin(&slots, candidates, need),
    };
    let now = Instant::now();
    let mut cooling = state.cooling();
    cooling.retain(|_, until| *until > now);
    let (healthy, resting): (Vec<usize>, Vec<usize>) = ordered
        .into_iter()
        .partition(|index| !cooling.contains_key(index));
    drop(cooling);
    healthy
        .into_iter()
        .chain(resting)
        .map(SlotRef::new)
        .collect()
}

fn builtin(
    slots: &[ModelSlot],
    mut candidates: Vec<usize>,
    need: &ModelRequirements,
) -> Vec<usize> {
    candidates.sort_by_cached_key(|index| slots.get(*index).map(|slot| key(slot, need)));
    candidates
}

/// The app's ranking, or `None` when it panicked.
fn custom(
    selector: &dyn super::ModelSelector,
    slots: &[ModelSlot],
    candidates: &[usize],
    need: &ModelRequirements,
) -> Option<Vec<usize>> {
    let shown: Vec<ModelSlot> = candidates
        .iter()
        .filter_map(|index| slots.get(*index).cloned())
        .collect();
    let ranked = match std::panic::catch_unwind(AssertUnwindSafe(|| selector.rank(&shown, need))) {
        Ok(ranked) => ranked,
        Err(_) => {
            obs::pool_seam_panicked(obs::PoolSeam::Selector);
            return None;
        }
    };
    let mut seen = BTreeSet::new();
    let ordered: Vec<usize> = ranked
        .into_iter()
        .filter(|at| seen.insert(*at))
        .filter_map(|at| candidates.get(at).copied())
        .collect();
    if ordered.is_empty() && !candidates.is_empty() {
        // an empty answer is the selector declining, not an order to use no model
        obs::selector_declined();
        return None;
    }
    Some(ordered)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use llm_discovery::ModelCard;
    use llm_discovery_client::mock::MockChatModel;
    use llm_discovery_client::{ChatModel, Support};

    use super::*;
    use crate::pool::SlotTier;
    use crate::pool::iface::Outcome;
    use crate::pool::state::{Parts, test_info};

    fn card(load: LoadState, served: Option<u64>) -> ModelCard {
        let mut card = ModelCard::new("x");
        card.load_state = load;
        card.served_context_length = served;
        card
    }

    fn slot(model: MockChatModel, card: Option<ModelCard>) -> ModelSlot {
        ModelSlot::new(Arc::new(model) as Arc<dyn ChatModel>, card)
    }

    fn state(slots: Vec<ModelSlot>) -> PoolState {
        PoolState::for_tests(slots)
    }

    fn order(state: &PoolState, need: &ModelRequirements) -> Vec<usize> {
        rank(state, need, &SelectScope::default())
            .into_iter()
            .map(SlotRef::index)
            .collect()
    }

    fn with_tools() -> ModelRequirements {
        ModelRequirements::default().with_feature(ModelFeature::Tools)
    }

    #[test]
    fn reported_beats_unknown_per_feature() {
        let unknown = slot(MockChatModel::new("a"), None);
        let reported = slot(
            MockChatModel::new("b").with_support(ModelFeature::Tools, Support::Reported),
            None,
        );
        let state = state(vec![unknown, reported]);
        assert_eq!(order(&state, &with_tools()), vec![1, 0]);
        // without a required feature nothing is reported, so the builder order stands
        assert_eq!(order(&state, &ModelRequirements::default()), vec![0, 1]);
    }

    #[test]
    fn a_loaded_model_ranks_first_with_prefer_loaded() {
        let cold = slot(
            MockChatModel::new("a"),
            Some(card(LoadState::NotLoaded, None)),
        );
        let loaded = slot(MockChatModel::new("b"), Some(card(LoadState::Loaded, None)));
        let state = state(vec![cold, loaded]);
        assert_eq!(order(&state, &ModelRequirements::default()), vec![1, 0]);
        let need = ModelRequirements::default().with_prefer_loaded(false);
        assert_eq!(order(&state, &need), vec![0, 1]);
    }

    #[test]
    fn a_larger_served_context_ranks_higher_and_unknown_ranks_lowest() {
        let small = slot(
            MockChatModel::new("a"),
            Some(card(LoadState::Unknown, Some(4096))),
        );
        let big = slot(
            MockChatModel::new("b"),
            Some(card(LoadState::Unknown, Some(32768))),
        );
        let unknown = slot(MockChatModel::new("c"), None);
        let state = state(vec![unknown, small, big]);
        assert_eq!(order(&state, &ModelRequirements::default()), vec![2, 1, 0]);
    }

    #[test]
    fn the_app_window_counts_as_the_served_context() {
        let plain = slot(
            MockChatModel::new("a"),
            Some(card(LoadState::Unknown, Some(8192))),
        );
        let wide = slot(MockChatModel::new("b"), None)
            .with_options(crate::pool::SlotOptions::new().with_window(65536));
        let state = state(vec![plain, wide]);
        assert_eq!(order(&state, &ModelRequirements::default()), vec![1, 0]);
        let need = ModelRequirements::default().with_min_context(16384);
        assert_eq!(order(&state, &need), vec![1]);
    }

    #[test]
    fn builder_order_breaks_ties() {
        let state = state(vec![
            slot(MockChatModel::new("a"), None),
            slot(MockChatModel::new("b"), None),
            slot(MockChatModel::new("c"), None),
        ]);
        assert_eq!(order(&state, &ModelRequirements::default()), vec![0, 1, 2]);
    }

    #[test]
    fn the_filter_removes_quarantined_slots_known_absent_features_and_small_contexts() {
        let absent = slot(
            MockChatModel::new("a").with_support(ModelFeature::Tools, Support::NotReported),
            None,
        );
        let quarantined = slot(MockChatModel::new("b"), None).with_trust(SlotTrust::Quarantined);
        let small = slot(
            MockChatModel::new("c"),
            Some(card(LoadState::Unknown, Some(1000))),
        );
        let ok = slot(
            MockChatModel::new("d"),
            Some(card(LoadState::Unknown, Some(9000))),
        );
        let unknown_context = slot(MockChatModel::new("e"), None);
        let state = state(vec![absent, quarantined, small, ok, unknown_context]);
        let need = with_tools().with_min_context(4096);
        assert_eq!(order(&state, &need), vec![3, 4], "unknown context is kept");
        // without requirements only the quarantined slot goes; known contexts rank before unknown ones
        assert_eq!(
            order(&state, &ModelRequirements::default()),
            vec![3, 2, 0, 4]
        );
    }

    #[test]
    fn providers_and_models_restrict_the_slots() {
        let mut info = test_info("a", None);
        info.provider = Some(llm_discovery::ProviderId::OLLAMA);
        let ollama = slot(MockChatModel::new("a").with_info(info), None);
        let other = slot(MockChatModel::new("b"), None);
        let state = state(vec![ollama, other]);
        let need =
            ModelRequirements::default().with_providers(vec![llm_discovery::ProviderId::OLLAMA]);
        assert_eq!(order(&state, &need), vec![0]);
        let need = ModelRequirements::default().with_models(vec!["b".to_owned()]);
        assert_eq!(order(&state, &need), vec![1]);
    }

    #[test]
    fn tools_are_added_to_the_requirements_when_offered() {
        let need = ModelRequirements::default();
        assert!(
            for_step(&need, true)
                .features
                .contains(&ModelFeature::Tools)
        );
        assert!(for_step(&need, false).features.is_empty());
        assert!(need.features.is_empty(), "the caller's value is unchanged");
    }

    #[tokio::test(start_paused = true)]
    async fn a_resting_slot_ranks_after_the_healthy_ones_and_is_still_used_alone() {
        let state = state(vec![
            slot(MockChatModel::new("a"), None),
            slot(MockChatModel::new("b"), None),
        ]);
        state.record(
            SlotRef::new(0),
            Outcome::Exhausted {
                cooldown: Duration::from_secs(30),
            },
        );
        assert_eq!(order(&state, &ModelRequirements::default()), vec![1, 0]);
        state.record(
            SlotRef::new(1),
            Outcome::Exhausted {
                cooldown: Duration::from_secs(30),
            },
        );
        assert_eq!(
            order(&state, &ModelRequirements::default()),
            vec![0, 1],
            "all resting: the ranking stands and every slot is still used"
        );
        tokio::time::advance(Duration::from_secs(31)).await;
        assert_eq!(order(&state, &ModelRequirements::default()), vec![0, 1]);
    }

    #[test]
    fn scopes_exclude_tried_slots_and_other_tiers() {
        let lan = SlotTier::new("lan");
        let cloud = SlotTier::new("cloud");
        let options = |tier: &SlotTier| crate::pool::SlotOptions::new().with_tier(tier.clone());
        let state = state(vec![
            slot(MockChatModel::new("a"), None).with_options(options(&lan)),
            slot(MockChatModel::new("b"), None).with_options(options(&cloud)),
            slot(MockChatModel::new("c"), None).with_options(options(&lan)),
            slot(MockChatModel::new("d"), None),
        ]);
        let need = ModelRequirements::default();
        let tried = [SlotRef::new(0)];
        let tier = Some(lan.clone());
        let scoped = rank(
            &state,
            &need,
            &SelectScope {
                exclude: &tried,
                tier: Some(&tier),
            },
        );
        assert_eq!(scoped, vec![SlotRef::new(2)]);
        let untiered = None;
        let scoped = rank(
            &state,
            &need,
            &SelectScope {
                exclude: &[],
                tier: Some(&untiered),
            },
        );
        assert_eq!(
            scoped,
            vec![SlotRef::new(3)],
            "the untiered group is its own tier"
        );
        let any = rank(
            &state,
            &need,
            &SelectScope {
                exclude: &tried,
                tier: None,
            },
        );
        assert_eq!(any.len(), 3);
    }

    struct Reverser;

    impl super::super::ModelSelector for Reverser {
        fn rank(&self, slots: &[ModelSlot], _need: &ModelRequirements) -> Vec<usize> {
            (0..slots.len()).rev().collect()
        }
    }

    struct Wild;

    impl super::super::ModelSelector for Wild {
        fn rank(&self, _slots: &[ModelSlot], _need: &ModelRequirements) -> Vec<usize> {
            vec![1, 1, 99, 0, 1]
        }
    }

    struct Empty;

    impl super::super::ModelSelector for Empty {
        fn rank(&self, _slots: &[ModelSlot], _need: &ModelRequirements) -> Vec<usize> {
            Vec::new()
        }
    }

    #[test]
    fn an_empty_selector_answer_gives_the_builtin_ranking() {
        let state = with_selector(Empty, 3);
        assert_eq!(order(&state, &ModelRequirements::default()), vec![0, 1, 2]);
    }

    struct Panics;

    impl super::super::ModelSelector for Panics {
        fn rank(&self, _slots: &[ModelSlot], _need: &ModelRequirements) -> Vec<usize> {
            panic!("selector panics");
        }
    }

    fn with_selector(selector: impl super::super::ModelSelector + 'static, n: usize) -> PoolState {
        let slots = (0..n)
            .map(|i| slot(MockChatModel::new(format!("m{i}")), None))
            .collect();
        PoolState::new(
            slots,
            Parts {
                selector: Some(Arc::new(selector)),
                ..Parts::default()
            },
        )
    }

    #[test]
    fn a_selector_replaces_the_ranking_and_sees_only_filtered_slots() {
        let state = with_selector(Reverser, 3);
        assert_eq!(order(&state, &ModelRequirements::default()), vec![2, 1, 0]);
        // a quarantined slot is never passed in, and the indices map back to the pool's own
        let model: Arc<dyn ChatModel> = Arc::new(MockChatModel::new("q"));
        state.append_if_new(ModelSlot::new(model, None).with_trust(SlotTrust::Quarantined));
        assert_eq!(order(&state, &ModelRequirements::default()), vec![2, 1, 0]);
    }

    #[test]
    fn a_selectors_repeated_and_out_of_range_indices_are_dropped() {
        let state = with_selector(Wild, 2);
        assert_eq!(order(&state, &ModelRequirements::default()), vec![1, 0]);
    }

    #[test]
    fn a_panicking_selector_gives_the_builtin_ranking() {
        let state = with_selector(Panics, 3);
        assert_eq!(order(&state, &ModelRequirements::default()), vec![0, 1, 2]);
    }

    #[tokio::test(start_paused = true)]
    async fn a_resting_slot_goes_last_under_a_selector_too() {
        let state = with_selector(Reverser, 3);
        state.record(
            SlotRef::new(2),
            Outcome::Exhausted {
                cooldown: Duration::from_secs(30),
            },
        );
        assert_eq!(order(&state, &ModelRequirements::default()), vec![1, 0, 2]);
    }

    // declared order (`InOrder`, D31) ---------------------------------------------------------------------------

    /// Three slots whose built-in ranking is the reverse of the declared order: the last one is loaded with the
    /// largest served context, and the second reports the tools feature.
    fn declared() -> Vec<ModelSlot> {
        vec![
            slot(MockChatModel::new("first"), None),
            slot(
                MockChatModel::new("second").with_support(ModelFeature::Tools, Support::Reported),
                Some(card(LoadState::NotLoaded, Some(8192))),
            ),
            slot(
                MockChatModel::new("third").with_support(ModelFeature::Tools, Support::Reported),
                Some(card(LoadState::Loaded, Some(65536))),
            ),
        ]
    }

    fn in_order_state(slots: Vec<ModelSlot>) -> PoolState {
        PoolState::new(
            slots,
            Parts {
                selector: Some(Arc::new(super::super::InOrder)),
                ..Parts::default()
            },
        )
    }

    #[test]
    fn in_order_keeps_the_declared_order_whatever_the_ranking_keys_say() {
        let builtin = state(declared());
        assert_eq!(order(&builtin, &with_tools()), vec![2, 1, 0], "the ranking");
        assert_eq!(order(&builtin, &ModelRequirements::default())[0], 2);
        let state = in_order_state(declared());
        assert_eq!(order(&state, &ModelRequirements::default()), vec![0, 1, 2]);
    }

    #[test]
    fn in_order_still_filters_quarantined_and_featureless_slots() {
        let state = in_order_state(declared());
        // `first` says nothing about tools, which is not "known absent", so it passes
        assert_eq!(order(&state, &with_tools()), vec![0, 1, 2]);
        let mut slots = declared();
        slots[0] = slot(
            MockChatModel::new("first").with_support(ModelFeature::Tools, Support::NotReported),
            None,
        );
        slots.insert(
            1,
            slot(MockChatModel::new("stranger"), None).with_trust(SlotTrust::Quarantined),
        );
        let state = in_order_state(slots);
        // the quarantined slot (index 1) is never ranked
        assert!(!order(&state, &ModelRequirements::default()).contains(&1));
        // a known absent feature drops `first` (index 0)
        assert_eq!(order(&state, &with_tools()), vec![2, 3]);
        // `second` (8192) is below the minimum; `first` has no known context and passes
        let big = ModelRequirements::default().with_min_context(32768);
        assert_eq!(order(&state, &big), vec![0, 3], "min_context still applies");
    }

    #[tokio::test(start_paused = true)]
    async fn in_order_demotes_a_resting_slot_and_a_zero_cooldown_does_not_rest() {
        let state = in_order_state(declared());
        let need = ModelRequirements::default();
        state.record(
            SlotRef::new(0),
            Outcome::Exhausted {
                cooldown: Duration::from_secs(30),
            },
        );
        // the next turn starts on the second slot while the first rests
        assert_eq!(order(&state, &need), vec![1, 2, 0]);
        tokio::time::advance(Duration::from_secs(31)).await;
        assert_eq!(order(&state, &need), vec![0, 1, 2], "back on the first");
        // with a zero cool-down the first slot is retried on the next turn
        state.record(
            SlotRef::new(0),
            Outcome::Exhausted {
                cooldown: Duration::ZERO,
            },
        );
        assert_eq!(order(&state, &need), vec![0, 1, 2]);
    }

    #[test]
    fn in_order_puts_a_refreshed_slot_after_the_builders_slots() {
        let state = in_order_state(declared());
        let refreshed: Arc<dyn ChatModel> = Arc::new(MockChatModel::new("fresh"));
        state.append_if_new(ModelSlot::new(
            refreshed,
            Some(card(LoadState::Loaded, Some(1_000_000))),
        ));
        assert_eq!(
            order(&state, &ModelRequirements::default()),
            vec![0, 1, 2, 3]
        );
    }

    #[test]
    fn an_empty_pool_ranks_nothing() {
        let state = state(Vec::new());
        assert!(order(&state, &ModelRequirements::default()).is_empty());
    }
}
