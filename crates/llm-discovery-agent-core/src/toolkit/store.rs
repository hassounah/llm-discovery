//! The loaded set of a turn (D175, D177, D178, D259, D262). Crate-private.
//!
//! One store per turn holds what the toolkit loader needs and nothing the skill loader keeps: the catalogue as the
//! turn costed it, the toolkits loaded so far, the loads of the running step that are reserved but not yet settled,
//! and the figures the budget and the per-turn limit are checked against. The skills keep their own turn-scoped
//! state in `SkillRun`; the two meet only in the redirects each loader gives for a name of the other kind.
//!
//! **Check and reserve in call order (BE-M2, D259).** The loader is parallel-safe, so several loads of a step may
//! run at once. Admission is sequential and in call order, so each load checks the limit and the budget and
//! reserves its slot and its tokens in one critical section at admission; a later call of the step sees the
//! earlier reservations. A reservation whose exchange does not end as output is given back at settle, and one
//! whose call never ran is given back when its guard drops (P-BE-H4).

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::ids::ToolkitName;
use crate::skill::SkillName;

/// What a toolkit costs, and what its load shows the model.
#[derive(Debug, Clone)]
pub(crate) struct CatalogueEntry {
    pub(crate) name: ToolkitName,
    /// The schema cost of the visible tools, counted for this turn (§3.9).
    pub(crate) tokens: u64,
    /// The visible tool names, in registration order.
    pub(crate) tools: Vec<String>,
    /// The guide, shown with a model load.
    pub(crate) guide: Option<String>,
    /// Loading asks the approver first (`Toolkit::with_load_approval`): the load floor of §3.14.
    pub(crate) gated: bool,
}

/// The limits a turn's loads are checked against.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Limits {
    /// `max_loads_per_turn`.
    pub(crate) max_loads: u32,
    /// The effective schema budget in tokens.
    pub(crate) budget: u64,
}

/// What a `load_toolkit` call found at admission. The loader's `call` turns it into the model's text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum LoadOutcome {
    /// The load was reserved; it takes effect at settle, once the model has the text.
    Reserved {
        name: ToolkitName,
        tools: Vec<String>,
        guide: Option<String>,
    },
    /// Already loaded, or another load of the same toolkit is pending in this step.
    AlreadyLoaded(ToolkitName),
    /// Not catalogued: hidden, missing, too large or narrowed. One outcome for every cause (D71 parity).
    NotFound,
    /// The name is a skill the catalogue lists.
    Skill(String),
    /// `max_loads_per_turn` is used up.
    LimitReached { limit: u32 },
    /// The toolkit would pass the schema budget. `any_loaded` picks the text (UX-H5).
    OverBudget { name: ToolkitName, any_loaded: bool },
    /// The arguments are not `{"name": <string>}`.
    Invalid,
}

/// A load that took effect.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Settled {
    pub(crate) name: ToolkitName,
    pub(crate) call_id: String,
    /// The schema cost.
    pub(crate) tokens: u64,
    /// The skill whose load brought the toolkit in, `None` for a model load (D185).
    pub(crate) skill: Option<SkillName>,
}

/// What a skill's load found for one toolkit its required tools need (D185).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SkillLoad {
    /// Reserved under the skill's call id; it takes effect at settle, once the model has the body.
    Reserved,
    /// Loaded already, or reserved by another call of this step: nothing to say.
    AlreadyLoaded,
    /// Not loaded: the toolkit asks for approval, or the limit or the budget does not allow it. The skill's text
    /// says how to load it.
    Refused,
    /// Not catalogued (too large, narrowed, hidden): the skill's text says nothing about it.
    NotCatalogued,
}

/// Why a call to a toolkit's tool is not run: its toolkit is not loaded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct NotLoaded {
    pub(crate) toolkit: ToolkitName,
    /// The toolkit was loaded in this same step: its tools are offered from the next one.
    pub(crate) same_step: bool,
}

#[derive(Debug)]
struct Pending {
    name: ToolkitName,
    call_id: String,
    tokens: u64,
    /// The loader's `call` took the outcome, so the guard no longer gives the reservation back.
    claimed: bool,
    /// The skill that brought the toolkit in, for a skill-driven load.
    skill: Option<SkillName>,
}

#[derive(Debug, Clone)]
struct Loaded {
    name: ToolkitName,
    /// A3 reads it when it works out what fits after a restore.
    #[allow(dead_code)]
    tokens: u64,
}

#[derive(Debug)]
struct State {
    catalogue: Vec<CatalogueEntry>,
    loaded: Vec<Loaded>,
    pending: Vec<Pending>,
    outcomes: HashMap<String, LoadOutcome>,
    /// The tokens of everything offered: base and meta tools, then each loaded toolkit.
    offered_tokens: u64,
    /// The tokens reserved by pending loads.
    reserved_tokens: u64,
    /// Loads reserved or settled in this turn.
    loads: u32,
    /// Toolkits one of whose tools was called in this turn (an admitted call), for the idle counter (D178).
    used: Vec<ToolkitName>,
    /// The effective schema budget. A slot switch mid-turn changes it for the loads that follow (§3.9).
    budget: u64,
}

/// The loaded set of one turn.
#[derive(Debug)]
pub(crate) struct LoadStore {
    state: Mutex<State>,
    limits: Limits,
}

impl LoadStore {
    /// A store for a turn. `fixed_tokens` is what the base and meta tools cost; `catalogue` is every toolkit the
    /// model may load, with its cost.
    pub(crate) fn new(
        limits: Limits,
        fixed_tokens: u64,
        catalogue: Vec<CatalogueEntry>,
    ) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(State {
                catalogue,
                loaded: Vec::new(),
                pending: Vec::new(),
                outcomes: HashMap::new(),
                offered_tokens: fixed_tokens,
                reserved_tokens: 0,
                loads: 0,
                used: Vec::new(),
                budget: limits.budget,
            }),
            limits,
        })
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The turn moved to another slot: later loads are checked against `budget`. Nothing is unloaded (L14).
    pub(crate) fn set_budget(&self, budget: u64) {
        self.lock().budget = budget;
    }

    /// Nothing is loadable from now on: the loader is hidden by the policy, so no name is catalogued. Loaded
    /// toolkits stay loaded.
    pub(crate) fn clear_catalogue(&self) {
        self.lock().catalogue.clear();
    }

    /// The catalogued toolkits, in catalogue order.
    pub(crate) fn catalogued(&self) -> Vec<ToolkitName> {
        self.lock()
            .catalogue
            .iter()
            .map(|entry| entry.name.clone())
            .collect()
    }

    /// The toolkit named `name`, when it is catalogued and its load asks the approver first.
    pub(crate) fn gated(&self, name: &str) -> Option<ToolkitName> {
        self.lock()
            .catalogue
            .iter()
            .find(|entry| entry.name.as_str() == name && entry.gated)
            .map(|entry| entry.name.clone())
    }

    /// Whether `name` is catalogued.
    pub(crate) fn is_catalogued(&self, name: &str) -> bool {
        self.lock()
            .catalogue
            .iter()
            .any(|entry| entry.name.as_str() == name)
    }

    /// Whether any catalogued toolkit is not loaded.
    pub(crate) fn has_unloaded(&self) -> bool {
        let state = self.lock();
        state
            .catalogue
            .iter()
            .any(|entry| !state.loaded.iter().any(|l| l.name == entry.name))
    }

    /// Whether any toolkit is loaded.
    pub(crate) fn has_loaded(&self) -> bool {
        !self.lock().loaded.is_empty()
    }

    /// The loaded toolkits, in load order.
    pub(crate) fn loaded(&self) -> Vec<ToolkitName> {
        self.lock().loaded.iter().map(|l| l.name.clone()).collect()
    }

    /// The tokens of everything offered so far (base, meta and loaded toolkits).
    #[cfg(test)]
    pub(crate) fn offered_tokens(&self) -> u64 {
        self.lock().offered_tokens
    }

    /// The loads made in this turn, reserved ones included.
    #[cfg(test)]
    pub(crate) fn loads(&self) -> u32 {
        self.lock().loads
    }

    /// The tokens reserved by loads that have not settled.
    #[cfg(test)]
    pub(crate) fn reserved_tokens(&self) -> u64 {
        self.lock().reserved_tokens
    }

    /// Marks `name` loaded at turn start (a preload or a restore): no reservation, no count against the limit.
    /// Returns false when it was loaded already.
    pub(crate) fn mark_loaded(&self, name: &ToolkitName, tokens: u64) -> bool {
        let mut state = self.lock();
        if state.loaded.iter().any(|l| l.name == *name) {
            return false;
        }
        state.loaded.push(Loaded {
            name: name.clone(),
            tokens,
        });
        state.offered_tokens = state.offered_tokens.saturating_add(tokens);
        true
    }

    /// Checks one load against the catalogue, the limit and the budget, and reserves it when all pass, in one
    /// critical section. `requested` is the name the model sent, `None` for arguments that did not decode. The
    /// outcome is kept for the loader's `call`, keyed by `call_id`. Returns a guard when a reservation was made.
    pub(crate) fn reserve(
        self: &Arc<Self>,
        requested: Option<&str>,
        call_id: &str,
    ) -> Option<ReservationGuard> {
        let mut state = self.lock();
        if state.outcomes.contains_key(call_id) {
            // a second load under a call id already seen in this step never overwrites the first
            return None;
        }
        let outcome = self.check(&mut state, requested, call_id);
        let reserved = matches!(outcome, LoadOutcome::Reserved { .. });
        state.outcomes.insert(call_id.to_owned(), outcome);
        reserved.then(|| ReservationGuard {
            store: Arc::clone(self),
            call_id: call_id.to_owned(),
        })
    }

    fn check(&self, state: &mut State, requested: Option<&str>, call_id: &str) -> LoadOutcome {
        let Some(requested) = requested else {
            return LoadOutcome::Invalid;
        };
        let Some(entry) = state
            .catalogue
            .iter()
            .find(|entry| entry.name.as_str() == requested)
            .cloned()
        else {
            // the loader's `call` turns a name that is a skill right now into the redirect; the store does not
            // know the skills, whose lock comes before its own
            return LoadOutcome::NotFound;
        };
        let loaded = state.loaded.iter().any(|l| l.name == entry.name);
        let pending = state.pending.iter().any(|p| p.name == entry.name);
        if loaded || pending {
            return LoadOutcome::AlreadyLoaded(entry.name);
        }
        if state.loads >= self.limits.max_loads {
            return LoadOutcome::LimitReached {
                limit: self.limits.max_loads,
            };
        }
        let after = state
            .offered_tokens
            .saturating_add(state.reserved_tokens)
            .saturating_add(entry.tokens);
        if after > state.budget {
            return LoadOutcome::OverBudget {
                name: entry.name,
                any_loaded: !state.loaded.is_empty(),
            };
        }
        state.loads += 1;
        state.reserved_tokens = state.reserved_tokens.saturating_add(entry.tokens);
        state.pending.push(Pending {
            name: entry.name.clone(),
            call_id: call_id.to_owned(),
            tokens: entry.tokens,
            claimed: false,
            skill: None,
        });
        LoadOutcome::Reserved {
            name: entry.name,
            tools: entry.tools,
            guide: entry.guide,
        }
    }

    /// Whether `name` is loaded now, or reserved by the call `call_id` itself (a load the skill's call already
    /// made). A reservation of another call does not count: that call may not be delivered.
    pub(crate) fn is_loaded_or_held_by(&self, name: &ToolkitName, call_id: &str) -> bool {
        let state = self.lock();
        state.loaded.iter().any(|l| l.name == *name)
            || state
                .pending
                .iter()
                .any(|p| p.name == *name && p.call_id == call_id)
    }

    /// Whether a call of this step holds a reservation for `name`.
    pub(crate) fn is_reserved(&self, name: &ToolkitName) -> bool {
        self.lock().pending.iter().any(|p| p.name == *name)
    }

    /// Reserves the toolkit `name` for the load of `skill` under the skill call's `call_id` (D185). It is the same
    /// check as a model load (the catalogue, the limit and the budget, in one critical section), except that a
    /// toolkit that asks for approval is never loaded this way (P07). The reservation is the skill's own: it is
    /// settled, or given back, with the skill call's exchange.
    pub(crate) fn reserve_for_skill(
        &self,
        name: &ToolkitName,
        call_id: &str,
        skill: &SkillName,
    ) -> SkillLoad {
        let mut state = self.lock();
        let Some(entry) = state
            .catalogue
            .iter()
            .find(|entry| entry.name == *name)
            .cloned()
        else {
            return SkillLoad::NotCatalogued;
        };
        if state.loaded.iter().any(|l| l.name == entry.name)
            || state.pending.iter().any(|p| p.name == entry.name)
        {
            return SkillLoad::AlreadyLoaded;
        }
        let after = state
            .offered_tokens
            .saturating_add(state.reserved_tokens)
            .saturating_add(entry.tokens);
        if entry.gated || state.loads >= self.limits.max_loads || after > state.budget {
            return SkillLoad::Refused;
        }
        state.loads += 1;
        state.reserved_tokens = state.reserved_tokens.saturating_add(entry.tokens);
        state.pending.push(Pending {
            name: entry.name,
            call_id: call_id.to_owned(),
            tokens: entry.tokens,
            claimed: true,
            skill: Some(skill.clone()),
        });
        SkillLoad::Reserved
    }

    /// Whether a load under `call_id` is already admitted in this step (its outcome waits, or its reservation
    /// is pending). A second one under the same id is refused, never allowed to overwrite the first.
    pub(crate) fn is_known(&self, call_id: &str) -> bool {
        let state = self.lock();
        state.outcomes.contains_key(call_id) || state.pending.iter().any(|p| p.call_id == call_id)
    }

    /// Takes the outcome of the admitted load `call_id`, and marks its reservation as used by the call.
    pub(crate) fn claim(&self, call_id: &str) -> Option<LoadOutcome> {
        let mut state = self.lock();
        let outcome = state.outcomes.remove(call_id)?;
        if matches!(outcome, LoadOutcome::Reserved { .. })
            && let Some(pending) = state.pending.iter_mut().find(|p| p.call_id == call_id)
        {
            pending.claimed = true;
        }
        Some(outcome)
    }

    /// Gives back the reservation of `call_id` when its call never took it (cancelled, stopped by a hook, never
    /// started in a batch).
    fn release_unclaimed(&self, call_id: &str) {
        let mut state = self.lock();
        state.outcomes.remove(call_id);
        let Some(at) = state
            .pending
            .iter()
            .position(|p| p.call_id == call_id && !p.claimed)
        else {
            return;
        };
        let pending = state.pending.remove(at);
        Self::give_back(&mut state, &pending);
    }

    fn give_back(state: &mut State, pending: &Pending) {
        state.loads = state.loads.saturating_sub(1);
        state.reserved_tokens = state.reserved_tokens.saturating_sub(pending.tokens);
    }

    /// Settles the loads of the step that ran: a load whose call id `delivered` accepts (its exchange ended as
    /// output) takes effect; every other one is given back (S-M1, D259). Returns the loads that took effect, in
    /// call order.
    pub(crate) fn settle(&self, delivered: impl Fn(&str) -> bool) -> Vec<Settled> {
        let mut state = self.lock();
        let mut settled = Vec::new();
        for pending in std::mem::take(&mut state.pending) {
            if delivered(&pending.call_id) {
                state.reserved_tokens = state.reserved_tokens.saturating_sub(pending.tokens);
                state.offered_tokens = state.offered_tokens.saturating_add(pending.tokens);
                state.loaded.push(Loaded {
                    name: pending.name.clone(),
                    tokens: pending.tokens,
                });
                settled.push(Settled {
                    name: pending.name,
                    call_id: pending.call_id,
                    tokens: pending.tokens,
                    skill: pending.skill,
                });
            } else {
                Self::give_back(&mut state, &pending);
            }
        }
        state.outcomes.clear();
        settled
    }

    /// Drops the loads of a step that is run again, giving their reservations back.
    pub(crate) fn discard_pending(&self) {
        let mut state = self.lock();
        for pending in std::mem::take(&mut state.pending) {
            Self::give_back(&mut state, &pending);
        }
        state.outcomes.clear();
    }

    /// Whether a call to the tool `tool` is a call to a catalogued toolkit's tool that is not loaded, and which
    /// text it gets (D181).
    pub(crate) fn not_loaded(&self, tool: &str) -> Option<NotLoaded> {
        let state = self.lock();
        let entry = state
            .catalogue
            .iter()
            .find(|entry| entry.tools.iter().any(|t| t == tool))?;
        if state.loaded.iter().any(|l| l.name == entry.name) {
            return None;
        }
        let same_step = state.pending.iter().any(|p| p.name == entry.name);
        Some(NotLoaded {
            toolkit: entry.name.clone(),
            same_step,
        })
    }

    /// Notes that an admitted call used a tool of `name`.
    pub(crate) fn mark_used(&self, name: &ToolkitName) {
        let mut state = self.lock();
        if !state.used.contains(name) {
            state.used.push(name.clone());
        }
    }

    /// The toolkits used in this turn, in first-use order.
    #[allow(dead_code)] // A3 reads it for the idle counters
    pub(crate) fn used(&self) -> Vec<ToolkitName> {
        self.lock().used.clone()
    }
}

/// Gives a load reservation back on drop, unless the loader's `call` claimed it (P-BE-H4).
#[derive(Debug)]
pub(crate) struct ReservationGuard {
    store: Arc<LoadStore>,
    call_id: String,
}

impl Drop for ReservationGuard {
    fn drop(&mut self) {
        self.store.release_unclaimed(&self.call_id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kit(name: &str) -> ToolkitName {
        ToolkitName::new(name).unwrap()
    }

    fn entry(name: &str, tokens: u64) -> CatalogueEntry {
        CatalogueEntry {
            name: kit(name),
            tokens,
            tools: vec![format!("{name}_run")],
            guide: None,
            gated: false,
        }
    }

    fn store(max_loads: u32, budget: u64, fixed: u64) -> Arc<LoadStore> {
        LoadStore::new(
            Limits { max_loads, budget },
            fixed,
            vec![entry("a", 100), entry("b", 100), entry("c", 100)],
        )
    }

    #[test]
    fn a_reservation_counts_until_the_guard_drops_unclaimed() {
        let store = store(4, 1000, 0);
        let guard = store.reserve(Some("a"), "c1").expect("reserved");
        assert_eq!((store.loads(), store.reserved_tokens()), (1, 100));
        drop(guard);
        assert_eq!((store.loads(), store.reserved_tokens()), (0, 0));
        assert!(store.claim("c1").is_none(), "the outcome went with it");
    }

    #[test]
    fn a_claimed_reservation_survives_its_guard_and_settles() {
        let store = store(4, 1000, 50);
        let guard = store.reserve(Some("a"), "c1").unwrap();
        assert!(matches!(
            store.claim("c1"),
            Some(LoadOutcome::Reserved { .. })
        ));
        drop(guard);
        assert_eq!(store.loads(), 1);
        let settled = store.settle(|id| id == "c1");
        assert_eq!(settled.len(), 1);
        assert_eq!(store.loaded(), vec![kit("a")]);
        assert_eq!((store.offered_tokens(), store.reserved_tokens()), (150, 0));
    }

    #[test]
    fn an_undelivered_load_is_given_back_at_settle() {
        let store = store(4, 1000, 0);
        let guard = store.reserve(Some("a"), "c1").unwrap();
        store.claim("c1");
        drop(guard);
        assert!(store.settle(|_| false).is_empty());
        assert_eq!((store.loads(), store.reserved_tokens()), (0, 0));
        assert!(store.loaded().is_empty());
        // a later load works
        assert!(store.reserve(Some("a"), "c2").is_some());
    }

    #[test]
    fn the_limit_and_the_budget_are_checked_in_call_order() {
        let store = store(2, 250, 0);
        let first = store.reserve(Some("a"), "c1");
        let second = store.reserve(Some("b"), "c2");
        assert!(first.is_some() && second.is_some());
        // the third passes neither the limit nor the budget; the limit is checked first
        assert!(store.reserve(Some("c"), "c3").is_none());
        assert_eq!(
            store.claim("c3"),
            Some(LoadOutcome::LimitReached { limit: 2 })
        );
        let store = self::store(4, 250, 0);
        let _a = store.reserve(Some("a"), "c1");
        let _b = store.reserve(Some("b"), "c2");
        assert!(store.reserve(Some("c"), "c3").is_none());
        assert_eq!(
            store.claim("c3"),
            Some(LoadOutcome::OverBudget {
                name: kit("c"),
                any_loaded: false
            })
        );
    }

    #[test]
    fn a_second_load_of_one_name_in_a_step_is_already_loaded() {
        let store = store(4, 1000, 0);
        let _a = store.reserve(Some("a"), "c1");
        assert!(store.reserve(Some("a"), "c2").is_none());
        assert_eq!(
            store.claim("c2"),
            Some(LoadOutcome::AlreadyLoaded(kit("a")))
        );
        assert_eq!(store.loads(), 1);
    }

    /// A second load under an id the step already holds reserves nothing and leaves the first outcome alone.
    #[test]
    fn a_repeated_call_id_never_overwrites_the_first() {
        let store = store(4, 1000, 0);
        let first = store.reserve(Some("a"), "c1");
        assert!(first.is_some());
        assert!(store.is_known("c1"));
        assert!(store.reserve(Some("b"), "c1").is_none());
        assert!(matches!(
            store.claim("c1"),
            Some(LoadOutcome::Reserved { .. })
        ));
        assert_eq!(store.loads(), 1);
    }

    #[test]
    fn unknown_names_and_bad_arguments_reserve_nothing() {
        let store = store(4, 1000, 0);
        assert!(store.reserve(Some("nope"), "c1").is_none());
        assert_eq!(store.claim("c1"), Some(LoadOutcome::NotFound));
        assert!(store.reserve(None, "c3").is_none());
        assert_eq!(store.claim("c3"), Some(LoadOutcome::Invalid));
        assert_eq!(store.loads(), 0);
    }

    #[test]
    fn not_loaded_tells_the_same_step_from_the_unloaded() {
        let store = store(4, 1000, 0);
        assert_eq!(
            store.not_loaded("a_run"),
            Some(NotLoaded {
                toolkit: kit("a"),
                same_step: false
            })
        );
        assert!(store.not_loaded("ghost").is_none());
        let guard = store.reserve(Some("a"), "c1");
        assert!(store.not_loaded("a_run").is_some_and(|n| n.same_step));
        store.claim("c1");
        drop(guard);
        store.settle(|_| true);
        assert!(store.not_loaded("a_run").is_none(), "loaded now");
    }

    #[test]
    fn discard_pending_gives_every_reservation_back() {
        let store = store(4, 1000, 0);
        let _a = store.reserve(Some("a"), "c1");
        let _b = store.reserve(Some("b"), "c2");
        store.discard_pending();
        assert_eq!((store.loads(), store.reserved_tokens()), (0, 0));
        assert!(store.not_loaded("a_run").is_some_and(|n| !n.same_step));
    }

    #[test]
    fn a_preload_counts_its_tokens_but_not_the_limit() {
        let store = store(1, 1000, 10);
        assert!(store.mark_loaded(&kit("a"), 100));
        assert!(!store.mark_loaded(&kit("a"), 100));
        assert_eq!((store.offered_tokens(), store.loads()), (110, 0));
        assert!(store.has_loaded() && store.has_unloaded());
        assert!(store.reserve(Some("a"), "c1").is_none());
        assert_eq!(
            store.claim("c1"),
            Some(LoadOutcome::AlreadyLoaded(kit("a")))
        );
    }

    mod rows {
        use super::*;

        /// L14: a slot switch moves the budget for the loads that follow; nothing already loaded is unloaded.
        #[test]
        fn l14_a_slot_switch_changes_the_budget_and_unloads_nothing() {
            let store = store(4, 1000, 0);
            let first = store.reserve(Some("a"), "c1").expect("reserved");
            store.claim("c1");
            drop(first);
            store.settle(|_| true);
            // the new slot has room for what is loaded and no more
            store.set_budget(150);
            assert!(store.reserve(Some("b"), "c2").is_none());
            assert_eq!(
                store.claim("c2"),
                Some(LoadOutcome::OverBudget {
                    name: kit("b"),
                    any_loaded: true
                })
            );
            assert_eq!(store.loaded(), vec![kit("a")]);
            // a bigger slot lets it through again
            store.set_budget(1000);
            assert!(store.reserve(Some("b"), "c3").is_some());
        }

        /// L05: a step that is redone gives back what it reserved, and the same load works again.
        #[test]
        fn l05_a_redone_step_discards_its_loads() {
            let store = store(1, 150, 0);
            let first = store.reserve(Some("a"), "c1").expect("reserved");
            store.claim("c1");
            store.discard_pending();
            drop(first);
            assert_eq!((store.loads(), store.reserved_tokens()), (0, 0));
            assert!(store.loaded().is_empty());
            // the redone step asks again and the limit and the budget are as they were
            let again = store.reserve(Some("a"), "c2").expect("reserved again");
            assert!(store.claim("c2").is_some());
            drop(again);
            assert_eq!(store.settle(|_| true).len(), 1);
            assert_eq!(store.loaded(), vec![kit("a")]);
        }

        /// A tiny generator, so the loop below is the same on every run.
        struct Lcg(u64);

        impl Lcg {
            fn next(&mut self, below: u64) -> u64 {
                self.0 = self
                    .0
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (self.0 >> 33) % below
            }
        }

        /// L07: 1000 seeded turns of random loads over six toolkits and eight steps. The loaded list of a
        /// step is a prefix of the next one's, and neither the limit nor the budget is ever passed.
        #[test]
        fn l07_the_loaded_list_only_grows_and_the_limits_hold() {
            let mut rng = Lcg(7);
            for case in 0..1000 {
                let max_loads = 1 + rng.next(5) as u32;
                let budget = 100 + rng.next(600);
                let catalogue: Vec<CatalogueEntry> = (0..6)
                    .map(|i| entry(&format!("k{i}"), 50 + rng.next(150)))
                    .collect();
                let costs: Vec<u64> = catalogue.iter().map(|e| e.tokens).collect();
                let store = LoadStore::new(Limits { max_loads, budget }, 20, catalogue);
                let mut before: Vec<ToolkitName> = Vec::new();
                for step in 0..8 {
                    let calls = rng.next(4);
                    let mut guards = Vec::new();
                    for call in 0..calls {
                        let pick = format!("k{}", rng.next(7));
                        let id = format!("c{step}_{call}");
                        guards.push(store.reserve(Some(&pick), &id));
                        store.claim(&id);
                    }
                    drop(guards);
                    // some loads are not delivered
                    let drop_every = 2 + rng.next(4) as usize;
                    store.settle(|id| id.len() % drop_every != 0);
                    let now = store.loaded();
                    assert!(
                        now.starts_with(&before),
                        "case {case}: {before:?} then {now:?}"
                    );
                    assert!(now.len() as u32 <= max_loads, "case {case}: the limit");
                    let spent: u64 = 20
                        + now
                            .iter()
                            .map(|n| costs[n.as_str()[1..].parse::<usize>().unwrap()])
                            .sum::<u64>();
                    assert!(spent <= budget, "case {case}: {spent} over {budget}");
                    before = now;
                }
            }
        }
    }
}
