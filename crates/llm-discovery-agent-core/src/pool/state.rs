//! The state clones of a pool share (D30): the slots, the health memory, the limits and the app's seams.

use std::collections::{BTreeSet, HashMap};
use std::net::IpAddr;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, RwLock, RwLockReadGuard};

use llm_discovery_client::mock::MockChatModel;
use llm_discovery_client::{ChatModel, ClientOptions, Url};
use tokio::time::Instant;

use super::limits::{OriginLimits, origin_key};
use super::traits::{ModelSelector, RecordSource};
use super::{ModelSlot, RefreshPolicy, SlotTrust};

/// The slots of a pool, with the bookkeeping that keeps their indices stable.
///
/// A `SlotRef` is an index. A slot that is evicted (only a quarantined one ever is) leaves a tombstone in its
/// place, so no index moves. A tombstone is a quarantined slot over a placeholder model, which no selection
/// ever returns, and a later slot may reuse its position: nothing holds a `SlotRef` to a quarantined slot,
/// because nothing selects one. The list therefore never grows past the cap.
struct Slots {
    /// Every position, live or tombstone.
    list: Vec<ModelSlot>,
    /// When each position was filled (`None` for a tombstone): the oldest quarantined slot goes first.
    born: Vec<Option<u64>>,
    next_born: u64,
    /// A shared copy of `list`, rebuilt when it changes, so a rank does not clone every slot.
    snapshot: Arc<[ModelSlot]>,
}

impl Slots {
    fn new(list: Vec<ModelSlot>) -> Self {
        let born = (0..list.len() as u64).map(Some).collect();
        let next_born = list.len() as u64;
        let snapshot = list.iter().cloned().collect();
        Self {
            list,
            born,
            next_born,
            snapshot,
        }
    }

    fn refresh_snapshot(&mut self) {
        self.snapshot = self.list.iter().cloned().collect();
    }

    fn live(&self) -> usize {
        self.born.iter().flatten().count()
    }

    fn quarantined(&self) -> usize {
        self.positions()
            .filter(|&at| self.list[at].trust == SlotTrust::Quarantined)
            .count()
    }

    fn positions(&self) -> impl Iterator<Item = usize> + '_ {
        self.born
            .iter()
            .enumerate()
            .filter_map(|(at, born)| born.map(|_| at))
    }

    /// The position of the oldest live quarantined slot.
    fn oldest_quarantined(&self) -> Option<usize> {
        self.positions()
            .filter(|&at| self.list[at].trust == SlotTrust::Quarantined)
            .min_by_key(|&at| self.born[at])
    }

    fn evict(&mut self, at: usize) {
        self.list[at] = tombstone();
        self.born[at] = None;
    }

    fn place(&mut self, slot: ModelSlot) {
        let born = Some(self.next_born);
        self.next_born += 1;
        match self.born.iter().position(Option::is_none) {
            Some(at) => {
                self.list[at] = slot;
                self.born[at] = born;
            }
            None => {
                self.list.push(slot);
                self.born.push(born);
            }
        }
    }
}

/// The slot that stands in for an evicted one: quarantined, with a placeholder model and no origin.
fn tombstone() -> ModelSlot {
    ModelSlot::new(
        Arc::new(MockChatModel::new("evicted")) as Arc<dyn ChatModel>,
        None,
    )
    .with_trust(SlotTrust::Quarantined)
}

/// What `append_if_new` did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Admit {
    /// The slot was added.
    Added,
    /// The pool has it already (the same model id at the same origin).
    Duplicate,
    /// The caps leave no room, and no quarantined slot can make any.
    Refused,
}

/// Everything a pool and its clones share. Slots keep their index for the life of the pool.
pub(crate) struct PoolState {
    slots: RwLock<Slots>,
    /// Slots in a failure cool-down, with the time it ends (D108).
    cooling: Mutex<HashMap<usize, Instant>>,
    /// Origins already warned about for a key sent in clear text.
    cleartext_warned: Mutex<BTreeSet<String>>,
    /// Serialises refreshes: a turn that finds one in flight waits for it (single flight, D6).
    pub(super) refresh_gate: tokio::sync::Mutex<()>,
    /// How many refreshes have answered; a waiter that sees it move takes that refresh's result.
    pub(super) refresh_done: AtomicU64,
    /// How many refreshes have failed (the source panicked or ran out of its time); a waiter that sees it move
    /// returns at once instead of waiting out the same failure again.
    pub(super) refresh_failed: AtomicU64,
    /// When the last refresh failed, until a refresh answers: a turn that comes within `REFRESH_RETRY_AFTER`
    /// of it does not start another.
    pub(super) refresh_failed_at: Mutex<Option<Instant>>,
    pub(super) limits: OriginLimits,
    pub(super) selector: Option<Arc<dyn ModelSelector>>,
    pub(super) record_source: Option<Arc<dyn RecordSource>>,
    pub(super) refresh: RefreshPolicy,
    pub(super) client_options: ClientOptions,
}

/// The parts of a pool that are not slots.
#[derive(Default)]
pub(super) struct Parts {
    pub(super) limits: OriginLimits,
    pub(super) selector: Option<Arc<dyn ModelSelector>>,
    pub(super) record_source: Option<Arc<dyn RecordSource>>,
    pub(super) refresh: RefreshPolicy,
    pub(super) client_options: ClientOptions,
}

impl PoolState {
    pub(super) fn new(slots: Vec<ModelSlot>, parts: Parts) -> Self {
        Self {
            slots: RwLock::new(Slots::new(slots)),
            cooling: Mutex::new(HashMap::new()),
            cleartext_warned: Mutex::new(BTreeSet::new()),
            refresh_gate: tokio::sync::Mutex::new(()),
            refresh_done: AtomicU64::new(0),
            refresh_failed: AtomicU64::new(0),
            refresh_failed_at: Mutex::new(None),
            limits: parts.limits,
            selector: parts.selector,
            record_source: parts.record_source,
            refresh: parts.refresh,
            client_options: parts.client_options,
        }
    }

    #[cfg(test)]
    pub(crate) fn for_tests(slots: Vec<ModelSlot>) -> Self {
        Self::new(slots, Parts::default())
    }

    fn read(&self) -> RwLockReadGuard<'_, Slots> {
        self.slots.read().unwrap_or_else(PoisonError::into_inner)
    }

    /// A shared snapshot of every position, tombstones included: an index into it is a `SlotRef`.
    pub(crate) fn slots(&self) -> Arc<[ModelSlot]> {
        Arc::clone(&self.read().snapshot)
    }

    /// The live slots, in position order.
    pub(crate) fn live_slots(&self) -> Vec<ModelSlot> {
        let slots = self.read();
        slots.positions().map(|at| slots.list[at].clone()).collect()
    }

    /// One slot. `None` for an unknown position and for a tombstone.
    pub(crate) fn slot(&self, index: usize) -> Option<ModelSlot> {
        let slots = self.read();
        slots.born.get(index).copied().flatten()?;
        slots.list.get(index).cloned()
    }

    /// Adds `slot` unless the pool has the same model at the same origin, under one write lock (D83).
    ///
    /// The caps are `RefreshPolicy.max_slots` over every live slot and `max_quarantined` over the quarantined
    /// ones. A full cap makes room by evicting the oldest quarantined slot; a trusted slot is never evicted.
    /// When no quarantined slot can make room the slot is refused.
    pub(super) fn append_if_new(&self, slot: ModelSlot) -> Admit {
        let info = slot.model.describe();
        let key = info.origin.as_ref().map(origin_key);
        let mut slots = self.slots.write().unwrap_or_else(PoisonError::into_inner);
        let duplicate = slots.positions().any(|at| {
            let have = &slots.list[at];
            have.model.model_id() == info.model_id
                && slot_origin(have).map(|o| origin_key(&o)) == key
        });
        if duplicate {
            return Admit::Duplicate;
        }
        let max_quarantined = self.refresh.max_quarantined as usize;
        let max_slots = self.refresh.max_slots as usize;
        // plan first and change nothing until the slot is sure to fit: a refused record evicts nothing
        let is_quarantined = slot.trust == SlotTrust::Quarantined;
        if is_quarantined && max_quarantined == 0 {
            return Admit::Refused;
        }
        let evict_for_quarantine = is_quarantined && slots.quarantined() >= max_quarantined;
        let after_live = slots.live() - usize::from(evict_for_quarantine);
        let after_quarantined = slots.quarantined() - usize::from(evict_for_quarantine);
        let evict_for_slots = after_live >= max_slots;
        if evict_for_slots && after_quarantined == 0 {
            return Admit::Refused;
        }
        for _ in 0..usize::from(evict_for_quarantine) + usize::from(evict_for_slots) {
            if let Some(oldest) = slots.oldest_quarantined() {
                slots.evict(oldest);
            }
        }
        slots.place(slot);
        slots.refresh_snapshot();
        Admit::Added
    }

    /// Whether the pool has `model_id` at `origin` already (a cheap pre-check; `append_if_new` decides).
    pub(super) fn contains(&self, model_id: &str, origin: &Url) -> bool {
        let key = origin_key(origin);
        let slots = self.read();
        slots.positions().any(|at| {
            let have = &slots.list[at];
            have.model.model_id() == model_id
                && slot_origin(have).is_some_and(|o| origin_key(&o) == key)
        })
    }

    /// Whether a trusted slot uses `origin` (D83).
    pub(super) fn trusted_origin(&self, origin: &Url) -> bool {
        let key = origin_key(origin);
        let slots = self.read();
        slots.positions().any(|at| {
            let slot = &slots.list[at];
            slot.trust == SlotTrust::Trusted
                && slot_origin(slot).is_some_and(|o| origin_key(&o) == key)
        })
    }

    /// Makes the quarantined slots of `origin` trusted, every one of them, including any added at that origin
    /// since the warning. Returns whether anything changed.
    pub(super) fn promote(&self, origin: &Url) -> bool {
        let key = origin_key(origin);
        let mut changed = false;
        let mut slots = self.slots.write().unwrap_or_else(PoisonError::into_inner);
        let live: Vec<usize> = slots.positions().collect();
        for at in live {
            let slot = &mut slots.list[at];
            if slot.trust == SlotTrust::Quarantined
                && slot_origin(slot).is_some_and(|o| origin_key(&o) == key)
            {
                slot.trust = SlotTrust::Trusted;
                changed = true;
            }
        }
        if changed {
            slots.refresh_snapshot();
        }
        changed
    }

    pub(super) fn cooling(&self) -> MutexGuard<'_, HashMap<usize, Instant>> {
        self.cooling.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Warns once per origin when a key is about to travel in clear text (a non-loopback `http` origin).
    pub(super) fn warn_cleartext_key(&self, origin: &Url) {
        if !cleartext(origin) {
            return;
        }
        let first = self
            .cleartext_warned
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(origin_key(origin));
        if first {
            crate::obs::key_in_clear_text(origin);
        }
    }
}

/// Whether a key sent to `origin` would travel unencrypted: `http` to anything but this machine.
pub(super) fn cleartext(origin: &Url) -> bool {
    if origin.scheme() != "http" {
        return false;
    }
    let host = origin.host_str().unwrap_or_default();
    match host.trim_matches(['[', ']']).parse::<IpAddr>() {
        Ok(ip) => !ip.is_loopback(),
        Err(_) => !host.eq_ignore_ascii_case("localhost"),
    }
}

/// The request origin of a slot, when the client knows it.
pub(super) fn slot_origin(slot: &ModelSlot) -> Option<Url> {
    slot.model.describe().origin
}

/// A `ModelInfo` for tests: `ModelInfo` is non-exhaustive, so it is filled in field by field.
#[cfg(test)]
pub(crate) fn test_info(id: &str, origin: Option<&str>) -> llm_discovery_client::ModelInfo {
    let mut info = llm_discovery_client::ModelInfo::new(id);
    info.origin = origin.map(|text| Url::parse(text).expect("a test origin"));
    info
}

impl std::fmt::Debug for PoolState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PoolState")
            .field("slots", &self.read().live())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pool::RefreshPolicy;

    fn at(id: &str, origin: &str, trust: SlotTrust) -> ModelSlot {
        let info = test_info(id, Some(origin));
        ModelSlot::new(
            Arc::new(MockChatModel::new(id).with_info(info)) as Arc<dyn ChatModel>,
            None,
        )
        .with_trust(trust)
    }

    fn state(policy: RefreshPolicy) -> PoolState {
        PoolState::new(
            vec![at("base", "http://known:1/", SlotTrust::Trusted)],
            Parts {
                refresh: policy,
                ..Parts::default()
            },
        )
    }

    fn ids(state: &PoolState) -> Vec<String> {
        state
            .live_slots()
            .iter()
            .map(|s| s.model.model_id().to_owned())
            .collect()
    }

    fn quarantined(n: u32) -> ModelSlot {
        at(
            &format!("q{n}"),
            &format!("http://q{n}:1/"),
            SlotTrust::Quarantined,
        )
    }

    fn trusted(n: u32) -> ModelSlot {
        at(
            &format!("t{n}"),
            &format!("http://t{n}:1/"),
            SlotTrust::Trusted,
        )
    }

    #[test]
    fn a_duplicate_is_refused_under_one_lock() {
        let state = state(RefreshPolicy::default());
        let again = at("base", "http://known:1/v1", SlotTrust::Trusted);
        assert_eq!(state.append_if_new(again), Admit::Duplicate);
        let other_origin = at("base", "http://elsewhere:1/", SlotTrust::Quarantined);
        assert_eq!(state.append_if_new(other_origin), Admit::Added);
        assert_eq!(state.live_slots().len(), 2);
    }

    #[test]
    fn the_quarantine_cap_evicts_the_oldest_quarantined_slot_and_keeps_every_index() {
        let state = state(RefreshPolicy::default().with_max_quarantined(2));
        assert_eq!(state.append_if_new(quarantined(0)), Admit::Added);
        assert_eq!(state.append_if_new(quarantined(1)), Admit::Added);
        assert_eq!(state.slots().len(), 3);
        assert_eq!(state.append_if_new(quarantined(2)), Admit::Added);
        // q0 (the oldest) went; its position now holds q2; the trusted slot never moved
        assert_eq!(ids(&state), ["base", "q2", "q1"]);
        assert_eq!(state.slots().len(), 3, "no growth: the position was reused");
        assert_eq!(state.slot(0).unwrap().model.model_id(), "base");
        assert_eq!(state.slot(1).unwrap().model.model_id(), "q2");
    }

    #[test]
    fn many_quarantined_records_never_grow_the_list_past_the_cap() {
        let state = state(RefreshPolicy::default());
        for n in 0..500 {
            state.append_if_new(quarantined(n));
        }
        assert_eq!(state.live_slots().len(), 1 + 32);
        assert_eq!(state.slots().len(), 1 + 32);
    }

    #[test]
    fn an_evicted_position_has_no_slot_and_is_not_a_trusted_origin() {
        let state = state(RefreshPolicy::default().with_max_quarantined(1));
        for n in 0..3 {
            state.append_if_new(quarantined(n));
        }
        assert_eq!(state.live_slots().len(), 2);
        assert!(!state.trusted_origin(&Url::parse("http://q0:1/").unwrap()));
        assert!(state.slot(99).is_none());
        // the tombstone of a slot that was evicted before it was reused: fill it and evict back
        let mut tomb = Slots::new(vec![trusted(0), quarantined(0)]);
        tomb.evict(1);
        assert!(tomb.born[1].is_none());
        assert_eq!(tomb.live(), 1);
    }

    #[test]
    fn the_total_cap_makes_room_from_quarantine_and_otherwise_refuses() {
        let state = state(RefreshPolicy::default().with_max_slots(3));
        assert_eq!(state.append_if_new(trusted(1)), Admit::Added);
        assert_eq!(state.append_if_new(quarantined(0)), Admit::Added);
        // full: a trusted newcomer evicts the quarantined slot
        assert_eq!(state.append_if_new(trusted(2)), Admit::Added);
        assert_eq!(ids(&state), ["base", "t1", "t2"]);
        // full of trusted slots: nothing may be evicted
        assert_eq!(state.append_if_new(trusted(3)), Admit::Refused);
        assert_eq!(state.append_if_new(quarantined(1)), Admit::Refused);
        assert_eq!(ids(&state), ["base", "t1", "t2"]);
    }

    #[test]
    fn a_refused_record_evicts_nothing_and_leaves_the_snapshot_alone() {
        // one quarantined slot at the quarantine cap, and the total cap full of the rest
        let state = state(
            RefreshPolicy::default()
                .with_max_slots(2)
                .with_max_quarantined(1),
        );
        assert_eq!(state.append_if_new(quarantined(0)), Admit::Added);
        let before = state.slots();
        // a trusted newcomer needs room: the quarantined slot goes, which is allowed
        // but a second quarantined newcomer replaces the first, never growing the pool
        assert_eq!(state.append_if_new(quarantined(1)), Admit::Added);
        assert_eq!(state.live_slots().len(), 2);
        assert!(
            !Arc::ptr_eq(&before, &state.slots()),
            "a change refreshes the snapshot"
        );
        // with the cap at zero nothing is touched
        let zero = super::tests::state(RefreshPolicy::default().with_max_quarantined(0));
        let snap = zero.slots();
        assert_eq!(zero.append_if_new(quarantined(0)), Admit::Refused);
        assert!(Arc::ptr_eq(&snap, &zero.slots()));
    }

    #[test]
    fn a_record_refused_after_the_quarantine_check_evicts_nothing() {
        // the builder's slots are not capped: three trusted ones and a quarantined one are live at
        // `max_slots` 2. A quarantined newcomer is over the quarantine cap, so the old slot would go; but the
        // total cap would still be full of trusted slots, so the newcomer is refused, and the old one stays.
        let state = PoolState::new(
            vec![trusted(0), trusted(1), trusted(2), quarantined(0)],
            Parts {
                refresh: RefreshPolicy::default()
                    .with_max_slots(2)
                    .with_max_quarantined(1),
                ..Parts::default()
            },
        );
        let before = state.slots();
        let ids_before = ids(&state);
        assert_eq!(state.append_if_new(quarantined(1)), Admit::Refused);
        assert_eq!(
            ids(&state),
            ids_before,
            "the quarantined slot is still there"
        );
        assert!(Arc::ptr_eq(&before, &state.slots()));
    }

    #[test]
    fn a_quarantine_cap_of_zero_refuses_quarantined_slots() {
        let state = state(RefreshPolicy::default().with_max_quarantined(0));
        assert_eq!(state.append_if_new(quarantined(0)), Admit::Refused);
    }

    #[test]
    fn promote_trusts_every_quarantined_slot_of_the_origin() {
        let state = state(RefreshPolicy::default());
        state.append_if_new(at("a", "http://q:1/", SlotTrust::Quarantined));
        state.append_if_new(at("b", "http://q:1/", SlotTrust::Quarantined));
        assert!(state.promote(&Url::parse("http://q:1/x").unwrap()));
        assert!(
            state
                .live_slots()
                .iter()
                .all(|s| s.trust == SlotTrust::Trusted)
        );
        assert!(
            state.slots().iter().all(|s| s.trust == SlotTrust::Trusted),
            "the snapshot follows"
        );
    }

    #[test]
    fn clear_text_means_http_to_anything_but_this_machine() {
        let url = |text: &str| Url::parse(text).unwrap();
        assert!(cleartext(&url("http://10.0.0.5:11434/")));
        assert!(cleartext(&url("http://api.example.com/")));
        assert!(!cleartext(&url("http://127.0.0.1:9/")));
        assert!(!cleartext(&url("http://[::1]:9/")));
        assert!(!cleartext(&url("http://localhost:9/")));
        assert!(!cleartext(&url("https://api.example.com/")));
    }
}
