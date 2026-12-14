//! The state clones of a pool share (D30): the slots, the health memory, the limits and the app's seams.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, RwLock, RwLockReadGuard};

use llm_discovery_client::{ClientOptions, Url};
use tokio::time::Instant;

use super::limits::{OriginLimits, origin_key};
use super::traits::{ModelSelector, RecordSource};
use super::{ModelSlot, RefreshPolicy, SlotTrust};

/// Everything a pool and its clones share. Slots are only ever appended, so an index stays valid.
pub(crate) struct PoolState {
    slots: RwLock<Vec<ModelSlot>>,
    /// Slots in a failure cool-down, with the time it ends (D108).
    cooling: Mutex<HashMap<usize, Instant>>,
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
            slots: RwLock::new(slots),
            cooling: Mutex::new(HashMap::new()),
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

    fn read(&self) -> RwLockReadGuard<'_, Vec<ModelSlot>> {
        self.slots.read().unwrap_or_else(PoisonError::into_inner)
    }

    /// A snapshot of the slots.
    pub(crate) fn slots(&self) -> Vec<ModelSlot> {
        self.read().clone()
    }

    /// One slot.
    pub(crate) fn slot(&self, index: usize) -> Option<ModelSlot> {
        self.read().get(index).cloned()
    }

    /// Appends slots and returns the index of the first.
    pub(super) fn append(&self, new: Vec<ModelSlot>) {
        self.slots
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .extend(new);
    }

    /// Whether a trusted slot uses `origin` (D83).
    pub(super) fn trusted_origin(&self, origin: &Url) -> bool {
        let key = origin_key(origin);
        self.read().iter().any(|slot| {
            slot.trust == SlotTrust::Trusted
                && slot_origin(slot).is_some_and(|o| origin_key(&o) == key)
        })
    }

    /// Makes the quarantined slots of `origin` trusted. Returns whether anything changed.
    pub(super) fn promote(&self, origin: &Url) -> bool {
        let key = origin_key(origin);
        let mut changed = false;
        let mut slots = self.slots.write().unwrap_or_else(PoisonError::into_inner);
        for slot in slots.iter_mut() {
            if slot.trust == SlotTrust::Quarantined
                && slot_origin(slot).is_some_and(|o| origin_key(&o) == key)
            {
                slot.trust = SlotTrust::Trusted;
                changed = true;
            }
        }
        changed
    }

    pub(super) fn cooling(&self) -> MutexGuard<'_, HashMap<usize, Instant>> {
        self.cooling.lock().unwrap_or_else(PoisonError::into_inner)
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
            .field("slots", &self.read().len())
            .finish_non_exhaustive()
    }
}
