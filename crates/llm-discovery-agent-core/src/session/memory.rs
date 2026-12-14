//! `MemoryStore`: the in-process history store (TRD 4.12). Declared in step 2.1; its `HistoryStore` behaviour
//! and the contract tests are step 3.1.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use super::record::Record;
use crate::ids::SessionId;

/// A history store that keeps records in memory. Clones share the records.
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::MemoryStore;
///
/// let store = MemoryStore::new();
/// let shared = store.clone();
/// # let _ = shared;
/// ```
#[derive(Clone, Default)]
pub struct MemoryStore {
    #[cfg_attr(not(test), allow(dead_code))] // read by the HistoryStore impl of step 3.1
    records: Arc<Mutex<BTreeMap<SessionId, Vec<Record>>>>,
}

impl MemoryStore {
    /// An empty store.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl std::fmt::Debug for MemoryStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MemoryStore").finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clones_share_the_same_records() {
        let store = MemoryStore::new();
        let clone = store.clone();
        assert!(Arc::ptr_eq(&store.records, &clone.records));
        assert_eq!(format!("{store:?}"), "MemoryStore { .. }");
    }
}
