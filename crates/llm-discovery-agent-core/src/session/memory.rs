//! `MemoryStore`: the in-process history store (TRD 4.12, D87). Reset and Compaction switch the generation
//! atomically: after `Ok`, a load never returns a replaced record.

use std::collections::{BTreeMap, HashSet};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use super::project::open_turn;
use super::record::{LoadReport, NewRecord, Record, SessionState};
use super::store::{HistoryStore, StoreLock};
use crate::error::StoreError;
use crate::ids::{BoxFuture, Seq, SessionId, Timestamp};

/// One session's live window.
#[derive(Default)]
struct Entry {
    window: Vec<Record>,
    last_seq: u64,
    generation: u32,
}

#[derive(Default)]
struct Shared {
    sessions: Mutex<BTreeMap<SessionId, Entry>>,
    locks: Mutex<HashSet<SessionId>>,
}

fn guard<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Releases the in-process lock of a session when dropped.
struct Held {
    shared: Arc<Shared>,
    id: SessionId,
}

impl Drop for Held {
    fn drop(&mut self) {
        guard(&self.shared.locks).remove(&self.id);
    }
}

/// A history store that keeps records in memory. Clones share the records and the lock table.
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
    shared: Arc<Shared>,
}

impl MemoryStore {
    /// An empty store.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn load_now(&self, id: &SessionId) -> (SessionState, LoadReport) {
        let sessions = guard(&self.shared.sessions);
        let mut state = SessionState::new(id.clone());
        let mut report = LoadReport::new();
        if let Some(entry) = sessions.get(id) {
            state.records = entry.window.clone();
            state.last_seq = Seq(entry.last_seq);
            state.generation = entry.generation;
            for record in &entry.window {
                match record {
                    Record::Compaction { summary, .. } => state.summary = Some(summary.clone()),
                    Record::TurnEnd { usage, .. } => state.usage.add(usage),
                    Record::Message { .. } | Record::Reset { .. } => {}
                }
            }
            report.closed_open_turn = open_turn(&entry.window).is_some();
        }
        (state, report)
    }

    fn append_now(&self, id: &SessionId, record: NewRecord) -> Record {
        let mut sessions = guard(&self.shared.sessions);
        let entry = sessions.entry(id.clone()).or_default();
        entry.last_seq = entry.last_seq.saturating_add(1);
        let stored = record
            .clone()
            .into_record(Seq(entry.last_seq), Timestamp::now());
        match &record {
            NewRecord::Reset => {
                entry.window = vec![stored.clone()];
                entry.generation = entry.generation.saturating_add(1);
            }
            NewRecord::Compaction { kept_from, .. } => {
                entry.window.retain(|kept| kept.seq() >= *kept_from);
                entry.window.push(stored.clone());
                entry.generation = entry.generation.saturating_add(1);
            }
            NewRecord::Message { .. } | NewRecord::TurnEnd { .. } => {
                entry.window.push(stored.clone());
            }
        }
        stored
    }
}

impl HistoryStore for MemoryStore {
    fn load<'a>(
        &'a self,
        id: &'a SessionId,
    ) -> BoxFuture<'a, Result<(SessionState, LoadReport), StoreError>> {
        Box::pin(async move { Ok(self.load_now(id)) })
    }

    fn append<'a>(
        &'a self,
        id: &'a SessionId,
        record: NewRecord,
    ) -> BoxFuture<'a, Result<Record, StoreError>> {
        Box::pin(async move { Ok(self.append_now(id, record)) })
    }

    fn lock<'a>(&'a self, id: &'a SessionId) -> BoxFuture<'a, Result<StoreLock, StoreError>> {
        Box::pin(async move {
            if guard(&self.shared.locks).insert(id.clone()) {
                Ok(StoreLock::new(Held {
                    shared: Arc::clone(&self.shared),
                    id: id.clone(),
                }))
            } else {
                Err(StoreError::Locked { id: id.clone() })
            }
        })
    }
}

impl std::fmt::Debug for MemoryStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MemoryStore").finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use llm_discovery_client::Message;

    use super::*;
    use crate::ids::TurnId;
    use crate::outcome::{StopReason, UsageTotals};
    use crate::session::record::CompactionStats;

    fn id(name: &str) -> SessionId {
        SessionId::new(name).unwrap()
    }

    fn turn() -> TurnId {
        TurnId::from_string("t1")
    }

    async fn push(store: &MemoryStore, s: &SessionId, text: &str) -> Record {
        store
            .append(s, NewRecord::message(turn(), Message::human(text)))
            .await
            .unwrap()
    }

    #[test]
    fn clones_share_the_same_records() {
        let store = MemoryStore::new();
        let clone = store.clone();
        assert!(Arc::ptr_eq(&store.shared, &clone.shared));
        assert_eq!(format!("{store:?}"), "MemoryStore { .. }");
    }

    #[tokio::test]
    async fn a_missing_session_loads_empty_and_clean() {
        let store = MemoryStore::new();
        let (state, report) = store.load(&id("none")).await.unwrap();
        assert!(state.records.is_empty());
        assert_eq!(state.last_seq, Seq(0));
        assert_eq!(state.generation, 0);
        assert!(report.is_clean());
    }

    #[tokio::test]
    async fn appends_get_rising_seqs_and_clones_see_them() {
        let store = MemoryStore::new();
        let s = id("s");
        assert_eq!(push(&store, &s, "a").await.seq(), Seq(1));
        assert_eq!(push(&store, &s, "b").await.seq(), Seq(2));
        let (state, _) = store.clone().load(&s).await.unwrap();
        assert_eq!(state.records.len(), 2);
        assert_eq!(state.last_seq, Seq(2));
        let (other, _) = store.load(&id("other")).await.unwrap();
        assert!(other.records.is_empty());
    }

    #[tokio::test]
    async fn a_reset_switches_the_generation_atomically() {
        let store = MemoryStore::new();
        let s = id("s");
        push(&store, &s, "a").await;
        let reset = store.append(&s, NewRecord::Reset).await.unwrap();
        let (state, _) = store.load(&s).await.unwrap();
        assert_eq!(state.records, [reset]);
        assert_eq!(state.generation, 1);
        push(&store, &s, "b").await;
        let (after, _) = store.clone().load(&s).await.unwrap();
        assert_eq!(after.records.len(), 2);
        assert!(
            after
                .records
                .iter()
                .all(|r| !matches!(r, Record::Message { seq: Seq(1), .. }))
        );
        assert_eq!(after.last_seq, Seq(3));
    }

    #[tokio::test]
    async fn a_compaction_keeps_the_records_from_kept_from_and_sets_the_summary() {
        let store = MemoryStore::new();
        let s = id("s");
        push(&store, &s, "a").await;
        push(&store, &s, "b").await;
        push(&store, &s, "c").await;
        store
            .append(
                &s,
                NewRecord::compaction("sum", Seq(3), CompactionStats::new(2, 10, 2)),
            )
            .await
            .unwrap();
        let (state, _) = store.load(&s).await.unwrap();
        assert_eq!(state.summary.as_deref(), Some("sum"));
        assert_eq!(state.generation, 1);
        let seqs: Vec<u64> = state.records.iter().map(|r| r.seq().0).collect();
        assert_eq!(seqs, [3, 4]);
        assert_eq!(state.last_seq, Seq(4));
    }

    #[tokio::test]
    async fn usage_is_the_sum_of_the_turn_ends_in_the_window() {
        let store = MemoryStore::new();
        let s = id("s");
        let mut usage = UsageTotals::new();
        usage.model_calls = 2;
        for _ in 0..2 {
            store
                .append(
                    &s,
                    NewRecord::turn_end(turn(), StopReason::Completed, usage),
                )
                .await
                .unwrap();
        }
        let (state, _) = store.load(&s).await.unwrap();
        assert_eq!(state.usage.model_calls, 4);
    }

    #[tokio::test]
    async fn the_report_flags_an_open_last_turn() {
        let store = MemoryStore::new();
        let s = id("s");
        push(&store, &s, "a").await;
        assert!(store.load(&s).await.unwrap().1.closed_open_turn);
        store
            .append(
                &s,
                NewRecord::turn_end(turn(), StopReason::Completed, UsageTotals::new()),
            )
            .await
            .unwrap();
        assert!(!store.load(&s).await.unwrap().1.closed_open_turn);
    }

    #[tokio::test]
    async fn the_lock_is_shared_by_clones_and_released_on_drop() {
        let store = MemoryStore::new();
        let s = id("s");
        let held = store.lock(&s).await.unwrap();
        assert!(matches!(
            store.clone().lock(&s).await,
            Err(StoreError::Locked { .. })
        ));
        assert!(store.lock(&id("other")).await.is_ok());
        drop(held);
        assert!(store.lock(&s).await.is_ok());
    }

    #[test]
    fn a_poisoned_table_is_recovered() {
        let store = MemoryStore::new();
        let shared = Arc::clone(&store.shared);
        let _ = std::thread::spawn(move || {
            let _held = shared.sessions.lock().unwrap();
            panic!("poison");
        })
        .join();
        assert!(guard(&store.shared.sessions).is_empty());
        let (state, _) = store.load_now(&id("s"));
        assert!(state.records.is_empty());
    }
}
