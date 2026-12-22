//! The `HistoryStore` seam and its lock (TRD 4.12).

use std::collections::HashSet;
use std::fmt;
use std::sync::{Arc, LazyLock, Mutex, PoisonError};

use super::record::{LoadReport, NewRecord, Record, SessionState};
use crate::error::StoreError;
use crate::ids::{BoxFuture, SessionId};

/// Process-wide table of sessions locked through the default [`HistoryStore::lock`], keyed by the store's
/// address and the session id.
static IN_PROCESS_LOCKS: LazyLock<Mutex<HashSet<(usize, SessionId)>>> =
    LazyLock::new(|| Mutex::new(HashSet::new()));

/// A held single-writer lock on a session. Dropping it releases the lock.
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::StoreLock;
///
/// let lock = StoreLock::new(());
/// drop(lock);
/// ```
pub struct StoreLock {
    _guard: Box<dyn Send + Sync>,
}

impl StoreLock {
    /// A lock whose release is the drop of `guard`.
    pub fn new(guard: impl Send + Sync + 'static) -> Self {
        Self {
            _guard: Box::new(guard),
        }
    }
}

impl fmt::Debug for StoreLock {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("StoreLock")
    }
}

/// Releases an in-process lock table entry when dropped.
struct InProcessGuard {
    key: (usize, SessionId),
}

impl Drop for InProcessGuard {
    fn drop(&mut self) {
        IN_PROCESS_LOCKS
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(&self.key);
    }
}

/// Where a session's records live.
///
/// Not cancel-safe: a dropped `append` may still land (D46). One writer per session is the caller's contract;
/// `lock` makes it hold across processes where the backend can. Appending `Reset` or `Compaction` is atomic:
/// after `Ok`, no load returns the replaced records in the window (D87).
pub trait HistoryStore: Send + Sync {
    /// Loads the live window of a session, and what the load repaired. A missing session is an empty state.
    fn load<'a>(
        &'a self,
        id: &'a SessionId,
    ) -> BoxFuture<'a, Result<(SessionState, LoadReport), StoreError>>;

    /// Appends a record and returns it with its sequence number and time.
    ///
    /// The session does not hand the store its own append guard, so the store must serialize its writes per
    /// session itself: once an append has started, it must finish before the next append to the same session
    /// starts, even when the first future was dropped. `FileStore` does this with a per-session slot, and
    /// `MemoryStore` because its append is synchronous. A store over a network or another async backend needs
    /// the same (a per-session async mutex held by a spawned task, not by the future).
    fn append<'a>(
        &'a self,
        id: &'a SessionId,
        record: NewRecord,
    ) -> BoxFuture<'a, Result<Record, StoreError>>;

    /// The directory that holds this store's files, when it has one. The fs toolkit protects it, so a file tool
    /// can never read or rewrite a session file (D255). The default is `None`: a store with no location on disk.
    /// A store that keeps files elsewhere than in memory should return where, or the fs toolkit warns that it
    /// cannot protect it.
    fn location(&self) -> Option<&std::path::Path> {
        None
    }

    /// Takes the single-writer lock. The default holds it in this process only; a file store overrides it with
    /// a cross-process lock.
    ///
    /// The default keys the lock on the store's address, so a zero-sized store type would give every instance
    /// the same key. Give the store a field, or override this method.
    fn lock<'a>(&'a self, id: &'a SessionId) -> BoxFuture<'a, Result<StoreLock, StoreError>> {
        // The store's address tells two stores apart; the lock lives no longer than a `Session` holds the store.
        let store_key = std::ptr::from_ref(self).cast::<()>() as usize;
        Box::pin(async move {
            let key = (store_key, id.clone());
            let fresh = IN_PROCESS_LOCKS
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .insert(key.clone());
            if fresh {
                Ok(StoreLock::new(InProcessGuard { key }))
            } else {
                Err(StoreError::Locked { id: id.clone() })
            }
        })
    }
}

impl<T: HistoryStore + ?Sized> HistoryStore for Arc<T> {
    fn load<'a>(
        &'a self,
        id: &'a SessionId,
    ) -> BoxFuture<'a, Result<(SessionState, LoadReport), StoreError>> {
        (**self).load(id)
    }

    fn append<'a>(
        &'a self,
        id: &'a SessionId,
        record: NewRecord,
    ) -> BoxFuture<'a, Result<Record, StoreError>> {
        (**self).append(id, record)
    }

    fn lock<'a>(&'a self, id: &'a SessionId) -> BoxFuture<'a, Result<StoreLock, StoreError>> {
        (**self).lock(id)
    }

    fn location(&self) -> Option<&std::path::Path> {
        (**self).location()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Not zero-sized, so that two instances have two addresses (the default lock keys on the address).
    struct Nothing(#[allow(dead_code)] u8);

    impl HistoryStore for Nothing {
        fn load<'a>(
            &'a self,
            _id: &'a SessionId,
        ) -> BoxFuture<'a, Result<(SessionState, LoadReport), StoreError>> {
            Box::pin(async { Ok((SessionState::default(), LoadReport::new())) })
        }

        fn append<'a>(
            &'a self,
            _id: &'a SessionId,
            _record: NewRecord,
        ) -> BoxFuture<'a, Result<Record, StoreError>> {
            Box::pin(async { Err(StoreError::backend("read only")) })
        }
    }

    #[tokio::test]
    async fn default_lock_is_exclusive_per_store_and_session_and_released_on_drop() {
        let store = Nothing(0);
        let id = SessionId::new("s").unwrap();
        let other = SessionId::new("t").unwrap();
        let first = store.lock(&id).await.unwrap();
        assert!(matches!(
            store.lock(&id).await,
            Err(StoreError::Locked { .. })
        ));
        let second = store.lock(&other).await.unwrap();
        let other_store = Nothing(1);
        let third = other_store.lock(&id).await.unwrap();
        drop(first);
        let again = store.lock(&id).await.unwrap();
        drop((second, third, again));
    }

    #[tokio::test]
    async fn arc_store_forwards_to_the_inner_store() {
        let shared: Arc<dyn HistoryStore> = Arc::new(Nothing(2));
        let id = SessionId::new("s").unwrap();
        let held = shared.lock(&id).await.unwrap();
        let clone = shared.clone();
        assert!(matches!(
            clone.lock(&id).await,
            Err(StoreError::Locked { .. })
        ));
        assert!(shared.load(&id).await.is_ok());
        assert!(shared.append(&id, NewRecord::Reset).await.is_err());
        drop(held);
        assert_eq!(format!("{:?}", StoreLock::new(())), "StoreLock");
    }
}
