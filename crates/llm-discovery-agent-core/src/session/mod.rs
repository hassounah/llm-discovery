//! Sessions and stores (TRD 4.12). Step 2.1 declares the vocabulary; `Session`'s constructors and methods, the
//! projection and `MemoryStore`'s behaviour are step 3.1.

mod memory;
mod project;
mod record;
mod store;

#[cfg(feature = "file-store")]
#[cfg_attr(docsrs, doc(cfg(feature = "file-store")))]
pub mod file;

use std::fmt;
use std::sync::Arc;

pub use memory::MemoryStore;
pub use record::{
    CompactionStats, LoadReport, NewRecord, Record, RecordFinish, SeqGap, SessionState, SkipReason,
    SkippedLine,
};
pub use store::{HistoryStore, StoreLock};

use crate::ids::SessionId;

/// A conversation: an id, a store and the single-writer state (D43). Cheap to clone.
///
/// Open one with `Session::open`, `Session::open_or_create`, `Session::seed` or `Session::transient`.
#[derive(Clone)]
pub struct Session {
    id: SessionId,
    store: Arc<dyn HistoryStore>,
}

impl Session {
    /// A session over `store`. The step that adds the constructors (3.1) takes the lock and loads the state first.
    #[cfg_attr(not(test), allow(dead_code))] // used by the constructors of step 3.1
    pub(crate) fn from_parts(id: SessionId, store: Arc<dyn HistoryStore>) -> Self {
        Self { id, store }
    }

    /// The session's id.
    #[must_use]
    pub fn id(&self) -> &SessionId {
        &self.id
    }

    /// The store behind the session.
    #[cfg_attr(not(test), allow(dead_code))] // used by the loop in step 3.1
    pub(crate) fn store(&self) -> &Arc<dyn HistoryStore> {
        &self.store
    }
}

impl fmt::Debug for Session {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Session")
            .field("id", &self.id)
            .finish_non_exhaustive()
    }
}

/// The result of opening a session: the session and what loading it repaired. Destructure it with `..`, because
/// it is `#[non_exhaustive]`.
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::Opened;
///
/// fn describe(opened: Opened) -> bool {
///     let Opened { session, report, .. } = opened;
///     report.is_clean() && session.id().as_str().len() > 0
/// }
/// ```
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct Opened {
    /// The open session.
    pub session: Session,
    /// What the load skipped or repaired.
    pub report: LoadReport,
}

impl Opened {
    /// The result of opening `session`.
    #[must_use]
    pub fn new(session: Session, report: LoadReport) -> Self {
        Self { session, report }
    }

    /// The session, logging a warning when the report is not clean (D103).
    #[must_use]
    pub fn into_session(self) -> Session {
        if !self.report.is_clean() {
            crate::obs::load_report_not_clean(&self.report);
        }
        self.session
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::StoreError;
    use crate::ids::BoxFuture;

    struct Null;

    impl HistoryStore for Null {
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
            Box::pin(async { Err(StoreError::backend("null")) })
        }
    }

    #[test]
    fn session_exposes_its_id_and_hides_the_store_in_debug() {
        let session = Session::from_parts(SessionId::new("demo").unwrap(), Arc::new(Null));
        assert_eq!(session.id().as_str(), "demo");
        assert_eq!(session.clone().id(), session.id());
        assert!(format!("{session:?}").contains("demo"));
        assert!(Arc::ptr_eq(session.store(), session.clone().store()));
    }

    #[test]
    fn opened_into_session_returns_the_session() {
        let session = Session::from_parts(SessionId::new("s").unwrap(), Arc::new(Null));
        let clean = Opened::new(session.clone(), LoadReport::new());
        assert_eq!(clean.into_session().id().as_str(), "s");
        let dirty = Opened::new(
            session,
            LoadReport {
                torn_tail: true,
                ..LoadReport::default()
            },
        );
        assert_eq!(dirty.into_session().id().as_str(), "s");
    }
}
