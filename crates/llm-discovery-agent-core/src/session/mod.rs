//! Sessions and stores (TRD 4.12): `Session` (the writer lock, the append mutex, the cached state and the stale
//! flag), the in-memory store and the projection of records into the model's view.

mod grants;
mod memory;
pub(crate) mod project;
mod record;
mod store;

#[cfg(feature = "file-store")]
#[cfg_attr(docsrs, doc(cfg(feature = "file-store")))]
pub mod file;

use std::fmt;
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use llm_discovery_client::Message;

pub use memory::MemoryStore;
pub use record::{
    CompactionStats, LoadReport, NewRecord, Record, RecordFinish, SeqGap, SessionState, SkipReason,
    SkippedLine,
};
pub use store::{HistoryStore, StoreLock};

use crate::config::Notices;
use crate::error::{AgentError, StoreError};
use crate::ids::{Seq, SessionId, TurnId};
use crate::outcome::{StopReason, UsageTotals};
use crate::policy::Grant;
use crate::run::Provenance;
use crate::supervisor::AdmissionError;

/// The source of `Inner::instance`.
static NEXT_INSTANCE: AtomicU64 = AtomicU64::new(1);

/// The cached state and whether it may be behind the store (D46).
struct Cache {
    state: SessionState,
    stale: bool,
}

struct Inner {
    id: SessionId,
    /// A number no other open session of this process has had, even one with the same id: what a context
    /// manager keys per-session state by, so a deleted and recreated session starts clean.
    instance: u64,
    store: Arc<dyn HistoryStore>,
    /// The writer lock, held for the life of the session. `None` for a transient session.
    _lock: Option<StoreLock>,
    /// The append mutex (D85). Owned guards, so a store can move one into a blocking closure. It never appears
    /// in a public signature.
    append: Arc<tokio::sync::Mutex<()>>,
    cache: Mutex<Cache>,
    /// Whether a turn runs in this session (a second one is refused at once).
    busy: AtomicBool,
    /// The notices of the agent that last ran a turn here, for `history()`.
    notices: Mutex<Option<Notices>>,
    /// The Session-scope grants of this object, in memory only (OD-18, D246). An `Arc<[Grant]>` swap cell: a
    /// reader clones the `Arc` under the lock and reads without it. `session/grants.rs` and `policy::grant`
    /// own every mutation.
    #[allow(dead_code)] // STUB(0008): AP1 reads it
    grants: Mutex<Arc<[Grant]>>,
}

/// A conversation: an id, a store and the single-writer state (D43). Cheap to clone; the writer lock is held
/// until the last clone is dropped.
///
/// Keep one `Session` (and clone it) for the life of a conversation: the context manager keeps what it summarized
/// per `Session` value, so a session opened again under the same id starts without it. That includes the summary
/// cool-down: with a new `Session` for every request, a summarizer that is failing is tried again on every turn.
///
/// Open one with `Session::open`, `Session::open_or_create`, `Session::seed` or `Session::transient`.
#[derive(Clone)]
pub struct Session {
    inner: Arc<Inner>,
}

/// Marks a session busy while a turn runs; dropping it frees the session.
pub(crate) struct Busy {
    inner: Arc<Inner>,
}

impl Drop for Busy {
    fn drop(&mut self) {
        self.inner.busy.store(false, Ordering::Release);
    }
}

/// A session that was never written has no records, no sequence numbers and no generation.
fn is_missing(state: &SessionState) -> bool {
    state.records.is_empty() && state.last_seq == Seq(0) && state.generation == 0
}

fn not_found(id: &SessionId) -> StoreError {
    StoreError::Io {
        op: "open",
        path: PathBuf::from(id.as_str()),
        source: Arc::new(io::Error::new(
            io::ErrorKind::NotFound,
            "no such session; use open_or_create to start one",
        )),
    }
}

impl Session {
    fn build(
        id: SessionId,
        store: Arc<dyn HistoryStore>,
        lock: Option<StoreLock>,
        mut state: SessionState,
    ) -> Self {
        state.id = Some(id.clone());
        Self {
            inner: Arc::new(Inner {
                id,
                instance: NEXT_INSTANCE.fetch_add(1, Ordering::Relaxed),
                store,
                _lock: lock,
                append: Arc::new(tokio::sync::Mutex::new(())),
                cache: Mutex::new(Cache {
                    state,
                    stale: false,
                }),
                busy: AtomicBool::new(false),
                notices: Mutex::new(None),
                grants: Mutex::new(Arc::from(Vec::new())),
            }),
        }
    }

    /// A session over `store` without a writer lock (a transient session, and tests).
    pub(crate) fn from_parts(id: SessionId, store: Arc<dyn HistoryStore>) -> Self {
        let state = SessionState::new(id.clone());
        Self::build(id, store, None, state)
    }

    async fn open_with(
        store: Arc<dyn HistoryStore>,
        id: SessionId,
        create: bool,
    ) -> Result<Opened, StoreError> {
        let lock = store.lock(&id).await?;
        let (state, report) = store.load(&id).await?;
        if !create && is_missing(&state) {
            return Err(not_found(&id));
        }
        let session = Self::build(id, store, Some(lock), state);
        Ok(Opened::new(session, report))
    }

    /// Opens an existing session: takes the writer lock and loads the records. A second open of the same id
    /// while the first is alive gives `StoreError::Locked` at once. A session that was never written gives
    /// `StoreError::Io` with `io::ErrorKind::NotFound`.
    ///
    /// # Errors
    ///
    /// `StoreError::Locked` when another `Session` holds the id, `StoreError::Io` when it does not exist, and
    /// whatever the store reports. A `StoreError::Backend` reason returned from here is not scrubbed: there is no
    /// agent redactor on this path.
    pub async fn open(store: Arc<dyn HistoryStore>, id: SessionId) -> Result<Opened, StoreError> {
        Self::open_with(store, id, false).await
    }

    /// Opens a session, creating it when it is missing.
    ///
    /// # Errors
    ///
    /// `StoreError::Locked` when another `Session` holds the id, and whatever the store reports. A
    /// `StoreError::Backend` reason returned from here is not scrubbed: there is no agent redactor on this path.
    pub async fn open_or_create(
        store: Arc<dyn HistoryStore>,
        id: SessionId,
    ) -> Result<Opened, StoreError> {
        Self::open_with(store, id, true).await
    }

    /// Imports `history` into a session that has no records yet. Each human message starts a turn, and every
    /// turn is closed with a `Completed` end.
    ///
    /// The caller's system and tool messages are stored with an external provenance, so the model sees them in
    /// the external fence like any other outside input.
    ///
    /// The import is not atomic: a store failure part-way leaves the records written so far, and the session
    /// is then no longer empty, so a second `seed` of the same id fails. Remove the session and seed again.
    ///
    /// # Errors
    ///
    /// `StoreError::Locked`, a store failure, or `StoreError::Backend` when the session already has records. A
    /// `StoreError::Backend` reason returned from here is not scrubbed: there is no agent redactor on this path.
    pub async fn seed(
        store: Arc<dyn HistoryStore>,
        id: SessionId,
        history: Vec<Message>,
    ) -> Result<Session, StoreError> {
        let opened = Self::open_with(store, id, true).await?;
        let session = opened.session;
        if !is_missing(&session.cached()) {
            return Err(StoreError::backend(
                "the session already has records; seed imports into a new session",
            ));
        }
        let mut turn: Option<TurnId> = None;
        for message in history {
            if matches!(message, Message::Human(_)) || turn.is_none() {
                if let Some(done) = turn.take() {
                    session.close_turn(done).await?;
                }
                turn = Some(TurnId::generate());
            }
            if let Some(current) = &turn {
                let outside = matches!(message, Message::System(_) | Message::Tool(_));
                let mut record = NewRecord::message(current.clone(), message);
                if outside {
                    record = record.with_provenance(Provenance::external("seed"));
                }
                session.append(record).await?;
            }
        }
        if let Some(done) = turn {
            session.close_turn(done).await?;
        }
        Ok(session)
    }

    async fn close_turn(&self, turn: TurnId) -> Result<(), StoreError> {
        self.append(NewRecord::turn_end(
            turn,
            StopReason::Completed,
            UsageTotals::new(),
        ))
        .await
        .map(|_| ())
    }

    /// A multi-turn session over a fresh `MemoryStore`, with a generated id.
    #[must_use]
    pub fn transient() -> Session {
        Self::from_parts(SessionId::generate(), Arc::new(MemoryStore::new()))
    }

    /// The session's id.
    #[must_use]
    pub fn id(&self) -> &SessionId {
        &self.inner.id
    }

    /// The directory of the store this session writes to, when the store has one (D255). The fs toolkit
    /// protects it at turn start.
    #[allow(dead_code)] // STUB(0008): the turn-start hook calls it (see run/turn/toolkits.rs)
    pub(crate) fn store_location(&self) -> Option<&std::path::Path> {
        self.inner.store.location()
    }

    /// The Session-scope grant cell (D246). Crate-private: only `policy::grant` and `session/grants.rs` write it.
    #[allow(dead_code)] // STUB(0008): AP1 uses it
    pub(crate) fn grants_cell(&self) -> &Mutex<Arc<[Grant]>> {
        &self.inner.grants
    }

    /// The process-unique number of this open session (clones share it); a session opened again under the same
    /// id gets a new one.
    #[cfg_attr(not(feature = "context"), allow(dead_code))]
    pub(crate) fn instance(&self) -> u64 {
        self.inner.instance
    }

    fn cache(&self) -> std::sync::MutexGuard<'_, Cache> {
        self.inner
            .cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    pub(crate) fn cached(&self) -> SessionState {
        self.cache().state.clone()
    }

    fn is_stale(&self) -> bool {
        self.cache().stale
    }

    /// Reloads from the store when the cache may be behind it (D46). The append mutex is held, so a write in
    /// flight finishes first.
    pub(crate) async fn refresh(&self) -> Result<SessionState, StoreError> {
        if self.is_stale() {
            let _writing = self.inner.append.lock().await;
            let (state, _report) = self.inner.store.load(&self.inner.id).await?;
            let mut cache = self.cache();
            cache.state = state;
            cache.state.id = Some(self.inner.id.clone());
            cache.stale = false;
        }
        Ok(self.cached())
    }

    /// The live window, reloaded first when it may be stale. A failed reload gives the cached window, which
    /// stays marked stale, and logs a warning with no error text. The next turn reloads and reports the failure.
    pub async fn state(&self) -> SessionState {
        match self.refresh().await {
            Ok(state) => state,
            Err(_) => {
                crate::obs::session_reload_failed();
                self.cached()
            }
        }
    }

    /// Uses the notices of the agent that runs in this session when it renders `history()`.
    pub(crate) fn use_notices(&self, notices: &Notices) {
        *self
            .inner
            .notices
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(notices.clone());
    }

    /// The projected live window: what the model would see next. It is built with the notices of the last
    /// agent that ran a turn in this session (the default `Notices` before that).
    ///
    /// # Errors
    ///
    /// Whatever the store reports when the cache is stale and the reload fails.
    pub async fn history(&self) -> Result<Vec<Message>, StoreError> {
        let state = self.refresh().await?;
        let notices = self
            .inner
            .notices
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
            .unwrap_or_default();
        Ok(project::project(&state, &notices, None, None))
    }

    /// Hides the history from the model (a new generation, D87). Only `FileStore::remove` deletes it.
    ///
    /// # Errors
    ///
    /// `AdmissionError::SessionBusy` (as `AgentError::Admission`) while a turn runs in the session, because the
    /// rest of that turn would land in the new generation; whatever the store reports. A session has no
    /// redactor, so a `StoreError::Backend` reason returned from here is not scrubbed (a turn scrubs it).
    pub async fn reset(&self) -> Result<Seq, AgentError> {
        let _idle = self.begin().ok_or(AdmissionError::SessionBusy)?;
        let record = self.append(NewRecord::Reset).await?;
        Ok(record.seq())
    }

    /// Appends under the append mutex. The cache is marked stale first, and fresh only when the append
    /// returns: a dropped or failed append leaves it stale, so the next turn reloads (D46).
    pub(crate) async fn append(&self, record: NewRecord) -> Result<Record, StoreError> {
        let _writing = Arc::clone(&self.inner.append).lock_owned().await;
        let was_stale = std::mem::replace(&mut self.cache().stale, true);
        let replaces = matches!(record, NewRecord::Reset | NewRecord::Compaction { .. });
        let stored = self.inner.store.append(&self.inner.id, record).await?;
        if !was_stale && !replaces {
            let mut cache = self.cache();
            cache.state.last_seq = stored.seq();
            if let Record::TurnEnd { usage, .. } = &stored {
                cache.state.usage.add(usage);
            }
            cache.state.records.push(stored.clone());
            cache.stale = false;
        } else {
            self.cache().stale = true;
        }
        Ok(stored)
    }

    /// Takes the session for one turn; `None` when a turn already runs.
    pub(crate) fn begin(&self) -> Option<Busy> {
        self.inner
            .busy
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .ok()
            .map(|_| Busy {
                inner: Arc::clone(&self.inner),
            })
    }
}

impl fmt::Debug for Session {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let generation = self.cache().state.generation;
        f.debug_struct("Session")
            .field("id", &self.inner.id)
            .field("generation", &generation)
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

    /// The session, logging a warning when the load found damage (D103). An open last turn alone is not damage.
    #[must_use]
    pub fn into_session(self) -> Session {
        if self.report.is_damaged() {
            crate::obs::load_report_not_clean(&self.report);
        }
        self.session
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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

    fn memory(id: &str) -> (Arc<dyn HistoryStore>, SessionId) {
        (Arc::new(MemoryStore::new()), SessionId::new(id).unwrap())
    }

    #[test]
    fn session_exposes_its_id_and_hides_the_records_in_debug() {
        let session = Session::from_parts(SessionId::new("demo").unwrap(), Arc::new(Null));
        assert_eq!(session.id().as_str(), "demo");
        assert_eq!(session.clone().id(), session.id());
        let shown = format!("{session:?}");
        assert!(shown.contains("demo") && shown.contains("generation"));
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

    #[tokio::test]
    async fn open_on_a_missing_session_is_not_found_and_open_or_create_creates() {
        let (store, id) = memory("s");
        let error = Session::open(Arc::clone(&store), id.clone())
            .await
            .unwrap_err();
        match &error {
            StoreError::Io { source, .. } => assert_eq!(source.kind(), io::ErrorKind::NotFound),
            other => panic!("{other:?}"),
        }
        let opened = Session::open_or_create(Arc::clone(&store), id)
            .await
            .unwrap();
        assert!(opened.report.is_clean());
        assert!(opened.session.state().await.records.is_empty());
    }

    #[tokio::test]
    async fn a_second_open_is_locked_at_once_and_free_after_the_first_drops() {
        let (store, id) = memory("s");
        let first = Session::open_or_create(Arc::clone(&store), id.clone())
            .await
            .unwrap();
        let again = Session::open_or_create(Arc::clone(&store), id.clone()).await;
        assert!(matches!(again, Err(StoreError::Locked { .. })));
        drop(first);
        assert!(
            Session::open_or_create(store, id).await.is_ok(),
            "the lock is released with the session"
        );
    }

    #[tokio::test]
    async fn a_clone_keeps_the_lock_alive() {
        let (store, id) = memory("s");
        let first = Session::open_or_create(Arc::clone(&store), id.clone())
            .await
            .unwrap()
            .session;
        let clone = first.clone();
        drop(first);
        assert!(
            Session::open_or_create(Arc::clone(&store), id.clone())
                .await
                .is_err()
        );
        drop(clone);
        assert!(Session::open_or_create(store, id).await.is_ok());
    }

    #[tokio::test]
    async fn seed_imports_the_history_and_a_later_open_loads_it() {
        let (store, id) = memory("s");
        let history = vec![
            Message::human("one"),
            Message::ai("a"),
            Message::human("two"),
            Message::ai("b"),
        ];
        let session = Session::seed(Arc::clone(&store), id.clone(), history)
            .await
            .unwrap();
        assert_eq!(session.history().await.unwrap().len(), 4);
        drop(session);
        let reopened = Session::open(Arc::clone(&store), id.clone()).await.unwrap();
        assert!(reopened.report.is_clean());
        let state = reopened.session.state().await;
        let ends = state
            .records
            .iter()
            .filter(|r| matches!(r, Record::TurnEnd { .. }))
            .count();
        assert_eq!(ends, 2);
        assert_eq!(reopened.session.history().await.unwrap().len(), 4);
        drop(reopened);
        let again = Session::seed(store, id, vec![Message::human("x")]).await;
        assert!(matches!(again, Err(StoreError::Backend { .. })));
    }

    #[tokio::test]
    async fn seed_without_a_leading_human_message_still_forms_a_turn() {
        let (store, id) = memory("s");
        let session = Session::seed(store, id, vec![Message::ai("hello")])
            .await
            .unwrap();
        assert_eq!(session.history().await.unwrap().len(), 1);
        let empty = Session::seed(
            Arc::new(MemoryStore::new()),
            SessionId::generate(),
            Vec::new(),
        )
        .await
        .unwrap();
        assert!(empty.history().await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn transient_keeps_history_across_appends_and_reset_hides_it() {
        let session = Session::transient();
        let turn = TurnId::generate();
        session
            .append(NewRecord::message(turn.clone(), Message::human("hi")))
            .await
            .unwrap();
        session.close_turn(turn).await.unwrap();
        assert_eq!(session.history().await.unwrap().len(), 2);
        let seq = session.reset().await.unwrap();
        assert_eq!(seq, Seq(3));
        assert!(session.history().await.unwrap().is_empty());
        assert_eq!(session.state().await.generation, 1);
    }

    #[tokio::test]
    async fn a_failed_append_marks_the_session_stale_and_refresh_reloads() {
        let session = Session::from_parts(SessionId::new("n").unwrap(), Arc::new(Null));
        let turn = TurnId::generate();
        assert!(
            session
                .append(NewRecord::message(turn, Message::human("x")))
                .await
                .is_err()
        );
        assert!(session.is_stale());
        session.refresh().await.unwrap();
        assert!(!session.is_stale());
    }

    #[tokio::test]
    async fn begin_refuses_a_second_turn_until_the_first_is_dropped() {
        let session = Session::transient();
        let busy = session.begin().unwrap();
        assert!(session.begin().is_none());
        drop(busy);
        assert!(session.begin().is_some());
    }

    /// A compile-time check only; see `a_dropped_append_still_lands_and_the_next_one_waits_for_it` for the
    /// behaviour.
    #[tokio::test]
    async fn type_check_the_append_guard_is_owned_and_send() {
        fn assert_send_static<T: Send + 'static>(_: &T) {}
        let session = Session::transient();
        let guard = Arc::clone(&session.inner.append).lock_owned().await;
        assert_send_static(&guard);
    }
}
