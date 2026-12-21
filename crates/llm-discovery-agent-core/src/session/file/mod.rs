//! The file-backed history store (TRD 4.12, section 6, D44 to D48, D85 to D87, D106).
//!
//! One directory holds every session. A session is a chain of generation files behind an atomic head pointer;
//! see [`session_format`](crate::session_format) for the format.

mod envelope;
mod generation;
#[cfg(not(unix))]
mod portable;
mod recover;
#[cfg(unix)]
mod unix;

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;
use std::fs::{File, Metadata, TryLockError};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

#[cfg(not(unix))]
use portable::Root;
#[cfg(unix)]
use unix::Root;

use self::envelope::{MAX_RECORD_BYTES, encode_within};
use self::generation::{
    Cause, GenerationHeader, Head, create_generation, gen_name, list_generations, lock_name,
    new_incarnation, parse_head_name, read_head, write_head,
};
use self::recover::{Found, MAX_TRUSTED_SEQ, finish_removal, recover, scan_generation, window_of};
use super::project::open_turn;
use super::record::{LoadReport, NewRecord, Record, SessionState};
use super::store::{HistoryStore, StoreLock};
use crate::error::StoreError;
use crate::ids::{BoxFuture, Seq, SessionId, Timestamp};
use crate::obs;
use crate::redact::Redactor;
use crate::session::SkipReason;

/// Whether two stats name one file. Without inode numbers (not unix) every pair counts as the same file and
/// only the size is compared; the head's incarnation token then tells a recreated session (`Inner::revalidate`).
fn same_file(a: &Metadata, b: &Metadata) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        a.dev() == b.dev() && a.ino() == b.ino()
    }
    #[cfg(not(unix))]
    {
        let _ = (a, b);
        true
    }
}

/// A copy of `value` with every string leaf and object key scrubbed. Numbers, booleans and nulls are kept, so a
/// record keeps its shape: a number that is a secret is the caller's to keep out of a record (see the session
/// format's "Limits").
fn scrub_strings(redactor: &Redactor, value: &serde_json::Value) -> serde_json::Value {
    match value {
        serde_json::Value::String(text) => {
            serde_json::Value::String(redactor.scrub(text).into_owned())
        }
        serde_json::Value::Array(items) => {
            serde_json::Value::Array(items.iter().map(|v| scrub_strings(redactor, v)).collect())
        }
        serde_json::Value::Object(map) => serde_json::Value::Object(
            map.iter()
                .map(|(k, v)| (redactor.scrub(k).into_owned(), scrub_strings(redactor, v)))
                .collect(),
        ),
        other => other.clone(),
    }
}

/// How a file is opened under the root.
#[derive(Debug, Clone, Copy)]
enum OpenHow {
    /// Existing file, read only.
    Read,
    /// Append, creating the file when it is new.
    Append,
    /// Append to a file that must not exist yet.
    CreateNew,
    /// Read and write, creating the file when it is new (the lock file).
    Lock,
}

fn is_not_found(error: &StoreError) -> bool {
    matches!(error, StoreError::Io { source, .. } if source.kind() == io::ErrorKind::NotFound)
}

fn held<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Whether an append is `fsync`ed.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Durability {
    /// `fsync` the file after every append (and the directory when a file is created). The default.
    #[default]
    Fsync,
    /// Write without `fsync`. A crash may lose the last records. The switch to a new generation still
    /// `fsync`s, because the head must never point at a file that is not on disk.
    Flush,
}

/// What a load does about damage.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Recovery {
    /// Skip a damaged line, report it, and go on. The default.
    #[default]
    Tolerant,
    /// Any skip except a torn tail is a `StoreError::Corrupt`, and a missing or invalid head is too.
    Strict,
}

/// What happens to the generations a `Reset` or a `Compaction` leaves behind.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Retention {
    /// Keep them: a reset hides history from the model, and only [`FileStore::remove`] deletes it. The default.
    #[default]
    All,
    /// Delete them once the new generation is current.
    Current,
}

/// Builds a [`FileStore`].
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::session::file::{Durability, FileStore, Recovery, Retention};
///
/// # let dir = tempfile::tempdir()?;
/// let store = FileStore::builder(dir.path().join("sessions"))
///     .durability(Durability::Fsync)
///     .recovery(Recovery::Tolerant)
///     .retention(Retention::All)
///     .build()?;
/// # let _ = store;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[must_use]
pub struct FileStoreBuilder {
    root: PathBuf,
    durability: Durability,
    recovery: Recovery,
    retention: Retention,
    redactor: Option<Arc<Redactor>>,
    record_cap: usize,
    #[cfg(feature = "__test-support")]
    hook: Option<Arc<dyn Fn() + Send + Sync>>,
}

impl FileStoreBuilder {
    /// A smaller cap on one serialized record, for rows that need a record over it.
    #[cfg(test)]
    pub(crate) fn record_cap(mut self, bytes: usize) -> Self {
        self.record_cap = bytes;
        self
    }

    /// Whether appends are `fsync`ed. Default `Fsync`.
    pub fn durability(mut self, durability: Durability) -> Self {
        self.durability = durability;
        self
    }

    /// What a load does about damage. Default `Tolerant`.
    pub fn recovery(mut self, recovery: Recovery) -> Self {
        self.recovery = recovery;
        self
    }

    /// What happens to old generations. Default `All`.
    pub fn retention(mut self, retention: Retention) -> Self {
        self.retention = retention;
        self
    }

    /// Scrubs the strings of every record with `redactor` before it is serialized (D55, D104). Pass the agent's
    /// own (`agent.redactor()`) so that one registration covers both sinks. Without one, nothing is scrubbed.
    pub fn redactor(mut self, redactor: Arc<Redactor>) -> Self {
        self.redactor = Some(redactor);
        self
    }

    /// Runs `hook` inside every append, after the session's writer slot is taken and before the write.
    #[cfg(feature = "__test-support")]
    #[doc(hidden)]
    pub fn before_write(mut self, hook: impl Fn() + Send + Sync + 'static) -> Self {
        self.hook = Some(Arc::new(hook));
        self
    }

    /// Opens the root directory, creating it (mode 0700 on unix) when it is missing.
    ///
    /// # Errors
    ///
    /// `StoreError::Unsafe` when the root is a symlink, is not a directory, belongs to another user or is
    /// writable by its group or by everyone (unix), and `StoreError::Io` when it cannot be created or opened.
    pub fn build(self) -> Result<FileStore, StoreError> {
        let root = Root::open(&self.root)?;
        Ok(FileStore {
            inner: Arc::new(Inner {
                root,
                durability: self.durability,
                recovery: self.recovery,
                retention: self.retention,
                redactor: self.redactor,
                record_cap: self.record_cap,
                slots: Mutex::new(HashMap::new()),
                open: Mutex::new(VecDeque::new()),
                locked: Arc::new(Mutex::new(HashSet::new())),
                #[cfg(feature = "__test-support")]
                hook: self.hook,
            }),
        })
    }
}

impl fmt::Debug for FileStoreBuilder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FileStoreBuilder")
            .field("root", &self.root)
            .field("durability", &self.durability)
            .field("recovery", &self.recovery)
            .field("retention", &self.retention)
            .field("redactor", &self.redactor.is_some())
            .finish()
    }
}

/// The most sessions of one `FileStore` that keep a file open for appends. A session over the limit loses its
/// writer, least recently used first, and its next use runs recovery again, so a process that touches many
/// sessions stays within its descriptor limit.
const MAX_OPEN_WRITERS: usize = 128;

/// One session's append state.
enum State {
    /// Not read yet, or read and then failed: the next use runs recovery.
    Unopened,
    /// No files: the session has never been written, or was removed.
    Absent,
    /// The current generation, open for appends.
    Open(Writer),
}

struct Writer {
    generation: u32,
    file: File,
    last_seq: u64,
    /// The size of the file after our last write. Another store appending to the same file makes the real size
    /// larger, which is how a stale writer is found (`Inner::revalidate`).
    len: u64,
    /// The session's incarnation token as the head had it when the writer was made: a removed and created again
    /// session has another one, however alike its files look (no inode numbers off unix). None for a head an
    /// older version wrote, which is judged by the other checks alone.
    incarnation: Option<u64>,
}

/// The generation a switch starts, and the incarnation token its head carries.
struct NextGeneration {
    number: u32,
    incarnation: Option<u64>,
}

/// A session's slot: the state behind a mutex. Every operation on a session runs inside a blocking closure that
/// holds this mutex, so an append that has started still finishes before the next operation starts (D46, D85).
struct Slot {
    state: Mutex<State>,
    /// The order of loads and appends. A caller takes it before it queues its blocking closure and the closure owns
    /// it until it returns. The blocking pool and the state mutex above are not fair, so without it a closure that
    /// is queued but not yet running could be overtaken by the next operation; and a caller dropped while it waits
    /// here queues nothing, so no write lands after the one that came next.
    order: Arc<tokio::sync::Mutex<()>>,
}

struct Inner {
    root: Root,
    durability: Durability,
    recovery: Recovery,
    retention: Retention,
    redactor: Option<Arc<Redactor>>,
    /// The most bytes one serialized record may take (`MAX_RECORD_BYTES`; a row may lower it).
    record_cap: usize,
    slots: Mutex<HashMap<SessionId, Arc<Slot>>>,
    /// The sessions that have an open writer, least recently used first. At most `MAX_OPEN_WRITERS`: the one that
    /// has gone longest unused has its file closed (its slot goes back to `Unopened`) when another opens.
    open: Mutex<VecDeque<SessionId>>,
    /// Sessions whose lock this store hands out through `HistoryStore::lock`.
    locked: Arc<Mutex<HashSet<SessionId>>>,
    #[cfg(feature = "__test-support")]
    hook: Option<Arc<dyn Fn() + Send + Sync>>,
}

/// The file lock; dropping it releases the lock.
struct HeldLock {
    file: Option<File>,
    id: SessionId,
    locked: Arc<Mutex<HashSet<SessionId>>>,
}

impl Drop for HeldLock {
    fn drop(&mut self) {
        // Unlock first: a caller that sees the set entry gone can take the file lock at once.
        drop(self.file.take());
        held(&self.locked).remove(&self.id);
    }
}

/// What one operation may do to the directory; the lock, when taken for the operation, is released on drop.
struct Access {
    repair: bool,
    _file: Option<File>,
}

/// The slot's state, with a poisoned mutex reset to `Unopened` (the next use runs recovery).
fn lock_state(slot: &Slot) -> MutexGuard<'_, State> {
    slot.state.lock().unwrap_or_else(|poisoned| {
        let mut guard = poisoned.into_inner();
        *guard = State::Unopened;
        guard
    })
}

/// A history store in a directory of JSONL files (D44).
///
/// Each session is a chain of generation files behind an atomic head, and each line carries a CRC-32. Open it
/// with [`FileStore::builder`]. The format is described in [`session_format`](crate::session_format).
///
/// Appends run on the blocking pool and finish even when the caller drops the future (D46).
///
/// A `FileStore` orders its loads and appends for each session, so a load never reads a half-finished append of
/// the same session. A [`HistoryStore`] written by someone else has to give the same guarantee itself.
///
/// Each session carries a random incarnation token in its head, made when the session is created and again when it
/// is created after a `remove`. A store that cached a writer checks it before every append, so a session that
/// another store removed and created again is never written through the old file, on every platform. The token
/// is not a secret and is not logged.
///
/// `Debug` shows the root and the settings.
///
/// # Example
///
/// ```
/// use std::sync::Arc;
/// use llm_discovery_agent_core::{HistoryStore, NewRecord, SessionId, TurnId};
/// use llm_discovery_agent_core::session::file::FileStore;
/// use llm_discovery_agent_core::Message;
///
/// # #[tokio::main(flavor = "current_thread")]
/// # async fn main() -> Result<(), Box<dyn std::error::Error>> {
/// # let dir = tempfile::tempdir()?;
/// let store = Arc::new(FileStore::builder(dir.path().join("sessions")).build()?);
/// let id = SessionId::new("demo")?;
/// let turn = TurnId::generate();
/// store.append(&id, NewRecord::message(turn, Message::human("hello"))).await?;
/// let (state, report) = store.load(&id).await?;
/// assert_eq!(state.records.len(), 1);
/// assert!(!report.torn_tail && report.skipped.is_empty());
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct FileStore {
    inner: Arc<Inner>,
}

impl FileStore {
    /// A builder for a store whose sessions live in `root`.
    pub fn builder(root: impl Into<PathBuf>) -> FileStoreBuilder {
        FileStoreBuilder {
            root: root.into(),
            durability: Durability::default(),
            recovery: Recovery::default(),
            retention: Retention::default(),
            redactor: None,
            record_cap: MAX_RECORD_BYTES,
            #[cfg(feature = "__test-support")]
            hook: None,
        }
    }

    /// The directory that holds the session files.
    #[must_use]
    pub fn dir(&self) -> &Path {
        self.inner.root.path()
    }

    /// The sessions that exist, found from their `.head` files, in id order. A removed session is left out.
    ///
    /// # Errors
    ///
    /// `StoreError::Io` when the root cannot be read, and `StoreError::Unsafe` for an unsafe head file.
    pub async fn list(&self) -> Result<Vec<SessionId>, StoreError> {
        let inner = Arc::clone(&self.inner);
        blocking(move || inner.list()).await
    }

    /// Deletes a session, every generation of it (D87). It takes the session's lock first.
    ///
    /// # Errors
    ///
    /// `StoreError::Locked` when another holder has the session, and `StoreError::Io` on a failed delete. A
    /// removal that was interrupted is finished by the next open.
    pub async fn remove(&self, id: &SessionId) -> Result<(), StoreError> {
        let inner = Arc::clone(&self.inner);
        let id = id.clone();
        blocking(move || inner.remove(&id)).await
    }
}

impl fmt::Debug for FileStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FileStore")
            .field("root", &self.inner.root.path())
            .field("durability", &self.inner.durability)
            .field("recovery", &self.inner.recovery)
            .field("retention", &self.inner.retention)
            .field("redactor", &self.inner.redactor.is_some())
            .finish()
    }
}

/// Runs `work` on the blocking pool. The work finishes even when the caller drops the future.
async fn blocking<T, F>(work: F) -> Result<T, StoreError>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T, StoreError> + Send + 'static,
{
    tokio::task::spawn_blocking(work)
        .await
        .map_err(|_| StoreError::backend("a file store task did not finish"))?
}

impl HistoryStore for FileStore {
    fn load<'a>(
        &'a self,
        id: &'a SessionId,
    ) -> BoxFuture<'a, Result<(SessionState, LoadReport), StoreError>> {
        let inner = Arc::clone(&self.inner);
        let id = id.clone();
        Box::pin(async move {
            let turn = inner.order(&id).lock_owned().await;
            blocking(move || {
                let _turn = turn;
                inner.load(&id)
            })
            .await
        })
    }

    fn append<'a>(
        &'a self,
        id: &'a SessionId,
        record: NewRecord,
    ) -> BoxFuture<'a, Result<Record, StoreError>> {
        let inner = Arc::clone(&self.inner);
        let id = id.clone();
        Box::pin(async move {
            // no await between the lock and the queueing of the closure: the caller is dropped before it, and
            // nothing is written, or after it, and the closure finishes before the next operation starts
            let turn = inner.order(&id).lock_owned().await;
            blocking(move || {
                let _turn = turn;
                inner.append(&id, record)
            })
            .await
        })
    }

    fn location(&self) -> Option<&Path> {
        Some(self.dir())
    }

    fn lock<'a>(&'a self, id: &'a SessionId) -> BoxFuture<'a, Result<StoreLock, StoreError>> {
        let inner = Arc::clone(&self.inner);
        let id = id.clone();
        Box::pin(blocking(move || {
            if held(&inner.locked).contains(&id) {
                return Err(StoreError::locked(id));
            }
            let file = inner.try_lock_briefly(&id)?;
            held(&inner.locked).insert(id.clone());
            Ok(StoreLock::new(HeldLock {
                file: Some(file),
                id,
                locked: Arc::clone(&inner.locked),
            }))
        }))
    }
}

impl Inner {
    fn slot(&self, id: &SessionId) -> Arc<Slot> {
        Arc::clone(held(&self.slots).entry(id.clone()).or_insert_with(|| {
            Arc::new(Slot {
                state: Mutex::new(State::Unopened),
                order: Arc::new(tokio::sync::Mutex::new(())),
            })
        }))
    }

    /// The order lock of a session's loads and appends.
    fn order(&self, id: &SessionId) -> Arc<tokio::sync::Mutex<()>> {
        Arc::clone(&self.slot(id).order)
    }

    /// An exclusive advisory lock on `<id>.lock`, at once or `Locked` (D47).
    fn try_lock(&self, id: &SessionId) -> Result<File, StoreError> {
        let name = lock_name(id);
        let file = self.root.open_file(&name, OpenHow::Lock)?;
        match file.try_lock() {
            Ok(()) => Ok(file),
            Err(TryLockError::WouldBlock) => Err(StoreError::locked(id.clone())),
            Err(TryLockError::Error(source)) => {
                Err(StoreError::io("lock", self.root.file_path(&name), source))
            }
        }
    }

    /// `try_lock` with a few short retries. The lock an operation takes for itself is held for a moment, and a
    /// file descriptor that a forked child has not yet closed (between `fork` and `exec`) can hold it a moment
    /// longer; a real holder still gives `Locked` within about 20 ms.
    fn try_lock_briefly(&self, id: &SessionId) -> Result<File, StoreError> {
        let mut attempt = 0;
        loop {
            match self.try_lock(id) {
                Err(StoreError::Locked { .. }) if attempt < 4 => {
                    attempt += 1;
                    std::thread::sleep(Duration::from_millis(5));
                }
                other => return other,
            }
        }
    }

    /// Scrubs a record's strings before it is serialized (D55, D104).
    fn scrub(&self, record: Record) -> Result<Record, StoreError> {
        let Some(redactor) = &self.redactor else {
            return Ok(record);
        };
        let unreadable = |_| StoreError::backend("a record could not be scrubbed");
        let mut value = serde_json::to_value(&record).map_err(unreadable)?;
        let before = value.clone();
        if let serde_json::Value::Object(fields) = &mut value {
            // Every field but the three that are structure: a stop text, an origin's userinfo and the rest
            // can hold a secret as well as a message can.
            for (key, field) in fields.iter_mut() {
                if !matches!(key.as_str(), "type" | "seq" | "at_ms") {
                    *field = scrub_strings(redactor, field);
                }
            }
        }
        if value == before {
            return Ok(record);
        }
        serde_json::from_value(value).map_err(unreadable)
    }

    /// Runs recovery and opens the current generation for appends. Returns the writer state, what a load
    /// returns, and nothing is cached.
    fn open_state(
        &self,
        id: &SessionId,
        repair: bool,
    ) -> Result<(State, SessionState, LoadReport), StoreError> {
        let found = recover(&self.root, id, self.recovery, self.retention, repair)?;
        let (generation, incarnation, scanned, mut report) = match found {
            Found::Absent => {
                return Ok((
                    State::Absent,
                    SessionState::new(id.clone()),
                    LoadReport::new(),
                ));
            }
            Found::Present {
                generation,
                incarnation,
                scanned,
                report,
            } => (generation, incarnation, scanned, report),
        };
        let name = gen_name(id, generation);
        // Without the lock this is a read: no file is opened for writing and no torn line is ended.
        let mut file = if repair {
            Some(self.root.open_file(&name, OpenHow::Append)?)
        } else {
            None
        };
        if let (true, Some(file)) = (scanned.torn_tail, file.as_mut()) {
            // The torn line stays, ended, so the next record starts on a line of its own.
            let path = self.root.file_path(&name);
            file.write_all(b"\n")
                .map_err(|e| StoreError::io("write", &path, e))?;
            file.sync_data()
                .map_err(|e| StoreError::io("sync", &path, e))?;
        }
        report.torn_tail = scanned.torn_tail;
        report.skipped = scanned.skipped;
        report.gaps = scanned.gaps;
        let records = window_of(&scanned.records);
        report.closed_open_turn = open_turn(&records).is_some();
        let mut state = SessionState::new(id.clone());
        state.generation = generation;
        state.last_seq = Seq(scanned.max_seq);
        for record in &records {
            match record {
                Record::Compaction { summary, .. } => state.summary = Some(summary.clone()),
                Record::TurnEnd { usage, .. } => state.usage.add(usage),
                Record::Message { .. } | Record::Reset { .. } => {}
            }
        }
        state.records = records;
        let state_after = match file {
            Some(file) => {
                let len = file
                    .metadata()
                    .map_err(|e| StoreError::io("inspect", self.root.file_path(&name), e))?
                    .len();
                State::Open(Writer {
                    generation,
                    file,
                    last_seq: scanned.max_seq,
                    len,
                    incarnation,
                })
            }
            None => State::Unopened,
        };
        Ok((state_after, state, report))
    }

    /// What an operation on `id` may do to the directory: with the session lock (held by a `Session` of this
    /// store, or taken here for the length of the operation) it may repair; a load that finds the lock held by
    /// someone else reads only. A write that finds it held gets `Locked`.
    fn access(&self, id: &SessionId, write: bool) -> Result<Access, StoreError> {
        if held(&self.locked).contains(id) {
            return Ok(Access {
                repair: true,
                _file: None,
            });
        }
        match self.try_lock_briefly(id) {
            Ok(file) => Ok(Access {
                repair: true,
                _file: Some(file),
            }),
            Err(StoreError::Locked { .. }) if !write => Ok(Access {
                repair: false,
                _file: None,
            }),
            Err(error) => Err(error),
        }
    }

    fn load(&self, id: &SessionId) -> Result<(SessionState, LoadReport), StoreError> {
        let result = self.load_now(id);
        self.settle(id);
        result
    }

    fn append(&self, id: &SessionId, new: NewRecord) -> Result<Record, StoreError> {
        let result = self.append_now(id, new);
        self.settle(id);
        result
    }

    fn remove(&self, id: &SessionId) -> Result<(), StoreError> {
        let result = self.remove_now(id);
        self.settle(id);
        result
    }

    /// Called after every operation on `id`, with no state lock held: a session with an open writer is the most
    /// recently used, and the one that has gone longest unused loses its writer when there are too many; a
    /// session with no writer and no task on it gives up its slot. Both keep a long-lived store from holding a
    /// file descriptor and a map entry for every session it has ever touched.
    fn settle(&self, id: &SessionId) {
        let slot = held(&self.slots).get(id).cloned();
        let is_open = match slot.as_deref().map(|slot| slot.state.try_lock()) {
            Some(Ok(state)) => matches!(*state, State::Open(_)),
            Some(Err(std::sync::TryLockError::Poisoned(_))) | None => false,
            // another task is on the session: it settles when it is done
            Some(Err(std::sync::TryLockError::WouldBlock)) => return,
        };
        drop(slot);
        let mut open = held(&self.open);
        open.retain(|queued| queued != id);
        if is_open {
            open.push_back(id.clone());
        }
        let mut evicted = Vec::new();
        while open.len() > MAX_OPEN_WRITERS {
            let Some(oldest) = open.pop_front() else {
                break;
            };
            let slot = held(&self.slots).get(&oldest).cloned();
            match slot.as_deref().map(|slot| slot.state.try_lock()) {
                Some(Ok(mut state)) => {
                    *state = State::Unopened;
                    evicted.push(oldest);
                }
                // a task is using it right now: it is not the least recently used after all
                Some(Err(std::sync::TryLockError::WouldBlock)) => open.push_back(oldest),
                Some(Err(std::sync::TryLockError::Poisoned(poisoned))) => {
                    *poisoned.into_inner() = State::Unopened;
                    evicted.push(oldest);
                }
                None => {}
            }
            // everything may be in use: stop rather than spin
            if open.len() > MAX_OPEN_WRITERS && evicted.is_empty() {
                break;
            }
        }
        drop(open);
        for gone in evicted.iter().chain((!is_open).then_some(id)) {
            self.forget_if_idle(gone);
        }
    }

    /// Drops the slot of `id` from the map when it holds no writer and no task is on it (nobody holds the slot or
    /// its order lock): a later operation makes a new one.
    fn forget_if_idle(&self, id: &SessionId) {
        let mut slots = held(&self.slots);
        let idle = slots.get(id).is_some_and(|slot| {
            Arc::strong_count(slot) == 1
                && Arc::strong_count(&slot.order) == 1
                && slot
                    .state
                    .try_lock()
                    .is_ok_and(|state| !matches!(*state, State::Open(_)))
        });
        if idle {
            slots.remove(id);
        }
    }

    fn load_now(&self, id: &SessionId) -> Result<(SessionState, LoadReport), StoreError> {
        let slot = self.slot(id);
        let mut guard = lock_state(&slot);
        let access = self.access(id, false)?;
        match self.open_state(id, access.repair) {
            Ok((state, loaded, report)) => {
                *guard = state;
                Ok((loaded, report))
            }
            Err(error) => {
                *guard = State::Unopened;
                Err(error)
            }
        }
    }

    fn append_now(&self, id: &SessionId, new: NewRecord) -> Result<Record, StoreError> {
        let slot = self.slot(id);
        let mut guard = lock_state(&slot);
        let _access = self.access(id, true)?;
        #[cfg(feature = "__test-support")]
        if let Some(hook) = &self.hook {
            hook();
        }
        self.revalidate(id, &mut guard)?;
        let result = self.append_locked(id, &mut guard, new);
        if let Err(error) = &result
            && !matches!(error, StoreError::TooLarge { .. })
        {
            // The file may hold half a line: the next use runs recovery, which ends it.
            *guard = State::Unopened;
        }
        result
    }

    /// Forgets a cached writer that another process or store may have outdated. Under the lock, the head must
    /// still name the writer's generation, the path must still be the file the writer holds (a removed and
    /// recreated session is a different inode), and the file must still have the size our last write left (a
    /// second store that appended to it made it larger). A session with no files is looked at again too.
    fn revalidate(&self, id: &SessionId, state: &mut State) -> Result<(), StoreError> {
        let current = match state {
            State::Open(writer) => {
                matches!(
                    read_head(&self.root, id)?,
                    Head::Valid { generation, removed: false, incarnation }
                        if generation == writer.generation && incarnation == writer.incarnation
                ) && self.writer_is_current(id, writer)
            }
            State::Absent | State::Unopened => false,
        };
        if !current {
            *state = State::Unopened;
        }
        Ok(())
    }

    /// Whether the path still names the file `writer` holds, at the size our last write left.
    fn writer_is_current(&self, id: &SessionId, writer: &Writer) -> bool {
        let path = self.root.file_path(&gen_name(id, writer.generation));
        match (writer.file.metadata(), std::fs::symlink_metadata(path)) {
            (Ok(held), Ok(named)) => same_file(&held, &named) && held.len() == writer.len,
            _ => false,
        }
    }

    fn append_locked(
        &self,
        id: &SessionId,
        state: &mut State,
        new: NewRecord,
    ) -> Result<Record, StoreError> {
        if matches!(state, State::Unopened) {
            *state = self.open_state(id, true)?.0;
        }
        let next_seq = match state {
            State::Open(writer) => writer.last_seq,
            _ => 0,
        }
        .checked_add(1)
        .filter(|next| *next <= MAX_TRUSTED_SEQ)
        .ok_or_else(|| StoreError::backend("the session ran out of sequence numbers"))?;
        let record = self.scrub(new.clone().into_record(Seq(next_seq), Timestamp::now()))?;
        match (&new, &mut *state) {
            (NewRecord::Reset | NewRecord::Compaction { .. }, _) => {
                let kept_from = match &new {
                    NewRecord::Compaction { kept_from, .. } => Some(*kept_from),
                    _ => None,
                };
                self.switch(id, state, record.clone(), kept_from)?;
            }
            (_, State::Open(writer)) => {
                let line = encode_within(&record, self.record_cap)?;
                let path = self.root.file_path(&gen_name(id, writer.generation));
                writer
                    .file
                    .write_all(&line)
                    .map_err(|e| StoreError::io("write", &path, e))?;
                if self.durability == Durability::Fsync {
                    writer
                        .file
                        .sync_data()
                        .map_err(|e| StoreError::io("sync", &path, e))?;
                }
                writer.last_seq = next_seq;
                writer.len += line.len() as u64;
            }
            _ => self.switch_to_first(id, state, record.clone())?,
        }
        Ok(record)
    }

    /// The first record of a session that has no files: generation 1, cause `create`.
    fn switch_to_first(
        &self,
        id: &SessionId,
        state: &mut State,
        record: Record,
    ) -> Result<(), StoreError> {
        // a session is created here, and only here (and again after a remove): a new incarnation
        let to = NextGeneration {
            number: 1,
            incarnation: Some(new_incarnation()),
        };
        self.start_generation(id, state, to, Cause::Create, 0, vec![record])
    }

    /// The atomic switch of D87 for a `Reset` or a `Compaction`: a new generation file with the kept records
    /// and the cause record, then the head. `append` returns only after the head is renamed.
    fn switch(
        &self,
        id: &SessionId,
        state: &mut State,
        cause_record: Record,
        kept_from: Option<Seq>,
    ) -> Result<(), StoreError> {
        // a reset or a compaction is the same session: the token goes on unchanged
        let (current, last_seq, incarnation) = match state {
            State::Open(writer) => (writer.generation, writer.last_seq, writer.incarnation),
            // no files yet: this record creates the session, so it gets a new incarnation like `create`
            _ => (0, 0, Some(new_incarnation())),
        };
        let next = current
            .checked_add(1)
            .ok_or_else(|| StoreError::backend("the session has too many generations"))?;
        let mut records = Vec::new();
        if let (Some(kept_from), true) = (kept_from, current > 0) {
            let scanned = scan_generation(&self.root, id, current, Recovery::Tolerant)?
                .ok_or_else(|| {
                    StoreError::corrupt(
                        self.root.file_path(&gen_name(id, current)),
                        0,
                        SkipReason::MissingGeneration,
                    )
                })?;
            for kept in window_of(&scanned.records) {
                if kept.seq() >= kept_from {
                    records.push(self.scrub(kept)?);
                }
            }
        }
        records.push(cause_record.clone());
        let cause = match cause_record {
            Record::Compaction { .. } => Cause::Compaction,
            _ => Cause::Reset,
        };
        let to = NextGeneration {
            number: next,
            incarnation,
        };
        self.start_generation(id, state, to, cause, last_seq, records)
    }

    /// Writes generation `to.number`, points the head at it, and makes it the writer.
    fn start_generation(
        &self,
        id: &SessionId,
        state: &mut State,
        to: NextGeneration,
        cause: Cause,
        prev_last_seq: u64,
        records: Vec<Record>,
    ) -> Result<(), StoreError> {
        let NextGeneration {
            number: next,
            incarnation,
        } = to;
        let mut lines = Vec::with_capacity(records.len());
        let mut last_seq = prev_last_seq;
        for record in &records {
            lines.push(encode_within(record, self.record_cap)?);
            last_seq = last_seq.max(record.seq().0);
        }
        let header =
            GenerationHeader::new(id, next, cause, prev_last_seq, Timestamp::now().as_millis());
        let file = create_generation(&self.root, id, next, &header, &lines)?;
        write_head(&self.root, id, next, false, incarnation)?;
        let len = file
            .metadata()
            .map_err(|e| StoreError::io("inspect", self.root.file_path(&gen_name(id, next)), e))?
            .len();
        *state = State::Open(Writer {
            generation: next,
            file,
            last_seq,
            len,
            incarnation,
        });
        if self.retention == Retention::Current {
            // The switch is committed: a failed cleanup is a warning, and the next open finishes it.
            let mut removed = false;
            for old in list_generations(&self.root, id)
                .unwrap_or_default()
                .into_iter()
                .filter(|old| *old < next)
            {
                match self.root.remove(&gen_name(id, old)) {
                    Ok(()) => removed = true,
                    Err(_) => obs::store_cleanup_failed(old),
                }
            }
            if removed && self.root.sync_dir().is_err() {
                obs::store_cleanup_failed(next);
            }
        }
        Ok(())
    }

    fn remove_now(&self, id: &SessionId) -> Result<(), StoreError> {
        if held(&self.locked).contains(id) {
            return Err(StoreError::locked(id.clone()));
        }
        let _lock = self.try_lock_briefly(id)?;
        // a session whose id differs from this one only by case, on a filesystem that does not tell them apart,
        // is not this one's to delete (`read_head` refuses it); any other trouble with the head is for the
        // removal to clear
        if let Err(error @ StoreError::Corrupt { .. }) = read_head(&self.root, id) {
            return Err(error);
        }
        // The slot stays in the map while a task is queued on it (`settle` drops it only when nobody is), so that
        // a task queued on it and a later caller share one mutex.
        let slot = self.slot(id);
        let mut guard = lock_state(&slot);
        *guard = State::Unopened;
        write_head(&self.root, id, 0, true, None)?;
        finish_removal(&self.root, id)?;
        *guard = State::Absent;
        Ok(())
    }

    fn list(&self) -> Result<Vec<SessionId>, StoreError> {
        let mut ids = Vec::new();
        for name in self.root.names()? {
            let Some(id) = parse_head_name(&name) else {
                continue;
            };
            match read_head(&self.root, &id) {
                Ok(Head::Valid { removed: true, .. } | Head::Missing) => {}
                Ok(_) => ids.push(id),
                Err(error) if is_not_found(&error) => {}
                // one unusable head must not hide every other session: an unsafe one, and one that names a session
                // whose id differs from its file name only by case (a rename on a case-insensitive filesystem)
                Err(
                    StoreError::Unsafe { .. }
                    | StoreError::Corrupt {
                        why: SkipReason::Head,
                        ..
                    },
                ) => obs::store_head_skipped(),
                Err(error) => return Err(error),
            }
        }
        ids.sort();
        Ok(ids)
    }
}

#[cfg(test)]
mod tests {
    use llm_discovery_client::Message;

    use super::*;
    use crate::ids::TurnId;

    mod rows {
        use super::*;

        /// N02: a store reports where its files are, and an `Arc` of it forwards the answer.
        #[test]
        fn n02_an_arc_of_a_file_store_forwards_its_location() {
            let dir = tempfile::tempdir().unwrap();
            let sessions = dir.path().join("sessions");
            let store = FileStore::builder(&sessions).build().unwrap();
            let dir = store.dir().to_path_buf();
            assert!(dir.ends_with("sessions"), "{dir:?}");
            assert_eq!(HistoryStore::location(&store), Some(dir.as_path()));
            let shared = Arc::new(store);
            assert_eq!(HistoryStore::location(&shared), Some(dir.as_path()));
            let erased: Arc<dyn HistoryStore> = shared;
            assert_eq!(erased.location(), Some(dir.as_path()));
            assert_eq!(crate::session::MemoryStore::new().location(), None);
        }

        /// X07u: a forged `turn_end` line with a valid checksum, naming a gated toolkit, an ungated one, a bad
        /// name, a duplicate and a number, loads as a record whose snapshot keeps the readable entries once each.
        /// Whether a name is restored is decided later, against the registered toolkits and the live grants.
        #[tokio::test]
        async fn x07u_a_forged_turn_end_loads_with_only_its_readable_entries() {
            let dir = tempfile::tempdir().unwrap();
            let store = FileStore::builder(dir.path().join("sessions"))
                .build()
                .unwrap();
            let id = SessionId::new("forged").unwrap();
            store
                .append(
                    &id,
                    NewRecord::message(TurnId::generate(), Message::human("one")),
                )
                .await
                .unwrap();
            let file = store.dir().join(generation::gen_name(&id, 1));
            let forged = envelope::forged_line(&serde_json::json!({
                "type": "turn_end", "seq": 2, "at_ms": 1, "turn": "t_1_1",
                "stop": {"type": "completed"},
                "usage": {"input_tokens": 1, "output_tokens": 1, "reasoning_tokens": 0, "model_calls": 1,
                          "tool_calls": 0, "complete": true},
                "toolkits": [{"name": "shell"}, {"name": "BAD"}, 7, {"name": "free", "idle_turns": 3},
                             {"name": "free"}]
            }));
            std::fs::OpenOptions::new()
                .append(true)
                .open(&file)
                .unwrap()
                .write_all(&forged)
                .unwrap();
            // a store that has not cached the file reads it fresh
            let fresh = FileStore::builder(dir.path().join("sessions"))
                .build()
                .unwrap();
            let (state, report) = fresh.load(&id).await.unwrap();
            assert!(report.skipped.is_empty(), "{:?}", report.skipped);
            let names: Vec<String> = match state.records.last().unwrap() {
                Record::TurnEnd {
                    toolkits: Some(list),
                    ..
                } => list
                    .iter()
                    .map(|t| format!("{}:{}", t.name, t.idle_turns))
                    .collect(),
                other => panic!("{other:?}"),
            };
            assert_eq!(names, ["shell:0", "free:3"]);
        }
    }

    /// The cached writer is dropped when the head names another incarnation, even though the generation, the
    /// file and its size are all as the writer left them. This is what finds a removed and created again
    /// session where there are no inode numbers (Windows), and it is checked here on every platform.
    #[tokio::test]
    async fn a_head_with_another_incarnation_drops_the_cached_writer() {
        let dir = tempfile::tempdir().unwrap();
        let store = FileStore::builder(dir.path().join("sessions"))
            .build()
            .unwrap();
        let id = SessionId::new("token").unwrap();
        store
            .append(
                &id,
                NewRecord::message(TurnId::generate(), Message::human("one")),
            )
            .await
            .unwrap();
        let inner = &store.inner;
        let slot = inner.slot(&id);
        let token = match read_head(&inner.root, &id).unwrap() {
            Head::Valid {
                incarnation: Some(token),
                removed: false,
                ..
            } => token,
            other => panic!("a created session has a head with a token, got {other:?}"),
        };

        {
            let mut state = lock_state(&slot);
            assert!(matches!(&*state, State::Open(_)));
            inner.revalidate(&id, &mut state).unwrap();
            assert!(
                matches!(&*state, State::Open(_)),
                "an unchanged head keeps the writer"
            );
        }

        // the same generation, the same file, another token
        write_head(&inner.root, &id, 1, false, Some(token ^ 1)).unwrap();
        {
            let mut state = lock_state(&slot);
            inner.revalidate(&id, &mut state).unwrap();
            assert!(
                matches!(&*state, State::Unopened),
                "another incarnation forgets the writer"
            );
        }
    }

    /// A head with no token (written by an older version) is judged by the generation, the file and its size
    /// alone: a writer opened from it stays cached while nothing changes.
    #[tokio::test]
    async fn a_head_without_a_token_keeps_the_cached_writer_while_nothing_changes() {
        let dir = tempfile::tempdir().unwrap();
        let store = FileStore::builder(dir.path().join("sessions"))
            .build()
            .unwrap();
        let id = SessionId::new("old").unwrap();
        store
            .append(
                &id,
                NewRecord::message(TurnId::generate(), Message::human("one")),
            )
            .await
            .unwrap();
        let inner = &store.inner;
        // rewrite the head as an older version wrote it, then drop the writer and open it again from that head
        write_head(&inner.root, &id, 1, false, None).unwrap();
        let slot = inner.slot(&id);
        *lock_state(&slot) = State::Unopened;
        store
            .append(
                &id,
                NewRecord::message(TurnId::generate(), Message::human("two")),
            )
            .await
            .unwrap();
        let mut state = lock_state(&slot);
        match &*state {
            State::Open(writer) => assert_eq!(writer.incarnation, None),
            _ => panic!("the append opened a writer"),
        }
        inner.revalidate(&id, &mut state).unwrap();
        assert!(matches!(&*state, State::Open(_)));
    }

    /// A store that touches more sessions than the limit keeps no more than the limit of files open and no slot
    /// for a session nobody is using, and a session that lost its writer appends and loads as before
    /// (security review M4).
    #[tokio::test]
    async fn many_sessions_keep_a_bounded_number_of_files_open() {
        let dir = tempfile::tempdir().unwrap();
        let store = FileStore::builder(dir.path().join("sessions"))
            .build()
            .unwrap();
        let count = MAX_OPEN_WRITERS * 2 + 10;
        let turn = TurnId::generate();
        for n in 0..count {
            let id = SessionId::new(format!("s{n}")).unwrap();
            store
                .append(&id, NewRecord::message(turn.clone(), Message::human("one")))
                .await
                .unwrap();
        }
        let inner = &store.inner;
        let open_writers = held(&inner.slots)
            .values()
            .filter(|slot| matches!(*lock_state(slot), State::Open(_)))
            .count();
        assert!(
            open_writers <= MAX_OPEN_WRITERS,
            "{open_writers} files are open"
        );
        assert!(held(&inner.open).len() <= MAX_OPEN_WRITERS);
        assert!(
            held(&inner.slots).len() <= MAX_OPEN_WRITERS,
            "a slot for every session that was ever touched: {}",
            held(&inner.slots).len()
        );

        // the first sessions lost their writers: they still load, and the next append continues their numbering
        let first = SessionId::new("s0").unwrap();
        let (state, _) = store.load(&first).await.unwrap();
        assert_eq!(state.records.len(), 1);
        let record = store
            .append(&first, NewRecord::message(turn, Message::ai("two")))
            .await
            .unwrap();
        assert_eq!(record.seq(), Seq(2));
        let (state, report) = store.load(&first).await.unwrap();
        assert_eq!(state.records.len(), 2);
        assert!(report.skipped.is_empty() && !report.torn_tail);
    }
}
