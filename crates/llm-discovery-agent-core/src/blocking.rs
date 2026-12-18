//! A blocking mirror of the async API, behind the `blocking` feature (D51, D99).
//!
//! The seams stay async. This module only wraps the entry points: [`Agent`], [`Session`] and the event
//! iterator [`RunIter`]. A closure for a tool or an approver is written with `FnTool::blocking` or
//! `ApproverFn::blocking`, which run it on `spawn_blocking`.
//!
//! Every turn and every session call runs on a private two-worker runtime named `llm-discovery-agent-blocking`,
//! with time enabled, created on first use and kept for the life of the process. The caller waits on a channel,
//! so the calls are legal from any thread: a plain thread, a `spawn_blocking` thread, or an async worker. On an
//! async worker the call blocks that worker, which is an anti-pattern, but it cannot deadlock the caller's
//! runtime, because the work never runs on it.
//!
//! A process can therefore hold two private blocking runtimes: the client's and this one (K11). They are
//! separate and each has its own two threads.
//!
//! # Calls from inside the private runtime
//!
//! The private runtime has only two workers, so a call that waits for them from one of them could wait for
//! itself. The futures of a tool, a hook or an approver of a blocking agent's turn run on those workers, so
//! **they must not call this module, and a hook must not block synchronously** (a `thread::sleep` holds a
//! worker). A blocking call made from a worker is refused at once instead of hanging: a session call returns
//! `StoreError::backend("blocking call from inside the agent runtime")`, an agent call gives a single `Failed`
//! event, and `history()` and `state()` log a warning and return their fallback. A sync closure given to
//! `FnTool::blocking` or `ApproverFn::blocking` runs on a `spawn_blocking` thread and may call this module.
//! The `spawn_blocking` pool of the private runtime is marked too, so a plain `std::thread` or closure running
//! there is refused as well. Only `FnTool::blocking` and `ApproverFn::blocking` lift the mark for the closure
//! they run.
//!
//! # Lifetime
//!
//! - **A failed start is permanent.** If the private runtime cannot be built (for example the process is out of
//!   threads), the failure is kept for the life of the process and there is no retry: every call reports it.
//! - **There is no graceful shutdown.** The runtime is a static that is never dropped. When the process exits, a
//!   turn still running is cut off without a final record; the next run of that session closes the open turn
//!   (D84), and the operating system releases a file store's lock.
//!
//! Dropping a [`RunIter`] cancels the turn at once, even while the model is silent, and returns only after the
//! session is free again (see [`RunIter`]).
//!
//! Deliberately absent: the supervisor, a `Stream` implementation and `next().await`.
//!
//! # Example
//!
//! ```no_run
//! use llm_discovery_agent_core::blocking::Agent;
//! use llm_discovery_agent_core::{AgentEvent, ModelPool};
//!
//! # fn demo(pool: ModelPool) -> Result<(), Box<dyn std::error::Error>> {
//! let agent = Agent::new(llm_discovery_agent_core::Agent::builder(pool).build()?);
//! for event in agent.ask("hello") {
//!     if let AgentEvent::Finished(outcome) = event {
//!         println!("{:?}", outcome.reply);
//!     }
//! }
//! # Ok(())
//! # }
//! ```

use std::fmt;
use std::future::Future;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use tokio::runtime::{Builder, Runtime};
use tokio::sync::{Semaphore, oneshot};

use crate::agent::RunContext;
use crate::error::{AgentError, StoreError};
use crate::event::AgentEvent;
use crate::ids::{Seq, SessionId, TurnId};
use crate::outcome::{CancelReason, RunOutcome};
use crate::run::{AgentRun, StopHandle, TurnInput};
use crate::session::{HistoryStore, LoadReport, SessionState};
use crate::supervisor::AdmissionError;
use crate::worker::{mark_private_thread, on_private_worker};
use crate::{Message, obs};

/// Events that wait for the consumer before the forwarder stops asking the turn for more (D23).
const ITER_BUFFER: usize = 64;

/// How long dropping a [`RunIter`] waits for the turn to give up its session.
const RELEASE_WAIT: Duration = Duration::from_secs(1);

/// The message of the `StoreError::Backend` that [`Session::reset`] returns while a turn is running on the
/// session, so a caller can tell that case from a store failure.
pub const RESET_BUSY: &str = "the session is busy: a turn is running";

/// Why a blocking call from one of the private runtime's own threads is refused.
const REFUSED: &str = "blocking call from inside the agent runtime";

static RUNTIME: OnceLock<Result<Runtime, String>> = OnceLock::new();

/// Forwarding tasks that have been started and have not ended.
static ALIVE: AtomicUsize = AtomicUsize::new(0);

fn runtime() -> Result<&'static Runtime, String> {
    RUNTIME
        .get_or_init(|| {
            Builder::new_multi_thread()
                .worker_threads(2)
                .thread_name("llm-discovery-agent-blocking")
                .on_thread_start(mark_private_thread)
                .enable_time()
                .build()
                .map_err(|e| format!("failed to start the blocking runtime: {e}"))
        })
        .as_ref()
        .map_err(Clone::clone)
}

/// Runs `future` on the private runtime and waits for its result. A call from one of the runtime's own threads
/// is refused: it could wait for the thread it holds.
fn run_blocking<T: Send + 'static>(
    future: impl Future<Output = T> + Send + 'static,
) -> Result<T, String> {
    if on_private_worker() {
        return Err(REFUSED.to_owned());
    }
    let runtime = runtime()?;
    let (tx, rx) = mpsc::channel();
    runtime.spawn(async move {
        let _ = tx.send(future.await);
    });
    rx.recv()
        .map_err(|_| "the call ended without a result".to_owned())
}

/// The number of turn-forwarding tasks still running. A test hook: after a [`RunIter`] is dropped it reaches 0.
#[cfg(feature = "__test-support")]
#[doc(hidden)]
#[must_use]
pub fn alive_runs() -> usize {
    ALIVE.load(Ordering::SeqCst)
}

/// Counts one forwarding task from before it is spawned until it ends.
struct Alive;

impl Alive {
    fn new() -> Self {
        ALIVE.fetch_add(1, Ordering::SeqCst);
        Self
    }
}

impl Drop for Alive {
    fn drop(&mut self) {
        ALIVE.fetch_sub(1, Ordering::SeqCst);
    }
}

/// The blocking [`crate::Agent`]. Cloning is cheap.
///
/// # Example
///
/// ```no_run
/// use llm_discovery_agent_core::blocking;
///
/// # fn demo(agent: llm_discovery_agent_core::Agent) {
/// let agent = blocking::Agent::new(agent);
/// let outcome = agent.ask("hi").outcome();
/// # let _ = outcome;
/// # }
/// ```
pub struct Agent<C = ()> {
    inner: crate::Agent<C>,
}

impl<C> Clone for Agent<C> {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }
}

impl<C> From<crate::Agent<C>> for Agent<C> {
    fn from(inner: crate::Agent<C>) -> Self {
        Self { inner }
    }
}

impl<C> Agent<C> {
    /// Wraps an async agent.
    #[must_use]
    pub fn new(agent: crate::Agent<C>) -> Self {
        Self { inner: agent }
    }

    /// The async agent, for its configuration and pool.
    #[must_use]
    pub fn as_async(&self) -> &crate::Agent<C> {
        &self.inner
    }
}

impl Agent<()> {
    /// One transient turn with `RunContext::default()` (D103).
    pub fn ask(&self, text: impl Into<String>) -> RunIter {
        RunIter::start(self.inner.ask(text))
    }

    /// One session turn with `RunContext::default()` (D103).
    pub fn chat(&self, session: &Session, text: impl Into<String>) -> RunIter {
        RunIter::start(self.inner.chat(session.as_async(), text))
    }
}

impl<C: Send + Sync + 'static> Agent<C> {
    /// One turn over an explicit history. Nothing is persisted.
    pub fn run(&self, history: Vec<Message>, input: TurnInput, cx: RunContext<C>) -> RunIter {
        RunIter::start(self.inner.run(history, input, cx))
    }

    /// One turn in a session. A second concurrent turn on the same session gives `SessionBusy` as the first
    /// and only event.
    pub fn run_in(&self, session: &Session, input: TurnInput, cx: RunContext<C>) -> RunIter {
        RunIter::start(self.inner.run_in(session.as_async(), input, cx))
    }
}

impl<C> fmt::Debug for Agent<C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("blocking::Agent").finish_non_exhaustive()
    }
}

/// The events of a turn, as an iterator. The last item is `Finished` or `Failed`. **Dropping it cancels the
/// turn at once**, even while the model is silent.
///
/// `drop` also waits, for at most one second, until the turn has let go of its session, so a `chat` on the same
/// session right after the drop is not refused as busy. (A drop made from inside the private runtime does not
/// wait.) A `RunIter` is `Send` but not `Sync`: share it by moving it, or use [`stop_handle`](Self::stop_handle)
/// to cancel from another thread.
pub struct RunIter {
    turn_id: TurnId,
    events: Receiver<AgentEvent>,
    credits: Arc<Semaphore>,
    stop: StopHandle,
    // Dropping the sender wakes the forwarder, which cancels the turn.
    drop_signal: Option<oneshot::Sender<()>>,
    // The forwarder holds the other end and lets go of it after the turn is gone, which disconnects this one.
    released: Receiver<()>,
    // A call from inside the private runtime was refused and reported once.
    refused: bool,
}

impl RunIter {
    fn start(run: AgentRun) -> Self {
        let turn_id = run.turn_id().clone();
        let stop = run.stop_handle();
        let (tx, events) = mpsc::channel();
        let (release, released) = mpsc::channel();
        let credits = Arc::new(Semaphore::new(ITER_BUFFER));
        let (drop_signal, drop_rx) = oneshot::channel();
        let iter = Self {
            turn_id,
            events,
            credits: Arc::clone(&credits),
            stop,
            drop_signal: Some(drop_signal),
            released,
            refused: false,
        };
        let started = if on_private_worker() {
            Err(REFUSED.to_owned())
        } else {
            runtime()
        };
        match started {
            Ok(runtime) => {
                let alive = Alive::new();
                runtime.spawn(forward(run, tx, credits, drop_rx, alive, release));
            }
            Err(reason) => {
                let _ = tx.send(AgentEvent::Failed(AgentError::internal(&reason)));
            }
        }
        iter
    }

    /// The turn's id.
    #[must_use]
    pub fn turn_id(&self) -> &TurnId {
        &self.turn_id
    }

    /// Cancels the turn. The iterator then ends with the `Cancelled` outcome.
    pub fn cancel(&self, reason: CancelReason) {
        self.stop.cancel(reason);
    }

    /// A handle that cancels the turn from another thread.
    #[must_use]
    pub fn stop_handle(&self) -> StopHandle {
        self.stop.clone()
    }

    /// Drains the iterator and returns the outcome. A `Failed` event is the `Err`.
    ///
    /// # Errors
    ///
    /// The `AgentError` of a `Failed` event.
    pub fn outcome(self) -> Result<RunOutcome, AgentError> {
        self.outcome_with(|_| {})
    }

    /// Like [`outcome`](Self::outcome), calling `f` with every event first.
    ///
    /// # Errors
    ///
    /// The `AgentError` of a `Failed` event.
    pub fn outcome_with(
        mut self,
        mut f: impl FnMut(&AgentEvent),
    ) -> Result<RunOutcome, AgentError> {
        for event in &mut self {
            f(&event);
            match event {
                AgentEvent::Finished(outcome) => return Ok(outcome),
                AgentEvent::Failed(error) => return Err(error),
                _ => {}
            }
        }
        Err(AgentError::internal(
            "the run ended without a terminal event",
        ))
    }
}

impl Iterator for RunIter {
    type Item = AgentEvent;

    fn next(&mut self) -> Option<AgentEvent> {
        let event = if on_private_worker() {
            // waiting here could wait for the worker this thread is: take what is ready, and refuse the rest
            match self.events.try_recv() {
                Ok(event) => event,
                Err(TryRecvError::Disconnected) => return None,
                Err(TryRecvError::Empty) if self.refused => return None,
                Err(TryRecvError::Empty) => {
                    self.refused = true;
                    return Some(AgentEvent::Failed(AgentError::internal(REFUSED)));
                }
            }
        } else {
            self.events.recv().ok()?
        };
        self.credits.add_permits(1);
        Some(event)
    }
}

impl Drop for RunIter {
    fn drop(&mut self) {
        self.stop.cancel(CancelReason::User);
        // wakes the forwarder, which drops the turn, and with it the session's busy mark
        drop(self.drop_signal.take());
        if !on_private_worker() {
            // `Disconnected` is the answer: the forwarder is done. A timeout leaves the drop late, not stuck.
            if self.released.recv_timeout(RELEASE_WAIT) == Err(mpsc::RecvTimeoutError::Timeout) {
                obs::release_wait_timed_out(&self.turn_id);
            }
        }
    }
}

impl fmt::Debug for RunIter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RunIter")
            .field("turn_id", &self.turn_id)
            .finish_non_exhaustive()
    }
}

/// Drives the turn on the private runtime, then reports it gone: the turn, and the session's busy mark with it,
/// is dropped before `alive` and `released` are.
async fn forward(
    run: AgentRun,
    tx: mpsc::Sender<AgentEvent>,
    credits: Arc<Semaphore>,
    dropped: oneshot::Receiver<()>,
    alive: Alive,
    released: mpsc::Sender<()>,
) {
    drive(run, tx, credits, dropped).await;
    drop(alive);
    drop(released);
}

/// Hands the turn's events to the iterator, at most `ITER_BUFFER` ahead of the consumer. It stops, and cancels
/// the turn, as soon as the iterator is dropped.
async fn drive(
    mut run: AgentRun,
    tx: mpsc::Sender<AgentEvent>,
    credits: Arc<Semaphore>,
    mut dropped: oneshot::Receiver<()>,
) {
    loop {
        let permit = tokio::select! {
            biased;
            _ = &mut dropped => break,
            permit = credits.acquire() => permit,
        };
        let Ok(permit) = permit else {
            break;
        };
        permit.forget();
        let event = tokio::select! {
            biased;
            _ = &mut dropped => break,
            event = run.next() => event,
        };
        match event {
            Some(event) => {
                if tx.send(event).is_err() {
                    break;
                }
            }
            None => return,
        }
    }
    run.cancel(CancelReason::User);
}

/// The blocking [`crate::Session`]. Cloning is cheap, and a clone is the same session.
///
/// The two are interchangeable: [`as_async`](Self::as_async) borrows the inner session and `From` wraps one.
#[derive(Clone)]
pub struct Session {
    inner: crate::Session,
}

fn store_failure(reason: String) -> StoreError {
    StoreError::backend(reason)
}

impl Session {
    /// Opens an existing session: takes the writer lock and loads the records. A second open of the same id
    /// gives `StoreError::Locked` at once.
    ///
    /// # Errors
    ///
    /// As [`crate::Session::open`]: a `StoreError::Backend` reason returned from here is not scrubbed.
    pub fn open(store: Arc<dyn HistoryStore>, id: SessionId) -> Result<Opened, StoreError> {
        run_blocking(async move { crate::Session::open(store, id).await })
            .map_err(store_failure)?
            .map(Opened::wrap)
    }

    /// Opens a session, creating it when it is missing.
    ///
    /// # Errors
    ///
    /// As [`crate::Session::open_or_create`]: a `StoreError::Backend` reason returned from here is not scrubbed.
    pub fn open_or_create(
        store: Arc<dyn HistoryStore>,
        id: SessionId,
    ) -> Result<Opened, StoreError> {
        run_blocking(async move { crate::Session::open_or_create(store, id).await })
            .map_err(store_failure)?
            .map(Opened::wrap)
    }

    /// Imports `history` into a session that has no records yet.
    ///
    /// # Errors
    ///
    /// As [`crate::Session::seed`].
    pub fn seed(
        store: Arc<dyn HistoryStore>,
        id: SessionId,
        history: Vec<Message>,
    ) -> Result<Session, StoreError> {
        run_blocking(async move { crate::Session::seed(store, id, history).await })
            .map_err(store_failure)?
            .map(Session::from)
    }

    /// A multi-turn session over a fresh `MemoryStore`, with a generated id.
    #[must_use]
    pub fn transient() -> Session {
        Self {
            inner: crate::Session::transient(),
        }
    }

    /// The session's id.
    #[must_use]
    pub fn id(&self) -> &SessionId {
        self.inner.id()
    }

    /// The live window, reloaded first when it may be stale. When the call cannot run (the private runtime
    /// cannot start, or the call came from inside it), the cached window, with a warning in the log.
    #[must_use]
    pub fn state(&self) -> SessionState {
        let inner = self.inner.clone();
        run_blocking(async move { inner.state().await }).unwrap_or_else(|_| {
            obs::blocking_fallback(obs::FallbackCall::State);
            self.inner.cached()
        })
    }

    /// The projected live window: what the model would see next. Empty (with a warning in the log) when the
    /// call cannot run (the private runtime cannot start, or the call came from inside it) or a stale session
    /// cannot be reloaded; D99 fixes this signature, so use [`Session::as_async`] and `history()` to see the
    /// error.
    #[must_use]
    pub fn history(&self) -> Vec<Message> {
        let inner = self.inner.clone();
        match run_blocking(async move { inner.history().await }) {
            Ok(Ok(history)) => history,
            // the call ran and the stale session could not be reloaded
            Ok(Err(_)) => {
                obs::session_reload_failed();
                Vec::new()
            }
            // the call could not run
            Err(_) => {
                obs::blocking_fallback(obs::FallbackCall::History);
                Vec::new()
            }
        }
    }

    /// Hides the history from the model (a new generation, D87).
    ///
    /// # Errors
    ///
    /// As [`crate::Session::reset`]. D99 fixes the error type to `StoreError`, so a reset refused because a turn
    /// is running is a `StoreError::Backend` whose message is exactly
    /// `"the session is busy: a turn is running"` (matchable as [`RESET_BUSY`]). A `StoreError::Backend` reason
    /// returned from here is not scrubbed: there is no agent redactor on this path.
    pub fn reset(&self) -> Result<Seq, StoreError> {
        let inner = self.inner.clone();
        run_blocking(async move { inner.reset().await })
            .map_err(store_failure)?
            .map_err(|error| match error {
                crate::AgentError::Store(store) => store,
                crate::AgentError::Admission(AdmissionError::SessionBusy) => {
                    StoreError::backend(RESET_BUSY)
                }
                other => StoreError::backend(other.to_string()),
            })
    }

    /// The async session, for the entry points that take one.
    #[must_use]
    pub fn as_async(&self) -> &crate::Session {
        &self.inner
    }
}

impl From<crate::Session> for Session {
    fn from(inner: crate::Session) -> Self {
        Self { inner }
    }
}

impl fmt::Debug for Session {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("blocking::Session")
            .field("id", self.inner.id())
            .finish_non_exhaustive()
    }
}

/// The result of opening a session: the session and what loading it repaired. Destructure it with `..`, because
/// it is `#[non_exhaustive]`.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct Opened {
    /// The open session.
    pub session: Session,
    /// What the load skipped or repaired.
    pub report: LoadReport,
}

impl Opened {
    fn wrap(opened: crate::Opened) -> Self {
        Self {
            session: Session::from(opened.session),
            report: opened.report,
        }
    }

    /// The session, logging a warning when the load found damage (D103). An open last turn alone is not damage.
    #[must_use]
    pub fn into_session(self) -> Session {
        if self.report.is_damaged() {
            obs::load_report_not_clean(&self.report);
        }
        self.session
    }
}
