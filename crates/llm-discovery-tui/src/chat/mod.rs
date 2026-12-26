//! The chat pane's model: what a backend is, the messages it sends, and the one place server text is
//! made safe to draw (D33, D35, D59).
//!
//! Nothing here depends on the agent crate. The backend over `llm-discovery-agent` lives behind the
//! `chat` feature and implements [`ChatBackend`]; without it the TUI passes [`DisabledBackend`].

#[cfg(feature = "chat")]
pub mod agent_backend;
#[cfg(feature = "chat")]
pub mod agent_events;
pub mod ask;
pub mod copy;
pub mod key_choice;
pub mod keys;
pub mod state;
pub mod task;
#[cfg(feature = "chat")]
pub mod tools;
pub mod view;

use std::future::Future;
use std::pin::Pin;
use std::time::Duration;

use llm_discovery::DiscoveredModel;
use tokio::sync::{mpsc, watch};
use tokio::task::AbortHandle;

use ask::{
    AncestorGrant, AskAnswer, AskId, DirEdit, DirRow, OffReason, ToggleRefusal, ToolsState,
    ToolsToggle,
};
use task::{RawEvent, SafeText};

/// A boxed future that owns everything it needs, so the event loop can spawn it (0009).
pub type BoxFut<T> = Pin<Box<dyn Future<Output = T> + Send + 'static>>;
/// What [`Conversation::revoke_dir`] returns.
pub type RevokeFuture = BoxFut<RevokeReport>;
/// What [`ChatBackend::dirs`] returns.
pub type DirsFuture = BoxFut<DirsSnapshot>;
/// The `/dirs` fence: the epoch bump and the tombstones, written before any revoke (D351). `true` when the
/// fence was written; `false` when its task failed, which the job counts as a round-2 error (ID37).
pub type FenceFuture = BoxFut<bool>;
/// What [`ChatBackend::apply_dirs`] returns.
pub type ApplyFuture = BoxFut<ApplyResult>;

/// How long the `/dirs` job waits for a running reply to end before it aborts it (D351, PS-H1).
pub const RUN_END_BOUND: Duration = Duration::from_secs(10);
/// How long it waits again after the abort, for the run's drop guard to fire.
pub const RUN_ABORT_GRACE: Duration = Duration::from_secs(1);

/// What one revoke round of a `/dirs` apply did in one conversation.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RevokeReport {
    /// How many grants were revoked.
    pub revoked: usize,
    /// Every grant on an ancestor of an edited folder that was revoked (D347). The note names these.
    pub ancestors: Vec<AncestorGrant>,
    /// How many revokes failed.
    pub errors: usize,
}

/// What `/dirs` shows: the rows, canonicalised off the loop thread (D328).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DirsSnapshot {
    /// One row per canonical folder.
    pub rows: Vec<DirRow>,
    /// Why the store cannot be saved, when it is read-only.
    pub read_only: Option<String>,
    /// Why the working folder cannot be allowed whole, in `WideRefusal::describe` words.
    pub cwd_refusal: Option<&'static str>,
    /// The load task was lost or panicked: the rows are empty, and the loop keeps the previous rows and
    /// `read_only` and shows `NOTE_DIRS_LOAD_LOST` (G3, backend L3).
    pub load_failed: bool,
}

/// Why the allow store could not be read or written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum StoreError {
    /// The store is read-only for this run.
    ReadOnly,
    /// Reading or writing the file failed.
    Io,
    /// Another process holds the store's lock.
    Locked,
    /// The config folder or the file is not safe to use (a symlink, open to others, another owner).
    Unsafe,
    /// The file is not a store this version can read.
    Corrupt,
    /// The save was dropped before it was written (D325).
    Abandoned,
    /// There is no store: file tools are off.
    Unavailable,
}

impl StoreError {
    /// A short, path-free reason.
    #[must_use]
    pub const fn reason(self) -> &'static str {
        match self {
            Self::ReadOnly => "the allowed-folders file is read-only for this run",
            Self::Io => "the allowed-folders file could not be read or written",
            Self::Locked => "another copy of the app is using the allowed-folders file",
            Self::Unsafe => "the config folder is not safe to use",
            Self::Corrupt => "the allowed-folders file is not one this version can read",
            Self::Abandoned => "the save was cancelled",
            Self::Unavailable => "file tools are off",
        }
    }
}

/// The right to run one `/dirs` apply. While a ticket lives, no turn starts and no second apply begins
/// (D352, PS-M1). Dropping it clears the flag, on every path.
pub struct ApplyTicket {
    _guard: Box<dyn Send>,
    fence: Option<FenceFuture>,
}

impl std::fmt::Debug for ApplyTicket {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ApplyTicket")
            .field("fence", &self.fence.is_some())
            .finish_non_exhaustive()
    }
}

impl ApplyTicket {
    /// A ticket over `guard`, whose drop clears the applying flag, with the fence to run first.
    #[must_use]
    pub fn new(guard: Box<dyn Send>, fence: FenceFuture) -> Self {
        Self {
            _guard: guard,
            fence: Some(fence),
        }
    }

    /// The fence, once. The job runs it before any revoke.
    pub fn take_fence(&mut self) -> Option<FenceFuture> {
        self.fence.take()
    }
}

/// What the store and the live hub did in a `/dirs` apply.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApplyResult {
    /// Folders removed.
    pub removed: Vec<SafeText>,
    /// Folders set to read only.
    pub downgraded: Vec<SafeText>,
    /// An edited folder still covered by another row, and that row.
    pub still_covered: Vec<(SafeText, SafeText)>,
    /// Whether the store write worked. On `Err` the change holds for this run only.
    pub store: Result<(), StoreError>,
    /// Every edited folder whose change could not be made, live or in the file (ID17). The note names them.
    pub store_failed: Vec<SafeText>,
    /// The apply step was lost or panicked: the live change may not have taken effect, so the note says so
    /// and every conversation is refused (G3, security M1).
    pub outcome_unknown: bool,
}

impl ApplyResult {
    /// A result that changed nothing, because `why`.
    #[must_use]
    pub fn failed(why: StoreError) -> Self {
        Self {
            removed: Vec::new(),
            downgraded: Vec::new(),
            still_covered: Vec::new(),
            store: Err(why),
            store_failed: Vec::new(),
            outcome_unknown: false,
        }
    }

    /// The apply step was lost or panicked, so nothing is known about the live hub or the store.
    #[must_use]
    pub fn unknown() -> Self {
        Self {
            outcome_unknown: true,
            ..Self::failed(StoreError::Io)
        }
    }
}

/// How the wait for a running reply ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunEndOutcome {
    /// It ended by itself.
    Ended,
    /// It did not end within [`RUN_END_BOUND`] and was aborted.
    Aborted,
}

/// Everything the `/dirs` note says after an apply.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApplyNote {
    /// What the store and the hub did.
    pub result: ApplyResult,
    /// The ancestor grants that were revoked, from both rounds' reports.
    pub ancestors: Vec<AncestorGrant>,
    /// Whether a running reply was stopped.
    pub stopped: bool,
    /// How the wait for it ended.
    pub run: RunEndOutcome,
    /// How many revokes failed in the second round (ID25). Above zero, some grants may still be live,
    /// and the note says so.
    pub revoke_errors: usize,
}

/// The end of a conversation's latest run, to wait on (D351, PS-H2). It lives on the conversation, so
/// a stop elsewhere cannot drop it.
#[derive(Debug, Clone)]
pub struct RunEnd {
    /// Becomes `true` when the run ends; its sender is dropped with the run.
    pub rx: watch::Receiver<bool>,
    /// Aborts the run's task.
    pub abort: Option<AbortHandle>,
}

impl RunEnd {
    /// Waits for the run to end, up to `bound`. A dropped sender counts as ended. On timeout it aborts
    /// the run, waits up to [`RUN_ABORT_GRACE`] more for the drop guard, and returns `Aborted`.
    pub async fn wait(mut self, bound: Duration) -> RunEndOutcome {
        let ended = tokio::time::timeout(bound, self.rx.wait_for(|ended| *ended))
            .await
            .is_ok();
        if ended {
            return RunEndOutcome::Ended;
        }
        if let Some(abort) = &self.abort {
            abort.abort();
        }
        let _ = tokio::time::timeout(RUN_ABORT_GRACE, self.rx.wait_for(|ended| *ended)).await;
        RunEndOutcome::Aborted
    }
}

/// The messages between a `/dirs` apply job and the event loop, which owns every step (PU-C1, PB-H2).
#[derive(Debug)]
pub enum DirsMsg {
    /// The rows for the modal.
    Loaded(DirsSnapshot),
    /// The fence is written.
    Fenced,
    /// A revoke round finished in one conversation.
    Revoked {
        /// 1 or 2.
        round: u8,
        /// What it revoked.
        report: RevokeReport,
    },
    /// The wait for the running replies ended.
    RunEnded(RunEndOutcome),
    /// The store and the hub were changed.
    Applied(ApplyResult),
    /// A step's task was lost; the loop still reaches the hub change and drops the guard.
    StepLost {
        /// Which step.
        step: u8,
    },
    /// The tools' notes for the user, from [`ChatBackend::take_notes`] (ID35).
    Notes(Vec<String>),
}

// Compile-time checks (PB-L4): the loop moves a handle into its run, and the pane compares messages.
const _: () = {
    const fn send<T: Send>() {}
    const fn clone_eq<T: Clone + Eq>() {}
    send::<ChatHandle>();
    clone_eq::<task::ChatMsg>();
};

/// What to start a turn with.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TurnRequest {
    /// A new user message.
    Send(String),
    /// Run the last user message again, so the model sees the question once and none of the
    /// superseded replies. `text` is that message, for a conversation whose first try never stored it.
    Retry {
        /// The message to retry.
        text: String,
    },
}

/// A running turn: the events a backend produces, and the means to stop it. Dropping the handle stops
/// the turn cooperatively.
pub struct ChatHandle {
    /// The events, as the server sent them. They are made safe by [`task::forward`], never by the view.
    pub events: mpsc::Receiver<RawEvent>,
    stop: Option<Box<dyn FnOnce() + Send>>,
    stopped: bool,
    abort: Option<AbortHandle>,
}

impl std::fmt::Debug for ChatHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChatHandle")
            .field("events", &self.events)
            .field("stop", &self.stop.is_some())
            .field("abort", &self.abort.is_some())
            .finish()
    }
}

impl ChatHandle {
    /// A handle over `events` with no cooperative stop: [`ChatHandle::stop`] aborts `abort`'s task
    /// instead. Only tests make one: a real backend always has a cooperative stop.
    #[cfg(test)]
    #[must_use]
    pub fn new(events: mpsc::Receiver<RawEvent>, abort: Option<AbortHandle>) -> Self {
        Self {
            events,
            stop: None,
            stopped: false,
            abort,
        }
    }

    /// A handle over `events`. `stop` asks the turn to end and record how (it runs at most once);
    /// `abort` kills the task that feeds the events, for quit and clear only.
    #[must_use]
    pub fn with_stop(
        events: mpsc::Receiver<RawEvent>,
        stop: Box<dyn FnOnce() + Send>,
        abort: Option<AbortHandle>,
    ) -> Self {
        Self {
            events,
            stop: Some(stop),
            stopped: false,
            abort,
        }
    }

    /// Takes the event receiver, leaving a closed one behind, so a forwarding task can own it while
    /// the handle stays here to stop the turn.
    pub fn take_events(&mut self) -> mpsc::Receiver<RawEvent> {
        let (_, closed) = mpsc::channel(1);
        std::mem::replace(&mut self.events, closed)
    }

    /// Stops the turn cooperatively, so the session records how it ended. A handle made without a
    /// cooperative stop aborts its task instead. Calling it again does nothing.
    pub fn stop(&mut self) {
        if std::mem::replace(&mut self.stopped, true) {
            return;
        }
        match self.stop.take() {
            Some(stop) => stop(),
            None => self.abort(),
        }
    }

    /// Kills the task that feeds the events and closes the channel. For quit and clear only: the turn
    /// does not get to record how it ended.
    pub fn abort(&mut self) {
        if let Some(abort) = self.abort.take() {
            abort.abort();
        }
        self.events.close();
    }
}

impl Drop for ChatHandle {
    fn drop(&mut self) {
        self.stop();
    }
}

/// One chat with one model: it owns the conversation's history between turns.
///
/// The defaults of the tool methods fit a conversation with no file tools: it has no asks to answer, no
/// grants to list or revoke, and no run to wait on.
pub trait Conversation: Send {
    /// Starts a turn.
    ///
    /// # Errors
    ///
    /// Returns the reason the turn could not start. The caller sanitizes it before it is shown.
    fn start(&mut self, turn: TurnRequest) -> Result<ChatHandle, String>;

    /// Alt-X or `/new`: a fresh history. A running turn is aborted, because its history is discarded.
    fn clear(&mut self);

    /// Whether this conversation was opened for `model` with `key`, so it can be reused (D115).
    fn matches(&self, model: &DiscoveredModel, key: Option<&str>) -> bool;

    /// Points the conversation at a changed record or key (after a rescan, D115): what it talks to is
    /// rebuilt on the next turn. The history is kept unless the server's trust facts changed, and the
    /// answer says which, so the pane can tell the user. The default does nothing and keeps the
    /// history, for a conversation that has nothing to rebuild.
    fn rebind(&mut self, _model: &DiscoveredModel, _key: Option<String>) -> Rebound {
        Rebound::Kept
    }

    /// Answers the open ask `id`. An unknown or closed id is ignored.
    fn answer(&mut self, _id: &AskId, _answer: AskAnswer) {}

    /// Closes the ask book: every open and later ask of this run is denied (D351).
    fn close_book(&mut self) {}

    /// The session grants of this conversation, as `/dirs` rows.
    fn dir_rows(&self) -> Vec<DirRow> {
        Vec::new()
    }

    /// The grants on ancestors of the edited folders that an apply would also revoke: the advisory
    /// preview of the first `s` (D347).
    fn related_grants(&self, _edits: &[DirEdit]) -> Vec<AncestorGrant> {
        Vec::new()
    }

    /// Revokes every grant related to the edited folders. Lazy: the set is computed when the future is
    /// first polled, so a round built after the run ended sees the grants it recorded.
    fn revoke_dir(&self, _edits: &[DirEdit]) -> RevokeFuture {
        Box::pin(std::future::ready(RevokeReport::default()))
    }

    /// The end of the latest run, or `None` when nothing ever ran.
    fn run_end(&self) -> Option<RunEnd> {
        None
    }
}

/// What a [`Conversation::rebind`] did with the history.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rebound {
    /// The history was kept: the same server, with a new key, card or other detail.
    Kept,
    /// The history was dropped and a new conversation started, because the server is no longer
    /// trusted as it was (its certificate is no longer verified, or another provider answers).
    Restarted,
}

/// A conversation that cannot start anything: every turn fails with `reason`.
#[derive(Debug, Clone)]
pub struct FailedConversation {
    reason: String,
}

impl FailedConversation {
    /// A conversation whose turns fail with `reason`.
    #[must_use]
    pub fn new(reason: impl Into<String>) -> Self {
        Self {
            reason: reason.into(),
        }
    }
}

impl Conversation for FailedConversation {
    fn start(&mut self, _turn: TurnRequest) -> Result<ChatHandle, String> {
        Err(self.reason.clone())
    }

    fn clear(&mut self) {}

    fn matches(&self, _model: &DiscoveredModel, _key: Option<&str>) -> bool {
        true
    }
}

/// Starts chats against models.
///
/// The defaults of the `/dirs` methods fail closed for a backend with no file tools: no rows, no apply,
/// and tools off.
pub trait ChatBackend: Send + Sync {
    /// A conversation with `model`. `key` is exactly what [`key_choice::choose`] allowed, and the
    /// backend never reads the environment itself. Infallible: a backend that builds its agent on the
    /// first turn reports a build error as that turn's start error.
    ///
    /// The default is a conversation that fails every turn.
    fn open(&self, _model: &DiscoveredModel, _key: Option<String>) -> Box<dyn Conversation> {
        Box::new(FailedConversation::new(
            "this backend does not open conversations",
        ))
    }

    /// Whether this backend can chat at all. `false` makes Enter on a model say so at once instead of
    /// opening a pane that could never answer.
    fn available(&self) -> bool {
        true
    }

    /// The `/dirs` rows, canonicalised in `spawn_blocking`; `None` when the backend has no tools.
    fn dirs(&self) -> Option<DirsFuture> {
        None
    }

    /// Begins a `/dirs` apply: sets the applying flag synchronously, on the loop thread, before
    /// anything is spawned (D352). `None` when tools are off or another apply holds the flag.
    fn begin_apply(&self, _edits: &[DirEdit]) -> Option<ApplyTicket> {
        None
    }

    /// Changes the live hub, then writes the store, for `edits`.
    fn apply_dirs(&self, _ticket: &ApplyTicket, _edits: &[DirEdit]) -> ApplyFuture {
        Box::pin(std::future::ready(ApplyResult::failed(
            StoreError::Unavailable,
        )))
    }

    /// Whether a chat with `model` has file tools, and why not.
    fn tools_state(&self, _model: &DiscoveredModel) -> ToolsState {
        ToolsState::Off(OffReason::NoBackend)
    }

    /// Flips whether chats with `model` get file tools, for this process (D368). Fails closed by default.
    fn toggle_tools(&self, _model: &DiscoveredModel) -> ToolsToggle {
        ToolsToggle::Refused(ToggleRefusal::NoTools(OffReason::NoBackend))
    }

    /// The notes the tools hold for the user (a folder given twice, a store problem, a revoke that failed
    /// to undo), taken once, off the loop thread (TRD §4.0, ID35). The loop shows each as a chat note.
    fn take_notes(&self) -> BoxFut<Vec<String>> {
        Box::pin(std::future::ready(Vec::new()))
    }
}

/// The backend used when the `chat` feature is off.
#[derive(Debug, Clone, Copy, Default)]
pub struct DisabledBackend;

/// What Enter on a model shows when chat is not built in.
pub const DISABLED_MESSAGE: &str =
    "chat is not built in; reinstall with `cargo install llm-discovery-tui`";

impl ChatBackend for DisabledBackend {
    fn available(&self) -> bool {
        false
    }

    fn open(&self, _model: &DiscoveredModel, _key: Option<String>) -> Box<dyn Conversation> {
        Box::new(FailedConversation::new(DISABLED_MESSAGE))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    fn model() -> DiscoveredModel {
        DiscoveredModel::at("http://127.0.0.1:11434", "m").unwrap()
    }

    #[test]
    fn the_disabled_backend_is_not_available() {
        assert!(!DisabledBackend.available());
    }

    #[test]
    fn a_disabled_conversation_fails_every_turn_with_the_same_message() {
        let mut conversation = DisabledBackend.open(&model(), None);
        for turn in [
            TurnRequest::Send("hi".into()),
            TurnRequest::Retry { text: "hi".into() },
        ] {
            assert_eq!(conversation.start(turn).unwrap_err(), DISABLED_MESSAGE);
        }
        conversation.clear();
        assert!(conversation.matches(&model(), Some("k")));
    }

    #[test]
    fn the_default_open_is_a_conversation_that_cannot_start() {
        struct Plain;
        impl ChatBackend for Plain {}
        let mut conversation = Plain.open(&model(), None);
        assert!(conversation.start(TurnRequest::Send("a".into())).is_err());
        assert!(Plain.available());
    }

    #[tokio::test]
    async fn stop_runs_the_cooperative_stop_once_and_leaves_the_task_alone() {
        let (tx, rx) = mpsc::channel(4);
        let task = tokio::spawn(async move {
            tx.closed().await;
        });
        let calls = Arc::new(AtomicUsize::new(0));
        let seen = Arc::clone(&calls);
        let mut handle = ChatHandle::with_stop(
            rx,
            Box::new(move || {
                seen.fetch_add(1, Ordering::SeqCst);
            }),
            Some(task.abort_handle()),
        );
        handle.stop();
        handle.stop();
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert!(!task.is_finished());
        // Dropping after a stop does not stop again.
        drop(handle);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        // The dropped receiver ends the task by itself.
        task.await.unwrap();
    }

    #[tokio::test]
    async fn dropping_a_handle_stops_it_cooperatively_and_does_not_abort() {
        let (tx, rx) = mpsc::channel::<RawEvent>(1);
        let task = tokio::spawn(async move {
            tx.closed().await;
            "ended on its own"
        });
        let calls = Arc::new(AtomicUsize::new(0));
        let seen = Arc::clone(&calls);
        let handle = ChatHandle::with_stop(
            rx,
            Box::new(move || {
                seen.fetch_add(1, Ordering::SeqCst);
            }),
            Some(task.abort_handle()),
        );
        drop(handle);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(task.await.unwrap(), "ended on its own");
    }

    #[tokio::test]
    async fn abort_kills_the_task_and_closes_the_channel_without_the_cooperative_stop() {
        let (tx, rx) = mpsc::channel(4);
        let task = tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_secs(3600)).await;
            let _ = tx.send(RawEvent::Text("never".into())).await;
        });
        let calls = Arc::new(AtomicUsize::new(0));
        let seen = Arc::clone(&calls);
        let mut handle = ChatHandle::with_stop(
            rx,
            Box::new(move || {
                seen.fetch_add(1, Ordering::SeqCst);
            }),
            Some(task.abort_handle()),
        );
        handle.abort();
        assert!(task.await.unwrap_err().is_cancelled());
        assert!(handle.events.recv().await.is_none());
        assert_eq!(calls.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn the_debug_output_says_what_the_handle_can_do() {
        let (_tx, rx) = mpsc::channel::<RawEvent>(1);
        let handle = ChatHandle::with_stop(rx, Box::new(|| {}), None);
        let text = format!("{handle:?}");
        assert!(
            text.contains("stop: true") && text.contains("abort: false"),
            "{text}"
        );
    }

    #[tokio::test]
    async fn cancelling_a_handle_stops_its_task_and_closes_the_channel() {
        let (tx, rx) = mpsc::channel(4);
        let task = tokio::spawn(async move {
            // Waits until it is aborted.
            tokio::time::sleep(std::time::Duration::from_secs(3600)).await;
            let _ = tx.send(RawEvent::Text("never".into())).await;
        });
        let mut handle = ChatHandle::new(rx, Some(task.abort_handle()));
        handle.abort();
        assert!(task.await.unwrap_err().is_cancelled());
        assert!(handle.events.recv().await.is_none());
    }

    #[tokio::test]
    async fn dropping_a_handle_aborts_its_task() {
        let (tx, rx) = mpsc::channel::<RawEvent>(1);
        let task = tokio::spawn(async move {
            tx.closed().await;
            tokio::time::sleep(std::time::Duration::from_secs(3600)).await;
        });
        drop(ChatHandle::new(rx, Some(task.abort_handle())));
        assert!(task.await.unwrap_err().is_cancelled());
    }
}
