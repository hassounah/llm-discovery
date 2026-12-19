//! The chat pane's model: what a backend is, the messages it sends, and the one place server text is
//! made safe to draw (D33, D35, D59).
//!
//! Nothing here depends on the client crate. The adapter over `llm-discovery-client` lives behind the
//! `chat` feature (step 3.2c) and implements [`ChatBackend`]; without it the TUI passes
//! [`DisabledBackend`].

#[cfg(feature = "chat")]
pub mod agent_backend;
#[cfg(feature = "chat")]
pub mod agent_events;
#[cfg(feature = "chat")]
pub mod client_backend;
pub mod key_choice;
pub mod keys;
pub mod state;
pub mod task;
pub mod view;

use llm_discovery::DiscoveredModel;
use tokio::sync::mpsc;
use tokio::task::AbortHandle;

use task::RawEvent;

/// Who said a turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    /// The person at the keyboard.
    User,
    /// The model.
    Assistant,
}

/// One turn of the request history. The history is kept in full, even when the transcript is capped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatTurn {
    /// Who said it.
    pub role: Role,
    /// What was said. Reasoning and tool requests are not part of the history.
    pub text: String,
}

impl ChatTurn {
    /// A user turn.
    #[must_use]
    pub fn user(text: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            text: text.into(),
        }
    }

    /// A model turn.
    #[must_use]
    pub fn assistant(text: impl Into<String>) -> Self {
        Self {
            role: Role::Assistant,
            text: text.into(),
        }
    }
}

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
    /// instead.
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

    /// Temporary name for [`ChatHandle::abort`], for the event loop until step 7 moves it to
    /// [`ChatHandle::stop`] and [`ChatHandle::abort`].
    pub fn cancel(&mut self) {
        self.abort();
    }
}

impl Drop for ChatHandle {
    fn drop(&mut self) {
        self.stop();
    }
}

/// One chat with one model: it owns the conversation's history between turns.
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
    /// rebuilt on the next turn and its history is kept. The default does nothing, for a conversation
    /// that has nothing to rebuild.
    fn rebind(&mut self, _model: &DiscoveredModel, _key: Option<String>) {}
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
pub trait ChatBackend: Send + Sync {
    /// Starts a reply to the last user turn in `history`. `key` is exactly what
    /// [`key_choice::choose`] allowed, and the backend never reads the environment itself.
    ///
    /// Temporary: the event loop uses [`ChatBackend::open`] now, and this goes with the client backend
    /// in step 8. The default refuses.
    ///
    /// # Errors
    ///
    /// Returns the reason the turn could not start. The caller sanitizes it before it is shown.
    fn start(
        &self,
        _model: &DiscoveredModel,
        _key: Option<String>,
        _history: &[ChatTurn],
    ) -> Result<ChatHandle, String> {
        Err("this backend opens conversations instead".to_owned())
    }

    /// A conversation with `model`. `key` is exactly what [`key_choice::choose`] allowed. Infallible:
    /// a backend that builds its agent on the first turn reports a build error as that turn's start
    /// error.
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

    fn start(
        &self,
        _model: &DiscoveredModel,
        _key: Option<String>,
        _history: &[ChatTurn],
    ) -> Result<ChatHandle, String> {
        Err(DISABLED_MESSAGE.to_owned())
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
    fn the_disabled_backend_says_why() {
        let err = DisabledBackend
            .start(&model(), None, &[ChatTurn::user("hi")])
            .unwrap_err();
        assert_eq!(err, DISABLED_MESSAGE);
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
        impl ChatBackend for Plain {
            fn start(
                &self,
                _: &DiscoveredModel,
                _: Option<String>,
                _: &[ChatTurn],
            ) -> Result<ChatHandle, String> {
                Err("x".into())
            }
        }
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

    #[test]
    fn turns_carry_their_role() {
        assert_eq!(ChatTurn::user("a").role, Role::User);
        assert_eq!(ChatTurn::assistant("b").role, Role::Assistant);
        assert_eq!(ChatTurn::assistant("b").text, "b");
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
        handle.cancel();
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
