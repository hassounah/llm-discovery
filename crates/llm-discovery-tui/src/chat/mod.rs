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

/// A running turn: the events a backend produces, and the means to stop it. Dropping the handle stops
/// the turn.
#[derive(Debug)]
pub struct ChatHandle {
    /// The events, as the server sent them. They are made safe by [`task::forward`], never by the view.
    pub events: mpsc::Receiver<RawEvent>,
    abort: Option<AbortHandle>,
}

impl ChatHandle {
    /// A handle over `events`. `abort` stops the task that feeds them.
    #[must_use]
    pub fn new(events: mpsc::Receiver<RawEvent>, abort: Option<AbortHandle>) -> Self {
        Self { events, abort }
    }

    /// Takes the event receiver, leaving a closed one behind, so a forwarding task can own it while
    /// the handle stays here to stop the turn.
    pub fn take_events(&mut self) -> mpsc::Receiver<RawEvent> {
        let (_, closed) = mpsc::channel(1);
        std::mem::replace(&mut self.events, closed)
    }

    /// Stops the turn.
    pub fn cancel(&mut self) {
        if let Some(abort) = self.abort.take() {
            abort.abort();
        }
        self.events.close();
    }
}

impl Drop for ChatHandle {
    fn drop(&mut self) {
        self.cancel();
    }
}

/// Starts a turn against a model.
pub trait ChatBackend: Send + Sync {
    /// Starts a reply to the last user turn in `history`. `key` is exactly what
    /// [`key_choice::choose`] allowed, and the backend never reads the environment itself.
    ///
    /// # Errors
    ///
    /// Returns the reason the turn could not start. The caller sanitizes it before it is shown.
    fn start(
        &self,
        model: &DiscoveredModel,
        key: Option<String>,
        history: &[ChatTurn],
    ) -> Result<ChatHandle, String>;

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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_disabled_backend_says_why() {
        let model = DiscoveredModel::at("http://127.0.0.1:11434", "m").unwrap();
        let err = DisabledBackend
            .start(&model, None, &[ChatTurn::user("hi")])
            .unwrap_err();
        assert_eq!(err, DISABLED_MESSAGE);
        assert!(!DisabledBackend.available());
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
