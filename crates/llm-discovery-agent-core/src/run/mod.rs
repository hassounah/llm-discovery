//! Turn input and the running turn (TRD 4.3, 4.5).
//!
//! Step 2.1 declares the types and a run that delivers queued events. The turn loop that produces events
//! (layers 0 and 1) is step 2.2.

use std::collections::VecDeque;
use std::future::poll_fn;
use std::num::NonZeroU32;
use std::pin::Pin;
use std::sync::{Arc, Mutex, PoisonError};
use std::task::{Context, Poll};
use std::time::Duration;

use futures_core::Stream;
use llm_discovery::CancelToken;
use llm_discovery_client::{ContentPart, HumanMessage};
use serde::{Deserialize, Serialize};

use crate::config::ms_opt;
use crate::error::AgentError;
use crate::event::AgentEvent;
use crate::ids::{IdempotencyKey, Seq, TurnId};
use crate::outcome::{CancelReason, RunOutcome};
use crate::skill::SkillName;

/// Who produced an input. Anything but `User` is fenced as data when it is projected (D56).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Provenance {
    /// A person at the keyboard.
    #[default]
    User,
    /// A scheduled job.
    #[non_exhaustive]
    Scheduled {
        /// The job.
        job: String,
    },
    /// An external producer, such as a webhook.
    #[non_exhaustive]
    External {
        /// The producer.
        producer: String,
    },
}

impl Provenance {
    /// A scheduled job.
    #[must_use]
    pub fn scheduled(job: impl Into<String>) -> Self {
        Self::Scheduled { job: job.into() }
    }

    /// An external producer.
    #[must_use]
    pub fn external(producer: impl Into<String>) -> Self {
        Self::External {
            producer: producer.into(),
        }
    }
}

/// What a turn reacts to: a new message, or a retry of an earlier one.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum InputMessage {
    /// A new human message.
    #[non_exhaustive]
    New {
        /// The message.
        message: HumanMessage,
    },
    /// Re-run the turn of an earlier record without storing its message again.
    #[non_exhaustive]
    Retry {
        /// The record to retry.
        of: Seq,
    },
}

/// Per-run narrowing of the agent's limits. Every field can only narrow; a larger value than the agent's is
/// clamped.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct RunOverrides {
    /// A lower step cap.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_steps: Option<NonZeroU32>,
    /// How many earlier turns the model sees.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub history_turns: Option<u32>,
    /// Whether steps are persisted; `false` keeps only the final record.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub persist_steps: Option<bool>,
    /// A shorter deadline.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        rename = "deadline_ms",
        with = "ms_opt"
    )]
    pub deadline: Option<Duration>,
    /// The skills this run may catalogue (D68).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skills: Option<Vec<SkillName>>,
}

impl RunOverrides {
    /// No overrides.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets a lower step cap.
    #[must_use]
    pub fn with_max_steps(mut self, n: NonZeroU32) -> Self {
        self.max_steps = Some(n);
        self
    }

    /// Sets how many earlier turns the model sees.
    #[must_use]
    pub fn with_history_turns(mut self, n: u32) -> Self {
        self.history_turns = Some(n);
        self
    }

    /// Sets whether steps are persisted.
    #[must_use]
    pub fn with_persist_steps(mut self, yes: bool) -> Self {
        self.persist_steps = Some(yes);
        self
    }

    /// Sets a shorter deadline.
    #[must_use]
    pub fn with_deadline(mut self, d: Duration) -> Self {
        self.deadline = Some(d);
        self
    }

    /// Limits the run's skills.
    #[must_use]
    pub fn with_skills(mut self, skills: Vec<SkillName>) -> Self {
        self.skills = Some(skills);
        self
    }
}

/// One turn's input.
///
/// `provenance` and `overrides` are server-side decisions: never take them from untrusted JSON, because a caller
/// could claim `User` provenance to avoid the fence, or set `persist_steps: false` (D112). Use
/// [`TurnInput::from_untrusted`] in webhook and API handlers.
///
/// `Debug` prints message content: do not log it at levels you ship (D105).
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::{ContentPart, HumanMessage, Provenance, TurnInput};
///
/// let message = HumanMessage::new(vec![ContentPart::text("hi")]);
/// let input = TurnInput::from_untrusted(message, "webhook");
/// assert_eq!(input.provenance, Provenance::external("webhook"));
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TurnInput {
    /// The message, or the record to retry.
    pub message: InputMessage,
    /// The caller's key that makes the input idempotent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idempotency_key: Option<IdempotencyKey>,
    /// Who produced the input (D56).
    #[serde(default)]
    pub provenance: Provenance,
    /// Per-run narrowing.
    #[serde(default)]
    pub overrides: RunOverrides,
}

impl TurnInput {
    /// A new message from a user.
    #[must_use]
    pub fn new(message: HumanMessage) -> Self {
        Self {
            message: InputMessage::New { message },
            idempotency_key: None,
            provenance: Provenance::User,
            overrides: RunOverrides::default(),
        }
    }

    /// A new text message from a user.
    #[must_use]
    pub fn text(text: impl Into<String>) -> Self {
        Self::new(HumanMessage::new(vec![ContentPart::text(text)]))
    }

    /// An input from an untrusted producer: `External` provenance and no overrides (D112).
    #[must_use]
    pub fn from_untrusted(message: HumanMessage, producer: impl Into<String>) -> Self {
        Self::new(message).with_provenance(Provenance::external(producer))
    }

    /// Re-runs the turn of record `of` without storing its message again.
    #[must_use]
    pub fn retry(of: Seq) -> Self {
        Self {
            message: InputMessage::Retry { of },
            idempotency_key: None,
            provenance: Provenance::User,
            overrides: RunOverrides::default(),
        }
    }

    /// Sets the idempotency key.
    #[must_use]
    pub fn with_idempotency_key(mut self, key: IdempotencyKey) -> Self {
        self.idempotency_key = Some(key);
        self
    }

    /// Sets the provenance.
    #[must_use]
    pub fn with_provenance(mut self, provenance: Provenance) -> Self {
        self.provenance = provenance;
        self
    }

    /// Sets the overrides.
    #[must_use]
    pub fn with_overrides(mut self, overrides: RunOverrides) -> Self {
        self.overrides = overrides;
        self
    }
}

impl From<&str> for TurnInput {
    fn from(text: &str) -> Self {
        Self::text(text)
    }
}

impl From<HumanMessage> for TurnInput {
    fn from(message: HumanMessage) -> Self {
        Self::new(message)
    }
}

/// Cancels a turn from anywhere. `Clone` and `Send`; the first reason given wins.
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::{CancelReason, StopHandle};
///
/// let handle = StopHandle::new();
/// let other = handle.clone();
/// other.cancel(CancelReason::User);
/// assert!(handle.is_cancelled());
/// ```
#[derive(Clone, Debug, Default)]
pub struct StopHandle {
    token: CancelToken,
    reason: Arc<Mutex<Option<CancelReason>>>,
}

impl StopHandle {
    /// A handle with a fresh token.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// A handle that cancels with `token`.
    #[must_use]
    pub fn with_token(token: CancelToken) -> Self {
        Self {
            token,
            reason: Arc::default(),
        }
    }

    /// Cancels the turn. The first reason given is kept.
    pub fn cancel(&self, reason: CancelReason) {
        self.reason
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get_or_insert(reason);
        self.token.cancel();
    }

    /// Whether the turn was cancelled.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.token.is_cancelled()
    }

    /// The reason of the first cancel, when there was one.
    #[must_use]
    pub fn reason(&self) -> Option<CancelReason> {
        self.reason
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// The token the loop waits on.
    #[must_use]
    pub fn token(&self) -> &CancelToken {
        &self.token
    }
}

/// A running turn: a `Stream` of events. Dropping it cancels the turn (D23).
///
/// `next` and the `Stream` impl are the event loop; `outcome` drains for you; `outcome_with` observes and drains.
/// A run needs a tokio runtime. `Debug` prints content (D105).
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::{AgentError, AgentEvent, AgentRun, ConfigError, TurnId};
///
/// # async fn demo() {
/// let run = AgentRun::failed(TurnId::generate(), ConfigError::new("o", "r").into());
/// assert!(run.outcome().await.is_err());
/// # }
/// ```
pub struct AgentRun {
    turn_id: TurnId,
    queue: VecDeque<AgentEvent>,
    stop: StopHandle,
}

impl AgentRun {
    /// A run that delivers `events`, then ends.
    #[cfg_attr(not(test), allow(dead_code))] // replaced by the state machine of step 2.2
    pub(crate) fn from_events(turn_id: TurnId, events: Vec<AgentEvent>, stop: StopHandle) -> Self {
        Self {
            turn_id,
            queue: events.into(),
            stop,
        }
    }

    /// A run whose only event is `Failed(error)`: an error before `TurnStarted` (D110).
    #[must_use]
    pub fn failed(turn_id: TurnId, error: AgentError) -> Self {
        Self {
            turn_id,
            queue: VecDeque::from([AgentEvent::Failed(error)]),
            stop: StopHandle::new(),
        }
    }

    /// The turn's id.
    #[must_use]
    pub fn turn_id(&self) -> &TurnId {
        &self.turn_id
    }

    /// The next event, or `None` after the terminal event.
    pub async fn next(&mut self) -> Option<AgentEvent> {
        poll_fn(|cx| Pin::new(&mut *self).poll_next(cx)).await
    }

    /// Drains the run and returns its outcome. A `Failed` event is the `Err`.
    pub async fn outcome(self) -> Result<RunOutcome, AgentError> {
        self.outcome_with(|_| {}).await
    }

    /// Like [`AgentRun::outcome`], and calls `f` with every event first.
    pub async fn outcome_with(
        mut self,
        mut f: impl FnMut(&AgentEvent) + Send,
    ) -> Result<RunOutcome, AgentError> {
        while let Some(event) = self.next().await {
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

    /// Cancels the turn.
    pub fn cancel(&self, reason: CancelReason) {
        self.stop.cancel(reason);
    }

    /// A handle that cancels the turn from elsewhere.
    #[must_use]
    pub fn stop_handle(&self) -> StopHandle {
        self.stop.clone()
    }
}

impl Stream for AgentRun {
    type Item = AgentEvent;

    fn poll_next(mut self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Option<AgentEvent>> {
        Poll::Ready(self.queue.pop_front())
    }
}

impl Drop for AgentRun {
    fn drop(&mut self) {
        self.stop.cancel(CancelReason::User);
    }
}

impl std::fmt::Debug for AgentRun {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AgentRun")
            .field("turn_id", &self.turn_id)
            .field("queued", &self.queue)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use futures_util::StreamExt;

    use super::*;
    use crate::outcome::StopReason;

    fn human(text: &str) -> HumanMessage {
        HumanMessage::new(vec![ContentPart::text(text)])
    }

    #[test]
    fn from_untrusted_is_external_without_overrides() {
        let input = TurnInput::from_untrusted(human("x"), "webhook");
        assert_eq!(
            input.provenance,
            Provenance::External {
                producer: "webhook".to_owned()
            }
        );
        assert_eq!(input.overrides, RunOverrides::default());
        assert!(input.idempotency_key.is_none());
    }

    #[test]
    fn turn_input_constructors_and_conversions() {
        assert_eq!(TurnInput::from("hi"), TurnInput::text("hi"));
        assert_eq!(TurnInput::from(human("hi")), TurnInput::text("hi"));
        let retry = TurnInput::retry(Seq(4));
        assert_eq!(retry.message, InputMessage::Retry { of: Seq(4) });
        let full = TurnInput::text("x")
            .with_idempotency_key(IdempotencyKey::new("k").unwrap())
            .with_provenance(Provenance::scheduled("nightly"))
            .with_overrides(RunOverrides::new().with_max_steps(NonZeroU32::new(2).unwrap()));
        assert_eq!(
            full.provenance,
            Provenance::Scheduled {
                job: "nightly".to_owned()
            }
        );
        assert_eq!(full.overrides.max_steps.map(NonZeroU32::get), Some(2));
    }

    #[test]
    fn turn_input_round_trips_and_defaults() {
        let input = TurnInput::text("hello")
            .with_overrides(
                RunOverrides::new()
                    .with_deadline(Duration::from_millis(1500))
                    .with_history_turns(3)
                    .with_persist_steps(false)
                    .with_skills(vec![SkillName::new("s").unwrap()]),
            )
            .with_provenance(Provenance::external("p"));
        let json = serde_json::to_value(&input).unwrap();
        assert_eq!(json["overrides"]["deadline_ms"], 1500);
        assert_eq!(serde_json::from_value::<TurnInput>(json).unwrap(), input);
        let minimal: TurnInput =
            serde_json::from_value(serde_json::json!({"message": {"type": "retry", "of": 2}}))
                .unwrap();
        assert_eq!(minimal.provenance, Provenance::User);
        assert_eq!(minimal.overrides, RunOverrides::default());
        let plain = serde_json::to_value(RunOverrides::default()).unwrap();
        assert_eq!(plain, serde_json::json!({}));
    }

    #[test]
    fn stop_handle_keeps_the_first_reason() {
        let handle = StopHandle::new();
        assert!(!handle.is_cancelled() && handle.reason().is_none());
        let clone = handle.clone();
        clone.cancel(CancelReason::Timeout);
        handle.cancel(CancelReason::User);
        assert!(handle.is_cancelled());
        assert_eq!(handle.reason(), Some(CancelReason::Timeout));
        let token = CancelToken::new();
        let from_token = StopHandle::with_token(token.clone());
        from_token.cancel(CancelReason::Shutdown);
        assert!(token.is_cancelled());
        assert!(from_token.token().is_cancelled());
    }

    #[tokio::test]
    async fn a_failed_run_has_one_event_and_an_err_outcome() {
        let mut run = AgentRun::failed(TurnId::generate(), AgentError::internal("boom"));
        assert!(matches!(run.next().await, Some(AgentEvent::Failed(_))));
        assert!(run.next().await.is_none());
        let error = AgentRun::failed(TurnId::generate(), AgentError::internal("boom"))
            .outcome()
            .await
            .unwrap_err();
        assert!(error.to_string().contains("boom"));
    }

    #[tokio::test]
    async fn outcome_returns_the_finished_outcome_and_observes_events() {
        let id = TurnId::generate();
        let outcome = RunOutcome::new(id.clone(), StopReason::Completed);
        let run = AgentRun::from_events(
            id,
            vec![AgentEvent::Finished(outcome.clone())],
            StopHandle::new(),
        );
        let mut seen = 0;
        let got = run.outcome_with(|_| seen += 1).await.unwrap();
        assert_eq!(got, outcome);
        assert_eq!(seen, 1);
    }

    #[tokio::test]
    async fn a_run_without_a_terminal_event_is_an_internal_error() {
        let run = AgentRun::from_events(TurnId::generate(), Vec::new(), StopHandle::new());
        assert!(matches!(
            run.outcome().await,
            Err(AgentError::Internal { .. })
        ));
    }

    #[tokio::test]
    async fn it_is_a_stream_and_drop_cancels() {
        let stop = StopHandle::new();
        let id = TurnId::generate();
        let mut run = AgentRun::from_events(
            id.clone(),
            vec![AgentEvent::Failed(AgentError::internal("x"))],
            stop.clone(),
        );
        assert_eq!(run.turn_id(), &id);
        assert!(run.next().await.is_some());
        assert!(run.next().await.is_none());
        let handle = run.stop_handle();
        run.cancel(CancelReason::User);
        assert!(handle.is_cancelled());
        let stop2 = StopHandle::new();
        let run2 = AgentRun::from_events(TurnId::generate(), Vec::new(), stop2.clone());
        let events: Vec<AgentEvent> = run2.collect().await;
        assert!(events.is_empty());
        assert!(stop2.is_cancelled());
        assert_eq!(stop2.reason(), Some(CancelReason::User));
        assert_eq!(
            stop.reason(),
            Some(CancelReason::User),
            "cancel on the run reaches its stop handle"
        );
    }
}
