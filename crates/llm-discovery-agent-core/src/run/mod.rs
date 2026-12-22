//! Turn input and the running turn (TRD 4.3, 4.5).
//!
//! `AgentRun` is a state machine: a boxed turn future that `poll_next` drives while the bounded queue is empty,
//! so the turn never runs ahead of the consumer. The turn itself is in `turn`.

pub(crate) mod turn;

use std::collections::VecDeque;
use std::future::{Future, poll_fn};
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
use crate::ids::{IdempotencyKey, Seq, ToolkitName, TurnId};
use crate::outcome::{CancelReason, RunOutcome};
use crate::policy::Grant;
use crate::skill::SkillName;
use crate::toolkit::LoadedToolkit;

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
    /// A producer this version does not know, read from a record a newer version wrote. It is fenced as
    /// external data, never trusted as a `User` (D56).
    #[serde(other)]
    Unknown,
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
    /// Whether steps are persisted. `false` skips the steps that call tools (the reply and its results); the
    /// final reply of the turn is still written, so the next turn remembers the answer. The steps stay in the
    /// model's view for the rest of the turn.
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
    /// The toolkits this run may catalogue and load (D68). It can only narrow: a name that is not registered
    /// is ignored.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub toolkits: Option<Vec<ToolkitName>>,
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

    /// Limits the run's toolkits. It can only narrow.
    #[must_use]
    pub fn with_toolkits(mut self, toolkits: Vec<ToolkitName>) -> Self {
        self.toolkits = Some(toolkits);
        self
    }
}

/// One turn's input.
///
/// `provenance` and `overrides` are server-side decisions: never take them from untrusted JSON, because a caller
/// could claim `User` provenance to avoid the fence, or set `persist_steps: false` (D112). Use
/// [`TurnInput::from_untrusted`] in webhook and API handlers.
///
/// `Debug` prints message content and the labels of any grants seeded with [`with_grants`](Self::with_grants):
/// do not log it at levels you ship (D105, P-SEC-L3).
///
/// **Run-only seeds.** [`with_toolkits`](Self::with_toolkits) and [`with_grants`](Self::with_grants) seed a run
/// without a session. They are in-memory only and are `#[serde(skip)]`: serializing an input leaves them out,
/// and deserializing one never seeds anything, so a stored or untrusted JSON input cannot carry a grant. The round
/// trip is therefore lossy on purpose, and `PartialEq` ignores both seeds for the same reason. A grant seeded this
/// way is accepted at any scope and holds for this run only; it never enters the session's or the agent's set.
/// [`from_untrusted`](Self::from_untrusted) leaves both empty.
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
#[derive(Debug, Clone, Serialize, Deserialize)]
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
    /// The loaded set for a run without a session (D189). Run-only; not serialized.
    #[serde(skip)]
    pub(crate) toolkits: Vec<LoadedToolkit>,
    /// Grants for this run only. Not serialized.
    #[serde(skip)]
    pub(crate) grants: Vec<Grant>,
}

/// Compares the message, key, provenance and overrides. The run-only seeds are ignored (they are not data that
/// round-trips).
impl PartialEq for TurnInput {
    fn eq(&self, other: &Self) -> bool {
        self.message == other.message
            && self.idempotency_key == other.idempotency_key
            && self.provenance == other.provenance
            && self.overrides == other.overrides
    }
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
            toolkits: Vec::new(),
            grants: Vec::new(),
        }
    }

    /// A new text message from a user.
    #[must_use]
    pub fn text(text: impl Into<String>) -> Self {
        Self::new(HumanMessage::new(vec![ContentPart::text(text)]))
    }

    /// An input from an untrusted producer: `External` provenance and no overrides (D112).
    ///
    /// The model sees the text parts, and the text of a document given as text, inside the external-data fence. A
    /// document given as a URL or as encoded bytes, and an image, audio or video part, cannot be fenced: the model
    /// reads them as they are, so do not pass such a part from a source you do not trust.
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
            toolkits: Vec::new(),
            grants: Vec::new(),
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

    /// Seeds the loaded set of a run without a session (D189). A toolkit that needs approval to load
    /// (`with_load_approval`) is restored only under a live grant (OD-19), so a seed alone never loads one.
    /// Run-only: see the type's notes.
    #[must_use]
    pub fn with_toolkits(mut self, loaded: Vec<LoadedToolkit>) -> Self {
        self.toolkits = loaded;
        self
    }

    /// Seeds grants for this run only, at any scope. Each one goes through the owning policy's `accept_grant`
    /// and the strict rules, gets a fresh id, and is refused with `Warning::GrantRefused` when it is forged or
    /// ineligible. A seed never enters the session's or the agent's set, and is gone when the run ends. Run-only:
    /// see the type's notes.
    #[must_use]
    pub fn with_grants(mut self, grants: Vec<Grant>) -> Self {
        self.grants = grants;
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
/// A run makes progress only while it is polled. A UI must poll it from its own task and pass the events on, not
/// from the render loop: a run nobody polls does not answer an approval, and the consumer-stall timer
/// (`consumer_stall_timeout`) ends it.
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
    queue: Arc<Mutex<VecDeque<AgentEvent>>>,
    /// The turn, until it has finished. Only `poll_next` drives it, and only while the queue is empty, so
    /// the turn never runs ahead of the consumer (D23).
    task: Option<Pin<Box<dyn Future<Output = ()> + Send>>>,
    stop: StopHandle,
}

/// How many events wait for the consumer before the turn pauses (D23).
const QUEUE_BOUND: usize = 64;

/// The turn's end of the event queue.
#[derive(Clone)]
pub(crate) struct Emitter {
    queue: Arc<Mutex<VecDeque<AgentEvent>>>,
}

impl Emitter {
    /// Queues `event`, waiting while the consumer has not caught up (back-pressure).
    pub(crate) async fn emit(&self, event: AgentEvent) {
        let mut pending = Some(event);
        poll_fn(|cx| {
            let mut queue = self.queue.lock().unwrap_or_else(PoisonError::into_inner);
            if queue.len() >= QUEUE_BOUND {
                cx.waker().wake_by_ref();
                return Poll::Pending;
            }
            if let Some(event) = pending.take() {
                queue.push_back(event);
            }
            Poll::Ready(())
        })
        .await;
    }

    /// Queues `event` without waiting: for synchronous callbacks (the dispatcher's sink).
    pub(crate) fn push(&self, event: AgentEvent) {
        self.queue
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push_back(event);
    }
}

impl AgentRun {
    /// Starts a turn: `make` gets the emitter and returns the turn's future. Nothing runs until the first poll.
    pub(crate) fn start<F>(
        turn_id: TurnId,
        stop: StopHandle,
        make: impl FnOnce(Emitter) -> F,
    ) -> Self
    where
        F: Future<Output = ()> + Send + 'static,
    {
        let queue = Arc::new(Mutex::new(VecDeque::new()));
        let task: Pin<Box<dyn Future<Output = ()> + Send>> = Box::pin(make(Emitter {
            queue: Arc::clone(&queue),
        }));
        Self {
            turn_id,
            queue,
            task: Some(task),
            stop,
        }
    }

    /// A run that delivers `events`, then ends.
    #[cfg(test)]
    pub(crate) fn from_events(turn_id: TurnId, events: Vec<AgentEvent>, stop: StopHandle) -> Self {
        Self {
            turn_id,
            queue: Arc::new(Mutex::new(events.into())),
            task: None,
            stop,
        }
    }

    /// A run whose only event is `Failed(error)`: an error before `TurnStarted` (D110).
    #[must_use]
    pub fn failed(turn_id: TurnId, error: AgentError) -> Self {
        Self {
            turn_id,
            queue: Arc::new(Mutex::new(VecDeque::from([AgentEvent::Failed(error)]))),
            task: None,
            stop: StopHandle::new(),
        }
    }

    fn pop(&self) -> Option<AgentEvent> {
        self.queue
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pop_front()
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

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<AgentEvent>> {
        loop {
            if let Some(event) = self.pop() {
                return Poll::Ready(Some(event));
            }
            let Some(task) = self.task.as_mut() else {
                return Poll::Ready(None);
            };
            match task.as_mut().poll(cx) {
                Poll::Ready(()) => self.task = None,
                Poll::Pending => {
                    let queued = !self
                        .queue
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .is_empty();
                    if !queued {
                        return Poll::Pending;
                    }
                }
            }
        }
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
            .field(
                "queued",
                &self
                    .queue
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .len(),
            )
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use futures_util::StreamExt;

    use super::*;
    use crate::outcome::StopReason;

    mod rows {
        use super::*;

        /// N01: the run-only seeds are never read from JSON, never written, and not part of equality.
        #[test]
        fn n01_turn_input_seeds_are_run_only() {
            let mut json = serde_json::to_value(TurnInput::text("hi")).unwrap();
            assert!(json.get("grants").is_none() && json.get("toolkits").is_none());
            json["grants"] = serde_json::json!([{"scope": "always"}]);
            json["toolkits"] = serde_json::json!([{"name": "fs"}]);
            let read: TurnInput = serde_json::from_value(json).unwrap();
            assert!(read.grants.is_empty());
            assert!(read.toolkits.is_empty());

            let seeded = TurnInput::text("hi")
                .with_toolkits(vec![LoadedToolkit::new(ToolkitName::new("fs").unwrap())]);
            assert_eq!(seeded.toolkits.len(), 1);
            assert_eq!(seeded, TurnInput::text("hi"));
            let written = serde_json::to_value(&seeded).unwrap();
            assert!(written.get("grants").is_none() && written.get("toolkits").is_none());
            assert_eq!(
                serde_json::to_value(TurnInput::text("hi")).unwrap(),
                written
            );
        }
    }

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

    fn warning(n: u32) -> AgentEvent {
        AgentEvent::Warning(crate::event::Warning::tool_calls_dropped(n))
    }

    #[tokio::test]
    async fn a_turn_that_emits_more_than_the_bound_is_delivered_in_order() {
        let stop = StopHandle::new();
        let run = AgentRun::start(TurnId::generate(), stop, |emitter| async move {
            for n in 0..200 {
                emitter.emit(warning(n)).await;
            }
            emitter.push(warning(200));
        });
        let events: Vec<AgentEvent> = run.collect().await;
        assert_eq!(events.len(), 201);
        assert!(
            events.iter().enumerate().all(|(n, e)| matches!(
                e,
                AgentEvent::Warning(crate::event::Warning::ToolCallsDropped { count, .. }) if *count as usize == n
            ))
        );
    }

    #[tokio::test]
    async fn the_turn_runs_only_while_the_consumer_polls_and_dies_with_the_run() {
        struct Flag(Arc<std::sync::atomic::AtomicBool>);
        impl Drop for Flag {
            fn drop(&mut self) {
                self.0.store(true, std::sync::atomic::Ordering::SeqCst);
            }
        }
        let started = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (s, d) = (Arc::clone(&started), Arc::clone(&dropped));
        let mut run = AgentRun::start(
            TurnId::generate(),
            StopHandle::new(),
            |emitter| async move {
                let _flag = Flag(d);
                s.store(true, std::sync::atomic::Ordering::SeqCst);
                emitter.emit(warning(1)).await;
                std::future::pending::<()>().await;
            },
        );
        assert!(
            !started.load(std::sync::atomic::Ordering::SeqCst),
            "lazy until polled"
        );
        assert!(run.next().await.is_some());
        assert!(started.load(std::sync::atomic::Ordering::SeqCst));
        drop(run);
        assert!(dropped.load(std::sync::atomic::Ordering::SeqCst));
    }

    #[tokio::test]
    async fn debug_shows_the_queue_length_and_no_content() {
        let run = AgentRun::from_events(
            TurnId::generate(),
            vec![warning(1), warning(2)],
            StopHandle::new(),
        );
        let shown = format!("{run:?}");
        assert!(shown.contains("queued: 2"), "{shown}");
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
