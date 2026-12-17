//! Layer 0, the step: one model call (TRD 5.3 step 3.5-3.6, D5, D25, D26, D27, D93, D108).
//!
//! `call_model` takes a finished request and returns what the model said, or why it could not. It acquires the
//! origin permit, starts the stream pump, relays what the pump buffered through the think splitter and the
//! whitespace hold, retries, and races every wait against the cancel token, the deadline and the checkpoint
//! timer. The turn (`run::turn`) decides what the reply means.

pub(crate) mod hold;
pub(crate) mod limit;
pub(crate) mod merge;
pub(crate) mod pump;
pub(crate) mod repair;
pub(crate) mod retry;
pub(crate) mod scrub;
pub(crate) mod think;

use crate::context::ContextOverflowStop;
use std::borrow::Cow;
use std::collections::VecDeque;
use std::future::{Future, poll_fn};
use std::panic::AssertUnwindSafe;
use std::sync::Arc;
use std::task::Poll;
use std::time::Duration;

use futures_util::FutureExt;
use llm_discovery::CancelToken;
use llm_discovery_client::{
    ChatEvent, ChatModel, ChatRequest, ChatResponse, ClientError, ContextOverflow, ErrorKind,
    FinishReason, ModelInfo, ToolCall, ToolOutput,
};
use tokio::time::{Instant, MissedTickBehavior};

use crate::config::{Priority, RetryPolicy, StreamBuffer, ThinkTags};
use crate::event::{AgentEvent, Phase, ResetReason, ToolProgress};
use crate::ids::BoxFuture;
use crate::outcome::ModelFailure;
use crate::policy::Decision;
use crate::pool::FallbackPolicy;
use crate::pool::health::moves_on;
use crate::pool::iface::{Outcome, SlotRef, SlotSource};
use crate::redact::{MASK, Redactor};
use crate::run::Emitter;
use crate::tool::{ToolError, ToolExchange, ToolResult};
use hold::WhitespaceHold;
use pump::{End, Entry, Item, Pump};
use scrub::Scrubs;
use think::{Piece, ThinkSplitter, split_whole};

/// Calls app code and awaits what it returns; `None` when it panicked, whether while building the future or
/// while polling it (D90). The payload is dropped, never logged.
pub(crate) async fn guarded<T, F: Future<Output = T>>(make: impl FnOnce() -> F) -> Option<T> {
    let future = std::panic::catch_unwind(AssertUnwindSafe(make)).ok()?;
    AssertUnwindSafe(future).catch_unwind().await.ok()
}

/// A hook asked the turn to stop while the model was streaming.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct HookStop {
    /// The hook's stable code.
    pub(crate) code: String,
    /// The hook's message.
    pub(crate) message: String,
}

/// Runs the `DuringStream` checkpoint of every hook.
pub(crate) trait StreamCheckpoint: Send + Sync {
    /// `Some` when a hook stopped the turn (or panicked).
    fn during_stream(&self) -> BoxFuture<'_, Option<HookStop>>;
}

/// Counts the final request again (D89).
pub(crate) trait Recheck: Send + Sync {
    /// `Some` when `request` is over the model's limit.
    fn over_limit<'a>(
        &'a self,
        request: &'a ChatRequest,
    ) -> BoxFuture<'a, Option<ContextOverflowStop>>;
}

/// Why a step was cut short.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Cut {
    /// The cancel token fired.
    Cancelled,
    /// The deadline passed.
    Deadline,
    /// The consumer did not read the buffer in time (D93).
    Stalled,
    /// A hook stopped the turn at a checkpoint.
    Hook(HookStop),
}

/// What the relay forwarded and gathered from one attempt.
#[derive(Debug, Default, Clone)]
pub(crate) struct Collected {
    /// The visible text so far.
    pub(crate) text: String,
    /// The reasoning so far.
    pub(crate) reasoning: String,
    /// Whether any event reached the consumer.
    pub(crate) forwarded: bool,
}

/// The result of one attempt at the stream.
enum AttemptEnd {
    /// The stream finished with a `Done`; the flag says whether any event was forwarded.
    Reply(Box<ChatResponse>, bool),
    /// The stream ended without a `Done`.
    NoDone(Collected),
    /// The stream failed.
    Failed(ClientError, Collected),
    /// The step was cut.
    Cut(Cut, Collected),
}

/// What a whole model call came to.
#[derive(Debug)]
pub(crate) enum ModelResult {
    /// The model replied.
    Reply {
        /// The reply as the model's last event gave it, with the text split from inline reasoning.
        response: ChatResponse,
        /// The visible text.
        text: String,
        /// The reasoning, from the server and from inline tags.
        reasoning: Option<String>,
        /// The attempts the call took.
        attempts: u32,
    },
    /// The model failed for good.
    Failed {
        /// The failure.
        failure: ModelFailure,
        /// What the consumer saw of the last attempt before it failed.
        collected: Collected,
        /// Whether the pool's fallback rules (D32) say the turn moves on to another slot. A reply that only broke
        /// the protocol counts as a transient server fault and moves on too.
        switch: bool,
        /// The attempts the call took, the first one included.
        attempts: u32,
    },
    /// The server said the request does not fit its window.
    Overflow {
        /// What the server said.
        overflow: ContextOverflow,
        /// The attempts the call took, the first one included.
        attempts: u32,
    },
    /// The re-count after the permit found the request over the limit; nothing was sent (D89).
    OverLimit(ContextOverflowStop),
    /// The step was cut short; `collected` holds the partial reply.
    Cut {
        /// Why.
        cut: Cut,
        /// What had been forwarded.
        collected: Collected,
        /// The attempts the call took.
        attempts: u32,
    },
    /// The pool refused a permit (closed).
    Refused(crate::error::AgentError),
}

/// Everything `call_model` needs from the turn.
pub(crate) struct CallEnv<'a> {
    /// The slot's client.
    pub(crate) model: &'a Arc<dyn ChatModel>,
    /// The slot's identity in the pool.
    pub(crate) slot: SlotRef,
    /// The pool's slot source.
    pub(crate) source: &'a Arc<dyn SlotSource>,
    /// The model's info, for the failure record.
    pub(crate) info: &'a ModelInfo,
    /// The turn's priority.
    pub(crate) priority: Priority,
    /// The step's index.
    pub(crate) index: u32,
    /// How many times the step has run again already (a re-fit, a switch), for the attempt in `StepReset`.
    pub(crate) redos: u32,
    /// The retry policy.
    pub(crate) retry: &'a RetryPolicy,
    /// The fallback policy, which decides whether a failed slot rests and the turn moves on (D32, D108).
    pub(crate) fallback: &'a FallbackPolicy,
    /// The pump's buffer limits.
    pub(crate) buffer: StreamBuffer,
    /// How long a full buffer may stay full.
    pub(crate) stall: Duration,
    /// The cancel token of the turn.
    pub(crate) cancel: &'a CancelToken,
    /// The turn's deadline.
    pub(crate) deadline: Option<Instant>,
    /// How often the `DuringStream` checkpoint runs; `None` when no hook is registered.
    pub(crate) checkpoint_every: Option<Duration>,
    /// The hooks' checkpoint.
    pub(crate) checkpoint: &'a dyn StreamCheckpoint,
    /// The re-count after the permit (D89).
    pub(crate) recheck: &'a dyn Recheck,
    /// The turn's event queue.
    pub(crate) emitter: &'a Emitter,
    /// The think-tag rule.
    pub(crate) tags: &'a ThinkTags,
    /// Whether the model reports reasoning (the orphan rule).
    pub(crate) reasoning_model: bool,
    /// The agent's redactor.
    pub(crate) redactor: &'a Redactor,
    /// Whether content is scrubbed too (D55).
    pub(crate) redact_content: bool,
}

impl CallEnv<'_> {
    async fn forward(&self, event: ChatEvent, got: &mut Collected) {
        got.forwarded = true;
        self.emitter.emit(AgentEvent::Model(event)).await;
    }

    async fn wait_cut(&self) -> Cut {
        tokio::select! {
            biased;
            () = self.cancel.cancelled() => Cut::Cancelled,
            () = until(self.deadline) => Cut::Deadline,
        }
    }
}

/// Sleeps until `at`, or forever.
pub(crate) async fn until(at: Option<Instant>) {
    match at {
        Some(at) => tokio::time::sleep_until(at).await,
        None => std::future::pending().await,
    }
}

async fn tick(timer: &mut Option<tokio::time::Interval>) {
    match timer {
        Some(timer) => {
            timer.tick().await;
        }
        None => std::future::pending().await,
    }
}

/// Scrubs a JSON value (D55): string leaves, object keys, and a number whose text a secret matches (it becomes
/// the mask string, since a masked number is not a number).
pub(crate) fn scrub_value(redactor: &Redactor, value: &serde_json::Value) -> serde_json::Value {
    match value {
        serde_json::Value::String(text) => {
            serde_json::Value::String(redactor.scrub(text).into_owned())
        }
        serde_json::Value::Number(number) => match redactor.scrub(&number.to_string()) {
            Cow::Borrowed(_) => value.clone(),
            Cow::Owned(_) => serde_json::Value::String(MASK.to_owned()),
        },
        serde_json::Value::Array(items) => {
            serde_json::Value::Array(items.iter().map(|v| scrub_value(redactor, v)).collect())
        }
        serde_json::Value::Object(map) => serde_json::Value::Object(
            map.iter()
                .map(|(k, v)| (redactor.scrub(k).into_owned(), scrub_value(redactor, v)))
                .collect(),
        ),
        other => other.clone(),
    }
}

/// A call with its id, name and argument leaves scrubbed (D55).
pub(crate) fn scrub_call(redactor: &Redactor, call: &ToolCall) -> ToolCall {
    ToolCall::new(
        redactor.scrub(&call.id).into_owned(),
        redactor.scrub(&call.name).into_owned(),
        scrub_value(redactor, &call.arguments),
    )
}

/// An exchange with the call arguments, a rewritten decision and the result text scrubbed (D55).
pub(crate) fn scrub_exchange(redactor: &Redactor, exchange: &ToolExchange) -> ToolExchange {
    let mut out = exchange.clone();
    out.call = scrub_call(redactor, &exchange.call);
    if let Decision::Rewritten { arguments, .. } = &exchange.decision {
        out.decision = Decision::rewritten(scrub_value(redactor, arguments));
    }
    match &mut out.result {
        ToolResult::Output { output, .. } => match output {
            ToolOutput::Text { text, .. } => *text = redactor.scrub(text).into_owned(),
            ToolOutput::Json { value, .. } => *value = scrub_value(redactor, value),
            _ => {}
        },
        ToolResult::Error { error, .. } => match error {
            ToolError::Failed { message, .. } => *message = redactor.scrub(message).into_owned(),
            ToolError::InvalidArguments { reason, .. } => {
                *reason = redactor.scrub(reason).into_owned();
            }
            _ => {}
        },
    }
    out
}

/// A tool's progress with its text scrubbed: a note, and the events of a sub-agent (D55).
fn scrub_progress(redactor: &Redactor, update: ToolProgress) -> ToolProgress {
    match update {
        ToolProgress::Note { text, .. } => ToolProgress::Note {
            text: redactor.scrub(&text).into_owned(),
        },
        ToolProgress::SubAgent { depth, event, .. } => ToolProgress::SubAgent {
            depth,
            event: Box::new(scrub_event(redactor, *event)),
        },
    }
}

/// A dispatcher event with its tool content scrubbed (D55).
pub(crate) fn scrub_event(redactor: &Redactor, event: AgentEvent) -> AgentEvent {
    match event {
        AgentEvent::ToolStarted { call, .. } => AgentEvent::ToolStarted {
            call: scrub_call(redactor, &call),
        },
        AgentEvent::ToolFinished(exchange) => {
            AgentEvent::ToolFinished(scrub_exchange(redactor, &exchange))
        }
        AgentEvent::ToolUpdate { call_id, update } => AgentEvent::ToolUpdate {
            call_id,
            update: scrub_progress(redactor, update),
        },
        other => other,
    }
}

/// Sends a non-empty delta.
async fn send(env: &CallEnv<'_>, got: &mut Collected, event: ChatEvent) {
    env.forward(event, got).await;
}

async fn forward_pieces(
    env: &CallEnv<'_>,
    got: &mut Collected,
    hold: &mut WhitespaceHold,
    scrubs: &mut Scrubs,
    pieces: Vec<Piece>,
) {
    for piece in pieces {
        match piece {
            Piece::Text(text) => {
                if let Some(shown) = hold.feed(text) {
                    got.text.push_str(&shown);
                    let safe = scrubs.text(env.redactor, &shown);
                    if !safe.is_empty() {
                        send(env, got, ChatEvent::TextDelta(safe)).await;
                    }
                }
            }
            Piece::Reasoning(text) => {
                got.reasoning.push_str(&text);
                let safe = scrubs.reasoning(env.redactor, &text);
                if !safe.is_empty() {
                    send(env, got, ChatEvent::ReasoningDelta(safe)).await;
                }
            }
        }
    }
}

/// Sends what the scrubbers still hold. `complete` is false when the stream failed or was cut: a held tail that
/// is the start of a registered secret is then dropped instead of shown.
async fn flush_scrubs(env: &CallEnv<'_>, got: &mut Collected, scrubs: &mut Scrubs, complete: bool) {
    if !scrubs.enabled() {
        return;
    }
    let text = scrubs.finish_text(env.redactor, complete);
    if !text.is_empty() {
        send(env, got, ChatEvent::TextDelta(text)).await;
    }
    let reasoning = scrubs.finish_reasoning(env.redactor, complete);
    if !reasoning.is_empty() {
        send(env, got, ChatEvent::ReasoningDelta(reasoning)).await;
    }
    let calls: Vec<(usize, String)> = if complete {
        scrubs
            .open_calls()
            .into_iter()
            .map(|index| (index, scrubs.finish_call(env.redactor, index)))
            .collect()
    } else {
        scrubs.abandon_calls(env.redactor)
    };
    for (index, rest) in calls {
        if !rest.is_empty() {
            send(env, got, ChatEvent::tool_call_delta(index, rest)).await;
        }
    }
}

/// Relays one pump until it ends or the step is cut; what the scrubbers hold is sent first.
async fn relay(env: &CallEnv<'_>, pump: &Pump) -> AttemptEnd {
    let mut got = Collected::default();
    let mut scrubs = Scrubs::new(env.redact_content);
    let end = relay_events(env, pump, &mut got, &mut scrubs).await;
    let complete = matches!(end, AttemptEnd::Reply(..) | AttemptEnd::NoDone(_));
    flush_scrubs(env, &mut got, &mut scrubs, complete).await;
    if !complete && env.redact_content {
        // what a failed or cut stream leaves behind is kept as a partial step: the tail that could still have
        // become a secret is dropped from it too, as it was from the events
        let keep = env.redactor.hold_from(&got.text);
        got.text.truncate(keep);
        let keep = env.redactor.hold_from(&got.reasoning);
        got.reasoning.truncate(keep);
    }
    match end {
        AttemptEnd::Cut(cut, _) => AttemptEnd::Cut(cut, got),
        AttemptEnd::Failed(error, _) => AttemptEnd::Failed(error, got),
        AttemptEnd::Reply(response, _) => AttemptEnd::Reply(response, got.forwarded),
        AttemptEnd::NoDone(_) => AttemptEnd::NoDone(got),
    }
}

async fn relay_events(
    env: &CallEnv<'_>,
    pump: &Pump,
    got: &mut Collected,
    scrubs: &mut Scrubs,
) -> AttemptEnd {
    let mut splitter = ThinkSplitter::new(env.tags, env.reasoning_model);
    let mut hold = WhitespaceHold::new();
    let mut done: Option<Box<ChatResponse>> = None;
    let mut started: VecDeque<usize> = VecDeque::new();
    let mut timer = env.checkpoint_every.map(|every| {
        let every = every.max(Duration::from_millis(1));
        let mut timer = tokio::time::interval_at(Instant::now() + every, every);
        timer.set_missed_tick_behavior(MissedTickBehavior::Delay);
        timer
    });
    loop {
        let item = tokio::select! {
            biased;
            () = env.cancel.cancelled() => return AttemptEnd::Cut(Cut::Cancelled, Collected::default()),
            () = until(env.deadline) => return AttemptEnd::Cut(Cut::Deadline, Collected::default()),
            () = tick(&mut timer) => {
                // the hook is raced against cancel and the deadline too (D28)
                let stop = tokio::select! {
                    biased;
                    cut = env.wait_cut() => return AttemptEnd::Cut(cut, Collected::default()),
                    stop = env.checkpoint.during_stream() => stop,
                };
                if let Some(stop) = stop {
                    return AttemptEnd::Cut(Cut::Hook(stop), Collected::default());
                }
                continue;
            }
            item = pump.next() => item,
        };
        match item {
            Item::Entry(Entry::Text(text)) => {
                let pieces = splitter.feed(&text);
                forward_pieces(env, got, &mut hold, scrubs, pieces).await;
            }
            Item::Entry(Entry::Reasoning(text)) => {
                // the server reports reasoning itself: the orphan rule is off, and text it held is released
                let mut pieces = splitter.server_reasoning_seen();
                pieces.push(Piece::Reasoning(text));
                forward_pieces(env, got, &mut hold, scrubs, pieces).await;
            }
            Item::Entry(Entry::ToolStart { index, name }) => {
                started.push_back(index);
                let name = if env.redact_content {
                    env.redactor.scrub(&name).into_owned()
                } else {
                    name
                };
                env.forward(ChatEvent::tool_call_start(index, name), got)
                    .await;
            }
            Item::Entry(Entry::ToolDelta { index, arguments }) => {
                let safe = scrubs.arguments(env.redactor, index, &arguments);
                if !safe.is_empty() {
                    send(env, got, ChatEvent::tool_call_delta(index, safe)).await;
                }
            }
            Item::Entry(Entry::ToolEnd(call)) => {
                if scrubs.enabled()
                    && let Some(index) = started.pop_front()
                {
                    // only the call that ends releases its held tail; the others are still streaming
                    let rest = scrubs.finish_call(env.redactor, index);
                    if !rest.is_empty() {
                        send(env, got, ChatEvent::tool_call_delta(index, rest)).await;
                    }
                }
                let shown = if env.redact_content {
                    scrub_call(env.redactor, &call)
                } else {
                    call
                };
                env.forward(ChatEvent::ToolCallEnd(shown), got).await;
            }
            Item::Entry(Entry::Done(response)) => done = Some(Box::new(response)),
            Item::End(End::Finished) => {
                let rest = splitter.finish();
                forward_pieces(env, got, &mut hold, scrubs, rest).await;
                hold.finish();
                return match done {
                    Some(response) => AttemptEnd::Reply(response, false),
                    None => AttemptEnd::NoDone(Collected::default()),
                };
            }
            Item::End(End::Failed(error)) => {
                return AttemptEnd::Failed(error, Collected::default());
            }
            Item::End(End::Stalled) => return AttemptEnd::Cut(Cut::Stalled, Collected::default()),
        }
    }
}

/// The failure record of a client error: the client's own scrubbed text, with the agent's redactions applied.
pub(crate) fn failure_of(
    error: &ClientError,
    info: &ModelInfo,
    redactor: &Redactor,
) -> ModelFailure {
    let mut failure = ModelFailure::new(
        error.kind(),
        error.is_transient(),
        redactor.scrub(&error.to_string()).into_owned(),
        info.clone(),
    );
    if let Some(status) = error.status() {
        failure = failure.with_status(status);
    }
    if let Some(after) = error.retry_after() {
        failure = failure.with_retry_after_ms(u64::try_from(after.as_millis()).unwrap_or(u64::MAX));
    }
    failure
}

fn protocol_failure(info: &ModelInfo) -> ModelFailure {
    ModelFailure::new(
        ErrorKind::Protocol,
        false,
        "the model's reply broke the protocol: it said it called tools but sent none; try again or use another model",
        info.clone(),
    )
}

fn no_done_failure(info: &ModelInfo) -> ModelFailure {
    ModelFailure::new(
        ErrorKind::Protocol,
        false,
        "the model's stream ended without a final event; try again or use another model",
        info.clone(),
    )
}

/// `finish_reason = tool_calls` with no calls and no text is a protocol fault (D26).
fn is_protocol_fault(response: &ChatResponse) -> bool {
    response.finish_reason == FinishReason::ToolCalls
        && response.message.tool_calls.is_empty()
        && response.message.text.trim().is_empty()
}

/// Waits for the origin permit, announcing `WaitingForSlot` when it is not free at once.
async fn acquire(
    env: &CallEnv<'_>,
) -> Result<crate::pool::iface::Permit, Result<Cut, crate::error::AgentError>> {
    let mut future = env.source.acquire(env.slot, env.priority);
    let first = poll_fn(|cx| Poll::Ready(future.as_mut().poll(cx))).await;
    let result = match first {
        Poll::Ready(result) => result,
        Poll::Pending => {
            env.emitter
                .emit(AgentEvent::Status(Phase::WaitingForSlot))
                .await;
            tokio::select! {
                biased;
                cut = env.wait_cut() => return Err(Ok(cut)),
                result = &mut future => result,
            }
        }
    };
    result.map_err(Err)
}

/// Sleeps `delay`, or returns the cut that ended the wait first.
async fn backoff_wait(env: &CallEnv<'_>, delay: Duration) -> Option<Cut> {
    tokio::select! {
        biased;
        cut = env.wait_cut() => Some(cut),
        () = tokio::time::sleep(delay) => None,
    }
}

/// One model call: the permit, the pump, the relay and the retries (D27, D108). No permit is held while it
/// waits to retry.
pub(crate) async fn call_model(env: &CallEnv<'_>, request: &ChatRequest) -> ModelResult {
    let max_attempts = env.retry.max_attempts.get();
    let mut attempt = 0_u32;
    loop {
        attempt += 1;
        let permit = match acquire(env).await {
            Ok(permit) => permit,
            Err(Ok(cut)) => {
                return ModelResult::Cut {
                    cut,
                    collected: Collected::default(),
                    attempts: attempt,
                };
            }
            Err(Err(error)) => return ModelResult::Refused(error),
        };
        // the re-count is app code (a counter), so it is raced against cancel and the deadline (D28)
        let over = tokio::select! {
            biased;
            cut = env.wait_cut() => {
                drop(permit);
                return cut_result(cut, attempt);
            }
            over = env.recheck.over_limit(request) => over,
        };
        if let Some(over) = over {
            drop(permit);
            return ModelResult::OverLimit(over);
        }
        let stream = env.model.stream(request.clone());
        let pump = Pump::spawn(stream, permit, env.buffer, env.stall);
        let end = relay(env, &pump).await;
        drop(pump);
        match end {
            AttemptEnd::Reply(response, _) if !is_protocol_fault(&response) => {
                env.source.report(env.slot, Outcome::Success);
                let (text, inline) =
                    split_whole(&response.message.text, env.tags, env.reasoning_model);
                let reasoning = join_reasoning(response.message.reasoning.as_deref(), inline);
                return ModelResult::Reply {
                    response: *response,
                    text,
                    reasoning,
                    attempts: attempt,
                };
            }
            AttemptEnd::Reply(_, forwarded) => {
                let got = Collected {
                    forwarded,
                    ..Collected::default()
                };
                if let Some(result) = redo_or_fail(env, attempt, max_attempts, false, got).await {
                    return result;
                }
            }
            AttemptEnd::NoDone(got) => {
                if let Some(result) = redo_or_fail(env, attempt, max_attempts, true, got).await {
                    return result;
                }
            }
            AttemptEnd::Failed(error, got) => {
                if let Some(overflow) = error.context_overflow() {
                    env.source.report(env.slot, Outcome::Failure);
                    return ModelResult::Overflow {
                        overflow,
                        attempts: attempt,
                    };
                }
                let may_retry = retry::is_retryable(&error)
                    && attempt < max_attempts
                    && (!got.forwarded || env.retry.retry_mid_stream);
                if !may_retry {
                    let moves = moves_on(env.fallback, error.kind(), false);
                    let outcome = if moves && is_origin_failure(error.kind(), got.forwarded) {
                        Outcome::OriginExhausted {
                            cooldown: env.fallback.cooldown,
                        }
                    } else if moves {
                        Outcome::Exhausted {
                            cooldown: env.fallback.cooldown,
                        }
                    } else if error.kind() == ErrorKind::Auth {
                        Outcome::AuthFailure
                    } else {
                        Outcome::Failure
                    };
                    env.source.report(env.slot, outcome);
                    return ModelResult::Failed {
                        failure: failure_of(&error, env.info, env.redactor),
                        collected: got,
                        switch: moves,
                        attempts: attempt,
                    };
                }
                let delay = retry::backoff(env.retry, attempt, Some(&error));
                env.emitter
                    .emit(AgentEvent::Retrying {
                        attempt: attempt + 1,
                        delay,
                        kind: error.kind(),
                        failure: failure_of(&error, env.info, env.redactor),
                    })
                    .await;
                if let Some(cut) = backoff_wait(env, delay).await {
                    return cut_result(cut, attempt);
                }
                // every run again says so, whether or not anything was shown
                env.emitter
                    .emit(AgentEvent::StepReset {
                        index: env.index,
                        attempt: env.redos + attempt + 1,
                        reason: ResetReason::Retry,
                    })
                    .await;
            }
            AttemptEnd::Cut(cut, collected) => {
                return ModelResult::Cut {
                    cut,
                    collected,
                    attempts: attempt,
                };
            }
        }
    }
}

/// Whether a failure is the origin's and not the model's: the connection or the TLS handshake failed, or a
/// timeout came before anything was received. Every model at that origin would fail the same way, so the turn
/// does not try them and the pool rests them all.
pub(crate) fn is_origin_failure(kind: ErrorKind, forwarded: bool) -> bool {
    match kind {
        ErrorKind::Connect | ErrorKind::Tls => true,
        ErrorKind::Timeout => !forwarded,
        _ => false,
    }
}

/// A reply that broke the protocol (no final event, or a tool-call finish with no calls): another attempt, or
/// the failure. `Some` is the result of the whole call; `None` means the next attempt may start.
async fn redo_or_fail(
    env: &CallEnv<'_>,
    attempt: u32,
    max_attempts: u32,
    no_done: bool,
    got: Collected,
) -> Option<ModelResult> {
    if attempt >= max_attempts.min(2) {
        let failure = if no_done {
            no_done_failure(env.info)
        } else {
            protocol_failure(env.info)
        };
        // a malformed reply is a transient server fault: the slot rests and the turn moves on (D32)
        let moves = moves_on(env.fallback, failure.kind, false);
        env.source.report(
            env.slot,
            if moves {
                Outcome::Exhausted {
                    cooldown: env.fallback.cooldown,
                }
            } else {
                Outcome::Failure
            },
        );
        return Some(ModelResult::Failed {
            failure,
            collected: got,
            switch: moves,
            attempts: attempt,
        });
    }
    let delay = retry::backoff(env.retry, attempt, None);
    if let Some(cut) = backoff_wait(env, delay).await {
        return Some(cut_result(cut, attempt));
    }
    // what the consumer saw of the failed attempt is void (D27), and the step runs again
    env.emitter
        .emit(AgentEvent::StepReset {
            index: env.index,
            attempt: env.redos + attempt + 1,
            reason: ResetReason::Retry,
        })
        .await;
    None
}

fn cut_result(cut: Cut, attempts: u32) -> ModelResult {
    ModelResult::Cut {
        cut,
        collected: Collected::default(),
        attempts,
    }
}

fn join_reasoning(server: Option<&str>, inline: Option<String>) -> Option<String> {
    match (server.filter(|s| !s.is_empty()), inline) {
        (Some(server), Some(inline)) => Some(format!("{server}{inline}")),
        (Some(server), None) => Some(server.to_owned()),
        (None, inline) => inline,
    }
}

#[cfg(test)]
mod tests;
