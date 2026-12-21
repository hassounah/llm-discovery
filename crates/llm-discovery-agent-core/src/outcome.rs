//! Outcomes and stop reasons (TRD 4.6). A stop is not a failure (D101): `Finished` with a stop other than
//! `Completed` is an expected result; `Failed` is the library's own failure.

use std::fmt;

use llm_discovery_client::{AiMessage, ErrorKind, FinishReason, ModelInfo, Usage};
use serde::{Deserialize, Serialize};

use crate::context::{FitReport, WindowSource};
use crate::error::echo;
use crate::ids::{Seq, TurnId};
use crate::skill::SkillName;
use crate::tool::ToolExchange;
use crate::toolkit::LoadedToolkit;

/// Which model-facing seam panicked (D90).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Seam {
    /// A `PromptSource`.
    PromptSource,
    /// A `ContextManager`.
    ContextManager,
    /// A seam this version does not know, read from a record a newer version wrote.
    #[serde(other)]
    Unknown,
}

impl fmt::Display for Seam {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::PromptSource => "prompt source",
            Self::ContextManager => "context manager",
            Self::Unknown => "seam",
        })
    }
}

/// Why a turn was cancelled.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum CancelReason {
    /// The caller cancelled.
    User,
    /// A turn timeout.
    Timeout,
    /// The supervisor's watchdog aborted the turn.
    Watchdog,
    /// The process is shutting down.
    Shutdown,
    /// The caller's authorization was revoked.
    Revoked,
    /// The turn was found open at admission (D84).
    Interrupted,
    /// The consumer stopped reading events (D93).
    ConsumerStalled,
    /// An app-defined reason, with a stable `code`.
    #[non_exhaustive]
    Other {
        /// A stable code the app picks.
        code: String,
        /// A human-readable reason.
        reason: String,
    },
    /// A reason this version does not know, read from a record a newer version wrote.
    #[serde(other)]
    Unknown,
}

impl CancelReason {
    /// An app-defined reason.
    #[must_use]
    pub fn other(code: impl Into<String>, reason: impl Into<String>) -> Self {
        Self::Other {
            code: code.into(),
            reason: reason.into(),
        }
    }
}

impl fmt::Display for CancelReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::User => f.write_str("by the caller"),
            Self::Timeout => f.write_str("the turn timed out"),
            Self::Watchdog => f.write_str("the watchdog aborted the turn"),
            Self::Shutdown => f.write_str("shutting down"),
            Self::Revoked => f.write_str("authorization was revoked"),
            Self::Interrupted => f.write_str("the turn was found open and was closed"),
            Self::ConsumerStalled => f.write_str("the consumer stopped reading events"),
            Self::Other { code, reason } => write!(f, "{} ({})", echo(reason), echo(code)),
            Self::Unknown => {
                f.write_str("the turn was cancelled for a reason this version does not know")
            }
        }
    }
}

/// Which budget ran out.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BudgetKind {
    /// `max_model_calls`.
    ModelCalls,
    /// `max_input_tokens`.
    InputTokens,
    /// `max_output_tokens`.
    OutputTokens,
    /// `max_tool_calls`.
    ToolCalls,
    /// `deadline`.
    Deadline,
    /// A budget this version does not know, read from a record a newer version wrote.
    #[serde(other)]
    Unknown,
}

impl BudgetKind {
    /// The `Budget` field this limit is, for the text that tells the reader what to raise.
    fn field(self) -> &'static str {
        match self {
            Self::ModelCalls => "max_model_calls",
            Self::InputTokens => "max_input_tokens",
            Self::OutputTokens => "max_output_tokens",
            Self::ToolCalls => "max_tool_calls",
            Self::Deadline => "deadline",
            Self::Unknown => "",
        }
    }
}

impl fmt::Display for BudgetKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Unknown => "unknown",
            Self::ModelCalls => "model-call",
            Self::InputTokens => "input-token",
            Self::OutputTokens => "output-token",
            Self::ToolCalls => "tool-call",
            Self::Deadline => "deadline",
        })
    }
}

/// Why a new input was refused before any model call.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum InputRejection {
    /// The message is over the record cap (D48).
    #[non_exhaustive]
    TooLarge {
        /// The message size.
        bytes: u64,
        /// The limit.
        limit: u64,
    },
    /// The idempotency key was already used.
    #[non_exhaustive]
    Duplicate {
        /// The record that holds the earlier input.
        seq: Seq,
    },
    /// A retry named a record that does not exist.
    #[non_exhaustive]
    NoSuchRecord {
        /// The missing record.
        seq: Seq,
    },
    /// A rejection this version does not know, read from a record a newer version wrote.
    #[serde(other)]
    Unknown,
}

impl fmt::Display for InputRejection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooLarge { bytes, limit } => {
                write!(
                    f,
                    "the message is {bytes} bytes; the limit is {limit}. Send a shorter message"
                )
            }
            Self::Duplicate { seq } => {
                write!(
                    f,
                    "this idempotency key was already used by record {}",
                    seq.0
                )
            }
            Self::NoSuchRecord { seq } => write!(f, "there is no record {} to retry", seq.0),
            Self::Unknown => {
                f.write_str("the input was refused for a reason this version does not know")
            }
        }
    }
}

/// The last model failure of a turn, as recorded data.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, thiserror::Error)]
#[error("{message}")]
pub struct ModelFailure {
    /// The client's error class.
    pub kind: ErrorKind,
    /// The HTTP status, when there was one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<u16>,
    /// Whether trying again could help.
    pub transient: bool,
    /// The server's `Retry-After`, in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retry_after_ms: Option<u64>,
    /// The client's already-scrubbed message, with the agent's redactions applied (D55).
    pub message: String,
    /// The model that failed.
    pub model: ModelInfo,
}

impl ModelFailure {
    /// A failure of `model`.
    #[must_use]
    pub fn new(
        kind: ErrorKind,
        transient: bool,
        message: impl Into<String>,
        model: ModelInfo,
    ) -> Self {
        Self {
            kind,
            status: None,
            transient,
            retry_after_ms: None,
            message: message.into(),
            model,
        }
    }

    /// Sets the HTTP status.
    #[must_use]
    pub fn with_status(mut self, status: u16) -> Self {
        self.status = Some(status);
        self
    }

    /// Sets the server's `Retry-After`, in milliseconds.
    #[must_use]
    pub fn with_retry_after_ms(mut self, ms: u64) -> Self {
        self.retry_after_ms = Some(ms);
        self
    }
}

/// Why a turn ended. `Display` gives one actionable line per variant (D101); it is also the default text of the
/// synthetic reply after a stop (D29).
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::StopReason;
///
/// assert!(StopReason::Completed.is_completed());
/// let limit: StopReason = serde_json::from_str(r#"{"type":"step_limit","steps":20}"#).unwrap();
/// assert!(!limit.is_completed());
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum StopReason {
    /// The model answered.
    Completed,
    /// The steps ran out; the forced final step answered.
    #[non_exhaustive]
    StepLimit {
        /// The steps taken.
        steps: u32,
    },
    /// A budget ran out.
    #[non_exhaustive]
    Budget {
        /// Which budget.
        kind: BudgetKind,
    },
    /// The turn was cancelled.
    #[non_exhaustive]
    Cancelled {
        /// Why.
        reason: CancelReason,
    },
    /// The conversation does not fit the model's window.
    #[non_exhaustive]
    ContextOverflow {
        /// The estimated tokens.
        tokens: u64,
        /// The limit.
        limit: u64,
        /// Whether the estimate was exact.
        exact: bool,
        /// Where the window came from; `None` without the `context` feature.
        #[serde(default)]
        window_source: Option<WindowSource>,
    },
    /// The model failed.
    #[non_exhaustive]
    ModelFailed {
        /// The failure.
        failure: ModelFailure,
    },
    /// The input was refused.
    #[non_exhaustive]
    InputRejected {
        /// Why.
        reason: InputRejection,
    },
    /// A hook stopped the turn.
    #[non_exhaustive]
    Hook {
        /// The hook's stable code.
        code: String,
        /// The hook's message.
        message: String,
    },
    /// The model's reply was over the record cap (D85).
    #[non_exhaustive]
    ReplyTooLarge {
        /// The reply size.
        bytes: u64,
        /// The limit.
        limit: u64,
    },
    /// A seam panicked (D90).
    #[non_exhaustive]
    SeamPanicked {
        /// Which seam.
        seam: Seam,
    },
    /// A reason this version does not know, read from a record a newer version wrote. Never produced by this
    /// version; a stored `TurnEnd` with it still closes its turn.
    #[serde(other)]
    Unknown,
}

impl StopReason {
    /// Whether the turn completed normally.
    #[must_use]
    pub fn is_completed(&self) -> bool {
        matches!(self, Self::Completed)
    }

    /// The kind of the stop, with none of its text, for the log (D105).
    pub(crate) fn code(&self) -> StopCode {
        match self {
            Self::Completed => StopCode::Completed,
            Self::StepLimit { .. } => StopCode::StepLimit,
            Self::Budget { .. } => StopCode::Budget,
            Self::Cancelled { .. } => StopCode::Cancelled,
            Self::ContextOverflow { .. } => StopCode::ContextOverflow,
            Self::ModelFailed { .. } => StopCode::ModelFailed,
            Self::InputRejected { .. } => StopCode::InputRejected,
            Self::Hook { .. } => StopCode::Hook,
            Self::ReplyTooLarge { .. } => StopCode::ReplyTooLarge,
            Self::SeamPanicked { .. } => StopCode::SeamPanicked,
            _ => StopCode::Other,
        }
    }
}

/// The kind of a [`StopReason`], with no free text: what `obs.rs` may log of a stop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StopCode {
    Completed,
    StepLimit,
    Budget,
    Cancelled,
    ContextOverflow,
    ModelFailed,
    InputRejected,
    Hook,
    ReplyTooLarge,
    SeamPanicked,
    Other,
}

impl StopCode {
    /// The fixed word for the log.
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Completed => "completed",
            Self::StepLimit => "step_limit",
            Self::Budget => "budget",
            Self::Cancelled => "cancelled",
            Self::ContextOverflow => "context_overflow",
            Self::ModelFailed => "model_failed",
            Self::InputRejected => "input_rejected",
            Self::Hook => "hook",
            Self::ReplyTooLarge => "reply_too_large",
            Self::SeamPanicked => "seam_panicked",
            Self::Other => "other",
        }
    }
}

/// A fixed lowercase word for a client error class, for the text of a stop (the client's `ErrorKind` has no
/// `Display`, and the published client cannot be changed from here).
fn kind_word(kind: ErrorKind) -> &'static str {
    match kind {
        ErrorKind::Config => "config",
        ErrorKind::Auth => "auth",
        ErrorKind::Connect => "connect",
        ErrorKind::Tls => "tls",
        ErrorKind::Timeout => "timeout",
        ErrorKind::Server => "server",
        ErrorKind::Protocol => "protocol",
        ErrorKind::Unsupported => "unsupported",
        ErrorKind::Limit => "limit",
        ErrorKind::Output => "output",
        _ => "other",
    }
}

impl fmt::Display for StopReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Completed => f.write_str("the turn completed"),
            Self::StepLimit { steps } => write!(
                f,
                "the step limit was reached after {steps} steps; raise Budget::max_steps or ask for a narrower task"
            ),
            Self::Budget {
                kind: BudgetKind::Unknown,
            } => f.write_str(
                "a budget this version does not know ran out; upgrade the library to read which",
            ),
            Self::Budget { kind } => {
                write!(
                    f,
                    "the {kind} budget ran out; raise Budget::{} or split the task",
                    kind.field()
                )
            }
            Self::Cancelled { reason } => write!(f, "the turn was cancelled: {reason}"),
            Self::ContextOverflow {
                tokens,
                limit,
                exact,
                window_source,
            } => {
                let about = if *exact { "" } else { "about " };
                write!(
                    f,
                    "the conversation needs {about}{tokens} tokens but the limit is {limit}"
                )?;
                if matches!(window_source, Some(WindowSource::Assumed)) {
                    f.write_str(
                        "; the window was assumed, so set the server's real window with SlotOptions::with_window",
                    )
                } else {
                    f.write_str("; shorten the input or start a new session")
                }
            }
            Self::ModelFailed { failure } => {
                write!(
                    f,
                    "the model call failed ({}): {}",
                    kind_word(failure.kind),
                    echo(&failure.message)
                )
            }
            Self::InputRejected { reason } => write!(f, "the input was refused: {reason}"),
            Self::Hook { code, message } => {
                write!(
                    f,
                    "a hook stopped the turn ({}): {}",
                    echo(code),
                    echo(message)
                )
            }
            Self::ReplyTooLarge { bytes, limit } => write!(
                f,
                "the reply was {bytes} bytes, over the {limit}-byte record limit, and was cut; ask for a shorter reply"
            ),
            Self::SeamPanicked { seam } => {
                write!(
                    f,
                    "the {seam} panicked, so the turn was stopped; fix the panic in your code"
                )
            }
            Self::Unknown => f.write_str(
                "the turn ended for a reason this version does not know; upgrade the library to read it",
            ),
        }
    }
}

/// One model call with its tools.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Step {
    /// The step number, from 0.
    pub index: u32,
    /// The model that answered.
    pub model: ModelInfo,
    /// The reply.
    pub message: AiMessage,
    /// Why the reply ended.
    pub finish_reason: FinishReason,
    /// The reported usage.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
    /// The tool calls and their results.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<ToolExchange>,
    /// The model attempts this step took.
    pub attempts: u32,
    /// Whether the step was cut short (cancel, deadline, stall or a hook) and holds only the partial reply that
    /// was shown. `finish_reason` carries no meaning then.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub interrupted: bool,
}

impl Step {
    /// A step with no tools and one attempt.
    #[must_use]
    pub fn new(
        index: u32,
        model: ModelInfo,
        message: AiMessage,
        finish_reason: FinishReason,
    ) -> Self {
        Self {
            index,
            model,
            message,
            finish_reason,
            usage: None,
            tools: Vec::new(),
            attempts: 1,
            interrupted: false,
        }
    }

    /// Marks the step as cut short.
    #[must_use]
    pub fn with_interrupted(mut self) -> Self {
        self.interrupted = true;
        self
    }

    /// Sets the usage.
    #[must_use]
    pub fn with_usage(mut self, usage: Usage) -> Self {
        self.usage = Some(usage);
        self
    }

    /// Sets the tool exchanges.
    #[must_use]
    pub fn with_tools(mut self, tools: Vec<ToolExchange>) -> Self {
        self.tools = tools;
        self
    }

    /// Sets the attempts.
    #[must_use]
    pub fn with_attempts(mut self, attempts: u32) -> Self {
        self.attempts = attempts;
        self
    }
}

/// Token and call totals of a turn, a sub-agent, or a session generation (D28).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct UsageTotals {
    /// Input tokens.
    pub input_tokens: u64,
    /// Output tokens.
    pub output_tokens: u64,
    /// Reasoning tokens.
    pub reasoning_tokens: u64,
    /// Estimates used where the server reported none (D28).
    #[serde(default)]
    pub estimated_input_tokens: u64,
    /// Model calls.
    pub model_calls: u32,
    /// Tool calls.
    pub tool_calls: u32,
    /// False when any call reported no usage.
    pub complete: bool,
}

impl UsageTotals {
    /// Empty totals, `complete` until a call reports no usage.
    #[must_use]
    pub fn new() -> Self {
        Self {
            complete: true,
            ..Self::default()
        }
    }

    /// Adds `other` into `self`.
    pub fn add(&mut self, other: &UsageTotals) {
        self.input_tokens = self.input_tokens.saturating_add(other.input_tokens);
        self.output_tokens = self.output_tokens.saturating_add(other.output_tokens);
        self.reasoning_tokens = self.reasoning_tokens.saturating_add(other.reasoning_tokens);
        self.estimated_input_tokens = self
            .estimated_input_tokens
            .saturating_add(other.estimated_input_tokens);
        self.model_calls = self.model_calls.saturating_add(other.model_calls);
        self.tool_calls = self.tool_calls.saturating_add(other.tool_calls);
        self.complete &= other.complete;
    }

    /// Adds one model call: its reported usage, or `None` when the server sent none (the totals become
    /// incomplete).
    pub fn add_usage(&mut self, usage: Option<&Usage>) {
        self.model_calls = self.model_calls.saturating_add(1);
        match usage {
            Some(u) => {
                self.input_tokens = self
                    .input_tokens
                    .saturating_add(u.input_tokens.unwrap_or(0));
                self.output_tokens = self
                    .output_tokens
                    .saturating_add(u.output_tokens.unwrap_or(0));
                self.reasoning_tokens = self
                    .reasoning_tokens
                    .saturating_add(u.reasoning_tokens.unwrap_or(0));
                if u.input_tokens.is_none() || u.output_tokens.is_none() {
                    self.complete = false;
                }
            }
            None => self.complete = false,
        }
    }
}

/// The result of a turn. `Debug` prints message content: do not log it at levels you ship (D105).
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::{AiMessage, RunOutcome, StopReason, TurnId};
///
/// let outcome = RunOutcome::new(TurnId::generate(), StopReason::Completed).with_reply(AiMessage::new("hi"));
/// assert_eq!(outcome.reply_text(), Some("hi"));
/// assert!(outcome.into_result().is_ok());
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunOutcome {
    /// The turn.
    pub turn_id: TurnId,
    /// Why it ended.
    pub stop: StopReason,
    /// The final reply, when there was one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reply: Option<AiMessage>,
    /// Every step.
    pub steps: Vec<Step>,
    /// The totals.
    pub usage: UsageTotals,
    /// The model of the last step.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<ModelInfo>,
    /// The last context fit that did work.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit: Option<FitReport>,
    /// The skills loaded this turn.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub skills_loaded: Vec<SkillName>,
    /// The loaded toolkits after this turn's eviction (D177).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub toolkits: Vec<LoadedToolkit>,
}

impl RunOutcome {
    /// An outcome with no steps and empty totals.
    #[must_use]
    pub fn new(turn_id: TurnId, stop: StopReason) -> Self {
        Self {
            turn_id,
            stop,
            reply: None,
            steps: Vec::new(),
            usage: UsageTotals::new(),
            model: None,
            fit: None,
            skills_loaded: Vec::new(),
            toolkits: Vec::new(),
        }
    }

    /// Sets the reply.
    #[must_use]
    pub fn with_reply(mut self, reply: AiMessage) -> Self {
        self.reply = Some(reply);
        self
    }

    /// Sets the steps.
    #[must_use]
    pub fn with_steps(mut self, steps: Vec<Step>) -> Self {
        self.steps = steps;
        self
    }

    /// Sets the totals.
    #[must_use]
    pub fn with_usage(mut self, usage: UsageTotals) -> Self {
        self.usage = usage;
        self
    }

    /// Sets the model of the last step.
    #[must_use]
    pub fn with_model(mut self, model: ModelInfo) -> Self {
        self.model = Some(model);
        self
    }

    /// Sets the last fit report.
    #[must_use]
    pub fn with_fit(mut self, fit: FitReport) -> Self {
        self.fit = Some(fit);
        self
    }

    /// Sets the loaded skills.
    #[must_use]
    pub fn with_skills_loaded(mut self, skills: Vec<SkillName>) -> Self {
        self.skills_loaded = skills;
        self
    }

    /// Sets the loaded toolkits.
    #[must_use]
    pub fn with_toolkits(mut self, toolkits: Vec<LoadedToolkit>) -> Self {
        self.toolkits = toolkits;
        self
    }

    /// The reply text, when there is a reply (D101).
    #[must_use]
    pub fn reply_text(&self) -> Option<&str> {
        self.reply.as_ref().map(|reply| reply.text.as_str())
    }

    /// The reply, as `Ok` only for `Completed` and for `StepLimit` with a reply; every other stop is a
    /// [`Stopped`] error (D101).
    #[allow(clippy::result_large_err)] // the signature is fixed by the TRD (D101)
    pub fn into_result(self) -> Result<AiMessage, Stopped> {
        let usable = matches!(
            self.stop,
            StopReason::Completed | StopReason::StepLimit { .. }
        );
        match self.reply {
            Some(reply) if usable => Ok(reply),
            reply => {
                let stop = self.stop.clone();
                let outcome = Self { reply, ..self };
                Err(Stopped {
                    stop,
                    outcome: Box::new(outcome),
                })
            }
        }
    }
}

/// A turn that ended without a usable reply, as an error for `?` (D101).
#[non_exhaustive]
#[derive(Debug, Clone, thiserror::Error)]
#[error("{stop}")]
pub struct Stopped {
    /// Why the turn ended.
    pub stop: StopReason,
    /// The whole outcome.
    pub outcome: Box<RunOutcome>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model() -> ModelInfo {
        ModelInfo::new("m")
    }

    fn failure() -> ModelFailure {
        ModelFailure::new(ErrorKind::Timeout, true, "timed out", model())
            .with_status(504)
            .with_retry_after_ms(1500)
    }

    fn every_stop() -> Vec<StopReason> {
        vec![
            StopReason::Completed,
            StopReason::StepLimit { steps: 20 },
            StopReason::Budget {
                kind: BudgetKind::ModelCalls,
            },
            StopReason::Budget {
                kind: BudgetKind::InputTokens,
            },
            StopReason::Budget {
                kind: BudgetKind::OutputTokens,
            },
            StopReason::Budget {
                kind: BudgetKind::ToolCalls,
            },
            StopReason::Budget {
                kind: BudgetKind::Deadline,
            },
            StopReason::Cancelled {
                reason: CancelReason::User,
            },
            StopReason::Cancelled {
                reason: CancelReason::Timeout,
            },
            StopReason::Cancelled {
                reason: CancelReason::Watchdog,
            },
            StopReason::Cancelled {
                reason: CancelReason::Shutdown,
            },
            StopReason::Cancelled {
                reason: CancelReason::Revoked,
            },
            StopReason::Cancelled {
                reason: CancelReason::Interrupted,
            },
            StopReason::Cancelled {
                reason: CancelReason::ConsumerStalled,
            },
            StopReason::Cancelled {
                reason: CancelReason::other("quota", "quota exhausted"),
            },
            StopReason::ContextOverflow {
                tokens: 9000,
                limit: 8000,
                exact: false,
                window_source: Some(WindowSource::Assumed),
            },
            StopReason::ContextOverflow {
                tokens: 9000,
                limit: 8000,
                exact: true,
                window_source: Some(WindowSource::SlotOverride),
            },
            StopReason::ContextOverflow {
                tokens: 0,
                limit: 0,
                exact: false,
                window_source: None,
            },
            StopReason::ModelFailed { failure: failure() },
            StopReason::InputRejected {
                reason: InputRejection::TooLarge {
                    bytes: 2_000_000,
                    limit: 1_048_576,
                },
            },
            StopReason::InputRejected {
                reason: InputRejection::Duplicate { seq: Seq(4) },
            },
            StopReason::InputRejected {
                reason: InputRejection::NoSuchRecord { seq: Seq(9) },
            },
            StopReason::Hook {
                code: "auth".to_owned(),
                message: "revoked".to_owned(),
            },
            StopReason::ReplyTooLarge {
                bytes: 2_000_000,
                limit: 1_048_576,
            },
            StopReason::SeamPanicked {
                seam: Seam::PromptSource,
            },
            StopReason::SeamPanicked {
                seam: Seam::ContextManager,
            },
        ]
    }

    #[test]
    fn stop_table_is_completed_and_display() {
        let rows: Vec<(String, bool, String)> = every_stop()
            .into_iter()
            .map(|stop| {
                (
                    serde_json::to_string(&stop).unwrap(),
                    stop.is_completed(),
                    stop.to_string(),
                )
            })
            .collect();
        assert_eq!(
            rows.iter().filter(|(_, completed, _)| *completed).count(),
            1
        );
        assert!(
            rows.iter()
                .all(|(_, _, text)| !text.is_empty() && !text.contains('\n'))
        );
        insta::assert_json_snapshot!("stop_reason_table", rows);
    }

    #[test]
    fn stop_reason_round_trips() {
        for stop in every_stop() {
            let json = serde_json::to_string(&stop).unwrap();
            assert_eq!(
                serde_json::from_str::<StopReason>(&json).unwrap(),
                stop,
                "{json}"
            );
        }
    }

    #[test]
    fn display_of_hostile_text_is_sanitized_and_capped() {
        let hostile = format!("{}\u{1b}[31m\n\u{202e}", "z".repeat(300));
        for stop in [
            StopReason::Hook {
                code: hostile.clone(),
                message: hostile.clone(),
            },
            StopReason::ModelFailed {
                failure: ModelFailure::new(ErrorKind::Server, false, hostile.clone(), model()),
            },
            StopReason::Cancelled {
                reason: CancelReason::other(hostile.clone(), hostile.clone()),
            },
        ] {
            let shown = stop.to_string();
            assert!(shown.len() < 400, "{}", shown.len());
            assert!(
                !shown.contains('\u{1b}') && !shown.contains('\n') && !shown.contains('\u{202e}')
            );
        }
    }

    #[test]
    fn into_result_is_ok_only_for_completed_and_step_limit_with_reply() {
        let reply = || AiMessage::new("answer");
        let outcome = |stop: StopReason, reply: Option<AiMessage>| {
            let mut o = RunOutcome::new(TurnId::generate(), stop);
            o.reply = reply;
            o
        };
        assert_eq!(
            outcome(StopReason::Completed, Some(reply()))
                .into_result()
                .unwrap()
                .text,
            "answer"
        );
        assert!(
            outcome(StopReason::StepLimit { steps: 3 }, Some(reply()))
                .into_result()
                .is_ok()
        );
        assert!(
            outcome(StopReason::StepLimit { steps: 3 }, None)
                .into_result()
                .is_err()
        );
        assert!(outcome(StopReason::Completed, None).into_result().is_err());
        for stop in every_stop()
            .into_iter()
            .filter(|s| !matches!(s, StopReason::Completed | StopReason::StepLimit { .. }))
        {
            let error = outcome(stop.clone(), Some(reply()))
                .into_result()
                .unwrap_err();
            assert_eq!(error.stop, stop);
            assert_eq!(error.to_string(), stop.to_string());
            assert_eq!(error.outcome.reply_text(), Some("answer"));
        }
        assert_eq!(
            outcome(StopReason::Completed, Some(reply())).reply_text(),
            Some("answer")
        );
        assert_eq!(outcome(StopReason::Completed, None).reply_text(), None);
    }

    #[test]
    fn usage_totals_add_and_complete() {
        let mut t = UsageTotals::new();
        assert!(t.complete);
        t.add_usage(Some(
            &Usage::new(Some(10), Some(5)).with_reasoning_tokens(2),
        ));
        assert_eq!(
            (
                t.input_tokens,
                t.output_tokens,
                t.reasoning_tokens,
                t.model_calls
            ),
            (10, 5, 2, 1)
        );
        assert!(t.complete);
        t.add_usage(None);
        assert!(!t.complete);
        assert_eq!(t.model_calls, 2);
        let mut sum = UsageTotals::new();
        sum.tool_calls = 1;
        sum.add(&t);
        assert_eq!(
            (sum.input_tokens, sum.model_calls, sum.tool_calls),
            (10, 2, 1)
        );
        assert!(!sum.complete);
        let mut partial = UsageTotals::new();
        partial.add_usage(Some(&Usage::new(Some(1), None)));
        assert!(!partial.complete);
    }

    #[test]
    fn model_failure_is_an_error_with_the_message() {
        let f = failure();
        assert_eq!(f.to_string(), "timed out");
        let json = serde_json::to_value(&f).unwrap();
        assert_eq!(json["retry_after_ms"], 1500);
        assert_eq!(serde_json::from_value::<ModelFailure>(json).unwrap(), f);
    }

    #[test]
    fn full_run_outcome_snapshot() {
        let call = llm_discovery_client::ToolCall::new(
            "c1",
            "weather",
            serde_json::json!({"city": "Oslo"}),
        );
        let mut totals = UsageTotals::new();
        totals.add_usage(Some(&Usage::new(Some(10), Some(5))));
        let step = Step::new(
            0,
            model(),
            AiMessage::new("sunny").with_tool_call(call),
            FinishReason::Stop,
        )
        .with_usage(Usage::new(Some(10), Some(5)));
        let outcome = RunOutcome {
            turn_id: TurnId::from_string("t_1_0"),
            ..RunOutcome::new(TurnId::generate(), StopReason::Completed)
                .with_reply(AiMessage::new("sunny"))
                .with_steps(vec![step])
                .with_usage(totals)
                .with_model(model())
                .with_skills_loaded(vec![SkillName::new("forecast").unwrap()])
        };
        let json = serde_json::to_string(&outcome).unwrap();
        assert_eq!(serde_json::from_str::<RunOutcome>(&json).unwrap(), outcome);
        insta::assert_json_snapshot!("run_outcome_full", outcome);
    }

    #[test]
    fn step_setters() {
        let s = Step::new(2, model(), AiMessage::new("x"), FinishReason::Length).with_attempts(3);
        assert_eq!((s.index, s.attempts), (2, 3));
        assert!(s.tools.is_empty() && s.usage.is_none());
    }
}
