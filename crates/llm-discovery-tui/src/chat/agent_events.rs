//! The agent's events as the pane's raw events, and the TUI's own wording for how a turn ended
//! (TRD §3.7 and §3.8, D120).
//!
//! Everything here is a pure function. The library's `Display` texts name options a TUI user cannot
//! set (`Budget::max_steps`, `SlotOptions::with_window`), so the wording is built here, only from enum
//! fields, numbers, environment variable names and the library's already-scrubbed messages. Strings stay
//! as they are: [`forward`](super::task::forward) is the one place that makes them safe to draw (D59).

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use llm_discovery::{DiscoveredModel, ProviderId, credential_env_var};
use llm_discovery_agent::{
    AdmissionError, AgentError, AgentEvent, CancelReason, ChatEvent, ClientError, ErrorKind,
    FinishReason, FitReport, InputRejection, ModelFailure, ModelInfo, ResetReason, RunOutcome,
    StopReason, UsageTotals, Warning, WindowSource,
};

use super::key_choice;
use super::task::{RawEvent, RawStop, Usage};

/// What a conversation knows that the wording needs. The two `*_noted` flags make the window notes
/// appear once per conversation, so one `Ctx` lives as long as its conversation and is shared by its
/// turns.
#[derive(Debug)]
pub struct Ctx {
    key_sent: bool,
    max_attempts: u32,
    provider: Option<ProviderId>,
    key_var: Option<String>,
    window_noted: AtomicBool,
    fit_noted: AtomicBool,
}

impl Ctx {
    /// The context for a conversation with `model`. `key_sent` is whether a key goes with its requests,
    /// and `max_attempts` is the retry policy's attempt count.
    #[must_use]
    pub fn new(model: &DiscoveredModel, key_sent: bool, max_attempts: u32) -> Self {
        let provider = model.endpoint.provider.clone();
        let key_var = model
            .endpoint
            .credential_tier
            .and_then(|tier| credential_env_var(tier, provider.as_ref()));
        Self {
            key_sent,
            max_attempts,
            provider,
            key_var,
            window_noted: AtomicBool::new(false),
            fit_noted: AtomicBool::new(false),
        }
    }

    /// True the first time it is asked, false after.
    fn first(flag: &AtomicBool) -> bool {
        !flag.swap(true, Ordering::Relaxed)
    }
}

/// One agent event as the pane's raw event, or `None` when the pane shows nothing for it.
#[must_use]
pub fn raw_event(event: AgentEvent, ctx: &Ctx) -> Option<RawEvent> {
    match event {
        AgentEvent::StepStarted { .. } => Some(RawEvent::StepStarted),
        AgentEvent::Model(ChatEvent::TextDelta(text)) => Some(RawEvent::Text(text)),
        AgentEvent::Model(ChatEvent::ReasoningDelta(text)) => Some(RawEvent::Reasoning(text)),
        AgentEvent::Model(ChatEvent::Done(response)) => {
            finish_note(&response.finish_reason).map(RawEvent::Note)
        }
        AgentEvent::StepReset {
            attempt, reason, ..
        } => Some(RawEvent::StepReset {
            note: reset_note(reason, attempt, ctx.max_attempts),
        }),
        AgentEvent::Retrying {
            attempt,
            delay,
            kind,
            ..
        } => Some(RawEvent::Note(retry_note(
            attempt,
            delay,
            kind,
            ctx.max_attempts,
        ))),
        AgentEvent::ModelSwitched { to, .. } => Some(RawEvent::Note(switched_note(&to))),
        AgentEvent::ContextFitted(report) => fit_note(&report, ctx).map(RawEvent::Note),
        AgentEvent::Warning(warning) => warning_note(&warning, ctx).map(RawEvent::Note),
        AgentEvent::Finished(outcome) => Some(RawEvent::Done {
            stop: describe_stop(&outcome.stop, ctx),
            usage: usage_of(&outcome),
        }),
        AgentEvent::Failed(error) => Some(RawEvent::Error(describe_error(&error, ctx))),
        // The turn's start, skills, `StepFinished`, `Status`, the pool refresh, sub-agents and the tool
        // events (no tools are offered in Phase A) show nothing, and neither does any event added later.
        _ => None,
    }
}

/// The note for how a model reply ended, when it ended in a way worth a line.
fn finish_note(reason: &FinishReason) -> Option<String> {
    match reason {
        FinishReason::Length => Some("truncated (max tokens)".to_owned()),
        FinishReason::Other(other) => Some(format!("finished: {other}")),
        FinishReason::ContentFilter => Some("finished: content_filter".to_owned()),
        // `Stop` and `ToolCalls` are the ordinary ends, and a reason added later is not worth a line.
        _ => None,
    }
}

/// Why a step started over. A retry counts its attempt as the retry note does.
fn reset_note(reason: ResetReason, attempt: u32, max_attempts: u32) -> String {
    match reason {
        ResetReason::Refit => "the reply started over to fit the model's window".to_owned(),
        ResetReason::Retry => {
            format!("the reply started over after an error (attempt {attempt} of {max_attempts})")
        }
        ResetReason::Fallback => "the reply started over on another model".to_owned(),
        _ => "the reply started over".to_owned(),
    }
}

/// The line for a retry: what failed, when the next try is, and how many tries there are.
fn retry_note(attempt: u32, delay: Duration, kind: ErrorKind, max_attempts: u32) -> String {
    let seconds = delay.as_secs() + u64::from(delay.subsec_nanos() > 0);
    format!(
        "no reply yet: {}; trying again in {seconds}s (attempt {attempt} of {max_attempts})",
        kind_word(kind)
    )
}

fn switched_note(to: &ModelInfo) -> String {
    format!("switched to {}", to.model_id)
}

/// A word for an error class.
fn kind_word(kind: ErrorKind) -> &'static str {
    match kind {
        ErrorKind::Config => "configuration",
        ErrorKind::Auth => "authorization",
        ErrorKind::Connect => "connection",
        ErrorKind::Tls => "TLS",
        ErrorKind::Timeout => "timeout",
        ErrorKind::Server => "server error",
        ErrorKind::Protocol => "protocol error",
        ErrorKind::Unsupported => "unsupported request",
        ErrorKind::Limit => "limit",
        ErrorKind::Output => "unusable output",
        _ => "error",
    }
}

/// What the window note adds so the user knows the window can be set. It is a command-line flag, so the
/// hint says to restart, as the `--ca-file` hint does.
const WINDOW_HINT: &str = "restart with --context-length TOKENS to set it";

/// The note for a context fit, once per conversation.
fn fit_note(report: &FitReport, ctx: &Ctx) -> Option<String> {
    if !Ctx::first(&ctx.fit_noted) {
        return None;
    }
    let window = report.budget.window;
    let mut note = format!("older messages were left out to fit the {window}-token window");
    if report.budget.source == WindowSource::Assumed {
        note.push_str(&format!(" (assumed; {WINDOW_HINT})"));
    }
    Some(note)
}

/// The note for a warning, or `None` when the pane shows nothing for it.
fn warning_note(warning: &Warning, ctx: &Ctx) -> Option<String> {
    match warning {
        Warning::WindowAssumed { window, .. } => Ctx::first(&ctx.window_noted).then(|| {
            format!(
                "the server did not report its window; assuming {window} tokens ({WINDOW_HINT})"
            )
        }),
        Warning::PromptTruncated { .. } => {
            Some("the server may have cut the conversation short".to_owned())
        }
        Warning::ToolCallsDropped { .. } | Warning::ToolCallsTruncated { .. } => {
            Some("the model asked for a tool; this chat has none".to_owned())
        }
        Warning::ReplyTruncated { limit, .. } => {
            Some(format!("the reply was cut at {limit} bytes"))
        }
        _ => None,
    }
}

/// The usage to show: only when the turn called a model and a count is non-zero.
fn usage_of(outcome: &RunOutcome) -> Option<Usage> {
    let UsageTotals {
        input_tokens,
        output_tokens,
        model_calls,
        ..
    } = outcome.usage;
    (model_calls > 0 && (input_tokens > 0 || output_tokens > 0)).then_some(Usage {
        input: input_tokens,
        output: output_tokens,
    })
}

/// How a turn that ran ended, in the TUI's words.
#[must_use]
pub fn describe_stop(stop: &StopReason, ctx: &Ctx) -> RawStop {
    match stop {
        StopReason::Completed => RawStop::Completed,
        StopReason::Cancelled { reason, .. } => match reason {
            CancelReason::User => RawStop::Stopped,
            CancelReason::ConsumerStalled => {
                RawStop::Note("stopped: the display fell behind".to_owned())
            }
            // The library's cancel texts are plain and name no option ("the turn timed out").
            other => RawStop::Note(format!("stopped: {other}")),
        },
        StopReason::ContextOverflow {
            tokens,
            limit,
            window_source,
            ..
        } => {
            let start = format!(
                "this conversation is too long for the model (about {tokens} of {limit} tokens)"
            );
            // A real window is worth setting before the conversation is given up.
            let text = if *window_source == Some(WindowSource::Assumed) {
                format!(
                    "{start}. The server did not report its window: restart with --context-length TOKENS, or Alt-X starts a new conversation"
                )
            } else {
                format!("{start}; Alt-X starts a new one")
            };
            RawStop::Failure(text)
        }
        StopReason::ModelFailed { failure, .. } => RawStop::Failure(describe_failure(failure, ctx)),
        StopReason::InputRejected { reason, .. } => RawStop::Failure(format!(
            "the message was refused: {}",
            describe_rejection(reason)
        )),
        StopReason::ReplyTooLarge { limit, .. } => {
            RawStop::Note(format!("the reply was cut at {limit} bytes"))
        }
        StopReason::StepLimit { .. } | StopReason::Budget { .. } => RawStop::Note(
            "stopped: the turn used up its steps or its budget; send a message to go on".to_owned(),
        ),
        StopReason::Hook { code, .. } => RawStop::Note(format!("stopped by a hook ({code})")),
        StopReason::SeamPanicked { seam, .. } => {
            RawStop::Failure(format!("internal error in {seam}; please report it"))
        }
        // A stop added later: its library text may name an option the TUI user cannot set (§3.8).
        _ => RawStop::Note("the turn ended early".to_owned()),
    }
}

fn describe_rejection(reason: &InputRejection) -> String {
    match reason {
        InputRejection::TooLarge { bytes, limit, .. } => {
            format!("it is {bytes} bytes and the limit is {limit}")
        }
        InputRejection::Duplicate { .. } => "it was already sent".to_owned(),
        InputRejection::NoSuchRecord { .. } => "there is nothing to retry".to_owned(),
        _ => "it was not accepted".to_owned(),
    }
}

/// A model failure, in the TUI's words. The message is the library's, already scrubbed of the key.
#[must_use]
pub fn describe_failure(failure: &ModelFailure, ctx: &Ctx) -> String {
    match failure.kind {
        ErrorKind::Auth if ctx.key_sent => match &ctx.key_var {
            Some(var) => format!("the key from {var} was refused"),
            None => "the key was refused".to_owned(),
        },
        ErrorKind::Auth => key_choice::required_notice(ctx.provider.as_ref()),
        ErrorKind::Timeout => {
            "no reply in time; the model may still be loading. Alt-A or /retry retries".to_owned()
        }
        ErrorKind::Tls => format!(
            "TLS failed: {}; start the TUI with --ca-file <file> to trust this server",
            failure.message
        ),
        other => format!("{}: {}", kind_word(other), failure.message),
    }
}

/// An error that ended a turn before it ran, in the TUI's words.
#[must_use]
pub fn describe_error(error: &AgentError, ctx: &Ctx) -> String {
    match error {
        AgentError::Client(error) => describe_client(error, ctx),
        AgentError::Admission(AdmissionError::SessionBusy) => {
            "the last reply is still stopping; try again".to_owned()
        }
        AgentError::NoSuitableModel { .. } | AgentError::Record(_) | AgentError::Config(_) => {
            format!("this model cannot be used for chat: {error}")
        }
        // A store error can hold a path, and the rest are not the user's to act on.
        _ => "internal error; please report it".to_owned(),
    }
}

/// A client error as the TUI user should read it: the library's `Display`, except where its advice
/// names a library option the TUI user cannot set. The wording is built only from the error's kind, its
/// variant's fields (already scrubbed by the client) and environment variable *names*; no key value and
/// no fresh `to_string()` of a body or a transport error is involved.
fn describe_client(error: &ClientError, ctx: &Ctx) -> String {
    match error {
        ClientError::Stalled { after, .. } => format!(
            "no reply after {} s; the model may still be loading. Alt-A or /retry retries",
            after.as_secs()
        ),
        ClientError::Unauthorized {
            key_sent: false, ..
        } => key_choice::required_notice(ctx.provider.as_ref()),
        ClientError::Unauthorized { key_sent: true, .. } => match &ctx.key_var {
            Some(var) => format!("the key from {var} was refused"),
            None => "the key was refused".to_owned(),
        },
        ClientError::Tls { origin, reason, .. } => format!(
            "TLS with {origin} failed: {reason}; start the TUI with --ca-file <file> to trust this server"
        ),
        other => other.to_string(),
    }
}

#[cfg(test)]
#[path = "agent_events_tests.rs"]
mod tests;
