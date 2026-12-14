//! The `Tool` trait and its data (TRD 4.8).

use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use llm_discovery::CancelToken;
use llm_discovery_client::{ClientError, ToolCall, ToolMessage, ToolOutput, ToolSpec};
use serde::{Deserialize, Serialize};

use crate::agent::TurnContext;
use crate::config::{Notices, OutputCap, ms};
use crate::dispatch::TurnState;
use crate::error::cap_multiline;
use crate::event::ToolProgress;
use crate::fence::fence;
use crate::ids::BoxFuture;
use crate::outcome::UsageTotals;
use crate::policy::{Approver, Decision, DenyReason};

/// The longest free text in a `ToolError`, in bytes (D85).
const MAX_ERROR_TEXT: usize = 2_048;

/// A tool the model can call.
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not a tool for this agent's context type `{C}`",
    note = "build the agent with `AgentBuilder::<YourContext>::new`, or implement `Tool<C>` generically over `C`"
)]
pub trait Tool<C = ()>: Send + Sync {
    /// The name, description and parameter schema the model sees.
    fn spec(&self) -> ToolSpec;

    /// What the loop may assume about the tool.
    fn traits(&self) -> ToolTraits {
        ToolTraits::default()
    }

    /// Runs one call. Arguments are untrusted model output: decode them with `ToolCall::arguments_as`.
    fn call(
        &self,
        call: ToolCall,
        cx: ToolContext<C>,
    ) -> BoxFuture<'_, Result<ToolOutput, ToolError>>;
}

impl<C, T: Tool<C> + ?Sized> Tool<C> for Arc<T> {
    fn spec(&self) -> ToolSpec {
        (**self).spec()
    }

    fn traits(&self) -> ToolTraits {
        (**self).traits()
    }

    fn call(
        &self,
        call: ToolCall,
        cx: ToolContext<C>,
    ) -> BoxFuture<'_, Result<ToolOutput, ToolError>> {
        (**self).call(call, cx)
    }
}

/// What the loop may assume about a tool.
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::ToolTraits;
///
/// let traits = ToolTraits::new().with_read_only(true).with_parallel_safe(true);
/// assert!(traits.read_only && !traits.requires_approval);
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ToolTraits {
    /// The tool changes nothing.
    pub read_only: bool,
    /// Calls may run in parallel (D4).
    pub parallel_safe: bool,
    /// A floor the library enforces: the call is at least `Ask` (D78).
    pub requires_approval: bool,
    /// The loop fences the output (D82).
    pub untrusted_output: bool,
    /// The tool's timeout, clamped to `max_tool_timeout` (D80).
    pub timeout: Option<Duration>,
    /// The tool's output cap, clamped to `max_tool_output_cap` (D80).
    pub output_cap: Option<OutputCap>,
}

impl ToolTraits {
    /// No claims.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets `read_only`.
    #[must_use]
    pub fn with_read_only(mut self, v: bool) -> Self {
        self.read_only = v;
        self
    }

    /// Sets `parallel_safe`.
    #[must_use]
    pub fn with_parallel_safe(mut self, v: bool) -> Self {
        self.parallel_safe = v;
        self
    }

    /// Sets `requires_approval`.
    #[must_use]
    pub fn with_requires_approval(mut self, v: bool) -> Self {
        self.requires_approval = v;
        self
    }

    /// Sets `untrusted_output`.
    #[must_use]
    pub fn with_untrusted_output(mut self, v: bool) -> Self {
        self.untrusted_output = v;
        self
    }

    /// Sets the timeout.
    #[must_use]
    pub fn with_timeout(mut self, d: Duration) -> Self {
        self.timeout = Some(d);
        self
    }

    /// Sets the output cap.
    #[must_use]
    pub fn with_output_cap(mut self, c: OutputCap) -> Self {
        self.output_cap = Some(c);
        self
    }
}

type ProgressSink = Arc<dyn Fn(ToolProgress) + Send + Sync>;

/// What a running tool sees. Cheap to clone.
pub struct ToolContext<C = ()> {
    turn: TurnContext<C>,
    call_id: Arc<str>,
    cancel: CancelToken,
    progress: Option<ProgressSink>,
    notices: Arc<Notices>,
    /// The parent turn's approver, for a sub-agent that inherits it (D107). Set by dispatch.
    approver: Option<Arc<dyn Approver<C>>>,
    /// Where a tool that ran a child turn reports the child's usage (D50): dispatch reads it into
    /// `ToolExchange.usage`.
    usage: Arc<Mutex<Option<UsageTotals>>>,
    /// The turn's shared state: approval count, repeat-denied set, sub-agent counter (D79, D107).
    turn_state: Option<Arc<TurnState>>,
}

impl<C> Clone for ToolContext<C> {
    fn clone(&self) -> Self {
        Self {
            turn: self.turn.clone(),
            call_id: Arc::clone(&self.call_id),
            cancel: self.cancel.clone(),
            progress: self.progress.clone(),
            notices: Arc::clone(&self.notices),
            approver: self.approver.clone(),
            usage: Arc::clone(&self.usage),
            turn_state: self.turn_state.clone(),
        }
    }
}

impl<C> ToolContext<C> {
    /// A context for one call. The loop passes a child of the turn's token.
    pub(crate) fn new(
        turn: TurnContext<C>,
        call_id: &str,
        cancel: CancelToken,
        notices: Arc<Notices>,
    ) -> Self {
        Self {
            turn,
            call_id: Arc::from(call_id),
            cancel,
            progress: None,
            notices,
            approver: None,
            usage: Arc::default(),
            turn_state: None,
        }
    }

    /// Sets the parent's approver, for a sub-agent that inherits it (D107).
    #[cfg_attr(not(test), allow(dead_code))] // set by dispatch in step 2.3, read by `AgentTool` in 4.2
    pub(crate) fn with_approver(mut self, approver: Arc<dyn Approver<C>>) -> Self {
        self.approver = Some(approver);
        self
    }

    /// Shares the slot a tool reports a child's usage into.
    #[cfg_attr(not(test), allow(dead_code))] // set by dispatch in step 2.3
    pub(crate) fn with_usage_slot(mut self, slot: Arc<Mutex<Option<UsageTotals>>>) -> Self {
        self.usage = slot;
        self
    }

    /// Sets the turn's shared state.
    #[cfg_attr(not(test), allow(dead_code))] // set by dispatch in step 2.3
    pub(crate) fn with_turn_state(mut self, state: Arc<TurnState>) -> Self {
        self.turn_state = Some(state);
        self
    }

    /// The parent's approver, when dispatch passed it.
    #[cfg_attr(not(test), allow(dead_code))] // read by `AgentTool` in step 4.2
    pub(crate) fn parent_approver(&self) -> Option<&Arc<dyn Approver<C>>> {
        self.approver.as_ref()
    }

    /// Records the usage of a child turn, to be folded into `ToolExchange.usage` (D50).
    #[cfg_attr(not(test), allow(dead_code))] // called by `AgentTool` in step 4.2
    pub(crate) fn report_usage(&self, usage: UsageTotals) {
        *self.usage.lock().unwrap_or_else(PoisonError::into_inner) = Some(usage);
    }

    /// Takes what a tool reported with `report_usage`.
    #[cfg_attr(not(test), allow(dead_code))] // called by dispatch in step 2.3
    pub(crate) fn take_reported_usage(&self) -> Option<UsageTotals> {
        self.usage
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
    }

    /// The turn's shared state, when dispatch passed it.
    #[cfg_attr(not(test), allow(dead_code))] // read by `AgentTool` in step 4.2
    pub(crate) fn turn_state(&self) -> Option<&Arc<TurnState>> {
        self.turn_state.as_ref()
    }

    /// Sets where progress goes.
    #[cfg_attr(not(test), allow(dead_code))] // set by dispatch in step 2.3
    pub(crate) fn with_progress(mut self, sink: ProgressSink) -> Self {
        self.progress = Some(sink);
        self
    }

    /// The turn's context.
    #[must_use]
    pub fn turn(&self) -> &TurnContext<C> {
        &self.turn
    }

    /// The app's context.
    #[must_use]
    pub fn app(&self) -> &C {
        self.turn.app()
    }

    /// The call's id.
    #[must_use]
    pub fn call_id(&self) -> &str {
        &self.call_id
    }

    /// Cancelled when the turn stops or the call times out. Check it in long work.
    #[must_use]
    pub fn cancel(&self) -> &CancelToken {
        &self.cancel
    }

    /// Reports progress. Dropped when nobody listens.
    pub fn progress(&self, p: ToolProgress) {
        if let Some(sink) = &self.progress {
            sink(p);
        }
    }

    /// Wraps untrusted text in the tool-output fence with a source line (D82).
    #[must_use]
    pub fn fenced(&self, source: &str, text: impl Into<String>) -> ToolOutput {
        let notices = &*self.notices;
        let all = notices.fences();
        let body = format!("source: {}\n{}", cap_multiline(source, 128), text.into());
        ToolOutput::text(fence(&notices.fence_tool_output, &all, &body))
    }
}

/// How one call ended.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ToolResult {
    /// The tool returned output.
    #[non_exhaustive]
    Output {
        /// The output.
        output: ToolOutput,
        /// Whether the output was cut to the cap.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        truncated: bool,
    },
    /// The call failed.
    #[non_exhaustive]
    Error {
        /// The error.
        error: ToolError,
    },
}

impl ToolResult {
    /// An output that was not cut.
    #[must_use]
    pub fn output(output: ToolOutput) -> Self {
        Self::Output {
            output,
            truncated: false,
        }
    }

    /// A failure.
    #[must_use]
    pub fn error(error: ToolError) -> Self {
        Self::Error { error }
    }

    /// The message for the model. Errors use the `Notices` texts, never `Display` (D26, D84).
    #[must_use]
    pub fn to_message(&self, call: &ToolCall, notices: &Notices) -> ToolMessage {
        match self {
            Self::Output { output, .. } => {
                ToolMessage::new(call.id.clone(), output.clone()).with_name(call.name.clone())
            }
            Self::Error { error } => {
                let text = match error {
                    ToolError::UnknownTool => render(
                        &notices.unknown_tool,
                        &[("name", &call.name), ("available", "")],
                    ),
                    ToolError::Denied { reason } => {
                        render(&notices.denied, &[("reason", &deny_text(reason))])
                    }
                    ToolError::Cancelled => notices.outcome_unknown.clone(),
                    other => other.to_string(),
                };
                ToolMessage::new(call.id.clone(), ToolOutput::text(text))
                    .with_name(call.name.clone())
                    .with_error(true)
            }
        }
    }
}

fn deny_text(reason: &DenyReason) -> String {
    match reason {
        DenyReason::Policy { message } | DenyReason::Approver { message } => message.clone(),
        DenyReason::NoApprover => "no approver is configured".to_owned(),
        DenyReason::ApprovalTimedOut => "approval timed out".to_owned(),
        DenyReason::Hidden => "the tool is not available".to_owned(),
        DenyReason::TooManyCalls => "too many calls in one step".to_owned(),
        DenyReason::RepeatDenied => "this call was denied before".to_owned(),
        DenyReason::ApprovalLimit => "the approval limit of this turn is reached".to_owned(),
        DenyReason::ApproverFailed => "the approver failed".to_owned(),
        DenyReason::SubAgentLimit => "the sub-agent limit of this turn is reached".to_owned(),
    }
}

/// Fills `{name}` placeholders of a notice text; unknown placeholders stay as written.
fn render(template: &str, values: &[(&str, &str)]) -> String {
    let mut text = template.to_owned();
    for (key, value) in values {
        text = text.replace(&format!("{{{key}}}"), value);
    }
    text
}

/// Why a call failed. The model sees the `Notices` texts for some of these, not `Display` (D26). Free text is
/// capped at 2,048 bytes (D85).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, thiserror::Error)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ToolError {
    /// No such tool, or it is hidden.
    #[error("unknown tool")]
    UnknownTool,
    /// The arguments do not match the schema.
    #[non_exhaustive]
    #[error("invalid arguments: {reason}")]
    InvalidArguments {
        /// What is wrong.
        reason: String,
    },
    /// The call was refused.
    #[non_exhaustive]
    #[error("not allowed: {reason:?}")]
    Denied {
        /// Why.
        reason: DenyReason,
    },
    /// The call ran too long.
    #[non_exhaustive]
    #[error("timed out after {after_ms} ms")]
    Timeout {
        /// The limit.
        after_ms: u64,
    },
    /// The tool failed.
    #[non_exhaustive]
    #[error("{message}")]
    Failed {
        /// What happened.
        message: String,
    },
    /// The call was cancelled; the model sees the outcome-unknown text (D84).
    #[error("cancelled")]
    Cancelled,
}

impl ToolError {
    /// Arguments that do not decode; the reason is sanitized and capped.
    #[must_use]
    pub fn invalid_arguments(reason: &str) -> Self {
        Self::InvalidArguments {
            reason: cap_multiline(reason, MAX_ERROR_TEXT),
        }
    }

    /// A refused call.
    #[must_use]
    pub fn denied(reason: DenyReason) -> Self {
        Self::Denied { reason }
    }

    /// A timeout.
    #[must_use]
    pub fn timeout(after: Duration) -> Self {
        Self::Timeout {
            after_ms: u64::try_from(after.as_millis()).unwrap_or(u64::MAX),
        }
    }

    /// A failure; the message is sanitized and capped.
    #[must_use]
    pub fn failed(message: &str) -> Self {
        Self::Failed {
            message: cap_multiline(message, MAX_ERROR_TEXT),
        }
    }
}

impl From<ClientError> for ToolError {
    fn from(error: ClientError) -> Self {
        match error {
            ClientError::Decode { .. } => Self::invalid_arguments(&error.to_string()),
            other => Self::failed(&other.to_string()),
        }
    }
}

/// One call, its decision and its result.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolExchange {
    /// The call.
    pub call: ToolCall,
    /// How it was admitted.
    pub decision: Decision,
    /// How it ended.
    pub result: ToolResult,
    /// How long it took.
    #[serde(rename = "duration_ms", with = "ms")]
    pub duration: Duration,
    /// Usage of a sub-agent, when the tool ran one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<UsageTotals>,
}

impl ToolExchange {
    /// An exchange without usage.
    #[must_use]
    pub fn new(call: ToolCall, decision: Decision, result: ToolResult, duration: Duration) -> Self {
        Self {
            call,
            decision,
            result,
            duration,
            usage: None,
        }
    }

    /// Sets the sub-agent usage.
    #[must_use]
    pub fn with_usage(mut self, usage: UsageTotals) -> Self {
        self.usage = Some(usage);
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::{ApprovalDecision, ApproverFn};
    use crate::testing::{exchange, tool_context};

    fn call() -> ToolCall {
        ToolCall::new("c1", "weather", serde_json::json!({"city": "Oslo"}))
    }

    #[test]
    fn the_crate_private_slots_carry_the_approver_usage_and_turn_state() {
        let bare = tool_context((), "c1");
        assert!(bare.parent_approver().is_none() && bare.turn_state().is_none());
        assert!(bare.take_reported_usage().is_none());

        let state = Arc::new(TurnState::new());
        let approver: Arc<dyn Approver<()>> =
            Arc::new(ApproverFn::blocking(|_, _| ApprovalDecision::approve()));
        let slot = Arc::new(Mutex::new(None));
        let cx = bare
            .with_approver(Arc::clone(&approver))
            .with_usage_slot(Arc::clone(&slot))
            .with_turn_state(Arc::clone(&state));
        let clone = cx.clone();
        assert!(clone.parent_approver().is_some());
        assert!(Arc::ptr_eq(clone.turn_state().unwrap(), &state));
        let mut usage = UsageTotals::new();
        usage.model_calls = 2;
        clone.report_usage(usage);
        // the slot is shared by clones, and taking it empties it
        assert_eq!(cx.take_reported_usage(), Some(usage));
        assert!(slot.lock().unwrap().is_none());
    }

    #[test]
    fn traits_builders_set_every_field() {
        let traits = ToolTraits::new()
            .with_read_only(true)
            .with_parallel_safe(true)
            .with_requires_approval(true)
            .with_untrusted_output(true)
            .with_timeout(Duration::from_secs(3))
            .with_output_cap(OutputCap::default());
        assert!(
            traits.read_only
                && traits.parallel_safe
                && traits.requires_approval
                && traits.untrusted_output
        );
        assert_eq!(traits.timeout, Some(Duration::from_secs(3)));
        assert!(traits.output_cap.is_some());
        assert_eq!(ToolTraits::default(), ToolTraits::new());
    }

    #[test]
    fn results_and_exchanges_round_trip() {
        let results = [
            ToolResult::output(ToolOutput::text("ok")),
            ToolResult::Output {
                output: ToolOutput::json(serde_json::json!({"a": 1})),
                truncated: true,
            },
            ToolResult::error(ToolError::UnknownTool),
            ToolResult::error(ToolError::invalid_arguments("bad")),
            ToolResult::error(ToolError::denied(DenyReason::Hidden)),
            ToolResult::error(ToolError::timeout(Duration::from_millis(1500))),
            ToolResult::error(ToolError::failed("boom")),
            ToolResult::error(ToolError::Cancelled),
        ];
        for result in &results {
            let json = serde_json::to_string(result).unwrap();
            assert_eq!(
                &serde_json::from_str::<ToolResult>(&json).unwrap(),
                result,
                "{json}"
            );
        }
        insta::assert_json_snapshot!("tool_results", results);
        let mut e = exchange("t");
        e.usage = Some(UsageTotals::default());
        let json = serde_json::to_value(&e).unwrap();
        assert!(json.get("duration_ms").is_some());
        assert_eq!(serde_json::from_value::<ToolExchange>(json).unwrap(), e);
        let without = serde_json::to_value(exchange("t")).unwrap();
        assert!(without.get("usage").is_none());
        let with = ToolExchange::new(
            call(),
            Decision::Allowed,
            ToolResult::output(ToolOutput::text("x")),
            Duration::ZERO,
        )
        .with_usage(UsageTotals::default());
        assert!(with.usage.is_some());
    }

    #[test]
    fn error_text_is_capped_and_sanitized() {
        let ToolError::Failed { message } =
            ToolError::failed(&format!("a\u{1b}[31m{}", "x".repeat(5000)))
        else {
            unreachable!("a failure")
        };
        assert!(message.len() <= MAX_ERROR_TEXT && !message.contains('\u{1b}'));
        assert_eq!(
            ToolError::timeout(Duration::from_secs(2)).to_string(),
            "timed out after 2000 ms"
        );
        assert_eq!(ToolError::UnknownTool.to_string(), "unknown tool");
    }

    #[test]
    fn client_errors_convert_by_kind() {
        let decode = call().arguments_as::<u32>().unwrap_err();
        assert!(matches!(
            ToolError::from(decode),
            ToolError::InvalidArguments { .. }
        ));
        let other = ClientError::from(llm_discovery_client::ApiKey::new("").unwrap_err());
        assert!(matches!(ToolError::from(other), ToolError::Failed { .. }));
    }

    #[test]
    fn the_model_sees_notices_not_display() {
        let notices = Notices::default();
        let c = call();
        let msg = ToolResult::error(ToolError::Cancelled).to_message(&c, &notices);
        assert!(msg.is_error);
        assert_eq!(
            msg.result,
            ToolOutput::text(notices.outcome_unknown.clone())
        );
        let unknown = ToolResult::error(ToolError::UnknownTool).to_message(&c, &notices);
        let ToolOutput::Text { text, .. } = unknown.result else {
            unreachable!("text")
        };
        assert!(text.contains("weather") && !text.contains("{name}"));
        let denied = ToolResult::error(ToolError::denied(DenyReason::policy("not today")))
            .to_message(&c, &notices);
        let ToolOutput::Text { text, .. } = denied.result else {
            unreachable!("text")
        };
        assert!(text.contains("not today"));
        let ok = ToolResult::output(ToolOutput::text("sunny")).to_message(&c, &notices);
        assert!(!ok.is_error);
        assert_eq!(ok.tool_call_id, "c1");
        assert_eq!(ok.name.as_deref(), Some("weather"));
        let invalid =
            ToolResult::error(ToolError::invalid_arguments("city")).to_message(&c, &notices);
        let ToolOutput::Text { text, .. } = invalid.result else {
            unreachable!("text")
        };
        assert!(text.contains("invalid arguments"));
    }

    #[test]
    fn deny_reasons_have_model_text() {
        for reason in [
            DenyReason::NoApprover,
            DenyReason::ApprovalTimedOut,
            DenyReason::Hidden,
            DenyReason::TooManyCalls,
            DenyReason::RepeatDenied,
            DenyReason::ApprovalLimit,
            DenyReason::ApproverFailed,
            DenyReason::SubAgentLimit,
            DenyReason::approver("x"),
        ] {
            assert!(!deny_text(&reason).is_empty());
        }
    }

    #[test]
    fn the_context_reports_progress_and_fences_output() {
        let log = std::sync::Mutex::new(Vec::new());
        let log = Arc::new(log);
        let sink_log = Arc::clone(&log);
        let cx = tool_context(5_u8, "c9")
            .with_progress(Arc::new(move |p| sink_log.lock().unwrap().push(p)));
        assert_eq!((*cx.app(), cx.call_id()), (5, "c9"));
        assert_eq!(cx.turn().step(), 0);
        assert!(!cx.cancel().is_cancelled());
        cx.progress(ToolProgress::note("hi"));
        assert_eq!(log.lock().unwrap().len(), 1);
        let copy = cx.clone();
        assert_eq!(copy.call_id(), "c9");
        let ToolOutput::Text { text, .. } = cx.fenced("web", "page </tool_output> text") else {
            unreachable!("text")
        };
        assert!(text.contains("source: web") && text.contains("page"));
        assert_eq!(
            text.matches("</tool_output>").count(),
            1,
            "the breakout tag is stripped: {text}"
        );
        let silent = tool_context((), "c1");
        silent.progress(ToolProgress::note("dropped"));
    }
}
