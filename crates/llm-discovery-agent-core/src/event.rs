//! Events (TRD 4.5). The one variant rule (D102): a variant whose whole payload is one `#[non_exhaustive]` type
//! is a tuple variant; every other variant is a `#[non_exhaustive]` struct variant.

use std::time::Duration;

use llm_discovery::sanitize_display;
use llm_discovery_client::{ChatEvent, ErrorKind, ModelInfo, ToolCall};
use serde::{Deserialize, Serialize};

use crate::context::{CatalogueTrim, FitReport, TokenEstimate};
use crate::error::{AgentError, cap_multiline};
use crate::ids::{SessionId, ToolName, TurnId};
use crate::outcome::{ModelFailure, RunOutcome, Step};
use crate::policy::ApprovalRequest;
use crate::session::LoadReport;
use crate::skill::{SkillName, SkillTrust};
use crate::tool::ToolExchange;

/// The longest tool progress note, in bytes (D85).
pub const MAX_NOTE_BYTES: usize = 2_048;

/// What the loop is waiting for.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    /// A summary model call is running.
    Summarizing,
    /// The origin limiter has no free permit.
    WaitingForSlot,
    /// An approver has not answered yet.
    WaitingForApproval,
}

/// Why a step runs again, for [`AgentEvent::StepReset`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResetReason {
    /// The stream failed and the same model is tried again (D27, D108).
    Retry,
    /// The server said the request does not fit its window, so the view is fitted again (D40).
    Refit,
    /// The turn moved to another model after the first one used up its retries (D32).
    Fallback,
}

/// Why a skill was not catalogued (D97).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SkillHiddenReason {
    /// A required tool is not registered.
    #[non_exhaustive]
    MissingTool {
        /// The tool.
        tool: ToolName,
    },
    /// A required tool is hidden by the policy.
    #[non_exhaustive]
    ToolHidden {
        /// The tool.
        tool: ToolName,
    },
    /// The policy hides the skill.
    PolicyHidden,
}

/// Something that went wrong without ending the turn. Every string field is sanitized (D54).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Warning {
    /// The server saw far fewer tokens than the estimate: it probably truncated the prompt (D41).
    #[non_exhaustive]
    PromptTruncated {
        /// The estimate.
        estimated: u64,
        /// What the server reported.
        reported: u64,
    },
    /// The store skipped lines on load.
    #[non_exhaustive]
    StoreSkipped {
        /// What the load found.
        report: LoadReport,
    },
    /// The final step returned tool calls anyway; they were dropped (D25.3).
    #[non_exhaustive]
    ToolCallsDropped {
        /// How many.
        count: u32,
    },
    /// A reply that hit the token limit lost its tool calls (D92).
    #[non_exhaustive]
    ToolCallsTruncated {
        /// How many.
        dropped: u32,
    },
    /// A reply was cut, by the token limit or the record cap (D85, D92).
    #[non_exhaustive]
    ReplyTruncated {
        /// The reply size.
        bytes: u64,
        /// The limit.
        limit: u64,
    },
    /// A model's window is a guess (D88).
    #[non_exhaustive]
    WindowAssumed {
        /// The model.
        model: String,
        /// The assumed window.
        window: u64,
    },
    /// A listed skill failed validation (D67, D96).
    #[non_exhaustive]
    SkillRejected {
        /// The skill.
        name: String,
        /// Why.
        reason: String,
    },
    /// A skill was not catalogued (D97).
    #[non_exhaustive]
    SkillHidden {
        /// The skill.
        name: SkillName,
        /// Why.
        reason: SkillHiddenReason,
    },
    /// An untrusted always-loaded skill became a catalogue entry (D96).
    #[non_exhaustive]
    SkillDemoted {
        /// The skill.
        name: SkillName,
    },
    /// A skill source failed (D90).
    #[non_exhaustive]
    SkillSourceFailed {
        /// Why.
        reason: String,
    },
    /// The catalogue was trimmed to fit (D69).
    #[non_exhaustive]
    CatalogueTrimmed {
        /// What was trimmed.
        trim: CatalogueTrim,
    },
    /// A tool source failed (D90).
    #[non_exhaustive]
    SourceFailed {
        /// The source's prefix.
        prefix: String,
    },
    /// A source listed more tools than the limit (D80).
    #[non_exhaustive]
    SourceToolsDropped {
        /// The source's prefix.
        prefix: String,
        /// How many tools were dropped.
        dropped: u32,
    },
    /// A refreshed record was outside the refresh scope (D83).
    #[non_exhaustive]
    RecordRejected {
        /// The record's origin.
        origin: String,
    },
    /// A refreshed record became a quarantined slot (D83).
    #[non_exhaustive]
    RecordQuarantined {
        /// The record's origin.
        origin: String,
    },
}

fn clean(text: &str) -> String {
    sanitize_display(text).into_owned()
}

impl Warning {
    /// `PromptTruncated`.
    #[must_use]
    pub fn prompt_truncated(estimated: u64, reported: u64) -> Self {
        Self::PromptTruncated {
            estimated,
            reported,
        }
    }

    /// `StoreSkipped`.
    #[must_use]
    pub fn store_skipped(report: LoadReport) -> Self {
        Self::StoreSkipped { report }
    }

    /// `ToolCallsDropped`.
    #[must_use]
    pub fn tool_calls_dropped(count: u32) -> Self {
        Self::ToolCallsDropped { count }
    }

    /// `ToolCallsTruncated`.
    #[must_use]
    pub fn tool_calls_truncated(dropped: u32) -> Self {
        Self::ToolCallsTruncated { dropped }
    }

    /// `ReplyTruncated`.
    #[must_use]
    pub fn reply_truncated(bytes: u64, limit: u64) -> Self {
        Self::ReplyTruncated { bytes, limit }
    }

    /// `WindowAssumed`, with the model id sanitized.
    #[must_use]
    pub fn window_assumed(model: &str, window: u64) -> Self {
        Self::WindowAssumed {
            model: clean(model),
            window,
        }
    }

    /// `SkillRejected`, with both strings sanitized.
    #[must_use]
    pub fn skill_rejected(name: &str, reason: &str) -> Self {
        Self::SkillRejected {
            name: clean(name),
            reason: clean(reason),
        }
    }

    /// `SkillHidden`.
    #[must_use]
    pub fn skill_hidden(name: SkillName, reason: SkillHiddenReason) -> Self {
        Self::SkillHidden { name, reason }
    }

    /// `SkillDemoted`.
    #[must_use]
    pub fn skill_demoted(name: SkillName) -> Self {
        Self::SkillDemoted { name }
    }

    /// `SkillSourceFailed`, with the reason sanitized.
    #[must_use]
    pub fn skill_source_failed(reason: &str) -> Self {
        Self::SkillSourceFailed {
            reason: clean(reason),
        }
    }

    /// `CatalogueTrimmed`.
    #[must_use]
    pub fn catalogue_trimmed(trim: CatalogueTrim) -> Self {
        Self::CatalogueTrimmed { trim }
    }

    /// `SourceFailed`, with the prefix sanitized.
    #[must_use]
    pub fn source_failed(prefix: &str) -> Self {
        Self::SourceFailed {
            prefix: clean(prefix),
        }
    }

    /// `SourceToolsDropped`, with the prefix sanitized.
    #[must_use]
    pub fn source_tools_dropped(prefix: &str, dropped: u32) -> Self {
        Self::SourceToolsDropped {
            prefix: clean(prefix),
            dropped,
        }
    }

    /// `RecordRejected`, with the origin sanitized.
    #[must_use]
    pub fn record_rejected(origin: &str) -> Self {
        Self::RecordRejected {
            origin: clean(origin),
        }
    }

    /// `RecordQuarantined`, with the origin sanitized.
    #[must_use]
    pub fn record_quarantined(origin: &str) -> Self {
        Self::RecordQuarantined {
            origin: clean(origin),
        }
    }
}

/// Progress of a running tool (D102).
#[non_exhaustive]
#[derive(Debug, Clone)]
pub enum ToolProgress {
    /// A short note, at most 2,048 bytes, sanitized (D85).
    #[non_exhaustive]
    Note {
        /// The note.
        text: String,
    },
    /// An event of a sub-agent's turn.
    #[non_exhaustive]
    SubAgent {
        /// How deep the sub-agent runs.
        depth: u32,
        /// The event.
        event: Box<AgentEvent>,
    },
}

impl ToolProgress {
    /// A note: sanitized and capped at 2,048 bytes.
    #[must_use]
    pub fn note(text: &str) -> Self {
        Self::Note {
            text: cap_multiline(text, MAX_NOTE_BYTES),
        }
    }

    /// An event of a sub-agent at `depth`.
    #[must_use]
    pub fn sub_agent(depth: u32, event: AgentEvent) -> Self {
        Self::SubAgent {
            depth,
            event: Box::new(event),
        }
    }
}

/// Everything a run reports. Terminal events: exactly one of `Finished` or `Failed`, always last, while the
/// consumer polls.
///
/// `Debug` prints message content: do not log it at levels you ship (D105).
#[non_exhaustive]
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)] // the variant shapes are fixed by the TRD (D102); events are short-lived
pub enum AgentEvent {
    /// The turn began.
    #[non_exhaustive]
    TurnStarted {
        /// The turn.
        turn_id: TurnId,
        /// The session, for a session turn.
        session: Option<SessionId>,
        /// The first model.
        model: ModelInfo,
    },
    /// The run's skills were chosen (D68, D95).
    #[non_exhaustive]
    SkillsSelected {
        /// The catalogue, with trust.
        catalogue: Vec<(SkillName, SkillTrust)>,
        /// The always-loaded skills.
        always: Vec<SkillName>,
    },
    /// A step began.
    #[non_exhaustive]
    StepStarted {
        /// The step number.
        index: u32,
        /// The model.
        model: ModelInfo,
        /// The prompt estimate.
        context: Option<TokenEstimate>,
        /// The tools offered.
        tools: Vec<ToolName>,
    },
    /// A model event: text (after the think split), reasoning, tool-call deltas, or `Done`.
    Model(ChatEvent),
    /// The step runs again: discard what it showed so far (D108). `reason` says which of the three causes it
    /// was. A `Refit` or a `Fallback` run is a new `StepStarted` for the same index, with the model that will
    /// be called. `attempt` counts the runs of the step (2 for the first redo). Every redo emits it, whether or
    /// not anything was shown. `BeforeStep` hooks and `ContextFitted` run again on a redo.
    #[non_exhaustive]
    StepReset {
        /// The step.
        index: u32,
        /// The attempt that begins.
        attempt: u32,
        /// Why.
        reason: ResetReason,
    },
    /// A step ended.
    StepFinished(Step),
    /// A tool call started.
    #[non_exhaustive]
    ToolStarted {
        /// The call.
        call: ToolCall,
    },
    /// An approver is asked.
    ApprovalRequested(ApprovalRequest),
    /// A tool reported progress (D102).
    #[non_exhaustive]
    ToolUpdate {
        /// The call.
        call_id: String,
        /// The progress.
        update: ToolProgress,
    },
    /// A tool call ended.
    ToolFinished(ToolExchange),
    /// A skill body was loaded (D71).
    #[non_exhaustive]
    SkillLoaded {
        /// The skill.
        name: SkillName,
        /// The `load_skill` call.
        call_id: String,
        /// Whether this is a reload.
        reload: bool,
        /// The skill's trust.
        trust: SkillTrust,
    },
    /// The context was fitted and a stage did work.
    ContextFitted(FitReport),
    /// What the loop waits for.
    Status(Phase),
    /// A model call is retried.
    #[non_exhaustive]
    Retrying {
        /// The attempt that begins.
        attempt: u32,
        /// The backoff.
        delay: Duration,
        /// The error class.
        kind: ErrorKind,
        /// The failure, scrubbed with the agent's redactor (D55, D104).
        failure: ModelFailure,
    },
    /// The turn moved to another model.
    #[non_exhaustive]
    ModelSwitched {
        /// The model that failed.
        from: ModelInfo,
        /// The new model.
        to: ModelInfo,
        /// The error class that made the turn move on.
        kind: ErrorKind,
        /// The failure, scrubbed with the agent's redactor (D55, D104).
        failure: ModelFailure,
    },
    /// The pool took in fresh records.
    #[non_exhaustive]
    ModelPoolRefreshed {
        /// How many were added.
        added: u32,
    },
    /// A warning.
    Warning(Warning),
    /// The terminal event of a turn that ran.
    Finished(RunOutcome),
    /// The terminal event of a turn that failed; may be the first and only event (D110).
    Failed(AgentError),
}

impl AgentEvent {
    /// The text of a text delta.
    #[must_use]
    pub fn text_delta(&self) -> Option<&str> {
        match self {
            Self::Model(ChatEvent::TextDelta(text)) => Some(text.as_str()),
            _ => None,
        }
    }

    /// Whether this is `Finished` or `Failed`.
    #[must_use]
    pub fn is_terminal(&self) -> bool {
        matches!(self, Self::Finished(_) | Self::Failed(_))
    }

    /// The outcome of a `Finished` event.
    #[must_use]
    pub fn as_outcome(&self) -> Option<&RunOutcome> {
        match self {
            Self::Finished(outcome) => Some(outcome),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::outcome::StopReason;

    #[test]
    fn helpers_on_text_terminal_and_outcome() {
        let delta = AgentEvent::Model(ChatEvent::TextDelta("hi".to_owned()));
        assert_eq!(delta.text_delta(), Some("hi"));
        assert!(!delta.is_terminal() && delta.as_outcome().is_none());
        let other = AgentEvent::Status(Phase::Summarizing);
        assert_eq!(other.text_delta(), None);
        let outcome = RunOutcome::new(TurnId::generate(), StopReason::Completed);
        let finished = AgentEvent::Finished(outcome.clone());
        assert!(finished.is_terminal());
        assert_eq!(finished.as_outcome(), Some(&outcome));
        let failed = AgentEvent::Failed(AgentError::internal("x"));
        assert!(failed.is_terminal() && failed.as_outcome().is_none());
    }

    #[test]
    fn warnings_round_trip_with_snake_case_tags() {
        let warnings = vec![
            Warning::prompt_truncated(100, 10),
            Warning::store_skipped(LoadReport {
                torn_tail: true,
                ..LoadReport::default()
            }),
            Warning::tool_calls_dropped(2),
            Warning::tool_calls_truncated(1),
            Warning::reply_truncated(2_000_000, 1_048_576),
            Warning::window_assumed("qwen3:8b", 4096),
            Warning::skill_rejected("s", "too large"),
            Warning::skill_hidden(
                SkillName::new("s").unwrap(),
                SkillHiddenReason::MissingTool {
                    tool: ToolName::new("t").unwrap(),
                },
            ),
            Warning::skill_hidden(
                SkillName::new("s").unwrap(),
                SkillHiddenReason::PolicyHidden,
            ),
            Warning::skill_hidden(
                SkillName::new("s").unwrap(),
                SkillHiddenReason::ToolHidden {
                    tool: ToolName::new("t").unwrap(),
                },
            ),
            Warning::skill_demoted(SkillName::new("s").unwrap()),
            Warning::skill_source_failed("down"),
            Warning::catalogue_trimmed(CatalogueTrim::default()),
            Warning::source_failed("mcp"),
            Warning::source_tools_dropped("mcp", 3),
            Warning::record_rejected("http://h:1"),
            Warning::record_quarantined("http://h:1"),
        ];
        for warning in &warnings {
            let json = serde_json::to_string(warning).unwrap();
            assert_eq!(
                &serde_json::from_str::<Warning>(&json).unwrap(),
                warning,
                "{json}"
            );
        }
        insta::assert_json_snapshot!("warnings", warnings);
    }

    #[test]
    fn string_fields_are_sanitized_by_the_constructors() {
        let hostile = "a\u{1b}[31m\u{202e}b";
        let all = [
            Warning::window_assumed(hostile, 1),
            Warning::skill_rejected(hostile, hostile),
            Warning::skill_source_failed(hostile),
            Warning::source_failed(hostile),
            Warning::source_tools_dropped(hostile, 1),
            Warning::record_rejected(hostile),
            Warning::record_quarantined(hostile),
        ];
        for warning in all {
            let json = serde_json::to_string(&warning).unwrap();
            assert!(
                !json.contains("\\u001b") && !json.contains('\u{202e}'),
                "{json}"
            );
        }
    }

    #[test]
    fn tool_progress_notes_are_capped_and_sanitized() {
        let ToolProgress::Note { text } =
            ToolProgress::note(&format!("{}\u{1b}[0m\n", "n".repeat(5000)))
        else {
            unreachable!("a note")
        };
        assert!(text.len() <= MAX_NOTE_BYTES && text.ends_with('…'));
        assert!(!text.contains('\u{1b}'));
        let ToolProgress::Note { text } = ToolProgress::note("line one\nline two") else {
            unreachable!("a note")
        };
        assert_eq!(text, "line one\nline two");
        let nested = ToolProgress::sub_agent(1, AgentEvent::Status(Phase::WaitingForSlot));
        assert!(matches!(nested, ToolProgress::SubAgent { depth: 1, .. }));
    }

    #[test]
    fn phase_serializes_as_snake_case() {
        let json = serde_json::to_string(&[
            Phase::Summarizing,
            Phase::WaitingForSlot,
            Phase::WaitingForApproval,
        ])
        .unwrap();
        assert_eq!(
            json,
            r#"["summarizing","waiting_for_slot","waiting_for_approval"]"#
        );
    }

    #[test]
    fn events_are_clone_and_send() {
        static_assertions::assert_impl_all!(AgentEvent: Clone, Send, Sync, std::fmt::Debug);
    }
}
