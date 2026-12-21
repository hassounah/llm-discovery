//! Events (TRD 4.5). The one variant rule (D102): a variant whose whole payload is one `#[non_exhaustive]` type
//! is a tuple variant; every other variant is a `#[non_exhaustive]` struct variant.

use std::time::Duration;

use llm_discovery::sanitize_display;
use llm_discovery_client::{ChatEvent, ErrorKind, ModelInfo, ToolCall};
use serde::{Deserialize, Serialize};

use crate::context::{CatalogueTrim, FitReport, TokenEstimate};
use crate::error::{AgentError, cap_multiline};
use crate::ids::{ApprovalId, Seq, SessionId, ToolName, ToolkitName, TurnId};
use crate::outcome::{ModelFailure, RunOutcome, Step};
use crate::policy::{ApprovalRequest, Grant, GrantId, GrantScope};
use crate::session::LoadReport;
use crate::skill::{SkillName, SkillTrust};
use crate::tool::ToolExchange;
use crate::toolkit::{DormantReason, LoadVia, ToolkitDropReason, UnloadReason};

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
    /// A toolkit's schemas cost more than the room left, so it is not catalogued this turn (D180).
    #[non_exhaustive]
    ToolkitTooLarge {
        /// The toolkit.
        name: ToolkitName,
        /// Its cost in tokens.
        tokens: u64,
        /// The room it would need to fit in.
        budget: u64,
    },
    /// The base and meta tools alone are over the schema budget (D180).
    #[non_exhaustive]
    ToolBudgetExceeded {
        /// What they cost.
        tokens: u64,
        /// The effective budget.
        budget: u64,
    },
    /// A custom catalogue search failed; the built-in matcher answered (D184).
    #[non_exhaustive]
    CatalogueSearchFailed {
        /// Why.
        reason: String,
    },
    /// A saved toolkit was removed from the loaded set at restore (D270).
    #[non_exhaustive]
    ToolkitDropped {
        /// The toolkit.
        name: ToolkitName,
        /// Why.
        reason: ToolkitDropReason,
    },
    /// A saved toolkit is kept but not offered this turn (D261).
    #[non_exhaustive]
    ToolkitDormant {
        /// The toolkit.
        name: ToolkitName,
        /// Why.
        reason: DormantReason,
    },
    /// A record was written without its optional toolkit and scope data, because it was over the size cap
    /// (D254).
    #[non_exhaustive]
    SnapshotDropped {
        /// The record's sequence number.
        record: Seq,
    },
    /// An approver chose a scope that was not offered; the call was approved for this call only (D213).
    #[non_exhaustive]
    GrantScopeRefused {
        /// The approval.
        approval_id: ApprovalId,
        /// The scope that was asked for.
        scope: GrantScope,
    },
    /// The app's grant sink did not save a grant; it is held for a narrower scope (D216).
    #[non_exhaustive]
    GrantNotSaved {
        /// The approval.
        approval_id: ApprovalId,
        /// Why.
        reason: String,
    },
    /// The app's grant sink did not accept a revoke (D245).
    #[non_exhaustive]
    GrantNotRevoked {
        /// The grant.
        id: GrantId,
        /// Why.
        reason: String,
    },
    /// The oldest grant of a scope was dropped at its cap (D211).
    #[non_exhaustive]
    GrantDropped {
        /// Why.
        reason: String,
    },
    /// A grant seeded with the turn input was refused (D244).
    #[non_exhaustive]
    GrantRefused {
        /// Why.
        reason: String,
    },
    /// A policy's ask detail was dropped at admission and the ask went on as a string ask (D242).
    #[non_exhaustive]
    DetailRefused {
        /// Why.
        reason: String,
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

    /// `ToolkitTooLarge`.
    #[must_use]
    pub fn toolkit_too_large(name: ToolkitName, tokens: u64, budget: u64) -> Self {
        Self::ToolkitTooLarge {
            name,
            tokens,
            budget,
        }
    }

    /// `ToolBudgetExceeded`.
    #[must_use]
    pub fn tool_budget_exceeded(tokens: u64, budget: u64) -> Self {
        Self::ToolBudgetExceeded { tokens, budget }
    }

    /// `CatalogueSearchFailed`, with the reason sanitized.
    #[must_use]
    pub fn catalogue_search_failed(reason: &str) -> Self {
        Self::CatalogueSearchFailed {
            reason: clean(reason),
        }
    }

    /// `ToolkitDropped`.
    #[must_use]
    pub fn toolkit_dropped(name: ToolkitName, reason: ToolkitDropReason) -> Self {
        Self::ToolkitDropped { name, reason }
    }

    /// `ToolkitDormant`.
    #[must_use]
    pub fn toolkit_dormant(name: ToolkitName, reason: DormantReason) -> Self {
        Self::ToolkitDormant { name, reason }
    }

    /// `SnapshotDropped`.
    #[must_use]
    pub fn snapshot_dropped(record: Seq) -> Self {
        Self::SnapshotDropped { record }
    }

    /// `GrantScopeRefused`.
    #[must_use]
    pub fn grant_scope_refused(approval_id: ApprovalId, scope: GrantScope) -> Self {
        Self::GrantScopeRefused { approval_id, scope }
    }

    /// `GrantNotSaved`, with the reason sanitized.
    #[must_use]
    pub fn grant_not_saved(approval_id: ApprovalId, reason: &str) -> Self {
        Self::GrantNotSaved {
            approval_id,
            reason: clean(reason),
        }
    }

    /// `GrantNotRevoked`, with the reason sanitized.
    #[must_use]
    pub fn grant_not_revoked(id: GrantId, reason: &str) -> Self {
        Self::GrantNotRevoked {
            id,
            reason: clean(reason),
        }
    }

    /// `GrantDropped`, with the reason sanitized.
    #[must_use]
    pub fn grant_dropped(reason: &str) -> Self {
        Self::GrantDropped {
            reason: clean(reason),
        }
    }

    /// `GrantRefused`, with the reason sanitized.
    #[must_use]
    pub fn grant_refused(reason: &str) -> Self {
        Self::GrantRefused {
            reason: clean(reason),
        }
    }

    /// `DetailRefused`, with the reason sanitized.
    #[must_use]
    pub fn detail_refused(reason: &str) -> Self {
        Self::DetailRefused {
            reason: clean(reason),
        }
    }
}

/// Why a Session or Always grant was removed (D223).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RevokeReason {
    /// The app or a person revoked it.
    Revoked,
    /// The oldest grant of its scope was dropped at the cap.
    Cap,
    /// A wider approval of a changed tool definition replaced it (D252).
    Rekeyed,
    /// A new approval of the same key, action and scope replaced it.
    Replaced,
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
    ///
    /// Key on the exchange's `decision`, not on the shape of its result. A call to a tool of a toolkit that is
    /// not loaded has the decision `Denied` with a `Policy` reason, and its result is a failure that holds the
    /// text alone, so the model does not read "load it first" as a permission refusal.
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
    /// A toolkit was loaded (D175). `tokens` is its schema cost and `budget` the effective budget, so one log
    /// line is enough to tune from (UX-H5).
    #[non_exhaustive]
    ToolkitLoaded {
        /// The toolkit.
        name: ToolkitName,
        /// The loader call, when the model made one.
        call_id: Option<String>,
        /// How it came to be loaded.
        via: LoadVia,
        /// Its schema cost in tokens.
        tokens: u64,
        /// The effective schema budget.
        budget: u64,
    },
    /// Toolkits left the loaded set at a turn boundary (D178).
    #[non_exhaustive]
    ToolkitsUnloaded {
        /// The toolkits.
        names: Vec<ToolkitName>,
        /// Why.
        reason: UnloadReason,
    },
    /// A grant was recorded (D223). `saved` is false only after a sink failure; it is true for Once and Turn,
    /// which have no sink call.
    #[non_exhaustive]
    GrantRecorded {
        /// The grant.
        grant: Grant,
        /// Whether the app's sink saved it, where it has a sink call.
        saved: bool,
    },
    /// A Session or Always grant was removed (D223).
    #[non_exhaustive]
    GrantRevoked {
        /// The grant.
        grant: Grant,
        /// Why.
        reason: RevokeReason,
        /// Whether the app's sink accepted the revoke.
        saved: bool,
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
    fn the_toolkit_and_grant_warnings_round_trip_with_snake_case_tags() {
        let kit = || ToolkitName::new("fs").unwrap();
        let approval = || ApprovalId::generate();
        let warnings = vec![
            Warning::toolkit_too_large(kit(), 900, 600),
            Warning::tool_budget_exceeded(3000, 2048),
            Warning::catalogue_search_failed("down"),
            Warning::toolkit_dropped(kit(), ToolkitDropReason::NeedsApproval),
            Warning::toolkit_dormant(kit(), DormantReason::OverBudget),
            Warning::snapshot_dropped(Seq(7)),
            Warning::grant_scope_refused(approval(), GrantScope::Always),
            Warning::grant_not_saved(approval(), "disk full"),
            Warning::grant_not_revoked(GrantId::new(3), "disk full"),
            Warning::grant_dropped("cap"),
            Warning::grant_refused("scope"),
            Warning::detail_refused("agent key"),
        ];
        for warning in &warnings {
            let json = serde_json::to_string(warning).unwrap();
            assert_eq!(
                &serde_json::from_str::<Warning>(&json).unwrap(),
                warning,
                "{json}"
            );
        }
        let redacted: Vec<serde_json::Value> = warnings
            .iter()
            .map(|w| {
                let mut value = serde_json::to_value(w).unwrap();
                if let Some(id) = value.get_mut("approval_id") {
                    *id = serde_json::Value::String("<approval id>".to_owned());
                }
                value
            })
            .collect();
        insta::assert_json_snapshot!("warnings_toolkits_and_grants", redacted);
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
