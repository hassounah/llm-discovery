//! The agent's events as the pane's raw events, and the TUI's own wording for how a turn ended
//! (TRD §3.7 and §3.8, D120).
//!
//! Everything here is a pure function. The library's `Display` texts name options a TUI user cannot
//! set (`Budget::max_steps`, `SlotOptions::with_window`), so the wording is built here, only from enum
//! fields, numbers, environment variable names and the library's already-scrubbed messages. Strings stay
//! as they are: [`forward`](super::task::forward) is the one place that makes them safe to draw (D59).

use std::io::Write as _;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use std::path::Path;

use llm_discovery::{DiscoveredModel, ProviderId, credential_env_var};
use llm_discovery_agent::fs_tools::{
    DELETE_TOOL, FsAccess, KEY_DIR, KEY_OWNER, MOVE_TOOL, ManageAskCase, manage_ask_case,
    wide_grant_refusal,
};
use llm_discovery_agent::{
    AdmissionError, AgentError, AgentEvent, ApprovalRequest, CancelReason, ChatEvent, ClientError,
    Decision, DenyReason, ErrorKind, FinishReason, FitReport, Grant, GrantScope, InputRejection,
    LoadVia, ModelFailure, ModelInfo, ResetReason, RunOutcome, Severity, StopReason, SubjectAction,
    SubjectKind, ToolError, ToolExchange, ToolOutput, ToolResult, UsageTotals, Warning,
    WindowSource,
};

use super::ask::{AskKind, AskSeverity, GrantAction, ManageCase, Scope, SubjectRole};
use super::copy;
use super::key_choice;
use super::task::{
    RawAskView, RawDeniedBy, RawEvent, RawStop, RawSubjectView, RawToolOutcome, Usage,
};

/// The most bytes of a call's arguments the pane keeps for the viewer (TRD §3.4).
const ARGUMENTS_CAP: usize = 64 * 1024;

use super::copy::{
    NOTE_GRANT_NOT_SAVED, NOTE_GRANT_REVOKED, NOTE_SCOPE_REFUSED, NOTE_TOOLKIT_LOADED,
};

/// What a conversation knows that the wording needs. The two `*_noted` flags make the window notes
/// appear once per conversation, so one `Ctx` lives as long as its conversation and is shared by its
/// turns.
pub struct Ctx {
    key_sent: bool,
    max_attempts: u32,
    provider: Option<ProviderId>,
    key_var: Option<String>,
    window_noted: AtomicBool,
    fit_noted: AtomicBool,
    /// The file tools' live access, to ask the wide-grant rule about the folder of an ask.
    access: Option<FsAccess>,
    /// Whether the user turned the file tools on for a model that did not report them (D373).
    by_user: bool,
}

impl std::fmt::Debug for Ctx {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Ctx")
            .field("key_sent", &self.key_sent)
            .field("max_attempts", &self.max_attempts)
            .field("tools", &self.access.is_some())
            .finish_non_exhaustive()
    }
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
            access: None,
            by_user: false,
        }
    }

    /// The same context, marking that the file tools are on because the user turned them on (D373).
    #[must_use]
    pub fn with_by_user(mut self, by_user: bool) -> Self {
        self.by_user = by_user;
        self
    }

    /// The same context, with the file tools' access for the wide-grant rule on asks.
    #[must_use]
    pub fn with_access(mut self, access: Option<FsAccess>) -> Self {
        self.access = access;
        self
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
        AgentEvent::ToolStarted { call, .. } => Some(RawEvent::ToolStarted {
            call_id: call.id,
            tool: call.name,
            target: call
                .arguments
                .get("path")
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned),
        }),
        AgentEvent::ApprovalRequested(request) => Some(RawEvent::Ask(ask_view(&request, ctx))),
        AgentEvent::ToolUpdate {
            call_id,
            update: llm_discovery_agent::ToolProgress::Note { text, .. },
            ..
        } => Some(RawEvent::ToolProgress { call_id, text }),
        AgentEvent::ToolFinished(exchange) => Some(RawEvent::ToolFinished {
            call_id: exchange.call.id.clone(),
            outcome: outcome_of(&exchange),
        }),
        // a toolkit the model loaded itself; the preloaded one needs no line
        AgentEvent::ToolkitLoaded { name, via, .. } => match via {
            LoadVia::Preload | LoadVia::Restored => None,
            _ => Some(RawEvent::ToolkitNote(format!(
                "{NOTE_TOOLKIT_LOADED} {}",
                name.as_str()
            ))),
        },
        AgentEvent::GrantRecorded { grant, saved, .. } => {
            (!saved).then(|| RawEvent::GrantNote(grant_note(&grant, NOTE_GRANT_NOT_SAVED)))
        }
        AgentEvent::GrantRevoked { grant, .. } => Some(RawEvent::GrantNote(format!(
            "{NOTE_GRANT_REVOKED} {}",
            grant.label()
        ))),
        // The turn's start, skills, `StepFinished`, `Status`, the pool refresh, sub-agents and the other
        // events show nothing, and neither does any event added later.
        _ => None,
    }
}

/// A grant, then what happened to it.
fn grant_note(grant: &Grant, what: &str) -> String {
    format!("{} {what}", grant.label())
}

/// The scope the pane shows for a library scope; one added later is not offered.
fn scope_of(scope: GrantScope) -> Option<Scope> {
    match scope {
        GrantScope::Once => Some(Scope::Once),
        GrantScope::Turn => Some(Scope::Turn),
        GrantScope::Session => Some(Scope::Session),
        GrantScope::Always => Some(Scope::Always),
        _ => None,
    }
}

/// What a subject does: an action the pane has no word for counts as a write, so it is never shown as less.
fn action_of(action: SubjectAction) -> GrantAction {
    match action {
        SubjectAction::Read => GrantAction::Read,
        _ => GrantAction::Write,
    }
}

/// A writer that takes at most [`ARGUMENTS_CAP`] bytes and fails the write that would pass it, so a huge value
/// is never copied whole (G3, backend L6).
#[derive(Default)]
struct Capped {
    buf: Vec<u8>,
    cut: bool,
}

impl std::io::Write for Capped {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        let room = ARGUMENTS_CAP.saturating_sub(self.buf.len());
        if data.len() > room {
            self.buf.extend_from_slice(&data[..room]);
            self.cut = true;
            return Err(std::io::Error::other("the arguments cap"));
        }
        self.buf.extend_from_slice(data);
        Ok(data.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Writes the rows into `out`; fails when the cap is passed.
fn write_arguments(out: &mut Capped, arguments: &serde_json::Value) -> std::io::Result<()> {
    match arguments {
        serde_json::Value::Object(map) => {
            for (index, (key, value)) in map.iter().enumerate() {
                if index > 0 {
                    out.write_all(b"\n")?;
                }
                serde_json::to_writer(&mut *out, key.as_str())?;
                out.write_all(b": ")?;
                serde_json::to_writer(&mut *out, value)?;
            }
        }
        serde_json::Value::Null => {}
        other => serde_json::to_writer(&mut *out, other)?,
    }
    Ok(())
}

/// The call's arguments, one top-level key per row, cut at [`ARGUMENTS_CAP`] bytes (TRD §3.4). A key is a JSON
/// string and a value is compact JSON, so a newline, a quote or a colon in either shows as escaped text and
/// cannot forge a row (G3, security L1). The flag says the text was cut.
#[must_use]
pub fn arguments_text(arguments: &serde_json::Value) -> (String, bool) {
    let mut out = Capped::default();
    // an error here is the cap, which `cut` records
    let _ = write_arguments(&mut out, arguments);
    let Capped { buf, cut } = out;
    // the cut may fall inside a character: keep what is valid
    let text = match String::from_utf8(buf) {
        Ok(text) => text,
        Err(error) => {
            let valid = error.utf8_error().valid_up_to();
            let mut bytes = error.into_bytes();
            bytes.truncate(valid);
            String::from_utf8(bytes).unwrap_or_default()
        }
    };
    (text, cut)
}

/// The folder an ask's subject would cover, from its key: the key is the folder's path.
fn subject_folder(subject: &llm_discovery_agent::Subject) -> Option<&Path> {
    let key = subject.key();
    (key.owner() == KEY_OWNER && key.kind() == KEY_DIR).then(|| Path::new(key.value()))
}

/// Why only "This call" is offered, in the rule's words, when the ask offers nothing wider and a folder of it
/// cannot carry a wide grant (ID10). `None` when wider scopes are offered or the library gave no folder.
#[must_use]
pub fn only_once_why(request: &ApprovalRequest, ctx: &Ctx) -> Option<String> {
    let detail = request.detail.as_ref()?;
    let access = ctx.access.as_ref()?;
    if detail
        .scopes()
        .iter()
        .any(|s| matches!(s, GrantScope::Session | GrantScope::Always))
    {
        return None;
    }
    let sandbox = access.sandbox();
    detail
        .subjects()
        .iter()
        .filter_map(subject_folder)
        .find_map(|folder| wide_grant_refusal(&sandbox, folder))
        .map(|why| why.describe().to_owned())
}

/// Whether any subject of the ask comes from an untrusted source (Q-13, D80).
#[must_use]
pub fn tainted(request: &ApprovalRequest) -> bool {
    request.detail.as_ref().is_some_and(|d| {
        d.subjects()
            .iter()
            .any(llm_discovery_agent::Subject::untrusted)
    })
}

/// The approval request as the pane's raw ask. A request with no detail is a string ask: the reason is the
/// summary and "This call" is the only scope.
fn ask_view(request: &ApprovalRequest, ctx: &Ctx) -> RawAskView {
    let (arguments, over_cap) = arguments_text(&request.call.arguments);
    let kind = ask_kind(&request.call.name);
    let mut path_seen = 0;
    let (summary, subjects, scopes, severity) = match &request.detail {
        Some(detail) => (
            detail.summary().to_owned(),
            detail
                .subjects()
                .iter()
                .map(|s| RawSubjectView {
                    role: {
                        let is_path = matches!(s.kind(), SubjectKind::Path);
                        let role = subject_role(kind, is_path, path_seen);
                        path_seen += usize::from(is_path);
                        role
                    },
                    label: s.label().to_owned(),
                    action: action_of(s.action()),
                    covers: s.covers().map(str::to_owned),
                    untrusted: s.untrusted().then(|| request.reason.clone()),
                    truncated: s.truncated(),
                    changed: s.changed(),
                })
                .collect(),
            detail
                .scopes()
                .iter()
                .copied()
                .filter_map(scope_of)
                .collect(),
            detail.severity().map(|s| match s {
                Severity::High => AskSeverity::High,
                _ => AskSeverity::Normal,
            }),
        ),
        None => (request.reason.clone(), Vec::new(), vec![Scope::Once], None),
    };
    // Only this call is always possible; an ask the library gave no scope for still offers it.
    let scopes = if scopes.is_empty() {
        vec![Scope::Once]
    } else {
        scopes
    };
    let case = request
        .detail
        .as_ref()
        .and_then(|detail| manage_ask_case(&request.call.name, detail))
        .and_then(manage_case);
    // Only a delete or a move shows the library's summary as its own `what:` row.
    let what = (kind != AskKind::Files).then(|| summary.clone());
    let (overwrite, create_dirs) = if kind == AskKind::Move {
        (
            flag_on(&request.call.arguments, "overwrite"),
            flag_on(&request.call.arguments, "create_dirs"),
        )
    } else {
        (false, false)
    };
    // The wide-folder reason first, then the reason of the case (only when "This call" is all that is offered).
    let only_once_why = only_once_why(request, ctx).or_else(|| {
        (scopes == [Scope::Once])
            .then(|| case.and_then(case_only_once))
            .flatten()
            .map(str::to_owned)
    });
    RawAskView {
        id: request.approval_id.as_str().to_owned(),
        call_id: request.call.id.clone(),
        tool: request.call.name.clone(),
        summary,
        subjects,
        scopes,
        severity,
        arguments,
        over_cap,
        only_once_why,
        tainted: tainted(request),
        kind,
        what,
        case,
        overwrite,
        create_dirs,
    }
}

/// Which kind of tool the call is for.
fn ask_kind(tool: &str) -> AskKind {
    match tool {
        DELETE_TOOL => AskKind::Delete,
        MOVE_TOOL => AskKind::Move,
        _ => AskKind::Files,
    }
}

/// The part of a subject: only the first two path subjects of a move are its source and its destination.
fn subject_role(kind: AskKind, is_path: bool, paths_before: usize) -> SubjectRole {
    match (kind, is_path, paths_before) {
        (AskKind::Move, true, 0) => SubjectRole::From,
        (AskKind::Move, true, 1) => SubjectRole::To,
        _ => SubjectRole::Path,
    }
}

/// Whether a boolean argument of a move is on. A missing field is off, as the tool reads it. Anything that
/// does not decode as a boolean counts as on (D436), so the warning it guards is never missed.
fn flag_on(arguments: &serde_json::Value, field: &str) -> bool {
    match arguments {
        serde_json::Value::Object(map) => match map.get(field) {
            None => false,
            Some(serde_json::Value::Bool(on)) => *on,
            Some(_) => true,
        },
        _ => true,
    }
}

/// The pane's case for the library's. A case added later has no mapping: the prompt keeps its generic headline.
fn manage_case(case: ManageAskCase) -> Option<ManageCase> {
    match case {
        ManageAskCase::DeleteFile => Some(ManageCase::DeleteFile),
        ManageAskCase::DeleteFolder => Some(ManageCase::DeleteFolder),
        ManageAskCase::DeleteLink => Some(ManageCase::DeleteLink),
        ManageAskCase::DeleteUnknown => Some(ManageCase::DeleteUnknown),
        ManageAskCase::MoveFile => Some(ManageCase::MoveFile),
        ManageAskCase::MoveFileReplacing => Some(ManageCase::MoveFileReplacing),
        ManageAskCase::MoveFolder => Some(ManageCase::MoveFolder),
        ManageAskCase::MoveLink => Some(ManageCase::MoveLink),
        ManageAskCase::MoveUnknown => Some(ManageCase::MoveUnknown),
        ManageAskCase::CaseOnly => Some(ManageCase::CaseOnly),
        _ => None,
    }
}

/// Why a case is only offered once, in the words of `chat/copy.rs` (D436).
fn case_only_once(case: ManageCase) -> Option<&'static str> {
    match case {
        ManageCase::DeleteFile
        | ManageCase::DeleteFolder
        | ManageCase::DeleteLink
        | ManageCase::DeleteUnknown => Some(copy::ONLY_ONCE_DELETE),
        ManageCase::MoveFolder | ManageCase::MoveLink => Some(copy::ONLY_ONCE_MOVE_FOLDER_OR_LINK),
        ManageCase::MoveFileReplacing => Some(copy::ONLY_ONCE_MOVE_REPLACING),
        ManageCase::MoveFile | ManageCase::MoveUnknown | ManageCase::CaseOnly => None,
    }
}

/// How a call ended, from the library's exchange only (D345). A call that ran and returned output is `Ok`
/// with its size: the pane's "the model read file text" notice (D294) counts those.
#[must_use]
pub fn outcome_of(exchange: &ToolExchange) -> RawToolOutcome {
    if let Decision::Denied { reason, .. } = &exchange.decision {
        return match reason {
            DenyReason::RepeatDenied => RawToolOutcome::Denied(RawDeniedBy::Repeat),
            DenyReason::ApprovalLimit => RawToolOutcome::Denied(RawDeniedBy::Limit),
            DenyReason::Approver { message, .. } if message == copy::DENY_DECLINED => {
                RawToolOutcome::Denied(RawDeniedBy::Declined)
            }
            DenyReason::Approver { message, .. } => {
                RawToolOutcome::Denied(RawDeniedBy::Other(message.clone()))
            }
            DenyReason::Policy { message, .. } => RawToolOutcome::Blocked(message.clone()),
            other => RawToolOutcome::Denied(RawDeniedBy::Other(other.to_string())),
        };
    }
    match &exchange.result {
        ToolResult::Output { output, .. } => RawToolOutcome::Ok {
            bytes: match output {
                ToolOutput::Text { text, .. } => text.len() as u64,
                ToolOutput::Json { value, .. } => value.to_string().len() as u64,
                _ => 0,
            },
        },
        ToolResult::Error {
            error: ToolError::Cancelled,
            ..
        } => RawToolOutcome::Stopped,
        ToolResult::Error { error, .. } => RawToolOutcome::Error(error.to_string()),
        _ => RawToolOutcome::Error("the call did not finish".to_owned()),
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
        Warning::GrantScopeRefused { .. } => Some(NOTE_SCOPE_REFUSED.to_owned()),
        Warning::GrantNotSaved { reason, .. } => Some(format!("not saved: {reason}")),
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

/// The line a failed turn gets of its own, before the error, when the user (not the server) turned the file
/// tools on and the failure is one a tools request can cause (D373): the server answered with an error, did not
/// follow the protocol, refused the request or sent output nobody can use. A key, TLS, timeout or connection
/// failure says nothing about tools.
#[must_use]
pub fn failure_hint(event: &AgentEvent, ctx: &Ctx) -> Option<&'static str> {
    let AgentEvent::Finished(outcome) = event else {
        return None;
    };
    let StopReason::ModelFailed { failure, .. } = &outcome.stop else {
        return None;
    };
    let related = matches!(
        failure.kind,
        ErrorKind::Server | ErrorKind::Protocol | ErrorKind::Unsupported | ErrorKind::Output
    );
    (ctx.by_user && related).then_some(copy::TOOLS_FAILED_HINT)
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
