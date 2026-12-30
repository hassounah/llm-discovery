//! Every log call of the crate (TRD 8, D54, D105).
//!
//! No other module uses `tracing`, `println!` or `dbg!`; `cargo xtask check-deps` rejects them. Every function
//! takes typed, content-free parameters: no `&str`, `String` or `Value`, and no type that carries free text
//! (a tool call, an error or a stop reason is passed as its kind, `StopCode` or `SkillErrorCode`). A name a
//! model made up is not logged unless it is a valid `ToolName`. No line holds
//! message text, reasoning, tool arguments or output, skill bodies, approval reasons or summaries.
//!
//! Targets: `llm_discovery_agent::{turn,step,tool,context,store,pool,supervisor,skill}`.

// The whole set lands in step 2.1; the loop, the store and the pool call it from steps 2.2 to 4.4.
#![cfg_attr(not(test), allow(dead_code))]

use std::time::Duration;

use llm_discovery_client::{ErrorKind, ModelInfo, Url};

use crate::context::CatalogueTrim;
use crate::error::echo;
use crate::event::{RevokeReason, SkillHiddenReason};
use crate::ids::{CallId, SessionId, ToolName, ToolkitName, TurnId};
use crate::outcome::{Seam, StopCode, UsageTotals};
use crate::policy::{GrantKey, GrantScope};
use crate::session::LoadReport;
use crate::skill::{SkillErrorCode, SkillName, SkillTrust};
use crate::toolkit::{LoadVia, ToolkitDropReason, UnloadReason};

/// A limit that was left off at build time (a `None` timeout).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Unbounded {
    /// `tool_timeout` is `None`.
    ToolTimeout,
    /// `max_tool_timeout` is `None`.
    MaxToolTimeout,
    /// `approval.timeout` is `None`.
    ApprovalTimeout,
    /// `budget.deadline` is `None`.
    Deadline,
    /// `turn_timeout` of the supervisor is `None` (D91).
    TurnTimeout,
}

/// Where a hook ran when it panicked.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HookPoint {
    /// `Hook::checkpoint`.
    Checkpoint,
    /// `Hook::before_model`.
    BeforeModel,
    /// `Hook::checkpoint(BeforeTool)`.
    BeforeTool,
    /// `Hook::after_tool`.
    AfterTool,
}

/// An app seam of the tool path that panicked and was failed closed (D90).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ToolSeam {
    /// `Tool::spec` or `Tool::traits`.
    ToolSpec,
    /// `Tool::call`.
    ToolCall,
    /// `ToolPolicy::visible`.
    Visible,
    /// `ToolPolicy::skill_visible` or `unlock_for_skill`.
    SkillGate,
    /// `ToolPolicy::check`.
    Check,
    /// `Approver::decide`.
    Approver,
    /// `ToolSource::list`.
    SourceList,
    /// `ToolSource::get`.
    SourceGet,
}

/// Which re-count found the request over the limit (D89).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Recount {
    /// After `Hook::before_model`.
    AfterHook,
    /// After the origin permit was granted.
    AfterPermit,
}

/// The model id as a log field: control characters removed and capped at 64 bytes, like every echoed name.
fn model_label(info: &ModelInfo) -> String {
    echo(&info.model_id)
}

fn origin_label(info: &ModelInfo) -> String {
    info.origin.as_ref().map(origin_of).unwrap_or_default()
}

/// The fixed text for an origin that is not `http` or `https`: such a URL may carry userinfo or a query.
pub(crate) const OPAQUE_ORIGIN: &str = "(non-http origin)";

/// `scheme://host:port` for an `http(s)` URL, and a fixed placeholder for anything else, so a hostile record
/// can never put userinfo, a path or a query into a log line or an event.
pub(crate) fn origin_of(url: &Url) -> String {
    if !matches!(url.scheme(), "http" | "https") {
        return OPAQUE_ORIGIN.to_owned();
    }
    let host = url.host_str().unwrap_or("");
    match url.port_or_known_default() {
        Some(port) => format!("{}://{}:{}", url.scheme(), host, port),
        None => format!("{}://{}", url.scheme(), host),
    }
}

/// A fixed word for an error class (D105: no `Debug` or `Display` of a value in an event).
fn error_kind_code(kind: ErrorKind) -> &'static str {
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

/// A fixed word for a skill's trust.
fn trust_code(trust: SkillTrust) -> &'static str {
    match trust {
        SkillTrust::Untrusted => "untrusted",
        SkillTrust::Trusted => "trusted",
    }
}

/// A fixed word for a seam.
fn seam_code(seam: Seam) -> &'static str {
    match seam {
        Seam::PromptSource => "prompt_source",
        Seam::ContextManager => "context_manager",
        _ => "other",
    }
}

/// A fixed word for an unset limit.
fn unbounded_code(which: Unbounded) -> &'static str {
    match which {
        Unbounded::ToolTimeout => "tool_timeout",
        Unbounded::MaxToolTimeout => "max_tool_timeout",
        Unbounded::ApprovalTimeout => "approval_timeout",
        Unbounded::Deadline => "deadline",
        Unbounded::TurnTimeout => "turn_timeout",
    }
}

/// The turn id as it is logged: a stored id comes from a file or a third-party store and is not validated where
/// it is read, so it is logged only when it is a plain id (1 to 64 letters, digits, `_ - . :`), else as a fixed
/// word. Generated ids always pass.
fn turn_label(turn: &TurnId) -> &str {
    if CallId::of(turn.as_str()).is_some() {
        turn.as_str()
    } else {
        "invalid-turn-id"
    }
}

/// The turn began (DEBUG).
pub(crate) fn turn_started(turn: &TurnId, session: Option<&SessionId>, model: &ModelInfo) {
    tracing::debug!(
        target: "llm_discovery_agent::turn",
        turn_id = turn_label(turn),
        session_id = session.map(SessionId::as_str).unwrap_or(""),
        model = model_label(model).as_str(),
        origin = origin_label(model).as_str(),
        "turn started"
    );
}

/// The turn ended (INFO).
pub(crate) fn turn_end(
    turn: &TurnId,
    stop: StopCode,
    steps: u32,
    elapsed: Duration,
    usage: &UsageTotals,
) {
    tracing::info!(
        target: "llm_discovery_agent::turn",
        turn_id = turn_label(turn),
        stop = stop.as_str(),
        steps,
        elapsed_ms = u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX),
        input_tokens = usage.input_tokens,
        output_tokens = usage.output_tokens,
        model_calls = usage.model_calls,
        tool_calls = usage.tool_calls,
        "turn end"
    );
}

/// A step began (DEBUG).
pub(crate) fn step_started(index: u32, attempt: u32, model: &ModelInfo) {
    tracing::debug!(
        target: "llm_discovery_agent::step",
        index,
        attempt,
        model = model_label(model).as_str(),
        "step started"
    );
}

/// A tool call ended (DEBUG). `tool` and `call_id` are there when the model's call named a valid tool and a
/// plain id, `None` for any other text: a name or an id the model made up is not logged.
pub(crate) fn tool_finished(
    tool: Option<&ToolName>,
    call_id: Option<&CallId>,
    ok: bool,
    elapsed: Duration,
) {
    tracing::debug!(
        target: "llm_discovery_agent::tool",
        tool = tool.map_or("", ToolName::as_str),
        call_id = call_id.map_or("", CallId::as_str),
        ok,
        elapsed_ms = u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX),
        "tool finished"
    );
}

/// Skills were chosen for the turn (DEBUG): counts only.
pub(crate) fn skills_selected(catalogue: usize, always: usize) {
    tracing::debug!(target: "llm_discovery_agent::skill", catalogue, always, "skills selected");
}

/// A skill was hidden (DEBUG): the name and the reason code.
pub(crate) fn skill_hidden(name: &SkillName, reason: &SkillHiddenReason) {
    let code = match reason {
        SkillHiddenReason::MissingTool { .. } => "missing_tool",
        SkillHiddenReason::ToolHidden { .. } => "tool_hidden",
        _ => "policy_hidden",
    };
    tracing::debug!(target: "llm_discovery_agent::skill", skill = name.as_str(), reason = code, "skill hidden");
}

/// A skill body was loaded (DEBUG): the name and the trust.
pub(crate) fn skill_loaded(name: &SkillName, trust: SkillTrust) {
    tracing::debug!(target: "llm_discovery_agent::skill", skill = name.as_str(), trust = trust_code(trust), "skill loaded");
}

/// A listed skill failed validation (WARN).
pub(crate) fn skill_rejected(error: SkillErrorCode) {
    tracing::warn!(target: "llm_discovery_agent::skill", error = error.as_str(), "skill rejected");
}

/// An untrusted always-loaded skill became a catalogue entry (WARN).
pub(crate) fn skill_demoted(name: &SkillName) {
    tracing::warn!(target: "llm_discovery_agent::skill", skill = name.as_str(), "skill demoted");
}

/// The fit dropped an always-loaded skill's body and the skill cannot be offered as a catalogue entry, because
/// the loader is hidden (WARN). The skill is gone for the turn.
pub(crate) fn skill_body_dropped(name: &SkillName) {
    tracing::warn!(target: "llm_discovery_agent::skill", skill = name.as_str(), "skill body dropped with no loader to reload it");
}

/// The catalogue was trimmed to fit (WARN): counts only.
pub(crate) fn catalogue_trimmed(trim: &CatalogueTrim) {
    tracing::warn!(
        target: "llm_discovery_agent::skill",
        triggers_dropped = trim.triggers_dropped,
        descriptions_trimmed = trim.descriptions_trimmed,
        dropped = trim.dropped.len(),
        "catalogue trimmed"
    );
}

/// The server saw far fewer tokens than the estimate (WARN).
pub(crate) fn prompt_truncated(estimated: u64, reported: u64) {
    tracing::warn!(target: "llm_discovery_agent::context", estimated, reported, "prompt truncated by the server");
}

/// A model's window is a guess (WARN).
pub(crate) fn window_assumed(model: &ModelInfo, window: u64) {
    tracing::warn!(target: "llm_discovery_agent::context", model = model_label(model).as_str(), window, "window assumed");
}

/// A summary call failed (WARN): the error class only.
pub(crate) fn summary_failed(kind: ErrorKind) {
    tracing::warn!(target: "llm_discovery_agent::context", kind = error_kind_code(kind), "summary failed");
}

/// A reload of a session failed, so the cached state is used and stays stale (WARN). No error text: a store
/// error can name a path.
pub(crate) fn session_reload_failed() {
    tracing::warn!(target: "llm_discovery_agent::store", "a session reload failed; the cached state is used");
}

/// A blocking session call returned its fallback because the call could not run (WARN): the private runtime
/// is unavailable, the call came from inside it, or a stale session could not be reloaded. D99 fixes these
/// signatures, so the fallback is an empty or cached value; this is the only trace.
pub(crate) fn blocking_fallback(call: FallbackCall) {
    let call = match call {
        FallbackCall::History => "history",
        FallbackCall::State => "state",
    };
    tracing::warn!(target: "llm_discovery_agent::store", call, "a blocking session call could not run; a fallback value is returned");
}

/// The blocking session call that returned its fallback.
#[derive(Debug, Clone, Copy)]
#[cfg_attr(not(feature = "blocking"), allow(dead_code))] // only the blocking API asks for it
pub(crate) enum FallbackCall {
    /// `Session::history`.
    History,
    /// `Session::state`.
    State,
}

/// A load found something to repair or skip (WARN): counts and flags.
pub(crate) fn load_report_not_clean(report: &LoadReport) {
    tracing::warn!(
        target: "llm_discovery_agent::store",
        torn_tail = report.torn_tail,
        skipped = report.skipped.len(),
        gaps = report.gaps.len(),
        orphans = report.orphans.len(),
        head_recovered = report.head_recovered,
        closed_open_turn = report.closed_open_turn,
        "store load was not clean"
    );
}

/// The file store could not delete an old generation after a committed switch (WARN). It stays on disk.
#[cfg(feature = "file-store")]
pub(crate) fn store_cleanup_failed(generation: u32) {
    tracing::warn!(target: "llm_discovery_agent::store", generation, "old generation not deleted");
}

/// `FileStore::list` skipped a session whose head file could not be used (WARN).
#[cfg(feature = "file-store")]
pub(crate) fn store_head_skipped() {
    tracing::warn!(target: "llm_discovery_agent::store", "a session head was skipped by list");
}

/// An open turn was closed with a recovery `TurnEnd` (WARN).
pub(crate) fn recovered_open_turn(turn: &TurnId) {
    tracing::warn!(target: "llm_discovery_agent::store", turn_id = turn_label(turn), "open turn recovered");
}

/// The loop moved to another model (WARN).
pub(crate) fn fallback(from: &ModelInfo, to: &ModelInfo, kind: ErrorKind) {
    tracing::warn!(
        target: "llm_discovery_agent::pool",
        from = model_label(from).as_str(),
        to = model_label(to).as_str(),
        kind = error_kind_code(kind),
        "fallback"
    );
}

/// A refreshed record was rejected (WARN): the origin only.
pub(crate) fn record_rejected(origin: &Url) {
    tracing::warn!(target: "llm_discovery_agent::pool", origin = origin_of(origin).as_str(), "record rejected");
}

/// A refreshed record became a quarantined slot (WARN): the origin only.
pub(crate) fn record_quarantined(origin: &Url) {
    tracing::warn!(target: "llm_discovery_agent::pool", origin = origin_of(origin).as_str(), "record quarantined");
}

/// The app's selector returned no usable index, so the built-in ranking is used (DEBUG).
pub(crate) fn selector_declined() {
    tracing::debug!(target: "llm_discovery_agent::pool", "selector gave no ranking, using the built-in order");
}

/// A key is attached to a non-loopback `http` origin, so it travels in clear text (WARN, once per origin):
/// the origin only.
pub(crate) fn key_in_clear_text(origin: &Url) {
    tracing::warn!(target: "llm_discovery_agent::pool", origin = origin_of(origin).as_str(), "api key sent over plain http");
}

/// A refresh ended without records because it timed out or was cancelled (DEBUG).
pub(crate) fn refresh_cut_short(cancelled: bool) {
    tracing::debug!(target: "llm_discovery_agent::pool", cancelled, "record refresh ended early");
}

/// A record was refused because the pool is full (WARN): the origin only.
pub(crate) fn record_refused_full(origin: &Url) {
    tracing::warn!(target: "llm_discovery_agent::pool", origin = origin_of(origin).as_str(), "record refused, the pool is full");
}

/// A panic in app code was caught at a seam (WARN).
pub(crate) fn panic_caught(seam: Seam) {
    tracing::warn!(target: "llm_discovery_agent::turn", seam = seam_code(seam), "panic caught at a seam");
}

/// A hook panicked and the turn was stopped (WARN). The payload is never logged.
pub(crate) fn hook_panicked(at: HookPoint) {
    let point = match at {
        HookPoint::Checkpoint => "checkpoint",
        HookPoint::BeforeModel => "before_model",
        HookPoint::BeforeTool => "before_tool",
        HookPoint::AfterTool => "after_tool",
    };
    tracing::warn!(target: "llm_discovery_agent::turn", hook = point, "hook panicked");
}

/// An app seam of the tool path panicked and failed closed (WARN). The payload is never logged (D90).
pub(crate) fn tool_seam_panicked(seam: ToolSeam) {
    let name = match seam {
        ToolSeam::ToolSpec => "tool_spec",
        ToolSeam::ToolCall => "tool_call",
        ToolSeam::Visible => "visible",
        ToolSeam::SkillGate => "skill_gate",
        ToolSeam::Check => "check",
        ToolSeam::Approver => "approver",
        ToolSeam::SourceList => "source_list",
        ToolSeam::SourceGet => "source_get",
    };
    tracing::warn!(target: "llm_discovery_agent::tool", seam = name, "panic caught at a tool seam");
}

/// An app seam of the pool that panicked (D90).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PoolSeam {
    /// `ModelSelector::rank`.
    Selector,
    /// `RecordSource::refresh`.
    RecordSource,
}

/// A panic in an app seam of the pool was caught (WARN); the payload is never logged.
pub(crate) fn pool_seam_panicked(seam: PoolSeam) {
    let name = match seam {
        PoolSeam::Selector => "selector",
        PoolSeam::RecordSource => "record_source",
    };
    tracing::warn!(target: "llm_discovery_agent::pool", seam = name, "panic caught at a pool seam");
}

/// The request was over the model's limit after a re-count and was not sent (WARN).
#[cfg(feature = "context")]
pub(crate) fn request_over_limit(phase: Recount) {
    let name = match phase {
        Recount::AfterHook => "after_hook",
        Recount::AfterPermit => "after_permit",
    };
    tracing::warn!(target: "llm_discovery_agent::context", phase = name, "request over the limit after a re-count");
}

/// A token counter panicked and the heuristic was used for that call (WARN).
#[cfg(feature = "context")]
pub(crate) fn counter_panicked() {
    tracing::warn!(target: "llm_discovery_agent::context", "token counter panicked");
}

/// The server cannot count tokens, so the slot stays on the heuristic (DEBUG).
#[cfg(feature = "context")]
pub(crate) fn count_unsupported() {
    tracing::debug!(
        target: "llm_discovery_agent::context",
        "the server cannot count tokens; using the heuristic for this slot"
    );
}

/// The server's token count failed, so the slot uses the heuristic for a while (DEBUG). No error text.
#[cfg(feature = "context")]
pub(crate) fn count_failed() {
    tracing::debug!(
        target: "llm_discovery_agent::context",
        "the server's token count failed; using the heuristic for 60 s"
    );
}

/// The summary stage was skipped because `max_model_calls` leaves no room for it (DEBUG).
#[cfg(feature = "context")]
pub(crate) fn summary_skipped_no_budget() {
    tracing::debug!(target: "llm_discovery_agent::context", "summary skipped: no model call left in the budget");
}

/// Why the summary stage stopped.
#[cfg(feature = "context")]
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SummaryCause {
    /// No model in the pool meets the summary's needs.
    NoModel,
    /// Not even the smallest cut fits the summarizer's input room.
    TooLarge,
    /// The pool is closed.
    PoolClosed,
    /// The summary call timed out.
    Timeout,
    /// The model answered with nothing.
    Empty,
    /// The summary could not be committed to the store.
    Commit,
}

/// The summary stage failed, and stage 3 and the cool-down follow (WARN). The cause is a fixed code, never text
/// from the model or the store.
#[cfg(feature = "context")]
pub(crate) fn summary_stopped(cause: SummaryCause) {
    let code = match cause {
        SummaryCause::NoModel => "no_model",
        SummaryCause::TooLarge => "too_large",
        SummaryCause::PoolClosed => "pool_closed",
        SummaryCause::Timeout => "timeout",
        SummaryCause::Empty => "empty",
        SummaryCause::Commit => "commit",
    };
    tracing::warn!(target: "llm_discovery_agent::context", cause = code, "summary failed");
}

/// A summary was committed (INFO): sizes only.
#[cfg(feature = "context")]
pub(crate) fn summary_committed(folded: u32, partial: bool) {
    tracing::info!(target: "llm_discovery_agent::context", folded, partial, "summary committed");
}

/// A limit was left off at build time (WARN).
pub(crate) fn unbounded(which: Unbounded) {
    tracing::warn!(target: "llm_discovery_agent::turn", limit = unbounded_code(which), "no limit set");
}

/// `trust_tool_hints(false)` is set: a tool's own approval mark no longer forces a question (WARN, D78).
pub(crate) fn tool_hints_untrusted() {
    tracing::warn!(
        target: "llm_discovery_agent::tool",
        "tool approval hints are not trusted; the policy alone decides"
    );
}

/// A loaded skill requires a tool that is not offered this step: a typo, or a source tool that is not listed
/// (DEBUG). The name was validated when the skill was built, and is echoed all the same.
pub(crate) fn skill_tool_missing(tool: &ToolName) {
    tracing::debug!(
        target: "llm_discovery_agent::tool",
        tool = echo(tool.as_str()).as_str(),
        "a loaded skill requires a tool that is not available"
    );
}

/// A call needed approval and the agent has no approver (DEBUG). An agent built with `inherit_approver` that runs
/// at the top level has no parent to inherit from, which is the usual cause.
pub(crate) fn no_approver() {
    tracing::debug!(
        target: "llm_discovery_agent::tool",
        "a call needs approval and no approver is set; with inherit_approver, a top-level run has no parent approver"
    );
}

/// A supervised turn was detached because its consumer stalled (WARN).
pub(crate) fn consumer_detached(turn: &TurnId) {
    tracing::warn!(target: "llm_discovery_agent::supervisor", turn_id = turn_label(turn), "consumer detached");
}

/// The watchdog cancelled a turn that ran past `turn_timeout` (WARN).
pub(crate) fn watchdog_cancelled(turn: &TurnId) {
    tracing::warn!(target: "llm_discovery_agent::supervisor", turn_id = turn_label(turn), "turn timed out; cancelled");
}

/// The watchdog aborted a turn that ignored its cancel for the whole grace period (WARN).
pub(crate) fn watchdog_aborted(turn: &TurnId) {
    tracing::warn!(target: "llm_discovery_agent::supervisor", turn_id = turn_label(turn), "turn ignored the cancel; aborted");
}

/// A panic escaped a turn (layer 3, D90). The payload is never logged (WARN).
pub(crate) fn turn_panicked(turn: &TurnId) {
    tracing::warn!(target: "llm_discovery_agent::supervisor", turn_id = turn_label(turn), "turn panicked");
}

/// The supervisor could not write the closing `TurnEnd` of a turn it stopped (WARN).
pub(crate) fn close_failed(turn: &TurnId) {
    tracing::warn!(target: "llm_discovery_agent::supervisor", turn_id = turn_label(turn), "could not close the turn in the store");
}

/// The store did not answer within the grace period while the supervisor closed a turn (WARN). The lease is
/// released anyway; the next admission closes the turn (D84).
pub(crate) fn close_timed_out(turn: &TurnId) {
    tracing::warn!(target: "llm_discovery_agent::supervisor", turn_id = turn_label(turn), "the store did not answer in time while closing the turn");
}

/// Dropping a blocking `RunIter` did not see the turn released within the wait (WARN). The drop returns anyway;
/// the session may report busy for a moment longer.
#[cfg_attr(not(feature = "blocking"), allow(dead_code))]
pub(crate) fn release_wait_timed_out(turn: &TurnId) {
    tracing::warn!(target: "llm_discovery_agent::blocking", turn_id = turn_label(turn), "the turn was not released in time when its run was dropped");
}

/// A grant key's owner and kind, the only parts of it that are ever logged. Both match a fixed pattern when the
/// key is built (`GrantKey::new`); the value and the label are never logged.
fn key_parts(key: &GrantKey) -> (String, String) {
    (echo(key.owner()), echo(key.kind()))
}

/// A toolkit was loaded (INFO, §3.5). Counts only: `tokens` is what its schemas cost and `budget` the room.
pub(crate) fn toolkit_loaded(name: &ToolkitName, via: &LoadVia, tokens: u64, budget: u64) {
    let via = match via {
        LoadVia::Model => "model",
        LoadVia::Skill { .. } => "skill",
        LoadVia::Restored => "restored",
        LoadVia::Preload => "preload",
        #[allow(unreachable_patterns)]
        _ => "other",
    };
    tracing::info!(
        target: "llm_discovery_agent::toolkit",
        toolkit = name.as_str(),
        via,
        tokens,
        budget,
        "toolkit loaded"
    );
}

/// A loaded toolkit was unloaded to make room (INFO). The name only.
pub(crate) fn toolkit_evicted(name: &ToolkitName, reason: UnloadReason) {
    let reason = match reason {
        UnloadReason::Evicted => "evicted",
        #[allow(unreachable_patterns)]
        _ => "other",
    };
    tracing::info!(
        target: "llm_discovery_agent::toolkit",
        toolkit = name.as_str(),
        reason,
        "toolkit unloaded"
    );
}

/// A saved toolkit was dropped at restore (WARN, D270).
pub(crate) fn toolkit_dropped(name: &ToolkitName, reason: ToolkitDropReason) {
    let reason = match reason {
        ToolkitDropReason::Unregistered => "unregistered",
        ToolkitDropReason::Hidden => "hidden",
        ToolkitDropReason::NeedsApproval => "needs_approval",
        #[allow(unreachable_patterns)]
        _ => "other",
    };
    tracing::warn!(
        target: "llm_discovery_agent::toolkit",
        toolkit = name.as_str(),
        reason,
        "saved toolkit dropped"
    );
}

/// The model called a tool of a toolkit that is not loaded (DEBUG, D241). `same_step` is a call made in the same
/// step as the load that would have made it available. The tool name is the model's text and is not logged.
pub(crate) fn toolkit_not_loaded(same_step: bool) {
    tracing::debug!(
        target: "llm_discovery_agent::toolkit",
        same_step,
        "a call named a tool of a toolkit that is not loaded"
    );
}

/// A toolkit costs more than the room for it (WARN, D257), at `build()` when the window is known, and at a turn.
pub(crate) fn toolkit_too_large(name: &ToolkitName, tokens: u64, room: u64) {
    tracing::warn!(
        target: "llm_discovery_agent::toolkit",
        toolkit = name.as_str(),
        tokens,
        room,
        "toolkit is larger than the room for tool schemas"
    );
}

/// The catalogue was searched (DEBUG). `fallback` is true when the app's search failed and word matching
/// answered. The query is never logged.
pub(crate) fn catalogue_searched(hits: usize, fallback: bool) {
    tracing::debug!(
        target: "llm_discovery_agent::toolkit",
        hits = u64::try_from(hits).unwrap_or(u64::MAX),
        fallback,
        "catalogue searched"
    );
}

/// A grant was recorded (INFO). Scope, owner, kind and whether the sink kept it; never the value or the label.
pub(crate) fn grant_recorded(scope: GrantScope, key: &GrantKey, saved: bool) {
    let (owner, kind) = key_parts(key);
    tracing::info!(
        target: "llm_discovery_agent::grant",
        scope = scope.label(),
        owner = owner.as_str(),
        kind = kind.as_str(),
        saved,
        "grant recorded"
    );
}

/// A call was admitted by a grant (DEBUG).
pub(crate) fn grant_used(scope: GrantScope, key: &GrantKey) {
    let (owner, kind) = key_parts(key);
    tracing::debug!(
        target: "llm_discovery_agent::grant",
        scope = scope.label(),
        owner = owner.as_str(),
        kind = kind.as_str(),
        "grant used"
    );
}

/// A grant was revoked (INFO).
pub(crate) fn grant_revoked(scope: GrantScope, key: &GrantKey, reason: RevokeReason, saved: bool) {
    let (owner, kind) = key_parts(key);
    let reason = match reason {
        RevokeReason::Revoked => "revoked",
        RevokeReason::Cap => "cap",
        RevokeReason::Rekeyed => "rekeyed",
        RevokeReason::Replaced => "replaced",
        #[allow(unreachable_patterns)]
        _ => "other",
    };
    tracing::info!(
        target: "llm_discovery_agent::grant",
        scope = scope.label(),
        owner = owner.as_str(),
        kind = kind.as_str(),
        reason,
        saved,
        "grant revoked"
    );
}

/// Seeded grants were imported (INFO). Counts only.
pub(crate) fn grant_imported(accepted: usize, refused: usize) {
    tracing::info!(
        target: "llm_discovery_agent::grant",
        accepted = u64::try_from(accepted).unwrap_or(u64::MAX),
        refused = u64::try_from(refused).unwrap_or(u64::MAX),
        "grants imported"
    );
}

/// A scope the tool or the policy does not allow was asked for, and the approval was narrowed (WARN).
pub(crate) fn grant_scope_refused(scope: GrantScope) {
    tracing::warn!(
        target: "llm_discovery_agent::grant",
        scope = scope.label(),
        "a grant scope was refused"
    );
}

/// A policy's `AskDetail` was refused (WARN). The reason is fixed text kept in `Warning::DetailRefused`.
pub(crate) fn detail_refused() {
    tracing::warn!(
        target: "llm_discovery_agent::grant",
        "an approval detail was refused and the call asks without it"
    );
}

/// The agent's session store reports no location, or its location cannot be protected (WARN, P-SEC-M2). The fs
/// tools cannot keep a file tool away from the session files. Logged once per agent.
#[cfg_attr(not(feature = "fs-tools"), allow(dead_code))]
pub(crate) fn fs_store_unprotected() {
    tracing::warn!(
        target: "llm_discovery_agent::fs",
        "the session store has no location the fs tools can protect; its files are not guarded from file tools"
    );
}

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::{Arc, Mutex};

    use tracing_subscriber_shim::{Capture, with_default};

    use super::*;
    use crate::outcome::StopReason;
    use crate::skill::SkillError;

    /// Prints a test's own note, such as a timing log or why a row was skipped, to stderr. Tests outside this
    /// file call this and print nothing themselves (D105). It is never compiled outside tests, and only the
    /// `fs-sandbox` tests call it.
    #[cfg(feature = "fs-sandbox")]
    pub(crate) fn note(text: &str) {
        eprintln!("{text}");
    }

    /// A minimal capturing subscriber, so the guard test does not need a dev-dependency.
    pub(crate) mod tracing_subscriber_shim {
        use std::fmt::Write as _;
        use std::sync::{Arc, Mutex};

        use tracing::field::{Field, Visit};
        use tracing::span::{Attributes, Id, Record};
        use tracing::subscriber::Interest;
        use tracing::{Event, Metadata, Subscriber};

        /// Re-exported so that tests outside this file need no `tracing` import (D105).
        pub(crate) use tracing::subscriber::DefaultGuard;

        /// A global subscriber that records nothing and is interested in everything. Without one, a callsite
        /// first reached on a thread with no subscriber can be cached as disabled while a parallel test is
        /// installing its own, and that test then sees no event. With one, no callsite is ever disabled, and
        /// the scoped subscribers decide.
        struct Quiet;

        impl Subscriber for Quiet {
            fn register_callsite(&self, _: &'static Metadata<'static>) -> Interest {
                Interest::sometimes()
            }

            fn enabled(&self, _: &Metadata<'_>) -> bool {
                true
            }

            fn new_span(&self, _: &Attributes<'_>) -> Id {
                Id::from_u64(1)
            }

            fn record(&self, _: &Id, _: &Record<'_>) {}

            fn record_follows_from(&self, _: &Id, _: &Id) {}

            fn event(&self, _: &Event<'_>) {}

            fn enter(&self, _: &Id) {}

            fn exit(&self, _: &Id) {}
        }

        fn install_quiet() {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                // another global subscriber is fine too: it only has to exist
                let _ = tracing::subscriber::set_global_default(Quiet);
            });
        }

        /// Runs `f` with `sink` as this thread's subscriber.
        pub(crate) fn with_default<T>(sink: Capture, f: impl FnOnce() -> T) -> T {
            install_quiet();
            tracing::subscriber::with_default(sink, f)
        }

        /// Makes `sink` this thread's subscriber until the guard drops.
        pub(crate) fn set_default(sink: Capture) -> DefaultGuard {
            install_quiet();
            tracing::subscriber::set_default(sink)
        }

        #[derive(Clone, Default)]
        pub(crate) struct Capture {
            pub(crate) lines: Arc<Mutex<Vec<String>>>,
        }

        struct Fields(String);

        impl Visit for Fields {
            fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
                let _ = write!(self.0, "{}={:?} ", field.name(), value);
            }

            // Raw, not `Debug`: a quoted string would hide a control character as `\n`, and the tests that
            // check for control characters would pass whatever the code does.
            fn record_str(&mut self, field: &Field, value: &str) {
                let _ = write!(self.0, "{}={} ", field.name(), value);
            }
        }

        impl Subscriber for Capture {
            // Never cached: tests run in parallel with a scoped subscriber each, and a callsite whose interest was
            // first computed on a thread with no subscriber would otherwise stay silent for the others.
            fn register_callsite(&self, _: &'static Metadata<'static>) -> Interest {
                Interest::sometimes()
            }

            fn enabled(&self, _: &Metadata<'_>) -> bool {
                true
            }

            fn new_span(&self, _: &Attributes<'_>) -> Id {
                Id::from_u64(1)
            }

            fn record(&self, _: &Id, _: &Record<'_>) {}

            fn record_follows_from(&self, _: &Id, _: &Id) {}

            fn event(&self, event: &Event<'_>) {
                let mut fields = Fields(String::new());
                event.record(&mut fields);
                let line = format!(
                    "{} {} {}",
                    event.metadata().level(),
                    event.metadata().target(),
                    fields.0
                );
                self.lines.lock().unwrap().push(line);
            }

            fn enter(&self, _: &Id) {}

            fn exit(&self, _: &Id) {}
        }
    }

    fn capture(f: impl FnOnce()) -> Vec<String> {
        let sink = Capture::default();
        let lines = Arc::clone(&sink.lines);
        with_default(sink, f);
        lines.lock().unwrap().clone()
    }

    #[test]
    fn every_function_logs_without_content_and_with_its_target() {
        let hostile = ModelInfo::new("m\u{1b}[31mx");
        let tool = ToolName::new("tool").unwrap();
        let name = SkillName::new("s").unwrap();
        let url = Url::parse("http://host.example:8080/path?q=SECRET").unwrap();
        let turn = TurnId::generate();
        let lines = capture(|| {
            turn_started(&turn, None, &hostile);
            turn_end(
                &turn,
                StopReason::Completed.code(),
                2,
                Duration::from_millis(5),
                &UsageTotals::default(),
            );
            step_started(0, 1, &hostile);
            tool_finished(
                Some(&tool),
                CallId::of("call_1").as_ref(),
                true,
                Duration::ZERO,
            );
            tool_finished(None, None, false, Duration::ZERO);
            skills_selected(3, 1);
            skill_hidden(&name, &SkillHiddenReason::PolicyHidden);
            skill_hidden(
                &name,
                &SkillHiddenReason::MissingTool {
                    tool: ToolName::new("t").unwrap(),
                },
            );
            skill_loaded(&name, SkillTrust::Trusted);
            skill_rejected(SkillError::duplicate(&name).code());
            skill_demoted(&name);
            catalogue_trimmed(&CatalogueTrim::default());
            prompt_truncated(10, 1);
            window_assumed(&hostile, 4096);
            summary_failed(ErrorKind::Timeout);
            load_report_not_clean(&LoadReport::new());
            blocking_fallback(FallbackCall::History);
            recovered_open_turn(&turn);
            fallback(&hostile, &hostile, ErrorKind::Server);
            record_rejected(&url);
            record_quarantined(&url);
            key_in_clear_text(&url);
            refresh_cut_short(true);
            record_refused_full(&url);
            record_rejected(&Url::parse("foo://u:p@h/?k=v").unwrap());
            panic_caught(Seam::PromptSource);
            unbounded(Unbounded::ToolTimeout);
            unbounded(Unbounded::ApprovalTimeout);
            unbounded(Unbounded::Deadline);
            consumer_detached(&turn);
        });
        assert_eq!(lines.len(), 30, "{lines:#?}");
        let all = lines.join("\n");
        assert!(!all.contains("u:p") && !all.contains("k=v"), "{all}");
        assert!(
            !all.contains('\u{1b}') && !all.contains('\u{202e}'),
            "control characters reached a log line"
        );
        assert!(!all.contains("SECRET"), "content reached a log line");
        assert!(
            all.contains("llm_discovery_agent::turn") && all.contains("llm_discovery_agent::store")
        );
        assert!(all.contains("http://host.example:8080") && !all.contains("/path"));
        assert!(lines.iter().any(|l| l.starts_with("INFO ")));
        assert!(lines.iter().filter(|l| l.starts_with("WARN ")).count() >= 12);
        let _ = Mutex::new(());
    }

    /// T11 (4.4-A6): every function of the §8 set is called, and each one logs. The names come from the source,
    /// so a function added without a call here fails the test.
    #[test]
    fn every_obs_function_is_called_once_and_logs() {
        let model = ModelInfo::new("m");
        let name = SkillName::new("s").unwrap();
        let tool = ToolName::new("t").unwrap();
        let url = Url::parse("http://host.example:8080/").unwrap();
        let turn = TurnId::generate();
        let report = LoadReport::new();
        let trim = CatalogueTrim::default();
        let error = SkillError::duplicate(&name).code();
        let kit = ToolkitName::new("fs").unwrap();
        let key = GrantKey::new("fs", "dir", "/secret/value").unwrap();

        type Call<'a> = (&'static str, Box<dyn Fn() + 'a>);

        struct Calls<'a>(Vec<Call<'a>>);

        impl<'a> Calls<'a> {
            fn add(&mut self, label: &'static str, f: Box<dyn Fn() + 'a>) {
                self.0.push((label, f));
            }
        }

        let mut calls = Calls(Vec::new());
        calls.add(
            "turn_started",
            Box::new(|| turn_started(&turn, None, &model)),
        );
        calls.add(
            "turn_end",
            Box::new(|| {
                turn_end(
                    &turn,
                    StopReason::Completed.code(),
                    1,
                    Duration::ZERO,
                    &UsageTotals::default(),
                );
            }),
        );
        calls.add("step_started", Box::new(|| step_started(0, 1, &model)));
        calls.add(
            "tool_finished",
            Box::new(|| {
                tool_finished(Some(&tool), CallId::of("c1").as_ref(), true, Duration::ZERO);
            }),
        );
        calls.add("skills_selected", Box::new(|| skills_selected(1, 1)));
        calls.add(
            "skill_hidden",
            Box::new(|| skill_hidden(&name, &SkillHiddenReason::PolicyHidden)),
        );
        calls.add(
            "skill_loaded",
            Box::new(|| skill_loaded(&name, SkillTrust::Trusted)),
        );
        calls.add("skill_rejected", Box::new(|| skill_rejected(error)));
        calls.add("skill_demoted", Box::new(|| skill_demoted(&name)));
        calls.add("skill_body_dropped", Box::new(|| skill_body_dropped(&name)));
        calls.add("catalogue_trimmed", Box::new(|| catalogue_trimmed(&trim)));
        calls.add("prompt_truncated", Box::new(|| prompt_truncated(2, 1)));
        calls.add("window_assumed", Box::new(|| window_assumed(&model, 4096)));
        calls.add(
            "summary_failed",
            Box::new(|| summary_failed(ErrorKind::Timeout)),
        );
        calls.add(
            "load_report_not_clean",
            Box::new(|| load_report_not_clean(&report)),
        );
        #[cfg(feature = "file-store")]
        calls.add("store_cleanup_failed", Box::new(|| store_cleanup_failed(2)));
        #[cfg(feature = "file-store")]
        calls.add("store_head_skipped", Box::new(store_head_skipped));
        calls.add(
            "recovered_open_turn",
            Box::new(|| recovered_open_turn(&turn)),
        );
        calls.add(
            "fallback",
            Box::new(|| fallback(&model, &model, ErrorKind::Server)),
        );
        calls.add("record_rejected", Box::new(|| record_rejected(&url)));
        calls.add("record_quarantined", Box::new(|| record_quarantined(&url)));
        calls.add("selector_declined", Box::new(selector_declined));
        calls.add("key_in_clear_text", Box::new(|| key_in_clear_text(&url)));
        calls.add("refresh_cut_short", Box::new(|| refresh_cut_short(false)));
        calls.add(
            "record_refused_full",
            Box::new(|| record_refused_full(&url)),
        );
        calls.add(
            "panic_caught",
            Box::new(|| panic_caught(Seam::ContextManager)),
        );
        calls.add(
            "hook_panicked",
            Box::new(|| hook_panicked(HookPoint::Checkpoint)),
        );
        calls.add(
            "tool_seam_panicked",
            Box::new(|| tool_seam_panicked(ToolSeam::Check)),
        );
        calls.add(
            "pool_seam_panicked",
            Box::new(|| pool_seam_panicked(PoolSeam::Selector)),
        );
        #[cfg(feature = "context")]
        {
            calls.add(
                "request_over_limit",
                Box::new(|| request_over_limit(Recount::AfterHook)),
            );
            calls.add("counter_panicked", Box::new(counter_panicked));
            calls.add("count_unsupported", Box::new(count_unsupported));
            calls.add("count_failed", Box::new(count_failed));
            calls.add(
                "summary_skipped_no_budget",
                Box::new(summary_skipped_no_budget),
            );
            calls.add(
                "summary_stopped",
                Box::new(|| summary_stopped(SummaryCause::Timeout)),
            );
            calls.add(
                "summary_committed",
                Box::new(|| summary_committed(3, false)),
            );
        }
        calls.add("unbounded", Box::new(|| unbounded(Unbounded::Deadline)));
        calls.add("tool_hints_untrusted", Box::new(tool_hints_untrusted));
        calls.add("skill_tool_missing", Box::new(|| skill_tool_missing(&tool)));
        calls.add("no_approver", Box::new(no_approver));
        calls.add("consumer_detached", Box::new(|| consumer_detached(&turn)));
        calls.add("watchdog_cancelled", Box::new(|| watchdog_cancelled(&turn)));
        calls.add("watchdog_aborted", Box::new(|| watchdog_aborted(&turn)));
        calls.add("turn_panicked", Box::new(|| turn_panicked(&turn)));
        calls.add("close_failed", Box::new(|| close_failed(&turn)));
        calls.add("close_timed_out", Box::new(|| close_timed_out(&turn)));
        calls.add(
            "release_wait_timed_out",
            Box::new(|| release_wait_timed_out(&turn)),
        );
        calls.add(
            "toolkit_loaded",
            Box::new(|| toolkit_loaded(&kit, &LoadVia::Model, 10, 100)),
        );
        calls.add(
            "toolkit_evicted",
            Box::new(|| toolkit_evicted(&kit, UnloadReason::Evicted)),
        );
        calls.add(
            "toolkit_dropped",
            Box::new(|| toolkit_dropped(&kit, ToolkitDropReason::Hidden)),
        );
        calls.add("toolkit_not_loaded", Box::new(|| toolkit_not_loaded(true)));
        calls.add(
            "toolkit_too_large",
            Box::new(|| toolkit_too_large(&kit, 500, 100)),
        );
        calls.add(
            "catalogue_searched",
            Box::new(|| catalogue_searched(3, false)),
        );
        calls.add(
            "grant_recorded",
            Box::new(|| grant_recorded(GrantScope::Session, &key, true)),
        );
        calls.add(
            "grant_used",
            Box::new(|| grant_used(GrantScope::Turn, &key)),
        );
        calls.add(
            "grant_revoked",
            Box::new(|| grant_revoked(GrantScope::Always, &key, RevokeReason::Cap, false)),
        );
        calls.add("grant_imported", Box::new(|| grant_imported(2, 1)));
        calls.add(
            "grant_scope_refused",
            Box::new(|| grant_scope_refused(GrantScope::Always)),
        );
        calls.add("detail_refused", Box::new(detail_refused));
        calls.add("fs_store_unprotected", Box::new(fs_store_unprotected));
        calls.add("session_reload_failed", Box::new(session_reload_failed));
        calls.add(
            "blocking_fallback",
            Box::new(|| blocking_fallback(FallbackCall::History)),
        );

        let calls = calls.0;
        for (label, f) in &calls {
            let lines = capture(f);
            assert!(!lines.is_empty(), "{label} logged nothing");
        }

        // the set in the source, less what this build leaves out and the one helper that does not log
        let source = include_str!("obs.rs");
        let production = source.split("#[cfg(test)]").next().unwrap();
        let mut declared: Vec<String> = Vec::new();
        let mut gated_off = false;
        for line in production.lines() {
            if line.starts_with("#[cfg(feature = \"file-store\")]") {
                gated_off = !cfg!(feature = "file-store");
            } else if line.starts_with("#[cfg(feature = \"context\")]") {
                gated_off = !cfg!(feature = "context");
            } else if let Some(rest) = line.strip_prefix("pub(crate) fn ") {
                let name = rest.split('(').next().unwrap_or("");
                if !gated_off && name != "origin_of" {
                    declared.push(name.to_owned());
                }
                gated_off = false;
            } else if !line.starts_with("///") && !line.starts_with("#[") {
                gated_off = false;
            }
        }
        declared.sort();
        let mut called: Vec<String> = calls.iter().map(|(label, _)| (*label).to_owned()).collect();
        called.sort();
        assert_eq!(
            declared, called,
            "an obs function is not called by this test"
        );
    }

    #[test]
    fn a_grant_line_names_scope_owner_and_kind_and_never_the_value() {
        let key = GrantKey::new("fs", "dir", "/very/private/place").unwrap();
        let lines = capture(|| {
            grant_recorded(GrantScope::Session, &key, true);
            grant_used(GrantScope::Turn, &key);
            grant_revoked(GrantScope::Always, &key, RevokeReason::Revoked, true);
        });
        assert_eq!(lines.len(), 3, "{lines:?}");
        for line in &lines {
            assert!(line.contains("owner=fs"), "{line}");
            assert!(line.contains("kind=dir"), "{line}");
            assert!(!line.contains("private"), "{line}");
        }
    }

    #[test]
    fn a_call_id_is_logged_only_when_it_is_plain() {
        for plain in ["call_1", "toolu_01A-b.c:d", &"x".repeat(64)] {
            assert!(CallId::of(plain).is_some(), "{plain}");
        }
        for odd in [
            "",
            "id\u{1b}[31m",
            "a b",
            "id\n",
            "SECRET=hunter2",
            "é",
            &"x".repeat(65),
        ] {
            assert!(CallId::of(odd).is_none(), "{odd:?}");
        }
        let lines = capture(|| {
            tool_finished(None, CallId::of("c-1").as_ref(), true, Duration::ZERO);
        });
        assert!(lines[0].contains("call_id=c-1"), "{lines:?}");
    }

    #[test]
    fn a_stored_turn_id_is_logged_only_when_it_is_plain() {
        // a turn id read back from a file or a third-party store is not validated where it is read
        let hostile =
            TurnId::from_string("t_1\n2026-01-01 ERROR forged line\u{1b}[31m token=SECRET-9");
        let overlong = TurnId::from_string("x".repeat(65));
        let lines = capture(|| {
            recovered_open_turn(&hostile);
            consumer_detached(&overlong);
            turn_started(&hostile, None, &ModelInfo::new("m"));
            recovered_open_turn(&TurnId::from_string("t_1700000000000_7"));
        });
        let all = lines.join("\n");
        for leaked in ["forged", "SECRET", "\u{1b}", "xxxxx"] {
            assert!(!all.contains(leaked), "{leaked:?} reached the log: {all}");
        }
        assert!(lines[0].contains("turn_id=invalid-turn-id"), "{lines:?}");
        assert!(lines[1].contains("turn_id=invalid-turn-id"), "{lines:?}");
        assert!(lines[2].contains("turn_id=invalid-turn-id"), "{lines:?}");
        assert!(
            lines[3].contains("turn_id=t_1700000000000_7"),
            "a plain id is kept: {lines:?}"
        );
        assert!(TurnId::generate().as_str().len() <= 64);
        assert_ne!(turn_label(&TurnId::generate()), "invalid-turn-id");
    }

    #[test]
    fn stop_codes_are_fixed_words() {
        assert_eq!(StopReason::Completed.code().as_str(), "completed");
        assert_eq!(
            StopReason::StepLimit { steps: 1 }.code().as_str(),
            "step_limit"
        );
    }
}
