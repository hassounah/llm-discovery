//! Helpers for tests of apps and of extension crates (TRD 4.1 `testing`).
//!
//! # Example
//!
//! ```
//! use llm_discovery_agent_core::testing::{skill, turn_context, ScriptedApprover};
//! use llm_discovery_agent_core::ApprovalDecision;
//!
//! let cx = turn_context(42_u32);
//! assert_eq!(*cx.app(), 42);
//! let approver = ScriptedApprover::new(vec![ApprovalDecision::approve()]);
//! assert!(approver.requests().is_empty());
//! assert_eq!(skill("review", "Check the diff.").name.as_str(), "review");
//! ```

use std::sync::{Arc, Mutex, PoisonError};

use llm_discovery::CancelToken;
use llm_discovery_client::{ChatRequest, ModelInfo};

use crate::agent::{RunContext, TurnContext};
use crate::event::{AgentEvent, Warning};
use crate::ids::{BoxFuture, TurnId};
use crate::outcome::RunOutcome;
use crate::policy::{
    ApprovalDecision, ApprovalRequest, Approver, Checkpoint, Grant, GrantsView, Hook, HookAction,
};
use crate::run::AgentRun;
use crate::skill::{Skill, SkillName, SkillTrust};
use crate::tool::{ToolContext, ToolExchange};

/// The text every unwritten tool answers with, so a test can tell a stub from a real failure.
#[must_use]
pub fn stub_not_implemented() -> &'static str {
    // STUB(0008): goes away with the last stub.
    "not implemented"
}

/// A turn context around `app`, at step 0 and depth 0, with a fresh cancel token and the model `test-model`.
#[must_use]
pub fn turn_context<C>(app: C) -> TurnContext<C> {
    TurnContext::new(
        Arc::new(app),
        TurnId::generate(),
        ModelInfo::new("test-model"),
        CancelToken::new(),
    )
}

/// A turn context like [`turn_context`], with `grants` as the live grants it reports (`TurnContext::grants`) and
/// `skills` as its active skills. For a policy or a tool test that reads either.
#[must_use]
pub fn turn_context_with<C>(
    app: C,
    grants: Vec<Grant>,
    skills: Vec<(SkillName, SkillTrust)>,
) -> TurnContext<C> {
    let held: Arc<[Grant]> = Arc::from(grants);
    turn_context(app)
        .with_grants_source(Arc::new(move || GrantsView::from_grants(Arc::clone(&held))))
        .with_active_skills(skills)
}

/// Renders an approval request the way the tests of the approval text read it: the reason, then the detail's
/// summary, its subjects and the scopes on offer, using each scope's own label. One renderer, so the two
/// approver-text tests stay in step (P-UX-M4).
#[must_use]
pub fn render_ask(request: &ApprovalRequest) -> String {
    let mut out = format!("{}: {}", request.call.name, request.reason);
    let Some(detail) = &request.detail else {
        return out;
    };
    out.push_str("\n  ");
    out.push_str(detail.summary());
    for subject in detail.subjects() {
        out.push_str(&format!(
            "\n  - {} ({:?})",
            subject.label(),
            subject.action()
        ));
        if subject.untrusted() {
            out.push_str(" [untrusted]");
        }
    }
    let scopes: Vec<&str> = detail.scopes().iter().map(|scope| scope.label()).collect();
    out.push_str("\n  allow: ");
    out.push_str(&scopes.join(", "));
    out
}

/// A tool context around `app` for the call `call_id`, with a fresh cancel token and the default notices.
#[must_use]
pub fn tool_context<C>(app: C, call_id: &str) -> ToolContext<C> {
    let cx = turn_context(app);
    let cancel = cx.cancel().child();
    ToolContext::new(
        cx,
        call_id,
        cancel,
        Arc::new(crate::config::Notices::default()),
    )
}

/// Like [`tool_context`], for a call that was admitted as `admission` says: how a tool test models a call that a
/// grant admitted.
#[must_use]
pub fn tool_context_with_admission<C>(
    app: C,
    call_id: &str,
    admission: crate::tool::CallAdmission,
) -> ToolContext<C> {
    tool_context(app, call_id).with_admission(admission)
}

/// A run context around `app`.
#[must_use]
pub fn run_context<C: Send + Sync + 'static>(app: C) -> RunContext<C> {
    RunContext::new(app)
}

/// A skill with a generated description.
///
/// # Panics
///
/// When `name` is not a valid skill name.
#[must_use]
#[allow(clippy::expect_used)] // a test helper that documents its panic
pub fn skill(name: &str, body: &str) -> Skill {
    let name = SkillName::new(name).expect("a valid skill name");
    let description = format!("The {name} skill");
    Skill::new(name, description, body)
}

/// An approver that answers from a script, in order, and denies once the script runs out. It records every
/// request it sees.
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::testing::ScriptedApprover;
/// use llm_discovery_agent_core::ApprovalDecision;
///
/// let approver = ScriptedApprover::new(vec![ApprovalDecision::approve(), ApprovalDecision::deny("no")]);
/// assert_eq!(approver.remaining(), 2);
/// ```
#[derive(Debug, Default)]
pub struct ScriptedApprover {
    script: Mutex<Vec<ApprovalDecision>>,
    seen: Mutex<Vec<ApprovalRequest>>,
}

impl ScriptedApprover {
    /// An approver that gives `answers` one by one.
    #[must_use]
    pub fn new(answers: Vec<ApprovalDecision>) -> Self {
        let mut script = answers;
        script.reverse();
        Self {
            script: Mutex::new(script),
            seen: Mutex::new(Vec::new()),
        }
    }

    /// The requests seen so far.
    #[must_use]
    pub fn requests(&self) -> Vec<ApprovalRequest> {
        self.seen
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// How many answers are left.
    #[must_use]
    pub fn remaining(&self) -> usize {
        self.script
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
    }
}

impl<C: Send + Sync> Approver<C> for ScriptedApprover {
    fn decide<'a>(
        &'a self,
        request: ApprovalRequest,
        _cx: &'a TurnContext<C>,
    ) -> BoxFuture<'a, ApprovalDecision> {
        self.seen
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(request);
        let answer = self
            .script
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pop()
            .unwrap_or_else(|| ApprovalDecision::deny("the script ran out"));
        Box::pin(std::future::ready(answer))
    }
}

/// A hook that records what it sees and can stop at a checkpoint.
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::testing::RecordingHook;
/// use llm_discovery_agent_core::Checkpoint;
///
/// let hook = RecordingHook::new().stop_at(Checkpoint::BeforeTool, "revoked");
/// assert!(hook.checkpoints().is_empty());
/// ```
#[derive(Debug, Default)]
pub struct RecordingHook {
    stop: Option<(Checkpoint, String)>,
    checkpoints: Mutex<Vec<Checkpoint>>,
    model_calls: Mutex<usize>,
    tools: Mutex<Vec<String>>,
}

impl RecordingHook {
    /// A hook that only records.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Stops the turn at `at` with `code`.
    #[must_use]
    pub fn stop_at(mut self, at: Checkpoint, code: &str) -> Self {
        self.stop = Some((at, code.to_owned()));
        self
    }

    /// The checkpoints seen.
    #[must_use]
    pub fn checkpoints(&self) -> Vec<Checkpoint> {
        self.checkpoints
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// How many requests `before_model` saw.
    #[must_use]
    pub fn model_calls(&self) -> usize {
        *self
            .model_calls
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// The names of the tools `after_tool` saw.
    #[must_use]
    pub fn tool_names(&self) -> Vec<String> {
        self.tools
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl<C: Send + Sync> Hook<C> for RecordingHook {
    fn checkpoint<'a>(
        &'a self,
        at: Checkpoint,
        _cx: &'a TurnContext<C>,
    ) -> BoxFuture<'a, HookAction> {
        self.checkpoints
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(at);
        let action = match &self.stop {
            Some((when, code)) if *when == at => {
                HookAction::stop(code.as_str(), "stopped by the test hook")
            }
            _ => HookAction::Continue,
        };
        Box::pin(std::future::ready(action))
    }

    fn before_model<'a>(
        &'a self,
        _request: &'a mut ChatRequest,
        _cx: &'a TurnContext<C>,
    ) -> BoxFuture<'a, HookAction> {
        *self
            .model_calls
            .lock()
            .unwrap_or_else(PoisonError::into_inner) += 1;
        Box::pin(std::future::ready(HookAction::Continue))
    }

    fn after_tool<'a>(
        &'a self,
        exchange: &'a mut ToolExchange,
        _cx: &'a TurnContext<C>,
    ) -> BoxFuture<'a, HookAction> {
        self.tools
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(exchange.call.name.clone());
        Box::pin(std::future::ready(HookAction::Continue))
    }
}

/// The events of a run, collected.
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::testing::EventLog;
///
/// assert!(EventLog::new().is_empty());
/// ```
#[derive(Debug, Clone, Default)]
pub struct EventLog {
    events: Vec<AgentEvent>,
}

impl EventLog {
    /// An empty log.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Drains `run` into a log.
    pub async fn collect(mut run: AgentRun) -> Self {
        let mut log = Self::new();
        while let Some(event) = run.next().await {
            log.push(event);
        }
        log
    }

    /// Adds an event.
    pub fn push(&mut self, event: AgentEvent) {
        self.events.push(event);
    }

    /// The events.
    #[must_use]
    pub fn events(&self) -> &[AgentEvent] {
        &self.events
    }

    /// How many events.
    #[must_use]
    pub fn len(&self) -> usize {
        self.events.len()
    }

    /// Whether there are none.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
    }

    /// All text deltas, joined.
    #[must_use]
    pub fn text(&self) -> String {
        self.events
            .iter()
            .filter_map(AgentEvent::text_delta)
            .collect()
    }

    /// The outcome of the `Finished` event, when there is one.
    #[must_use]
    pub fn outcome(&self) -> Option<&RunOutcome> {
        self.events.iter().find_map(AgentEvent::as_outcome)
    }

    /// The warnings.
    #[must_use]
    pub fn warnings(&self) -> Vec<&Warning> {
        self.events
            .iter()
            .filter_map(|event| match event {
                AgentEvent::Warning(w) => Some(w),
                _ => None,
            })
            .collect()
    }

    /// Whether the last event is terminal and no other is.
    #[must_use]
    pub fn ends_once(&self) -> bool {
        let terminals = self.events.iter().filter(|e| e.is_terminal()).count();
        terminals == 1 && self.events.last().is_some_and(AgentEvent::is_terminal)
    }
}

// Crate-private helpers for unit tests.

/// A slot over a mock model with no card.
#[cfg(test)]
pub(crate) fn mock_slot() -> crate::pool::ModelSlot {
    let model: Arc<dyn llm_discovery_client::ChatModel> =
        Arc::new(llm_discovery_client::mock::MockChatModel::new("m"));
    crate::pool::ModelSlot::new(model, None)
}

/// A pool over one mock model.
#[cfg(test)]
pub(crate) fn mock_pool() -> crate::pool::ModelPool {
    crate::pool::ModelPool::single(llm_discovery_client::mock::MockChatModel::new("m"))
}

/// A tool named `name` that answers "ok".
#[cfg(test)]
pub(crate) fn tool_named(name: &str) -> crate::tool::FnTool<()> {
    let spec = llm_discovery_client::ToolSpec::new(
        name,
        "a test tool",
        serde_json::json!({"type": "object"}),
    );
    crate::tool::FnTool::new(spec, |_: serde_json::Value, _cx| async {
        Ok(llm_discovery_client::ToolOutput::text("ok"))
    })
}

/// A finished exchange for the tool `name`.
#[cfg(test)]
pub(crate) fn exchange(name: &str) -> ToolExchange {
    use llm_discovery_client::{ToolCall, ToolOutput};

    use crate::policy::Decision;
    use crate::tool::ToolResult;
    ToolExchange::new(
        ToolCall::new("c1", name, serde_json::json!({})),
        Decision::Allowed,
        ToolResult::output(ToolOutput::text("ok")),
        std::time::Duration::from_millis(1),
    )
}

/// A store that holds nothing and refuses appends.
#[cfg(test)]
struct NullStore;

#[cfg(test)]
impl crate::session::HistoryStore for NullStore {
    fn load<'a>(
        &'a self,
        _id: &'a crate::ids::SessionId,
    ) -> BoxFuture<
        'a,
        Result<
            (crate::session::SessionState, crate::session::LoadReport),
            crate::error::StoreError,
        >,
    > {
        Box::pin(async {
            Ok((
                crate::session::SessionState::default(),
                crate::session::LoadReport::new(),
            ))
        })
    }

    fn append<'a>(
        &'a self,
        _id: &'a crate::ids::SessionId,
        _record: crate::session::NewRecord,
    ) -> BoxFuture<'a, Result<crate::session::Record, crate::error::StoreError>> {
        Box::pin(async {
            Err(crate::error::StoreError::backend(
                "the null store keeps nothing",
            ))
        })
    }
}

/// A session over the null store.
#[cfg(test)]
pub(crate) fn session() -> crate::session::Session {
    crate::session::Session::from_parts(crate::ids::SessionId::generate(), Arc::new(NullStore))
}

#[cfg(test)]
mod tests {
    use llm_discovery_client::ToolCall;

    use super::*;
    use crate::ids::TurnId;
    use crate::outcome::StopReason;
    use crate::run::StopHandle;

    fn request() -> ApprovalRequest {
        ApprovalRequest::new(
            TurnId::generate(),
            ToolCall::new("1", "t", serde_json::json!({})),
            llm_discovery_client::ToolSpec::new("t", "d", serde_json::json!({"type": "object"})),
            "why",
        )
    }

    #[test]
    fn contexts_are_fresh_and_independent() {
        let a = turn_context(1_u8);
        let b = turn_context(1_u8);
        assert_ne!(a.turn_id(), b.turn_id());
        assert_eq!(a.model().model_id, "test-model");
        let tool = tool_context("app", "call-7");
        assert_eq!((*tool.app(), tool.call_id()), ("app", "call-7"));
        a.cancel().cancel();
        assert!(!b.cancel().is_cancelled());
        assert_eq!(*run_context(3_u8).app(), 3);
    }

    #[test]
    #[should_panic(expected = "a valid skill name")]
    fn skill_panics_on_a_bad_name() {
        let _ = skill("Bad Name", "x");
    }

    #[tokio::test]
    async fn the_scripted_approver_answers_in_order_then_denies_and_records() {
        let approver = ScriptedApprover::new(vec![
            ApprovalDecision::approve(),
            ApprovalDecision::deny("second"),
        ]);
        let cx = turn_context(());
        assert_eq!(
            approver.decide(request(), &cx).await,
            ApprovalDecision::Approve
        );
        assert_eq!(
            approver.decide(request(), &cx).await,
            ApprovalDecision::deny("second")
        );
        assert_eq!(approver.remaining(), 0);
        assert_eq!(
            approver.decide(request(), &cx).await,
            ApprovalDecision::deny("the script ran out")
        );
        assert_eq!(approver.requests().len(), 3);
    }

    #[tokio::test]
    async fn the_recording_hook_records_and_stops_where_told() {
        let hook = RecordingHook::new().stop_at(Checkpoint::BeforeTool, "revoked");
        let cx = turn_context(());
        assert_eq!(
            hook.checkpoint(Checkpoint::BeforeStep, &cx).await,
            HookAction::Continue
        );
        let stop = hook.checkpoint(Checkpoint::BeforeTool, &cx).await;
        assert!(matches!(stop, HookAction::Stop { ref code, .. } if code == "revoked"));
        let mut req = ChatRequest::new(Vec::new());
        assert_eq!(hook.before_model(&mut req, &cx).await, HookAction::Continue);
        let mut e = exchange("weather");
        assert_eq!(hook.after_tool(&mut e, &cx).await, HookAction::Continue);
        assert_eq!(
            hook.checkpoints(),
            vec![Checkpoint::BeforeStep, Checkpoint::BeforeTool]
        );
        assert_eq!(
            (hook.model_calls(), hook.tool_names()),
            (1, vec!["weather".to_owned()])
        );
    }

    #[tokio::test]
    async fn the_event_log_collects_a_run_and_answers_questions() {
        let id = TurnId::generate();
        let events = vec![
            AgentEvent::Model(llm_discovery_client::ChatEvent::TextDelta("he".to_owned())),
            AgentEvent::Model(llm_discovery_client::ChatEvent::TextDelta("llo".to_owned())),
            AgentEvent::Warning(Warning::tool_calls_dropped(1)),
            AgentEvent::Finished(RunOutcome::new(id.clone(), StopReason::Completed)),
        ];
        let run = AgentRun::from_events(id, events, StopHandle::new());
        let log = EventLog::collect(run).await;
        assert_eq!((log.len(), log.text()), (4, "hello".to_owned()));
        assert!(log.outcome().is_some() && log.ends_once() && !log.is_empty());
        assert_eq!(log.warnings().len(), 1);
        assert_eq!(log.events().len(), 4);
        assert!(!EventLog::new().ends_once());
    }

    /// The files under `dir` that carry the stub marker, found by reading the source tree. The marker is built
    /// from two pieces so that this file does not carry it itself.
    fn files_with_stubs(dir: &std::path::Path, found: &mut Vec<String>) {
        let marker = concat!("STUB", "(0008)");
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                files_with_stubs(&path, found);
            } else if matches!(path.extension().and_then(|e| e.to_str()), Some("rs" | "md"))
                && std::fs::read_to_string(&path).is_ok_and(|text| text.contains(marker))
            {
                found.push(path.display().to_string());
            }
        }
    }

    /// The stub list (0008, P-UX-L1): every unwritten body carries the marker, and the marker is found. Step 0
    /// freezes the list as non-empty. C2 flips this to "none remain", which is the check that no stub shipped.
    #[test]
    fn stub_list_enumerates_every_unwritten_stub() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let mut found = Vec::new();
        for part in ["src", "docs", "tests"] {
            files_with_stubs(&root.join(part), &mut found);
        }
        found.sort();
        assert!(
            !found.is_empty(),
            "step 0 leaves stubs; if none remain, C2 flips this test to assert exactly that"
        );
        // every stub that answers with text goes through the one helper
        assert_eq!(stub_not_implemented(), "not implemented");
    }

    #[tokio::test]
    async fn crate_private_helpers_build() {
        assert_eq!(mock_slot().info().model_id, "m");
        assert_eq!(mock_pool().slots().len(), 1);
        assert_eq!(crate::tool::Tool::<()>::spec(&tool_named("x")).name, "x");
        let s = session();
        assert!(!s.id().as_str().is_empty());
    }
}
