//! API-surface checks (T12, UM1): auto traits, object safety, `Arc` blanket impls, error traits, and the
//! `?` chain over every error type.

// The helper functions below are test code that clippy cannot see as tests.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::too_many_arguments)]

use std::sync::Arc;

use llm_discovery_agent_core::mock::MockChatModel;
use llm_discovery_agent_core::testing::{RecordingHook, ScriptedApprover, turn_context};
use llm_discovery_agent_core::{
    AdmissionError, Agent, AgentError, AgentEvent, AgentRun, AllowAll, ApprovalDecision,
    ApprovalRequest, Approver, BoxFuture, ClientError, ConfigError, ContextManager,
    EndpointUrlError, FitInput, FitReport, HistoryStore, Hook, HookAction, ModelFailure, ModelPool,
    ModelSelector, NameError, PromptSection, PromptSource, RecordSource, SkillError, SkillSelector,
    SkillSource, StopHandle, Stopped, StoreError, TokenCounter, Tool, ToolContext, ToolError,
    ToolOutput, ToolPolicy, ToolSource, TurnContext, Verdict, View,
};
use llm_discovery_agent_core::{Checkpoint, SkillName, ToolCall, ToolSpec};

fn assert_send_sync<T: Send + Sync>() {}
fn assert_send<T: Send>() {}
fn assert_error<T: std::error::Error + Send + Sync + 'static>() {}

#[test]
fn the_run_and_the_handles_are_send() {
    assert_send::<AgentRun>();
    assert_send_sync::<StopHandle>();
    assert_send_sync::<Agent<()>>();
    assert_send_sync::<TurnContext<()>>();
    assert_send_sync::<ToolContext<()>>();
    assert_send_sync::<AgentEvent>();
}

#[test]
fn every_seam_trait_is_object_safe_and_send_sync() {
    fn objects(
        _a: Option<Box<dyn Tool<()>>>,
        _b: Option<Box<dyn ToolPolicy<()>>>,
        _c: Option<Box<dyn Approver<()>>>,
        _d: Option<Box<dyn Hook<()>>>,
        _e: Option<Box<dyn ContextManager>>,
        _f: Option<Box<dyn TokenCounter>>,
        _g: Option<Box<dyn PromptSource<()>>>,
        _h: Option<Box<dyn ToolSource<()>>>,
        _i: Option<Box<dyn SkillSource>>,
        _j: Option<Box<dyn SkillSelector<()>>>,
        _k: Option<Box<dyn ModelSelector>>,
        _l: Option<Box<dyn RecordSource>>,
        _m: Option<Box<dyn HistoryStore>>,
    ) {
    }
    objects(
        None, None, None, None, None, None, None, None, None, None, None, None, None,
    );
    assert_send_sync::<Box<dyn Tool<()>>>();
    assert_send_sync::<Box<dyn ToolPolicy<()>>>();
    assert_send_sync::<Box<dyn Approver<()>>>();
    assert_send_sync::<Box<dyn Hook<()>>>();
    assert_send_sync::<Box<dyn ContextManager>>();
    assert_send_sync::<Box<dyn HistoryStore>>();
}

#[test]
fn the_errors_are_error_send_sync_and_the_clone_ones_clone() {
    assert_error::<AgentError>();
    assert_error::<StoreError>();
    assert_error::<Stopped>();
    assert_error::<ModelFailure>();
    assert_error::<NameError>();
    assert_error::<SkillError>();
    assert_error::<ConfigError>();
    assert_error::<AdmissionError>();
    fn is_clone<T: Clone>() {}
    is_clone::<AgentError>();
    is_clone::<StoreError>();
}

/// A tool written generically over the app context compiles for every `C`.
struct Generic;

impl<C: Send + Sync + 'static> Tool<C> for Generic {
    fn spec(&self) -> ToolSpec {
        ToolSpec::new(
            "generic",
            "works for every context",
            serde_json::json!({"type": "object"}),
        )
    }

    fn call(
        &self,
        _call: ToolCall,
        _cx: ToolContext<C>,
    ) -> BoxFuture<'_, Result<ToolOutput, ToolError>> {
        Box::pin(async { Ok(ToolOutput::text("ok")) })
    }
}

struct App;

#[test]
fn a_generic_tool_serves_unit_and_app_agents() {
    let unit = Agent::builder(ModelPool::single(MockChatModel::new("m")))
        .tool(Generic)
        .build();
    assert!(unit.is_ok());
    let app = llm_discovery_agent_core::AgentBuilder::<App>::new(ModelPool::single(
        MockChatModel::new("m"),
    ))
    .tool(Generic)
    .build();
    assert!(app.is_ok());
}

#[tokio::test]
async fn every_seam_accepts_a_value_and_an_arc() {
    let model = || ModelPool::single(MockChatModel::new("m"));
    let policy: Arc<dyn ToolPolicy<()>> = Arc::new(AllowAll);
    let approver = Arc::new(ScriptedApprover::new(vec![ApprovalDecision::approve()]));
    let hook = Arc::new(RecordingHook::new());
    let by_arc = Agent::builder(model())
        .policy(policy)
        .approver(Arc::clone(&approver))
        .hook(Arc::clone(&hook))
        .tool(Arc::new(Generic))
        .build();
    assert!(by_arc.is_ok());
    let by_value = Agent::builder(model())
        .policy(AllowAll)
        .approver(ScriptedApprover::new(Vec::new()))
        .hook(RecordingHook::new())
        .tool(Generic)
        .build();
    assert!(by_value.is_ok());
    // The `Arc` impls forward.
    let cx = turn_context(());
    let request = ApprovalRequest::new(
        llm_discovery_agent_core::TurnId::generate(),
        ToolCall::new("1", "t", serde_json::json!({})),
        ToolSpec::new("t", "d", serde_json::json!({"type": "object"})),
        "why",
    );
    assert_eq!(
        approver.decide(request, &cx).await,
        ApprovalDecision::Approve
    );
    let policy: Arc<dyn ToolPolicy<()>> = Arc::new(AllowAll);
    let spec = ToolSpec::new("t", "d", serde_json::json!({"type": "object"}));
    let call = ToolCall::new("1", "t", serde_json::json!({}));
    assert_eq!(policy.check(&call, &spec, &cx).await, Verdict::Allow);
    assert_eq!(
        hook.checkpoint(Checkpoint::BeforeStep, &cx).await,
        HookAction::Continue
    );
}

#[test]
fn the_value_types_and_futures_are_send_and_sync() {
    assert_send_sync::<ModelPool>();
    assert_send_sync::<llm_discovery_agent_core::ModelSlot>();
    assert_send_sync::<llm_discovery_agent_core::OriginLimits>();
    assert_send_sync::<View>();
    assert_send_sync::<FitReport>();
    assert_send_sync::<PromptSection>();
    assert_send_sync::<SkillName>();
    assert_send_sync::<llm_discovery_agent_core::Session>();
    assert_send_sync::<FitInput<'static>>();

    // The future each async seam returns is Send, so a turn can be spawned.
    fn future_is_send<T: Send>(_future: &T) {}
    fn approver(a: &dyn Approver<()>, r: ApprovalRequest, cx: &TurnContext<()>) {
        future_is_send(&a.decide(r, cx));
    }
    fn hook(h: &dyn Hook<()>, cx: &TurnContext<()>) {
        future_is_send(&h.checkpoint(Checkpoint::BeforeStep, cx));
    }
    fn source(s: &dyn ToolSource<()>) {
        future_is_send(&s.list());
    }
    let _ = (approver, hook, source);
}

fn chain() -> Result<(), AgentError> {
    SkillName::new("ok-name")?;
    Ok(())
}

fn chain_failures() -> [Result<(), AgentError>; 6] {
    fn name() -> Result<(), AgentError> {
        llm_discovery_agent_core::SessionId::new("../x")?;
        Ok(())
    }
    fn skill() -> Result<(), AgentError> {
        SkillName::new("Bad Name")?;
        Ok(())
    }
    fn endpoint() -> Result<(), AgentError> {
        llm_discovery_agent_core::DiscoveredModel::at("not a url", "m")?;
        Ok(())
    }
    fn store() -> Result<(), AgentError> {
        Err(StoreError::backend("disk"))?;
        Ok(())
    }
    fn config() -> Result<(), AgentError> {
        Err(ConfigError::new("o", "r"))?;
        Ok(())
    }
    fn client() -> Result<(), AgentError> {
        Err(ClientError::from(
            llm_discovery_agent_core::ApiKey::new("").unwrap_err(),
        ))?;
        Ok(())
    }
    [name(), skill(), endpoint(), store(), config(), client()]
}

#[test]
fn question_mark_converts_every_error_type() {
    assert!(chain().is_ok());
    let kinds: Vec<_> = chain_failures()
        .into_iter()
        .map(|r| r.unwrap_err().kind())
        .collect();
    use llm_discovery_agent_core::AgentErrorKind as K;
    assert_eq!(
        kinds,
        vec![K::Name, K::Name, K::Record, K::Store, K::Config, K::Client]
    );
    // A `SkillError` converts too: the skill set refuses a second skill of the same name.
    let skill = |n: &str| llm_discovery_agent_core::testing::skill(n, "body");
    let dup = llm_discovery_agent_core::SkillSet::new()
        .with(skill("a"))
        .and_then(|s| s.with(skill("a")));
    let converted: Result<(), AgentError> = dup.map(|_| ()).map_err(AgentError::from);
    assert_eq!(converted.unwrap_err().kind(), K::Skill);
    let _: Option<EndpointUrlError> = None;
}
