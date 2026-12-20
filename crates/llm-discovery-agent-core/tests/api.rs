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

/// A policy and a selector written over the app's own context (T12, UM5).
struct AppPolicy;

impl ToolPolicy<App> for AppPolicy {
    fn visible(&self, _spec: &ToolSpec, _cx: &TurnContext<App>) -> bool {
        true
    }

    fn check<'a>(
        &'a self,
        _call: &'a ToolCall,
        _spec: &'a ToolSpec,
        _cx: &'a TurnContext<App>,
    ) -> BoxFuture<'a, Verdict> {
        Box::pin(async { Verdict::Allow })
    }
}

struct AppSelector;

impl SkillSelector<App> for AppSelector {
    fn select<'a>(
        &'a self,
        candidates: &'a [llm_discovery_agent_core::ListedSkill],
        _input: &'a llm_discovery_agent_core::TurnInput,
        _cx: &'a TurnContext<App>,
    ) -> BoxFuture<'a, Vec<SkillName>> {
        Box::pin(async move {
            candidates
                .iter()
                .map(|listed| listed.skill.name.clone())
                .collect()
        })
    }
}

#[test]
fn a_policy_and_a_selector_over_an_app_context_build_an_app_agent() {
    let agent = llm_discovery_agent_core::AgentBuilder::<App>::new(ModelPool::single(
        MockChatModel::new("m"),
    ))
    .policy(AppPolicy)
    .skill_selector(AppSelector)
    .tool(Generic)
    .build();
    assert!(agent.is_ok());
    // and the same two behind an `Arc`
    let by_arc = llm_discovery_agent_core::AgentBuilder::<App>::new(ModelPool::single(
        MockChatModel::new("m"),
    ))
    .policy(Arc::new(AppPolicy))
    .skill_selector(Arc::new(AppSelector))
    .build();
    assert!(by_arc.is_ok());
}

/// A prompt source, a skill source and a tool source of the simplest kind.
struct Prompt;

impl PromptSource for Prompt {
    fn sections<'a>(&'a self, _cx: &'a TurnContext<()>) -> BoxFuture<'a, Vec<PromptSection>> {
        Box::pin(async { Vec::new() })
    }
}

struct Skills;

impl SkillSource for Skills {
    fn list(
        &self,
    ) -> BoxFuture<'_, Result<Vec<llm_discovery_agent_core::ListedSkill>, SkillError>> {
        Box::pin(async { Ok(Vec::new()) })
    }
}

struct Tools;

impl ToolSource for Tools {
    fn list(&self) -> BoxFuture<'_, Vec<ToolSpec>> {
        Box::pin(async { Vec::new() })
    }

    fn get(&self, _name: &str) -> Option<Arc<dyn Tool<()>>> {
        None
    }
}

/// `ToolPolicy`, `Approver` and `Hook` are covered above. The other seams each take a value and an `Arc`.
#[test]
fn the_other_seams_accept_a_value_and_an_arc() {
    use llm_discovery_agent_core::{MemoryStore, SourceTrust, ToolSet};

    let model = || ModelPool::single(MockChatModel::new("m"));
    let by_value = Agent::builder(model())
        .prompt_source(Prompt)
        .skill_source(Skills)
        .tools(ToolSet::new().with_source("ext", Tools, SourceTrust::Untrusted))
        .build();
    assert!(by_value.is_ok());
    let by_arc = Agent::builder(model())
        .prompt_source(Arc::new(Prompt))
        .skill_source(Arc::new(Skills))
        .tools(ToolSet::new().with_source("ext", Arc::new(Tools), SourceTrust::Untrusted))
        .build();
    assert!(by_arc.is_ok());
    // a store is taken as a value (`Arc<dyn HistoryStore>` holds it) and `Arc<T>` is a store too
    fn takes_store(_: impl HistoryStore) {}
    takes_store(MemoryStore::new());
    takes_store(Arc::new(MemoryStore::new()));
    #[cfg(feature = "context")]
    {
        use llm_discovery_agent_core::{ContextConfig, StagedContext};
        let by_value = Agent::builder(model())
            .context(StagedContext::new(ContextConfig::default()))
            .build();
        assert!(by_value.is_ok());
        let by_arc = Agent::builder(model())
            .context(Arc::new(StagedContext::new(ContextConfig::default())))
            .build();
        assert!(by_arc.is_ok());
    }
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

/// `fs_sandbox` (TRD 8.3): auto traits, the error traits, the `?` chain, and the `#[non_exhaustive]` enums.
#[cfg(feature = "fs-sandbox")]
mod fs_sandbox_api {
    use llm_discovery_agent_core::fs_sandbox::{
        Access, AllowedEntry, CanonicalDir, CappedRead, Checked, DenyKind, DirEntry, EntryKind,
        ErrorClass, Expect, FileStamp, Grant, GrantScope, Listing, Sandbox, SandboxBuildError,
        SandboxBuildErrorKind, SandboxBuilder, SandboxDir, SandboxError, SandboxErrorKind,
        SandboxFile, Standing, WriteOptions, WriteOutcome, WriteReport,
    };

    use super::{assert_error, assert_send, assert_send_sync};

    #[test]
    fn the_handles_and_values_are_send_and_sync() {
        assert_send_sync::<Sandbox>();
        assert_send_sync::<SandboxBuilder>();
        assert_send_sync::<SandboxDir>();
        assert_send_sync::<SandboxFile>();
        assert_send_sync::<Checked>();
        assert_send_sync::<Grant>();
        assert_send_sync::<CanonicalDir>();
        assert_send_sync::<AllowedEntry>();
        assert_send_sync::<Listing>();
        assert_send_sync::<DirEntry>();
        assert_send_sync::<CappedRead>();
        assert_send_sync::<FileStamp>();
        assert_send_sync::<WriteOptions>();
        assert_send_sync::<WriteReport>();
        // A file or a dir moves to a blocking thread.
        assert_send::<SandboxFile>();
        assert_send::<SandboxDir>();
    }

    #[test]
    fn a_sandbox_error_is_an_error_that_clones() {
        assert_error::<SandboxError>();
        fn is_clone<T: Clone>() {}
        is_clone::<SandboxError>();
        is_clone::<Sandbox>();
        is_clone::<Checked>();
        is_clone::<Grant>();
    }

    /// The `?` chain: a `SandboxBuildError` converts into a boxed error, and its text is for the developer: it
    /// names the path the app gave, and it is not a `SandboxError`.
    #[test]
    fn a_build_error_converts_with_the_question_mark_and_names_the_path() {
        fn build() -> Result<Sandbox, Box<dyn std::error::Error + Send + Sync>> {
            let dir = tempfile::tempdir()?;
            let sandbox = Sandbox::for_dir(dir.path().join("missing"), Access::Read)?;
            Ok(sandbox)
        }
        let error = build().unwrap_err();
        assert!(error.to_string().contains("missing"), "{error}");
        assert!(error.downcast_ref::<SandboxBuildError>().is_some());
        assert!(error.downcast_ref::<SandboxError>().is_none());
    }

    /// A `SandboxError` converts into a boxed error, and its text is the model-facing one.
    #[test]
    fn a_sandbox_error_converts_with_the_question_mark() {
        fn open() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            let dir = tempfile::tempdir()?;
            let sandbox = Sandbox::for_dir(dir.path(), Access::Read)?;
            sandbox.open_file("missing")?;
            Ok(())
        }
        let error = open().unwrap_err();
        let text = error.to_string();
        assert!(!text.is_empty());
        // The text is the model-facing one: no host path and no operating system message.
        assert!(!text.contains("os error"), "{text}");
        assert!(error.downcast_ref::<SandboxError>().is_some());
    }

    #[test]
    fn a_build_error_is_an_error_that_clones_and_its_kind_is_non_exhaustive() {
        assert_error::<SandboxBuildError>();
        assert_send_sync::<SandboxBuildError>();
        fn is_clone<T: Clone>() {}
        is_clone::<SandboxBuildError>();
        fn kind(k: SandboxBuildErrorKind) -> &'static str {
            match k {
                SandboxBuildErrorKind::ProtectionUnset => "unset",
                _ => "other",
            }
        }
        assert_eq!(kind(SandboxBuildErrorKind::Io), "other");
    }

    /// These enums are `#[non_exhaustive]`: an outside crate must write a wildcard arm, which maps to Ask or Deny.
    #[test]
    fn the_enums_need_a_wildcard_arm_outside_the_crate() {
        fn standing(s: Standing) -> &'static str {
            match s {
                Standing::Allowed => "allow",
                _ => "ask",
            }
        }
        fn kind(k: SandboxErrorKind) -> &'static str {
            match k {
                SandboxErrorKind::Denied(DenyKind::Secret) => "deny",
                _ => "other",
            }
        }
        fn class(c: ErrorClass) -> &'static str {
            match c {
                ErrorClass::Retryable => "retry",
                _ => "final",
            }
        }
        assert_eq!(standing(Standing::Outside), "ask");
        assert_eq!(kind(SandboxErrorKind::Symlink), "other");
        assert_eq!(class(ErrorClass::Bug), "final");
        let _ = (EntryKind::File, GrantScope::Target, WriteOutcome::Created);
        let _ = (Expect::Any, Expect::Absent);
    }

    /// `class` from outside the crate: a missing file is retryable and does not say "refused"; a denied file is a refusal.
    #[test]
    fn the_class_of_an_error_is_visible_from_outside() {
        let dir = tempfile::tempdir().unwrap();
        let sandbox = Sandbox::for_dir(dir.path(), Access::ReadWrite).unwrap();
        let missing = sandbox.open_file("missing.txt").unwrap_err();
        assert_eq!(missing.kind(), SandboxErrorKind::NotFound);
        assert_eq!(missing.class(), ErrorClass::Retryable);
        assert!(!missing.is_refusal());
        assert!(!missing.to_string().contains("refused"), "{missing}");
        let denied = sandbox.open_file(".env").unwrap_err();
        assert_eq!(denied.class(), ErrorClass::Refusal);
        assert!(denied.is_refusal());
        assert!(denied.to_string().contains("refused"), "{denied}");
    }

    /// The fix-round public items (W4 to W6, P4): their names and types are part of the API.
    #[test]
    fn the_write_and_read_limits_and_listing_flags_are_public() {
        use llm_discovery_agent_core::fs_sandbox::{MAX_GRANTS, MAX_WRITE_BYTES};

        let cap: u64 = MAX_WRITE_BYTES;
        assert_eq!(cap, 16 * 1024 * 1024);
        let grants: usize = MAX_GRANTS;
        assert_eq!(grants, 256);
        let _with_max: fn(WriteOptions, u64) -> WriteOptions = WriteOptions::with_max_bytes;
        let _range: fn(&SandboxFile, u64, usize) -> Result<CappedRead, SandboxError> =
            SandboxFile::read_range;
        let _unreadable: fn(&DirEntry) -> bool = DirEntry::unreadable;
        let _offer: fn(&DirEntry) -> bool = DirEntry::offer_to_model;
        let _without: fn(&Sandbox) -> Sandbox = Sandbox::without_grants;
        let _durable = |report: &WriteReport| -> bool { report.durable };
    }
}
