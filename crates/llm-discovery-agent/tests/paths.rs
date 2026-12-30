//! Public-path check (UM4): every path the facade promises resolves through `llm_discovery_agent::`.
//! Each later step adds its lines inside the right feature block.

#![allow(unused_imports)]

use llm_discovery_agent::mock::MockChatModel;
use llm_discovery_agent::{
    AdmissionError, Agent, AgentBuilder, AgentConfig, AgentError, AgentEvent, AgentRun, Approver,
    CancelReason, CancelToken, ChatModel, ChatModelExt, ChatStream, ClientError, ContextManager,
    ContextOverflow, DiscoveredEndpoint, DiscoveredModel, DrainReport, EndpointUrlError, ErrorKind,
    HistoryStore, Hook, MemoryStore, ModelPool, Protocol, ProviderId, RunOutcome, Session,
    StopReason, Supervisor, SupervisorConfig, SupervisorStats, Tool, ToolPolicy, ToolSet,
    TurnHandle, Url, session_format, troubleshooting,
};

/// Discovery is reachable from the facade under the names `llm-discovery` gives it, so a user needs one dependency
/// for a scan and the types it returns are the same types.
#[test]
fn discovery_paths_resolve_to_the_discovery_crates_items() {
    use llm_discovery_agent::{Providers, Target, scan};

    let _: Option<Providers> = None;
    let _: Option<Target> = None;
    // `scan` takes the facade's `Providers` and `Target` (a compile-time check; the future is not run)
    let providers = Providers::builtin();
    let _scan = scan(&providers, Target::host("localhost").expect("a host"));
    // the same items, not look-alikes
    let _: Option<llm_discovery::Providers> = None::<Providers>;
    let _: Option<llm_discovery::Target> = None::<Target>;
}

#[test]
fn default_paths_resolve() {
    let _ = ProviderId::OLLAMA;
    let _: Option<MockChatModel> = None;
    let _: Option<CancelToken> = None;
    let _: Option<Url> = None;
    let _: Option<DiscoveredEndpoint> = None;
    let _: Option<DiscoveredModel> = None;
    let _: Option<EndpointUrlError> = None;
    let _: Option<&dyn ChatModel> = None;
    let _: Option<ChatStream> = None;
}

#[test]
fn agent_paths_resolve() {
    let _: Option<Agent<()>> = None;
    let _: Option<AgentBuilder<()>> = None;
    let _: Option<AgentConfig> = None;
    let _: Option<AgentError> = None;
    let _: Option<AgentEvent> = None;
    let _: Option<AgentRun> = None;
    let _: Option<RunOutcome> = None;
    let _: Option<StopReason> = None;
    let _: Option<CancelReason> = None;
    let _: Option<ContextOverflow> = None;
    let _: Option<ClientError> = None;
    let _: Option<ErrorKind> = None;
    let _: Option<Protocol> = None;
    let _: Option<Box<dyn Tool<()>>> = None;
    let _: Option<Box<dyn ToolPolicy<()>>> = None;
    let _: Option<Box<dyn Approver<()>>> = None;
    let _: Option<Box<dyn Hook<()>>> = None;
    let _: Option<Box<dyn HistoryStore>> = None;
    let _: Option<Box<dyn ContextManager>> = None;
    let _: Option<MemoryStore> = None;
    let _: Option<ModelPool> = None;
    let _: Option<llm_discovery_agent::InOrder> = None;
    let _: fn(llm_discovery_agent::ModelPoolBuilder) -> llm_discovery_agent::ModelPoolBuilder =
        llm_discovery_agent::ModelPoolBuilder::in_order;
    let _: Option<Session> = None;
    let _: Option<ToolSet<()>> = None;
    let _: Option<Supervisor> = None;
    let _: Option<SupervisorConfig> = None;
    let _: Option<TurnHandle> = None;
    let _: Option<AdmissionError> = None;
    let _: Option<DrainReport> = None;
    let _: Option<SupervisorStats> = None;
    let _: fn(ModelPool) -> AgentBuilder<()> = llm_discovery_agent::agent::Agent::<()>::builder;
    let _ = llm_discovery_agent::testing::skill;
}

#[test]
fn quick_start_paths_resolve() {
    use llm_discovery_agent::{
        ApprovalDecision, ApproverFn, NewRecord, Opened, Record, RunContext, SessionId, SkillName,
        SkillSet, SkillSource, SlotOptions, StoreLock, ToolName, ToolOutput, ToolSpec, ToolTraits,
        TurnInput,
    };

    let _: Option<Opened> = None;
    let _: Option<SessionId> = None;
    let _: Option<SkillName> = None;
    let _: Option<SkillSet> = None;
    let _: Option<Box<dyn SkillSource>> = None;
    let _: Option<SlotOptions> = None;
    let _: Option<ToolName> = None;
    let _: Option<ToolOutput> = None;
    let _: Option<ToolSpec> = None;
    let _: Option<ToolTraits> = None;
    let _: Option<TurnInput> = None;
    let _: Option<RunContext<()>> = None;
    let _: Option<ApprovalDecision> = None;
    let _: Option<Record> = None;
    let _: Option<NewRecord> = None;
    let _: Option<StoreLock> = None;
    let _: Option<ApproverFn<()>> = None;
}

/// Every module of the core crate is reachable through the facade, under the same name.
#[test]
fn every_module_resolves() {
    #[cfg(feature = "fs-sandbox")]
    #[allow(unused_imports)]
    use llm_discovery_agent::fs_sandbox;
    #[allow(unused_imports)]
    use llm_discovery_agent::{
        agent, config, context, error, event, fence, ids, outcome, policy, pool, redact, run,
        session, session_format, skill, sub, supervisor, testing, tool, troubleshooting,
    };
    // one item from each, through the module path
    let _: Option<llm_discovery_agent::agent::Agent<()>> = None;
    let _: Option<llm_discovery_agent::config::Budget> = None;
    let _: Option<llm_discovery_agent::context::View> = None;
    let _: Option<llm_discovery_agent::error::AgentError> = None;
    let _: Option<llm_discovery_agent::event::AgentEvent> = None;
    let _: Option<llm_discovery_agent::fence::Fence> = None;
    let _: Option<llm_discovery_agent::ids::SessionId> = None;
    let _: Option<llm_discovery_agent::outcome::RunOutcome> = None;
    let _: Option<llm_discovery_agent::policy::Verdict> = None;
    let _: Option<llm_discovery_agent::pool::ModelPool> = None;
    let _: Option<llm_discovery_agent::redact::Redactor> = None;
    let _: Option<llm_discovery_agent::run::AgentRun> = None;
    let _: Option<llm_discovery_agent::session::Session> = None;
    let _: Option<llm_discovery_agent::skill::Skill> = None;
    let _: Option<llm_discovery_agent::sub::AgentTool<(), ()>> = None;
    let _: Option<llm_discovery_agent::supervisor::Supervisor> = None;
    let _: Option<llm_discovery_agent::tool::ToolSet<()>> = None;
    #[cfg(feature = "fs-sandbox")]
    let _: Option<llm_discovery_agent::fs_sandbox::Sandbox> = None;
}

/// The types the examples and the quick start use, each through the crate root.
#[test]
fn example_paths_resolve() {
    use llm_discovery_agent::{
        AgentTool, ApiKey, ApprovalConfig, ApprovalRequest, Budget, BudgetShare, ListedSkill,
        MatchTriggers, ModelFeature, ModelInfo, ModelRequirements, OriginLimits, RecordSource,
        RefreshPolicy, RefreshScope, SelectAll, SkillConfig, SkillError, ToolContext, ToolError,
        ToolGating, TurnContext, Warning,
    };

    let _: Option<AgentTool<(), ()>> = None;
    let _: Option<ApiKey> = None;
    let _: Option<ApprovalConfig> = None;
    let _: Option<ApprovalRequest> = None;
    let _: Option<Budget> = None;
    let _: Option<BudgetShare> = None;
    let _: Option<ListedSkill> = None;
    let _: Option<MatchTriggers> = None;
    let _: Option<ModelFeature> = None;
    let _: Option<ModelInfo> = None;
    let _: Option<ModelRequirements> = None;
    let _: Option<OriginLimits> = None;
    let _: Option<Box<dyn RecordSource>> = None;
    let _: Option<RefreshPolicy> = None;
    let _ = RefreshScope::KnownOrigins;
    let _: Option<SelectAll> = None;
    let _: Option<SkillConfig> = None;
    let _: Option<SkillError> = None;
    let _: Option<ToolContext<()>> = None;
    let _: Option<ToolError> = None;
    let _ = ToolGating::skill_scoped(Vec::new());
    let _: Option<TurnContext<()>> = None;
    let _: Option<Warning> = None;
}

#[cfg(feature = "context")]
mod context_paths {
    use llm_discovery_agent::{
        ContextBudget, ContextConfig, FixedCost, HeuristicCounter, StagedContext, SummaryConfig,
    };

    #[test]
    fn context_paths_resolve() {
        let _: Option<ContextBudget> = None;
        let _: Option<ContextConfig> = None;
        let _: Option<FixedCost> = None;
        let _: Option<HeuristicCounter> = None;
        let _: Option<StagedContext> = None;
        let _: Option<SummaryConfig> = None;
    }
}

#[cfg(feature = "blocking")]
mod blocking_paths {
    use llm_discovery_agent::blocking::{Agent, Opened, RunIter, Session};

    #[test]
    fn blocking_paths_resolve() {
        let _: Option<Agent> = None;
        let _: Option<Opened> = None;
        let _: Option<RunIter> = None;
        let _: Option<Session> = None;
    }
}

#[cfg(feature = "schemars")]
mod schemars_paths {
    use llm_discovery_agent::{Typed, TypedTool};

    #[test]
    fn schemars_paths_resolve() {
        let _: Option<Typed<()>> = None;
        // the re-exported crate, for `#[derive(JsonSchema)]` with `#[schemars(crate = "...")]`
        fn takes<T: llm_discovery_agent::schemars::JsonSchema>() {}
        takes::<String>();
    }
}

#[cfg(feature = "file-store")]
mod file_store_paths {
    use llm_discovery_agent::session::file::{
        Durability, FileStore, FileStoreBuilder, Recovery, Retention,
    };

    #[test]
    fn file_store_paths_resolve() {
        let _: Option<FileStore> = None;
        let _: Option<FileStoreBuilder> = None;
        let _ = (Durability::Fsync, Recovery::Tolerant, Retention::All);
        let _: Option<llm_discovery_agent::FileStore> = None;
        let _: Option<llm_discovery_agent::FileStoreBuilder> = None;
    }
}

#[cfg(feature = "fs-sandbox")]
mod fs_sandbox_paths {
    use llm_discovery_agent::fs_sandbox::{
        Access, AllowedEntry, CanonicalDir, CappedRead, Checked, DenyKind, DirEntry, EntryKind,
        ErrorClass, Expect, FileStamp, Grant, GrantScope, Listing, MAX_COMPONENT_BYTES,
        MAX_COMPONENTS, MAX_DIR_NAMES, MAX_DISPLAY_BYTES, MAX_ENTRIES, MAX_GRANTS, MAX_NEW_DIRS,
        MAX_PATH_BYTES, Sandbox, SandboxBuildError, SandboxBuildErrorKind, SandboxBuilder,
        SandboxDir, SandboxError, SandboxErrorKind, SandboxFile, Standing, WriteOptions,
        WriteOutcome, WriteReport, is_temp_name,
    };

    #[test]
    fn fs_sandbox_paths_resolve() {
        let _: Option<Access> = None;
        let _: Option<AllowedEntry> = None;
        let _: Option<CanonicalDir> = None;
        let _: Option<CappedRead> = None;
        let _: Option<Checked> = None;
        let _: Option<DenyKind> = None;
        let _: Option<DirEntry> = None;
        let _: Option<EntryKind> = None;
        let _: Option<Expect> = None;
        let _: Option<FileStamp> = None;
        let _: Option<Grant> = None;
        let _: Option<GrantScope> = None;
        let _: Option<Listing> = None;
        let _: Option<Sandbox> = None;
        let _: Option<SandboxBuilder> = None;
        let _: Option<SandboxBuildError> = None;
        let _: Option<SandboxBuildErrorKind> = None;
        let _: Option<ErrorClass> = None;
        let _: Option<SandboxDir> = None;
        let _: Option<SandboxError> = None;
        let _: Option<SandboxErrorKind> = None;
        let _: Option<SandboxFile> = None;
        let _: Option<Standing> = None;
        let _: Option<WriteOptions> = None;
        let _: Option<WriteOutcome> = None;
        let _: Option<WriteReport> = None;
        let limits = [
            MAX_COMPONENT_BYTES,
            MAX_COMPONENTS,
            MAX_DIR_NAMES,
            MAX_DISPLAY_BYTES,
            MAX_ENTRIES,
            MAX_GRANTS,
            MAX_NEW_DIRS,
            MAX_PATH_BYTES,
        ];
        assert_eq!(limits.len(), 8);
        assert!(is_temp_name(".a.0123456789abcdef.tmp"));
    }
}

/// The toolkit and grant paths (0008): the same items the core crate defines, through the facade.
mod toolkit_paths {
    use llm_discovery_agent::{
        AskDetail, CallAdmission, CatalogueHit, CatalogueItem, CatalogueKind, CatalogueSearch,
        DetailError, DormantReason, Grant, GrantId, GrantImport, GrantKey, GrantRefusal,
        GrantScope, GrantSink, GrantSinkError, GrantsView, LoadVia, LoadedToolkit, RefusedGrant,
        RevokeReason, SearchError, SearchOffer, Severity, SinkContext, StandingGrants, Subject,
        SubjectAction, SubjectKind, Toolkit, ToolkitConfig, ToolkitCost, ToolkitDropReason,
        ToolkitError, ToolkitInfo, ToolkitName, UnloadReason, WordMatch,
    };

    #[test]
    fn toolkit_paths_resolve() {
        let _: Option<AskDetail> = None;
        let _: Option<CallAdmission> = None;
        let _: Option<CatalogueHit> = None;
        let _: Option<CatalogueItem> = None;
        let _: Option<CatalogueKind> = None;
        let _: Option<DetailError> = None;
        let _: Option<DormantReason> = None;
        let _: Option<Grant> = None;
        let _: Option<GrantId> = None;
        let _: Option<GrantImport> = None;
        let _: Option<GrantKey> = None;
        let _: Option<GrantRefusal> = None;
        let _: Option<GrantScope> = None;
        let _: Option<GrantSinkError> = None;
        let _: Option<GrantsView> = None;
        let _: Option<LoadVia> = None;
        let _: Option<LoadedToolkit> = None;
        let _: Option<RefusedGrant> = None;
        let _: Option<RevokeReason> = None;
        let _: Option<SearchError> = None;
        let _: Option<SearchOffer> = None;
        let _: Option<Severity> = None;
        let _: Option<SinkContext> = None;
        let _: Option<StandingGrants> = None;
        let _: Option<Subject> = None;
        let _: Option<SubjectAction> = None;
        let _: Option<SubjectKind> = None;
        let _: Option<Toolkit<()>> = None;
        let _: Option<ToolkitConfig> = None;
        let _: Option<ToolkitCost> = None;
        let _: Option<ToolkitDropReason> = None;
        let _: Option<ToolkitError> = None;
        let _: Option<ToolkitInfo> = None;
        let _: Option<ToolkitName> = None;
        let _: Option<UnloadReason> = None;
        let _: Option<WordMatch> = None;
        let _: Option<&dyn GrantSink> = None;
        let _: Option<&dyn CatalogueSearch<()>> = None;
        assert!(ToolkitName::new("fs").is_ok());
        let _ = llm_discovery_agent::toolkit::MAX_TOOLKITS;
    }
}

#[cfg(feature = "fs-tools")]
mod fs_tools_paths {
    use llm_discovery_agent::fs_tools::{
        AllowListPolicy, DELETE_TOOL, FsAccess, FsLimits, KEY_DIR, KEY_OWNER, MANAGE_TOOLKIT,
        MOVE_TOOL, ManageAskCase, TOOLKIT, WideRefusal, dir_key, entry_of, manage_ask_case,
        wide_grant_eligible, wide_grant_refusal,
    };

    #[test]
    fn fs_tools_paths_resolve() {
        let _: Option<FsAccess> = None;
        let _: Option<FsLimits> = None;
        // The delete and move opt-in (0012).
        let _ = (MANAGE_TOOLKIT, DELETE_TOOL, MOVE_TOOL);
        let _: Option<ManageAskCase> = None;
        let _ = manage_ask_case;
        let _ = FsAccess::with_delete_and_move;
        let _ = FsAccess::delete_and_move;
        let _ = FsAccess::manage_toolkit::<()>;
        let _ = FsLimits::with_move_max_tree_entries;
        let _: Option<AllowListPolicy<llm_discovery_agent::AllowAll>> = None;
        let _ = (KEY_DIR, KEY_OWNER, TOOLKIT);
        let _ = (dir_key, entry_of, wide_grant_eligible, wide_grant_refusal);
        let _: Option<WideRefusal> = None;
    }
}
