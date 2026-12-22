#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

pub use llm_discovery::{
    CancelToken, DiscoveredEndpoint, DiscoveredModel, EndpointUrlError, LoadState, ModelCard,
    ModelFeature, ProviderId, Providers, Target, scan,
};
pub use llm_discovery_client::mock;
pub use llm_discovery_client::{
    AiMessage, ApiKey, ChatEvent, ChatModel, ChatModelExt, ChatRequest, ChatResponse, ChatStream,
    ClientError, ClientOptions, ContentPart, ContextOverflow, ErrorKind, FinishReason,
    HumanMessage, Message, ModelInfo, Protocol, Support, SystemMessage, ToolCall, ToolChoice,
    ToolMessage, ToolOutput, ToolSpec, Url, Usage,
};

pub mod agent;
#[cfg(feature = "blocking")]
#[cfg_attr(docsrs, doc(cfg(feature = "blocking")))]
pub mod blocking;
pub mod config;
pub mod context;
pub mod error;
pub mod event;
pub mod fence;
#[cfg(feature = "fs-sandbox")]
#[cfg_attr(docsrs, doc(cfg(feature = "fs-sandbox")))]
pub mod fs_sandbox;
#[cfg(feature = "fs-tools")]
#[cfg_attr(docsrs, doc(cfg(feature = "fs-tools")))]
pub mod fs_tools;
pub mod ids;
pub mod outcome;
pub mod policy;
pub mod pool;
pub mod redact;
pub mod run;
pub mod session;
pub mod skill;
pub mod sub;
pub mod supervisor;
pub mod testing;
pub mod tool;
pub mod toolkit;

mod dispatch;
mod obs;
mod step;
mod worker;

pub use agent::{Agent, AgentBuilder, BudgetRemaining, RunContext, TurnContext};
pub use config::{
    AgentConfig, Budget, Keep, NonLeadingSystem, Notices, OutputCap, Priority, ReasoningPolicy,
    RetryPolicy, Sampling, StopReplies, StreamBuffer, ThinkTags, ToolExecution,
};
pub use context::{
    CatalogueTrim, ContextBudgetSummary, ContextManager, ContextOverflowStop, FitInput, FitReport,
    Origin, PromptSection, PromptSource, ReplyObservation, SectionBody, SectionPriority,
    SummaryOutcome, TokenCounter, TokenEstimate, View, ViewItem, WindowSource,
};
#[cfg(feature = "context")]
pub use context::{
    ContextBudget, ContextConfig, ExactCounter, FixedCost, HeuristicCounter, StagedContext,
    SummaryConfig,
};
pub use error::{AgentError, AgentErrorKind, ConfigError, StoreError, StoreErrorKind};
pub use event::{
    AgentEvent, Phase, ResetReason, RevokeReason, SkillHiddenReason, ToolProgress, Warning,
};
pub use fence::{Fence, fence};
pub use ids::{
    ApprovalId, BoxFuture, IdempotencyKey, NameError, NameKind, Seq, SessionId, Timestamp,
    ToolName, ToolkitName, TurnId,
};
/// The `schemars` crate the typed tools use, so that an app can `#[derive(JsonSchema)]` without a dependency of
/// its own that has to match the version. Add `#[schemars(crate = "llm_discovery_agent::schemars")]` to the type.
#[cfg(feature = "schemars")]
#[cfg_attr(docsrs, doc(cfg(feature = "schemars")))]
pub use llm_discovery_client::schemars;
pub use outcome::{
    BudgetKind, CancelReason, InputRejection, ModelFailure, RunOutcome, Seam, Step, StopReason,
    Stopped, UsageTotals,
};
pub use policy::{
    AllowAll, ApprovalConfig, ApprovalDecision, ApprovalRequest, Approver, ApproverFn, AskDetail,
    Checkpoint, Decision, DenyReason, DetailError, Grant, GrantId, GrantImport, GrantKey,
    GrantRefusal, GrantScope, GrantSink, GrantSinkError, GrantsView, Hook, HookAction,
    RefusedGrant, RepeatDenied, Severity, SinkContext, StandingGrants, Subject, SubjectAction,
    SubjectKind, ToolPolicy, Verdict,
};
pub use pool::{
    FallbackPolicy, InOrder, MAX_COOLDOWN, ModelPool, ModelPoolBuilder, ModelRequirements,
    ModelSelector, ModelSlot, NewOriginTrust, OriginLimits, RecordSource, RefreshPolicy,
    RefreshScope, ServerTraits, SlotOptions, SlotTier, SlotTrust,
};
pub use redact::Redactor;
pub use run::{AgentRun, InputMessage, Provenance, RunOverrides, StopHandle, TurnInput};
#[cfg(feature = "file-store")]
pub use session::file::{FileStore, FileStoreBuilder};
pub use session::{
    CompactionStats, HistoryStore, LoadReport, MemoryStore, NewRecord, Opened, Record,
    RecordFinish, SeqGap, Session, SessionState, SkipReason, SkippedLine, StoreLock,
};
pub use skill::{
    CatalogueEntry, ListedSkill, MAX_SKILL_BYTES, MatchTriggers, SelectAll, Skill, SkillConfig,
    SkillError, SkillName, SkillSelector, SkillSet, SkillSource, SkillTrust, ToolGating,
};
pub use sub::{AgentTool, BudgetShare};
pub use supervisor::{
    AdmissionError, DrainReport, Supervisor, SupervisorConfig, SupervisorStats, TurnHandle,
};
pub use tool::{
    CallAdmission, FnTool, SourceTrust, Tool, ToolContext, ToolError, ToolExchange, ToolResult,
    ToolSet, ToolSource, ToolTraits,
};
#[cfg(feature = "schemars")]
pub use tool::{Typed, TypedTool};
pub use toolkit::{
    CatalogueHit, CatalogueItem, CatalogueKind, CatalogueSearch, DormantReason, LoadVia,
    LoadedToolkit, MAX_TOOLKIT_DESCRIPTION_BYTES, MAX_TOOLKIT_GUIDE_BYTES, MAX_TOOLKIT_TAGS,
    MAX_TOOLKIT_TOOLS, MAX_TOOLKITS, SearchError, SearchOffer, Toolkit, ToolkitConfig, ToolkitCost,
    ToolkitDropReason, ToolkitError, ToolkitInfo, UnloadReason, WordMatch,
};

/// Troubleshooting: the errors and stops the agent returns and what to do about each.
pub mod troubleshooting {
    #![doc = include_str!("../docs/errors.md")]
}

/// The on-disk session format (format v1) that the file store reads and writes.
pub mod session_format {
    #![doc = include_str!("../docs/session-format.md")]
}

/// Toolkits: groups of tools the model loads on demand, the catalogue and search, and the schema budget.
pub mod toolkits_guide {
    #![doc = include_str!("../docs/toolkits.md")]
}

/// Approvals and grants: asks, scopes, seeding, the grant sink and revocation.
pub mod approvals_guide {
    #![doc = include_str!("../docs/approvals.md")]
}

/// The fs toolkit: six file tools over the sandbox, and the policy that asks before a path outside it.
#[cfg(feature = "fs-tools")]
#[cfg_attr(docsrs, doc(cfg(feature = "fs-tools")))]
pub mod fs_tools_guide {
    #![doc = include_str!("../docs/fs-tools.md")]
}
