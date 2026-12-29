//! The agent, its builder and the contexts the seams see (TRD 4.3, 4.4).
//!
//! Step 2.1 holds the signatures and the checks the vocabulary allows. The turn loop behind `run` and `run_in`
//! is step 2.2, the build-time wiring checks are 2.2b.

use std::collections::{HashMap, HashSet};
use std::num::{NonZeroU32, NonZeroUsize};
use std::sync::Arc;
use std::time::Duration;

use llm_discovery::CancelToken;
use llm_discovery_client::{Message, ModelInfo};

use crate::config::{AgentConfig, Budget, Priority, Sampling, ToolExecution};
#[cfg(feature = "context")]
use crate::context::{ContextBudget, FixedCost, WindowSource};
use crate::context::{ContextManager, PromptSource, TokenCounter};
use crate::dispatch::Dispatcher;
use crate::error::{AgentError, ConfigError};
use crate::ids::{NameError, NameKind, SessionId, ToolName, ToolkitName, TurnId};
use crate::obs::{self, Unbounded};
use crate::policy::{
    AllowAll, Approver, Grant, GrantId, GrantImport, GrantLimits, GrantSink, GrantSinkError,
    GrantState, GrantsView, Hook, StandingGrants, ToolPolicy,
};
use crate::pool::{ModelPool, ModelRequirements};
use crate::redact::Redactor;
use crate::run::turn::{self, ChildSetup, TurnSetup};
use crate::run::{AgentRun, StopHandle, TurnInput};
use crate::session::{Busy, Session};
use crate::skill::{
    SelectAll, SkillName, SkillSelector, SkillSet, SkillSource, SkillTrust, ToolGating,
};
use crate::tool::dispatcher::ToolDispatcher;
use crate::tool::{Tool, ToolSet};
use crate::toolkit::budget;
use crate::toolkit::{CatalogueSearch, MAX_TOOLKITS, Toolkit, ToolkitCost, ToolkitError};
#[cfg(feature = "context")]
use llm_discovery_client::ChatRequest;

/// What a run carries for the app. `C` is never inspected (D1).
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::{Priority, RunContext};
///
/// let cx = RunContext::new("app state").with_priority(Priority::Background);
/// assert_eq!(*cx.app(), "app state");
/// ```
pub struct RunContext<C = ()> {
    app: Arc<C>,
    cancel: CancelToken,
    priority: Option<Priority>,
}

impl<C: Send + Sync + 'static> RunContext<C> {
    /// A context around the app's value.
    #[must_use]
    pub fn new(app: C) -> Self {
        Self {
            app: Arc::new(app),
            cancel: CancelToken::new(),
            priority: None,
        }
    }

    /// Cancels the run with `token`: a child is taken, and cancelling it gives `CancelReason::User`.
    #[must_use]
    pub fn with_cancel(mut self, token: CancelToken) -> Self {
        self.cancel = token.child();
        self
    }

    /// Sets the priority, over the agent's.
    #[must_use]
    pub fn with_priority(mut self, p: Priority) -> Self {
        self.priority = Some(p);
        self
    }
}

impl<C> RunContext<C> {
    /// The app's value.
    #[must_use]
    pub fn app(&self) -> &C {
        &self.app
    }

    /// The priority set on this context.
    #[must_use]
    pub fn priority(&self) -> Option<Priority> {
        self.priority
    }

    /// The token that cancels the run.
    #[must_use]
    pub fn cancel_token(&self) -> &CancelToken {
        &self.cancel
    }
}

impl Default for RunContext<()> {
    fn default() -> Self {
        Self::new(())
    }
}

impl<C> std::fmt::Debug for RunContext<C> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RunContext")
            .field("priority", &self.priority)
            .finish_non_exhaustive()
    }
}

/// What is left of the turn's limits. `None` means unlimited.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BudgetRemaining {
    /// Steps left.
    pub steps: u32,
    /// Input tokens left.
    pub input_tokens: Option<u64>,
    /// Output tokens left.
    pub output_tokens: Option<u64>,
    /// Tool calls left.
    pub tool_calls: Option<u32>,
    /// Model calls left.
    pub model_calls: Option<u32>,
    /// Time left before the deadline.
    pub time: Option<Duration>,
}

impl BudgetRemaining {
    /// What a fresh turn with `max_steps` has left.
    #[must_use]
    pub fn new(steps: u32) -> Self {
        Self {
            steps,
            input_tokens: None,
            output_tokens: None,
            tool_calls: None,
            model_calls: None,
            time: None,
        }
    }
}

struct TurnInner<C> {
    app: Arc<C>,
    turn_id: TurnId,
    session: Option<SessionId>,
    step: u32,
    model: ModelInfo,
    priority: Priority,
    cancel: CancelToken,
    remaining: BudgetRemaining,
    /// The turn's absolute deadline. `remaining.time` is a snapshot taken at the start of a step; a tool or an
    /// approval wait that starts later must race this instant instead (D84).
    deadline: Option<tokio::time::Instant>,
    depth: u32,
    active_skills: Vec<(SkillName, SkillTrust)>,
    /// The parent's approver, for a child turn that inherits it (D107).
    inherited_approver: Option<Arc<dyn Approver<C>>>,
    /// Reads the live grants (D246). `None` is an empty view.
    grants: Option<GrantsSource>,
    /// The toolkits loaded now, in load order (D177).
    loaded_toolkits: Vec<ToolkitName>,
}

/// Reads the live grants for `TurnContext::grants`. Set by the loop; a context built any other way has none.
pub(crate) type GrantsSource = Arc<dyn Fn() -> GrantsView + Send + Sync>;

/// What the seams see. Cheap to clone (an `Arc`).
pub struct TurnContext<C = ()> {
    inner: Arc<TurnInner<C>>,
}

impl<C> Clone for TurnContext<C> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

// The with_* setters are used by the loop in step 2.2.
#[cfg_attr(not(test), allow(dead_code))]
impl<C> TurnContext<C> {
    /// A context for a new turn at step 0 and depth 0.
    pub(crate) fn new(app: Arc<C>, turn_id: TurnId, model: ModelInfo, cancel: CancelToken) -> Self {
        Self {
            inner: Arc::new(TurnInner {
                app,
                turn_id,
                session: None,
                step: 0,
                model,
                priority: Priority::default(),
                cancel,
                remaining: BudgetRemaining::default(),
                deadline: None,
                depth: 0,
                active_skills: Vec::new(),
                inherited_approver: None,
                grants: None,
                loaded_toolkits: Vec::new(),
            }),
        }
    }

    fn edit(self, f: impl FnOnce(&mut TurnInner<C>)) -> Self {
        let mut inner = match Arc::try_unwrap(self.inner) {
            Ok(inner) => inner,
            Err(shared) => TurnInner {
                app: Arc::clone(&shared.app),
                turn_id: shared.turn_id.clone(),
                session: shared.session.clone(),
                step: shared.step,
                model: shared.model.clone(),
                priority: shared.priority,
                cancel: shared.cancel.clone(),
                remaining: shared.remaining,
                deadline: shared.deadline,
                depth: shared.depth,
                active_skills: shared.active_skills.clone(),
                inherited_approver: shared.inherited_approver.clone(),
                grants: shared.grants.clone(),
                loaded_toolkits: shared.loaded_toolkits.clone(),
            },
        };
        f(&mut inner);
        Self {
            inner: Arc::new(inner),
        }
    }

    /// Sets the session.
    #[must_use]
    pub(crate) fn with_session(self, session: Option<SessionId>) -> Self {
        self.edit(|i| i.session = session)
    }

    /// Sets the step.
    #[must_use]
    pub(crate) fn with_step(self, step: u32) -> Self {
        self.edit(|i| i.step = step)
    }

    /// Sets the model.
    #[must_use]
    pub(crate) fn with_model(self, model: ModelInfo) -> Self {
        self.edit(|i| i.model = model)
    }

    /// Sets the priority.
    #[must_use]
    pub(crate) fn with_priority(self, priority: Priority) -> Self {
        self.edit(|i| i.priority = priority)
    }

    /// Sets what is left of the budget.
    #[must_use]
    pub(crate) fn with_remaining(self, remaining: BudgetRemaining) -> Self {
        self.edit(|i| i.remaining = remaining)
    }

    /// Sets the turn's absolute deadline.
    #[must_use]
    pub(crate) fn with_deadline(self, deadline: Option<tokio::time::Instant>) -> Self {
        self.edit(|i| i.deadline = deadline)
    }

    /// The turn's absolute deadline, when it has one.
    #[must_use]
    pub(crate) fn deadline(&self) -> Option<tokio::time::Instant> {
        self.inner.deadline
    }

    /// Sets the depth.
    #[must_use]
    pub(crate) fn with_depth(self, depth: u32) -> Self {
        self.edit(|i| i.depth = depth)
    }

    /// Sets the approver a child turn inherits from its parent (D107).
    #[must_use]
    pub(crate) fn with_inherited_approver(self, approver: Option<Arc<dyn Approver<C>>>) -> Self {
        self.edit(|i| i.inherited_approver = approver)
    }

    /// The approver this turn inherits from its parent, when it is a child that does.
    #[must_use]
    pub(crate) fn inherited_approver(&self) -> Option<&Arc<dyn Approver<C>>> {
        self.inner.inherited_approver.as_ref()
    }

    /// Sets the active skills.
    #[must_use]
    pub(crate) fn with_active_skills(self, skills: Vec<(SkillName, SkillTrust)>) -> Self {
        self.edit(|i| i.active_skills = skills)
    }

    /// Sets where the live grants are read from (D246).
    #[must_use]
    pub(crate) fn with_grants_source(self, source: GrantsSource) -> Self {
        self.edit(|i| i.grants = Some(source))
    }

    /// Sets the loaded toolkits.
    #[must_use]
    pub(crate) fn with_loaded_toolkits(self, names: Vec<ToolkitName>) -> Self {
        self.edit(|i| i.loaded_toolkits = names)
    }

    /// The live grants, read at each call: the standing set, this `Session` object's set and this turn's set. A
    /// `GrantsView` already obtained is a snapshot and does not change (D246).
    #[must_use]
    pub fn grants(&self) -> GrantsView {
        // a context the loop did not build has no source: an empty view. AP2 sets the source in the loop.
        self.inner
            .grants
            .as_ref()
            .map_or_else(GrantsView::default, |source| source())
    }

    /// The toolkits loaded now, in load order.
    #[must_use]
    pub fn loaded_toolkits(&self) -> &[ToolkitName] {
        &self.inner.loaded_toolkits
    }

    /// The app's value.
    #[must_use]
    pub fn app(&self) -> &C {
        &self.inner.app
    }

    /// The turn.
    #[must_use]
    pub fn turn_id(&self) -> &TurnId {
        &self.inner.turn_id
    }

    /// The session, for a session turn.
    #[must_use]
    pub fn session(&self) -> Option<&SessionId> {
        self.inner.session.as_ref()
    }

    /// The step, from 0.
    #[must_use]
    pub fn step(&self) -> u32 {
        self.inner.step
    }

    /// The model of this step.
    #[must_use]
    pub fn model(&self) -> &ModelInfo {
        &self.inner.model
    }

    /// The turn's priority.
    #[must_use]
    pub fn priority(&self) -> Priority {
        self.inner.priority
    }

    /// Cancelled when the turn stops.
    #[must_use]
    pub fn cancel(&self) -> &CancelToken {
        &self.inner.cancel
    }

    /// What is left of the limits.
    #[must_use]
    pub fn remaining(&self) -> BudgetRemaining {
        self.inner.remaining
    }

    /// How deep a sub-agent runs; 0 for a top-level turn.
    #[must_use]
    pub fn depth(&self) -> u32 {
        self.inner.depth
    }

    /// The skills loaded in this turn, with their trust (D72, D95).
    #[must_use]
    pub fn active_skills(&self) -> &[(SkillName, SkillTrust)] {
        &self.inner.active_skills
    }
}

impl<C> std::fmt::Debug for TurnContext<C> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TurnContext")
            .field("turn_id", &self.inner.turn_id)
            .field("step", &self.inner.step)
            .field("depth", &self.inner.depth)
            .finish_non_exhaustive()
    }
}

// The tools, skills and approval fields are read by steps 2.2b onward.
#[allow(dead_code)]
pub(crate) struct AgentInner<C> {
    pub(crate) pool: ModelPool,
    pub(crate) config: AgentConfig,
    pub(crate) system: Option<String>,
    pub(crate) prompt_sources: Vec<Arc<dyn PromptSource<C>>>,
    pub(crate) tools: ToolSet<C>,
    pub(crate) skills: Vec<SkillSet>,
    pub(crate) skill_sources: Vec<Arc<dyn SkillSource>>,
    pub(crate) skill_selector: Arc<dyn SkillSelector<C>>,
    pub(crate) policy: Arc<dyn ToolPolicy<C>>,
    pub(crate) approver: Option<Arc<dyn Approver<C>>>,
    pub(crate) inherit_approver: bool,
    pub(crate) allow_unapproved_marked_tools: bool,
    pub(crate) hooks: Vec<Arc<dyn Hook<C>>>,
    pub(crate) context: Option<Arc<dyn ContextManager>>,
    pub(crate) counter: Option<Arc<dyn TokenCounter>>,
    pub(crate) dispatcher: Arc<dyn Dispatcher<C>>,
    pub(crate) requirements: ModelRequirements,
    pub(crate) redactor: Arc<Redactor>,
    pub(crate) redact_content: bool,
    /// The registered toolkits, in registration order (D171).
    pub(crate) toolkits: Vec<Toolkit<C>>,
    /// The app's catalogue search, when it set one (D184).
    pub(crate) catalogue_search: Option<Arc<dyn CatalogueSearch<C>>>,
    /// The grant state: the standing set, the sink, the mode and the id counter (P-SEC-H1).
    pub(crate) grants: Arc<GrantState>,
    /// What the registered toolkits run at every turn start with the session store's location; fails closed
    /// (P-SEC-M2). Collected from the toolkits at `build()`.
    pub(crate) turn_start: Vec<TurnStartHook>,
    /// What each toolkit's schemas cost per counter, counted once per (toolkit, counter) (§3.9, D262).
    pub(crate) cost_memo: budget::CostMemo,
}

/// What the turn-start hook reports when it cannot protect a location. The fs toolkit then refuses every write
/// (P-SEC-M2). The text names no path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct FsProtectError(pub(crate) &'static str);

impl std::fmt::Display for FsProtectError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0)
    }
}

/// Called at every turn start with the session store's location (`None` for a store with none). An `Err` makes
/// the fs tools refuse every write for the agent: the hook fails closed (P-SEC-M2).
pub(crate) type TurnStartHook =
    Arc<dyn Fn(Option<&std::path::Path>) -> Result<(), FsProtectError> + Send + Sync>;

/// A configured agent: cheap to clone, shares everything.
pub struct Agent<C = ()> {
    inner: Arc<AgentInner<C>>,
}

impl<C> Clone for Agent<C> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl Agent<()> {
    /// A builder for an agent without app context.
    #[must_use]
    pub fn builder(models: impl Into<ModelPool>) -> AgentBuilder<()> {
        AgentBuilder::new(models)
    }

    /// One transient turn with `RunContext::default()` (D103).
    pub fn ask(&self, text: impl Into<String>) -> AgentRun {
        self.run(Vec::new(), TurnInput::text(text), RunContext::default())
    }

    /// One session turn with `RunContext::default()` (D103).
    pub fn chat(&self, session: &Session, text: impl Into<String>) -> AgentRun {
        self.run_in(session, TurnInput::text(text), RunContext::default())
    }
}

impl<C: Send + Sync + 'static> Agent<C> {
    /// One turn over an explicit history. Nothing is persisted.
    ///
    /// The run needs a tokio runtime to be polled. Nothing happens until the first poll.
    pub fn run(&self, history: Vec<Message>, input: TurnInput, cx: RunContext<C>) -> AgentRun {
        self.start(history, input, cx, None, None, None)
    }

    /// A transient turn that is a sub-agent's: depth, inherited approver, shared counters and limits (D107).
    pub(crate) fn run_child(
        &self,
        input: TurnInput,
        cx: RunContext<C>,
        child: ChildSetup<C>,
    ) -> AgentRun {
        self.start(Vec::new(), input, cx, None, None, Some(child))
    }

    fn start(
        &self,
        history: Vec<Message>,
        input: TurnInput,
        cx: RunContext<C>,
        session: Option<Session>,
        busy: Option<Busy>,
        child: Option<ChildSetup<C>>,
    ) -> AgentRun {
        let turn_id = TurnId::generate();
        let stop = StopHandle::with_token(cx.cancel.clone());
        let priority = cx.priority.unwrap_or(self.inner.config.priority);
        let setup = TurnSetup {
            agent: Arc::clone(&self.inner),
            app: Arc::clone(&cx.app),
            history,
            input,
            turn_id: turn_id.clone(),
            stop: stop.clone(),
            priority,
            session,
            busy,
            child,
        };
        AgentRun::start(turn_id, stop, move |emitter| turn::run(setup, emitter))
    }

    /// One turn in a session: lock, load, close an open turn (D84), run, append as it goes.
    ///
    /// A second concurrent `run_in` on the same session gives `AdmissionError::SessionBusy` at once, as the
    /// first and only event.
    pub fn run_in(&self, session: &Session, input: TurnInput, cx: RunContext<C>) -> AgentRun {
        self.start(Vec::new(), input, cx, Some(session.clone()), None, None)
    }

    /// A `run_in` whose session the supervisor already took: `busy` is the mark it holds (D49).
    pub(crate) fn run_admitted(
        &self,
        session: &Session,
        busy: Busy,
        input: TurnInput,
        cx: RunContext<C>,
    ) -> AgentRun {
        self.start(
            Vec::new(),
            input,
            cx,
            Some(session.clone()),
            Some(busy),
            None,
        )
    }

    /// The configuration.
    #[must_use]
    pub fn config(&self) -> &AgentConfig {
        &self.inner.config
    }

    /// The model pool.
    #[must_use]
    pub fn pool(&self) -> &ModelPool {
        &self.inner.pool
    }

    /// The redactor, to share with a `FileStore` (D104).
    #[must_use]
    pub fn redactor(&self) -> Arc<Redactor> {
        Arc::clone(&self.inner.redactor)
    }

    /// A `FileStore` builder for `root` that already has this agent's redactor, so the session files are scrubbed
    /// of every secret the agent knows. This is the safe way to open a store for an agent:
    /// `agent.file_store("./sessions").build()?`. (`FileStore::builder(root)` alone scrubs nothing.)
    #[cfg(feature = "file-store")]
    #[cfg_attr(docsrs, doc(cfg(feature = "file-store")))]
    pub fn file_store(
        &self,
        root: impl Into<std::path::PathBuf>,
    ) -> crate::session::file::FileStoreBuilder {
        crate::session::file::FileStore::builder(root).redactor(self.redactor())
    }

    /// The model requirements of this agent.
    #[must_use]
    pub fn requirements(&self) -> &ModelRequirements {
        &self.inner.requirements
    }

    /// The dispatcher, for the tests of `prepare` and the offer.
    #[cfg(test)]
    pub(crate) fn dispatcher(&self) -> Arc<dyn Dispatcher<C>> {
        Arc::clone(&self.inner.dispatcher)
    }

    /// The schema cost of each registered toolkit for the default model slot, the first of the pool (UX-H5,
    /// D257). Each cost is the count of the toolkit's specs as the schema budget counts them; the `room` is the
    /// effective budget less the base tools and the two toolkit tools, and is `None` when the slot's window is not
    /// known. A toolkit with `tokens > room` is never catalogued. Empty for an agent with no toolkits.
    #[must_use]
    pub fn toolkit_costs(&self) -> Vec<ToolkitCost> {
        costs_for_default_slot(
            &self.inner.pool,
            &self.inner.tools,
            &self.inner.toolkits,
            &self.inner.skills,
            &self.inner.config,
        )
    }

    /// The live standing (Always) grants, oldest first.
    #[must_use]
    pub fn standing_grants(&self) -> Vec<Grant> {
        self.inner.grants.standing_grants()
    }

    /// What `AgentBuilder::grants` imported at build: the grants held and the ones refused, with a reason.
    #[must_use]
    pub fn standing_import(&self) -> &GrantImport {
        self.inner.grants.standing_import()
    }

    /// Session-scope grants for one `Session` object, from the app's own store. Call it after opening or
    /// creating the session, before its first turn. Each goes through the strict rules and the owning policy's
    /// `accept_grant`, and gets a fresh id (D244, D247). Under `StandingGrants::PerSession` it also accepts the
    /// user's Always grants for this session.
    pub fn seed_session_grants(
        &self,
        session: &Session,
        grants: impl IntoIterator<Item = Grant>,
    ) -> GrantImport {
        self.inner
            .grants
            .import_session(&self.inner.policy, session, grants.into_iter().collect())
    }

    /// Removes a standing grant at once, even during a busy turn, then awaits the sink's `revoke` under
    /// `sink_timeout`. `Ok(false)` means there is no such live grant.
    ///
    /// # Errors
    ///
    /// The sink's error. The grant is gone from memory either way.
    pub async fn revoke_standing(&self, id: GrantId) -> Result<bool, GrantSinkError> {
        self.inner.grants.revoke_standing(id).await
    }

    /// Removes a Session grant of `session` at once, then awaits the sink's `revoke`. `Ok(false)`: no such live
    /// grant.
    ///
    /// # Errors
    ///
    /// The sink's error. The grant is gone from memory either way.
    pub async fn revoke_session_grant(
        &self,
        session: &Session,
        id: GrantId,
    ) -> Result<bool, GrantSinkError> {
        self.inner.grants.revoke_session_grant(session, id).await
    }

    /// Removes every grant held in `session`'s own set, and returns how many there were: its Session grants,
    /// and, under `StandingGrants::PerSession`, its Always grants too. Each removal is sent to
    /// `GrantSink::revoke`.
    ///
    /// # Errors
    ///
    /// The first sink error. The grants are gone from memory either way.
    pub async fn clear_session_grants(&self, session: &Session) -> Result<usize, GrantSinkError> {
        self.inner.grants.clear_session_grants(session).await
    }
}

impl<C> std::fmt::Debug for Agent<C> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Agent")
            .field("tools", &self.inner.tools)
            .field("hooks", &self.inner.hooks.len())
            .field("skills", &self.inner.skills.len())
            .finish_non_exhaustive()
    }
}

/// Builds an [`Agent`].
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::{mock::MockChatModel, Agent};
///
/// let agent = Agent::builder(llm_discovery_agent_core::ModelPool::single(MockChatModel::new("m")))
///     .system("You are terse.")
///     .build()
///     .unwrap();
/// assert_eq!(agent.config().budget.max_steps.get(), 20);
/// ```
pub struct AgentBuilder<C = ()> {
    pool: ModelPool,
    config: AgentConfig,
    overrides: Overrides,
    system: Option<String>,
    prompt_sources: Vec<Arc<dyn PromptSource<C>>>,
    tools: ToolSet<C>,
    skills: Vec<SkillSet>,
    skill_sources: Vec<Arc<dyn SkillSource>>,
    skill_selector: Option<Arc<dyn SkillSelector<C>>>,
    policy: Option<Arc<dyn ToolPolicy<C>>>,
    approver: Option<Arc<dyn Approver<C>>>,
    inherit_approver: bool,
    allow_unapproved_marked_tools: bool,
    hooks: Vec<Arc<dyn Hook<C>>>,
    context: Option<Arc<dyn ContextManager>>,
    without_context: bool,
    counter: Option<Arc<dyn TokenCounter>>,
    redact_content: bool,
    requirements: ModelRequirements,
    secrets: Vec<String>,
    redactor: Option<Arc<Redactor>>,
    toolkits: Vec<Toolkit<C>>,
    catalogue_search: Option<Arc<dyn CatalogueSearch<C>>>,
    grant_sink: Option<Arc<dyn GrantSink>>,
    grant_seeds: Vec<Grant>,
    standing_mode: StandingGrants,
}

/// What the shortcut setters of the builder ask for. They are kept apart from the configuration and applied over
/// it in `build()`, so `.config(c)` never drops one, whatever the order of the calls.
#[derive(Default)]
struct Overrides {
    budget: Option<Budget>,
    max_steps: Option<NonZeroU32>,
    deadline: Option<Duration>,
    tool_timeout: Option<Option<Duration>>,
    tool_execution: Option<ToolExecution>,
    sampling: Option<Sampling>,
    gating: Option<ToolGating>,
    approval_timeout: Option<Option<Duration>>,
}

impl Overrides {
    /// `config` with every override applied: the whole budget first, then the single budget fields over it.
    fn apply(self, mut config: AgentConfig) -> AgentConfig {
        if let Some(budget) = self.budget {
            config.budget = budget;
        }
        if let Some(n) = self.max_steps {
            config.budget.max_steps = n;
        }
        if let Some(d) = self.deadline {
            config.budget.deadline = Some(d);
        }
        if let Some(d) = self.tool_timeout {
            config.tool_timeout = d;
        }
        if let Some(execution) = self.tool_execution {
            config.tool_execution = execution;
        }
        if let Some(sampling) = self.sampling {
            config.sampling = sampling;
        }
        if let Some(gating) = self.gating {
            config.skills.gating = gating;
        }
        if let Some(d) = self.approval_timeout {
            config.approval.timeout = d;
        }
        config
    }
}

impl<C: Send + Sync + 'static> AgentBuilder<C> {
    /// A builder. For a non-unit `C`: `AgentBuilder::<App>::new(pool)`.
    #[must_use]
    pub fn new(models: impl Into<ModelPool>) -> Self {
        Self {
            pool: models.into(),
            config: AgentConfig::default(),
            overrides: Overrides::default(),
            system: None,
            prompt_sources: Vec::new(),
            tools: ToolSet::new(),
            skills: Vec::new(),
            skill_sources: Vec::new(),
            skill_selector: None,
            policy: None,
            approver: None,
            inherit_approver: false,
            allow_unapproved_marked_tools: false,
            hooks: Vec::new(),
            context: None,
            without_context: false,
            counter: None,
            redact_content: false,
            requirements: ModelRequirements::default(),
            secrets: Vec::new(),
            redactor: None,
            toolkits: Vec::new(),
            catalogue_search: None,
            grant_sink: None,
            grant_seeds: Vec::new(),
            standing_mode: StandingGrants::default(),
        }
    }

    /// Sets the system prompt.
    #[must_use]
    pub fn system(mut self, text: impl Into<String>) -> Self {
        self.system = Some(text.into());
        self
    }

    /// Adds a prompt source.
    #[must_use]
    pub fn prompt_source(mut self, s: impl PromptSource<C> + 'static) -> Self {
        self.prompt_sources.push(Arc::new(s));
        self
    }

    /// Adds a tool.
    #[must_use]
    pub fn tool(mut self, t: impl Tool<C> + 'static) -> Self {
        self.tools.tools.push(Arc::new(t));
        self
    }

    /// Adds a set of tools and sources.
    #[must_use]
    pub fn tools(mut self, set: ToolSet<C>) -> Self {
        self.tools.tools.extend(set.tools);
        self.tools.sources.extend(set.sources);
        self
    }

    /// Adds a static skill set; checked at build (D97). Repeatable.
    #[must_use]
    pub fn skills(mut self, set: SkillSet) -> Self {
        self.skills.push(set);
        self
    }

    /// Adds a dynamic skill source (D67). Repeatable.
    #[must_use]
    pub fn skill_source(mut self, source: impl SkillSource + 'static) -> Self {
        self.skill_sources.push(Arc::new(source));
        self
    }

    /// Sets the skill selector; the default is `SelectAll`.
    #[must_use]
    pub fn skill_selector(mut self, s: impl SkillSelector<C> + 'static) -> Self {
        self.skill_selector = Some(Arc::new(s));
        self
    }

    /// Sets the policy; the default is `AllowAll`. The approval floor applies either way (D78).
    #[must_use]
    pub fn policy(mut self, p: impl ToolPolicy<C> + 'static) -> Self {
        self.policy = Some(Arc::new(p));
        self
    }

    /// Registers a toolkit (D171). The model loads it on demand; until it does, its tools are neither offered nor
    /// callable. Repeatable. `build()` checks it: the limits of [`Toolkit::validate`], a tool or toolkit name used
    /// twice, and a toolkit that needs a policy the agent does not have (`PolicyMissing`).
    #[must_use]
    pub fn toolkit(mut self, kit: Toolkit<C>) -> Self {
        self.toolkits.push(kit);
        self
    }

    /// Sets the catalogue search that `find_tools` uses; the default is [`WordMatch`](crate::WordMatch) (D184).
    #[must_use]
    pub fn catalogue_search(mut self, s: impl CatalogueSearch<C> + 'static) -> Self {
        self.catalogue_search = Some(Arc::new(s));
        self
    }

    /// Registers the fs toolkit (and `fs_manage` with `delete_file` and `move_file` when
    /// [`FsAccess::with_delete_and_move`](crate::fs_tools::FsAccess::with_delete_and_move) is on) and wraps the
    /// policy in the toolkit's own (D255): the policy set so far, or `AllowAll`, becomes its fallback. Call it after `policy(..)`: a policy set afterwards replaces the wrap,
    /// and `build()` then fails with `ToolkitError::PolicyMissing`.
    #[cfg(feature = "fs-tools")]
    #[cfg_attr(docsrs, doc(cfg(feature = "fs-tools")))]
    #[must_use]
    pub fn fs_tools(mut self, access: crate::fs_tools::FsAccess) -> Self {
        let fallback: Arc<dyn ToolPolicy<C>> =
            self.policy.take().unwrap_or_else(|| Arc::new(AllowAll));
        self.policy = Some(Arc::new(access.policy().with_fallback(fallback)));
        // every turn protects the session store's folder before any tool runs (D255); the toolkit carries the hook,
        // so an app that registers the toolkit by hand gets it too
        let manage = access
            .delete_and_move()
            .then(|| access.manage_toolkit::<C>());
        let this = self.toolkit(access.toolkit());
        match manage {
            Some(manage) => this.toolkit(manage),
            None => this,
        }
    }

    /// Sets the sink that receives every Session and Always grant and every revoke (D245). Without one,
    /// `Always` is not offered.
    #[must_use]
    pub fn grant_sink(mut self, sink: impl GrantSink + 'static) -> Self {
        self.grant_sink = Some(Arc::new(sink));
        self
    }

    /// Standing (Always) grants from the app's own store, validated at `build()`. Never a build error: a refusal
    /// is in [`Agent::standing_import`] (D244). Repeatable.
    #[must_use]
    pub fn grants(mut self, standing: impl IntoIterator<Item = Grant>) -> Self {
        self.grant_seeds.extend(standing);
        self
    }

    /// Where Always grants are held; the default is one set for the agent (D269).
    #[must_use]
    pub fn standing_grants_mode(mut self, mode: StandingGrants) -> Self {
        self.standing_mode = mode;
        self
    }

    /// Sets the approver.
    #[must_use]
    pub fn approver(mut self, a: impl Approver<C> + 'static) -> Self {
        self.approver = Some(Arc::new(a));
        self
    }

    /// Uses the parent's approver; for a child agent behind `AgentTool` (D107).
    ///
    /// `build()` cannot tell a child from a top-level agent, so it accepts this as an approval path. A top-level
    /// run with no parent approver fails closed: every call that needs approval is denied with `NoApprover`.
    #[must_use]
    pub fn inherit_approver(mut self) -> Self {
        self.inherit_approver = true;
        self
    }

    /// Allows tools marked `requires_approval` without an approver. Tests only: the runtime floor still
    /// denies (D78).
    #[must_use]
    pub fn allow_unapproved_marked_tools(mut self) -> Self {
        self.allow_unapproved_marked_tools = true;
        self
    }

    /// Adds a hook. Several run in order.
    #[must_use]
    pub fn hook(mut self, h: impl Hook<C> + 'static) -> Self {
        self.hooks.push(Arc::new(h));
        self
    }

    /// Sets the context manager.
    #[must_use]
    pub fn context(mut self, m: impl ContextManager + 'static) -> Self {
        self.context = Some(Arc::new(m));
        self.without_context = false;
        self
    }

    /// Turns context management off: the view goes to the model as it is.
    #[must_use]
    pub fn without_context_management(mut self) -> Self {
        self.context = None;
        self.without_context = true;
        self
    }

    /// Sets the token counter used for the re-count after every hook and after the origin permit (D89). The
    /// default is the heuristic. A counter that panics gives the heuristic for that call (D90).
    ///
    /// This counter feeds only that re-count, which has no model slot. To use the server's count (an
    /// [`ExactCounter`](crate::ExactCounter)) for the fit of every step, give it to
    /// [`StagedContext::with_counter`](crate::StagedContext::with_counter); an `ExactCounter` given here counts
    /// with the heuristic.
    #[must_use]
    pub fn token_counter(mut self, counter: impl TokenCounter + 'static) -> Self {
        self.counter = Some(Arc::new(counter));
        self
    }

    /// Scrubs the registered secrets and the built-in patterns from message text and reasoning in events and
    /// outcomes too (D55), and from tool arguments, tool output and tool errors, and the human input a store
    /// keeps. Off by default. Always scrubbed, with or without it: a tool's refusal or failure text, a model
    /// failure's message, a `Hook` stop's code and message, and the reason of a `StoreError::Backend` that a
    /// turn reports. Notices are the application's own text and are never scrubbed; neither are file paths.
    #[must_use]
    pub fn redact_content(mut self, yes: bool) -> Self {
        self.redact_content = yes;
        self
    }

    /// Sets the model requirements.
    #[must_use]
    pub fn requirements(mut self, r: ModelRequirements) -> Self {
        self.requirements = r;
        self
    }

    /// Sets the whole configuration.
    ///
    /// The shortcut setters (`max_steps`, `deadline`, `budget`, `tool_timeout`, `parallel_tools`, `sampling`,
    /// `skill_gating`, `approval_timeout`) are applied over it when the agent is built, so the order of the
    /// calls does not matter: `.deadline(d).config(c)` and `.config(c).deadline(d)` both keep the deadline.
    #[must_use]
    pub fn config(mut self, c: AgentConfig) -> Self {
        self.config = c;
        self
    }

    /// Shortcut: the whole `budget` (steps, model calls, tokens, tool calls, deadline). `max_steps` and
    /// `deadline` set on the builder win over the same field here, in either order.
    #[must_use]
    pub fn budget(mut self, b: Budget) -> Self {
        self.overrides.budget = Some(b);
        self
    }

    /// Shortcut: `budget.max_steps`.
    #[must_use]
    pub fn max_steps(mut self, n: NonZeroU32) -> Self {
        self.overrides.max_steps = Some(n);
        self
    }

    /// Shortcut: `budget.deadline`.
    #[must_use]
    pub fn deadline(mut self, d: Duration) -> Self {
        self.overrides.deadline = Some(d);
        self
    }

    /// Shortcut: `tool_timeout`.
    #[must_use]
    pub fn tool_timeout(mut self, d: Option<Duration>) -> Self {
        self.overrides.tool_timeout = Some(d);
        self
    }

    /// Shortcut: parallel tool execution with at most `max` calls at once.
    #[must_use]
    pub fn parallel_tools(mut self, max: NonZeroUsize) -> Self {
        self.overrides.tool_execution = Some(ToolExecution::Parallel { max });
        self
    }

    /// Shortcut: `sampling`.
    #[must_use]
    pub fn sampling(mut self, s: Sampling) -> Self {
        self.overrides.sampling = Some(s);
        self
    }

    /// Shortcut: `skills.gating`.
    #[must_use]
    pub fn skill_gating(mut self, g: ToolGating) -> Self {
        self.overrides.gating = Some(g);
        self
    }

    /// Shortcut: `approval.timeout`.
    #[must_use]
    pub fn approval_timeout(mut self, d: Option<Duration>) -> Self {
        self.overrides.approval_timeout = Some(d);
        self
    }

    /// Adds a secret to scrub from logs, events and stores. At least 8 bytes, else `ConfigError` at build
    /// (D104).
    #[must_use]
    pub fn redact(mut self, secret: impl Into<String>) -> Self {
        self.secrets.push(secret.into());
        self
    }

    /// Uses a shared redactor; secrets added with `redact` are added to a copy.
    #[must_use]
    pub fn redactor(mut self, r: Arc<Redactor>) -> Self {
        self.redactor = Some(r);
        self
    }

    /// Builds the agent.
    ///
    /// # Errors
    ///
    /// A `ConfigError` for: a duplicate or invalid tool name; a source prefix that is empty or not a valid
    /// name part; a tool named like `SkillConfig.tool_name`; an invalid fence override (D81); a short secret
    /// (D104). The three build checks of outcome 9 run here too: a marked tool with no way to approve it (D78),
    /// source prefixes and the names they could collide with (D80), and a static skill set that names a tool
    /// nothing provides (D97).
    pub fn build(mut self) -> Result<Agent<C>, AgentError> {
        self.config = std::mem::take(&mut self.overrides).apply(std::mem::take(&mut self.config));
        self.config.notices.validate()?;
        self.config.fallback.validate()?;
        check_limits(&self.config)?;
        self.check_tool_names()?;
        self.check_toolkits()?;
        let has_approval_path =
            self.approver.is_some() || self.inherit_approver || self.allow_unapproved_marked_tools;
        self.tools.check_build(&self.config, has_approval_path)?;
        self.check_skill_tools()?;
        if !self.config.approval.trust_tool_hints {
            obs::tool_hints_untrusted();
        }
        let mut redactor = match &self.redactor {
            Some(shared) => (**shared).clone(),
            None => Redactor::new(),
        };
        for secret in &self.secrets {
            redactor = redactor.with_secret(secret.as_str())?;
        }
        let skill_selector = self.skill_selector.unwrap_or_else(|| Arc::new(SelectAll));
        let policy = self.policy.unwrap_or_else(|| Arc::new(AllowAll));
        for kit in &self.toolkits {
            if kit.info().requires_policy && !policy.serves_toolkit(kit.name()) {
                return Err(toolkit_config_error(&ToolkitError::PolicyMissing {
                    name: kit.name().to_string(),
                })
                .into());
            }
        }
        warn_toolkits_too_large(
            &self.pool,
            &self.tools,
            &self.toolkits,
            &self.skills,
            &self.config,
        );
        let registered_names: Vec<ToolkitName> =
            self.toolkits.iter().map(|kit| kit.name().clone()).collect();
        // the caps and the sink budget of `ApprovalConfig` apply to the seeds and to every later grant (F1)
        let grant_limits = GrantLimits::from_config(&self.config.approval);
        let (standing, import) = crate::policy::grant::import_standing_with(
            &policy,
            &registered_names,
            self.grant_seeds,
            &grant_limits,
        );
        let grants = Arc::new(
            GrantState::new(
                self.grant_sink,
                self.standing_mode,
                standing,
                import,
                registered_names,
            )
            .with_limits(grant_limits),
        );
        let context = default_context(self.context, self.without_context);
        #[cfg(feature = "context")]
        check_windows(&self.pool, context.as_ref())?;
        warn_unbounded(&self.config);
        let redactor = Arc::new(redactor);
        let turn_start: Vec<TurnStartHook> = self
            .toolkits
            .iter()
            .filter_map(Toolkit::turn_start_hook)
            .collect();
        let dispatcher = Arc::new(
            ToolDispatcher::new(
                &self.tools,
                Arc::clone(&policy),
                self.approver.clone(),
                &self.hooks,
                &self.config,
                Arc::clone(&redactor),
                self.redact_content,
            )
            .with_toolkits(self.toolkits.clone())
            .with_grants(Arc::clone(&grants)),
        );
        Ok(Agent {
            inner: Arc::new(AgentInner {
                pool: self.pool,
                config: self.config,
                system: self.system,
                prompt_sources: self.prompt_sources,
                tools: self.tools,
                skills: self.skills,
                skill_sources: self.skill_sources,
                skill_selector,
                policy,
                approver: self.approver,
                inherit_approver: self.inherit_approver,
                allow_unapproved_marked_tools: self.allow_unapproved_marked_tools,
                hooks: self.hooks,
                context,
                counter: self.counter,
                dispatcher,
                requirements: self.requirements,
                redactor,
                redact_content: self.redact_content,
                toolkits: self.toolkits,
                catalogue_search: self.catalogue_search,
                grants,
                turn_start,
                cost_memo: budget::CostMemo::default(),
            }),
        })
    }

    /// D97: a static `SkillSet` that requires a tool nothing provides is a build error.
    fn check_skill_tools(&self) -> Result<(), ConfigError> {
        let toolkit_tools: HashSet<String> = self
            .toolkits
            .iter()
            .flat_map(|kit| kit.tools().iter().map(|tool| tool.spec().name))
            .collect();
        for set in &self.skills {
            if let Err((skill, tool)) = set.validate_against(&self.tools, &toolkit_tools) {
                return Err(ConfigError::new(
                    "skills",
                    format!(
                        "the skill '{}' requires the tool '{}', which is neither registered nor under a source prefix; register the tool, or remove it from the skill's `required_tools`",
                        crate::error::echo(skill.as_str()),
                        crate::error::echo(tool.as_str())
                    ),
                ));
            }
        }
        Ok(())
    }

    /// The D173 build checks on the registered toolkits: each one's limits, unique toolkit names, and tool names
    /// that are valid and belong to one place (the base tools, one toolkit, a source prefix or a meta tool). The
    /// SkillScoped base may not name a toolkit tool (§3.4). The `PolicyMissing` check needs the final policy and
    /// runs in `build()` after it is known.
    fn check_toolkits(&self) -> Result<(), ConfigError> {
        if self.toolkits.is_empty() {
            return Ok(());
        }
        if self.toolkits.len() > MAX_TOOLKITS {
            return Err(ConfigError::new(
                "toolkits",
                format!(
                    "an agent holds at most {MAX_TOOLKITS} toolkits; remove {} of them",
                    self.toolkits.len() - MAX_TOOLKITS
                ),
            ));
        }
        let mut names: HashSet<&ToolkitName> = HashSet::new();
        for kit in &self.toolkits {
            kit.validate().map_err(|e| toolkit_config_error(&e))?;
            if !names.insert(kit.name()) {
                return Err(toolkit_config_error(&ToolkitError::Duplicate {
                    name: kit.name().to_string(),
                }));
            }
        }
        // where each tool name is registered: the first place wins, the second is the clash
        let mut owners: HashMap<String, String> = HashMap::new();
        let skill_loader = self.config.skills.tool_name.as_str();
        let toolkit_config = &self.config.toolkits;
        let meta = [
            (skill_loader, "the skill loader"),
            (toolkit_config.loader_name.as_str(), "the toolkit loader"),
            (
                toolkit_config.search_name.as_str(),
                "the toolkit search tool",
            ),
        ];
        for (name, owner) in meta {
            if let Some(first) = owners.insert(name.to_owned(), owner.to_owned()) {
                return Err(duplicate_tool(name, &first, owner));
            }
            // a toolkit meta name may not look like a tool of a source either (the skill loader is checked by
            // the tool set)
            if name != skill_loader
                && let Some(entry) = self.tools.sources.iter().find(|s| {
                    name.strip_prefix(s.prefix.as_str())
                        .is_some_and(|rest| rest.starts_with("__"))
                })
            {
                return Err(duplicate_tool(
                    name,
                    &format!("the source '{}'", entry.prefix),
                    owner,
                ));
            }
        }
        for tool in &self.tools.tools {
            let name = tool.spec().name;
            if let Some(first) = owners.insert(name.clone(), "the base tools".to_owned())
                && first != "the base tools"
            {
                return Err(duplicate_tool(&name, &first, "the base tools"));
            }
        }
        for kit in &self.toolkits {
            let owner = format!("toolkit '{}'", kit.name());
            for tool in kit.tools() {
                let name = tool.spec().name;
                ToolName::new(name.as_str())
                    .map_err(|e| ConfigError::new("toolkits", e.to_string()))?;
                if let Some(first) = owners.insert(name.clone(), owner.clone()) {
                    return Err(duplicate_tool(&name, &first, &owner));
                }
                if let Some(entry) = self.tools.sources.iter().find(|s| {
                    name.strip_prefix(s.prefix.as_str())
                        .is_some_and(|rest| rest.starts_with("__"))
                }) {
                    return Err(duplicate_tool(
                        &name,
                        &format!("the source '{}'", entry.prefix),
                        &owner,
                    ));
                }
            }
        }
        if let ToolGating::SkillScoped { base } = &self.config.skills.gating {
            for name in base {
                let owner = self
                    .toolkits
                    .iter()
                    .find(|kit| kit.tools().iter().any(|t| t.spec().name == name.as_str()));
                if let Some(kit) = owner {
                    return Err(ConfigError::new(
                        "skills.gating",
                        format!(
                            "the tool '{}' belongs to toolkit '{}'; add '{}' to toolkits.preload instead",
                            crate::error::echo(name.as_str()),
                            kit.name(),
                            kit.name()
                        ),
                    ));
                }
            }
        }
        Ok(())
    }

    /// A local tool name that is invalid or used twice is a `NameError` of kind `Tool` (security L5, code L7);
    /// the rest are `ConfigError`s.
    fn check_tool_names(&self) -> Result<(), AgentError> {
        let loader = self.config.skills.tool_name.as_str();
        let mut seen: HashSet<String> = HashSet::new();
        for tool in &self.tools.tools {
            let name = tool.spec().name;
            ToolName::new(name.as_str())?;
            if name == loader {
                return Err(ConfigError::new(
                    "tools",
                    format!(
                        "a tool is named '{}', like skills.tool_name; rename the tool or set another skills.tool_name",
                        crate::error::echo(&name)
                    ),
                )
                .into());
            }
            if !seen.insert(name.clone()) {
                return Err(NameError::new(
                    NameKind::Tool,
                    &name,
                    "two tools have this name; give each tool a unique name",
                )
                .into());
            }
        }
        let mut prefixes: HashSet<&str> = HashSet::new();
        for entry in &self.tools.sources {
            if !valid_source_prefix(&entry.prefix) {
                return Err(ConfigError::new(
                    "tool_source_prefix",
                    format!(
                        "the source prefix '{}' is not valid; use 1-16 ASCII letters, digits or '-' (no '_', which starts the '__' separator)",
                        crate::error::echo(&entry.prefix)
                    ),
                )
                .into());
            }
            if !prefixes.insert(entry.prefix.as_str()) {
                return Err(ConfigError::new(
                    "tool_source_prefix",
                    format!(
                        "two sources use the prefix '{}'; give each source its own prefix",
                        crate::error::echo(&entry.prefix)
                    ),
                )
                .into());
            }
        }
        Ok(())
    }
}

/// A tool source's prefix (D80): 1 to 16 characters from `[A-Za-z0-9-]`. No `_`, so `prefix__tool` splits at the
/// first `__` and a prefix can never contain the separator.
fn valid_source_prefix(prefix: &str) -> bool {
    (1..=16).contains(&prefix.len())
        && prefix
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-')
}

/// The context manager the agent runs with: the app's, else the default staged manager, else none (D89: without
/// a manager there is no re-count).
fn default_context(
    installed: Option<Arc<dyn ContextManager>>,
    without: bool,
) -> Option<Arc<dyn ContextManager>> {
    if installed.is_some() || without {
        return installed;
    }
    #[cfg(feature = "context")]
    {
        let manager: Arc<dyn ContextManager> = Arc::new(crate::context::StagedContext::default());
        Some(manager)
    }
    #[cfg(not(feature = "context"))]
    {
        None
    }
}

/// A zero limit would stop every turn at once; the error names the field and the fix.
fn check_limits(config: &AgentConfig) -> Result<(), ConfigError> {
    let zero = |option: &'static str, what: &str| {
        ConfigError::new(
            option,
            format!("{what} is 0, which would stop every turn at once; set it to 1 or more"),
        )
    };
    let budget = &config.budget;
    let counts = [
        (
            "budget.max_model_calls",
            "the model-call limit",
            budget.max_model_calls.map(u64::from),
        ),
        (
            "budget.max_input_tokens",
            "the input-token limit",
            budget.max_input_tokens,
        ),
        (
            "budget.max_output_tokens",
            "the output-token limit",
            budget.max_output_tokens,
        ),
        (
            "budget.max_tool_calls",
            "the tool-call limit",
            budget.max_tool_calls.map(u64::from),
        ),
        (
            "max_tool_calls_per_step",
            "the per-step tool-call limit",
            Some(u64::from(config.max_tool_calls_per_step)),
        ),
    ];
    for (option, what, value) in counts {
        if value == Some(0) {
            return Err(zero(option, what));
        }
    }
    let durations = [
        (
            "checkpoint_interval",
            "the checkpoint interval",
            config.checkpoint_interval,
        ),
        (
            "consumer_stall_timeout",
            "the consumer stall timeout",
            config.consumer_stall_timeout,
        ),
    ];
    for (option, what, value) in durations {
        if value.is_zero() {
            return Err(zero(option, what));
        }
    }
    Ok(())
}

/// A slot whose window nothing names would be fitted to a guess (D35). Each one is logged once at build (WARN),
/// and `require_known_window` makes the first one an error that says how to set it (D88).
#[cfg(feature = "context")]
fn check_windows(
    pool: &ModelPool,
    context: Option<&Arc<dyn ContextManager>>,
) -> Result<(), ConfigError> {
    let Some(manager) = context else {
        return Ok(());
    };
    let config = manager.fit_config().cloned().unwrap_or_default();
    for (index, slot) in pool.slots().iter().enumerate() {
        // a quarantined slot is never selected, so its window is nobody's guess (D83)
        if slot.trust != crate::pool::SlotTrust::Trusted {
            continue;
        }
        let budget = ContextBudget::derive(
            slot,
            &ChatRequest::new(Vec::new()),
            FixedCost::default(),
            &config,
        );
        if budget.window_source != WindowSource::Assumed {
            continue;
        }
        let info = slot.model.describe();
        if config.require_known_window {
            return Err(ConfigError::new(
                "window",
                format!(
                    "the context window of the model '{}' (slot {index}) is unknown; set it with \
                     `SlotOptions::with_window` (or `ContextConfig::with_window_override`), or turn off \
                     `require_known_window`",
                    crate::error::echo(&info.model_id)
                ),
            ));
        }
        obs::window_assumed(&info, budget.window);
    }
    Ok(())
}

/// A toolkit refusal as a `ConfigError` on the `toolkits` option. The text names the toolkit and the fix.
fn toolkit_config_error(error: &ToolkitError) -> ConfigError {
    ConfigError::new("toolkits", error.to_string())
}

/// A tool name that is registered in two places, naming both.
fn duplicate_tool(name: &str, first: &str, second: &str) -> ConfigError {
    toolkit_config_error(&ToolkitError::DuplicateTool {
        tool: crate::error::echo(name),
        first: first.to_owned(),
        second: second.to_owned(),
    })
}

/// The schema cost of each toolkit against the default slot (UX-H5). Empty without toolkits. The default slot is
/// the first of the pool.
fn costs_for_default_slot<C: Send + Sync + 'static>(
    pool: &ModelPool,
    tools: &ToolSet<C>,
    toolkits: &[Toolkit<C>],
    skills: &[SkillSet],
    config: &AgentConfig,
) -> Vec<ToolkitCost> {
    if toolkits.is_empty() {
        return Vec::new();
    }
    let window = pool.slots().first().and_then(budget::known_window);
    let skill_loader = skills
        .iter()
        .any(|set| !set.is_empty())
        .then(|| config.skills.tool_name.as_str());
    budget::toolkit_costs(tools, toolkits, &config.toolkits, window, skill_loader)
}

/// Logs a toolkit whose schemas cost more than the room, when the default slot's window is known (D257).
fn warn_toolkits_too_large<C: Send + Sync + 'static>(
    pool: &ModelPool,
    tools: &ToolSet<C>,
    toolkits: &[Toolkit<C>],
    skills: &[SkillSet],
    config: &AgentConfig,
) {
    for cost in costs_for_default_slot(pool, tools, toolkits, skills, config) {
        if let Some(room) = cost.room
            && cost.tokens > room
        {
            obs::toolkit_too_large(&cost.name, cost.tokens, room);
        }
    }
}

/// A `None` timeout is legal but often a stray `null`; log each one (D91).
fn warn_unbounded(config: &AgentConfig) {
    if config.tool_timeout.is_none() {
        obs::unbounded(Unbounded::ToolTimeout);
    }
    if config.max_tool_timeout.is_none() {
        obs::unbounded(Unbounded::MaxToolTimeout);
    }
    if config.approval.timeout.is_none() {
        obs::unbounded(Unbounded::ApprovalTimeout);
    }
}

impl<C> std::fmt::Debug for AgentBuilder<C> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AgentBuilder")
            .field("tools", &self.tools)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use llm_discovery_client::ToolOutput;
    use llm_discovery_client::mock::MockChatModel;

    use super::*;
    use crate::event::AgentEvent;
    use crate::ids::BoxFuture;
    use crate::testing::{mock_pool, tool_named};
    use crate::tool::{SourceTrust, ToolSource};

    fn builder() -> AgentBuilder<()> {
        Agent::builder(mock_pool())
    }

    struct Source;

    impl ToolSource for Source {
        fn list(&self) -> BoxFuture<'_, Vec<llm_discovery_client::ToolSpec>> {
            Box::pin(std::future::ready(Vec::new()))
        }

        fn get(&self, _name: &str) -> Option<Arc<dyn Tool<()>>> {
            None
        }
    }

    /// A dispatcher that warns at setup and asks the loop to stop after the first step's tools.
    struct Stopping {
        seen_state: std::sync::Mutex<Vec<Arc<crate::dispatch::TurnState>>>,
    }

    impl crate::dispatch::Dispatcher<()> for Stopping {
        fn prepare<'a>(
            &'a self,
            _cx: &'a TurnContext<()>,
        ) -> BoxFuture<'a, crate::dispatch::Prepared<()>> {
            let mut prepared = crate::dispatch::Prepared::default();
            prepared
                .warnings
                .push(crate::event::Warning::source_failed("srv"));
            Box::pin(std::future::ready(prepared))
        }

        fn offer(
            &self,
            _prepared: &crate::dispatch::Prepared<()>,
            _active: &crate::dispatch::ActiveSkills,
            _cx: &TurnContext<()>,
        ) -> crate::dispatch::Offered<()> {
            crate::dispatch::Offered::default()
        }

        fn dispatch<'a>(
            &'a self,
            calls: Vec<llm_discovery_client::ToolCall>,
            offered: &'a crate::dispatch::Offered<()>,
            cx: &'a TurnContext<()>,
            sink: &'a crate::dispatch::EventSink,
            state: &'a Arc<crate::dispatch::TurnState>,
        ) -> BoxFuture<'a, crate::dispatch::Dispatched> {
            self.seen_state.lock().unwrap().push(Arc::clone(state));
            let inner = crate::dispatch::StubDispatcher;
            Box::pin(async move {
                let mut done = crate::dispatch::Dispatcher::<()>::dispatch(
                    &inner, calls, offered, cx, sink, state,
                )
                .await;
                done.stop = Some(("revoked".to_owned(), "access was revoked".to_owned()));
                done
            })
        }
    }

    #[tokio::test]
    async fn the_loop_emits_setup_warnings_and_ends_with_hook_when_dispatch_asks() {
        use llm_discovery_client::{AiMessage, ChatResponse, FinishReason, ToolCall};
        let mut reply = AiMessage::new("");
        reply.tool_calls = vec![ToolCall::new("c1", "ghost", serde_json::json!({}))];
        let model = MockChatModel::new("m")
            .reply(ChatResponse::new(reply, FinishReason::ToolCalls))
            .reply(ChatResponse::new(
                AiMessage::new("never"),
                FinishReason::Stop,
            ));
        let mut agent = Agent::builder(crate::ModelPool::single(model))
            .build()
            .unwrap();
        let dispatcher = Arc::new(Stopping {
            seen_state: std::sync::Mutex::default(),
        });
        Arc::get_mut(&mut agent.inner).unwrap().dispatcher = dispatcher.clone();
        let mut run = agent.ask("go");
        let mut events = Vec::new();
        while let Some(event) = run.next().await {
            events.push(event);
        }
        let warned = events.iter().position(|e| {
            matches!(
                e,
                AgentEvent::Warning(crate::event::Warning::SourceFailed { .. })
            )
        });
        let started = events
            .iter()
            .position(|e| matches!(e, AgentEvent::StepStarted { .. }));
        assert!(warned.is_some() && warned < started, "{events:?}");
        let Some(AgentEvent::Finished(outcome)) = events.last() else {
            panic!("finished: {events:?}");
        };
        assert!(
            matches!(&outcome.stop, crate::outcome::StopReason::Hook { code, .. } if code == "revoked")
        );
        assert_eq!(
            outcome.steps.len(),
            1,
            "the step with the tools is complete"
        );
        assert_eq!(outcome.steps[0].tools.len(), 1);
        assert_eq!(dispatcher.seen_state.lock().unwrap().len(), 1);
    }

    #[test]
    fn a_default_agent_builds_with_the_documented_defaults() {
        let agent = builder().build().unwrap();
        assert_eq!(agent.config().budget.max_steps.get(), 20);
        assert_eq!(agent.pool().slots().len(), 1);
        assert!(
            !agent.redactor().is_empty(),
            "a default agent redacts with the built-in patterns"
        );
        let clone = agent.clone();
        assert_eq!(clone.config(), agent.config());
        assert!(agent.requirements().prefer_loaded);
        assert!(format!("{agent:?}").contains("Agent"));
    }

    #[test]
    fn the_shortcuts_write_into_the_config() {
        let agent = builder()
            .max_steps(NonZeroU32::new(3).unwrap())
            .deadline(Duration::from_secs(9))
            .tool_timeout(None)
            .parallel_tools(NonZeroUsize::new(2).unwrap())
            .sampling(Sampling::default())
            .skill_gating(ToolGating::Open)
            .approval_timeout(Some(Duration::from_secs(1)))
            .requirements(ModelRequirements::new().with_min_context(8192))
            .system("s")
            .inherit_approver()
            .allow_unapproved_marked_tools()
            .without_context_management()
            .build()
            .unwrap();
        let c = agent.config();
        assert_eq!(c.budget.max_steps.get(), 3);
        assert_eq!(c.budget.deadline, Some(Duration::from_secs(9)));
        assert_eq!(c.tool_timeout, None);
        assert_eq!(c.approval.timeout, Some(Duration::from_secs(1)));
        assert_eq!(agent.requirements().min_context, Some(8192));
    }

    #[test]
    fn duplicate_invalid_and_loader_named_tools_are_refused() {
        let dup = builder()
            .tool(tool_named("a"))
            .tool(tool_named("a"))
            .build()
            .unwrap_err();
        assert!(matches!(&dup, AgentError::Name(e) if e.kind == NameKind::Tool && e.value == "a"));
        let invalid = builder().tool(tool_named("bad name")).build().unwrap_err();
        assert!(matches!(&invalid, AgentError::Name(e) if e.kind == NameKind::Tool));
        let loader = builder()
            .tool(tool_named("load_skill"))
            .build()
            .unwrap_err();
        assert!(loader.to_string().contains("skills.tool_name"), "{loader}");
        assert!(
            builder()
                .tool(tool_named("a"))
                .tool(tool_named("b"))
                .build()
                .is_ok()
        );
    }

    #[test]
    fn source_prefixes_are_checked() {
        let empty = builder()
            .tools(ToolSet::new().with_source("", Source, SourceTrust::Untrusted))
            .build()
            .unwrap_err();
        assert!(empty.to_string().contains("prefix"));
        let double = builder()
            .tools(ToolSet::new().with_source("a__b", Source, SourceTrust::Untrusted))
            .build()
            .unwrap_err();
        assert!(double.to_string().contains("__"));
        // D80: 1-16 characters from [A-Za-z0-9-]; no '_' at all
        for bad in ["a_b", "a b", "a.b", "ü", &"x".repeat(17)] {
            let err = builder()
                .tools(ToolSet::new().with_source(bad, Source, SourceTrust::Untrusted))
                .build()
                .unwrap_err();
            assert!(err.to_string().contains("1-16"), "{bad:?}: {err}");
        }
        for good in ["a", "mcp", "Web-Search", &"x".repeat(16)] {
            assert!(
                builder()
                    .tools(ToolSet::new().with_source(good, Source, SourceTrust::Untrusted))
                    .build()
                    .is_ok(),
                "{good:?}"
            );
        }
        let twice = builder()
            .tools(
                ToolSet::new()
                    .with_source("m", Source, SourceTrust::Trusted)
                    .with_source("m", Source, SourceTrust::Trusted),
            )
            .build()
            .unwrap_err();
        assert!(twice.to_string().contains("own prefix"));
        assert!(
            builder()
                .tools(ToolSet::new().with_source("mcp", Source, SourceTrust::Trusted))
                .build()
                .is_ok()
        );
    }

    #[test]
    fn short_secrets_and_bad_fences_are_refused_without_echoing_the_secret() {
        let err = builder().redact("short").build().unwrap_err();
        assert!(matches!(err, AgentError::Config(_)));
        assert!(!err.to_string().contains("short"));
        let ok = builder().redact("long-enough-secret").build().unwrap();
        assert!(!ok.redactor().is_empty());
        let shared = Arc::new(Redactor::new());
        assert!(
            builder()
                .redactor(shared)
                .redact("another-secret")
                .build()
                .is_ok()
        );
        let mut config = AgentConfig::default();
        config.notices.fence_summary = crate::fence::Fence::new("summary", "no placeholder")
            .unwrap_or_else(|_| {
                crate::fence::Fence::new("summary", "<summary>{text}</summary>").unwrap()
            });
        assert!(builder().config(config).build().is_ok());
    }

    #[tokio::test]
    async fn a_chat_on_a_session_that_cannot_append_ends_in_one_store_failure() {
        let agent = Agent::builder(crate::ModelPool::single(MockChatModel::new("m").reply(
            llm_discovery_client::ChatResponse::new(
                llm_discovery_client::AiMessage::new("hello"),
                llm_discovery_client::FinishReason::Stop,
            ),
        )))
        .build()
        .unwrap();
        let session = crate::testing::session();
        let error = agent.chat(&session, "hi").outcome().await.unwrap_err();
        assert!(matches!(error, AgentError::Store(_)), "{error:?}");
    }

    #[tokio::test]
    async fn ask_completes_a_turn_with_the_mock() {
        let agent = Agent::builder(crate::ModelPool::single(MockChatModel::new("m").reply(
            llm_discovery_client::ChatResponse::new(
                llm_discovery_client::AiMessage::new("hello"),
                llm_discovery_client::FinishReason::Stop,
            ),
        )))
        .build()
        .unwrap();
        let outcome = agent.ask("hi").outcome().await.unwrap();
        assert_eq!(outcome.reply_text(), Some("hello"));
        assert!(outcome.stop.is_completed());
    }

    #[test]
    fn run_context_carries_app_priority_and_a_child_token() {
        let parent = CancelToken::new();
        let cx = RunContext::new(5_u8)
            .with_cancel(parent.clone())
            .with_priority(Priority::Background);
        assert_eq!((*cx.app(), cx.priority()), (5, Some(Priority::Background)));
        assert!(!cx.cancel_token().is_cancelled());
        parent.cancel();
        assert!(cx.cancel_token().is_cancelled());
        assert_eq!(RunContext::default().priority(), None);
        assert!(format!("{cx:?}").contains("RunContext"));
    }

    #[test]
    fn turn_context_accessors_and_edits() {
        let cx = crate::testing::turn_context(3_u32);
        assert_eq!(*cx.app(), 3);
        assert_eq!((cx.step(), cx.depth()), (0, 0));
        assert!(cx.session().is_none() && cx.active_skills().is_empty());
        let shared = cx.clone();
        let edited = cx
            .with_step(2)
            .with_depth(1)
            .with_priority(Priority::Background)
            .with_remaining(BudgetRemaining::new(4))
            .with_session(Some(SessionId::generate()))
            .with_model(ModelInfo::new("other"))
            .with_active_skills(vec![(SkillName::new("s").unwrap(), SkillTrust::Trusted)]);
        assert_eq!(
            (edited.step(), edited.depth(), edited.priority()),
            (2, 1, Priority::Background)
        );
        assert_eq!(edited.remaining().steps, 4);
        assert!(edited.session().is_some());
        assert_eq!(edited.model().model_id, "other");
        assert_eq!(edited.active_skills().len(), 1);
        assert_eq!(shared.step(), 0, "a shared context is copied on edit");
        assert!(!edited.cancel().is_cancelled());
        assert_eq!(edited.turn_id(), shared.turn_id());
        assert!(format!("{edited:?}").contains("TurnContext"));
        let _ = (MockChatModel::new("x"), ToolOutput::text("x"));
    }

    /// L9: a quarantined slot is never selected, so its unknown window is no reason to refuse the build.
    #[cfg(feature = "context")]
    #[test]
    fn l9_a_quarantined_slot_without_a_window_does_not_fail_require_known_window() {
        use crate::context::{ContextConfig, StagedContext};
        use crate::pool::state::PoolState;
        use crate::pool::{ModelSlot, SlotOptions};
        use llm_discovery_client::ChatModel;

        let known: Arc<dyn ChatModel> = Arc::new(MockChatModel::new("known"));
        let stranger: Arc<dyn ChatModel> = Arc::new(MockChatModel::new("stranger"));
        let slots = vec![
            ModelSlot::new(known, None).with_options(SlotOptions::new().with_window(8192)),
            ModelSlot::new(stranger, None).with_trust(crate::pool::SlotTrust::Quarantined),
        ];
        let pool = ModelPool::from_state(Arc::new(PoolState::for_tests(slots)));
        let config = ContextConfig::default().with_require_known_window(true);
        assert!(
            Agent::<()>::builder(pool)
                .context(StagedContext::new(config))
                .build()
                .is_ok()
        );
    }
}
