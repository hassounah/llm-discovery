//! Layer 1, the turn (TRD 5.3 steps 2-4): setup, the step loop, budgets, stops and the one terminal event.

use std::sync::Arc;
use std::time::Duration;

use llm_discovery::ModelFeature;
use llm_discovery_client::{
    AiMessage, ChatRequest, ContentPart, DocumentSource, FinishReason, HumanMessage, Message,
    ModelInfo, ToolSpec,
};
use tokio::time::Instant;

use super::{Emitter, InputMessage, StopHandle, TurnInput};
use crate::agent::{AgentInner, BudgetRemaining, TurnContext};
use crate::config::{Budget, Priority};
#[cfg(feature = "context")]
use crate::context::{ContextBudget, FixedCost};
use crate::context::{
    ContextManager, FitInput, FitReport, Origin, PromptSection, ReplyObservation, SummaryEnv,
    SummaryOutcome, View, ViewItem, WindowSource,
};
use crate::dispatch::{
    Dispatched, EventSink, OfferLog, Offered, Prepared, TurnState, stricter_limit,
};
use crate::error::{AgentError, StoreErrorKind};
use crate::event::{AgentEvent, ResetReason, Warning};
use crate::ids::{BoxFuture, Seq, ToolName, ToolkitName, TurnId};
use crate::obs::{self, HookPoint, Recount};
use crate::outcome::{
    BudgetKind, CancelReason, InputRejection, ModelFailure, RunOutcome, Seam, Step, StopReason,
    UsageTotals,
};
use crate::policy::{Checkpoint, DenyReason, Hook, HookAction, RepeatDenied};
use crate::pool::ModelSlot;
use crate::pool::iface::{RefreshBounds, SelectScope, SlotRef};
use crate::pool::select::for_step;
use crate::redact::Redactor;
use crate::session::project::{self, fenced_content};
use crate::session::{Busy, NewRecord, RecordFinish, Session, SessionState};
use crate::skill::{SkillName, SkillRun, section_texts};
use crate::step::limit::{AfterPermit, Limit, NoRecheck};
use crate::step::merge::{merge_system, needs_notice};
use crate::step::repair::IdRepair;
use crate::step::{
    CallEnv, Collected, Cut, HookStop, ModelResult, Recheck, StreamCheckpoint, call_model, guarded,
    is_origin_failure, scrub_call, scrub_event, scrub_exchange, until,
};
use crate::supervisor::AdmissionError;
use crate::tool::{Tool, ToolError, ToolExchange, ToolResult};
use crate::toolkit::LoadedToolkit;
use crate::toolkit::store::LoadStore;

mod skills;
mod toolkits;

/// The record cap (D48, D85): 1 MiB.
pub(crate) const RECORD_CAP: usize = 1 << 20;

/// What the turn is started with.
pub(crate) struct TurnSetup<C> {
    pub(crate) agent: Arc<AgentInner<C>>,
    pub(crate) app: Arc<C>,
    pub(crate) history: Vec<Message>,
    pub(crate) input: TurnInput,
    pub(crate) turn_id: TurnId,
    pub(crate) stop: StopHandle,
    pub(crate) priority: Priority,
    /// The session of a `run_in` turn.
    pub(crate) session: Option<Session>,
    /// The session's busy mark when the supervisor took it at admission (D49).
    pub(crate) busy: Option<Busy>,
    /// Set for a sub-agent's turn (D107).
    pub(crate) child: Option<ChildSetup<C>>,
}

/// What a sub-agent's turn gets from its parent (D107).
pub(crate) struct ChildSetup<C> {
    /// How deep the child runs: its parent's depth plus one.
    pub(crate) depth: u32,
    /// The parent's approver, as the child's own type, when the child inherits it.
    pub(crate) approver: Option<Arc<dyn crate::policy::Approver<C>>>,
    /// The parent's turn state, so the sub-agent counter is shared.
    pub(crate) parent: Arc<TurnState>,
    /// The limits the child may not exceed: the parent's reserved share, over the child's own.
    pub(crate) limits: ChildLimits,
    /// The parent's redactor, always: the child merges it into its own, so the text that is always scrubbed
    /// (failure text, hook stop text) never shows the parent's secret in the child's events.
    pub(crate) redaction: Option<Arc<crate::redact::Redactor>>,
    /// Whether the parent scrubs content: then the child does too.
    pub(crate) redact_content: bool,
}

/// The caps a parent hands to a child; `None` leaves the child's own configuration alone.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ChildLimits {
    pub(crate) model_calls: Option<u32>,
    pub(crate) input_tokens: Option<u64>,
    pub(crate) output_tokens: Option<u64>,
    pub(crate) tool_calls: Option<u32>,
}

/// A session turn after admission: the session is busy until the turn is dropped, and `state` is the window the
/// turn started from.
struct Binding {
    session: Session,
    _busy: Busy,
    state: SessionState,
    /// Whether the turn wrote a record (a turn that wrote none needs no `TurnEnd`).
    wrote: bool,
}

/// Admission (TRD 3.7, D43, D46, D84): take the session, reload it when stale and close an open turn.
async fn admit(session: Session, taken: Option<Busy>) -> Result<Binding, AgentError> {
    let busy = match taken {
        Some(busy) => busy,
        None => session.begin().ok_or(AdmissionError::SessionBusy)?,
    };
    let mut state = session.refresh().await?;
    if let Some(open) = project::open_turn(&state.records) {
        obs::recovered_open_turn(&open);
        let mut usage = UsageTotals::new();
        usage.complete = false;
        let end = NewRecord::turn_end(
            open,
            StopReason::Cancelled {
                reason: CancelReason::Interrupted,
            },
            usage,
        )
        .with_recovered(true);
        session.append(end).await?;
        state = session.refresh().await?;
    }
    Ok(Binding {
        session,
        _busy: busy,
        state,
        wrote: false,
    })
}

/// How a turn ends.
enum Ending {
    Stop(StopReason),
    Fail(AgentError),
}

fn panic_stop() -> HookStop {
    HookStop {
        code: "panic".to_owned(),
        message: "a hook panicked".to_owned(),
    }
}

/// Runs `at` on every hook in order; the first stop wins. A panic stops the turn (D90).
async fn run_checkpoint<C: Send + Sync + 'static>(
    hooks: &[Arc<dyn Hook<C>>],
    at: Checkpoint,
    cx: &TurnContext<C>,
) -> Option<HookStop> {
    for hook in hooks {
        match guarded(|| hook.checkpoint(at, cx)).await {
            Some(HookAction::Continue) => {}
            Some(HookAction::Stop { code, message }) => return Some(HookStop { code, message }),
            None => {
                obs::hook_panicked(HookPoint::Checkpoint);
                return Some(panic_stop());
            }
        }
    }
    None
}

struct Checkpoints<C> {
    hooks: Vec<Arc<dyn Hook<C>>>,
    cx: TurnContext<C>,
}

impl<C: Send + Sync + 'static> StreamCheckpoint for Checkpoints<C> {
    fn during_stream(&self) -> BoxFuture<'_, Option<HookStop>> {
        Box::pin(run_checkpoint(
            &self.hooks,
            Checkpoint::DuringStream,
            &self.cx,
        ))
    }
}

fn describe(requirements: &crate::pool::ModelRequirements) -> String {
    serde_json::to_string(requirements).unwrap_or_else(|_| "unprintable".to_owned())
}

fn text_bytes(parts: &[ContentPart]) -> usize {
    parts
        .iter()
        .map(|part| match part {
            ContentPart::Text { text, .. } => text.len(),
            _ => 0,
        })
        .sum()
}

/// Cuts `text` to at most `limit` bytes on a char boundary.
fn cut_at_boundary(text: &mut String, limit: usize) {
    let mut at = limit.min(text.len());
    while !text.is_char_boundary(at) {
        at -= 1;
    }
    text.truncate(at);
}

/// Runs one turn to its single terminal event.
pub(crate) async fn run<C: Send + Sync + 'static>(mut setup: TurnSetup<C>, emitter: Emitter) {
    let started = Instant::now();
    let turn_id = setup.turn_id.clone();
    let binding = match setup.session.take() {
        Some(session) => match admit(session, setup.busy.take()).await {
            Ok(binding) => Some(binding),
            Err(error) => {
                let error = error.scrubbed(&setup.agent.redactor);
                emitter.emit(AgentEvent::Failed(error)).await;
                return;
            }
        },
        None => None,
    };
    let session_id = binding.as_ref().map(|b| b.session.id().clone());
    let mut turn = match Turn::new(setup, emitter.clone(), binding) {
        Ok(turn) => turn,
        Err(error) => {
            emitter.emit(AgentEvent::Failed(error)).await;
            return;
        }
    };
    obs::turn_started(&turn_id, session_id.as_ref(), &turn.info);
    emitter
        .emit(AgentEvent::TurnStarted {
            turn_id: turn_id.clone(),
            session: session_id,
            model: turn.info.clone(),
        })
        .await;
    let mut ending = turn.drive().await;
    // the loaded set is aged and evicted to the cap between turns: here, before `turn_end` is written (D178)
    turn.close_toolkits().await;
    if let Ending::Stop(stop) = &ending
        && turn.wrote()
    {
        // D29: every turn that wrote a record is closed
        let mut end = NewRecord::turn_end(turn_id.clone(), stop.clone(), turn.usage);
        if let Some(snapshot) = turn.final_toolkits.clone() {
            end = end.with_toolkits(snapshot);
        }
        let snapshotted = turn.final_toolkits.is_some();
        let mut written = turn.write(end).await;
        if snapshotted
            && matches!(&written, Err(AgentError::Store(e)) if e.kind() == StoreErrorKind::TooLarge)
        {
            // D254: a record over the cap loses its snapshot (the exchange scopes are left to the store's own cap)
            let plain = NewRecord::turn_end(turn_id.clone(), stop.clone(), turn.usage);
            written = turn.write(plain).await;
            if let Ok(Some(seq)) = &written {
                turn.warn(Warning::snapshot_dropped(*seq)).await;
            }
        }
        if let Err(error) = written {
            ending = Ending::Fail(error);
        }
    }
    match ending {
        Ending::Fail(error) => emitter.emit(AgentEvent::Failed(error)).await,
        Ending::Stop(stop) => {
            let outcome = turn.outcome(stop);
            obs::turn_end(
                &turn_id,
                outcome.stop.code(),
                u32::try_from(outcome.steps.len()).unwrap_or(u32::MAX),
                started.elapsed(),
                &outcome.usage,
            );
            emitter.emit(AgentEvent::Finished(outcome)).await;
        }
    }
}

struct Turn<C> {
    agent: Arc<AgentInner<C>>,
    /// What the turn scrubs content with: the agent's redactor, merged with its parent's for a sub-agent.
    redactor: Arc<Redactor>,
    /// Whether the turn scrubs content (the agent's `redact_content`, or a parent's).
    redact_content: bool,
    emitter: Emitter,
    stop: StopHandle,
    cx: TurnContext<C>,
    slot_ref: SlotRef,
    slot: ModelSlot,
    info: ModelInfo,
    priority: Priority,
    turn_id: TurnId,
    max_steps: u32,
    /// The limits of this turn: the agent's, and for a sub-agent also what its parent reserved (D107).
    budget: Budget,
    deadline: Option<Instant>,
    history: Vec<Message>,
    input: Option<TurnInput>,
    reasoning_model: bool,
    limit: Option<Limit>,
    sections: Vec<PromptSection>,
    prepared: Prepared<C>,
    /// What lives as long as the turn and is shared by its tool calls (D79, D107).
    tool_state: Arc<TurnState>,
    // progress
    view: Vec<ViewItem>,
    steps: Vec<Step>,
    usage: UsageTotals,
    fit: Option<FitReport>,
    reply: Option<AiMessage>,
    ids: IdRepair,
    window_warned: bool,
    pending_cut_off: bool,
    /// Whether the step now running took the cut-off notice, so a redo can give it back.
    cut_off_taken: bool,
    estimate: u64,
    /// What the built-in manager measured of the prompt of the step now running, handed back with its reply.
    basis: Option<crate::context::PromptBasis>,
    /// The index in `view` of the current turn's first item: the stages never drop or elide from it on (D39).
    turn_start: usize,
    /// The window of the last fit, for the silent-truncation guard (D41).
    window: u64,
    /// The step and slot that has used its one D40 re-fit and retry.
    refit_used: Option<(u32, SlotRef)>,
    /// How many times the current step has run again (a re-fit, a switch); reset when the next step starts.
    redo_count: u32,
    /// Set when the step must run again: after a D40 re-fit, and after a switch to another slot.
    redo_step: bool,
    /// The slots the current step has used up (D32); cleared when the next step starts.
    tried: Vec<SlotRef>,
    /// Whether the turn has asked the pool to refresh, which it may do once (D6, D83).
    refreshed: bool,
    // persistence (step 3.1)
    binding: Option<Binding>,
    persist_steps: bool,
    /// The human message this turn retries, until the turn writes its first message record (which carries it).
    retry_mark: Option<Seq>,
    // skills (step 4.6a)
    /// What the run knows about its skills; set once they are chosen.
    skills: Option<Arc<SkillRun>>,
    /// The input, kept for the skill selector until the skills are chosen. Only held when the agent has skills.
    skill_input: Option<TurnInput>,
    /// The `load_skill` calls of the step that ran, with the skill each one loaded.
    loaded_calls: Vec<(String, SkillName)>,
    /// `CatalogueTrimmed` was emitted in this turn.
    catalogue_warned: bool,
    // toolkits (A2)
    /// What the session's last snapshot (or the input's seed) names, to be restored once the toolkits are set up.
    saved_toolkits: Vec<LoadedToolkit>,
    /// `RunOverrides.toolkits`: the names this turn may catalogue and load. It only narrows.
    toolkit_override: Option<Vec<ToolkitName>>,
    /// What the restore leaves for the turn-end snapshot: the idle counters, the dormant entries, the preloads.
    carry: toolkits::Carry,
    /// The loaded set after the turn-end eviction, for the `turn_end` record and the outcome.
    final_toolkits: Option<Vec<LoadedToolkit>>,
    /// The warnings the `find_tools` searches of this turn have raised, drained after each step.
    find_warnings: Option<Arc<std::sync::Mutex<Vec<Warning>>>>,
    /// `find_tools` as it would be offered, when it could be: kept for the append after a fit drop.
    find_tool: Option<Arc<dyn Tool<C>>>,
    /// `find_tools` is in the offered tools already.
    find_added: bool,
    /// The snapshot the session last persisted, which a compaction record in this turn carries on.
    persisted_toolkits: Vec<LoadedToolkit>,
    /// Set by a compaction that had to leave its snapshot out (D254): the record's sequence number.
    snapshot_dropped: std::sync::atomic::AtomicU64,
    /// The turn's loaded set, once the toolkits are set up (the same one `tool_state` holds).
    toolkit_store: Option<Arc<LoadStore>>,
    /// The effective schema budget of this turn, for `ToolkitLoaded` events.
    toolkit_budget: u64,
    /// The context of the step that runs, for the skill-load decision (`load_for_skill`): it is replaced at every
    /// step, so the policy sees the toolkits loaded earlier in the turn.
    skill_gate_cx: Arc<std::sync::Mutex<Option<TurnContext<C>>>>,
    /// The names offered so far, in the order they first were: the offer only ever appends (D179).
    offer_log: OfferLog,
}

impl<C: Send + Sync + 'static> Turn<C> {
    fn new(
        setup: TurnSetup<C>,
        emitter: Emitter,
        binding: Option<Binding>,
    ) -> Result<Self, AgentError> {
        let TurnSetup {
            agent,
            app,
            history,
            input,
            turn_id,
            stop,
            priority,
            session: _,
            busy: _,
            child,
        } = setup;
        let refs = agent.pool.source().select(&agent.requirements);
        let Some(slot_ref) = refs.first().copied() else {
            return Err(AgentError::NoSuitableModel {
                requirements: describe(&agent.requirements),
            });
        };
        let Some(slot) = agent.pool.slot(&slot_ref) else {
            return Err(AgentError::internal("the pool lost a selected slot"));
        };
        let info = slot.info();
        let cx = TurnContext::new(app, turn_id.clone(), info.clone(), stop.token().clone())
            .with_priority(priority)
            .with_session(binding.as_ref().map(|b| b.session.id().clone()));
        let persist_steps = input.overrides.persist_steps.unwrap_or(true);
        if let Some(binding) = &binding {
            // the session's `history()` renders with the notices of the agent that runs in it
            binding.session.use_notices(&agent.config.notices);
        }
        let mut budget = agent.config.budget.clone();
        let mut tool_state =
            TurnState::new().with_sub_agent_limit(agent.config.max_subagent_calls_per_turn);
        let mut cx = cx;
        // what this turn scrubs content with: the agent's, and for a sub-agent also its parent's
        let mut redactor = Arc::clone(&agent.redactor);
        let mut redact_content = agent.redact_content;
        if let Some(child) = child {
            // the parent's redactor always goes in; whether the child scrubs content is a separate flag
            if let Some(parent) = &child.redaction {
                redactor = Arc::new(agent.redactor.merged(parent));
            }
            redact_content |= child.redact_content;
            fn cap<T: Ord + Copy>(own: Option<T>, parent: Option<T>) -> Option<T> {
                match (own, parent) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (a, b) => a.or(b),
                }
            }
            budget.max_model_calls = cap(budget.max_model_calls, child.limits.model_calls);
            budget.max_input_tokens = cap(budget.max_input_tokens, child.limits.input_tokens);
            budget.max_output_tokens = cap(budget.max_output_tokens, child.limits.output_tokens);
            budget.max_tool_calls = cap(budget.max_tool_calls, child.limits.tool_calls);
            tool_state = child.parent.child();
            cx = cx
                .with_depth(child.depth)
                .with_inherited_approver(child.approver);
        }
        // the approval rules this turn applies: its agent's, and no looser than its ancestors' (D79)
        let own_approval = &agent.config.approval;
        let approval_max =
            stricter_limit(own_approval.max_approvals_per_turn, tool_state.approval_max);
        let auto_deny =
            own_approval.repeat_denied == RepeatDenied::AutoDeny || tool_state.auto_deny;
        if let Some(binding) = &binding {
            // admission holds Session grants in the session's own set
            let _ = tool_state.session.set(binding.session.clone());
        }
        let tool_state = tool_state
            .with_redaction(Arc::clone(&redactor), redact_content)
            .with_approval_rules(approval_max, auto_deny);
        let budget = &budget;
        let max_steps = input
            .overrides
            .max_steps
            .map_or(budget.max_steps, |n| n.min(budget.max_steps))
            .get();
        let window = match (budget.deadline, input.overrides.deadline) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        let deadline = window.map(|d| Instant::now() + d);
        let reasoning_model = slot.model.supports(&ModelFeature::Reasoning).is_reported();
        let limit = Self::limit_for(&agent, &slot);
        Ok(Self {
            agent,
            redactor,
            redact_content,
            emitter,
            stop,
            cx,
            slot_ref,
            slot,
            info,
            priority,
            turn_id,
            max_steps,
            budget: budget.clone(),
            deadline,
            history,
            input: Some(input),
            reasoning_model,
            limit,
            sections: Vec::new(),
            prepared: Prepared::default(),
            tool_state: Arc::new(tool_state),
            view: Vec::new(),
            steps: Vec::new(),
            usage: UsageTotals::new(),
            fit: None,
            reply: None,
            ids: IdRepair::new(),
            window_warned: false,
            pending_cut_off: false,
            cut_off_taken: false,
            estimate: 0,
            basis: None,
            turn_start: 0,
            window: 0,
            refit_used: None,
            redo_count: 0,
            redo_step: false,
            tried: Vec::new(),
            refreshed: false,
            binding,
            persist_steps,
            retry_mark: None,
            skills: None,
            skill_input: None,
            loaded_calls: Vec::new(),
            catalogue_warned: false,
            saved_toolkits: Vec::new(),
            toolkit_override: None,
            carry: toolkits::Carry::default(),
            final_toolkits: None,
            find_warnings: None,
            find_tool: None,
            find_added: false,
            persisted_toolkits: Vec::new(),
            snapshot_dropped: std::sync::atomic::AtomicU64::new(0),
            toolkit_store: None,
            toolkit_budget: 0,
            skill_gate_cx: Arc::new(std::sync::Mutex::new(None)),
            offer_log: OfferLog::default(),
        })
    }

    /// The D89 re-count limit for `slot`, when the agent manages context.
    fn limit_for(agent: &AgentInner<C>, slot: &ModelSlot) -> Option<Limit> {
        agent.context.as_ref().map(|manager| {
            let limit = Limit::new(slot.clone(), agent.counter.clone());
            #[cfg(feature = "context")]
            let limit = limit.with_config(manager.fit_config().cloned().unwrap_or_default());
            #[cfg(not(feature = "context"))]
            let _ = manager;
            limit
        })
    }

    /// Runs the step again: the loop repeats the index, and a cut-off notice the step took goes back, so the
    /// retried step carries it too.
    fn redo(&mut self) {
        self.redo_step = true;
        self.redo_count += 1;
        self.pending_cut_off = self.cut_off_taken;
        // a load of the attempt that is void unlocks nothing
        if let Some(run) = &self.skills {
            run.discard_pending();
        }
        if let Some(store) = &self.toolkit_store {
            store.discard_pending();
        }
    }

    /// Runs the step again and says so: every redo emits `StepReset` with the number of the run that follows (2
    /// for the first redo), whether or not the consumer saw output of the one that is void.
    async fn emit_redo(&mut self, index: u32, reason: ResetReason) {
        let attempt = self.redo_count + 2;
        self.redo();
        self.emitter
            .emit(AgentEvent::StepReset {
                index,
                attempt,
                reason,
            })
            .await;
    }

    /// Whether the window the manager now fits `request` against differs from the one of the last fit. A
    /// manager that does not tell what it learned (a custom one) never changes it, so there is no retry.
    #[cfg(feature = "context")]
    fn window_changed(&self, manager: &dyn ContextManager, request: &ChatRequest) -> bool {
        let (Some(learned), Some(config)) =
            (manager.learned_window(&self.slot), manager.fit_config())
        else {
            return false;
        };
        let now = ContextBudget::derive_with_learned(
            &self.slot,
            request,
            FixedCost::new(0, 0, 0),
            config,
            Some(learned),
        );
        now.window != self.window
    }

    #[cfg(not(feature = "context"))]
    #[allow(clippy::unused_self)]
    fn window_changed(&self, _manager: &dyn ContextManager, _request: &ChatRequest) -> bool {
        false
    }

    /// A step offers tools but the turn's slot is known not to support them: moves to the best slot that meets
    /// the step's requirements (`for_step`), if there is one. Not a failure, so there is no `ModelSwitched`.
    fn settle_for_tools(&mut self) -> bool {
        if self.slot.model.supports(&ModelFeature::Tools).maybe() {
            return false;
        }
        // the scope of a fail-over: not a slot this step already tried, and with `same_tier_only` not another tier
        let need = for_step(&self.agent.requirements, true);
        let tier = self.slot.options.tier.clone();
        let scope = SelectScope {
            exclude: &self.tried,
            tier: self.agent.config.fallback.same_tier_only.then_some(&tier),
        };
        let Some(to) = self
            .agent
            .pool
            .source()
            .select_scoped(&need, &scope)
            .first()
            .copied()
        else {
            return false;
        };
        let Some(slot) = self.agent.pool.slot(&to) else {
            return false;
        };
        self.switch_to(to, slot);
        true
    }

    /// Moves the turn to `to`: the slot, what is derived from it, and the re-count limit.
    fn switch_to(&mut self, to: SlotRef, slot: ModelSlot) {
        // the new slot's window may be a guess too, and that warns once
        self.window_warned = false;
        self.reasoning_model = slot.model.supports(&ModelFeature::Reasoning).is_reported();
        self.limit = Self::limit_for(&self.agent, &slot);
        if let Some(store) = &self.toolkit_store {
            // the loads that follow are checked against the new slot's window; nothing is unloaded
            let config = &self.agent.config.toolkits;
            let budget = crate::toolkit::budget::known_window(&slot)
                .map_or(config.schema_budget, |window| {
                    crate::toolkit::budget::effective_budget(config, window)
                });
            self.toolkit_budget = budget;
            store.set_budget(budget);
        }
        self.info = slot.info();
        self.slot = slot;
        self.slot_ref = to;
    }

    /// The failed slot used up its retries on an error that moves on (D32). Finds the next acceptable slot, and
    /// when none is left asks the pool for fresh records, once per turn (D6, D83). On a switch it emits
    /// `ModelSwitched`, arranges for the step to run again on the new slot and returns true.
    async fn fall_back(&mut self, index: u32, failure: &ModelFailure, tools_offered: bool) -> bool {
        let policy = self.agent.config.fallback.clone();
        let source = Arc::clone(self.agent.pool.source());
        let need = for_step(&self.agent.requirements, tools_offered);
        let tier = self.slot.options.tier.clone();
        // a failure of the origin (connect, TLS) is every slot's there, so none of them is tried again in this
        // step; a failure of the model, a timeout included, is that slot's alone
        if is_origin_failure(failure.kind) {
            for same in source.same_origin(self.slot_ref) {
                if !self.tried.contains(&same) {
                    self.tried.push(same);
                }
            }
        }
        if !self.tried.contains(&self.slot_ref) {
            self.tried.push(self.slot_ref);
        }
        let pick = |tried: &[SlotRef]| {
            let scope = SelectScope {
                exclude: tried,
                tier: policy.same_tier_only.then_some(&tier),
            };
            source.select_scoped(&need, &scope).first().copied()
        };
        let mut next = pick(&self.tried);
        // refreshed records have no tier, so with `same_tier_only` on a tiered slot none could ever be used
        let tiered_only = policy.same_tier_only && tier.is_some();
        if next.is_none() && !self.refreshed && !tiered_only {
            self.refreshed = true;
            let exhausted: Vec<ModelInfo> = self
                .tried
                .iter()
                .filter_map(|slot| self.agent.pool.slot(slot))
                .map(|slot| slot.info())
                .collect();
            let bounds = RefreshBounds {
                remaining: self
                    .deadline
                    .map(|at| at.saturating_duration_since(Instant::now())),
                cancel: self.stop.token(),
            };
            let report = source.refresh(&exhausted, bounds).await;
            for warning in report.warnings {
                self.warn(warning).await;
            }
            if report.refreshed {
                self.emitter
                    .emit(AgentEvent::ModelPoolRefreshed {
                        added: report.added,
                    })
                    .await;
                next = pick(&self.tried);
            }
        }
        let Some(to) = next else {
            return false;
        };
        let Some(slot) = self.agent.pool.slot(&to) else {
            return false;
        };
        let to_info = slot.info();
        obs::fallback(&self.info, &to_info, failure.kind);
        self.emitter
            .emit(AgentEvent::ModelSwitched {
                from: self.info.clone(),
                to: to_info,
                kind: failure.kind,
                failure: failure.clone(),
            })
            .await;
        self.switch_to(to, slot);
        self.emit_redo(index, ResetReason::Fallback).await;
        true
    }

    // ---------------------------------------------------------------- persistence

    fn wrote(&self) -> bool {
        self.binding.as_ref().is_some_and(|b| b.wrote)
    }

    /// Appends a record of this turn. A turn without a session writes nothing.
    async fn write(&mut self, mut record: NewRecord) -> Result<Option<Seq>, AgentError> {
        let Some(binding) = &mut self.binding else {
            return Ok(None);
        };
        // the first message of a retry turn says which human message it retries, so the projection leaves the
        // replies it supersedes out
        if matches!(record, NewRecord::Message { .. })
            && let Some(of) = self.retry_mark.take()
        {
            record = record.with_retry_of(of);
        }
        binding.wrote = true;
        let redactor = &self.redactor;
        let written = binding
            .session
            .append(record)
            .await
            .map_err(|error| error.scrubbed(redactor))?;
        Ok(Some(written.seq()))
    }

    /// The origin of a step's messages in the view: transient when the steps are not written (D5).
    fn step_origin(&self) -> Origin {
        if self.binding.is_some() && !self.persist_steps {
            Origin::Transient
        } else {
            Origin::Synthetic
        }
    }

    /// Writes a step: the reply, then each tool result in call order. Nothing is written without a session. With
    /// `persist_steps: false` the steps that call tools are not written, but a reply that calls none (the answer)
    /// is. An `Ending` is returned when the store failed (TRD 3.7, D46).
    async fn persist_step(
        &mut self,
        ai: &AiMessage,
        exchanges: &[ToolExchange],
        finish: Option<RecordFinish>,
    ) -> Option<Ending> {
        if self.binding.is_none() || (!self.persist_steps && !ai.tool_calls.is_empty()) {
            return None;
        }
        let mut stored = self.clean_ai(ai);
        if !self.agent.config.reasoning.persist {
            stored.reasoning = None;
        }
        let mut record = NewRecord::message(self.turn_id.clone(), Message::Ai(stored));
        if let Some(finish) = finish {
            record = record.with_finish(finish);
        }
        if let Err(error) = self.write(record).await {
            return Some(Ending::Fail(error));
        }
        for exchange in exchanges {
            let shown = if self.redact_content {
                scrub_exchange(&self.redactor, exchange)
            } else {
                exchange.clone()
            };
            let message = shown
                .result
                .to_message(&shown.call, &self.agent.config.notices);
            let mut record = NewRecord::message(self.turn_id.clone(), Message::Tool(message));
            // a loaded skill body carries its skill, so projection can stub it later (D73, D75)
            if let Some((_, name)) = self
                .loaded_calls
                .iter()
                .find(|(id, _)| *id == shown.call.id)
            {
                record = record.with_skill(name.clone());
            }
            if let Err(error) = self.write(record).await {
                return Some(Ending::Fail(error));
            }
        }
        None
    }

    // ---------------------------------------------------------------- scrubbing

    fn clean(&self, text: &str) -> String {
        if self.redact_content {
            self.redactor.scrub(text).into_owned()
        } else {
            text.to_owned()
        }
    }

    /// A content part of a human message with its text scrubbed: a text part, or a document that holds text.
    /// A URL or an encoded media body is not text and is stored as it came.
    fn clean_part(&self, part: &ContentPart) -> ContentPart {
        let mut out = part.clone();
        match &mut out {
            ContentPart::Text { text, .. }
            | ContentPart::Document {
                source: DocumentSource::Text { text, .. },
                ..
            } => {
                let cleaned = self.clean(text);
                *text = cleaned;
            }
            _ => {}
        }
        out
    }

    fn clean_ai(&self, message: &AiMessage) -> AiMessage {
        if !self.redact_content {
            return message.clone();
        }
        let mut out = message.clone();
        out.text = self.clean(&message.text);
        out.reasoning = message.reasoning.as_deref().map(|r| self.clean(r));
        out.tool_calls = message
            .tool_calls
            .iter()
            .map(|call| scrub_call(&self.redactor, call))
            .collect();
        out
    }

    /// The serialized size of `ai` as it would be stored (scrubbed when content is scrubbed).
    fn stored_size(&self, ai: &AiMessage) -> usize {
        let json_len =
            |message: &AiMessage| serde_json::to_vec(message).map_or(0, |bytes| bytes.len());
        if self.redact_content {
            json_len(&self.clean_ai(ai))
        } else {
            json_len(ai)
        }
    }

    /// Cuts the text of `ai` until the whole record fits `RECORD_CAP`, then drops a tail that could still become
    /// a secret.
    fn cut_to_cap(&self, ai: &mut AiMessage) {
        let mut limit = RECORD_CAP;
        loop {
            cut_at_boundary(&mut ai.text, limit);
            if self.redact_content {
                let hold = self.redactor.hold_from(&ai.text);
                ai.text.truncate(hold);
            }
            let size = serde_json::to_vec(&*ai).map_or(0, |bytes| bytes.len());
            if size <= RECORD_CAP || ai.text.is_empty() {
                return;
            }
            limit = ai.text.len().saturating_sub(size - RECORD_CAP);
        }
    }

    fn clean_step(&self, step: &Step) -> Step {
        let mut out = step.clone();
        out.message = self.clean_ai(&step.message);
        if self.redact_content {
            out.tools = step
                .tools
                .iter()
                .map(|exchange| scrub_exchange(&self.redactor, exchange))
                .collect();
        }
        out
    }

    fn outcome(&self, stop: StopReason) -> RunOutcome {
        let mut outcome = RunOutcome::new(self.turn_id.clone(), stop)
            .with_steps(self.steps.iter().map(|s| self.clean_step(s)).collect())
            .with_usage(self.usage)
            .with_model(self.info.clone());
        if let Some(reply) = &self.reply {
            outcome = outcome.with_reply(self.clean_ai(reply));
        }
        if let Some(fit) = &self.fit {
            outcome = outcome.with_fit(fit.clone());
        }
        if let Some(toolkits) = &self.final_toolkits {
            outcome = outcome.with_toolkits(toolkits.clone());
        }
        outcome.with_skills_loaded(self.skills_loaded())
    }

    // ---------------------------------------------------------------- helpers

    fn cancel_reason(&self) -> CancelReason {
        self.stop.reason().unwrap_or(CancelReason::User)
    }

    fn hook_stop(&self, stop: HookStop) -> Ending {
        Ending::Stop(StopReason::Hook {
            code: self.redactor.scrub(&stop.code).into_owned(),
            message: self.redactor.scrub(&stop.message).into_owned(),
        })
    }

    fn budget_hit(&self) -> Option<BudgetKind> {
        let budget = &self.budget;
        let usage = &self.usage;
        if self.deadline.is_some_and(|at| Instant::now() >= at) {
            return Some(BudgetKind::Deadline);
        }
        if budget
            .max_model_calls
            .is_some_and(|max| usage.model_calls >= max)
        {
            return Some(BudgetKind::ModelCalls);
        }
        if budget
            .max_input_tokens
            .is_some_and(|max| self.spent_input() >= max)
        {
            return Some(BudgetKind::InputTokens);
        }
        if budget
            .max_output_tokens
            .is_some_and(|max| usage.output_tokens >= max)
        {
            return Some(BudgetKind::OutputTokens);
        }
        if budget
            .max_tool_calls
            .is_some_and(|max| usage.tool_calls >= max)
        {
            return Some(BudgetKind::ToolCalls);
        }
        None
    }

    /// The input tokens spent so far: what the servers reported, plus the estimate for a call that reported none.
    /// The budget check and `BudgetRemaining` both use it, so a child is never granted tokens already spent.
    fn spent_input(&self) -> u64 {
        self.usage
            .input_tokens
            .saturating_add(self.usage.estimated_input_tokens)
    }

    fn remaining(&self, step: u32) -> BudgetRemaining {
        let budget = &self.budget;
        let mut left = BudgetRemaining::new(self.max_steps.saturating_sub(step));
        left.model_calls = budget
            .max_model_calls
            .map(|max| max.saturating_sub(self.usage.model_calls));
        left.input_tokens = budget
            .max_input_tokens
            .map(|max| max.saturating_sub(self.spent_input()));
        left.output_tokens = budget
            .max_output_tokens
            .map(|max| max.saturating_sub(self.usage.output_tokens));
        left.tool_calls = budget
            .max_tool_calls
            .map(|max| max.saturating_sub(self.usage.tool_calls));
        left.time = self
            .deadline
            .map(|at| at.saturating_duration_since(Instant::now()));
        left
    }

    fn view_messages(&self) -> View {
        View::new(self.view.clone()).with_current_turn_start(self.turn_start)
    }

    // ---------------------------------------------------------------- setup

    /// Builds the first view: the prompt, the history and the new human message.
    #[allow(clippy::result_large_err)] // `Ending` is built once per turn, so its size is no concern
    async fn setup(&mut self) -> Result<(), Ending> {
        let Some(input) = self.input.take() else {
            return Err(Ending::Fail(AgentError::internal(
                "the input was taken twice",
            )));
        };
        if self.has_skills() {
            self.skill_input = Some(input.clone());
        }
        let mut provenance = input.provenance.clone();
        let mut retry_of: Option<Seq> = None;
        let human = match input.message {
            InputMessage::New { message } => {
                let seen = self
                    .binding
                    .as_ref()
                    .zip(input.idempotency_key.as_ref())
                    .and_then(|(binding, key)| project::find_key(&binding.state.records, key));
                if let Some(seq) = seen {
                    return Err(Ending::Stop(StopReason::InputRejected {
                        reason: InputRejection::Duplicate { seq },
                    }));
                }
                message
            }
            InputMessage::Retry { of } => {
                let found = self
                    .binding
                    .as_ref()
                    .and_then(|binding| project::find_human(&binding.state.records, of));
                let Some((message, stored)) = found else {
                    return Err(Ending::Stop(StopReason::InputRejected {
                        reason: InputRejection::NoSuchRecord { seq: of },
                    }));
                };
                provenance = stored;
                retry_of = Some(of);
                self.retry_mark = Some(of);
                message
            }
        };
        // a selector reads the text of the turn: for a retry that is the original human message, so a retried turn
        // selects the same skills as the first one
        if retry_of.is_some()
            && let Some(skill_input) = &mut self.skill_input
        {
            skill_input.message = InputMessage::New {
                message: human.clone(),
            };
        }
        // what is stored: the message with every text-bearing part scrubbed when content is scrubbed (D55). The
        // cap is checked on that copy, because a redactor can make the text longer.
        let stored_human = if self.redact_content {
            let content = human
                .content
                .iter()
                .map(|part| self.clean_part(part))
                .collect();
            HumanMessage::new(content)
        } else {
            human.clone()
        };
        let bytes = serde_json::to_vec(&stored_human)
            .map_or_else(|_| text_bytes(&stored_human.content), |v| v.len());
        if bytes > RECORD_CAP {
            return Err(Ending::Stop(StopReason::InputRejected {
                reason: InputRejection::TooLarge {
                    bytes: bytes as u64,
                    limit: RECORD_CAP as u64,
                },
            }));
        }
        if self.binding.is_some() && retry_of.is_none() {
            // the human message is stored as it came, with its provenance; projection fences it (D56)
            let mut record = NewRecord::message(self.turn_id.clone(), Message::Human(stored_human))
                .with_provenance(provenance.clone());
            if let Some(key) = &input.idempotency_key {
                record = record.with_idempotency_key(key.clone());
            }
            self.write(record).await.map_err(Ending::Fail)?;
        }
        // every registered toolkit's turn-start hook runs for a bound session. A failing hook has already warned
        // (once) and put its toolkit in the refusing state, which is where it fails closed (P-SEC-M2); the turn
        // itself goes on, so a model that needs no fs tool still answers
        let bound = self.binding.as_ref().map(|b| b.session.store_location());
        let _protected = toolkits::run_turn_start(&self.agent, bound).await;
        self.hold_run_seeds(input.grants).await;
        // a session's last snapshot, else the seed of a sessionless run; the checks run once the toolkits are set up
        self.persisted_toolkits = self
            .binding
            .as_ref()
            .map(|b| b.state.loaded_toolkits())
            .unwrap_or_default();
        self.saved_toolkits = match &self.binding {
            Some(binding) => toolkits::saved_set(binding.state.loaded_toolkits()),
            None => toolkits::saved_set(input.toolkits),
        };
        self.toolkit_override.clone_from(&input.overrides.toolkits);
        let notices = &self.agent.config.notices;
        let content = fenced_content(human.content, &provenance, notices);
        let history: Vec<ViewItem> = match &self.binding {
            Some(binding) => project::project_items(
                &binding.state,
                notices,
                input.overrides.history_turns,
                retry_of,
                skills::stub_tool(&self.agent.config),
            ),
            None => std::mem::take(&mut self.history)
                .into_iter()
                .map(|message| ViewItem::new(message, Origin::Synthetic))
                .collect(),
        };

        let mut sections: Vec<PromptSection> = Vec::new();
        for source in &self.agent.prompt_sources {
            match guarded(|| source.sections(&self.cx)).await {
                Some(found) => sections.extend(found),
                None => {
                    obs::panic_caught(Seam::PromptSource);
                    return Err(Ending::Stop(StopReason::SeamPanicked {
                        seam: Seam::PromptSource,
                    }));
                }
            }
        }
        let mut system: Vec<String> = Vec::new();
        if let Some(text) = &self.agent.system {
            system.push(text.clone());
        }
        system.extend(section_texts(
            &sections,
            &self.agent.config.notices,
            self.agent.config.skills.tool_name.as_str(),
        ));
        let mut view = Vec::new();
        if !system.is_empty() {
            view.push(ViewItem::new(
                Message::system(system.join("\n\n")),
                Origin::Prompt,
            ));
        }
        view.extend(history);
        self.turn_start = view.len();
        view.push(ViewItem::new(
            Message::human_parts(content),
            Origin::Synthetic,
        ));
        self.view = view;
        self.sections = sections;
        Ok(())
    }

    // ---------------------------------------------------------------- the loop

    async fn drive(&mut self) -> Ending {
        if let Err(ending) = self.setup().await {
            return ending;
        }
        self.prepared = self.agent.dispatcher.prepare(&self.cx).await;
        for warning in std::mem::take(&mut self.prepared.warnings) {
            self.warn(warning).await;
        }
        self.select_skills().await;
        self.setup_toolkits().await;
        let mut index = 0;
        while index < self.max_steps {
            if let Some(ending) = self.step(index).await {
                return ending;
            }
            // a D40 re-fit and a switch to another slot run the same step again
            if !std::mem::take(&mut self.redo_step) {
                index += 1;
                self.tried.clear();
                self.redo_count = 0;
            }
        }
        Ending::Stop(StopReason::StepLimit {
            steps: self.max_steps,
        })
    }

    fn request_with(&self, messages: Vec<Message>, tools: Vec<ToolSpec>) -> ChatRequest {
        let sampling = &self.agent.config.sampling;
        // this turn's budget, with what a parent granted a sub-agent
        let left = self
            .budget
            .max_output_tokens
            .map(|max| max.saturating_sub(self.usage.output_tokens).max(1));
        let mut request = ChatRequest::new(messages);
        request.tools = tools;
        request.temperature = sampling.temperature;
        request.top_p = sampling.top_p;
        request.seed = sampling.seed;
        request.reasoning_effort = sampling.reasoning_effort;
        request.max_tokens = match (sampling.max_tokens, left) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        request
    }

    async fn warn(&self, warning: Warning) {
        self.emitter.emit(AgentEvent::Warning(warning)).await;
    }

    fn did_work(report: &FitReport) -> bool {
        report.before.tokens != report.after.tokens
            || report.elided > 0
            || report.skills_elided > 0
            || report.dropped_turns > 0
            || report.input_truncated
            || !report.sections_dropped.is_empty()
            || report.catalogue.is_some()
            || !matches!(
                report.summary,
                SummaryOutcome::NotNeeded | SummaryOutcome::Disabled
            )
    }

    /// One step. `None` continues with the next; `Some` ends the turn.
    async fn step(&mut self, index: u32) -> Option<Ending> {
        let mut cx = self
            .cx
            .clone()
            .with_step(index)
            .with_model(self.info.clone())
            .with_remaining(self.remaining(index))
            .with_deadline(self.deadline)
            .with_active_skills(self.active_skill_pairs())
            .with_loaded_toolkits(
                self.toolkit_store
                    .as_ref()
                    .map(|store| store.loaded())
                    .unwrap_or_default(),
            )
            .with_grants_source(self.grants_source());
        *self
            .skill_gate_cx
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(cx.clone());
        let config = self.agent.config.clone();

        // 3.1 checkpoint, cancel, budget
        if self.stop.is_cancelled() {
            return Some(Ending::Stop(StopReason::Cancelled {
                reason: self.cancel_reason(),
            }));
        }
        if let Some(stop) = run_checkpoint(&self.agent.hooks, Checkpoint::BeforeStep, &cx).await {
            return Some(self.hook_stop(stop));
        }
        if let Some(kind) = self.budget_hit() {
            return Some(Ending::Stop(StopReason::Budget { kind }));
        }

        // 3.2 notices
        let last = index + 1 >= self.max_steps;
        let tools_off = last && config.final_step_without_tools;
        let mut notices_out: Vec<Message> = Vec::new();
        if self.max_steps - index <= config.wrap_up_margin {
            notices_out.push(Message::system(config.notices.wrap_up.clone()));
        }
        // taken here, and given back by `redo` when the step runs again before it got a reply
        self.cut_off_taken = std::mem::take(&mut self.pending_cut_off);
        if self.cut_off_taken {
            notices_out.push(Message::system(config.notices.reply_cut_off.clone()));
        }

        // the offered set is fixed here, before any hook runs (D89)
        let offered = if tools_off {
            Offered::default()
        } else {
            self.offer_step(&cx)
        };
        self.debug_check_loader_offered(&offered, tools_off);
        // a step that offers tools needs a slot that may call them (D31)
        if !offered.specs.is_empty() && self.settle_for_tools() {
            cx = cx.with_model(self.info.clone());
        }

        // 3.3 fit
        let proto = self.request_with(Vec::new(), offered.specs.clone());
        let (view, report) = match self.agent.context.clone() {
            Some(manager) => {
                let mut input = FitInput::new(&self.slot, &proto, &self.sections, &config.notices)
                    .with_step(index)
                    .with_priority(self.priority)
                    .with_skill_tool(config.skills.tool_name.as_str())
                    .with_catalogue_limits(
                        config.skills.catalogue_budget,
                        config.skills.description_trim_chars as usize,
                    );
                // a stub that tells the model to call a loader it is not offered would be an instruction it cannot
                // follow, so the stub is the neutral text then
                if !offered
                    .specs
                    .iter()
                    .any(|spec| spec.name == config.skills.tool_name.as_str())
                {
                    input = input.without_skill_loader();
                }
                if let Some(system) = self.agent.system.as_deref() {
                    input = input.with_system(system);
                }
                if let Some(binding) = &self.binding {
                    input = input.with_session(&binding.session);
                }
                if self.carry.recorded {
                    input = input
                        .with_toolkits(self.persisted_toolkits.clone(), &self.snapshot_dropped);
                }
                input = input.with_summary_env(SummaryEnv {
                    pool: &self.agent.pool,
                    requirements: &self.agent.requirements,
                    same_tier_only: config.fallback.same_tier_only,
                    redactor: self.redact_content.then_some(&self.redactor),
                    turn: self.turn_id.as_str(),
                    calls_left: self
                        .budget
                        .max_model_calls
                        .map(|max| max.saturating_sub(self.usage.model_calls)),
                });
                // the summary call can take its own timeout, so the fit is raced like a hook (D28)
                let fitted = tokio::select! {
                    biased;
                    () = self.stop.token().cancelled() => {
                        return Some(Ending::Stop(StopReason::Cancelled {
                            reason: self.cancel_reason(),
                        }));
                    }
                    () = until(self.deadline) => {
                        return Some(Ending::Stop(StopReason::Budget {
                            kind: BudgetKind::Deadline,
                        }));
                    }
                    fitted = guarded(|| manager.fit(self.view_messages(), input)) => fitted,
                };
                let dropped = self
                    .snapshot_dropped
                    .swap(0, std::sync::atomic::Ordering::Relaxed);
                if dropped > 0 {
                    self.warn(Warning::snapshot_dropped(Seq(dropped))).await;
                }
                match fitted {
                    Some(Ok((view, report))) => {
                        // the summary call is a model call of the turn (D28)
                        if let Some(report) = &report
                            && report.summary_call
                        {
                            self.usage.add_usage(report.summary_usage.as_ref());
                        }
                        (view, report)
                    }
                    Some(Err(over)) => return Some(Ending::Stop(over.into_stop())),
                    None => {
                        obs::panic_caught(Seam::ContextManager);
                        return Some(Ending::Stop(StopReason::SeamPanicked {
                            seam: Seam::ContextManager,
                        }));
                    }
                }
            }
            None => (self.view_messages(), None),
        };
        // the re-count after the hooks uses the window the fit used, a learned one included (D40, D89)
        #[cfg(feature = "context")]
        if let (Some(manager), Some(limit)) = (&self.agent.context, self.limit.take()) {
            self.limit = Some(
                limit
                    .with_learned(manager.learned_window(&self.slot))
                    .with_calibrated(manager.calibrated_counter(&self.slot)),
            );
        }
        if self.stop.is_cancelled() {
            return Some(Ending::Stop(StopReason::Cancelled {
                reason: self.cancel_reason(),
            }));
        }
        let context = report.as_ref().map(|r| r.after);
        self.basis = report.as_ref().and_then(|r| r.basis);
        if let Some(report) = &report {
            self.estimate = report.after.tokens;
            self.window = report.budget.window;
            if Self::did_work(report) {
                self.emitter
                    .emit(AgentEvent::ContextFitted(report.clone()))
                    .await;
                self.fit = Some(report.clone());
            }
            self.apply_fit_to_skills(report).await;
            self.apply_fit_to_toolkits(&report.sections_dropped);
            if report.budget.source == WindowSource::Assumed && !self.window_warned {
                self.window_warned = true;
                obs::window_assumed(&self.info, report.budget.window);
                self.warn(Warning::window_assumed(
                    &self.info.model_id,
                    report.budget.window,
                ))
                .await;
            }
        }

        // 3.4 the request, the hooks and the re-count
        let mut messages = view.messages();
        messages.extend(notices_out);
        let as_notice = needs_notice(&self.slot, config.non_leading_system);
        let messages = merge_system(messages, as_notice);
        let mut request = self.request_with(messages, offered.specs.clone());
        for hook in &self.agent.hooks {
            // app code: raced against cancel and the deadline (D28)
            let ran = tokio::select! {
                biased;
                () = self.stop.token().cancelled() => {
                    return Some(Ending::Stop(StopReason::Cancelled {
                        reason: self.cancel_reason(),
                    }));
                }
                () = until(self.deadline) => {
                    return Some(Ending::Stop(StopReason::Budget {
                        kind: BudgetKind::Deadline,
                    }));
                }
                ran = guarded(|| hook.before_model(&mut request, &cx)) => ran,
            };
            match ran {
                Some(HookAction::Stop { code, message }) => {
                    return Some(self.hook_stop(HookStop { code, message }));
                }
                Some(HookAction::Continue) => {}
                None => {
                    obs::hook_panicked(HookPoint::BeforeModel);
                    return Some(self.hook_stop(panic_stop()));
                }
            }
        }
        if let Some(limit) = &self.limit
            && let Some(over) = limit.check(&request, Recount::AfterHook).await
        {
            return Some(Ending::Stop(over.into_stop()));
        }
        obs::step_started(index, 1, &self.info);
        let tool_names: Vec<ToolName> = offered
            .specs
            .iter()
            .filter_map(|spec| ToolName::new(spec.name.as_str()).ok())
            .collect();
        self.emitter
            .emit(AgentEvent::StepStarted {
                index,
                model: self.info.clone(),
                context,
                tools: tool_names,
            })
            .await;

        // 3.5 the model call
        let result = {
            let checkpoints = Checkpoints {
                hooks: self.agent.hooks.clone(),
                cx: cx.clone(),
            };
            let after_permit;
            let none = NoRecheck;
            let recheck: &dyn Recheck = match &self.limit {
                Some(limit) => {
                    after_permit = AfterPermit(limit.clone());
                    &after_permit
                }
                None => &none,
            };
            let env = CallEnv {
                model: &self.slot.model,
                slot: self.slot_ref,
                source: self.agent.pool.source(),
                info: &self.info,
                priority: self.priority,
                index,
                redos: self.redo_count,
                retry: &config.retry,
                fallback: &config.fallback,
                buffer: config.stream_buffer,
                stall: config.consumer_stall_timeout,
                cancel: self.stop.token(),
                deadline: self.deadline,
                checkpoint_every: (!self.agent.hooks.is_empty())
                    .then_some(config.checkpoint_interval),
                checkpoint: &checkpoints,
                recheck,
                emitter: &self.emitter,
                tags: &config.reasoning.think_tags,
                reasoning_model: self.reasoning_model,
                redactor: &self.redactor,
                redact_content: self.redact_content,
            };
            call_model(&env, &request).await
        };

        // 3.6 errors
        match result {
            ModelResult::Reply {
                response,
                text,
                reasoning,
                attempts,
            } => {
                self.on_reply(
                    index, response, text, reasoning, attempts, &request, &offered, &cx, tools_off,
                )
                .await
            }
            ModelResult::Failed {
                failure,
                collected,
                switch,
                attempts,
            } => {
                self.usage.add_usage(None);
                // the retries inside the call were runs of the step too
                self.redo_count += attempts.saturating_sub(1);
                if switch
                    && self
                        .fall_back(index, &failure, !request.tools.is_empty())
                        .await
                {
                    return None;
                }
                if let Some(ending) = self.keep_partial(index, collected, 1).await {
                    return Some(ending);
                }
                // a cancel or the deadline that came while the pool looked for another slot ends the turn
                // as that, not as a model failure
                if switch {
                    if self.stop.is_cancelled() {
                        return Some(Ending::Stop(StopReason::Cancelled {
                            reason: self.cancel_reason(),
                        }));
                    }
                    if self.deadline.is_some_and(|at| Instant::now() >= at) {
                        return Some(Ending::Stop(StopReason::Budget {
                            kind: BudgetKind::Deadline,
                        }));
                    }
                }
                Some(Ending::Stop(StopReason::ModelFailed { failure }))
            }
            ModelResult::Overflow { overflow, attempts } => {
                self.usage.add_usage(None);
                // the retries before the overflow were runs of the step too
                self.redo_count += attempts.saturating_sub(1);
                // D40: a limit the server named is learned, and the step is fitted and sent once more
                if let (Some(limit), Some(manager)) = (overflow.limit, self.agent.context.clone())
                    && self.refit_used != Some((index, self.slot_ref))
                {
                    // one re-fit per step and slot: after a fail-over the new slot gets its own
                    self.refit_used = Some((index, self.slot_ref));
                    manager.observe(
                        &self.slot,
                        &ReplyObservation::new().with_overflow_limit(limit),
                    );
                    // a retry can only succeed against a new window: when what was learned leaves the fitted
                    // window as it was (a known window is not raised), the turn stops as if no number came
                    if self.window_changed(manager.as_ref(), &request) {
                        self.emit_redo(index, ResetReason::Refit).await;
                        return None;
                    }
                }
                Some(Ending::Stop(StopReason::ContextOverflow {
                    tokens: overflow.requested.unwrap_or(0),
                    limit: overflow.limit.unwrap_or(0),
                    exact: true,
                    window_source: None,
                }))
            }
            ModelResult::OverLimit(over) => Some(Ending::Stop(over.into_stop())),
            ModelResult::Cut {
                cut,
                collected,
                attempts,
            } => Some(self.on_cut(index, cut, collected, attempts).await),
            ModelResult::Refused(error) => Some(Ending::Fail(error)),
        }
    }

    /// Keeps what the consumer saw of a step that did not finish (cut, or failed after output) as an interrupted
    /// step, so every `StepStarted` that showed text has its `StepFinished`. `Some` is a store failure.
    async fn keep_partial(&mut self, index: u32, got: Collected, attempts: u32) -> Option<Ending> {
        if got.text.is_empty() && got.reasoning.is_empty() {
            return None;
        }
        let mut message = AiMessage::new(got.text);
        if !got.reasoning.is_empty() {
            message.reasoning = Some(got.reasoning);
        }
        if let Some(ending) = self
            .persist_step(&message, &[], Some(RecordFinish::Interrupted))
            .await
        {
            return Some(ending);
        }
        let step = Step::new(index, self.info.clone(), message, FinishReason::Stop)
            .with_attempts(attempts)
            .with_interrupted();
        self.emitter
            .emit(AgentEvent::StepFinished(self.clean_step(&step)))
            .await;
        self.steps.push(step);
        None
    }

    /// The step was cut: keep what was shown as a partial step, then stop (D84, D93).
    async fn on_cut(&mut self, index: u32, cut: Cut, got: Collected, attempts: u32) -> Ending {
        self.usage.add_usage(None);
        if let Some(ending) = self.keep_partial(index, got, attempts).await {
            return ending;
        }
        match cut {
            Cut::Cancelled => Ending::Stop(StopReason::Cancelled {
                reason: self.cancel_reason(),
            }),
            Cut::Deadline => Ending::Stop(StopReason::Budget {
                kind: BudgetKind::Deadline,
            }),
            Cut::Stalled => Ending::Stop(StopReason::Cancelled {
                reason: CancelReason::ConsumerStalled,
            }),
            Cut::Hook(stop) => self.hook_stop(stop),
        }
    }

    /// Tells the context manager what the reply showed (D37), after the silent-truncation guard (D41): a server
    /// that cuts the prompt silently reports fewer input tokens than were sent, or exactly its window. The guard
    /// warns, and the manager is told so that calibration skips the reply.
    async fn observe_reply(&mut self, reported: Option<u64>) {
        let Some(manager) = self.agent.context.clone() else {
            return;
        };
        let mut seen = ReplyObservation::new();
        seen.basis = self.basis;
        if let Some(reported) = reported
            && self.estimate > 0
        {
            seen = seen
                .with_input_tokens(reported)
                .with_estimated_tokens(self.estimate);
            let cut = reported.saturating_mul(2) < self.estimate
                || (self.window > 0 && reported == self.window);
            if self.slot.traits.silently_truncates && cut {
                obs::prompt_truncated(self.estimate, reported);
                self.warn(Warning::prompt_truncated(self.estimate, reported))
                    .await;
                seen = seen.with_prompt_truncated(true);
            }
        }
        manager.observe(&self.slot, &seen);
    }

    /// 3.7-3.9: collect the message, apply the caps, finish the step and run the tools.
    #[allow(clippy::too_many_arguments)]
    async fn on_reply(
        &mut self,
        index: u32,
        response: llm_discovery_client::ChatResponse,
        text: String,
        reasoning: Option<String>,
        attempts: u32,
        request: &ChatRequest,
        offered: &Offered<C>,
        cx: &TurnContext<C>,
        tools_off: bool,
    ) -> Option<Ending> {
        let finish = response.finish_reason;
        let usage = response.usage;
        self.usage.add_usage(usage.as_ref());
        if usage.as_ref().is_none_or(|u| u.input_tokens.is_none()) {
            self.usage.estimated_input_tokens = self
                .usage
                .estimated_input_tokens
                .saturating_add(self.estimate);
        }
        self.observe_reply(usage.as_ref().and_then(|u| u.input_tokens))
            .await;
        let mut calls = response.message.tool_calls;
        self.ids.repair(index, &mut calls);
        let mut ai = AiMessage::new(text);
        ai.tool_calls = calls;
        ai.reasoning = reasoning;

        let info = self.info.clone();
        let make_step = |ai: &AiMessage, tools: Vec<ToolExchange>| {
            let mut step = Step::new(index, info.clone(), ai.clone(), finish.clone())
                .with_tools(tools)
                .with_attempts(attempts);
            if let Some(usage) = usage {
                step = step.with_usage(usage);
            }
            step
        };

        // D85: the record cap. What is stored is scrubbed, so the size is that of the scrubbed reply, and the
        // cut is made on scrubbed text: a secret that straddles the cut is gone before the cut, and the tail
        // that could still be the start of one is dropped.
        let size = self.stored_size(&ai);
        if size > RECORD_CAP {
            ai = self.clean_ai(&ai);
            ai.tool_calls.clear();
            ai.reasoning = None;
            self.cut_to_cap(&mut ai);
            self.warn(Warning::reply_truncated(size as u64, RECORD_CAP as u64))
                .await;
            if let Some(ending) = self
                .persist_step(&ai, &[], Some(RecordFinish::Truncated))
                .await
            {
                return Some(ending);
            }
            let step = make_step(&ai, Vec::new());
            self.emitter
                .emit(AgentEvent::StepFinished(self.clean_step(&step)))
                .await;
            self.steps.push(step);
            self.reply = Some(ai);
            return Some(Ending::Stop(StopReason::ReplyTooLarge {
                bytes: size as u64,
                limit: RECORD_CAP as u64,
            }));
        }

        let mut kept = ai.clone();
        kept.reasoning = None;
        let n_calls = u32::try_from(ai.tool_calls.len()).unwrap_or(u32::MAX);
        let steps_taken = index + 1;
        let end_of_steps = |dropped: bool| {
            (tools_off && (index > 0 || dropped))
                .then_some(StopReason::StepLimit { steps: steps_taken })
        };

        // D92: the reply hit the token limit
        if finish == FinishReason::Length {
            if n_calls > 0 {
                self.warn(Warning::tool_calls_truncated(n_calls)).await;
                ai.tool_calls.clear();
                kept.tool_calls.clear();
            } else {
                let limit = request.max_tokens.unwrap_or(0);
                self.warn(Warning::reply_truncated(ai.text.len() as u64, limit))
                    .await;
            }
            if let Some(ending) = self
                .persist_step(&ai, &[], Some(RecordFinish::LengthLimit))
                .await
            {
                return Some(ending);
            }
            let step = make_step(&ai, Vec::new());
            self.emitter
                .emit(AgentEvent::StepFinished(self.clean_step(&step)))
                .await;
            self.steps.push(step);
            self.reply = Some(ai);
            if n_calls == 0 {
                return Some(Ending::Stop(
                    end_of_steps(false).unwrap_or(StopReason::Completed),
                ));
            }
            if tools_off {
                return Some(Ending::Stop(StopReason::StepLimit { steps: steps_taken }));
            }
            let origin = self.step_origin();
            self.view.push(ViewItem::new(Message::Ai(kept), origin));
            self.pending_cut_off = true;
            return None;
        }

        // no calls: the turn is done
        if n_calls == 0 {
            let finish = end_of_steps(false).map(|_| RecordFinish::StepLimit);
            if let Some(ending) = self.persist_step(&ai, &[], finish).await {
                return Some(ending);
            }
            let step = make_step(&ai, Vec::new());
            self.emitter
                .emit(AgentEvent::StepFinished(self.clean_step(&step)))
                .await;
            self.steps.push(step);
            self.reply = Some(ai);
            return Some(Ending::Stop(
                end_of_steps(false).unwrap_or(StopReason::Completed),
            ));
        }

        // the forced final step: the calls are dropped (D25.3)
        if tools_off {
            self.warn(Warning::tool_calls_dropped(n_calls)).await;
            ai.tool_calls.clear();
            if let Some(ending) = self
                .persist_step(&ai, &[], Some(RecordFinish::StepLimit))
                .await
            {
                return Some(ending);
            }
            let step = make_step(&ai, Vec::new());
            self.emitter
                .emit(AgentEvent::StepFinished(self.clean_step(&step)))
                .await;
            self.steps.push(step);
            self.reply = Some(ai);
            return Some(Ending::Stop(StopReason::StepLimit { steps: steps_taken }));
        }

        // 3.9 dispatch
        let max_calls = self.agent.config.max_tool_calls_per_step as usize;
        let split = max_calls.min(ai.tool_calls.len());
        let (run_calls, extra) = ai.tool_calls.split_at(split);
        let sink = {
            let emitter = self.emitter.clone();
            let redactor = Arc::clone(&self.redactor);
            let scrub = self.redact_content;
            EventSink::new(move |event| {
                let event = if scrub {
                    scrub_event(&redactor, event)
                } else {
                    event
                };
                emitter.push(event);
            })
        };
        let Dispatched {
            mut exchanges,
            stop: hook_stop,
        } = if run_calls.is_empty() {
            Dispatched::default()
        } else {
            // the snapshot a tool sees counts this step's own model call, so a sub-agent shares what is left (D107)
            let tool_cx = cx.clone().with_remaining(self.remaining(index));
            self.agent
                .dispatcher
                .dispatch(
                    run_calls.to_vec(),
                    offered,
                    &tool_cx,
                    &sink,
                    &self.tool_state,
                )
                .await
        };
        for call in extra {
            let exchange = ToolExchange::new(
                call.clone(),
                crate::policy::Decision::denied(DenyReason::TooManyCalls),
                ToolResult::error(ToolError::denied(DenyReason::TooManyCalls)),
                Duration::ZERO,
            );
            let (started, finished) = (
                AgentEvent::ToolStarted { call: call.clone() },
                AgentEvent::ToolFinished(exchange.clone()),
            );
            for event in [started, finished] {
                let event = if self.redact_content {
                    scrub_event(&self.redactor, event)
                } else {
                    event
                };
                self.emitter.emit(event).await;
            }
            exchanges.push(exchange);
        }
        self.usage.tool_calls = self
            .usage
            .tool_calls
            .saturating_add(u32::try_from(exchanges.len()).unwrap_or(u32::MAX));
        // what a sub-agent used counts against this turn's limits (D50, D107)
        for exchange in &exchanges {
            if let Some(child) = &exchange.usage {
                self.usage.add(child);
            }
        }
        let origin = self.step_origin();
        self.view
            .push(ViewItem::new(Message::Ai(kept), origin.clone()));
        self.loaded_calls = self.record_loads(&exchanges).await;
        self.record_toolkit_loads(&exchanges).await;
        for exchange in &exchanges {
            let message = exchange
                .result
                .to_message(&exchange.call, &self.agent.config.notices);
            // a loaded skill body has its own origin, so compaction can stub it (D73)
            let origin = self
                .loaded_calls
                .iter()
                .find(|(id, _)| *id == exchange.call.id)
                .map_or_else(
                    || origin.clone(),
                    |(_, name)| Origin::skill(name.clone(), None),
                );
            self.view
                .push(ViewItem::new(Message::Tool(message), origin));
        }
        if let Some(ending) = self.persist_step(&ai, &exchanges, None).await {
            return Some(ending);
        }
        let step = make_step(&ai, exchanges);
        self.emitter
            .emit(AgentEvent::StepFinished(self.clean_step(&step)))
            .await;
        self.steps.push(step);
        self.reply = Some(ai);
        // a hook stopped the turn while the tools ran: the step is complete, the turn ends here
        hook_stop.map(|(code, message)| self.hook_stop(HookStop { code, message }))
    }
}
