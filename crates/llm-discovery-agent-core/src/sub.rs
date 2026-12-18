//! Sub-agents (TRD 4.14, D50, D107): `BudgetShare` and `AgentTool`.
//!
//! An [`AgentTool`] is a [`Tool`] around a child [`Agent`]. A call runs one transient child turn:
//!
//! - the task is fenced as `External { producer: "agent:<tool-name>" }` (D56);
//! - the child's cancel token is a child of the call's, so cancelling the parent cancels the tree;
//! - the child's limits are the minimum of its own and a **reserved** share of what the parent has left, model
//!   calls included (`max_model_calls` is a hard cap, so the grants of parallel children add up to at most what
//!   is left); the reservation is released when the child ends (D107);
//! - approvals and denied calls are limits per user turn: a child counts on its parent's, whether it inherits
//!   the approver or has its own;
//! - the child's events reach the parent as `ToolProgress::SubAgent`, and its usage is added to the parent's
//!   totals and to `ToolExchange.usage` (D50);
//! - with `inherit_approver(true)`, the child's `Ask` verdicts go to the parent's approver.

use std::num::NonZeroU32;
use std::sync::{Arc, PoisonError};

use llm_discovery_client::{ContentPart, HumanMessage, ToolCall, ToolOutput, ToolSpec};
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::agent::{Agent, BudgetRemaining, RunContext, TurnContext};
use crate::dispatch::TurnState;
use crate::error::ConfigError;
use crate::event::{AgentEvent, ToolProgress};
use crate::ids::BoxFuture;
use crate::outcome::UsageTotals;
use crate::policy::{ApprovalDecision, ApprovalRequest, Approver, DenyReason};
use crate::run::turn::{ChildLimits, ChildSetup};
use crate::run::{RunOverrides, TurnInput};
use crate::tool::{Tool, ToolContext, ToolError, ToolTraits};

/// The text the model sees when a child did not complete. It never carries the child's own error.
const CHILD_FAILED: &str = "the sub-agent did not finish its task";

/// The depth limit's text.
const TOO_DEEP: &str = "sub-agents are nested too deeply";

/// The default nesting depth of sub-agents (D50).
const DEFAULT_MAX_DEPTH: u32 = 3;

/// What a child agent may use of its parent's remaining budget. Reserved at child start; unused parts are
/// refunded at the end (D107).
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::BudgetShare;
///
/// let share = BudgetShare::default();
/// assert_eq!((share.token_fraction, share.tool_call_fraction), (0.5, 0.5));
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct BudgetShare {
    /// A cap on the child's steps.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_steps: Option<NonZeroU32>,
    /// The share of the parent's remaining tokens: 0.5.
    pub token_fraction: f32,
    /// The share of the parent's remaining tool calls: 0.5. The same fraction is the share of its remaining
    /// model calls.
    pub tool_call_fraction: f32,
}

impl BudgetShare {
    /// The default share.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Caps the child's steps.
    #[must_use]
    pub fn with_max_steps(mut self, n: NonZeroU32) -> Self {
        self.max_steps = Some(n);
        self
    }

    /// Sets the token share.
    #[must_use]
    pub fn with_token_fraction(mut self, f: f32) -> Self {
        self.token_fraction = f;
        self
    }

    /// Sets the tool-call share.
    #[must_use]
    pub fn with_tool_call_fraction(mut self, f: f32) -> Self {
        self.tool_call_fraction = f;
        self
    }

    /// Checks that both fractions are numbers above 0 and at most 1.
    ///
    /// # Errors
    ///
    /// A `ConfigError` naming the first bad fraction.
    pub fn validate(&self) -> Result<(), ConfigError> {
        let fractions = [
            ("budget_share.token_fraction", self.token_fraction),
            ("budget_share.tool_call_fraction", self.tool_call_fraction),
        ];
        for (option, value) in fractions {
            if !(value.is_finite() && value > 0.0 && value <= 1.0) {
                return Err(ConfigError::new(
                    option,
                    "must be above 0 and at most 1; a share of 0 would stop the child at once",
                ));
            }
        }
        Ok(())
    }
}

impl Default for BudgetShare {
    fn default() -> Self {
        Self {
            max_steps: None,
            token_fraction: 0.5,
            tool_call_fraction: 0.5,
        }
    }
}

// ---------------------------------------------------------------------------------------------- the ledger

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct Counts {
    input: u64,
    output: u64,
    tool_calls: u32,
    model_calls: u32,
}

/// What children of one parent turn hold of its budget (D107). `BudgetRemaining` is a snapshot taken at the start
/// of a step, so the ledger remembers, for that step, what running children have reserved (`held`) and what the
/// finished ones used (`used`). It starts afresh when the step changes: the next snapshot has the usage in it.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct Ledger {
    step: u32,
    held: Counts,
    used: Counts,
}

/// What one child holds, to give back when it ends.
#[derive(Debug, Clone, Copy)]
struct Grant {
    step: u32,
    held: Counts,
    limits: ChildLimits,
}

/// `fraction` of `available`, rounded up.
fn share_of(available: u64, fraction: f32) -> u64 {
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    let part = (available as f64 * f64::from(fraction)).ceil() as u64;
    part.min(available)
}

impl Ledger {
    /// Reserves a child's share of what is left: `fraction` of the remainder after what other children hold or
    /// used in this step. A limit the parent does not have stays `None`.
    fn reserve(&mut self, step: u32, left: &BudgetRemaining, share: &BudgetShare) -> Grant {
        if self.step != step {
            *self = Self {
                step,
                ..Self::default()
            };
        }
        let taken_in = self.held.input.saturating_add(self.used.input);
        let taken_out = self.held.output.saturating_add(self.used.output);
        let taken_tools = u64::from(self.held.tool_calls) + u64::from(self.used.tool_calls);
        let input = left
            .input_tokens
            .map(|n| share_of(n.saturating_sub(taken_in), share.token_fraction));
        let output = left
            .output_tokens
            .map(|n| share_of(n.saturating_sub(taken_out), share.token_fraction));
        let tools = left.tool_calls.map(|n| {
            let part = share_of(
                u64::from(n).saturating_sub(taken_tools),
                share.tool_call_fraction,
            );
            u32::try_from(part).unwrap_or(u32::MAX)
        });
        // Model calls are a hard cap, so they are reserved like the rest: `tool_call_fraction` of what is left
        // after what other children hold or used. Each grant is at most what remains, so the grants of the
        // children of one step add up to at most what the parent had left (`max_model_calls` cannot be passed).
        let taken_models = u64::from(self.held.model_calls) + u64::from(self.used.model_calls);
        let models = left.model_calls.map(|n| {
            let part = share_of(
                u64::from(n).saturating_sub(taken_models),
                share.tool_call_fraction,
            );
            u32::try_from(part).unwrap_or(u32::MAX)
        });
        self.held.input = self.held.input.saturating_add(input.unwrap_or(0));
        self.held.output = self.held.output.saturating_add(output.unwrap_or(0));
        self.held.tool_calls = self.held.tool_calls.saturating_add(tools.unwrap_or(0));
        self.held.model_calls = self.held.model_calls.saturating_add(models.unwrap_or(0));
        Grant {
            step,
            held: Counts {
                input: input.unwrap_or(0),
                output: output.unwrap_or(0),
                tool_calls: tools.unwrap_or(0),
                model_calls: models.unwrap_or(0),
            },
            limits: ChildLimits {
                model_calls: models,
                input_tokens: input,
                output_tokens: output,
                tool_calls: tools,
            },
        }
    }

    /// Gives a grant back and records what the child used.
    fn release(&mut self, grant: &Grant, usage: Option<&UsageTotals>) {
        if self.step != grant.step {
            return;
        }
        self.held.input = self.held.input.saturating_sub(grant.held.input);
        self.held.output = self.held.output.saturating_sub(grant.held.output);
        self.held.tool_calls = self.held.tool_calls.saturating_sub(grant.held.tool_calls);
        self.held.model_calls = self.held.model_calls.saturating_sub(grant.held.model_calls);
        if let Some(usage) = usage {
            // The estimate is added even when the server reported usage, as `budget_hit` does for the parent's
            // own count, so a later sibling's share may be a little smaller than needed. That errs on the side
            // of the limit.
            self.used.input = self.used.input.saturating_add(
                usage
                    .input_tokens
                    .saturating_add(usage.estimated_input_tokens),
            );
            self.used.output = self.used.output.saturating_add(usage.output_tokens);
            self.used.tool_calls = self.used.tool_calls.saturating_add(usage.tool_calls);
            self.used.model_calls = self.used.model_calls.saturating_add(usage.model_calls);
        }
    }
}

/// A grant that is given back when it is dropped, with what the child used when `finish` was called.
struct Reservation {
    state: Arc<TurnState>,
    grant: Grant,
    usage: Option<UsageTotals>,
}

impl Reservation {
    fn take(
        state: &Arc<TurnState>,
        step: u32,
        left: &BudgetRemaining,
        share: &BudgetShare,
    ) -> Self {
        let grant = state
            .reserved
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .reserve(step, left, share);
        Self {
            state: Arc::clone(state),
            grant,
            usage: None,
        }
    }

    fn limits(&self) -> ChildLimits {
        self.grant.limits
    }

    fn finish(&mut self, usage: UsageTotals) {
        self.usage = Some(usage);
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        self.state
            .reserved
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .release(&self.grant, self.usage.as_ref());
    }
}

// ---------------------------------------------------------------------------------------------- the approver

/// What a child's steps showed so far, to count its usage when it ends without a `Finished` event (a `Failed`
/// one carries no totals). It follows the turn's own counts: a model call per step, a tool call per exchange,
/// and the usage of nested children.
#[derive(Debug, Default)]
struct Tally {
    usage: UsageTotals,
}

impl Tally {
    fn observe(&mut self, event: &AgentEvent) {
        match event {
            AgentEvent::StepFinished(step) => {
                self.usage.add_usage(step.usage.as_ref());
                let calls = u32::try_from(step.tools.len()).unwrap_or(u32::MAX);
                self.usage.tool_calls = self.usage.tool_calls.saturating_add(calls);
                for nested in step.tools.iter().filter_map(|t| t.usage.as_ref()) {
                    self.usage.add(nested);
                }
            }
            // A failed model call ends the child with no step, so its call is not otherwise seen. It counts as
            // one call: over-counting toward the cap is safer than under-counting. A failure before any call
            // (the child refused at its start) counts one too.
            AgentEvent::Failed(_) => {
                self.usage.model_calls = self.usage.model_calls.saturating_add(1);
            }
            _ => {}
        }
    }
}

/// The parent's approver as the child's: a request from the child is decided by the parent's approver, in the
/// parent's turn context (D107).
struct ParentApprover<P> {
    approver: Arc<dyn Approver<P>>,
    turn: TurnContext<P>,
}

impl<P: Send + Sync + 'static, C: Send + Sync + 'static> Approver<C> for ParentApprover<P> {
    fn decide<'a>(
        &'a self,
        request: ApprovalRequest,
        _cx: &'a TurnContext<C>,
    ) -> BoxFuture<'a, ApprovalDecision> {
        self.approver.decide(request, &self.turn)
    }
}

// ---------------------------------------------------------------------------------------------- the tool

type ContextMap<P, C> = dyn Fn(&P) -> C + Send + Sync;

/// A child [`Agent`] as a tool (D50, D107). The model calls it with `{"task": "..."}`.
///
/// **The `context` mapping is where you narrow the child's authority:** it builds the child's `C` from the
/// parent's `P`, so give the child only what it needs. A child with its own pool should be built over the parent
/// pool's [`OriginLimits`](crate::OriginLimits), so the two take turns on one origin (D94).
///
/// The child's reply is returned as the tool's output, fenced as untrusted (D82). A child that stops for any
/// other reason than `Completed` is a [`ToolError::Failed`] with a fixed text.
///
/// Limits:
/// - `max_depth` (default 3): the most nested sub-agent levels; a call at that depth is refused and no child
///   turn runs;
/// - `max_subagent_calls_per_turn` of the parent's `AgentConfig` (default 8), counted across every `AgentTool`
///   and every depth of the turn: the call over it is `Denied { SubAgentLimit }`;
/// - the child's model calls, tool calls and tokens count against the parent's limits.
///
/// Skills are never inherited: the child has its own skills, selector and gating.
pub struct AgentTool<P, C> {
    agent: Agent<C>,
    spec: ToolSpec,
    context: Arc<ContextMap<P, C>>,
    share: BudgetShare,
    max_depth: u32,
    inherit_approver: bool,
    traits: ToolTraits,
}

/// Shows the tool's name and limits. The child agent and the context function are left out: neither is data an
/// app wants in a log, and the agent's own `Debug` is what shows a pool (SM7).
impl<P, C> std::fmt::Debug for AgentTool<P, C> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AgentTool")
            .field("name", &self.spec.name)
            .field("max_depth", &self.max_depth)
            .field("inherit_approver", &self.inherit_approver)
            .finish_non_exhaustive()
    }
}

impl<P: Send + Sync + 'static, C: Send + Sync + 'static> AgentTool<P, C> {
    /// A tool that runs `agent` on the task. `spec` gives the name and description (see
    /// [`task_spec`](Self::task_spec)); `context` builds the child's context from the parent's.
    #[must_use]
    pub fn new(
        agent: Agent<C>,
        spec: ToolSpec,
        context: impl Fn(&P) -> C + Send + Sync + 'static,
    ) -> Self {
        Self {
            agent,
            spec,
            context: Arc::new(context),
            share: BudgetShare::default(),
            max_depth: DEFAULT_MAX_DEPTH,
            inherit_approver: true,
            traits: ToolTraits::new().with_untrusted_output(true),
        }
    }

    /// The spec of a tool that takes `{"task": string}`.
    #[must_use]
    pub fn task_spec(name: &str, description: &str) -> ToolSpec {
        ToolSpec::new(
            name,
            description,
            json!({
                "type": "object",
                "properties": {"task": {"type": "string", "description": "What the sub-agent should do."}},
                "required": ["task"],
                "additionalProperties": false
            }),
        )
    }

    /// Sets the share of the parent's budget the child may use.
    #[must_use]
    pub fn with_budget(mut self, share: BudgetShare) -> Self {
        self.share = share;
        self
    }

    /// Sets the most nested sub-agent levels. The default is 3.
    #[must_use]
    pub fn with_max_depth(mut self, depth: u32) -> Self {
        self.max_depth = depth;
        self
    }

    /// Whether the child's `Ask` verdicts go to the parent's approver. The default is `true` (D107). With
    /// `false` the child uses its own approver, or is denied with `NoApprover`.
    #[must_use]
    pub fn inherit_approver(mut self, yes: bool) -> Self {
        self.inherit_approver = yes;
        self
    }

    /// Sets what the loop may assume about the tool, such as `requires_approval` (D78). The default is
    /// `untrusted_output`: the child's reply is fenced. This cannot be turned off: whatever traits are passed,
    /// `untrusted_output` stays on, because the reply is model output that may carry injected text.
    #[must_use]
    pub fn with_traits(mut self, traits: ToolTraits) -> Self {
        self.traits = traits.with_untrusted_output(true);
        self
    }

    fn producer(&self) -> String {
        format!("agent:{}", self.spec.name)
    }

    async fn run(&self, call: ToolCall, cx: ToolContext<P>) -> Result<ToolOutput, ToolError> {
        let task = crate::tool::decode_arguments::<TaskArgs>(&call)?.task;
        let turn = cx.turn();
        let depth = turn.depth();
        if depth >= self.max_depth {
            return Err(ToolError::failed(TOO_DEEP));
        }
        // A tool that runs outside a turn (a direct call in a test) has no turn state: it gets a throwaway one,
        // so its reservation and call counter are shared with nobody.
        let state = cx
            .turn_state()
            .cloned()
            .unwrap_or_else(|| Arc::new(TurnState::new()));
        if !state.admit_sub_agent() {
            return Err(ToolError::denied(DenyReason::SubAgentLimit));
        }
        let left = turn.remaining();
        let mut reservation = Reservation::take(&state, turn.step(), &left, &self.share);
        let approver: Option<Arc<dyn Approver<C>>> = match cx.parent_approver() {
            Some(parent) if self.inherit_approver => Some(Arc::new(ParentApprover {
                approver: Arc::clone(parent),
                turn: turn.clone(),
            })),
            _ => None,
        };
        let child = ChildSetup {
            depth: depth + 1,
            approver,
            parent: Arc::clone(&state),
            limits: reservation.limits(),
            redaction: state.redaction.clone(),
            redact_content: state.redact_content,
        };
        let mut overrides = RunOverrides::new();
        if let Some(steps) = self.share.max_steps {
            overrides = overrides.with_max_steps(steps);
        }
        if let Some(time) = left.time {
            overrides = overrides.with_deadline(time);
        }
        let input = TurnInput::from_untrusted(
            HumanMessage::new(vec![ContentPart::text(task)]),
            self.producer(),
        )
        .with_overrides(overrides);
        let app = (self.context)(cx.app());
        let rcx = RunContext::new(app)
            .with_cancel(cx.cancel().child())
            .with_priority(turn.priority());
        let mut run = self.agent.run_child(input, rcx, child);
        let mut outcome = None;
        let mut seen = Tally::default();
        while let Some(event) = run.next().await {
            seen.observe(&event);
            if let AgentEvent::Finished(done) = &event {
                outcome = Some(done.clone());
            }
            cx.progress(ToolProgress::sub_agent(depth + 1, event));
        }
        drop(run);
        // Every end settles the reservation and reports the usage: the outcome's when there is one, else what
        // the child's steps showed before it failed.
        let usage = outcome.as_ref().map_or(seen.usage, |done| done.usage);
        cx.report_usage(usage);
        reservation.finish(usage);
        let Some(outcome) = outcome else {
            return Err(ToolError::failed(CHILD_FAILED));
        };
        if !outcome.stop.is_completed() {
            return Err(ToolError::failed(CHILD_FAILED));
        }
        let text = outcome.reply_text().unwrap_or_default();
        Ok(ToolOutput::text(text))
    }
}

#[derive(Deserialize)]
struct TaskArgs {
    task: String,
}

impl<P: Send + Sync + 'static, C: Send + Sync + 'static> Tool<P> for AgentTool<P, C> {
    fn spec(&self) -> ToolSpec {
        self.spec.clone()
    }

    fn traits(&self) -> ToolTraits {
        self.traits.clone()
    }

    fn call(
        &self,
        call: ToolCall,
        cx: ToolContext<P>,
    ) -> BoxFuture<'_, Result<ToolOutput, ToolError>> {
        Box::pin(self.run(call, cx))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_and_round_trip() {
        let share = BudgetShare::default();
        assert_eq!(
            (
                share.max_steps,
                share.token_fraction,
                share.tool_call_fraction
            ),
            (None, 0.5, 0.5)
        );
        assert_eq!(serde_json::from_str::<BudgetShare>("{}").unwrap(), share);
        let tuned = BudgetShare::new()
            .with_max_steps(NonZeroU32::new(4).unwrap())
            .with_token_fraction(0.25)
            .with_tool_call_fraction(0.75);
        let json = serde_json::to_string(&tuned).unwrap();
        assert_eq!(serde_json::from_str::<BudgetShare>(&json).unwrap(), tuned);
        assert!(
            serde_json::to_value(&share)
                .unwrap()
                .get("max_steps")
                .is_none()
        );
    }

    #[test]
    fn fractions_must_be_in_range() {
        assert!(BudgetShare::default().validate().is_ok());
        assert!(
            BudgetShare::new()
                .with_token_fraction(1.0)
                .validate()
                .is_ok()
        );
        for bad in [0.0, -0.1, 1.5, f32::NAN, f32::INFINITY] {
            let token = BudgetShare::new().with_token_fraction(bad).validate();
            assert_eq!(token.unwrap_err().option, "budget_share.token_fraction");
            let calls = BudgetShare::new().with_tool_call_fraction(bad).validate();
            assert_eq!(calls.unwrap_err().option, "budget_share.tool_call_fraction");
        }
    }

    fn left(input: Option<u64>, tools: Option<u32>, models: Option<u32>) -> BudgetRemaining {
        let mut left = BudgetRemaining::new(10);
        left.input_tokens = input;
        left.output_tokens = input;
        left.tool_calls = tools;
        left.model_calls = models;
        left
    }

    #[test]
    fn two_children_cannot_both_claim_the_full_share() {
        let mut ledger = Ledger::default();
        let share = BudgetShare::default();
        let remaining = left(Some(1000), Some(10), Some(5));
        let first = ledger.reserve(1, &remaining, &share);
        let second = ledger.reserve(1, &remaining, &share);
        assert_eq!(first.limits.input_tokens, Some(500));
        assert_eq!(second.limits.input_tokens, Some(250));
        assert_eq!(first.limits.tool_calls, Some(5));
        assert_eq!(second.limits.tool_calls, Some(3));
        // model calls are a hard cap: the grants add up to at most what was left
        assert_eq!(first.limits.model_calls, Some(3));
        assert_eq!(second.limits.model_calls, Some(1));
        assert_eq!(ledger.held.model_calls, 4);
    }

    #[test]
    fn the_model_call_grants_of_any_number_of_children_never_pass_what_is_left() {
        for left_models in 1..=12_u32 {
            let mut ledger = Ledger::default();
            let remaining = left(None, None, Some(left_models));
            let granted: u32 = (0..6)
                .map(|_| {
                    ledger
                        .reserve(1, &remaining, &BudgetShare::default())
                        .limits
                        .model_calls
                        .unwrap()
                })
                .sum();
            assert!(granted <= left_models, "{granted} > {left_models}");
        }
    }

    #[test]
    fn a_child_that_failed_after_a_model_call_still_counts_its_use() {
        use crate::outcome::Step;
        use llm_discovery_client::{AiMessage, FinishReason, ModelInfo};

        // a child that showed one step and then ended with `Failed`: no outcome, only its steps
        let mut seen = Tally::default();
        let step = Step::new(
            0,
            ModelInfo::new("m"),
            AiMessage::default(),
            FinishReason::Stop,
        );
        seen.observe(&AgentEvent::StepFinished(step));
        assert_eq!(seen.usage.model_calls, 1);

        let mut ledger = Ledger::default();
        let remaining = left(None, None, Some(4));
        let first = ledger.reserve(1, &remaining, &BudgetShare::default());
        assert_eq!(first.limits.model_calls, Some(2));
        ledger.release(&first, Some(&seen.usage));
        assert_eq!(ledger.held, Counts::default());
        // 4 left, 1 used by the failed child: ceil(0.5 * 3) = 2, not ceil(0.5 * 4)
        let second = ledger.reserve(1, &remaining, &BudgetShare::default());
        assert_eq!(second.limits.model_calls, Some(2));
        assert_eq!(ledger.used.model_calls, 1);
    }

    #[test]
    fn a_failed_model_call_counts_as_one_call() {
        let mut seen = Tally::default();
        seen.observe(&AgentEvent::Failed(crate::AgentError::internal("x")));
        assert_eq!(seen.usage.model_calls, 1);
    }

    #[test]
    fn a_release_gives_the_reservation_back_and_remembers_the_use_within_the_step() {
        let mut ledger = Ledger::default();
        let share = BudgetShare::default();
        let remaining = left(Some(1000), None, Some(5));
        let first = ledger.reserve(1, &remaining, &share);
        let mut used = UsageTotals::new();
        used.input_tokens = 100;
        used.model_calls = 2;
        ledger.release(&first, Some(&used));
        let second = ledger.reserve(1, &remaining, &share);
        // 0.5 of (1000 - 100 used); the first's reservation is gone
        assert_eq!(second.limits.input_tokens, Some(450));
        // 0.5 of (5 - 2 used), rounded up
        assert_eq!(second.limits.model_calls, Some(2));
        assert_eq!(second.limits.tool_calls, None, "no limit stays no limit");
        // a new step starts from its own snapshot
        let third = ledger.reserve(2, &remaining, &share);
        assert_eq!(third.limits.input_tokens, Some(500));
    }

    #[test]
    fn a_grant_that_was_never_finished_is_given_back_whole() {
        let mut ledger = Ledger::default();
        let remaining = left(Some(100), None, None);
        let grant = ledger.reserve(1, &remaining, &BudgetShare::default());
        assert_eq!(ledger.held.input, 50);
        ledger.release(&grant, None);
        assert_eq!(ledger.held, Counts::default());
        assert_eq!(ledger.used, Counts::default());
    }
}
