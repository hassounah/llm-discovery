//! Context (TRD 4.11, D35-D42): the manager seam, the view, the budget vocabulary and the prompt sources.
//!
//! Step 2.1 declares the vocabulary, the heuristic counter, the budget data and the pass-through manager. The
//! pure stage functions are 3.3a, `StagedContext` is 3.3b and `ExactCounter` is 3.4.

#[cfg(feature = "context")]
mod budget;
// The calibration, the stage functions and the prompt fit are pure and tested here; `StagedContext` calls them in
// step 3.3b, so until then they are dead code outside the tests.
#[cfg(feature = "context")]
#[cfg_attr(not(test), allow(dead_code))]
mod count;
#[cfg(feature = "context")]
mod exact;
#[cfg(feature = "context")]
mod passthrough;
#[cfg(feature = "context")]
#[cfg_attr(not(test), allow(dead_code))]
mod prompt;
#[cfg(feature = "context")]
mod staged;
#[cfg(feature = "context")]
#[cfg_attr(not(test), allow(dead_code))]
mod stages;
#[cfg(feature = "context")]
mod summary;

use std::sync::Arc;

#[cfg(feature = "context")]
pub use budget::{ContextBudget, ContextConfig, FixedCost, SummaryConfig};
#[cfg(feature = "context")]
pub use count::HeuristicCounter;
#[cfg(feature = "context")]
pub use exact::ExactCounter;
#[cfg(feature = "context")]
pub use staged::StagedContext;

use llm_discovery_client::{ChatRequest, Message, Usage};
use serde::{Deserialize, Serialize};

use crate::agent::TurnContext;
use crate::config::{Notices, Priority};
use crate::ids::{BoxFuture, Seq};
use crate::outcome::StopReason;
use crate::pool::{ModelPool, ModelRequirements, ModelSlot};
use crate::redact::Redactor;
use crate::session::Session;
use crate::skill::{CatalogueEntry, SkillName};

/// Where a view item came from (D38).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Origin {
    /// A stored record.
    #[non_exhaustive]
    Record {
        /// Its sequence number.
        seq: Seq,
    },
    /// Written by the library to keep roles alternating (D29, D84).
    Synthetic,
    /// Added for this request only.
    Transient,
    /// System text from the prompt.
    Prompt,
    /// The rolling summary.
    Summary,
    /// A loaded skill body (D73).
    #[non_exhaustive]
    Skill {
        /// The skill.
        name: SkillName,
        /// The record, or `None` while the body is transient.
        seq: Option<Seq>,
    },
}

impl Origin {
    /// A stored record.
    #[must_use]
    pub fn record(seq: Seq) -> Self {
        Self::Record { seq }
    }

    /// A loaded skill body.
    #[must_use]
    pub fn skill(name: SkillName, seq: Option<Seq>) -> Self {
        Self::Skill { name, seq }
    }
}

/// One message of the view with its origin.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct ViewItem {
    /// The message.
    pub message: Message,
    /// Where it came from.
    pub origin: Origin,
}

impl ViewItem {
    /// An item.
    #[must_use]
    pub fn new(message: Message, origin: Origin) -> Self {
        Self { message, origin }
    }
}

/// What the model will see: messages with their origins, so the two cannot drift apart (D38).
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::{Message, Origin, View, ViewItem};
///
/// let view = View::new(vec![ViewItem::new(Message::human("hi"), Origin::Transient)]);
/// assert_eq!(view.items.len(), 1);
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Default)]
pub struct View {
    /// The items, oldest first.
    pub items: Vec<ViewItem>,
    /// The index of the first item of the current turn, so stages never touch it when they drop or elide
    /// whole old turns. 0 means the whole view is the current turn.
    pub current_turn_start: usize,
}

impl View {
    /// A view of `items`, all of them in the current turn.
    #[must_use]
    pub fn new(items: Vec<ViewItem>) -> Self {
        Self {
            items,
            current_turn_start: 0,
        }
    }

    /// Sets where the current turn starts (clamped to the item count).
    #[must_use]
    pub fn with_current_turn_start(mut self, index: usize) -> Self {
        self.current_turn_start = index.min(self.items.len());
        self
    }

    /// The messages only.
    #[must_use]
    pub fn messages(&self) -> Vec<Message> {
        self.items.iter().map(|item| item.message.clone()).collect()
    }
}

/// A token count and whether it is exact.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenEstimate {
    /// The tokens.
    pub tokens: u64,
    /// Whether the server counted them.
    pub exact: bool,
}

impl TokenEstimate {
    /// An estimate.
    #[must_use]
    pub fn new(tokens: u64, exact: bool) -> Self {
        Self { tokens, exact }
    }
}

/// Counts the tokens of a request.
pub trait TokenCounter: Send + Sync {
    /// The estimate for `request`.
    fn count<'a>(&'a self, request: &'a ChatRequest) -> BoxFuture<'a, TokenEstimate>;

    /// The estimate for `request` as sent to `slot`. A counter that tokenizes per model, or calibrates per
    /// slot, overrides this; the default ignores the slot.
    fn count_for<'a>(
        &'a self,
        _slot: &'a ModelSlot,
        request: &'a ChatRequest,
    ) -> BoxFuture<'a, TokenEstimate> {
        self.count(request)
    }
}

impl<T: TokenCounter + ?Sized> TokenCounter for Arc<T> {
    fn count<'a>(&'a self, request: &'a ChatRequest) -> BoxFuture<'a, TokenEstimate> {
        (**self).count(request)
    }

    fn count_for<'a>(
        &'a self,
        slot: &'a ModelSlot,
        request: &'a ChatRequest,
    ) -> BoxFuture<'a, TokenEstimate> {
        (**self).count_for(slot, request)
    }
}

/// Where the context window came from, first known wins (D35). Always compiled (D88).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WindowSource {
    /// `SlotOptions::window`.
    SlotOverride,
    /// `ContextConfig::window_override`.
    Override,
    /// Learned from the server's overflow reply (D40).
    ServerReported,
    /// The model card's served context.
    Served,
    /// The trained context, capped at the assumed window.
    TrainedCapped,
    /// A guess: `ContextConfig::assumed_window`.
    Assumed,
    /// A source this version does not know, read from a record a newer version wrote.
    #[serde(other)]
    Unknown,
}

/// The window, limits and threshold a fit used. Always available in a [`FitReport`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextBudgetSummary {
    /// The window.
    pub window: u64,
    /// Where it came from.
    pub source: WindowSource,
    /// The most tokens a request may hold.
    pub hard_limit: u64,
    /// Where fitting starts.
    pub threshold: u64,
}

impl ContextBudgetSummary {
    /// A summary.
    #[must_use]
    pub fn new(window: u64, source: WindowSource, hard_limit: u64, threshold: u64) -> Self {
        Self {
            window,
            source,
            hard_limit,
            threshold,
        }
    }
}

/// How the summary stage went.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SummaryOutcome {
    /// The view fit without a summary.
    NotNeeded,
    /// A summary was committed.
    Committed,
    /// A summary was committed for part of the history.
    Partial,
    /// The summary call failed.
    Failed,
    /// A recent failure keeps the stage off.
    CoolingDown,
    /// `max_model_calls` leaves no room for a summary call and the step after it, so the stage was skipped. This
    /// is not a failure and starts no cool-down.
    NoBudget,
    /// Summarizing is not configured.
    Disabled,
}

/// What catalogue trimming did (D69).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct CatalogueTrim {
    /// Whether triggers were dropped.
    pub triggers_dropped: bool,
    /// Whether descriptions were cut.
    pub descriptions_trimmed: bool,
    /// Entries removed, lowest rank first.
    pub dropped: Vec<SkillName>,
}

/// What a fit did. The event an app logs to tune `ContextConfig` and `SkillConfig`.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FitReport {
    /// The estimate before.
    pub before: TokenEstimate,
    /// The estimate after.
    pub after: TokenEstimate,
    /// The budget.
    pub budget: ContextBudgetSummary,
    /// Tool results and arguments elided.
    pub elided: u32,
    /// Skill bodies elided.
    pub skills_elided: u32,
    /// The summary stage.
    pub summary: SummaryOutcome,
    /// Whole turns dropped.
    pub dropped_turns: u32,
    /// Whether the new input was cut.
    pub input_truncated: bool,
    /// Catalogue trimming, when it happened.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub catalogue: Option<CatalogueTrim>,
    /// Prompt sections dropped.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sections_dropped: Vec<String>,
    /// Whether the summary stage made a model call. The loop counts it as a model call of the turn (D28).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub summary_call: bool,
    /// What that call reported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary_usage: Option<Usage>,
    /// What the built-in manager measured of the prompt it fitted, for the loop to hand back with the reply, so
    /// calibration pairs a reply with its own prompt even when turns share a slot.
    #[serde(skip)]
    pub(crate) basis: Option<PromptBasis>,
}

/// The shape and the heuristic's own count of one fitted prompt (D37).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PromptBasis {
    /// The prose share of the unpadded estimate, in basis points (0 to 10 000).
    pub(crate) prose_share_bp: u32,
    /// Whether any message has a part that is not text.
    pub(crate) has_media: bool,
    /// The heuristic's count of the prompt.
    pub(crate) heuristic: u64,
}

impl FitReport {
    /// A report of a fit that changed nothing.
    #[must_use]
    pub fn unchanged(estimate: TokenEstimate, budget: ContextBudgetSummary) -> Self {
        Self {
            before: estimate,
            after: estimate,
            budget,
            elided: 0,
            skills_elided: 0,
            summary: SummaryOutcome::NotNeeded,
            dropped_turns: 0,
            input_truncated: false,
            catalogue: None,
            sections_dropped: Vec::new(),
            summary_call: false,
            summary_usage: None,
            basis: None,
        }
    }
}

/// How important a prompt section is when the system text is over budget (D42).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SectionPriority {
    /// Always kept.
    Critical,
    /// Dropped after Medium sections and catalogue trimming.
    High,
    /// Dropped first.
    Medium,
}

/// The body of a prompt section.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SectionBody {
    /// Plain text.
    #[non_exhaustive]
    Text {
        /// The text.
        text: String,
    },
    /// The skill catalogue, rendered by the library and trimmed per D69.
    #[non_exhaustive]
    Catalogue {
        /// The entries.
        entries: Vec<CatalogueEntry>,
    },
}

/// One section of the system prompt.
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::{PromptSection, SectionPriority};
///
/// let section = PromptSection::text("persona", SectionPriority::Critical, "You are terse.");
/// assert!(!section.volatile);
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PromptSection {
    /// A name, for reports.
    pub name: String,
    /// Its priority.
    pub priority: SectionPriority,
    /// Its body.
    pub body: SectionBody,
    /// Whether it changes between turns; volatile sections go last (D38).
    #[serde(default)]
    pub volatile: bool,
}

impl PromptSection {
    /// A text section.
    pub fn text(
        name: impl Into<String>,
        priority: SectionPriority,
        text: impl Into<String>,
    ) -> Self {
        Self {
            name: name.into(),
            priority,
            body: SectionBody::Text { text: text.into() },
            volatile: false,
        }
    }

    /// A catalogue section.
    pub fn catalogue(
        name: impl Into<String>,
        priority: SectionPriority,
        entries: Vec<CatalogueEntry>,
    ) -> Self {
        Self {
            name: name.into(),
            priority,
            body: SectionBody::Catalogue { entries },
            volatile: false,
        }
    }

    /// Sets whether the section is volatile.
    #[must_use]
    pub fn volatile(mut self, v: bool) -> Self {
        self.volatile = v;
        self
    }
}

/// Adds sections to the system prompt. Called once per turn (D42).
pub trait PromptSource<C = ()>: Send + Sync {
    /// The sections for this turn.
    fn sections<'a>(&'a self, cx: &'a TurnContext<C>) -> BoxFuture<'a, Vec<PromptSection>>;
}

impl<C, T: PromptSource<C> + ?Sized> PromptSource<C> for Arc<T> {
    fn sections<'a>(&'a self, cx: &'a TurnContext<C>) -> BoxFuture<'a, Vec<PromptSection>> {
        (**self).sections(cx)
    }
}

/// The turn is over the model's window and cannot be fitted (D39, fail closed).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("the conversation needs {tokens} tokens but the limit is {limit}")]
pub struct ContextOverflowStop {
    /// The estimated tokens.
    pub tokens: u64,
    /// The limit.
    pub limit: u64,
    /// Whether the estimate was exact.
    pub exact: bool,
    /// Where the window came from.
    pub window_source: Option<WindowSource>,
}

impl ContextOverflowStop {
    /// An overflow.
    #[must_use]
    pub fn new(tokens: u64, limit: u64, exact: bool, window_source: Option<WindowSource>) -> Self {
        Self {
            tokens,
            limit,
            exact,
            window_source,
        }
    }

    /// The stop reason of the turn.
    #[must_use]
    pub fn into_stop(self) -> StopReason {
        StopReason::ContextOverflow {
            tokens: self.tokens,
            limit: self.limit,
            exact: self.exact,
            window_source: self.window_source,
        }
    }
}

/// What a fit needs: the slot, the request skeleton, the session for a compaction, the prompt sections and the
/// turn state.
#[non_exhaustive]
pub struct FitInput<'a> {
    /// The slot the request will go to.
    pub slot: &'a ModelSlot,
    /// The request skeleton: tools, `max_tokens` and sampling.
    pub request: &'a ChatRequest,
    /// The prompt sections, the catalogue included.
    pub sections: &'a [PromptSection],
    /// The session, for committing a compaction.
    pub session: Option<&'a Session>,
    /// The step about to run.
    pub step: u32,
    /// The turn's priority.
    pub priority: Priority,
    /// The notices, for the fences.
    pub notices: &'a Notices,
    /// The agent's static system text. The manager renders it with the fitted sections into the one leading
    /// system message (D38), so it needs the two apart.
    pub system: Option<&'a str>,
    /// What the summary stage needs from the loop: the pool, the requirements, the tier rule and the redactor.
    pub(crate) summary_env: Option<SummaryEnv<'a>>,
    /// The name of the skill loader, for the catalogue instruction and the stub (`SkillConfig::tool_name`).
    pub(crate) skill_tool: Option<&'a str>,
    /// The catalogue's own token budget and the length a description is cut to (`SkillConfig`, D69).
    pub(crate) catalogue_limits: Option<(u64, usize)>,
    /// Whether the skill loader is offered this turn. When it is not, the stub of an earlier turn's skill body
    /// does not name it.
    pub(crate) skill_loader: bool,
    /// The loaded set the session last persisted, which a compaction record carries so that folding away the
    /// last `turn_end` keeps it (§3.8). `None` for an agent with no toolkits.
    pub(crate) toolkits: Option<Vec<crate::toolkit::LoadedToolkit>>,
    /// Set to the record's sequence number when a compaction had to be written without its `toolkits`, because
    /// the record would pass the size cap (D254). The turn reads it and warns.
    pub(crate) snapshot_dropped: Option<&'a std::sync::atomic::AtomicU64>,
}

/// What the built-in summary stage reads from the loop (D83): where to find a model, which ones it may use and
/// what to scrub.
#[derive(Clone, Copy)]
#[cfg_attr(not(feature = "context"), allow(dead_code))] // only the built-in manager reads it
pub(crate) struct SummaryEnv<'a> {
    /// The pool the summarizer's call goes through.
    pub(crate) pool: &'a ModelPool,
    /// The turn's requirements, used when `SummaryConfig.model` is `None`.
    pub(crate) requirements: &'a ModelRequirements,
    /// With `FallbackPolicy::same_tier_only`, the summarizer stays in the turn's tier.
    pub(crate) same_tier_only: bool,
    /// The agent's redactor, when `redact_content` is on: the summary is scrubbed before it is committed.
    pub(crate) redactor: Option<&'a Redactor>,
    /// The turn's id: the cool-down counts turns, not fits, so a redo of a step does not use one up.
    pub(crate) turn: &'a str,
    /// The model calls the turn may still make (`max_model_calls` less the calls used); `None` for no cap.
    pub(crate) calls_left: Option<u32>,
}

impl<'a> FitInput<'a> {
    /// A fit input without a session, at step 0 and interactive priority.
    #[must_use]
    pub fn new(
        slot: &'a ModelSlot,
        request: &'a ChatRequest,
        sections: &'a [PromptSection],
        notices: &'a Notices,
    ) -> Self {
        Self {
            slot,
            request,
            sections,
            session: None,
            step: 0,
            priority: Priority::Interactive,
            notices,
            system: None,
            summary_env: None,
            skill_tool: None,
            catalogue_limits: None,
            skill_loader: true,
            toolkits: None,
            snapshot_dropped: None,
        }
    }

    /// Gives the loaded set a compaction record carries, and where to report that it was left out.
    #[must_use]
    pub(crate) fn with_toolkits(
        mut self,
        toolkits: Vec<crate::toolkit::LoadedToolkit>,
        dropped: &'a std::sync::atomic::AtomicU64,
    ) -> Self {
        self.toolkits = Some(toolkits);
        self.snapshot_dropped = Some(dropped);
        self
    }

    /// Says that the skill loader is not offered this turn, so the stub of an earlier turn's skill body must not
    /// tell the model to call it.
    #[must_use]
    pub(crate) fn without_skill_loader(mut self) -> Self {
        self.skill_loader = false;
        self
    }

    /// Names the skill loader, for the catalogue instruction and the stub.
    #[must_use]
    pub(crate) fn with_skill_tool(mut self, name: &'a str) -> Self {
        self.skill_tool = Some(name);
        self
    }

    /// Sets the catalogue's token budget and the length descriptions are cut to.
    #[must_use]
    pub(crate) fn with_catalogue_limits(mut self, tokens: u64, description_chars: usize) -> Self {
        self.catalogue_limits = Some((tokens, description_chars));
        self
    }

    /// Gives the summary stage its pool and rules.
    #[must_use]
    pub(crate) fn with_summary_env(mut self, env: SummaryEnv<'a>) -> Self {
        self.summary_env = Some(env);
        self
    }

    /// Sets the agent's static system text.
    #[must_use]
    pub fn with_system(mut self, system: &'a str) -> Self {
        self.system = Some(system);
        self
    }

    /// Sets the session.
    #[must_use]
    pub fn with_session(mut self, session: &'a Session) -> Self {
        self.session = Some(session);
        self
    }

    /// Sets the step.
    #[must_use]
    pub fn with_step(mut self, step: u32) -> Self {
        self.step = step;
        self
    }

    /// Sets the priority.
    #[must_use]
    pub fn with_priority(mut self, priority: Priority) -> Self {
        self.priority = priority;
        self
    }
}

/// What a manager learns from one model reply (D37, D40, D41, D88).
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::ReplyObservation;
///
/// let seen = ReplyObservation::new().with_input_tokens(900).with_estimated_tokens(1000);
/// assert_eq!(seen.input_tokens, Some(900));
/// assert!(!seen.prompt_truncated);
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ReplyObservation {
    /// The prompt tokens the server reported.
    pub input_tokens: Option<u64>,
    /// What the counter estimated for the same request.
    pub estimated_tokens: Option<u64>,
    /// Whether the silent-truncation guard flagged the reply; calibration never learns from it (D41).
    pub prompt_truncated: bool,
    /// The window limit parsed from a server overflow reply (D40).
    pub overflow_limit: Option<u64>,
    /// The prompt this reply answers, as the built-in manager measured it when it fitted that prompt.
    pub(crate) basis: Option<PromptBasis>,
}

impl ReplyObservation {
    /// An observation with nothing in it.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the reported input tokens.
    #[must_use]
    pub fn with_input_tokens(mut self, tokens: u64) -> Self {
        self.input_tokens = Some(tokens);
        self
    }

    /// Sets the estimate made before the call.
    #[must_use]
    pub fn with_estimated_tokens(mut self, tokens: u64) -> Self {
        self.estimated_tokens = Some(tokens);
        self
    }

    /// Sets the truncation flag.
    #[must_use]
    pub fn with_prompt_truncated(mut self, yes: bool) -> Self {
        self.prompt_truncated = yes;
        self
    }

    /// Sets the limit parsed from an overflow reply.
    #[must_use]
    pub fn with_overflow_limit(mut self, limit: u64) -> Self {
        self.overflow_limit = Some(limit);
        self
    }
}

/// Fits the view into the model's window before every call (D39).
pub trait ContextManager: Send + Sync {
    /// Tells the manager what a reply showed about `slot`: the reported tokens against the estimate, and a
    /// window limit the server named. The loop calls it after every reply. The default learns nothing.
    fn observe(&self, _slot: &ModelSlot, _observation: &ReplyObservation) {}

    /// The fitted view and a report when a stage did work, or a fail-closed overflow.
    fn fit<'a>(
        &'a self,
        view: View,
        input: FitInput<'a>,
    ) -> BoxFuture<'a, Result<(View, Option<FitReport>), ContextOverflowStop>>;

    /// The options the manager fits with, when it has any. The re-count of D89 derives its limit from them, so a
    /// raised `window_override` or a set `reply_reserve` applies there too; `None` means the defaults.
    #[cfg(feature = "context")]
    fn fit_config(&self) -> Option<&ContextConfig> {
        None
    }

    /// The window a server named in an overflow reply for `slot`, when the manager learned one (D40). The
    /// re-count of D89 derives its limit with it, so a window raised by the fit is not refused by the re-count.
    #[cfg(feature = "context")]
    fn learned_window(&self, _slot: &ModelSlot) -> Option<u64> {
        None
    }

    /// The counter the manager fits `slot` with, calibrated by what servers reported (D37). The re-count of
    /// D89 counts with it when no custom counter is installed, so a request the fit let through at the
    /// calibrated count is not refused at the plain estimate (D130). `None` means the plain heuristic.
    #[cfg(feature = "context")]
    fn calibrated_counter(&self, _slot: &ModelSlot) -> Option<HeuristicCounter> {
        None
    }

    /// Forgets the window learned for `slot`, so the next fit starts from what the slot reports again. A learned
    /// window only ever shrinks (D40), so call this when the server behind the slot changed (a new model loaded
    /// at the same address, a refreshed record). The default forgets nothing.
    ///
    /// To call it, keep a handle: build the manager first, pass a clone to `AgentBuilder::context` (clones share
    /// what was learned), and keep the other. Take the slot from `ModelPool::slots()`.
    #[cfg(feature = "context")]
    fn forget_learned(&self, _slot: &ModelSlot) {}
}

impl<T: ContextManager + ?Sized> ContextManager for Arc<T> {
    fn observe(&self, slot: &ModelSlot, observation: &ReplyObservation) {
        (**self).observe(slot, observation);
    }

    fn fit<'a>(
        &'a self,
        view: View,
        input: FitInput<'a>,
    ) -> BoxFuture<'a, Result<(View, Option<FitReport>), ContextOverflowStop>> {
        (**self).fit(view, input)
    }

    #[cfg(feature = "context")]
    fn fit_config(&self) -> Option<&ContextConfig> {
        (**self).fit_config()
    }

    #[cfg(feature = "context")]
    fn learned_window(&self, slot: &ModelSlot) -> Option<u64> {
        (**self).learned_window(slot)
    }

    #[cfg(feature = "context")]
    fn calibrated_counter(&self, slot: &ModelSlot) -> Option<HeuristicCounter> {
        (**self).calibrated_counter(slot)
    }

    #[cfg(feature = "context")]
    fn forget_learned(&self, slot: &ModelSlot) {
        (**self).forget_learned(slot);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_source_serializes_every_variant() {
        let all = [
            WindowSource::SlotOverride,
            WindowSource::Override,
            WindowSource::ServerReported,
            WindowSource::Served,
            WindowSource::TrainedCapped,
            WindowSource::Assumed,
        ];
        let json = serde_json::to_string(&all).unwrap();
        assert_eq!(
            json,
            r#"["slot_override","override","server_reported","served","trained_capped","assumed"]"#
        );
        assert_eq!(
            serde_json::from_str::<Vec<WindowSource>>(&json).unwrap(),
            all
        );
    }

    #[test]
    fn origin_round_trips_including_skill() {
        let origins = [
            Origin::record(Seq(3)),
            Origin::Synthetic,
            Origin::Transient,
            Origin::Prompt,
            Origin::Summary,
            Origin::skill(SkillName::new("s").unwrap(), Some(Seq(4))),
            Origin::skill(SkillName::new("s").unwrap(), None),
        ];
        for origin in origins {
            let json = serde_json::to_string(&origin).unwrap();
            assert_eq!(
                serde_json::from_str::<Origin>(&json).unwrap(),
                origin,
                "{json}"
            );
        }
    }

    #[test]
    fn fit_report_round_trips_and_snapshots() {
        let mut report = FitReport::unchanged(
            TokenEstimate::new(100, false),
            ContextBudgetSummary::new(4096, WindowSource::Assumed, 3584, 3405),
        );
        report.elided = 2;
        report.summary = SummaryOutcome::CoolingDown;
        report.catalogue = Some(CatalogueTrim {
            triggers_dropped: true,
            descriptions_trimmed: false,
            dropped: vec![SkillName::new("old").unwrap()],
        });
        report.sections_dropped = vec!["extra".to_owned()];
        let json = serde_json::to_string(&report).unwrap();
        assert_eq!(serde_json::from_str::<FitReport>(&json).unwrap(), report);
        insta::assert_json_snapshot!("fit_report", report);
        let plain = serde_json::to_value(FitReport::unchanged(
            TokenEstimate::new(1, true),
            ContextBudgetSummary::new(1, WindowSource::Served, 1, 1),
        ))
        .unwrap();
        assert!(plain.get("catalogue").is_none() && plain.get("sections_dropped").is_none());
    }

    #[test]
    fn prompt_sections_and_priorities() {
        assert!(
            SectionPriority::Critical < SectionPriority::High
                && SectionPriority::High < SectionPriority::Medium
        );
        let text = PromptSection::text("p", SectionPriority::Medium, "t").volatile(true);
        assert!(text.volatile);
        let catalogue = PromptSection::catalogue("skills", SectionPriority::High, Vec::new());
        assert!(matches!(catalogue.body, SectionBody::Catalogue { .. }));
        let json = serde_json::to_string(&text).unwrap();
        assert_eq!(serde_json::from_str::<PromptSection>(&json).unwrap(), text);
    }

    #[test]
    fn overflow_stop_converts_to_a_stop_reason() {
        let stop = ContextOverflowStop::new(9, 8, true, Some(WindowSource::Served));
        assert!(stop.to_string().contains('9'));
        assert!(matches!(
            stop.into_stop(),
            StopReason::ContextOverflow {
                tokens: 9,
                limit: 8,
                exact: true,
                window_source: Some(WindowSource::Served)
            }
        ));
    }

    #[test]
    fn view_messages_follow_the_items() {
        let view = View::new(vec![
            ViewItem::new(Message::human("a"), Origin::record(Seq(1))),
            ViewItem::new(Message::ai("b"), Origin::Synthetic),
        ]);
        assert_eq!(view.messages(), vec![Message::human("a"), Message::ai("b")]);
        assert!(View::default().items.is_empty());
    }
}
