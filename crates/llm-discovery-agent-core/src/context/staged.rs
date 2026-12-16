//! `StagedContext` (TRD 4.11, D35-D42): the built-in context manager. It runs the pure stages of step 3.3a
//! (elide, drop turns, truncate the input, fail closed), fits the prompt sections (D42), learns a window from a
//! server's overflow reply (D40, D88) and calibrates its heuristic from what replies report (D37, D41).
//!
//! The summary stage (stage 2, `summary.rs`) runs between stage 1 and stage 3 when `ContextConfig::summarize` is
//! set: it needs a session to commit to and the pool, which the loop hands over in the fit input.

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use llm_discovery_client::{ChatRequest, ContentPart, Message};

use super::budget::{ContextBudget, FixedCost};
use super::count::{Calibration, Shape, count_with_fallback};
use super::prompt::{DESCRIPTION_TRIM_CHARS, PromptLimits, fit_sections, render_system};
use super::stages::{Elided, Fit, StageParams, measure_with, prompt_limit, summarize_first};
use super::summary::{self, Applied};
use super::{
    ContextConfig, ContextManager, ContextOverflowStop, FitInput, FitReport, HeuristicCounter,
    Origin, ReplyObservation, SummaryOutcome, TokenCounter, TokenEstimate, View, ViewItem,
};
use crate::error::ConfigError;
use crate::ids::BoxFuture;
use crate::obs;
use crate::pool::ModelSlot;

/// The skill tool's name when the loop does not pass its own (a manager driven by hand).
const SKILL_TOOL: &str = "load_skill";
/// The most slots and sessions the manager remembers; past it the oldest knowledge is dropped wholesale.
const MAX_TRACKED: usize = 64;

/// What the manager learned about one slot.
#[derive(Debug, Clone, Copy, Default)]
struct SlotState {
    /// The window a server named in an overflow reply (D40).
    learned: Option<u64>,
    /// The learned prose ratio (D37).
    calibration: Calibration,
    /// What the last prompt held, for calibration.
    shape: Option<Shape>,
    /// The heuristic's own count of the last prompt. With a custom counter the loop's estimate is the custom
    /// count, and calibration must compare the heuristic with what the server reported, not another counter.
    heuristic: Option<u64>,
}

/// A cool-down: counted once per turn, and held for every step of a turn it covers.
#[derive(Debug, Clone)]
struct Cool {
    /// Turns left after the one in `turn`.
    left: u32,
    /// The turn the counter was last moved in.
    turn: String,
    /// Whether the turn in `turn` is a cooled one: its steps do not call the summarizer.
    held: bool,
}

/// Everything the manager remembers between fits.
#[derive(Debug, Default)]
struct State {
    slots: HashMap<String, SlotState>,
    elided: HashMap<String, Elided>,
    /// The summary stage's cool-down after a failure, per session (D39).
    cooldown: HashMap<String, Cool>,
    /// The summary committed in the turn that is running, per session, for its later steps.
    applied: HashMap<String, Applied>,
}

/// The built-in context manager: elide, summarize, drop turns, truncate the input, fail closed (D39).
///
/// Clones share what the manager has learned (windows, calibration, elisions).
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::{ContextConfig, StagedContext};
///
/// let _manager = StagedContext::new(ContextConfig::default());
/// ```
#[derive(Clone)]
pub struct StagedContext {
    config: ContextConfig,
    counter: Option<Arc<dyn TokenCounter>>,
    state: Arc<Mutex<State>>,
}

impl fmt::Debug for StagedContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StagedContext")
            .field("config", &self.config)
            .field("counter", &self.counter.as_ref().map(|_| "custom"))
            .finish_non_exhaustive()
    }
}

impl StagedContext {
    /// A manager with `config`.
    #[must_use]
    pub fn new(config: ContextConfig) -> Self {
        Self {
            config,
            counter: None,
            state: Arc::new(Mutex::new(State::default())),
        }
    }

    /// A manager with `config`, after `ContextConfig::validate`.
    ///
    /// # Errors
    ///
    /// A `ConfigError` for a value that would make every fit wrong.
    pub fn try_new(config: ContextConfig) -> Result<Self, ConfigError> {
        config.validate()?;
        Ok(Self::new(config))
    }

    /// Checks the final view with `counter` instead of the heuristic alone (D37). The stages still decide with
    /// the heuristic; the counter's number is the one tested against the hard limit and reported. A counter that
    /// panics gives the heuristic count (D90).
    #[must_use]
    pub fn with_counter(mut self, counter: Arc<dyn TokenCounter>) -> Self {
        self.counter = Some(counter);
        self
    }

    /// The options.
    #[must_use]
    pub fn config(&self) -> &ContextConfig {
        &self.config
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    async fn fit_now(
        &self,
        view: View,
        input: FitInput<'_>,
    ) -> Result<(View, Option<FitReport>), ContextOverflowStop> {
        let config = &self.config;
        let slot_key = slot_key(input.slot);
        let session_key = input.session.map(|s| s.id().as_str().to_owned());
        let (known, mut elided) = {
            let state = self.state();
            (
                state.slots.get(&slot_key).copied().unwrap_or_default(),
                session_key
                    .as_ref()
                    .and_then(|key| state.elided.get(key).cloned())
                    .unwrap_or_default(),
            )
        };
        let counter = known
            .calibration
            .counter(config.media_tokens, config.heuristic_padding);

        let skill_tool = input.skill_tool.unwrap_or(SKILL_TOOL);

        // the tool schemas
        let mut tools_only: ChatRequest = input.request.clone();
        tools_only.messages = Vec::new();
        let tool_tokens = counter.estimate(&tools_only).tokens;

        // the system text: the static text and the sections that fit under `prompt_fraction` (D42)
        let (prompt, rest, turn_start) = split_prompt(view);
        let prelim = ContextBudget::derive_with_learned(
            input.slot,
            input.request,
            FixedCost::new(0, tool_tokens, 0),
            config,
            known.learned,
        );
        let (system_text, dropped, catalogue) = if input.system.is_none()
            && input.sections.is_empty()
        {
            // no sections and no static text from the loop: the view's own system text stands
            (prompt, Vec::new(), None)
        } else {
            let static_text = input.system.unwrap_or_default();
            let static_tokens = if static_text.is_empty() {
                0
            } else {
                counter.text_estimate(static_text)
            };
            let limits = PromptLimits {
                max_tokens: prompt_limit(prelim.threshold, config.prompt_fraction)
                    .saturating_sub(static_tokens),
                description_trim_chars: input
                    .catalogue_limits
                    .map_or(DESCRIPTION_TRIM_CHARS, |(_, chars)| chars),
                notices: input.notices,
                skill_tool,
                catalogue_tokens: input
                    .catalogue_limits
                    .map_or(u64::MAX, |(tokens, _)| tokens),
            };
            let fitted = fit_sections(input.sections, &limits, &|text| counter.text_estimate(text));
            let rendered = render_system(&fitted.sections, input.notices, skill_tool);
            let text = [static_text, rendered.as_str()]
                .into_iter()
                .filter(|part| !part.is_empty())
                .collect::<Vec<_>>()
                .join("\n\n");
            (text, fitted.dropped, fitted.catalogue)
        };
        let system_tokens = if system_text.is_empty() {
            0
        } else {
            counter.message_estimate(&Message::system(system_text.clone()))
        };

        // the stages, on the view without its system message (its cost is the meter's base)
        let budget = ContextBudget::derive_with_learned(
            input.slot,
            input.request,
            FixedCost::new(system_tokens, tool_tokens, 0),
            config,
            known.learned,
        );
        let params = StageParams {
            keep_chars: config.elide_keep_chars as usize,
            truncate_input: config.truncate_input,
            notices: input.notices,
            skill_tool,
            skill_loader: input.skill_loader,
        };
        let meter = measure_with(counter, system_tokens.saturating_add(tool_tokens));

        // a summary committed earlier in this turn: the loop still holds the unfolded view
        let mut rest = rest;
        let mut turn_start = turn_start;
        if let Some(key) = &session_key {
            let applied = self.state().applied.get(key).cloned();
            if let Some(applied) = applied
                && summary::needs_apply(&rest, applied.kept_from)
            {
                (rest, turn_start) = summary::apply(rest, turn_start, &applied, input.notices);
            }
        }

        // with a custom counter, `before` is counted with it too, so before and after compare like with like
        let before_items = self.counter.as_ref().map(|_| {
            let mut all = rest.clone();
            if !system_text.is_empty() {
                all.insert(
                    0,
                    ViewItem::new(Message::system(system_text.clone()), Origin::Prompt),
                );
            }
            all
        });

        let mut fit = Fit::start(
            View::new(rest).with_current_turn_start(turn_start),
            &budget,
            &params,
            &mut elided,
            meter,
        )?;
        fit.elide();

        // stage 2: summarize (opt-in), then the cool-down (D39)
        let mut outcome = SummaryOutcome::Disabled;
        let mut summary_call = false;
        let mut summary_usage = None;
        if let Some(summary_config) = config.summarize.as_ref() {
            outcome = SummaryOutcome::NotNeeded;
            let wanted =
                fit.total() > budget.threshold || summarize_first(&budget, fit.total(), input.step);
            // the counter moves once per turn, at the turn's first fit; every later fit of the turn (the next
            // steps, a redo of a step) reads what that fit decided
            let turn = input.summary_env.map(|env| env.turn);
            let cooling = match (&session_key, turn) {
                (Some(key), Some(turn)) => {
                    let mut state = self.state();
                    match state.cooldown.get_mut(key) {
                        Some(cool) if cool.turn == turn => cool.held,
                        Some(cool) => {
                            cool.turn = turn.to_owned();
                            cool.held = cool.left > 0;
                            cool.left = cool.left.saturating_sub(1);
                            cool.held
                        }
                        None => false,
                    }
                }
                _ => false,
            };
            // a summary call is a model call: it needs room for itself and for the step that follows
            let no_budget = input
                .summary_env
                .and_then(|env| env.calls_left)
                .is_some_and(|left| left < 2);
            if wanted && cooling {
                outcome = SummaryOutcome::CoolingDown;
            } else if wanted && no_budget {
                obs::summary_skipped_no_budget();
                outcome = SummaryOutcome::NoBudget;
            } else if wanted && input.session.is_some() && input.summary_env.is_some() {
                let job = summary::Job {
                    summary: summary_config,
                    context: config,
                    input: &input,
                    counter: &counter,
                };
                let done = summary::run(&job, fit.take_view()).await;
                outcome = done.outcome;
                summary_call = done.called;
                summary_usage = done.usage;
                let summarized = done.applied.is_some();
                fit.replace_view(done.view, summarized);
                if let Some(key) = &session_key {
                    let mut state = self.state();
                    if state.cooldown.len() >= MAX_TRACKED && !state.cooldown.contains_key(key) {
                        state.cooldown.clear();
                    }
                    if outcome == SummaryOutcome::Failed {
                        // the failing turn is cooled too, for its later steps
                        state.cooldown.insert(
                            key.clone(),
                            Cool {
                                left: summary_config.cooldown_turns.max(1),
                                turn: input
                                    .summary_env
                                    .map_or_else(String::new, |e| e.turn.to_owned()),
                                held: true,
                            },
                        );
                    }
                    if let Some(applied) = done.applied {
                        if state.applied.len() >= MAX_TRACKED && !state.applied.contains_key(key) {
                            state.applied.clear();
                        }
                        state.applied.insert(key.clone(), applied);
                    }
                }
            }
        }
        let fitted = fit.finish()?;

        // the view the model sees: the system message first
        let mut items = fitted.view.items;
        let mut current_turn_start = fitted.view.current_turn_start;
        if !system_text.is_empty() {
            items.insert(
                0,
                ViewItem::new(Message::system(system_text), Origin::Prompt),
            );
            current_turn_start += 1;
        }
        let out = View::new(items).with_current_turn_start(current_turn_start);

        // the report: the pure one when a stage did work, else an unchanged one with the measured size
        let measured = measure_view(&counter, &out, tool_tokens);
        let mut report = fitted
            .report
            .unwrap_or_else(|| FitReport::unchanged(measured, budget.summary()));
        report.sections_dropped = dropped;
        report.catalogue = catalogue;
        report.summary = outcome;
        report.summary_call = summary_call;
        report.summary_usage = summary_usage;
        let heuristic = measured.tokens;

        // a custom counter has the last word on the hard limit (D37, D90)
        if let (Some(custom), Some(before_items)) = (&self.counter, before_items) {
            let mut request = input.request.clone();
            request.messages = out.messages();
            let (estimate, fell_back) =
                count_with_fallback(custom.as_ref(), input.slot, &request, &counter).await;
            if fell_back {
                obs::counter_panicked();
            }
            if let Some(stop) = budget.overflow_stop(estimate.tokens, estimate.exact) {
                return Err(stop);
            }
            let did_work = report.elided > 0
                || report.skills_elided > 0
                || report.dropped_turns > 0
                || report.input_truncated
                || report.summary_call
                || matches!(
                    report.summary,
                    SummaryOutcome::Committed | SummaryOutcome::Partial
                );
            // no stage work: the view is what went in, so both numbers are the custom count of it, and the
            // extra count (a request to the server, with an exact counter) is made only when there is work
            report.before = if did_work {
                let mut before_request = input.request.clone();
                before_request.messages =
                    before_items.into_iter().map(|item| item.message).collect();
                count_with_fallback(custom.as_ref(), input.slot, &before_request, &counter)
                    .await
                    .0
            } else {
                estimate
            };
            report.after = estimate;
        }

        // remember what this fit learned about the prompt, and the elisions of the session
        {
            let mut request = input.request.clone();
            request.messages = out.messages();
            let shape = counter.shape(&request);
            let mut state = self.state();
            if state.slots.len() >= MAX_TRACKED && !state.slots.contains_key(&slot_key) {
                state.slots.clear();
            }
            let entry = state.slots.entry(slot_key).or_default();
            entry.shape = Some(shape);
            entry.heuristic = Some(heuristic);
            if let Some(key) = session_key {
                if state.elided.len() >= MAX_TRACKED && !state.elided.contains_key(&key) {
                    state.elided.clear();
                }
                state.elided.insert(key, elided);
            }
        }
        Ok((out, Some(report)))
    }
}

/// A key for what is learned per slot: the request origin and the model id.
fn slot_key(slot: &ModelSlot) -> String {
    let info = slot.model.describe();
    let origin = info
        .origin
        .as_ref()
        .map(|url| url.origin().ascii_serialization())
        .unwrap_or_default();
    format!("{origin}|{}", info.model_id)
}

/// Takes the system messages (`Origin::Prompt`) out of `view`. Returns their text, the other items, and where
/// the current turn starts among those.
fn split_prompt(view: View) -> (String, Vec<ViewItem>, usize) {
    let current_turn_start = view.current_turn_start;
    let mut text: Vec<String> = Vec::new();
    let mut rest = Vec::with_capacity(view.items.len());
    let mut before_turn = 0;
    for (at, item) in view.items.into_iter().enumerate() {
        if item.origin == Origin::Prompt {
            if let Message::System(system) = &item.message {
                let part: String = system
                    .content
                    .iter()
                    .filter_map(|part| match part {
                        ContentPart::Text { text, .. } => Some(text.as_str()),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
                    .join("\n");
                text.push(part);
            }
            if at < current_turn_start {
                before_turn += 1;
            }
        } else {
            rest.push(item);
        }
    }
    (
        text.join("\n\n"),
        rest,
        current_turn_start.saturating_sub(before_turn),
    )
}

/// The heuristic size of the whole request: the view and the tool schemas.
fn measure_view(counter: &HeuristicCounter, view: &View, tool_tokens: u64) -> TokenEstimate {
    let messages: u64 = view
        .items
        .iter()
        .map(|item| counter.message_estimate(&item.message))
        .sum();
    TokenEstimate::new(messages.saturating_add(tool_tokens), false)
}

impl Default for StagedContext {
    fn default() -> Self {
        Self::new(ContextConfig::default())
    }
}

impl ContextManager for StagedContext {
    fn observe(&self, slot: &ModelSlot, observation: &ReplyObservation) {
        let key = slot_key(slot);
        let mut state = self.state();
        if state.slots.len() >= MAX_TRACKED && !state.slots.contains_key(&key) {
            state.slots.clear();
        }
        let entry = state.slots.entry(key).or_default();
        if let Some(limit) = observation.overflow_limit.filter(|limit| *limit > 0) {
            // a second report can only lower what was learned (X1)
            entry.learned = Some(entry.learned.map_or(limit, |known| known.min(limit)));
        }
        // a custom counter's number says nothing about the heuristic: calibrate with the heuristic's own count
        let estimated = if self.counter.is_some() {
            entry.heuristic
        } else {
            observation.estimated_tokens
        };
        if let (Some(reported), Some(estimated)) = (observation.input_tokens, estimated) {
            let shape = entry.shape.unwrap_or(Shape {
                prose_share: 0.0,
                has_media: true,
            });
            entry.calibration.learn(
                estimated,
                reported,
                self.config.heuristic_padding.max(1.0),
                observation.prompt_truncated,
                shape,
            );
        }
    }

    fn fit<'a>(
        &'a self,
        view: View,
        input: FitInput<'a>,
    ) -> BoxFuture<'a, Result<(View, Option<FitReport>), ContextOverflowStop>> {
        Box::pin(self.fit_now(view, input))
    }

    fn fit_config(&self) -> Option<&ContextConfig> {
        Some(&self.config)
    }

    fn learned_window(&self, slot: &ModelSlot) -> Option<u64> {
        self.state().slots.get(&slot_key(slot))?.learned
    }
}

#[cfg(test)]
mod tests {
    use llm_discovery_client::{ChatRequest, Message};

    use super::*;
    use crate::config::Notices;
    use crate::context::{PromptSection, SectionPriority, WindowSource};
    use crate::ids::Seq;
    use crate::testing::mock_slot;

    fn human(text: &str, seq: u64) -> ViewItem {
        ViewItem::new(Message::human(text), Origin::record(Seq(seq)))
    }

    #[tokio::test]
    async fn a_short_view_fits_unchanged_and_the_system_message_leads() {
        let manager = StagedContext::default();
        let slot = mock_slot();
        let request = ChatRequest::new(Vec::new());
        let notices = Notices::default();
        let view = View::new(vec![human("hello there", 1)]);
        let input = FitInput::new(&slot, &request, &[], &notices).with_system("be brief");
        let (out, report) = manager.fit(view, input).await.unwrap();
        assert_eq!(out.items.len(), 2);
        assert_eq!(out.items[0].origin, Origin::Prompt);
        assert_eq!(out.items[1].origin, Origin::record(Seq(1)));
        let report = report.unwrap();
        assert_eq!(report.before, report.after);
        assert_eq!(report.budget.window, 4096);
        assert_eq!(report.budget.source, WindowSource::Assumed);
    }

    #[tokio::test]
    async fn a_view_without_static_text_keeps_its_own_system_message() {
        let manager = StagedContext::default();
        let slot = mock_slot();
        let request = ChatRequest::new(Vec::new());
        let notices = Notices::default();
        let view = View::new(vec![
            ViewItem::new(Message::system("rules of the house"), Origin::Prompt),
            human("hi", 1),
        ])
        .with_current_turn_start(1);
        let (out, _) = manager
            .fit(view, FitInput::new(&slot, &request, &[], &notices))
            .await
            .unwrap();
        assert!(matches!(&out.items[0].message, Message::System(_)));
        assert_eq!(out.items.len(), 2);
    }

    #[tokio::test]
    async fn a_learned_window_raises_an_assumed_one_and_only_lowers_a_known_one() {
        let manager = StagedContext::default();
        let slot = mock_slot();
        let request = ChatRequest::new(Vec::new());
        let notices = Notices::default();
        let fit = |m: &StagedContext| {
            let view = View::new(vec![human("x", 1)]);
            let input = FitInput::new(&slot, &request, &[], &notices);
            futures_util::FutureExt::now_or_never(m.fit(view, input))
                .unwrap()
                .unwrap()
                .1
                .unwrap()
        };
        assert_eq!(fit(&manager).budget.window, 4096);
        manager.observe(&slot, &ReplyObservation::new().with_overflow_limit(8192));
        let report = fit(&manager);
        assert_eq!(report.budget.window, 8192);
        assert_eq!(report.budget.source, WindowSource::ServerReported);
        // a later, lower report lowers it; a higher one does not raise it again
        manager.observe(&slot, &ReplyObservation::new().with_overflow_limit(2048));
        manager.observe(&slot, &ReplyObservation::new().with_overflow_limit(16384));
        assert_eq!(fit(&manager).budget.window, 2048);
    }

    #[tokio::test]
    async fn sections_over_the_prompt_budget_are_dropped_in_priority_order() {
        let config = ContextConfig::default().with_window_override(1024);
        let manager = StagedContext::new(config);
        let slot = mock_slot();
        let request = ChatRequest::new(Vec::new());
        let notices = Notices::default();
        let big = "word ".repeat(400);
        let sections = vec![
            PromptSection::text("must", SectionPriority::Critical, "keep this"),
            PromptSection::text("nice", SectionPriority::Medium, big),
        ];
        let view = View::new(vec![human("hi", 1)]);
        let (out, report) = manager
            .fit(view, FitInput::new(&slot, &request, &sections, &notices))
            .await
            .unwrap();
        let report = report.unwrap();
        assert_eq!(report.sections_dropped, ["nice"]);
        let Message::System(system) = &out.items[0].message else {
            panic!("a system message leads");
        };
        let text = format!("{system:?}");
        assert!(text.contains("keep this") && !text.contains("word word"));
    }

    #[tokio::test]
    async fn a_panicking_counter_gives_the_heuristic_count() {
        struct Boom;
        impl TokenCounter for Boom {
            fn count<'a>(&'a self, _request: &'a ChatRequest) -> BoxFuture<'a, TokenEstimate> {
                panic!("counter exploded");
            }
        }
        let manager = StagedContext::default().with_counter(Arc::new(Boom));
        let slot = mock_slot();
        let request = ChatRequest::new(Vec::new());
        let notices = Notices::default();
        let view = View::new(vec![human("hello there", 1)]);
        let (_, report) = manager
            .fit(view, FitInput::new(&slot, &request, &[], &notices))
            .await
            .unwrap();
        let report = report.unwrap();
        assert!(!report.after.exact && report.after.tokens > 0);
    }

    #[tokio::test]
    async fn a_custom_counter_decides_the_hard_limit() {
        struct Huge;
        impl TokenCounter for Huge {
            fn count<'a>(&'a self, _request: &'a ChatRequest) -> BoxFuture<'a, TokenEstimate> {
                Box::pin(std::future::ready(TokenEstimate::new(1_000_000, true)))
            }
        }
        let manager = StagedContext::default().with_counter(Arc::new(Huge));
        let slot = mock_slot();
        let request = ChatRequest::new(Vec::new());
        let notices = Notices::default();
        let view = View::new(vec![human("hi", 1)]);
        let stop = manager
            .fit(view, FitInput::new(&slot, &request, &[], &notices))
            .await
            .unwrap_err();
        assert!(stop.exact && stop.tokens == 1_000_000);
    }

    #[test]
    fn calibration_learns_from_a_reply_and_skips_a_flagged_one() {
        let manager = StagedContext::default();
        let slot = mock_slot();
        let ratio = |m: &StagedContext| {
            m.state()
                .slots
                .values()
                .next()
                .map(|s| s.calibration.ratio())
        };
        manager.observe(
            &slot,
            &ReplyObservation::new()
                .with_input_tokens(2000)
                .with_estimated_tokens(1000),
        );
        let learned = ratio(&manager).unwrap();
        assert!(learned < 4.0, "{learned}");
        let flagged = StagedContext::default();
        flagged.observe(
            &slot,
            &ReplyObservation::new()
                .with_input_tokens(10)
                .with_estimated_tokens(1000)
                .with_prompt_truncated(true),
        );
        assert_eq!(ratio(&flagged), Some(4.0));
    }

    #[tokio::test]
    async fn a_custom_counter_does_not_skew_the_calibration() {
        struct Fixed;
        impl TokenCounter for Fixed {
            fn count<'a>(&'a self, _request: &'a ChatRequest) -> BoxFuture<'a, TokenEstimate> {
                Box::pin(std::future::ready(TokenEstimate::new(500, true)))
            }
        }
        let slot = mock_slot();
        let request = ChatRequest::new(Vec::new());
        let notices = Notices::default();
        let text = "word ".repeat(60);
        let fit = |m: &StagedContext| {
            let view = View::new(vec![human(&text, 1)]);
            futures_util::FutureExt::now_or_never(
                m.fit(view, FitInput::new(&slot, &request, &[], &notices)),
            )
            .unwrap()
            .unwrap();
        };
        let custom = StagedContext::default().with_counter(Arc::new(Fixed));
        let plain = StagedContext::default();
        fit(&custom);
        fit(&plain);
        let heuristic = plain.state().slots.values().next().unwrap().heuristic;
        assert_eq!(
            custom.state().slots.values().next().unwrap().heuristic,
            heuristic,
            "the heuristic's own count is kept beside the custom one"
        );
        assert_ne!(heuristic, Some(500));
        // the loop hands over the custom counter's number as its estimate; calibration must not use it
        custom.observe(
            &slot,
            &ReplyObservation::new()
                .with_input_tokens(2000)
                .with_estimated_tokens(500),
        );
        plain.observe(
            &slot,
            &ReplyObservation::new()
                .with_input_tokens(2000)
                .with_estimated_tokens(heuristic.unwrap()),
        );
        let ratio =
            |m: &StagedContext| m.state().slots.values().next().unwrap().calibration.ratio();
        assert_eq!(ratio(&custom), ratio(&plain));
        assert_ne!(ratio(&custom), 4.0, "something was learned");
    }
}
