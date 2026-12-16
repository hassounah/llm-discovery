//! The pure stage functions: elision, dropping turns, input truncation and the fail-closed check (D39, step
//! 3.3a). They work on a [`View`] and a [`Meter`], so they need no async, no pool and no session; the summary
//! stage (stage 2) goes between stage 1 and stage 3 in step 3.3b.
//!
//! Every function changes the view only. The stored records never change, so an elision is made sticky by the
//! [`Elided`] map: a later fit, which rebuilds the view from the same records, elides the same items to the same
//! length first, and the sent prefix stays byte-stable (D38). Elision is tracked by that map, never by looking at
//! the text, because a tool result can contain any text it likes.
//!
//! Known limit (D39 order, kept on purpose): stage 3 drops old turns before it harder-elides the current turn
//! and before it cuts an oversized new input, so a huge paste can cost the whole history although cutting the
//! paste alone might have fit. Dropped turns are not sticky either: a later fit whose elisions make room may
//! keep a turn that an earlier fit dropped.
//!
//! Cost: a stage keeps a running total and measures only the item it changes, so a fit is linear in the view
//! (not quadratic), and nothing is cloned to be measured.

use std::collections::{BTreeMap, BTreeSet};

use llm_discovery_client::{ContentPart, Message, ToolOutput};
use serde_json::json;

use super::{
    ContextBudget, ContextOverflowStop, FitReport, HeuristicCounter, Origin, TokenEstimate, View,
    ViewItem,
};
use crate::config::Notices;
use crate::ids::Seq;

/// What stays of a cut text is followed by this marker.
const ELIDED_MARK: &str = "\u{2026} [elided ";
/// Stage 3 elides the current turn's earlier steps to this share of `elide_keep_chars`.
const HARD_DIVISOR: usize = 4;
/// The least that stage 3 keeps of an elided item.
const HARD_FLOOR: usize = 16;
/// The least that truncation keeps of an oversized input, in characters.
const MIN_INPUT_KEEP: usize = 64;

/// The items elided so far in a session (sticky elision).
///
/// A record is keyed by its sequence number and keeps the length it was cut to (0 for a skill stub). A skill
/// body that is still transient has no record yet, so it is keyed by the skill's name.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Elided {
    by_seq: BTreeMap<Seq, usize>,
    skills: BTreeSet<String>,
}

impl Elided {
    /// An empty set.
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Whether nothing was elided.
    pub(crate) fn is_empty(&self) -> bool {
        self.by_seq.is_empty() && self.skills.is_empty()
    }

    /// The length record `seq` was elided to, when it was.
    pub(crate) fn keep_of(&self, seq: Seq) -> Option<usize> {
        self.by_seq.get(&seq).copied()
    }

    /// Whether the transient skill body `name` was stubbed.
    pub(crate) fn has_skill(&self, name: &str) -> bool {
        self.skills.contains(name)
    }
}

/// The options the stages need.
pub(crate) struct StageParams<'a> {
    /// Characters kept of an elided result or argument (`elide_keep_chars`).
    pub keep_chars: usize,
    /// Whether an oversized new human message is cut (`truncate_input`).
    pub truncate_input: bool,
    /// The notices, for the skill stub.
    pub notices: &'a Notices,
    /// The name of the skill tool, for the stub's `{tool}` placeholder.
    pub skill_tool: &'a str,
    /// Whether the loader is offered this turn. When it is not, the stub is the neutral text.
    pub skill_loader: bool,
}

/// The stub when the loader is not offered: it names nothing the model could call.
const NEUTRAL_STUB: &str = "[skill '{name}' was loaded in an earlier turn]";

/// What the stages did, for the [`FitReport`]. Re-applying an earlier elision (stage 0) is not counted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct Counts {
    /// Tool results and call arguments elided.
    pub elided: u32,
    /// Skill bodies elided.
    pub skills_elided: u32,
    /// Whole turns dropped.
    pub dropped_turns: u32,
    /// Whether the summary stage replaced the history.
    pub summarized: bool,
    /// Whether the new input was cut.
    pub input_truncated: bool,
}

impl Counts {
    fn any(&self) -> bool {
        self.elided > 0
            || self.skills_elided > 0
            || self.dropped_turns > 0
            || self.input_truncated
            || self.summarized
    }
}

/// The result of a fit that did not fail closed.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PureFit {
    /// The fitted view.
    pub view: View,
    /// A report when a stage did work.
    pub report: Option<FitReport>,
}

/// Measures items. A view costs `base` plus the sum of its items, so a stage can keep a running total.
pub(crate) trait Meter {
    /// The fixed cost that is not in the view: the system text and the tool schemas.
    fn base(&self) -> u64;
    /// The tokens of one item.
    fn item(&mut self, item: &ViewItem) -> u64;
}

/// The heuristic counter as a [`Meter`]. Each item is padded on its own, so a view costs at most a token per
/// item more than the counter's whole-request estimate: it errs on the safe side.
pub(crate) struct HeuristicMeter {
    counter: HeuristicCounter,
    base: u64,
}

impl Meter for HeuristicMeter {
    fn base(&self) -> u64 {
        self.base
    }

    fn item(&mut self, item: &ViewItem) -> u64 {
        self.counter.message_estimate(&item.message)
    }
}

/// A meter over the heuristic `counter` and a fixed `base` (the system text and the tool schemas).
pub(crate) fn measure_with(counter: HeuristicCounter, base: u64) -> HeuristicMeter {
    HeuristicMeter { counter, base }
}

/// The tokens of a whole view.
pub(crate) fn view_tokens(meter: &mut impl Meter, view: &View) -> u64 {
    let mut total = meter.base();
    for item in &view.items {
        total = total.saturating_add(meter.item(item));
    }
    total
}

/// Whether a turn that starts above the turn-start line summarizes before its first call (D39).
pub(crate) fn summarize_first(budget: &ContextBudget, tokens: u64, step: u32) -> bool {
    step == 0 && tokens > budget.turn_start_line
}

/// Fails closed when the fixed overhead alone leaves no room (D36): the turn stops before any call.
///
/// # Errors
///
/// A [`ContextOverflowStop`] naming the window source.
pub(crate) fn check_fixed(budget: &ContextBudget) -> Result<(), ContextOverflowStop> {
    if budget.fixed_overhead_overflows()
        && let Some(stop) = budget.overflow_stop(0, false)
    {
        return Err(stop);
    }
    Ok(())
}

/// Fails closed when the view is still over the hard limit (D39).
///
/// # Errors
///
/// A [`ContextOverflowStop`] with the tokens, the hard limit and the window source.
pub(crate) fn check_hard_limit(
    budget: &ContextBudget,
    tokens: u64,
) -> Result<(), ContextOverflowStop> {
    match budget.overflow_stop(tokens, false) {
        Some(stop) => Err(stop),
        None => Ok(()),
    }
}

/// The limit a prompt may use: `prompt_fraction` of the threshold (D35, A8). The system text is trimmed to it.
pub(crate) fn prompt_limit(threshold: u64, prompt_fraction: f64) -> u64 {
    let fraction = if prompt_fraction.is_finite() {
        prompt_fraction.clamp(0.0, 1.0)
    } else {
        0.0
    };
    // the fraction is in 0..=1, so the product stays below the threshold
    (threshold as f64 * fraction).floor() as u64
}

/// Stages 0, 1 and 3 and the fail-closed check, in order, with no summary stage.
///
/// # Errors
///
/// A [`ContextOverflowStop`] when the fixed overhead or the view does not fit.
#[cfg_attr(not(test), allow(dead_code))] // the manager drives `Fit` itself, to run the summary stage between
pub(crate) fn fit_pure(
    view: View,
    budget: &ContextBudget,
    params: &StageParams<'_>,
    elided: &mut Elided,
    meter: impl Meter,
) -> Result<PureFit, ContextOverflowStop> {
    let mut fit = Fit::start(view, budget, params, elided, meter)?;
    fit.elide();
    fit.finish()
}

/// A fit in progress, so that the summary stage (stage 2, which needs the pool and the store) can run between
/// stage 1 and stage 3: `start` (the fail-closed check on the fixed overhead, stage 0), `elide` (stage 1),
/// optionally `replace_view` with a summarized view, then `finish` (stage 3, the hard-limit check).
pub(crate) struct Fit<'a, 'p, M: Meter> {
    run: Run<'a, 'p, M>,
    view: View,
    before: u64,
}

impl<'a, 'p, M: Meter> Fit<'a, 'p, M> {
    /// Checks the fixed overhead and applies the sticky elisions (stage 0).
    ///
    /// # Errors
    ///
    /// A [`ContextOverflowStop`] when the fixed overhead alone leaves no room.
    pub(crate) fn start(
        mut view: View,
        budget: &'a ContextBudget,
        params: &'a StageParams<'p>,
        elided: &'a mut Elided,
        meter: M,
    ) -> Result<Self, ContextOverflowStop> {
        check_fixed(budget)?;
        let mut run = Run {
            budget,
            params,
            elided,
            meter,
            total: 0,
            counts: Counts::default(),
        };
        run.total = view_tokens(&mut run.meter, &view);
        let before = run.total;
        run.apply_sticky(&mut view);
        Ok(Self { run, view, before })
    }

    /// Stage 1, when the view is over the threshold.
    pub(crate) fn elide(&mut self) {
        if self.run.total > self.run.budget.threshold {
            self.run.stage1(&mut self.view);
        }
    }

    /// The tokens of the view now, with the fixed cost.
    pub(crate) fn total(&self) -> u64 {
        self.run.total
    }

    /// Takes the view out of the fit for the summary stage, which hands back a new one with `replace_view`.
    pub(crate) fn take_view(&mut self) -> View {
        std::mem::replace(&mut self.view, View::new(Vec::new()))
    }

    /// Puts a view back. `summarized` says the view is a summary's, which makes the fit report its work.
    pub(crate) fn replace_view(&mut self, view: View, summarized: bool) {
        self.run.total = view_tokens(&mut self.run.meter, &view);
        self.view = view;
        if summarized {
            self.run.counts.summarized = true;
        }
    }

    /// Stage 3 when still over the threshold, then the hard-limit check.
    ///
    /// # Errors
    ///
    /// A [`ContextOverflowStop`] when the view is still over the hard limit.
    pub(crate) fn finish(mut self) -> Result<PureFit, ContextOverflowStop> {
        if self.run.total > self.run.budget.threshold {
            self.run.stage3(&mut self.view);
        }
        let after = view_tokens(&mut self.run.meter, &self.view);
        debug_assert_eq!(after, self.run.total, "the running total drifted");
        check_hard_limit(self.run.budget, after)?;
        Ok(PureFit {
            report: report(self.run.budget, self.before, after, self.run.counts),
            view: self.view,
        })
    }
}

/// The report of a fit, or `None` when no stage did work (stage 0).
pub(crate) fn report(
    budget: &ContextBudget,
    before: u64,
    after: u64,
    counts: Counts,
) -> Option<FitReport> {
    if !counts.any() {
        return None;
    }
    let mut report = FitReport::unchanged(TokenEstimate::new(before, false), budget.summary());
    report.after = TokenEstimate::new(after, false);
    report.elided = counts.elided;
    report.skills_elided = counts.skills_elided;
    report.dropped_turns = counts.dropped_turns;
    report.input_truncated = counts.input_truncated;
    Some(report)
}

/// Where the in-flight step starts: the last AI message when it asked for tools (its results follow), else the
/// items after the last AI message, which is the new input. Never before the current turn.
pub(crate) fn inflight_start(view: &View) -> usize {
    let start = match view
        .items
        .iter()
        .rposition(|item| matches!(item.message, Message::Ai(_)))
    {
        Some(i) => match &view.items[i].message {
            Message::Ai(ai) if !ai.tool_calls.is_empty() => i,
            _ => i + 1,
        },
        None => view.current_turn_start,
    };
    start.max(view.current_turn_start).min(view.items.len())
}

fn seq_of(origin: &Origin) -> Option<Seq> {
    match origin {
        Origin::Record { seq } => Some(*seq),
        Origin::Skill { seq, .. } => *seq,
        _ => None,
    }
}

/// How an item was elided.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Elision {
    Skill,
    Traffic(u32),
}

fn record(elision: Elision, counts: &mut Counts) {
    match elision {
        Elision::Skill => counts.skills_elided += 1,
        Elision::Traffic(n) => counts.elided += n,
    }
}

/// `text` cut to `keep` characters and marked, or `None` when it is no longer than that.
fn cut(text: &str, keep: usize) -> Option<String> {
    let total = text.chars().count();
    if total <= keep {
        return None;
    }
    let head: String = text.chars().take(keep).collect();
    Some(format!("{head}{ELIDED_MARK}{} characters]", total - keep))
}

/// The stub that replaces a skill body from an earlier turn (D73).
fn stub(params: &StageParams<'_>, name: &str) -> String {
    if !params.skill_loader {
        return NEUTRAL_STUB.replace("{name}", name);
    }
    params
        .notices
        .skill_stub
        .replace("{name}", name)
        .replace("{tool}", params.skill_tool)
}

/// Elides one item, or `None` when there is nothing to cut. The caller says whether it was elided before.
fn elide_item(item: &mut ViewItem, params: &StageParams<'_>, keep: usize) -> Option<Elision> {
    if let (Origin::Skill { name, .. }, Message::Tool(tool)) = (&item.origin, &mut item.message) {
        let text = stub(params, name.as_str());
        if matches!(&tool.result, ToolOutput::Text { text: current, .. } if *current == text) {
            return None;
        }
        tool.result = ToolOutput::text(text);
        return Some(Elision::Skill);
    }
    match &mut item.message {
        Message::Tool(tool) => {
            let full = match &tool.result {
                ToolOutput::Text { text, .. } => text.clone(),
                other => serde_json::to_string(other).unwrap_or_default(),
            };
            let shorter = cut(&full, keep)?;
            tool.result = ToolOutput::text(shorter);
            Some(Elision::Traffic(1))
        }
        Message::Ai(ai) => {
            let mut n = 0;
            for call in &mut ai.tool_calls {
                if let Some(shorter) = cut(&call.arguments.to_string(), keep) {
                    call.arguments = json!({ "elided": shorter });
                    n += 1;
                }
            }
            (n > 0).then_some(Elision::Traffic(n))
        }
        _ => None,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Pass {
    Skills,
    Traffic,
}

/// One fit in progress: the options, the sticky set, the meter and the running total.
struct Run<'a, 'p, M: Meter> {
    budget: &'a ContextBudget,
    params: &'a StageParams<'p>,
    elided: &'a mut Elided,
    meter: M,
    total: u64,
    counts: Counts,
}

impl<M: Meter> Run<'_, '_, M> {
    fn swap(&mut self, before: u64, after: u64) {
        self.total = self.total.saturating_sub(before).saturating_add(after);
    }

    /// Elides item `i` to `keep` characters. A `sticky` call re-applies an earlier elision: it is not counted
    /// and not recorded again. Any other call skips an item that was elided before.
    fn elide_at(&mut self, view: &mut View, i: usize, keep: usize, sticky: bool) -> bool {
        let seq = seq_of(&view.items[i].origin);
        let transient_skill = match &view.items[i].origin {
            Origin::Skill {
                name, seq: None, ..
            } => Some(name.as_str().to_owned()),
            _ => None,
        };
        if !sticky {
            let seen = seq.is_some_and(|s| self.elided.by_seq.contains_key(&s))
                || transient_skill
                    .as_deref()
                    .is_some_and(|n| self.elided.skills.contains(n));
            if seen {
                return false;
            }
        }
        let before = self.meter.item(&view.items[i]);
        let Some(done) = elide_item(&mut view.items[i], self.params, keep) else {
            return false;
        };
        let after = self.meter.item(&view.items[i]);
        self.swap(before, after);
        if !sticky {
            let kept = if done == Elision::Skill { 0 } else { keep };
            match (seq, transient_skill) {
                (Some(seq), _) => {
                    self.elided.by_seq.insert(seq, kept);
                }
                (None, Some(name)) => {
                    self.elided.skills.insert(name);
                }
                (None, None) => {}
            }
            record(done, &mut self.counts);
        }
        true
    }

    /// Elides again every item an earlier fit elided, to the length it was elided to (stage 0).
    fn apply_sticky(&mut self, view: &mut View) {
        if self.elided.is_empty() {
            return;
        }
        let stop = inflight_start(view);
        let old = view.current_turn_start.min(view.items.len());
        for i in 0..stop {
            let keep = match seq_of(&view.items[i].origin) {
                Some(seq) => self.elided.keep_of(seq),
                None => match &view.items[i].origin {
                    // a transient skill body is only stubbed once its turn is over
                    Origin::Skill { name, .. }
                        if i < old && self.elided.has_skill(name.as_str()) =>
                    {
                        Some(0)
                    }
                    _ => None,
                },
            };
            if let Some(keep) = keep {
                self.elide_at(view, i, keep, true);
            }
        }
    }

    /// Stage 1: skill bodies from earlier turns first, then old tool results and call arguments, oldest first,
    /// each cut to `elide_keep_chars`, stopping as soon as the view is under the threshold. The current turn is
    /// not touched.
    fn stage1(&mut self, view: &mut View) {
        let old = view.current_turn_start.min(view.items.len());
        for pass in [Pass::Skills, Pass::Traffic] {
            for i in 0..old {
                if self.total <= self.budget.threshold {
                    return;
                }
                let is_skill = matches!(view.items[i].origin, Origin::Skill { .. });
                if is_skill != (pass == Pass::Skills) {
                    continue;
                }
                self.elide_at(view, i, self.params.keep_chars, false);
            }
        }
    }

    /// Stage 3: drop whole old turns oldest first (never the current one), elide the current turn's earlier
    /// steps harder, and cut an oversized new human message at head and tail when `truncate_input` is set.
    fn stage3(&mut self, view: &mut View) {
        self.drop_turns(view);
        if self.total > self.budget.threshold {
            let hard = (self.params.keep_chars / HARD_DIVISOR).max(HARD_FLOOR);
            let stop = inflight_start(view);
            for i in view.current_turn_start..stop {
                if self.total <= self.budget.threshold {
                    break;
                }
                // a skill body loaded in the current turn is never elided
                if matches!(view.items[i].origin, Origin::Skill { .. }) {
                    continue;
                }
                self.elide_at(view, i, hard, false);
            }
        }
        if self.params.truncate_input
            && self.total > self.budget.threshold
            && self.truncate_input(view)
        {
            self.counts.input_truncated = true;
        }
    }

    /// Drops the oldest whole turns before the current one, each a human message and everything up to the next
    /// one, until the view fits, in one pass. Leading system items (the summary) stay. A system item in the
    /// middle of the history goes with the turn before it.
    fn drop_turns(&mut self, view: &mut View) {
        let old = view.current_turn_start.min(view.items.len());
        let humans: Vec<usize> = (0..old)
            .filter(|&i| matches!(view.items[i].message, Message::Human(_)))
            .collect();
        let Some(&first) = humans.first() else {
            return;
        };
        let mut last_end = first;
        for (k, &start) in humans.iter().enumerate() {
            if self.total <= self.budget.threshold {
                break;
            }
            let end = humans.get(k + 1).copied().unwrap_or(old);
            let mut freed = 0_u64;
            for item in &view.items[start..end] {
                freed = freed.saturating_add(self.meter.item(item));
            }
            self.total = self.total.saturating_sub(freed);
            self.counts.dropped_turns += 1;
            last_end = end;
        }
        if last_end > first {
            view.items.drain(first..last_end);
            view.current_turn_start -= last_end - first;
        }
    }

    /// Cuts the new human message (the last one, with no AI reply after it) at head and tail so that the view
    /// fits the threshold, keeping as much as fits: it searches for the longest cut that fits instead of
    /// stepping. Returns whether it was cut.
    fn truncate_input(&mut self, view: &mut View) -> bool {
        let Some(at) = view
            .items
            .iter()
            .rposition(|item| matches!(item.message, Message::Human(_)))
        else {
            return false;
        };
        if view.items[at + 1..]
            .iter()
            .any(|item| matches!(item.message, Message::Ai(_)))
        {
            return false;
        }
        let Message::Human(human) = &view.items[at].message else {
            return false;
        };
        let Some((part, original)) = longest_text(&human.content) else {
            return false;
        };
        let chars = original.chars().count();
        let floor = MIN_INPUT_KEEP.min(chars);
        if chars <= floor {
            return false;
        }
        let current = self.meter.item(&view.items[at]);
        let rest = self.total.saturating_sub(current);
        let threshold = self.budget.threshold;
        let candidate = |keep: usize| -> ViewItem {
            let mut item = view.items[at].clone();
            if let Message::Human(human) = &mut item.message
                && let Some(ContentPart::Text { text, .. }) = human.content.get_mut(part)
            {
                *text = head_and_tail(&original, keep);
            }
            item
        };
        // the cost grows with the kept length, so the longest keep that fits is found by bisection; when even
        // the floor does not fit, the floor is used and the hard-limit check decides
        let (mut low, mut high) = (floor, chars - 1);
        while low < high {
            let mid = low + (high - low).div_ceil(2);
            let cost = self.meter.item(&candidate(mid));
            if rest.saturating_add(cost) <= threshold {
                low = mid;
            } else {
                high = mid - 1;
            }
        }
        let chosen = candidate(low);
        let cost = self.meter.item(&chosen);
        view.items[at] = chosen;
        self.total = rest.saturating_add(cost);
        true
    }
}

/// The index and text of the longest text part.
fn longest_text(parts: &[ContentPart]) -> Option<(usize, String)> {
    parts
        .iter()
        .enumerate()
        .filter_map(|(i, p)| match p {
            ContentPart::Text { text, .. } => Some((i, text.clone())),
            _ => None,
        })
        .max_by_key(|(_, text)| text.chars().count())
}

/// The first and last `keep / 2` characters of `text`, with a marker between.
fn head_and_tail(text: &str, keep: usize) -> String {
    let total = text.chars().count();
    if keep >= total {
        return text.to_owned();
    }
    let half = keep / 2;
    let head: String = text.chars().take(half).collect();
    let tail: String = text.chars().skip(total - half).collect();
    format!(
        "{head}\n{ELIDED_MARK}{} characters]\n{tail}",
        total - 2 * half
    )
}

#[cfg(test)]
mod tests {
    use llm_discovery_client::{ToolCall, ToolOutput};

    use super::*;
    use crate::context::{ContextConfig, FixedCost, SummaryOutcome, WindowSource};
    use crate::skill::SkillName;
    use crate::testing::mock_slot;

    fn budget(window: u64, fixed: FixedCost) -> ContextBudget {
        let mut slot = mock_slot();
        slot.options = crate::pool::SlotOptions::new().with_window(window);
        let mut request = llm_discovery_client::ChatRequest::new(Vec::new());
        request.max_tokens = Some(0);
        ContextBudget::derive(
            &slot,
            &request,
            fixed,
            &ContextConfig::default().with_safety_fraction(0.0),
        )
    }

    fn params(notices: &Notices) -> StageParams<'_> {
        StageParams {
            keep_chars: 200,
            truncate_input: true,
            notices,
            skill_tool: "load_skill",
            skill_loader: true,
        }
    }

    fn unpadded() -> HeuristicCounter {
        HeuristicCounter::new().with_padding(1.0)
    }

    fn item(message: Message, seq: u64) -> ViewItem {
        ViewItem::new(message, Origin::record(Seq(seq)))
    }

    fn big() -> String {
        "lorem ipsum ".repeat(200) // 2400 characters, about 600 tokens
    }

    fn ai_calling(call: &ToolCall) -> Message {
        Message::Ai(llm_discovery_client::AiMessage::new("").with_tool_call(call.clone()))
    }

    /// Two old turns (a skill body and a tool result each) and a current turn with one earlier step.
    fn transcript() -> View {
        let call = |id: &str| ToolCall::new(id, "t", json!({"q": "x".repeat(400)}));
        let c1 = call("c1");
        let c2 = call("c2");
        let c3 = call("c3");
        let skill = ToolCall::new("s1", "load_skill", json!({"name": "pdf"}));
        let items = vec![
            item(Message::human("old question one"), 1),
            item(ai_calling(&skill), 2),
            ViewItem::new(
                Message::tool(&skill, ToolOutput::text(big())),
                Origin::skill(SkillName::new("pdf").unwrap(), Some(Seq(3))),
            ),
            item(Message::ai("answer one"), 4),
            item(Message::human("old question two"), 5),
            item(ai_calling(&c1), 6),
            item(Message::tool(&c1, ToolOutput::text(big())), 7),
            item(Message::ai("answer two"), 8),
            // the current turn
            item(Message::human("new question"), 9),
            item(ai_calling(&c2), 10),
            item(Message::tool(&c2, ToolOutput::text(big())), 11),
            // the in-flight step
            item(ai_calling(&c3), 12),
            item(Message::tool(&c3, ToolOutput::text(big())), 13),
        ];
        View::new(items).with_current_turn_start(8)
    }

    fn total(view: &View) -> u64 {
        view_tokens(&mut measure_with(unpadded(), 0), view)
    }

    fn text_of(item: &ViewItem) -> String {
        match &item.message {
            Message::Tool(t) => match &t.result {
                ToolOutput::Text { text, .. } => text.clone(),
                other => serde_json::to_string(other).unwrap(),
            },
            other => format!("{other:?}"),
        }
    }

    fn fit(
        view: View,
        b: &ContextBudget,
        p: &StageParams<'_>,
        set: &mut Elided,
    ) -> Result<PureFit, ContextOverflowStop> {
        fit_pure(view, b, p, set, measure_with(unpadded(), 0))
    }

    #[test]
    fn stage_zero_changes_nothing_and_reports_nothing() {
        let notices = Notices::default();
        let view = transcript();
        let b = budget(1_000_000, FixedCost::default());
        let mut set = Elided::new();
        let fit = fit(view.clone(), &b, &params(&notices), &mut set).unwrap();
        assert_eq!(fit.view, view);
        assert!(fit.report.is_none());
        assert!(set.is_empty());
    }

    #[test]
    fn skill_bodies_go_before_tool_results_and_the_current_turn_is_untouched() {
        let notices = Notices::default();
        let view = transcript();
        let full = total(&view);
        // 300 tokens over: the old skill body (about 600) is enough, so the tool results stay
        let b = budget(full + 64 - 300, FixedCost::default());
        assert_eq!(b.threshold, full - 300);
        let mut set = Elided::new();
        let fit = fit(view.clone(), &b, &params(&notices), &mut set).unwrap();
        let report = fit.report.unwrap();
        assert_eq!(report.skills_elided, 1);
        assert_eq!(report.elided, 0, "the tool result was not needed");
        assert!(text_of(&fit.view.items[2]).contains("was loaded in an earlier turn"));
        assert!(text_of(&fit.view.items[2]).contains("pdf"));
        assert!(text_of(&fit.view.items[2]).contains("load_skill"));
        assert_eq!(
            fit.view.items[6], view.items[6],
            "the old tool result is intact"
        );
        assert_eq!(
            fit.view.items[8..],
            view.items[8..],
            "the current turn is intact"
        );
        assert_eq!(set.keep_of(Seq(3)), Some(0));
        assert!(report.after.tokens < report.before.tokens);
        assert_eq!(report.summary, SummaryOutcome::NotNeeded);
    }

    #[test]
    fn old_tool_results_and_arguments_are_cut_oldest_first_and_stay_cut() {
        let notices = Notices::default();
        let original = transcript();
        let full = total(&original);
        let b = budget(full - 900, FixedCost::default());
        let mut set = Elided::new();
        let p = params(&notices);
        let first = fit(transcript(), &b, &p, &mut set).unwrap();
        let report = first.report.clone().unwrap();
        assert_eq!(report.skills_elided, 1);
        assert!(report.elided >= 1);
        let cut_result = text_of(&first.view.items[6]);
        assert!(cut_result.contains(ELIDED_MARK) && cut_result.chars().count() < 300);
        assert_eq!(report.dropped_turns, 0);
        assert!(!report.input_truncated);
        assert_ne!(
            first.view, original,
            "the fit changed the view it was given"
        );

        // sticky: a later fit with room to spare still elides the same items, and says nothing about it
        let roomy = budget(1_000_000, FixedCost::default());
        let again = fit(transcript(), &roomy, &p, &mut set).unwrap();
        assert_eq!(text_of(&again.view.items[6]), cut_result);
        assert!(text_of(&again.view.items[2]).contains("was loaded in an earlier turn"));
        assert!(
            again.report.is_none(),
            "re-applying an elision is stage 0, no event"
        );
        assert_eq!(again.view, first.view);
        // a third fit over the same records changes nothing and says nothing
        let third = fit(transcript(), &roomy, &p, &mut set).unwrap();
        assert_eq!(third.view, again.view);
        assert!(third.report.is_none());
    }

    #[test]
    fn stage_three_drops_whole_old_turns_and_never_the_current_one() {
        let notices = Notices::default();
        let view = transcript();
        let current = total(&View::new(view.items[8..].to_vec()));
        // so tight that only the current turn can stay
        let b = budget(current + 50, FixedCost::default());
        let mut set = Elided::new();
        let fit = fit(view.clone(), &b, &params(&notices), &mut set).unwrap();
        let report = fit.report.unwrap();
        assert_eq!(report.dropped_turns, 2);
        assert_eq!(fit.view.current_turn_start, 0);
        assert_eq!(fit.view.items.len(), 5);
        assert!(matches!(fit.view.items[0].message, Message::Human(_)));
    }

    #[test]
    fn a_leading_summary_stays_and_a_mid_history_system_item_goes_with_its_turn() {
        let notices = Notices::default();
        let mut items = vec![ViewItem::new(
            Message::system("the summary"),
            Origin::Summary,
        )];
        items.extend([
            item(Message::human("one"), 1),
            item(Message::ai(big()), 2),
            // a system item in the middle of the history belongs to the turn before it
            item(Message::system("mid"), 3),
            item(Message::human("two"), 4),
            item(Message::ai(big()), 5),
            item(Message::human("current"), 6),
        ]);
        let view = View::new(items).with_current_turn_start(6);
        let keep = total(&View::new(vec![
            view.items[0].clone(),
            view.items[6].clone(),
        ]));
        let b = budget(keep + 64 + 30, FixedCost::default());
        let fit = fit(view, &b, &params(&notices), &mut Elided::new()).unwrap();
        assert_eq!(fit.report.unwrap().dropped_turns, 2);
        let texts: Vec<String> = fit.view.items.iter().map(text_of).collect();
        assert_eq!(fit.view.items.len(), 2, "{texts:?}");
        assert!(matches!(fit.view.items[0].message, Message::System(_)));
        assert!(matches!(fit.view.items[1].message, Message::Human(_)));
        assert_eq!(fit.view.current_turn_start, 1);
    }

    #[test]
    fn stage_three_elides_the_current_turns_earlier_steps_harder_but_not_the_in_flight_one() {
        let notices = Notices::default();
        let view = transcript();
        let in_flight = view.items[11..].to_vec();
        let new_input = view.items[8].clone();
        let floor = total(&View::new(
            [vec![new_input.clone()], in_flight.clone()].concat(),
        ));
        let b = budget(floor + 700, FixedCost::default());
        let mut set = Elided::new();
        let fit = fit(view, &b, &params(&notices), &mut set).unwrap();
        let report = fit.report.unwrap();
        assert_eq!(report.dropped_turns, 2);
        // earlier step: [human, ai, tool, ai, tool]; the tool result at index 2 is cut harder than 200
        let earlier = text_of(&fit.view.items[2]);
        assert!(earlier.contains(ELIDED_MARK), "{earlier}");
        assert!(earlier.chars().count() < 120, "{}", earlier.chars().count());
        assert_eq!(
            fit.view.items[3..],
            in_flight[..],
            "the in-flight step is untouched"
        );
    }

    #[test]
    fn the_harder_elision_of_stage_three_is_sticky_too() {
        let notices = Notices::default();
        let view = transcript();
        let in_flight = view.items[11..].to_vec();
        let floor = total(&View::new(
            [vec![view.items[8].clone()], in_flight].concat(),
        ));
        let b = budget(floor + 700, FixedCost::default());
        let p = params(&notices);
        let mut set = Elided::new();
        let first = fit(view.clone(), &b, &p, &mut set).unwrap();
        let cut_at_first = text_of(&first.view.items[2]);
        assert!(cut_at_first.chars().count() < 120);
        assert_eq!(set.keep_of(Seq(11)), Some(50));
        // the same records, a roomy budget: the earlier step is elided at the same length, not at 200
        let again = fit(
            view.clone(),
            &budget(1_000_000, FixedCost::default()),
            &p,
            &mut set,
        )
        .unwrap();
        assert_eq!(text_of(&again.view.items[10]), cut_at_first);
        // and a second tight fit cuts that step to the same bytes as the first (D38); it may keep an old turn
        // that the elisions made room for, but never re-cuts the step at a different length
        let third = fit(view, &b, &p, &mut set).unwrap();
        let at = third
            .view
            .items
            .iter()
            .position(|i| i.origin == Origin::record(Seq(11)))
            .unwrap();
        assert_eq!(text_of(&third.view.items[at]), cut_at_first);
    }

    #[test]
    fn an_oversized_new_input_is_cut_at_head_and_tail_and_reported() {
        let notices = Notices::default();
        let huge = format!("HEAD{}TAIL", "word ".repeat(5000));
        let view = View::new(vec![item(Message::human(huge), 1)]);
        let b = budget(1500, FixedCost::default());
        let mut set = Elided::new();
        let fitted = fit(view, &b, &params(&notices), &mut set).unwrap();
        let report = fitted.report.unwrap();
        assert!(report.input_truncated);
        let Message::Human(h) = &fitted.view.items[0].message else {
            panic!("not human");
        };
        let ContentPart::Text { text, .. } = &h.content[0] else {
            panic!("not text");
        };
        assert!(text.starts_with("HEAD") && text.ends_with("TAIL"), "{text}");
        assert!(text.contains(ELIDED_MARK));
        assert!(report.after.tokens <= b.threshold);
        // it keeps as much as fits, not a sliver
        assert!(
            report.after.tokens + 40 >= b.threshold,
            "{}",
            report.after.tokens
        );

        // with truncate_input off the same view fails closed
        let view = View::new(vec![item(Message::human("word ".repeat(5000)), 1)]);
        let mut p = params(&notices);
        p.truncate_input = false;
        let err = fit(view, &b, &p, &mut Elided::new()).unwrap_err();
        assert_eq!(err.limit, b.hard_limit);
        assert!(err.tokens > err.limit);
    }

    #[test]
    fn an_input_a_hundred_times_the_window_still_converges() {
        let notices = Notices::default();
        let window = 2000;
        let b = budget(window, FixedCost::default());
        // about 100 windows of prose: 100 * 2000 * 4 characters
        let huge = format!("HEAD{}TAIL", "word ".repeat(160_000));
        let view = View::new(vec![item(Message::human(huge), 1)]);
        let fitted = fit(view, &b, &params(&notices), &mut Elided::new()).unwrap();
        let report = fitted.report.unwrap();
        assert!(report.input_truncated);
        assert!(
            report.after.tokens <= b.threshold,
            "{}",
            report.after.tokens
        );
        assert!(report.after.tokens + 40 >= b.threshold);
    }

    #[test]
    fn a_multibyte_and_multipart_input_is_cut_on_character_boundaries() {
        let notices = Notices::default();
        let cjk = "\u{4e16}\u{754c}".repeat(3000);
        let view = View::new(vec![item(
            Message::human_parts(vec![
                ContentPart::text("short part"),
                ContentPart::text(cjk),
            ]),
            1,
        )]);
        let b = budget(1500, FixedCost::default());
        let fitted = fit(view, &b, &params(&notices), &mut Elided::new()).unwrap();
        assert!(fitted.report.unwrap().input_truncated);
        let Message::Human(h) = &fitted.view.items[0].message else {
            panic!("not human");
        };
        let ContentPart::Text { text: first, .. } = &h.content[0] else {
            panic!("not text");
        };
        assert_eq!(first, "short part", "only the longest part is cut");
        let ContentPart::Text { text, .. } = &h.content[1] else {
            panic!("not text");
        };
        assert!(text.contains(ELIDED_MARK) && text.starts_with('\u{4e16}'));
    }

    #[test]
    fn fail_closed_names_the_window_source_and_the_limit() {
        let notices = Notices::default();
        // a current turn that cannot shrink: an in-flight tool result is never touched
        let call = ToolCall::new("c", "t", json!({}));
        let view = View::new(vec![
            item(Message::human("go"), 1),
            item(ai_calling(&call), 2),
            item(Message::tool(&call, ToolOutput::text(big())), 3),
        ]);
        let b = budget(200, FixedCost::default());
        let err = fit(view, &b, &params(&notices), &mut Elided::new()).unwrap_err();
        assert_eq!(err.limit, b.hard_limit);
        assert!(err.tokens > b.hard_limit);
        assert!(!err.exact);
        assert_eq!(err.window_source, Some(WindowSource::SlotOverride));
        let stop = err.into_stop();
        assert!(matches!(
            stop,
            crate::outcome::StopReason::ContextOverflow { .. }
        ));
    }

    #[test]
    fn a_leading_system_message_and_an_unanswered_call_survive_a_tight_fit() {
        let notices = Notices::default();
        let call = ToolCall::new("pending", "t", json!({"a": 1}));
        let view = View::new(vec![
            ViewItem::new(Message::system("rules of the house"), Origin::Prompt),
            item(Message::human("old"), 1),
            item(Message::ai(big()), 2),
            item(Message::human("now"), 3),
            // an unanswered call: no result follows
            item(ai_calling(&call), 4),
        ])
        .with_current_turn_start(3);
        let b = budget(120, FixedCost::default());
        let fitted = fit(view, &b, &params(&notices), &mut Elided::new()).unwrap();
        assert_eq!(fitted.report.unwrap().dropped_turns, 1);
        assert!(matches!(fitted.view.items[0].message, Message::System(_)));
        let Message::Ai(ai) = &fitted.view.items.last().unwrap().message else {
            panic!("the unanswered call is gone");
        };
        assert_eq!(ai.tool_calls[0].arguments, json!({"a": 1}));
    }

    #[test]
    fn a_fixed_overhead_over_the_threshold_overflows_before_any_work() {
        let notices = Notices::default();
        let b = budget(1000, FixedCost::new(900, 200, 0));
        assert!(b.fixed_overhead_overflows());
        let err = fit(
            View::new(vec![item(Message::human("hi"), 1)]),
            &b,
            &params(&notices),
            &mut Elided::new(),
        )
        .unwrap_err();
        assert_eq!(err.tokens, 1100);
        assert_eq!(err.limit, b.threshold);
        assert_eq!(err.window_source, Some(WindowSource::SlotOverride));
        // the summary reserve counts too
        let b = budget(1000, FixedCost::new(500, 100, 450));
        assert!(check_fixed(&b).is_err());
        let b = budget(1000, FixedCost::new(500, 100, 100));
        assert!(check_fixed(&b).is_ok());
    }

    #[test]
    fn turn_start_hysteresis_fires_above_the_line_on_the_first_step_only() {
        let b = budget(1000, FixedCost::default());
        // a 1000-token window with no reply reserve: threshold 936 (the 64-token floor), line 0.85 of it
        assert_eq!((b.threshold, b.turn_start_line), (936, 795));
        assert!(summarize_first(&b, 796, 0));
        assert!(!summarize_first(&b, 795, 0));
        assert!(!summarize_first(&b, 900, 1));
    }

    #[test]
    fn the_prompt_limit_is_a_fraction_of_the_threshold() {
        assert_eq!(prompt_limit(1000, 0.5), 500);
        assert_eq!(prompt_limit(1001, 0.5), 500);
        assert_eq!(prompt_limit(1000, 1.0), 1000);
        assert_eq!(prompt_limit(1000, 2.0), 1000, "clamped");
        assert_eq!(prompt_limit(1000, f64::NAN), 0);
        assert_eq!(prompt_limit(0, 0.5), 0);
    }

    #[test]
    fn the_in_flight_step_is_found_from_the_last_ai_message() {
        let call = ToolCall::new("c", "t", json!({}));
        let view = View::new(vec![
            item(Message::human("a"), 1),
            item(ai_calling(&call), 2),
            item(Message::tool(&call, ToolOutput::text("r")), 3),
        ]);
        assert_eq!(inflight_start(&view), 1);
        let answered = View::new(vec![
            item(Message::human("a"), 1),
            item(Message::ai("b"), 2),
            item(Message::human("c"), 3),
        ]);
        assert_eq!(inflight_start(&answered), 2);
        assert_eq!(inflight_start(&View::default()), 0);
        let only = View::new(vec![item(Message::human("a"), 1)]);
        assert_eq!(inflight_start(&only), 0);
    }

    #[test]
    fn the_fit_report_of_a_scripted_transcript_is_snapshotted() {
        let notices = Notices::default();
        let view = transcript();
        let b = budget(total(&view) - 900, FixedCost::default());
        let mut set = Elided::new();
        let fit = fit(view, &b, &params(&notices), &mut set).unwrap();
        insta::assert_json_snapshot!("stages_report", fit.report.unwrap());
    }

    #[test]
    fn cutting_keeps_the_head_and_marks_the_rest() {
        assert!(cut("short", 200).is_none());
        let long = "x".repeat(300);
        let once = cut(&long, 200).unwrap();
        assert!(once.contains("100 characters]"));
        let cut_text = head_and_tail("abcdefghij", 4);
        assert!(cut_text.starts_with("ab") && cut_text.ends_with("ij"));
        assert_eq!(head_and_tail("abc", 10), "abc");
    }

    #[test]
    fn a_result_that_contains_the_marker_text_is_still_elided() {
        let notices = Notices::default();
        let call = ToolCall::new("c", "t", json!({}));
        let hostile = format!("{ELIDED_MARK}5 characters] {}", "A".repeat(5000));
        let view = View::new(vec![
            item(Message::human("old"), 1),
            item(ai_calling(&call), 2),
            item(Message::tool(&call, ToolOutput::text(hostile)), 3),
            item(Message::ai("done"), 4),
            item(Message::human("now"), 5),
        ])
        .with_current_turn_start(4);
        let b = budget(400, FixedCost::default());
        let fitted = fit(view, &b, &params(&notices), &mut Elided::new()).unwrap();
        assert!(fitted.report.unwrap().elided >= 1);
        assert!(text_of(&fitted.view.items[2]).chars().count() < 300);
    }

    #[test]
    fn a_call_whose_arguments_look_elided_is_still_elided() {
        let notices = Notices::default();
        let call = ToolCall::new("c", "t", json!({"elided": "z".repeat(3000)}));
        let mut ai = item(ai_calling(&call), 1);
        let p = params(&notices);
        assert!(matches!(
            elide_item(&mut ai, &p, 50),
            Some(Elision::Traffic(1))
        ));
        let Message::Ai(done) = &ai.message else {
            panic!("not ai");
        };
        assert!(
            done.tool_calls[0].arguments["elided"]
                .as_str()
                .unwrap()
                .len()
                < 200
        );
    }

    #[test]
    fn a_skill_body_without_a_record_is_made_sticky_by_its_name() {
        let notices = Notices::default();
        let skill = ToolCall::new("s1", "load_skill", json!({"name": "pdf"}));
        let make = || {
            View::new(vec![
                item(Message::human("old"), 1),
                item(ai_calling(&skill), 2),
                ViewItem::new(
                    Message::tool(&skill, ToolOutput::text(big())),
                    Origin::skill(SkillName::new("pdf").unwrap(), None),
                ),
                item(Message::ai("ok"), 4),
                item(Message::human("now"), 5),
            ])
            .with_current_turn_start(4)
        };
        let b = budget(total(&make()) - 100, FixedCost::default());
        let p = params(&notices);
        let mut set = Elided::new();
        let first = fit(make(), &b, &p, &mut set).unwrap();
        assert_eq!(first.report.unwrap().skills_elided, 1);
        assert!(set.has_skill("pdf"));
        let roomy = budget(1_000_000, FixedCost::default());
        let again = fit(make(), &roomy, &p, &mut set).unwrap();
        assert!(text_of(&again.view.items[2]).contains("was loaded in an earlier turn"));
        assert!(again.report.is_none());
        // the same skill loaded in the current turn is never stubbed
        let current = View::new(vec![
            item(Message::human("now"), 5),
            item(ai_calling(&skill), 6),
            ViewItem::new(
                Message::tool(&skill, ToolOutput::text(big())),
                Origin::skill(SkillName::new("pdf").unwrap(), None),
            ),
            item(Message::ai("ok"), 8),
        ]);
        let kept = fit(current.clone(), &roomy, &p, &mut set).unwrap();
        assert_eq!(kept.view, current);
    }

    #[test]
    fn json_results_and_arguments_are_elided_to_text_and_an_object() {
        let notices = Notices::default();
        let call = ToolCall::new("c", "t", json!({"q": "y".repeat(500)}));
        let mut ai = item(ai_calling(&call), 1);
        let mut tool = item(
            Message::tool(&call, ToolOutput::json(json!({"rows": "z".repeat(500)}))),
            2,
        );
        let p = params(&notices);
        assert!(matches!(
            elide_item(&mut ai, &p, 50),
            Some(Elision::Traffic(1))
        ));
        assert!(matches!(
            elide_item(&mut tool, &p, 50),
            Some(Elision::Traffic(1))
        ));
        let Message::Ai(ai) = &ai.message else {
            panic!("not ai");
        };
        assert!(ai.tool_calls[0].arguments["elided"].is_string());
        assert!(text_of(&tool).contains(ELIDED_MARK));
        let mut human = item(Message::human("hi"), 3);
        assert!(elide_item(&mut human, &p, 1).is_none());
    }

    #[test]
    fn a_long_history_is_fitted_in_linear_time() {
        // 3000 old turns: a quadratic fit would measure millions of items
        struct Counting {
            calls: u64,
            inner: HeuristicMeter,
        }
        impl Meter for Counting {
            fn base(&self) -> u64 {
                self.inner.base()
            }
            fn item(&mut self, item: &ViewItem) -> u64 {
                self.calls += 1;
                self.inner.item(item)
            }
        }
        let notices = Notices::default();
        let mut items = Vec::new();
        for n in 0..3000_u64 {
            items.push(item(Message::human(format!("question {n}")), n * 2 + 1));
            items.push(item(
                Message::ai("an answer of some length ".repeat(8)),
                n * 2 + 2,
            ));
        }
        items.push(item(Message::human("current"), 6001));
        let current = items.len() - 1;
        let view = View::new(items).with_current_turn_start(current);
        let b = budget(2000, FixedCost::default());
        let mut meter = Counting {
            calls: 0,
            inner: measure_with(unpadded(), 0),
        };
        let mut counting = |view: View| {
            let mut run_meter = Counting {
                calls: 0,
                inner: measure_with(unpadded(), 0),
            };
            std::mem::swap(&mut run_meter, &mut meter);
            let out = fit_pure_ref(view, &b, &params(&notices), &mut Elided::new(), &mut meter);
            std::mem::swap(&mut run_meter, &mut meter);
            out
        };
        let fitted = counting(view).unwrap();
        assert!(fitted.report.unwrap().dropped_turns > 2000);
        assert!(meter.calls < 40_000, "{} item measures", meter.calls);
    }

    /// `fit_pure` over a borrowed meter, so a test can read it afterwards.
    fn fit_pure_ref<M: Meter>(
        view: View,
        b: &ContextBudget,
        p: &StageParams<'_>,
        set: &mut Elided,
        meter: &mut M,
    ) -> Result<PureFit, ContextOverflowStop> {
        struct Borrowed<'m, M: Meter>(&'m mut M);
        impl<M: Meter> Meter for Borrowed<'_, M> {
            fn base(&self) -> u64 {
                self.0.base()
            }
            fn item(&mut self, item: &ViewItem) -> u64 {
                self.0.item(item)
            }
        }
        fit_pure(view, b, p, set, Borrowed(meter))
    }
}
