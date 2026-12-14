//! The pure stage functions: elision, dropping turns, input truncation and the fail-closed check (D39, step
//! 3.3a). They work on a [`View`] and a measuring closure, so they need no async, no pool and no session; the
//! summary stage (stage 2) goes between [`stage1`] and [`stage3`] in step 3.3b.
//!
//! Every function changes the view only. The stored records never change, so an elision is made sticky by
//! the [`Elided`] set of record sequence numbers: a later fit elides the same items first.

use std::collections::BTreeSet;

use llm_discovery_client::{ChatRequest, ContentPart, Message, ToolOutput};
use serde_json::json;

use super::{
    ContextBudget, ContextOverflowStop, FitReport, HeuristicCounter, Origin, TokenEstimate, View,
    ViewItem,
};
use crate::config::Notices;
use crate::ids::Seq;

/// What stays of a cut text is marked with this prefix, so a second pass skips it.
const ELIDED_MARK: &str = "\u{2026} [elided ";
/// Stage 3 elides the current turn's earlier steps to this share of `elide_keep_chars`.
const HARD_DIVISOR: usize = 4;
/// The least that stage 3 keeps of an elided item.
const HARD_FLOOR: usize = 16;
/// The least that truncation keeps of an oversized input, in characters.
const MIN_INPUT_KEEP: usize = 64;
/// Passes truncation makes to converge on the threshold.
const TRUNCATE_PASSES: usize = 16;

/// The items elided so far in a session, by record sequence number (sticky elision).
pub(crate) type Elided = BTreeSet<Seq>;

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
}

/// What the stages did, for the [`FitReport`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct Counts {
    /// Tool results and call arguments elided.
    pub elided: u32,
    /// Skill bodies elided.
    pub skills_elided: u32,
    /// Whole turns dropped.
    pub dropped_turns: u32,
    /// Whether the new input was cut.
    pub input_truncated: bool,
}

impl Counts {
    fn any(&self) -> bool {
        self.elided > 0 || self.skills_elided > 0 || self.dropped_turns > 0 || self.input_truncated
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

/// A measuring closure over a request skeleton: the tokens of `base` plus the view's messages.
///
/// `base` is the fixed cost that is not in the view: the system text and the tool schemas.
pub(crate) fn measure_with(counter: HeuristicCounter, base: u64) -> impl FnMut(&View) -> u64 {
    move |view: &View| {
        let request = ChatRequest::new(view.messages());
        base.saturating_add(counter.estimate(&request).tokens)
    }
}

/// Whether a turn that starts above the turn-start line summarizes before its first call (D39).
pub(crate) fn summarize_first(budget: &ContextBudget, tokens: u64, step: u32) -> bool {
    step == 0 && tokens > budget.turn_start_line
}

/// The overflow decision for a view that cannot fit.
fn overflow(budget: &ContextBudget, tokens: u64, limit: u64) -> ContextOverflowStop {
    ContextOverflowStop::new(tokens, limit, false, Some(budget.window_source))
}

/// Fails closed when the fixed overhead alone leaves no room (D36): the turn stops before any call.
///
/// # Errors
///
/// A [`ContextOverflowStop`] naming the window source.
pub(crate) fn check_fixed(budget: &ContextBudget) -> Result<(), ContextOverflowStop> {
    if budget.fixed_overhead_overflows() {
        let tokens = budget
            .system_tokens
            .saturating_add(budget.tool_schema_tokens)
            .saturating_add(budget.summary_reserve);
        return Err(overflow(budget, tokens, budget.threshold));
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
    if tokens > budget.hard_limit {
        return Err(overflow(budget, tokens, budget.hard_limit));
    }
    Ok(())
}

/// Stages 0, 1 and 3 and the fail-closed check, in order, with no summary stage.
///
/// # Errors
///
/// A [`ContextOverflowStop`] when the fixed overhead or the view does not fit.
pub(crate) fn fit_pure(
    mut view: View,
    budget: &ContextBudget,
    params: &StageParams<'_>,
    elided: &mut Elided,
    mut tokens: impl FnMut(&View) -> u64,
) -> Result<PureFit, ContextOverflowStop> {
    check_fixed(budget)?;
    let before = tokens(&view);
    let mut counts = Counts::default();
    apply_sticky(&mut view, params, elided, &mut counts);
    if tokens(&view) > budget.threshold {
        stage1(&mut view, budget, params, elided, &mut tokens, &mut counts);
    }
    if tokens(&view) > budget.threshold {
        stage3(&mut view, budget, params, elided, &mut tokens, &mut counts);
    }
    let after = tokens(&view);
    check_hard_limit(budget, after)?;
    Ok(PureFit {
        report: report(budget, before, after, counts),
        view,
    })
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

/// Elides again every item an earlier fit elided, so an elision is sticky.
fn apply_sticky(
    view: &mut View,
    params: &StageParams<'_>,
    elided: &mut Elided,
    counts: &mut Counts,
) {
    if elided.is_empty() {
        return;
    }
    let stop = inflight_start(view);
    for item in &mut view.items[..stop] {
        let Some(seq) = seq_of(&item.origin) else {
            continue;
        };
        if !elided.contains(&seq) {
            continue;
        }
        record(elide_item(item, params, params.keep_chars), counts);
    }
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

fn record(elision: Option<Elision>, counts: &mut Counts) {
    match elision {
        Some(Elision::Skill) => counts.skills_elided += 1,
        Some(Elision::Traffic(n)) => counts.elided += n,
        None => {}
    }
}

/// `text` cut to `keep` characters and marked, or `None` when it is short or already cut.
fn cut(text: &str, keep: usize) -> Option<String> {
    if text.contains(ELIDED_MARK) {
        return None;
    }
    let total = text.chars().count();
    if total <= keep {
        return None;
    }
    let head: String = text.chars().take(keep).collect();
    Some(format!("{head}{ELIDED_MARK}{} characters]", total - keep))
}

/// The stub that replaces a skill body from an earlier turn (D73).
fn stub(params: &StageParams<'_>, name: &str) -> String {
    params
        .notices
        .skill_stub
        .replace("{name}", name)
        .replace("{tool}", params.skill_tool)
}

/// Elides one item, or `None` when there is nothing to cut.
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
                let already = call
                    .arguments
                    .as_object()
                    .is_some_and(|o| o.len() == 1 && o.contains_key("elided"));
                if already {
                    continue;
                }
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

/// Stage 1: skill bodies from earlier turns first, then old tool results and call arguments, oldest first,
/// each cut to `elide_keep_chars`, stopping as soon as the view is under the threshold. The current turn is not
/// touched.
pub(crate) fn stage1(
    view: &mut View,
    budget: &ContextBudget,
    params: &StageParams<'_>,
    elided: &mut Elided,
    tokens: &mut impl FnMut(&View) -> u64,
    counts: &mut Counts,
) {
    let old = view.current_turn_start.min(view.items.len());
    for pass in [Pass::Skills, Pass::Traffic] {
        for i in 0..old {
            if tokens(view) <= budget.threshold {
                return;
            }
            let is_skill = matches!(view.items[i].origin, Origin::Skill { .. });
            if is_skill != (pass == Pass::Skills) {
                continue;
            }
            let seq = seq_of(&view.items[i].origin);
            let did = elide_item(&mut view.items[i], params, params.keep_chars);
            if did.is_some()
                && let Some(seq) = seq
            {
                elided.insert(seq);
            }
            record(did, counts);
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Pass {
    Skills,
    Traffic,
}

/// Stage 3: drop whole old turns oldest first (never the current one), elide the current turn's earlier steps
/// harder, and cut an oversized new human message at head and tail when `truncate_input` is set.
pub(crate) fn stage3(
    view: &mut View,
    budget: &ContextBudget,
    params: &StageParams<'_>,
    elided: &mut Elided,
    tokens: &mut impl FnMut(&View) -> u64,
    counts: &mut Counts,
) {
    while tokens(view) > budget.threshold && drop_oldest_turn(view) {
        counts.dropped_turns += 1;
    }
    if tokens(view) > budget.threshold {
        let hard = (params.keep_chars / HARD_DIVISOR).max(HARD_FLOOR);
        let stop = inflight_start(view);
        for i in view.current_turn_start..stop {
            if tokens(view) <= budget.threshold {
                break;
            }
            // a skill body loaded in the current turn is never elided
            if matches!(view.items[i].origin, Origin::Skill { .. }) {
                continue;
            }
            let seq = seq_of(&view.items[i].origin);
            let did = elide_item(&mut view.items[i], params, hard);
            if did.is_some()
                && let Some(seq) = seq
            {
                elided.insert(seq);
            }
            record(did, counts);
        }
    }
    if params.truncate_input
        && tokens(view) > budget.threshold
        && truncate_input(view, budget, tokens)
    {
        counts.input_truncated = true;
    }
}

/// Drops the oldest whole turn before the current one: a human message and everything up to the next one.
/// Leading system items (the summary) stay. Returns whether a turn was dropped.
fn drop_oldest_turn(view: &mut View) -> bool {
    let old = view.current_turn_start.min(view.items.len());
    let humans: Vec<usize> = (0..old)
        .filter(|&i| matches!(view.items[i].message, Message::Human(_)))
        .collect();
    let Some(&first) = humans.first() else {
        return false;
    };
    let end = humans.get(1).copied().unwrap_or(old);
    view.items.drain(first..end);
    view.current_turn_start -= end - first;
    true
}

/// Cuts the new human message (the last one, with no AI reply after it) at head and tail until the view is
/// under the threshold. Returns whether it was cut.
fn truncate_input(
    view: &mut View,
    budget: &ContextBudget,
    tokens: &mut impl FnMut(&View) -> u64,
) -> bool {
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
    let total = original.chars().count();
    let mut keep = total;
    let mut changed = false;
    for _ in 0..TRUNCATE_PASSES {
        let over = tokens(view).saturating_sub(budget.threshold);
        if over == 0 {
            break;
        }
        // one token is at least one character of the worst content class (1.5 per token), so this converges
        let remove = usize::try_from(over)
            .unwrap_or(usize::MAX)
            .saturating_mul(2)
            .max(8);
        let next = keep.saturating_sub(remove).max(MIN_INPUT_KEEP.min(total));
        if next >= keep {
            break;
        }
        keep = next;
        let cut_text = head_and_tail(&original, keep);
        if let Message::Human(human) = &mut view.items[at].message
            && let Some(ContentPart::Text { text, .. }) = human.content.get_mut(part)
        {
            *text = cut_text;
            changed = true;
        }
    }
    changed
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
        let mut request = ChatRequest::new(Vec::new());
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

    /// Two old turns (a skill body and a tool result each) and a current turn with one earlier step.
    fn transcript() -> View {
        let call = |id: &str| ToolCall::new(id, "t", json!({"q": "x".repeat(400)}));
        let c1 = call("c1");
        let c2 = call("c2");
        let c3 = call("c3");
        let skill = ToolCall::new("s1", "load_skill", json!({"name": "pdf"}));
        let items = vec![
            item(Message::human("old question one"), 1),
            item(
                Message::Ai(llm_discovery_client::AiMessage::new("").with_tool_call(skill.clone())),
                2,
            ),
            ViewItem::new(
                Message::tool(&skill, ToolOutput::text(big())),
                Origin::skill(SkillName::new("pdf").unwrap(), Some(Seq(3))),
            ),
            item(Message::ai("answer one"), 4),
            item(Message::human("old question two"), 5),
            item(
                Message::Ai(llm_discovery_client::AiMessage::new("").with_tool_call(c1.clone())),
                6,
            ),
            item(Message::tool(&c1, ToolOutput::text(big())), 7),
            item(Message::ai("answer two"), 8),
            // the current turn
            item(Message::human("new question"), 9),
            item(
                Message::Ai(llm_discovery_client::AiMessage::new("").with_tool_call(c2.clone())),
                10,
            ),
            item(Message::tool(&c2, ToolOutput::text(big())), 11),
            // the in-flight step
            item(
                Message::Ai(llm_discovery_client::AiMessage::new("").with_tool_call(c3.clone())),
                12,
            ),
            item(Message::tool(&c3, ToolOutput::text(big())), 13),
        ];
        View::new(items).with_current_turn_start(8)
    }

    fn total(view: &View) -> u64 {
        measure_with(unpadded(), 0)(view)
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

    #[test]
    fn stage_zero_changes_nothing_and_reports_nothing() {
        let notices = Notices::default();
        let view = transcript();
        let b = budget(1_000_000, FixedCost::default());
        let mut set = Elided::new();
        let fit = fit_pure(
            view.clone(),
            &b,
            &params(&notices),
            &mut set,
            measure_with(unpadded(), 0),
        )
        .unwrap();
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
        let fit = fit_pure(
            view.clone(),
            &b,
            &params(&notices),
            &mut set,
            measure_with(unpadded(), 0),
        )
        .unwrap();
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
        assert_eq!(set, BTreeSet::from([Seq(3)]));
        assert!(report.after.tokens < report.before.tokens);
        assert_eq!(report.summary, SummaryOutcome::NotNeeded);
    }

    #[test]
    fn old_tool_results_and_arguments_are_cut_oldest_first_and_stay_cut() {
        let notices = Notices::default();
        let view = transcript();
        let full = total(&view);
        let b = budget(full - 900, FixedCost::default());
        let mut set = Elided::new();
        let p = params(&notices);
        let fit = fit_pure(view.clone(), &b, &p, &mut set, measure_with(unpadded(), 0)).unwrap();
        let report = fit.report.clone().unwrap();
        assert_eq!(report.skills_elided, 1);
        assert!(report.elided >= 1);
        let cut_result = text_of(&fit.view.items[6]);
        assert!(cut_result.contains(ELIDED_MARK) && cut_result.chars().count() < 300);
        assert_eq!(report.dropped_turns, 0);
        assert!(!report.input_truncated);
        assert_eq!(
            view.items[6].message,
            transcript().items[6].message,
            "records unchanged"
        );

        // sticky: a later fit with room to spare still elides the same items
        let roomy = budget(1_000_000, FixedCost::default());
        let again = fit_pure(
            transcript(),
            &roomy,
            &p,
            &mut set,
            measure_with(unpadded(), 0),
        )
        .unwrap();
        assert_eq!(text_of(&again.view.items[6]), cut_result);
        assert!(text_of(&again.view.items[2]).contains("was loaded in an earlier turn"));
        assert!(again.report.is_some());
        // and running it over its own output changes nothing more
        let twice = fit_pure(
            again.view.clone(),
            &roomy,
            &p,
            &mut set,
            measure_with(unpadded(), 0),
        )
        .unwrap();
        assert_eq!(twice.view, again.view);
        assert!(twice.report.is_none());
    }

    #[test]
    fn stage_three_drops_whole_old_turns_and_never_the_current_one() {
        let notices = Notices::default();
        let view = transcript();
        let current = total(&View::new(view.items[8..].to_vec()));
        // so tight that only the current turn can stay
        let b = budget(current + 50, FixedCost::default());
        let mut set = Elided::new();
        let fit = fit_pure(
            view.clone(),
            &b,
            &params(&notices),
            &mut set,
            measure_with(unpadded(), 0),
        )
        .unwrap();
        let report = fit.report.unwrap();
        assert_eq!(report.dropped_turns, 2);
        assert_eq!(fit.view.current_turn_start, 0);
        assert_eq!(fit.view.items.len(), 5);
        assert!(matches!(fit.view.items[0].message, Message::Human(_)));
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
        let fit = fit_pure(
            view,
            &b,
            &params(&notices),
            &mut set,
            measure_with(unpadded(), 0),
        )
        .unwrap();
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
    fn an_oversized_new_input_is_cut_at_head_and_tail_and_reported() {
        let notices = Notices::default();
        let huge = format!("HEAD{}TAIL", "word ".repeat(5000));
        let view = View::new(vec![item(Message::human(huge), 1)]);
        let b = budget(1500, FixedCost::default());
        let mut set = Elided::new();
        let fit = fit_pure(
            view,
            &b,
            &params(&notices),
            &mut set,
            measure_with(unpadded(), 0),
        )
        .unwrap();
        let report = fit.report.unwrap();
        assert!(report.input_truncated);
        let Message::Human(h) = &fit.view.items[0].message else {
            panic!("not human");
        };
        let ContentPart::Text { text, .. } = &h.content[0] else {
            panic!("not text");
        };
        assert!(text.starts_with("HEAD") && text.ends_with("TAIL"), "{text}");
        assert!(text.contains(ELIDED_MARK));
        assert!(report.after.tokens <= b.threshold);

        // with truncate_input off the same view fails closed
        let view = View::new(vec![item(Message::human("word ".repeat(5000)), 1)]);
        let mut p = params(&notices);
        p.truncate_input = false;
        let err = fit_pure(
            view,
            &b,
            &p,
            &mut Elided::new(),
            measure_with(unpadded(), 0),
        )
        .unwrap_err();
        assert_eq!(err.limit, b.hard_limit);
        assert!(err.tokens > err.limit);
    }

    #[test]
    fn fail_closed_names_the_window_source_and_the_limit() {
        let notices = Notices::default();
        // a current turn that cannot shrink: an in-flight tool result is never touched
        let call = ToolCall::new("c", "t", json!({}));
        let view = View::new(vec![
            item(Message::human("go"), 1),
            item(
                Message::Ai(llm_discovery_client::AiMessage::new("").with_tool_call(call.clone())),
                2,
            ),
            item(Message::tool(&call, ToolOutput::text(big())), 3),
        ]);
        let b = budget(200, FixedCost::default());
        let err = fit_pure(
            view,
            &b,
            &params(&notices),
            &mut Elided::new(),
            measure_with(unpadded(), 0),
        )
        .unwrap_err();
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
    fn a_fixed_overhead_over_the_threshold_overflows_before_any_work() {
        let notices = Notices::default();
        let b = budget(1000, FixedCost::new(900, 200, 0));
        assert!(b.fixed_overhead_overflows());
        let err = fit_pure(
            View::new(vec![item(Message::human("hi"), 1)]),
            &b,
            &params(&notices),
            &mut Elided::new(),
            measure_with(unpadded(), 0),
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
    fn the_in_flight_step_is_found_from_the_last_ai_message() {
        let call = ToolCall::new("c", "t", json!({}));
        let asking =
            Message::Ai(llm_discovery_client::AiMessage::new("").with_tool_call(call.clone()));
        let view = View::new(vec![
            item(Message::human("a"), 1),
            item(asking, 2),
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
        let fit = fit_pure(
            view,
            &b,
            &params(&notices),
            &mut set,
            measure_with(unpadded(), 0),
        )
        .unwrap();
        insta::assert_json_snapshot!("stages_report", fit.report.unwrap());
    }

    #[test]
    fn elision_helpers_skip_short_and_already_cut_text() {
        assert!(cut("short", 200).is_none());
        let long = "x".repeat(300);
        let once = cut(&long, 200).unwrap();
        assert!(once.contains("100 characters]"));
        assert!(cut(&once, 200).is_none());
        let cut_text = head_and_tail("abcdefghij", 4);
        assert!(cut_text.starts_with("ab") && cut_text.ends_with("ij"));
        assert_eq!(head_and_tail("abc", 10), "abc");
    }

    #[test]
    fn json_results_and_arguments_are_elided_to_text_and_an_object() {
        let notices = Notices::default();
        let call = ToolCall::new("c", "t", json!({"q": "y".repeat(500)}));
        let mut ai = item(
            Message::Ai(llm_discovery_client::AiMessage::new("").with_tool_call(call.clone())),
            1,
        );
        let mut tool = item(
            Message::tool(&call, ToolOutput::json(json!({"rows": "z".repeat(500)}))),
            2,
        );
        let p = params(&notices);
        assert!(matches!(
            elide_item(&mut ai, &p, 50),
            Some(Elision::Traffic(1))
        ));
        assert!(elide_item(&mut ai, &p, 50).is_none(), "already elided");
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
}
