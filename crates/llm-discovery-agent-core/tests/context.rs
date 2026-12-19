//! Context wiring through `Agent` and the loop (T6, step 3.3b): fitting under a small window, the fail-closed
//! stop, the D40 re-fit under the X1 rule, `WindowAssumed`, the D41 guard, prompt sections end to end and the
//! panic guard around a custom counter.
//!
//! The summary stage and the pool-dependent cases (A6-A9) come with the second half of step 3.3b.

#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;

use std::sync::Arc;

use llm_discovery_agent_core::mock::{MockChatModel, MockFailure};
use llm_discovery_agent_core::{
    Agent, AgentBuilder, AgentEvent, AiMessage, BoxFuture, ChatModel, ChatRequest, ChatResponse,
    ContextConfig, FinishReason, FnTool, Message, ModelCard, ModelInfo, ModelPool, PromptSection,
    PromptSource, ProviderId, RunContext, SectionPriority, SlotOptions, StagedContext, StopReason,
    TokenCounter, TokenEstimate, ToolOutput, ToolSpec, TurnContext, TurnInput, Usage, Warning,
};

use common::{asks, builder, call, drain, invariants, outcome, said};

/// `pairs` finished exchanges of about 60 tokens each.
fn history(pairs: usize) -> Vec<Message> {
    (0..pairs)
        .flat_map(|n| {
            [
                Message::human(format!("question {n} {}", "word ".repeat(50))),
                Message::ai(format!("answer {n} {}", "word ".repeat(50))),
            ]
        })
        .collect()
}

async fn run_with(agent: &Agent<()>, history: Vec<Message>, text: &str) -> Vec<AgentEvent> {
    let events = drain(agent.run(history, TurnInput::text(text), RunContext::default())).await;
    invariants::check(&events);
    events
}

fn fitted(events: &[AgentEvent]) -> Vec<&llm_discovery_agent_core::FitReport> {
    events
        .iter()
        .filter_map(|e| match e {
            AgentEvent::ContextFitted(report) => Some(report),
            _ => None,
        })
        .collect()
}

fn warnings(events: &[AgentEvent]) -> Vec<&Warning> {
    events
        .iter()
        .filter_map(|e| match e {
            AgentEvent::Warning(w) => Some(w),
            _ => None,
        })
        .collect()
}

fn pool_with(
    model: Arc<MockChatModel>,
    card: Option<ModelCard>,
    options: SlotOptions,
) -> ModelPool {
    let as_dyn: Arc<dyn ChatModel> = model;
    ModelPool::builder()
        .model_with(as_dyn, card, options)
        .build()
        .unwrap()
}

// 3.3b-A1 -------------------------------------------------------------------------------------------------

#[tokio::test]
async fn a1_a_long_history_fits_under_a_small_window_and_the_report_is_in_the_event() {
    let (model, b) = builder(MockChatModel::new("m").reply(said("ok")));
    let config = ContextConfig::default().with_window_override(2048);
    let agent = b.context(StagedContext::new(config)).build().unwrap();
    let events = run_with(&agent, history(40), "and now?").await;
    assert!(
        outcome(&events).stop.is_completed(),
        "{:?}",
        outcome(&events).stop
    );
    let reports = fitted(&events);
    assert_eq!(reports.len(), 1, "one step, one report");
    let report = reports[0];
    assert!(report.after.tokens < report.before.tokens);
    assert!(report.dropped_turns > 0 || report.elided > 0);
    assert!(report.after.tokens <= report.budget.hard_limit);
    // the request sent is the fitted view: far fewer messages than the 81 in the history
    let sent = &model.requests()[0];
    assert!(sent.messages.len() < 40, "{}", sent.messages.len());
    assert!(matches!(sent.messages.last(), Some(Message::Human(_))));
}

// 3.3b-A2 -------------------------------------------------------------------------------------------------

#[tokio::test]
async fn a2_a_view_that_cannot_fit_stops_with_context_overflow_and_sends_no_request() {
    let (model, b) = builder(MockChatModel::new("m").reply(said("x")));
    let config = ContextConfig::default().with_truncate_input(false);
    let agent = b.context(StagedContext::new(config)).build().unwrap();
    let events = run_with(&agent, Vec::new(), &"word ".repeat(40_000)).await;
    assert!(matches!(
        outcome(&events).stop,
        StopReason::ContextOverflow { .. }
    ));
    assert!(model.requests().is_empty());
}

#[tokio::test]
async fn a2_an_oversized_input_is_cut_when_truncation_is_on_and_reported() {
    let (model, b) = builder(MockChatModel::new("m").reply(said("x")));
    let agent = b.build().unwrap();
    let events = run_with(&agent, Vec::new(), &"word ".repeat(40_000)).await;
    assert!(outcome(&events).stop.is_completed());
    assert!(fitted(&events)[0].input_truncated);
    assert_eq!(model.requests().len(), 1);
}

// 3.3b-A3 (X1: D40, D88) ------------------------------------------------------------------------------------

fn overflow(limit: Option<u64>) -> MockFailure {
    MockFailure::ContextOverflow {
        limit,
        requested: Some(9000),
    }
}

#[tokio::test]
async fn a3_an_overflow_reply_on_an_assumed_window_raises_it_and_the_step_is_retried_once() {
    let model = MockChatModel::new("m")
        .fail(overflow(Some(8192)))
        .reply(said("ok"));
    let (model, b) = builder(model);
    let agent = b.build().unwrap();
    // about 5000 tokens: more than the assumed 4096 holds, less than 8192
    let events = run_with(&agent, history(80), "and now?").await;
    assert!(
        outcome(&events).stop.is_completed(),
        "{:?} {:?} {}",
        outcome(&events).stop,
        common::labels(&events),
        model.requests().len()
    );
    let requests = model.requests();
    assert_eq!(requests.len(), 2, "the rejected request and the retry");
    assert!(
        requests[1].messages.len() > requests[0].messages.len(),
        "the re-fit used the raised window: {} then {}",
        requests[0].messages.len(),
        requests[1].messages.len()
    );
    assert!(
        events
            .iter()
            .any(|e| matches!(e, AgentEvent::StepReset { index: 0, .. }))
    );
}

#[tokio::test]
async fn a3_the_learned_window_is_capped_at_the_trained_length() {
    let mut card = ModelCard::new("m");
    card.trained_context_length = Some(6000);
    let model = Arc::new(
        MockChatModel::new("m")
            .fail(overflow(Some(8192)))
            .reply(said("ok")),
    );
    let pool = pool_with(Arc::clone(&model), Some(card), SlotOptions::default());
    let agent = AgentBuilder::new(pool).build().unwrap();
    let events = run_with(&agent, history(80), "and now?").await;
    assert!(outcome(&events).stop.is_completed());
    let requests = model.requests();
    // 6000 holds fewer messages than 8192 would
    let (uncapped, b) = builder(
        MockChatModel::new("m")
            .fail(overflow(Some(8192)))
            .reply(said("ok")),
    );
    run_with(&b.build().unwrap(), history(80), "and now?").await;
    assert!(requests[1].messages.len() < uncapped.requests()[1].messages.len());
}

#[tokio::test]
async fn a3_a_known_window_is_not_raised_by_a_server_reply() {
    let model = Arc::new(
        MockChatModel::new("m")
            .fail(overflow(Some(8192)))
            .fail(overflow(Some(8192))),
    );
    let pool = pool_with(
        Arc::clone(&model),
        None,
        SlotOptions::default().with_window(4096),
    );
    let agent = AgentBuilder::new(pool).build().unwrap();
    let events = run_with(&agent, history(80), "and now?").await;
    // the learned number leaves the fitted window as it was (the known one holds), so the same view would
    // overflow again: the turn stops as if no number was learned, with no retry (L5)
    assert!(matches!(
        outcome(&events).stop,
        StopReason::ContextOverflow { .. }
    ));
    assert_eq!(model.requests().len(), 1);
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, AgentEvent::StepReset { .. })),
        "no retry, so no reset"
    );
}

#[tokio::test]
async fn a3_a_second_overflow_ends_the_turn_with_the_second_limit() {
    let model = MockChatModel::new("m")
        .fail(overflow(Some(8192)))
        .fail(overflow(Some(16_384)))
        .reply(said("never"));
    let (model, b) = builder(model);
    let agent = b.build().unwrap();
    let events = run_with(&agent, history(10), "go").await;
    let StopReason::ContextOverflow { limit, tokens, .. } = outcome(&events).stop else {
        panic!("{:?}", outcome(&events).stop);
    };
    // the stop carries what the server named in its second reply (L7)
    assert_eq!(limit, 16_384);
    assert_eq!(tokens, 9000);
    assert_eq!(model.requests().len(), 2);
}

#[tokio::test]
async fn a3_an_overflow_with_a_limit_and_no_manager_stops_with_that_limit() {
    let (model, b) = builder(MockChatModel::new("m").fail(overflow(Some(8192))));
    let agent = b.without_context_management().build().unwrap();
    let events = run_with(&agent, history(2), "go").await;
    let StopReason::ContextOverflow { limit, tokens, .. } = outcome(&events).stop else {
        panic!("{:?}", outcome(&events).stop);
    };
    assert_eq!(limit, 8192);
    assert_eq!(tokens, 9000);
    assert_eq!(model.requests().len(), 1);
}

#[tokio::test]
async fn a3_an_overflow_with_no_number_ends_the_turn_without_a_retry() {
    let (model, b) = builder(
        MockChatModel::new("m")
            .fail(overflow(None))
            .reply(said("never")),
    );
    let agent = b.build().unwrap();
    let events = run_with(&agent, history(10), "go").await;
    assert!(matches!(
        outcome(&events).stop,
        StopReason::ContextOverflow {
            tokens: 9000,
            limit: 0,
            ..
        }
    ));
    assert_eq!(model.requests().len(), 1);
}

// 3.3b-A4 (D88, SM4) ----------------------------------------------------------------------------------------

#[tokio::test]
async fn a4_window_assumed_is_emitted_once_per_turn_even_with_two_steps() {
    let (_, b) = builder(
        MockChatModel::new("m")
            .reply(asks(vec![call("c1", "echo")]))
            .reply(said("done")),
    );
    let echo = FnTool::<()>::new(
        ToolSpec::new("echo", "d", serde_json::json!({"type": "object"})),
        |_: serde_json::Value, _cx| async { Ok(ToolOutput::text("e")) },
    );
    let agent = b.tool(echo).build().unwrap();
    let events = run_with(&agent, Vec::new(), "go").await;
    let assumed = warnings(&events)
        .into_iter()
        .filter(|w| matches!(w, Warning::WindowAssumed { .. }))
        .count();
    assert_eq!(assumed, 1);
}

#[test]
fn a4_require_known_window_is_a_build_error_that_names_the_fix() {
    let (_, b) = builder(MockChatModel::new("m"));
    let config = ContextConfig::default().with_require_known_window(true);
    let error = match b.context(StagedContext::new(config)).build() {
        Err(llm_discovery_agent_core::AgentError::Config(error)) => error,
        other => panic!("a config error expected, got {:?}", other.map(drop)),
    };
    assert_eq!(error.option, "window");
    assert!(error.reason.contains("'m'"), "{}", error.reason);
    assert!(
        error.reason.contains("SlotOptions::with_window"),
        "{}",
        error.reason
    );
    // a slot with a window is fine
    let model = Arc::new(MockChatModel::new("m"));
    let pool = pool_with(model, None, SlotOptions::default().with_window(8192));
    let config = ContextConfig::default().with_require_known_window(true);
    assert!(
        AgentBuilder::<()>::new(pool)
            .context(StagedContext::new(config))
            .build()
            .is_ok()
    );
}

// 3.3b-A5 (T6, UH2): the quick-start configuration ----------------------------------------------------------

#[tokio::test]
async fn a5_a_slot_with_a_window_runs_without_an_overflow_and_without_window_assumed() {
    let model = Arc::new(MockChatModel::new("m").reply(said("hello")));
    let pool = pool_with(
        Arc::clone(&model),
        None,
        SlotOptions::new().with_window(32_768),
    );
    let agent = AgentBuilder::new(pool)
        .system("You are a helpful assistant.")
        .build()
        .unwrap();
    let events = run_with(&agent, Vec::new(), "hi").await;
    assert!(outcome(&events).stop.is_completed());
    assert!(
        warnings(&events)
            .iter()
            .all(|w| !matches!(w, Warning::WindowAssumed { .. })),
        "{:?}",
        warnings(&events)
    );
    assert_eq!(model.requests().len(), 1);
}

// 3.3b-A10 (D41) ---------------------------------------------------------------------------------------------

fn replying_with_input_tokens(model: MockChatModel, reported: u64) -> MockChatModel {
    model.reply(
        ChatResponse::new(AiMessage::new("ok"), FinishReason::Stop)
            .with_usage(Usage::new(Some(reported), Some(1))),
    )
}

fn ollama_model(reported: u64) -> MockChatModel {
    let mut info = ModelInfo::new("m");
    info.provider = Some(ProviderId::OLLAMA);
    replying_with_input_tokens(MockChatModel::new("m").with_info(info), reported)
}

#[tokio::test]
async fn a10_an_ollama_reply_far_below_the_estimate_warns_prompt_truncated() {
    let (_, b) = builder(ollama_model(5));
    let agent = b.build().unwrap();
    let events = run_with(&agent, history(10), "go").await;
    let truncated = warnings(&events)
        .into_iter()
        .filter(|w| matches!(w, Warning::PromptTruncated { .. }))
        .count();
    assert_eq!(truncated, 1, "{:?}", warnings(&events));
}

#[tokio::test]
async fn a10_a_reply_equal_to_the_window_warns_and_a_server_that_is_not_ollama_is_not_guarded() {
    // the assumed window is 4096
    let (_, b) = builder(ollama_model(4096));
    let agent = b.build().unwrap();
    let events = run_with(&agent, history(10), "go").await;
    assert!(
        warnings(&events)
            .iter()
            .any(|w| matches!(w, Warning::PromptTruncated { .. }))
    );
    let (_, b) = builder(replying_with_input_tokens(MockChatModel::new("m"), 5));
    let agent = b.build().unwrap();
    let events = run_with(&agent, history(10), "go").await;
    assert!(
        warnings(&events)
            .iter()
            .all(|w| !matches!(w, Warning::PromptTruncated { .. }))
    );
}

// 3.3b-A11 (D42) ---------------------------------------------------------------------------------------------

struct Sections(Vec<PromptSection>);

impl PromptSource for Sections {
    fn sections<'a>(&'a self, _cx: &'a TurnContext<()>) -> BoxFuture<'a, Vec<PromptSection>> {
        Box::pin(std::future::ready(self.0.clone()))
    }
}

#[tokio::test]
async fn a11_sections_are_dropped_in_the_d42_order_and_critical_ones_stay() {
    let sections = vec![
        PromptSection::text("rules", SectionPriority::Critical, "CRITICAL-RULES"),
        PromptSection::text(
            "tips",
            SectionPriority::High,
            format!("HIGH-TIPS {}", "word ".repeat(300)),
        ),
        PromptSection::text(
            "extras",
            SectionPriority::Medium,
            format!("MEDIUM-EXTRAS {}", "word ".repeat(300)),
        ),
    ];
    let (model, b) = builder(MockChatModel::new("m").reply(said("ok")));
    let config = ContextConfig::default().with_window_override(1024);
    let agent = b
        .system("You are terse.")
        .prompt_source(Sections(sections))
        .context(StagedContext::new(config))
        .build()
        .unwrap();
    let events = run_with(&agent, Vec::new(), "hi").await;
    assert!(outcome(&events).stop.is_completed());
    let report = fitted(&events)
        .into_iter()
        .next()
        .expect("sections were dropped, so the fit reports it");
    // Medium goes first, then High; the Critical section is never dropped
    assert_eq!(report.sections_dropped, ["extras", "tips"]);
    let system = format!("{:?}", model.requests()[0].messages[0]);
    assert!(system.contains("CRITICAL-RULES") && system.contains("You are terse."));
    assert!(!system.contains("MEDIUM-EXTRAS") && !system.contains("HIGH-TIPS"));
}

// 3.3b-A13 (D90) ---------------------------------------------------------------------------------------------

struct Boom;

impl TokenCounter for Boom {
    fn count<'a>(&'a self, _request: &'a ChatRequest) -> BoxFuture<'a, TokenEstimate> {
        panic!("counter exploded");
    }
}

#[tokio::test]
async fn a13_a_panicking_counter_in_the_manager_gives_the_heuristic_count_and_the_turn_goes_on() {
    let (model, b) = builder(MockChatModel::new("m").reply(said("ok")));
    let manager = StagedContext::default().with_counter(Arc::new(Boom));
    let agent = b.context(manager).build().unwrap();
    let events = run_with(&agent, history(3), "go").await;
    assert!(
        outcome(&events).stop.is_completed(),
        "{:?}",
        outcome(&events).stop
    );
    assert_eq!(model.requests().len(), 1);
}

// 3.4 L-2: the server's count through `StagedContext::with_counter` ------------------------------------------

#[tokio::test]
async fn an_exact_counter_gives_the_report_the_servers_count() {
    use llm_discovery_agent_core::{ExactCounter, OriginLimits};

    let model = Arc::new(
        MockChatModel::new("m")
            .with_token_count(Some(1000))
            .reply(said("ok")),
    );
    let as_dyn: Arc<dyn ChatModel> = model.clone();
    let pool = ModelPool::from(as_dyn);
    let manager = StagedContext::new(ContextConfig::default().with_window_override(2048))
        .with_counter(Arc::new(ExactCounter::new(OriginLimits::new())));
    let agent = AgentBuilder::new(pool).context(manager).build().unwrap();
    let events = run_with(&agent, history(40), "and now?").await;
    assert!(
        outcome(&events).stop.is_completed(),
        "{:?}",
        outcome(&events).stop
    );
    let reports = fitted(&events);
    assert_eq!(reports.len(), 1);
    let report = reports[0];
    assert!(report.after.exact, "the server counted it");
    // the mock's 1000 is a plain count: padded by 1.05 with 4 tokens of overhead per message sent
    let sent = model.requests()[0].messages.len() as f64;
    let expected = ((1000.0 + 4.0 * sent) * 1.05).ceil() as u64;
    assert_eq!(report.after.tokens, expected);
    // the heuristic would have said something else for this view
    assert!(report.after.tokens > 1000);
    assert!(model.requests().len() == 1, "a count is not a chat request");
}

// D130 ----------------------------------------------------------------------------------------------------

/// A reply that reports far fewer input tokens than the agent estimates, so the fit calibrates low.
fn said_with_few_tokens(text: &str) -> ChatResponse {
    said(text).with_usage(Usage::new(Some(20), Some(2)))
}

#[tokio::test]
async fn d130_a_history_that_fits_the_calibrated_count_is_not_refused_by_the_recount() {
    const WARMUPS: usize = 12;
    let mut script = MockChatModel::new("m");
    for _ in 0..=WARMUPS {
        script = script.reply(said_with_few_tokens("ok"));
    }
    let (model, b) = builder(script);
    let config = ContextConfig::default().with_window_override(1536);
    let agent = b.context(StagedContext::new(config)).build().unwrap();
    // each warm-up turn teaches the manager that the estimate runs high
    for _ in 0..WARMUPS {
        let events = run_with(&agent, history(2), "warm up").await;
        assert!(outcome(&events).stop.is_completed());
    }
    // about 1.2 times the hard limit at the plain estimate, under it at the calibrated one
    let events = run_with(&agent, history(7), "and now?").await;
    assert!(
        outcome(&events).stop.is_completed(),
        "the re-count must count as the fit did: {:?}",
        outcome(&events).stop
    );
    assert_eq!(model.requests().len(), WARMUPS + 1, "the request was sent");
}

#[tokio::test]
async fn d130_a_history_over_the_limit_is_still_fitted_or_refused_after_calibrating() {
    let (_model, b) = builder(MockChatModel::new("m").reply(said("ok")));
    let config = ContextConfig::default().with_window_override(1536);
    let agent = b.context(StagedContext::new(config)).build().unwrap();
    // a new message that alone is far over the window, with no older turn to drop and truncation off
    let events = drain(agent.run(
        Vec::new(),
        TurnInput::text("word ".repeat(20_000)),
        RunContext::default(),
    ))
    .await;
    let stop = &outcome(&events).stop;
    assert!(
        !stop.is_completed() || fitted(&events).iter().any(|r| r.input_truncated),
        "{stop:?}"
    );
}
