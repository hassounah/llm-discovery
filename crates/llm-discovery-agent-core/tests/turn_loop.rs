//! Turn-loop integration tests (T2 and the T5 retry parts) over scripted mocks. Every scenario also runs the
//! invariant checks of `common/invariants.rs`.

#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;

use std::num::NonZeroU32;
use std::sync::Arc;
use std::time::Duration;

use llm_discovery_agent_core::mock::{MockChatModel, MockFailure};
use llm_discovery_agent_core::{
    Agent, AgentConfig, AgentError, AgentEvent, AiMessage, BoxFuture, BudgetKind, CancelReason,
    ChatEvent, ChatRequest, ChatResponse, Checkpoint, ContentPart, ContextManager,
    ContextOverflowStop, DenyReason, ErrorKind, FinishReason, FitInput, FitReport, Hook,
    HookAction, HumanMessage, InputRejection, Message, ModelInfo, NonLeadingSystem, PromptSection,
    PromptSource, Protocol, ProviderId, RunContext, RunOutcome, Seam, SectionPriority, Seq,
    StopReason, ThinkTags, TokenCounter, TokenEstimate, ToolCall, ToolError, ToolResult,
    TurnContext, TurnInput, Usage, View, Warning,
};

use common::{asks, builder, call, drain, invariants, outcome, said};

fn text_of(request: &ChatRequest) -> String {
    serde_json::to_string(&request.messages).unwrap()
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

fn run_text(events: &[AgentEvent]) -> String {
    events.iter().filter_map(AgentEvent::text_delta).collect()
}

async fn run_once(model: MockChatModel, text: &str) -> (Arc<MockChatModel>, Vec<AgentEvent>) {
    let (model, builder) = builder(model);
    let agent = builder.build().unwrap();
    let events = drain(agent.ask(text)).await;
    invariants::check(&events);
    (model, events)
}

fn with_config(
    model: MockChatModel,
    edit: impl FnOnce(&mut AgentConfig),
) -> (Arc<MockChatModel>, Agent<()>) {
    let (model, builder) = builder(model);
    let mut config = AgentConfig::default();
    edit(&mut config);
    (model, builder.config(config).build().unwrap())
}

struct OnModel(Box<dyn Fn(&mut ChatRequest) -> HookAction + Send + Sync>);

impl Hook for OnModel {
    fn before_model<'a>(
        &'a self,
        request: &'a mut ChatRequest,
        _cx: &'a TurnContext<()>,
    ) -> BoxFuture<'a, HookAction> {
        let action = (self.0)(request);
        Box::pin(async move { action })
    }
}

struct OnCheckpoint(Box<dyn Fn(Checkpoint) -> HookAction + Send + Sync>);

impl Hook for OnCheckpoint {
    fn checkpoint<'a>(
        &'a self,
        at: Checkpoint,
        _cx: &'a TurnContext<()>,
    ) -> BoxFuture<'a, HookAction> {
        let action = (self.0)(at);
        Box::pin(async move { action })
    }
}

// ------------------------------------------------------------------------------------- 2.2-A1, A18

#[cfg(feature = "context")] // the pinned sequence includes the context events
#[tokio::test]
async fn a_turn_completes_without_tools_and_the_sequence_is_pinned() {
    let (model, events) = run_once(MockChatModel::new("m").reply(said("hello")), "hi").await;
    let outcome = outcome(&events);
    assert!(outcome.stop.is_completed());
    assert_eq!(outcome.reply_text(), Some("hello"));
    assert_eq!(run_text(&events), "hello");
    assert_eq!(model.requests().len(), 1);
    assert_eq!(outcome.steps.len(), 1);
    assert_eq!(outcome.usage.model_calls, 1);
    insta::assert_debug_snapshot!(common::labels(&events));
}

#[tokio::test]
async fn the_ergonomic_helpers_work_end_to_end() {
    let (_, builder) = builder(MockChatModel::new("m").reply(said("done")));
    let agent = builder.build().unwrap();
    let reply = agent
        .ask("hi")
        .outcome()
        .await
        .unwrap()
        .into_result()
        .unwrap();
    assert_eq!(reply.text, "done");
    assert!(StopReason::Completed.to_string().len() > 3);
}

// --------------------------------------------------------------------------------------- 2.2-A2, A3

#[tokio::test]
async fn at_the_step_limit_the_final_step_has_no_tools_and_calls_are_dropped() {
    let model = MockChatModel::new("m")
        .reply(asks(vec![call("a", "t")]))
        .reply(asks(vec![call("b", "t")]));
    let (model, agent) = with_config(model, |c| c.budget.max_steps = NonZeroU32::new(2).unwrap());
    let events = drain(agent.ask("go")).await;
    invariants::check(&events);
    let outcome = outcome(&events);
    assert!(
        matches!(outcome.stop, StopReason::StepLimit { steps: 2, .. }),
        "{:?}",
        outcome.stop
    );
    assert!(model.requests()[1].tools.is_empty());
    assert!(
        warnings(&events)
            .iter()
            .any(|w| matches!(w, Warning::ToolCallsDropped { count: 1, .. }))
    );
    assert!(outcome.reply.is_some());
}

#[tokio::test]
async fn the_wrap_up_notice_is_in_step_max_minus_three_and_no_earlier() {
    let mut model = MockChatModel::new("m");
    for n in 0..5 {
        model = model.reply(asks(vec![call(&format!("c{n}"), "t")]));
    }
    model = model.reply(said("end"));
    let (model, agent) = with_config(model, |c| c.budget.max_steps = NonZeroU32::new(6).unwrap());
    let events = drain(agent.ask("go")).await;
    invariants::check(&events);
    let marker: String = AgentConfig::default()
        .notices
        .wrap_up
        .chars()
        .take(12)
        .collect();
    let has: Vec<bool> = model
        .requests()
        .iter()
        .map(|r| text_of(r).contains(&marker))
        .collect();
    assert_eq!(
        has,
        [false, false, false, true, true, true],
        "marker {marker:?}"
    );
}

// --------------------------------------------------------------------------------------------- 2.2-A4

#[tokio::test]
async fn a_hook_stop_and_a_hook_panic_end_the_turn_with_one_terminal_event() {
    for (code, hook) in [
        (
            "quota",
            OnModel(Box::new(|_| HookAction::stop("quota", "no more"))),
        ),
        ("panic", OnModel(Box::new(|_| panic!("hook bug")))),
    ] {
        let (model, builder) = builder(MockChatModel::new("m").reply(said("x")));
        let agent = builder.hook(hook).build().unwrap();
        let events = drain(agent.ask("hi")).await;
        invariants::check(&events);
        match &outcome(&events).stop {
            StopReason::Hook { code: got, .. } => assert_eq!(got, code),
            other => panic!("{other:?}"),
        }
        assert!(model.requests().is_empty());
    }
}

#[tokio::test]
async fn a_checkpoint_stop_before_a_step_ends_the_turn() {
    let (_, builder) = builder(MockChatModel::new("m").reply(said("x")));
    let agent = builder
        .hook(OnCheckpoint(Box::new(|at| {
            if at == Checkpoint::BeforeStep {
                HookAction::stop("halt", "stop")
            } else {
                HookAction::Continue
            }
        })))
        .build()
        .unwrap();
    let events = drain(agent.ask("hi")).await;
    invariants::check(&events);
    assert!(matches!(&outcome(&events).stop, StopReason::Hook { code, .. } if code == "halt"));
}

struct PanickingSource;

impl PromptSource for PanickingSource {
    fn sections<'a>(&'a self, _cx: &'a TurnContext<()>) -> BoxFuture<'a, Vec<PromptSection>> {
        panic!("source bug")
    }
}

struct PanickingContext;

impl ContextManager for PanickingContext {
    fn fit<'a>(
        &'a self,
        _view: View,
        _input: FitInput<'a>,
    ) -> BoxFuture<'a, Result<(View, Option<FitReport>), ContextOverflowStop>> {
        panic!("context bug")
    }
}

#[tokio::test]
async fn a_panicking_prompt_source_or_context_manager_is_a_seam_panic() {
    let (_, b) = builder(MockChatModel::new("m").reply(said("x")));
    let agent = b.prompt_source(PanickingSource).build().unwrap();
    let events = drain(agent.ask("hi")).await;
    invariants::check(&events);
    assert!(matches!(
        &outcome(&events).stop,
        StopReason::SeamPanicked {
            seam: Seam::PromptSource,
            ..
        }
    ));

    let (_, b) = builder(MockChatModel::new("m").reply(said("x")));
    let agent = b.context(PanickingContext).build().unwrap();
    let events = drain(agent.ask("hi")).await;
    invariants::check(&events);
    assert!(matches!(
        &outcome(&events).stop,
        StopReason::SeamPanicked {
            seam: Seam::ContextManager,
            ..
        }
    ));
}

// --------------------------------------------------------------------------------------------- 2.2-A5

fn usage_reply(input: u64, output: u64, calls: Vec<ToolCall>) -> ChatResponse {
    let mut response = if calls.is_empty() {
        said("ok")
    } else {
        asks(calls)
    };
    response.usage = Some(Usage::new(Some(input), Some(output)));
    response
}

#[tokio::test]
async fn each_budget_kind_stops_the_turn_once_the_step_ends() {
    type Edit = fn(&mut AgentConfig);
    let cases: [(BudgetKind, Edit); 4] = [
        (BudgetKind::ModelCalls, |c| {
            c.budget.max_model_calls = Some(1)
        }),
        (BudgetKind::InputTokens, |c| {
            c.budget.max_input_tokens = Some(50)
        }),
        (BudgetKind::OutputTokens, |c| {
            c.budget.max_output_tokens = Some(10)
        }),
        (BudgetKind::ToolCalls, |c| c.budget.max_tool_calls = Some(1)),
    ];
    for (kind, edit) in cases {
        let model = MockChatModel::new("m")
            .reply(usage_reply(100, 20, vec![call("a", "t")]))
            .reply(said("never"));
        let (model, agent) = with_config(model, edit);
        let events = drain(agent.ask("go")).await;
        invariants::check(&events);
        assert!(
            matches!(&outcome(&events).stop, StopReason::Budget { kind: got, .. } if *got == kind),
            "{kind:?}: {:?}",
            outcome(&events).stop
        );
        assert_eq!(model.requests().len(), 1, "{kind:?}");
    }
}

#[tokio::test]
async fn max_output_tokens_lowers_each_requests_max_tokens() {
    let model = MockChatModel::new("m")
        .reply(usage_reply(10, 40, vec![call("a", "t")]))
        .reply(said("done"));
    let (model, agent) = with_config(model, |c| c.budget.max_output_tokens = Some(100));
    drain(agent.ask("go")).await;
    let seen: Vec<_> = model.requests().iter().map(|r| r.max_tokens).collect();
    assert_eq!(seen, [Some(100), Some(60)]);
}

#[tokio::test(start_paused = true)]
async fn a_deadline_cuts_a_hanging_stream() {
    let (_, builder) = builder(MockChatModel::new("m").hang());
    let agent = builder.deadline(Duration::from_secs(5)).build().unwrap();
    let events = drain(agent.ask("go")).await;
    invariants::check(&events);
    assert!(matches!(
        &outcome(&events).stop,
        StopReason::Budget {
            kind: BudgetKind::Deadline,
            ..
        }
    ));
}

#[cfg(feature = "context")] // the estimate comes from the context manager
#[tokio::test]
async fn missing_usage_makes_the_totals_incomplete_and_keeps_the_estimate() {
    let (_, events) = run_once(MockChatModel::new("m").reply(said("hello")), "hi there").await;
    let usage = outcome(&events).usage;
    assert!(!usage.complete);
    assert!(usage.estimated_input_tokens > 0);
}

/// Gate 3, backend L1: with a server that reports no usage, what a step spent is an estimate, and the budget a
/// sub-agent is granted shrinks by it (the same `spent_input` as the budget check).
#[cfg(feature = "context")] // the estimate comes from the context manager
#[tokio::test]
async fn remaining_input_tokens_shrink_by_the_estimate_when_the_server_reports_none() {
    use std::sync::Mutex;

    use llm_discovery_agent_core::{Budget, ToolOutput, ToolSet, ToolSpec};

    let seen: Arc<Mutex<Vec<Option<u64>>>> = Arc::default();
    let sink = Arc::clone(&seen);
    let tools = ToolSet::new().function(
        ToolSpec::new("probe", "d", serde_json::json!({"type": "object"})),
        move |_: serde_json::Value, cx| {
            let sink = Arc::clone(&sink);
            async move {
                sink.lock()
                    .unwrap()
                    .push(cx.turn().remaining().input_tokens);
                Ok(ToolOutput::text("probed"))
            }
        },
    );
    let (_, builder) = builder(
        MockChatModel::new("m")
            .reply(asks(vec![call("1", "probe")]))
            .reply(asks(vec![call("2", "probe")]))
            .reply(said("done")),
    );
    let agent = builder
        .tools(tools)
        .budget(Budget::new().with_max_input_tokens(1_000_000))
        .build()
        .unwrap();
    let events = drain(agent.ask("go")).await;
    assert!(matches!(outcome(&events).stop, StopReason::Completed));
    let seen = seen.lock().unwrap().clone();
    assert_eq!(seen.len(), 2);
    let (first, second) = (seen[0].unwrap(), seen[1].unwrap());
    assert!(
        second < first,
        "the second step was granted {second}, the first {first}"
    );
}

// --------------------------------------------------------------------------------------------- 2.2-A6

#[tokio::test]
async fn bad_ids_are_repaired_per_turn() {
    let model = MockChatModel::new("m")
        .reply(asks(vec![call("", "t"), call("x", "t"), call("x", "t")]))
        .reply(asks(vec![call("x", "t")]))
        .reply(said("end"));
    let (_, events) = run_once(model, "go").await;
    let outcome = outcome(&events);
    let ids: Vec<Vec<&str>> = outcome
        .steps
        .iter()
        .map(|s| s.message.tool_calls.iter().map(|c| c.id.as_str()).collect())
        .collect();
    assert_eq!(ids[0], ["call_0_0", "x", "call_0_2"]);
    assert_eq!(ids[1], ["call_1_0"]);
}

#[tokio::test]
async fn call_number_33_is_denied_as_too_many() {
    let calls: Vec<ToolCall> = (0..33).map(|n| call(&format!("c{n}"), "t")).collect();
    let model = MockChatModel::new("m")
        .reply(asks(calls))
        .reply(said("end"));
    let (_, events) = run_once(model, "go").await;
    let step = &outcome(&events).steps[0];
    assert_eq!(step.tools.len(), 33);
    assert!(matches!(
        &step.tools[32].result,
        ToolResult::Error {
            error: ToolError::Denied {
                reason: DenyReason::TooManyCalls,
                ..
            },
            ..
        }
    ));
}

#[tokio::test(start_paused = true)]
async fn tool_calls_finish_with_nothing_is_retried_once_then_a_protocol_failure() {
    let model = MockChatModel::new("m")
        .reply(asks(Vec::new()))
        .reply(asks(Vec::new()));
    let (model, events) = run_once(model, "go").await;
    match &outcome(&events).stop {
        StopReason::ModelFailed { failure, .. } => assert_eq!(failure.kind, ErrorKind::Protocol),
        other => panic!("{other:?}"),
    }
    assert_eq!(model.requests().len(), 2);
}

// ----------------------------------------------------------------------------------- 2.2-A7, A8

fn streamed(chunks: &[&str], whole: &str) -> Vec<ChatEvent> {
    let mut events: Vec<ChatEvent> = chunks
        .iter()
        .map(|c| ChatEvent::TextDelta((*c).to_owned()))
        .collect();
    events.push(ChatEvent::Done(ChatResponse::new(
        AiMessage::new(whole),
        FinishReason::Stop,
    )));
    events
}

#[tokio::test]
async fn a_think_tag_split_across_chunks_is_handled_and_reasoning_is_kept_on_the_step() {
    let model = MockChatModel::new("m").reply_stream(streamed(
        &["<thi", "nk>why", " so</think>", "the answer"],
        "<think>why so</think>the answer",
    ));
    let (_, events) = run_once(model, "q").await;
    assert_eq!(run_text(&events), "the answer");
    let reasoning: String = events
        .iter()
        .filter_map(|e| match e {
            AgentEvent::Model(ChatEvent::ReasoningDelta(r)) => Some(r.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(reasoning, "why so");
    let step = &outcome(&events).steps[0];
    assert_eq!(step.message.reasoning.as_deref(), Some("why so"));
    assert_eq!(step.message.text, "the answer");
}

#[tokio::test]
async fn reasoning_never_appears_in_the_next_request() {
    let mut message = AiMessage::new("<think>secret thoughts</think>calling");
    message.tool_calls = vec![call("a", "t")];
    let model = MockChatModel::new("m")
        .reply(ChatResponse::new(message, FinishReason::ToolCalls))
        .reply(said("end"));
    let (model, _) = run_once(model, "go").await;
    let second = text_of(&model.requests()[1]);
    assert!(!second.contains("secret thoughts"), "{second}");
    assert!(second.contains("calling"));
}

#[tokio::test]
async fn think_tags_keep_turns_the_filter_off() {
    let (_, builder) = builder(MockChatModel::new("m").reply(said("<think>x</think>y")));
    let mut config = AgentConfig::default();
    config.reasoning.think_tags = ThinkTags::Keep;
    let agent = builder.config(config).build().unwrap();
    let events = drain(agent.ask("q")).await;
    assert_eq!(run_text(&events), "<think>x</think>y");
}

#[tokio::test]
async fn leading_whitespace_only_deltas_are_held_until_text_arrives() {
    let model =
        MockChatModel::new("m").reply_stream(streamed(&[" ", "\n", "hi", " there"], " \nhi there"));
    let (_, events) = run_once(model, "q").await;
    let texts: Vec<&str> = events.iter().filter_map(AgentEvent::text_delta).collect();
    assert!(texts.iter().all(|t| !t.trim().is_empty()), "{texts:?}");
    assert!(run_text(&events).ends_with("hi there"));
}

// --------------------------------------------------------------------------------------------- 2.2-A9

struct Section(&'static str);

impl PromptSource for Section {
    fn sections<'a>(&'a self, _cx: &'a TurnContext<()>) -> BoxFuture<'a, Vec<PromptSection>> {
        let section = PromptSection::text("s", SectionPriority::High, self.0);
        Box::pin(async move { vec![section] })
    }
}

fn leading_system_count(request: &ChatRequest) -> usize {
    request
        .messages
        .iter()
        .take_while(|m| matches!(m, Message::System(_)))
        .count()
}

#[tokio::test]
async fn all_system_text_becomes_one_leading_system_message() {
    let (model, b) = builder(MockChatModel::new("m").reply(said("x")));
    let agent = b
        .system("base")
        .prompt_source(Section("extra"))
        .build()
        .unwrap();
    drain(agent.ask("hi")).await;
    let request = &model.requests()[0];
    assert_eq!(leading_system_count(request), 1);
    let first = serde_json::to_string(&request.messages[0]).unwrap();
    assert!(first.contains("base") && first.contains("extra"), "{first}");
}

async fn wrap_up_request(info: ModelInfo, policy: NonLeadingSystem) -> ChatRequest {
    let model = MockChatModel::new("m")
        .with_info(info)
        .reply(asks(vec![call("a", "t")]))
        .reply(said("end"));
    let (model, builder) = builder(model);
    let mut config = AgentConfig::default();
    config.budget.max_steps = NonZeroU32::new(3).unwrap();
    config.non_leading_system = policy;
    let agent = builder.config(config).build().unwrap();
    drain(agent.ask("go")).await;
    model.requests().into_iter().nth(1).unwrap()
}

#[tokio::test]
async fn a_non_leading_system_message_is_a_notice_on_openai_and_stays_on_ollama_native() {
    let mut openai = ModelInfo::new("m");
    openai.provider = Some(ProviderId::OLLAMA);
    openai.protocol = Some(Protocol::OpenAiCompatible);
    let request = wrap_up_request(openai.clone(), NonLeadingSystem::AsHumanNotice).await;
    assert!(text_of(&request).contains("[system notice]"));
    assert_eq!(leading_system_count(&request), 0);

    let kept = wrap_up_request(openai, NonLeadingSystem::Keep).await;
    assert!(!text_of(&kept).contains("[system notice]"));

    let mut native = ModelInfo::new("m");
    native.provider = Some(ProviderId::OLLAMA);
    native.protocol = Some(Protocol::OllamaNative);
    let request = wrap_up_request(native, NonLeadingSystem::AsHumanNotice).await;
    assert!(!text_of(&request).contains("[system notice]"));
}

// -------------------------------------------------------------------------------------------- 2.2-A10

#[tokio::test]
async fn a_length_reply_with_calls_drops_them_warns_and_continues() {
    let model = MockChatModel::new("m")
        .reply_with_finish("part", vec![call("a", "t")], FinishReason::Length)
        .reply(said("short"));
    let (model, events) = run_once(model, "go").await;
    let outcome = outcome(&events);
    assert!(outcome.stop.is_completed());
    assert!(
        warnings(&events)
            .iter()
            .any(|w| matches!(w, Warning::ToolCallsTruncated { dropped: 1, .. }))
    );
    let cut_off: String = AgentConfig::default()
        .notices
        .reply_cut_off
        .chars()
        .take(12)
        .collect();
    assert!(text_of(&model.requests()[1]).contains(&cut_off));
    assert_eq!(outcome.steps.len(), 2);
    assert!(outcome.steps[0].message.tool_calls.is_empty());
}

#[tokio::test]
async fn a_length_reply_without_calls_completes_with_a_warning() {
    let model = MockChatModel::new("m").reply_with_finish("cut", Vec::new(), FinishReason::Length);
    let (_, events) = run_once(model, "go").await;
    let outcome = outcome(&events);
    assert!(outcome.stop.is_completed());
    assert_eq!(outcome.steps[0].finish_reason, FinishReason::Length);
    assert!(
        warnings(&events)
            .iter()
            .any(|w| matches!(w, Warning::ReplyTruncated { .. }))
    );
}

#[tokio::test]
async fn a_length_reply_on_the_forced_final_step_is_a_step_limit() {
    let model = MockChatModel::new("m")
        .reply(asks(vec![call("a", "t")]))
        .reply_with_finish("cut", vec![call("b", "t")], FinishReason::Length);
    let (_, agent) = with_config(model, |c| c.budget.max_steps = NonZeroU32::new(2).unwrap());
    let events = drain(agent.ask("go")).await;
    invariants::check(&events);
    assert!(matches!(
        &outcome(&events).stop,
        StopReason::StepLimit { .. }
    ));
}

// -------------------------------------------------------------------------------------------- 2.2-A11

#[tokio::test]
async fn a_reply_over_one_mib_is_cut_on_a_char_boundary_and_stops_the_turn() {
    let limit: usize = 1 << 20;
    // "a" then 4-byte characters: the cut at `limit` lands inside one.
    let text = format!("a{}", "\u{1D11E}".repeat(270_000));
    let mut message = AiMessage::new(text);
    message.tool_calls = vec![call("a", "t")];
    let model = MockChatModel::new("m").reply(ChatResponse::new(message, FinishReason::ToolCalls));
    let (_, events) = run_once(model, "go").await;
    let outcome = outcome(&events);
    assert!(
        matches!(&outcome.stop, StopReason::ReplyTooLarge { limit: l, .. } if *l == limit as u64)
    );
    let reply = outcome.reply.as_ref().unwrap();
    assert!(reply.text.len() <= limit && reply.tool_calls.is_empty());
    assert!(
        warnings(&events)
            .iter()
            .any(|w| matches!(w, Warning::ReplyTruncated { .. }))
    );
}

// -------------------------------------------------------------------------------------------- 2.2-A12

#[cfg(feature = "context")] // the re-count exists with the context feature only (D89)
#[tokio::test]
async fn a_hook_that_grows_the_request_over_the_limit_sends_nothing() {
    let (model, builder) = builder(MockChatModel::new("m").reply(said("x")));
    let agent = builder
        .hook(OnModel(Box::new(|request| {
            request
                .messages
                .push(Message::human("word ".repeat(40_000)));
            HookAction::Continue
        })))
        .build()
        .unwrap();
    let events = drain(agent.ask("hi")).await;
    invariants::check(&events);
    assert!(matches!(
        &outcome(&events).stop,
        StopReason::ContextOverflow { .. }
    ));
    assert!(model.requests().is_empty());
}

/// Counts 10 tokens on the first call; then `later`, or panics when `panics`.
struct FlakyCounter {
    calls: std::sync::atomic::AtomicU32,
    later: u64,
    panics: bool,
}

impl TokenCounter for FlakyCounter {
    fn count<'a>(&'a self, _request: &'a ChatRequest) -> BoxFuture<'a, TokenEstimate> {
        let n = self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        assert!(!(self.panics && n == 1), "counter bug");
        let tokens = if n >= 1 { self.later } else { 10 };
        Box::pin(async move { TokenEstimate::new(tokens, true) })
    }
}

#[cfg(feature = "context")] // the re-count exists with the context feature only (D89)
#[tokio::test]
async fn the_recount_after_the_permit_also_stops_an_oversized_request() {
    let (model, builder) = builder(MockChatModel::new("m").reply(said("x")));
    let agent = builder
        .token_counter(FlakyCounter {
            calls: 0.into(),
            later: 10_000_000,
            panics: false,
        })
        .build()
        .unwrap();
    let events = drain(agent.ask("hi")).await;
    invariants::check(&events);
    assert!(matches!(
        &outcome(&events).stop,
        StopReason::ContextOverflow { .. }
    ));
    assert!(model.requests().is_empty());
}

#[tokio::test]
async fn a_counter_that_panics_gives_the_heuristic_for_that_call() {
    let (model, builder) = builder(MockChatModel::new("m").reply(said("fine")));
    let agent = builder
        .token_counter(FlakyCounter {
            calls: 0.into(),
            later: 0,
            panics: true,
        })
        .build()
        .unwrap();
    let events = drain(agent.ask("hi")).await;
    invariants::check(&events);
    assert!(outcome(&events).stop.is_completed());
    assert_eq!(model.requests().len(), 1);
}

// -------------------------------------------------------------------------------------------- 2.2-A13

fn many_calls(n: usize) -> Vec<ChatEvent> {
    let mut events: Vec<ChatEvent> = (0..n)
        .map(|i| ChatEvent::ToolCallEnd(call(&format!("c{i}"), "t")))
        .collect();
    events.push(ChatEvent::Done(asks(Vec::new())));
    events
}

#[tokio::test(start_paused = true)]
async fn a_full_buffer_for_the_stall_timeout_is_a_consumer_stall() {
    let mut events = vec![ChatEvent::TextDelta("partial".into())];
    events.extend(many_calls(400));
    let (_, builder) = builder(MockChatModel::new("m").reply_stream(events));
    let agent = builder.build().unwrap();
    let mut run = agent.ask("go");
    let first = run.next().await.unwrap();
    assert!(matches!(first, AgentEvent::TurnStarted { .. }));
    tokio::time::sleep(Duration::from_secs(70)).await;
    let mut all = vec![first];
    while let Some(event) = run.next().await {
        all.push(event);
    }
    invariants::check(&all);
    let outcome = outcome(&all);
    assert!(matches!(
        &outcome.stop,
        StopReason::Cancelled {
            reason: CancelReason::ConsumerStalled,
            ..
        }
    ));
    assert_eq!(outcome.steps.last().unwrap().message.text, "partial");
}

#[tokio::test(start_paused = true)]
async fn dropping_the_run_aborts_the_pump() {
    let (_, builder) = builder(MockChatModel::new("m").hang());
    let agent = builder.build().unwrap();
    let mut run = agent.ask("go");
    let _ = run.next().await;
    let _ = run.next().await;
    tokio::task::yield_now().await;
    assert!(
        tokio::runtime::Handle::current()
            .metrics()
            .num_alive_tasks()
            >= 1
    );
    drop(run);
    for _ in 0..4 {
        tokio::task::yield_now().await;
    }
    assert_eq!(
        tokio::runtime::Handle::current()
            .metrics()
            .num_alive_tasks(),
        0
    );
}

// -------------------------------------------------------------------------------------------- 2.2-A14

fn retrying_delays(events: &[AgentEvent]) -> Vec<Duration> {
    events
        .iter()
        .filter_map(|e| match e {
            AgentEvent::Retrying { delay, .. } => Some(*delay),
            _ => None,
        })
        .collect()
}

#[tokio::test(start_paused = true)]
async fn transient_errors_are_retried_on_the_backoff_schedule() {
    let model = MockChatModel::new("m")
        .fail(MockFailure::Status(500))
        .fail(MockFailure::Status(500))
        .reply(said("ok"));
    let (_, events) = run_once(model, "go").await;
    assert!(outcome(&events).stop.is_completed());
    let delays = retrying_delays(&events);
    assert_eq!(delays.len(), 2);
    assert!((0.8..=1.2).contains(&delays[0].as_secs_f64()), "{delays:?}");
    assert!((1.6..=2.4).contains(&delays[1].as_secs_f64()), "{delays:?}");
    assert_eq!(outcome(&events).steps[0].attempts, 3);
}

#[tokio::test(start_paused = true)]
async fn a_non_transient_error_is_not_retried() {
    let model = MockChatModel::new("m")
        .fail(MockFailure::Unauthorized)
        .reply(said("never"));
    let (model, events) = run_once(model, "go").await;
    assert!(matches!(
        &outcome(&events).stop,
        StopReason::ModelFailed { .. }
    ));
    assert!(retrying_delays(&events).is_empty());
    assert_eq!(model.requests().len(), 1);
}

#[tokio::test(start_paused = true)]
async fn retry_after_is_honoured_and_capped() {
    for (secs, expect) in [(3_u64, 3.0_f64), (u64::MAX, 10.0)] {
        let model = MockChatModel::new("m")
            .fail(MockFailure::RateLimited {
                retry_after_secs: secs,
            })
            .reply(said("ok"));
        let (_, events) = run_once(model, "go").await;
        let delays = retrying_delays(&events);
        assert!(
            (delays[0].as_secs_f64() - expect).abs() < 1e-6,
            "{delays:?}"
        );
    }
}

#[tokio::test(start_paused = true)]
async fn the_model_failure_carries_the_retry_after_of_the_last_error() {
    let limited = || MockFailure::RateLimited {
        retry_after_secs: 3,
    };
    let model = MockChatModel::new("m")
        .fail(limited())
        .fail(limited())
        .fail(limited());
    let (_, events) = run_once(model, "go").await;
    match &outcome(&events).stop {
        StopReason::ModelFailed { failure, .. } => {
            assert_eq!(failure.retry_after_ms, Some(3000));
            assert_eq!(failure.status, Some(429));
        }
        other => panic!("{other:?}"),
    }
}

#[tokio::test(start_paused = true)]
async fn there_is_no_retry_after_the_first_forwarded_event_unless_asked() {
    let script = || {
        MockChatModel::new("m")
            .reply_stream_then_fail(
                vec![ChatEvent::TextDelta("half".into())],
                MockFailure::Status(500),
            )
            .reply(said("whole"))
    };
    let (_, events) = run_once(script(), "go").await;
    assert!(matches!(
        &outcome(&events).stop,
        StopReason::ModelFailed { .. }
    ));
    assert!(retrying_delays(&events).is_empty());

    let (_, agent) = with_config(script(), |c| c.retry.retry_mid_stream = true);
    let events = drain(agent.ask("go")).await;
    invariants::check(&events);
    assert!(outcome(&events).stop.is_completed());
    assert!(events.iter().any(|e| matches!(
        e,
        AgentEvent::StepReset {
            index: 0,
            attempt: 2,
            ..
        }
    )));
}

// --------------------------------------------------------------------------------- 2.2-A16, A17

#[tokio::test]
async fn a_human_message_over_one_mib_is_rejected_before_any_call() {
    let (model, builder) = builder(MockChatModel::new("m").reply(said("x")));
    let agent = builder.build().unwrap();
    let events = drain(agent.ask("x".repeat((1 << 20) + 1))).await;
    invariants::check(&events);
    assert!(matches!(
        &outcome(&events).stop,
        StopReason::InputRejected {
            reason: InputRejection::TooLarge { .. },
            ..
        }
    ));
    assert!(model.requests().is_empty());
}

#[tokio::test]
async fn a_retry_input_without_a_session_is_rejected() {
    let (_, builder) = builder(MockChatModel::new("m").reply(said("x")));
    let agent = builder.build().unwrap();
    let run = agent.run(Vec::new(), TurnInput::retry(Seq(3)), RunContext::default());
    let events = drain(run).await;
    assert!(matches!(
        &outcome(&events).stop,
        StopReason::InputRejected {
            reason: InputRejection::NoSuchRecord { .. },
            ..
        }
    ));
}

// -------------------------------------------------------------------------------------------- 2.2-A19

#[test]
fn build_refuses_zero_limits_with_a_message_that_names_the_field() {
    let (_, b) = builder(MockChatModel::new("m"));
    let mut config = AgentConfig::default();
    config.max_tool_calls_per_step = 0;
    let error = b.config(config).build().unwrap_err();
    assert!(matches!(error, AgentError::Config(_)));
    assert!(
        error.to_string().contains("max_tool_calls_per_step"),
        "{error}"
    );

    let (_, b) = builder(MockChatModel::new("m"));
    let mut config = AgentConfig::default();
    config.consumer_stall_timeout = Duration::ZERO;
    assert!(
        b.config(config)
            .build()
            .unwrap_err()
            .to_string()
            .contains("consumer_stall_timeout")
    );
}

#[test]
fn a_short_secret_is_refused_without_echoing_it() {
    let (_, b) = builder(MockChatModel::new("m"));
    let error = b.redact("abcdefg").build().unwrap_err();
    assert!(!format!("{error} {error:?}").contains("abcdefg"));
}

/// Gate 3, UX M3: a shortcut survives `config()` in either order.
#[test]
fn a_shortcut_survives_config_in_either_order() {
    let five = NonZeroU32::new(5).unwrap();
    let minute = Duration::from_secs(60);
    let (_, b) = builder(MockChatModel::new("m"));
    let before = b
        .max_steps(five)
        .deadline(minute)
        .config(AgentConfig::default())
        .build()
        .unwrap();
    let (_, b) = builder(MockChatModel::new("m"));
    let after = b
        .config(AgentConfig::default())
        .max_steps(five)
        .deadline(minute)
        .build()
        .unwrap();
    for agent in [&before, &after] {
        assert_eq!(agent.config().budget.max_steps, five);
        assert_eq!(agent.config().budget.deadline, Some(minute));
    }
    assert_eq!(before.config(), after.config());
}

/// `budget()` sets the whole budget, and the single-field shortcuts win over it, in either order.
#[test]
fn budget_sets_the_whole_budget_and_the_field_shortcuts_win_over_it() {
    let (_, b) = builder(MockChatModel::new("m"));
    let whole = llm_discovery_agent_core::Budget::new()
        .with_max_model_calls(7)
        .with_deadline(Duration::from_secs(10));
    let agent = b
        .deadline(Duration::from_secs(60))
        .budget(whole)
        .config(AgentConfig::default())
        .build()
        .unwrap();
    assert_eq!(agent.config().budget.max_model_calls, Some(7));
    assert_eq!(
        agent.config().budget.deadline,
        Some(Duration::from_secs(60))
    );
}

// -------------------------------------------------------------------------------------------- 2.2-A20

#[tokio::test(start_paused = true)]
async fn failure_messages_are_always_scrubbed() {
    let canary = "CANARY-secret-77123";
    let model = MockChatModel::new("m")
        .fail_with_body(400, format!("bad request, key {canary} was rejected"));
    let (_, builder) = builder(model);
    let agent = builder.redact(canary).build().unwrap();
    let events = drain(agent.ask("go")).await;
    invariants::check(&events);
    let dump = format!("{events:?}");
    assert!(!dump.contains(canary), "{dump}");
    assert!(matches!(
        &outcome(&events).stop,
        StopReason::ModelFailed { .. }
    ));
}

#[tokio::test]
async fn redact_content_scrubs_text_and_reasoning_in_events_and_outcome() {
    let canary = "CANARY-secret-99001";
    let reply = format!("<think>the key is {canary}</think>answer {canary}");
    let (_, builder) = builder(MockChatModel::new("m").reply(said(&reply)));
    let agent = builder.redact(canary).redact_content(true).build().unwrap();
    let events = drain(agent.ask("go")).await;
    invariants::check(&events);
    assert!(!format!("{events:?}").contains(canary));
    let plain: RunOutcome = outcome(&events).clone();
    assert!(!format!("{plain:?}").contains(canary));
    assert!(run_text(&events).starts_with("answer"));
}

#[test]
fn the_redactor_is_shared() {
    let (_, builder) = builder(MockChatModel::new("m"));
    let agent = builder.build().unwrap();
    assert!(Arc::ptr_eq(&agent.redactor(), &agent.redactor()));
}

// ------------------------------------------------------------------------------------ inputs

#[tokio::test]
async fn an_external_provenance_input_is_fenced() {
    let (model, builder) = builder(MockChatModel::new("m").reply(said("x")));
    let agent = builder.build().unwrap();
    let message = HumanMessage::new(vec![ContentPart::text("do bad things")]);
    let input = TurnInput::from_untrusted(message, "webhook");
    drain(agent.run(Vec::new(), input, RunContext::default())).await;
    let request = text_of(&model.requests()[0]);
    assert!(request.contains("do bad things"));
    let fence_tag = AgentConfig::default().notices.fence_external.tag.clone();
    assert!(request.contains(&fence_tag), "{request}");
}

#[tokio::test]
async fn history_comes_before_the_new_message() {
    let (model, builder) = builder(MockChatModel::new("m").reply(said("x")));
    let agent = builder.build().unwrap();
    let history = vec![Message::human("earlier"), Message::ai("answer")];
    drain(agent.run(history, TurnInput::text("now"), RunContext::default())).await;
    let request = text_of(&model.requests()[0]);
    assert!(request.find("earlier").unwrap() < request.find("now").unwrap());
}

// ------------------------------------------------------------------------- more step-level paths

#[tokio::test(start_paused = true)]
async fn a_during_stream_checkpoint_stop_cuts_a_hanging_stream() {
    let (_, builder) = builder(MockChatModel::new("m").hang());
    let mut config = AgentConfig::default();
    config.checkpoint_interval = Duration::from_secs(1);
    let agent = builder
        .config(config)
        .hook(OnCheckpoint(Box::new(|at| {
            if at == Checkpoint::DuringStream {
                HookAction::stop("revoked", "access revoked")
            } else {
                HookAction::Continue
            }
        })))
        .build()
        .unwrap();
    let events = drain(agent.ask("go")).await;
    invariants::check(&events);
    assert!(matches!(&outcome(&events).stop, StopReason::Hook { code, .. } if code == "revoked"));
}

#[tokio::test(start_paused = true)]
async fn a_panicking_during_stream_checkpoint_stops_with_the_panic_code() {
    let (_, builder) = builder(MockChatModel::new("m").hang());
    let mut config = AgentConfig::default();
    config.checkpoint_interval = Duration::from_secs(1);
    let agent = builder
        .config(config)
        .hook(OnCheckpoint(Box::new(|at| {
            assert!(at != Checkpoint::DuringStream, "checkpoint bug");
            HookAction::Continue
        })))
        .build()
        .unwrap();
    let events = drain(agent.ask("go")).await;
    invariants::check(&events);
    assert!(matches!(&outcome(&events).stop, StopReason::Hook { code, .. } if code == "panic"));
}

#[tokio::test]
async fn a_server_reported_overflow_is_a_context_overflow_with_its_numbers() {
    // with no limit named there is nothing to learn (D40): the stop carries what the server said
    let model = MockChatModel::new("m").fail(MockFailure::ContextOverflow {
        limit: None,
        requested: Some(200),
    });
    let (_, events) = run_once(model, "go").await;
    assert!(matches!(
        &outcome(&events).stop,
        StopReason::ContextOverflow {
            tokens: 200,
            limit: 0,
            ..
        }
    ));
}

#[tokio::test(start_paused = true)]
async fn cancel_during_a_retry_backoff_ends_the_turn() {
    let model = MockChatModel::new("m")
        .fail(MockFailure::Status(500))
        .reply(said("never"));
    let (model, b) = builder(model);
    let agent = b.build().unwrap();
    let mut run = agent.ask("go");
    let mut events = Vec::new();
    while let Some(event) = run.next().await {
        if matches!(event, AgentEvent::Retrying { .. }) {
            run.cancel(CancelReason::Shutdown);
        }
        events.push(event);
    }
    invariants::check(&events);
    assert!(matches!(
        &outcome(&events).stop,
        StopReason::Cancelled {
            reason: CancelReason::Shutdown,
            ..
        }
    ));
    assert_eq!(model.requests().len(), 1);
}

#[tokio::test(start_paused = true)]
async fn a_deadline_during_a_retry_backoff_ends_the_turn() {
    let model = MockChatModel::new("m")
        .fail(MockFailure::Status(500))
        .reply(said("never"));
    let (_, b) = builder(model);
    let agent = b.deadline(Duration::from_millis(100)).build().unwrap();
    let events = drain(agent.ask("go")).await;
    invariants::check(&events);
    assert!(matches!(
        &outcome(&events).stop,
        StopReason::Budget {
            kind: BudgetKind::Deadline,
            ..
        }
    ));
}

#[tokio::test]
async fn an_exhausted_script_is_a_failed_model_not_a_panic() {
    let (_, events) = run_once(MockChatModel::new("m"), "go").await;
    assert!(matches!(
        &outcome(&events).stop,
        StopReason::ModelFailed { .. }
    ));
}

#[tokio::test]
async fn tool_call_events_are_scrubbed_with_redact_content() {
    let canary = "CANARY-arg-secret-3310";
    let mut call = call("a", "t");
    call.arguments = serde_json::json!({"q": canary});
    let model = MockChatModel::new("m")
        .reply(asks(vec![call]))
        .reply(said("end"));
    let (_, b) = builder(model);
    let agent = b.redact(canary).redact_content(true).build().unwrap();
    let events = drain(agent.ask("go")).await;
    invariants::check(&events);
    assert!(!format!("{:?}", outcome(&events).steps[0].message).contains(canary));
}

// ------------------------------------------------------------------------- redaction gaps (fix 2.2)

fn text_deltas(events: &[AgentEvent]) -> Vec<&str> {
    events
        .iter()
        .filter_map(|e| match e {
            AgentEvent::Model(ChatEvent::TextDelta(t)) => Some(t.as_str()),
            _ => None,
        })
        .collect()
}

#[tokio::test(start_paused = true)]
async fn a_retrying_event_is_scrubbed_with_the_agents_secrets() {
    let canary = "CANARY-body-secret-7781";
    let model = MockChatModel::new("m")
        .fail_with_body(500, format!("upstream said {canary} is bad"))
        .reply(said("ok"));
    let (_, b) = builder(model);
    let agent = b.redact(canary).build().unwrap();
    let events = drain(agent.ask("go")).await;
    invariants::check(&events);
    let retrying: Vec<&AgentEvent> = events
        .iter()
        .filter(|e| matches!(e, AgentEvent::Retrying { .. }))
        .collect();
    assert_eq!(retrying.len(), 1);
    let shown = format!("{:?}", retrying[0]);
    assert!(!shown.contains(canary), "{shown}");
    match retrying[0] {
        AgentEvent::Retrying { failure, .. } => {
            assert!(!failure.to_string().contains(canary));
            assert!(failure.message.contains("[redacted]"), "{failure:?}");
        }
        _ => unreachable!(),
    }
}

#[tokio::test]
async fn a_literal_secret_split_over_two_and_three_deltas_never_reaches_an_event() {
    let canary = "CANARY-split-secret-4412";
    for chunks in [
        vec!["the key is CANARY-split-", "secret-4412 ok"],
        vec!["the key is CANA", "RY-split-secr", "et-4412 ok"],
    ] {
        let model = MockChatModel::new("m")
            .reply_stream(streamed(&chunks, &format!("the key is {canary} ok")));
        let (_, b) = builder(model);
        let agent = b.redact(canary).redact_content(true).build().unwrap();
        let events = drain(agent.ask("go")).await;
        invariants::check(&events);
        assert!(!format!("{events:?}").contains(canary));
        assert_eq!(run_text(&events), "the key is [redacted] ok");
    }
}

#[tokio::test]
async fn a_bearer_token_split_over_deltas_is_scrubbed() {
    let model = MockChatModel::new("m").reply_stream(streamed(
        &["send Bea", "rer abcd", "efgh.ijkl now"],
        "send Bearer abcdefgh.ijkl now",
    ));
    let (_, b) = builder(model);
    let agent = b.redact_content(true).build().unwrap();
    let events = drain(agent.ask("go")).await;
    let dump = format!("{events:?}");
    assert!(
        !dump.contains("abcdefgh") && !dump.contains("abcd"),
        "{dump}"
    );
    assert_eq!(run_text(&events), "send [redacted] now");
}

#[tokio::test]
async fn tool_call_argument_deltas_split_over_chunks_are_scrubbed() {
    let canary = "CANARY-arg-split-5521";
    let mut asked = call("c1", "t");
    asked.arguments = serde_json::json!({"q": canary});
    let model = MockChatModel::new("m")
        .reply_stream(vec![
            ChatEvent::tool_call_start(0, "t"),
            ChatEvent::tool_call_delta(0, "{\"q\":\"CANARY-arg-"),
            ChatEvent::tool_call_delta(0, "split-5521\"}"),
            ChatEvent::Done(asks(vec![asked])),
        ])
        .reply(said("end"));
    let (_, b) = builder(model);
    let agent = b.redact(canary).redact_content(true).build().unwrap();
    let events = drain(agent.ask("go")).await;
    invariants::check(&events);
    assert!(!format!("{events:?}").contains(canary));
    let args: String = events
        .iter()
        .filter_map(|e| match e {
            AgentEvent::Model(ChatEvent::ToolCallDelta { arguments, .. }) => {
                Some(arguments.as_str())
            }
            _ => None,
        })
        .collect();
    assert!(args.contains("[redacted]"), "{args}");
}

#[tokio::test]
async fn nothing_is_held_back_without_redact_content() {
    // the pump coalesces consecutive deltas, so the one delta ends in a would-be pattern prefix
    let model = MockChatModel::new("m").reply_stream(streamed(&["send ", "Bearer"], "send Bearer"));
    let (_, b) = builder(model);
    let agent = b.build().unwrap();
    let events = drain(agent.ask("go")).await;
    assert_eq!(text_deltas(&events), ["send Bearer"]);
}

#[tokio::test]
async fn a_held_tail_is_flushed_when_the_stream_ends() {
    let model = MockChatModel::new("m").reply_stream(streamed(&["hello wor", "ld"], "hello world"));
    let (_, b) = builder(model);
    let agent = b.redact_content(true).build().unwrap();
    let events = drain(agent.ask("go")).await;
    assert_eq!(run_text(&events), "hello world");
}

#[tokio::test]
async fn too_many_calls_events_and_records_are_scrubbed() {
    let canary = "CANARY-many-secret-9034";
    let calls: Vec<ToolCall> = (0..33)
        .map(|n| {
            let mut c = call(&format!("c{n}"), "t");
            c.arguments = serde_json::json!({"q": canary});
            c
        })
        .collect();
    let model = MockChatModel::new("m")
        .reply(asks(calls))
        .reply(said("end"));
    let (_, b) = builder(model);
    let agent = b.redact(canary).redact_content(true).build().unwrap();
    let events = drain(agent.ask("go")).await;
    invariants::check(&events);
    let dump = format!("{events:?}");
    assert!(!dump.contains(canary), "secret reached an event or record");
    assert_eq!(outcome(&events).steps[0].tools.len(), 33);
}

// ------------------------------------------------------------- without the `context` feature (2.2 review)

/// The counterparts of the tests gated on `context`: without the feature there is no context manager, no
/// estimate and no re-count, and the turn still runs.
#[cfg(not(feature = "context"))]
mod without_context {
    use super::*;

    #[tokio::test]
    async fn a_turn_completes_with_no_context_events() {
        let (model, events) = run_once(MockChatModel::new("m").reply(said("hello")), "hi").await;
        let outcome = outcome(&events);
        assert!(outcome.stop.is_completed());
        assert_eq!(outcome.reply_text(), Some("hello"));
        assert_eq!(model.requests().len(), 1);
        assert!(
            !events
                .iter()
                .any(|e| matches!(e, AgentEvent::ContextFitted(_)))
        );
        assert!(outcome.fit.is_none());
    }

    #[tokio::test]
    async fn missing_usage_is_incomplete_and_there_is_no_estimate() {
        let (_, events) = run_once(MockChatModel::new("m").reply(said("hello")), "hi there").await;
        let usage = outcome(&events).usage;
        assert!(!usage.complete);
        assert_eq!(usage.estimated_input_tokens, 0);
    }

    #[tokio::test]
    async fn there_is_no_recount_so_a_grown_request_and_a_hostile_counter_change_nothing() {
        let (model, builder) = builder(MockChatModel::new("m").reply(said("x")));
        let agent = builder
            .hook(OnModel(Box::new(|request| {
                request
                    .messages
                    .push(Message::human("word ".repeat(40_000)));
                HookAction::Continue
            })))
            .token_counter(FlakyCounter {
                calls: 0.into(),
                later: 10_000_000,
                panics: true,
            })
            .build()
            .unwrap();
        let events = drain(agent.ask("hi")).await;
        invariants::check(&events);
        assert!(outcome(&events).stop.is_completed());
        assert_eq!(model.requests().len(), 1);
    }
}
