//! Tests added by the 2.2 review fixes: scrubbing before the record cap, object keys and numbers, open calls,
//! the D89 re-count with the manager's own settings, `NoDone` retries, hooks raced against cancel and the
//! deadline, interrupted steps and the scrubbed names and codes.

#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;

use std::time::Duration;

use llm_discovery_agent_core::mock::MockChatModel;
use llm_discovery_agent_core::{
    AgentConfig, AgentEvent, AiMessage, BoxFuture, Budget, CancelReason, ChatEvent, ChatRequest,
    ChatResponse, Checkpoint, FinishReason, Hook, HookAction, StopReason, ToolCall, TurnContext,
};

use common::{asks, builder, call, drain, invariants, outcome, said};

const RECORD_CAP: usize = 1 << 20;

fn events_dump(events: &[AgentEvent]) -> String {
    format!("{events:?}")
}

// ---------------------------------------------------------------------------------------------- H2

#[tokio::test]
async fn a_literal_straddling_the_record_cut_does_not_leak_a_prefix() {
    let canary = "CANARY-straddle-secret-6613";
    // the cut at RECORD_CAP lands in the middle of the canary
    let text = format!(
        "{}{canary}{}",
        "a".repeat(RECORD_CAP - 9),
        "b".repeat(2_000)
    );
    let model = MockChatModel::new("m").reply(said(&text));
    let (_, b) = builder(model);
    let agent = b.redact(canary).redact_content(true).build().unwrap();
    let events = drain(agent.ask("go")).await;
    invariants::check(&events);
    let done = outcome(&events);
    let reply = done.reply.as_ref().unwrap();
    assert!(
        !reply.text.contains("CANARY"),
        "a prefix of the secret leaked"
    );
    assert!(
        serde_json::to_vec(reply).unwrap().len() <= RECORD_CAP,
        "the stored reply is over the cap"
    );
}

#[tokio::test]
async fn an_sk_key_straddling_the_record_cut_does_not_leak_a_prefix() {
    let key = format!("sk-{}", "Ab3dEf6hIj".repeat(3));
    let text = format!("{}{key}{}", "a".repeat(RECORD_CAP - 12), "b".repeat(2_000));
    let model = MockChatModel::new("m").reply(said(&text));
    let (_, b) = builder(model);
    let agent = b.redact_content(true).build().unwrap();
    let events = drain(agent.ask("go")).await;
    let done = outcome(&events);
    let reply = done.reply.as_ref().unwrap();
    assert!(!reply.text.contains("sk-"), "a prefix of the key leaked");
}

#[tokio::test]
async fn escaped_text_cannot_keep_a_record_over_the_cap() {
    // each control character grows to six bytes when serialized, so cutting at RECORD_CAP raw bytes is too long
    let text = "\u{1}".repeat(RECORD_CAP / 2);
    let model = MockChatModel::new("m").reply(said(&text));
    let (_, b) = builder(model);
    let agent = b.build().unwrap();
    let events = drain(agent.ask("go")).await;
    let done = outcome(&events);
    assert!(matches!(done.stop, StopReason::ReplyTooLarge { .. }));
    let reply = done.reply.as_ref().unwrap();
    assert!(serde_json::to_vec(reply).unwrap().len() <= RECORD_CAP);
}

// ---------------------------------------------------------------------------------------------- H4

#[tokio::test]
async fn object_keys_and_numbers_are_scrubbed_in_call_events_and_the_outcome() {
    let mut asked = call("c1", "t");
    asked.arguments = serde_json::json!({"password=hunter2": 1, "n": 12_345_678, "ok": 7});
    let model = MockChatModel::new("m")
        .reply(asks(vec![asked]))
        .reply(said("end"));
    let (_, b) = builder(model);
    let agent = b.redact("12345678").redact_content(true).build().unwrap();
    let events = drain(agent.ask("go")).await;
    invariants::check(&events);
    let dump = events_dump(&events);
    assert!(!dump.contains("hunter2"), "{dump}");
    assert!(!dump.contains("12345678"), "{dump}");
}

// ---------------------------------------------------------------------------------------------- M-a

fn args_of(events: &[AgentEvent], index: usize) -> String {
    events
        .iter()
        .filter_map(|e| match e {
            AgentEvent::Model(ChatEvent::ToolCallDelta {
                index: i,
                arguments,
                ..
            }) if *i == index => Some(arguments.as_str()),
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn a_call_that_ends_does_not_flush_the_scrubber_of_a_call_still_streaming() {
    let canary = "CANARY-interleaved-0042";
    let mut first = call("c0", "t");
    first.arguments = serde_json::json!({"q": "plain"});
    let mut second = call("c1", "t");
    second.arguments = serde_json::json!({"q": canary});
    let model = MockChatModel::new("m")
        .reply_stream(vec![
            ChatEvent::tool_call_start(0, "t"),
            ChatEvent::tool_call_start(1, "t"),
            ChatEvent::tool_call_delta(0, "{\"q\":\"plain\"}"),
            ChatEvent::tool_call_delta(1, "{\"q\":\"CANARY-inter"),
            ChatEvent::ToolCallEnd(first.clone()),
            ChatEvent::tool_call_delta(1, "leaved-0042\"}"),
            ChatEvent::ToolCallEnd(second.clone()),
            ChatEvent::Done(asks(vec![first, second])),
        ])
        .reply(said("end"));
    let (_, b) = builder(model);
    let agent = b.redact(canary).redact_content(true).build().unwrap();
    let events = drain(agent.ask("go")).await;
    invariants::check(&events);
    let second_args = args_of(&events, 1);
    assert!(!second_args.contains("CANARY"), "{second_args}");
    assert!(second_args.contains("[redacted]"), "{second_args}");
}

#[tokio::test]
async fn a_stream_that_fails_drops_a_held_partial_secret() {
    let canary = "CANARY-failed-stream-9921";
    let model = MockChatModel::new("m").reply_stream_then_fail(
        vec![ChatEvent::TextDelta("the key is CANARY-failed-".to_owned())],
        llm_discovery_agent_core::mock::MockFailure::Status(400),
    );
    let (_, b) = builder(model);
    let agent = b.redact(canary).redact_content(true).build().unwrap();
    let events = drain(agent.ask("go")).await;
    invariants::check(&events);
    assert!(
        !events_dump(&events).contains("CANARY"),
        "a partial secret was shown"
    );
}

// ---------------------------------------------------------------------------------------------- M-b

#[tokio::test(start_paused = true)]
async fn a_stream_without_done_after_output_is_reset_and_retried() {
    let model = MockChatModel::new("m")
        .reply_stream(vec![ChatEvent::TextDelta("partial words here ".to_owned())])
        .reply(said("whole"));
    let (_, b) = builder(model);
    let agent = b.build().unwrap();
    let events = drain(agent.ask("go")).await;
    invariants::check(&events);
    assert!(
        events
            .iter()
            .any(|e| matches!(e, AgentEvent::StepReset { attempt: 2, .. })),
        "{:?}",
        common::labels(&events)
    );
    assert_eq!(outcome(&events).reply_text(), Some("whole"));
}

#[tokio::test(start_paused = true)]
async fn two_streams_without_done_fail_with_a_text_that_says_so_and_keep_the_partial_step() {
    let partial = || vec![ChatEvent::TextDelta("partial words here ".to_owned())];
    let model = MockChatModel::new("m")
        .reply_stream(partial())
        .reply_stream(partial());
    let (_, b) = builder(model);
    let agent = b.build().unwrap();
    let events = drain(agent.ask("go")).await;
    invariants::check(&events);
    let done = outcome(&events);
    match &done.stop {
        StopReason::ModelFailed { failure, .. } => {
            assert!(
                failure.message.contains("without a final event"),
                "{failure:?}"
            );
        }
        other => panic!("{other:?}"),
    }
    let step = &done.steps[0];
    assert!(step.interrupted);
    assert!(step.message.text.contains("partial words"));
}

// ---------------------------------------------------------------------------------------------- M-c

/// A `before_model` hook that never returns.
struct Hangs;

impl Hook for Hangs {
    fn before_model<'a>(
        &'a self,
        _request: &'a mut ChatRequest,
        _cx: &'a TurnContext<()>,
    ) -> BoxFuture<'a, HookAction> {
        Box::pin(std::future::pending())
    }
}

#[tokio::test(start_paused = true)]
async fn a_before_model_hook_that_never_returns_is_cut_by_cancel_and_by_the_deadline() {
    // cancel
    let (_, b) = builder(MockChatModel::new("m").reply(said("x")));
    let agent = b.hook(Hangs).build().unwrap();
    let mut run = agent.ask("go");
    let handle = run.stop_handle();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_secs(1)).await;
        handle.cancel(CancelReason::User);
    });
    let mut events = Vec::new();
    while let Some(event) = run.next().await {
        events.push(event);
    }
    invariants::check(&events);
    assert!(matches!(
        outcome(&events).stop,
        StopReason::Cancelled {
            reason: CancelReason::User,
            ..
        }
    ));

    // the deadline
    let config =
        AgentConfig::default().with_budget(Budget::default().with_deadline(Duration::from_secs(5)));
    let (_, b) = builder(MockChatModel::new("m").reply(said("x")));
    let agent = b.config(config).hook(Hangs).build().unwrap();
    let events = drain(agent.ask("go")).await;
    invariants::check(&events);
    assert!(matches!(
        outcome(&events).stop,
        StopReason::Budget {
            kind: llm_discovery_agent_core::BudgetKind::Deadline,
            ..
        }
    ));
}

#[tokio::test(start_paused = true)]
async fn a_during_stream_hook_that_never_returns_is_cut_by_the_deadline() {
    struct StreamOnly;
    impl Hook for StreamOnly {
        fn checkpoint<'a>(
            &'a self,
            at: Checkpoint,
            _cx: &'a TurnContext<()>,
        ) -> BoxFuture<'a, HookAction> {
            if at == Checkpoint::DuringStream {
                return Box::pin(std::future::pending());
            }
            Box::pin(std::future::ready(HookAction::Continue))
        }
    }
    let config = AgentConfig::default()
        .with_budget(Budget::default().with_deadline(Duration::from_secs(30)));
    let (_, b) = builder(MockChatModel::new("m").hang());
    let agent = b.config(config).hook(StreamOnly).build().unwrap();
    let events = drain(agent.ask("go")).await;
    invariants::check(&events);
    assert!(matches!(
        outcome(&events).stop,
        StopReason::Budget {
            kind: llm_discovery_agent_core::BudgetKind::Deadline,
            ..
        }
    ));
}

// ---------------------------------------------------------------------------------------------- M-d

#[tokio::test(start_paused = true)]
async fn a_cut_step_is_marked_interrupted_and_a_failed_stream_keeps_its_partial_step() {
    // a stream that fails after output (not retryable): the partial text is a finished, interrupted step
    let model = MockChatModel::new("m").reply_stream_then_fail(
        vec![ChatEvent::TextDelta(
            "some words before the failure ".to_owned(),
        )],
        llm_discovery_agent_core::mock::MockFailure::Status(400),
    );
    let (_, b) = builder(model);
    let agent = b.build().unwrap();
    let events = drain(agent.ask("go")).await;
    invariants::check(&events);
    let started = events
        .iter()
        .filter(|e| matches!(e, AgentEvent::StepStarted { .. }))
        .count();
    let finished = events
        .iter()
        .filter(|e| matches!(e, AgentEvent::StepFinished(_)))
        .count();
    assert_eq!(started, finished, "{:?}", common::labels(&events));
    let done = outcome(&events);
    assert!(matches!(done.stop, StopReason::ModelFailed { .. }));
    assert!(done.steps[0].interrupted);
    assert_eq!(done.steps[0].finish_reason, FinishReason::Stop);
}

// ---------------------------------------------------------------------------------------------- M-f

struct StopWithCanary(&'static str);

impl Hook for StopWithCanary {
    fn checkpoint<'a>(
        &'a self,
        at: Checkpoint,
        _cx: &'a TurnContext<()>,
    ) -> BoxFuture<'a, HookAction> {
        let action = if at == Checkpoint::BeforeStep {
            HookAction::stop(self.0, "blocked")
        } else {
            HookAction::Continue
        };
        Box::pin(std::future::ready(action))
    }
}

#[tokio::test]
async fn a_hook_stop_code_is_scrubbed() {
    let canary = "CANARY-hook-code-5510";
    let (_, b) = builder(MockChatModel::new("m").reply(said("x")));
    let agent = b
        .redact(canary)
        .hook(StopWithCanary("CANARY-hook-code-5510"))
        .build()
        .unwrap();
    let events = drain(agent.ask("go")).await;
    invariants::check(&events);
    assert!(!events_dump(&events).contains(canary));
}

#[tokio::test]
async fn tool_names_and_call_ids_are_scrubbed_in_events_and_the_outcome() {
    let canary = "CANARY-name-and-id-8830";
    let asked = ToolCall::new(canary, canary, serde_json::json!({}));
    let mut message = AiMessage::new("");
    message.tool_calls = vec![asked.clone()];
    let model = MockChatModel::new("m")
        .reply_stream(vec![
            ChatEvent::tool_call_start(0, canary),
            ChatEvent::ToolCallEnd(asked),
            ChatEvent::Done(ChatResponse::new(message, FinishReason::ToolCalls)),
        ])
        .reply(said("end"));
    let (_, b) = builder(model);
    let agent = b.redact(canary).redact_content(true).build().unwrap();
    let events = drain(agent.ask("go")).await;
    assert!(
        !events_dump(&events).contains(canary),
        "{}",
        events_dump(&events)
    );
}

// ---------------------------------------------------------------------------------------------- H5

#[cfg(feature = "context")]
#[tokio::test]
async fn a_raised_window_override_does_not_produce_a_spurious_overflow() {
    use llm_discovery_agent_core::{ContextConfig, StagedContext};

    let big = "word ".repeat(40_000);

    // the default window (4096 assumed) cannot hold this request; the input is not cut, so the fit fails closed
    let (model, b) = builder(MockChatModel::new("m").reply(said("x")));
    let agent = b
        .context(StagedContext::new(
            ContextConfig::default().with_truncate_input(false),
        ))
        .build()
        .unwrap();
    let events = drain(agent.ask(&big)).await;
    assert!(matches!(
        outcome(&events).stop,
        StopReason::ContextOverflow { .. }
    ));
    assert!(model.requests().is_empty());

    // the manager's own override raises the window: the re-count uses it too
    let config = ContextConfig::default().with_window_override(4_000_000);
    let (model, b) = builder(MockChatModel::new("m").reply(said("x")));
    let agent = b.context(StagedContext::new(config)).build().unwrap();
    let events = drain(agent.ask(&big)).await;
    invariants::check(&events);
    assert!(
        outcome(&events).stop.is_completed(),
        "{:?}",
        outcome(&events).stop
    );
    assert_eq!(model.requests().len(), 1);
}

// ------------------------------------------------------------------------------------ no `context`

#[cfg(not(feature = "context"))]
#[tokio::test]
async fn without_the_context_feature_there_is_no_recount_and_a_big_request_is_sent() {
    let big = "word ".repeat(40_000);
    let (model, b) = builder(MockChatModel::new("m").reply(said("x")));
    let agent = b.build().unwrap();
    let events = drain(agent.ask(&big)).await;
    invariants::check(&events);
    assert!(outcome(&events).stop.is_completed());
    assert_eq!(model.requests().len(), 1);
}

// -------------------------------------------------------------------------------------- the boundary

#[tokio::test]
async fn a_budget_of_n_model_calls_allows_exactly_n_calls() {
    for allowed in [1_u32, 2, 3] {
        let mut config = AgentConfig::default();
        config.budget.max_model_calls = Some(allowed);
        let model = MockChatModel::new("m")
            .reply(asks(vec![call("a", "t")]))
            .reply(asks(vec![call("b", "t")]))
            .reply(asks(vec![call("c", "t")]))
            .reply(said("never"));
        let (model, b) = builder(model);
        let agent = b.config(config).build().unwrap();
        let events = drain(agent.ask("go")).await;
        invariants::check(&events);
        assert!(
            matches!(
                outcome(&events).stop,
                StopReason::Budget {
                    kind: llm_discovery_agent_core::BudgetKind::ModelCalls,
                    ..
                }
            ),
            "{allowed}: {:?}",
            outcome(&events).stop
        );
        assert_eq!(model.requests().len(), allowed as usize);
    }
}
