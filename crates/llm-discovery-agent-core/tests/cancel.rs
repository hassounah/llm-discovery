//! T3 without tools: cancellation before a step, mid-stream, the first reason, and an external token.

#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;

use std::time::Duration;

use llm_discovery_agent_core::mock::MockChatModel;
use llm_discovery_agent_core::{
    AgentEvent, CancelReason, CancelToken, RunContext, StopReason, TurnInput,
};

use common::{builder, drain, invariants, outcome, said};

fn cancelled(events: &[AgentEvent]) -> CancelReason {
    match &outcome(events).stop {
        StopReason::Cancelled { reason, .. } => reason.clone(),
        other => panic!("{other:?}"),
    }
}

#[tokio::test]
async fn cancel_before_a_step_stops_without_a_model_call() {
    let (model, b) = builder(MockChatModel::new("m").reply(said("x")));
    let agent = b.build().unwrap();
    let run = agent.ask("hi");
    run.cancel(CancelReason::Shutdown);
    let events = drain(run).await;
    invariants::check(&events);
    assert_eq!(cancelled(&events), CancelReason::Shutdown);
    assert!(model.requests().is_empty());
}

#[tokio::test(start_paused = true)]
async fn cancel_mid_stream_ends_the_turn_within_bounded_time() {
    let (_, b) = builder(MockChatModel::new("m").hang());
    let agent = b.build().unwrap();
    let mut run = agent.ask("go");
    let handle = run.stop_handle();
    let mut events = Vec::new();
    while let Some(event) = run.next().await {
        if matches!(event, AgentEvent::StepStarted { .. }) {
            let handle = handle.clone();
            tokio::spawn(async move {
                tokio::time::sleep(Duration::from_secs(2)).await;
                handle.cancel(CancelReason::Timeout);
            });
        }
        events.push(event);
    }
    invariants::check(&events);
    assert_eq!(cancelled(&events), CancelReason::Timeout);
}

#[tokio::test]
async fn the_first_reason_wins() {
    let (_, b) = builder(MockChatModel::new("m").reply(said("x")));
    let agent = b.build().unwrap();
    let run = agent.ask("hi");
    run.cancel(CancelReason::User);
    run.cancel(CancelReason::Timeout);
    let events = drain(run).await;
    assert_eq!(cancelled(&events), CancelReason::User);
}

#[tokio::test]
async fn an_external_token_cancels_with_the_user_reason() {
    let parent = CancelToken::new();
    let (_, b) = builder(MockChatModel::new("m").reply(said("x")));
    let agent = b.build().unwrap();
    let cx = RunContext::default().with_cancel(parent.clone());
    parent.cancel();
    let events = drain(agent.run(Vec::new(), TurnInput::text("hi"), cx)).await;
    invariants::check(&events);
    assert_eq!(cancelled(&events), CancelReason::User);
}

#[tokio::test]
async fn dropping_the_run_cancels_it() {
    let (_, b) = builder(MockChatModel::new("m").hang());
    let agent = b.build().unwrap();
    let run = agent.ask("go");
    let handle = run.stop_handle();
    drop(run);
    assert!(handle.is_cancelled());
    assert_eq!(handle.reason(), Some(CancelReason::User));
}
