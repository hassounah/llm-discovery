//! Shared helpers of the turn-loop tests.

#![allow(dead_code, clippy::unwrap_used, clippy::expect_used)]

pub mod capture;
pub mod invariants;
pub mod session_scenarios;

use std::sync::Arc;

use llm_discovery_agent_core::mock::MockChatModel;
use llm_discovery_agent_core::{
    AgentBuilder, AgentEvent, AgentRun, AiMessage, ChatModel, ChatResponse, FinishReason,
    ModelPool, ToolCall,
};

/// A mock that tests keep a handle to, and the pool around it.
pub fn shared(model: MockChatModel) -> (Arc<MockChatModel>, ModelPool) {
    let model = Arc::new(model);
    let as_dyn: Arc<dyn ChatModel> = Arc::clone(&model) as Arc<dyn ChatModel>;
    (model, ModelPool::from(as_dyn))
}

/// A builder over a fresh pool around `model`.
pub fn builder(model: MockChatModel) -> (Arc<MockChatModel>, AgentBuilder<()>) {
    let (model, pool) = shared(model);
    (model, AgentBuilder::new(pool))
}

/// A plain reply.
pub fn said(text: &str) -> ChatResponse {
    ChatResponse::new(AiMessage::new(text), FinishReason::Stop)
}

/// A call of tool `name` with the given id.
pub fn call(id: &str, name: &str) -> ToolCall {
    ToolCall::new(id, name, serde_json::json!({}))
}

/// A reply that asks for `calls`.
pub fn asks(calls: Vec<ToolCall>) -> ChatResponse {
    let mut message = AiMessage::new("");
    message.tool_calls = calls;
    ChatResponse::new(message, FinishReason::ToolCalls)
}

/// Drains `run` into its events.
pub async fn drain(mut run: AgentRun) -> Vec<AgentEvent> {
    let mut events = Vec::new();
    while let Some(event) = run.next().await {
        events.push(event);
    }
    events
}

/// The outcome of a drained run.
pub fn outcome(events: &[AgentEvent]) -> &llm_discovery_agent_core::RunOutcome {
    events
        .iter()
        .find_map(AgentEvent::as_outcome)
        .expect("the run finished")
}

/// A short label of an event, for snapshots.
pub fn label(event: &AgentEvent) -> String {
    use llm_discovery_agent_core::ChatEvent;
    match event {
        AgentEvent::TurnStarted { .. } => "turn_started".into(),
        AgentEvent::StepStarted { index, .. } => format!("step_started({index})"),
        AgentEvent::Model(ChatEvent::TextDelta(text)) => format!("text({text})"),
        AgentEvent::Model(ChatEvent::ReasoningDelta(text)) => format!("reasoning({text})"),
        AgentEvent::Model(ChatEvent::Done(_)) => "done".into(),
        AgentEvent::Model(_) => "model".into(),
        AgentEvent::StepReset { index, attempt, .. } => format!("step_reset({index},{attempt})"),
        AgentEvent::StepFinished(step) => format!("step_finished({})", step.index),
        AgentEvent::ToolStarted { call, .. } => format!("tool_started({})", call.id),
        AgentEvent::ToolFinished(exchange) => format!("tool_finished({})", exchange.call.id),
        AgentEvent::ContextFitted(_) => "context_fitted".into(),
        AgentEvent::Status(phase) => format!("status({phase:?})"),
        AgentEvent::Retrying { attempt, .. } => format!("retrying({attempt})"),
        AgentEvent::Warning(warning) => format!("warning({warning:?})"),
        AgentEvent::Finished(outcome) => format!("finished({})", outcome.stop),
        AgentEvent::Failed(_) => "failed".into(),
        _ => "other".into(),
    }
}

/// The labels of all events.
pub fn labels(events: &[AgentEvent]) -> Vec<String> {
    events.iter().map(label).collect()
}
