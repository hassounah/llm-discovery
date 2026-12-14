//! The dispatcher interface (D111): what the loop (step 2.2) calls and the tools step (2.3) implements.
//!
//! `StubDispatcher` offers nothing and answers every call with the unknown-tool text, so the loop can be
//! tested before 2.3 lands. The module is crate-private; the types are not part of the API.

// The loop of step 2.2 and the dispatcher of step 2.3 use this interface; only tests do before that.
#![cfg_attr(not(test), allow(dead_code))]

use std::sync::Arc;
use std::time::Duration;

use llm_discovery_client::{ToolCall, ToolSpec};

use crate::agent::TurnContext;
use crate::event::AgentEvent;
use crate::ids::BoxFuture;
use crate::policy::{Decision, DenyReason};
use crate::skill::{SkillName, SkillTrust};
use crate::tool::{ToolError, ToolExchange, ToolResult};

/// The tools offered in one step, fixed before hooks run (D89). Built by [`Dispatcher::offer`].
#[derive(Debug, Clone, Default)]
pub(crate) struct Offered {
    /// The specs the model sees.
    pub(crate) specs: Vec<ToolSpec>,
}

impl Offered {
    /// Whether `name` is offered.
    pub(crate) fn contains(&self, name: &str) -> bool {
        self.specs.iter().any(|spec| spec.name == name)
    }
}

/// What turn setup produced: the visible tools, listed once (D80).
#[derive(Debug, Clone, Default)]
pub(crate) struct Prepared {
    /// The visible specs, pinned for the turn.
    pub(crate) specs: Vec<ToolSpec>,
}

/// The skills loaded so far in the turn (D72, D95).
#[derive(Debug, Clone, Default)]
pub(crate) struct ActiveSkills {
    /// Names with their trust, in load order.
    pub(crate) skills: Vec<(SkillName, SkillTrust)>,
}

/// Where dispatch sends events while it runs (approval requests, progress, tool events).
#[derive(Clone)]
pub(crate) struct EventSink {
    send: Arc<dyn Fn(AgentEvent) + Send + Sync>,
}

impl EventSink {
    /// A sink that calls `f` for every event.
    pub(crate) fn new(f: impl Fn(AgentEvent) + Send + Sync + 'static) -> Self {
        Self { send: Arc::new(f) }
    }

    /// A sink that drops every event.
    pub(crate) fn discard() -> Self {
        Self::new(|_| {})
    }

    /// Sends one event.
    pub(crate) fn emit(&self, event: AgentEvent) {
        (self.send)(event);
    }
}

/// The loop's view of tool handling.
pub(crate) trait Dispatcher<C>: Send + Sync {
    /// Turn setup: list sources once, apply visibility, source trust and ceilings (D80).
    fn prepare<'a>(&'a self, cx: &'a TurnContext<C>) -> BoxFuture<'a, Prepared>;

    /// One step: the offered set under gating and active skills (D72, D96).
    fn offer(&self, prepared: &Prepared, active: &ActiveSkills, cx: &TurnContext<C>) -> Offered;

    /// One step's calls: policy, approval floor, hooks, execution, caps, `catch_unwind` (§4.9 order).
    fn dispatch<'a>(
        &'a self,
        calls: Vec<ToolCall>,
        offered: &'a Offered,
        cx: &'a TurnContext<C>,
        sink: &'a EventSink,
    ) -> BoxFuture<'a, Vec<ToolExchange>>;
}

/// Offers nothing; every call is an unknown tool.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct StubDispatcher;

impl<C: Send + Sync + 'static> Dispatcher<C> for StubDispatcher {
    fn prepare<'a>(&'a self, _cx: &'a TurnContext<C>) -> BoxFuture<'a, Prepared> {
        Box::pin(std::future::ready(Prepared::default()))
    }

    fn offer(&self, _prepared: &Prepared, _active: &ActiveSkills, _cx: &TurnContext<C>) -> Offered {
        Offered::default()
    }

    fn dispatch<'a>(
        &'a self,
        calls: Vec<ToolCall>,
        _offered: &'a Offered,
        _cx: &'a TurnContext<C>,
        sink: &'a EventSink,
    ) -> BoxFuture<'a, Vec<ToolExchange>> {
        Box::pin(async move {
            calls
                .into_iter()
                .map(|call| {
                    sink.emit(AgentEvent::ToolStarted { call: call.clone() });
                    let exchange = ToolExchange::new(
                        call,
                        Decision::denied(DenyReason::Hidden),
                        ToolResult::error(ToolError::UnknownTool),
                        Duration::ZERO,
                    );
                    sink.emit(AgentEvent::ToolFinished(exchange.clone()));
                    exchange
                })
                .collect()
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use llm_discovery_client::ToolOutput;

    use super::*;
    use crate::config::Notices;
    use crate::testing::turn_context;

    #[tokio::test]
    async fn the_stub_offers_nothing_and_answers_unknown_tool() {
        let cx = turn_context(());
        let stub = StubDispatcher;
        let prepared = Dispatcher::<()>::prepare(&stub, &cx).await;
        assert!(prepared.specs.is_empty());
        let offered = Dispatcher::<()>::offer(&stub, &prepared, &ActiveSkills::default(), &cx);
        assert!(offered.specs.is_empty() && !offered.contains("anything"));
        let seen = Arc::new(Mutex::new(Vec::new()));
        let sink_seen = Arc::clone(&seen);
        let sink = EventSink::new(move |event| sink_seen.lock().unwrap().push(event));
        let calls = vec![
            ToolCall::new("1", "ghost", serde_json::json!({})),
            ToolCall::new("2", "spook", serde_json::json!({})),
        ];
        let out = Dispatcher::<()>::dispatch(&stub, calls, &offered, &cx, &sink).await;
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].result, ToolResult::error(ToolError::UnknownTool));
        assert_eq!(out[0].decision, Decision::denied(DenyReason::Hidden));
        assert_eq!(out[1].call.id, "2");
        let events = seen.lock().unwrap();
        assert_eq!(events.len(), 4);
        assert!(matches!(events[0], AgentEvent::ToolStarted { .. }));
        assert!(matches!(events[1], AgentEvent::ToolFinished(_)));
        let message = out[0].result.to_message(&out[0].call, &Notices::default());
        let ToolOutput::Text { text, .. } = message.result else {
            unreachable!("text")
        };
        assert!(text.contains("ghost"));
        EventSink::discard().emit(AgentEvent::Warning(
            crate::event::Warning::tool_calls_dropped(1),
        ));
    }

    #[test]
    fn offered_finds_names_and_active_skills_default_empty() {
        let offered = Offered {
            specs: vec![ToolSpec::new(
                "a",
                "d",
                serde_json::json!({"type": "object"}),
            )],
        };
        assert!(offered.contains("a") && !offered.contains("b"));
        assert!(ActiveSkills::default().skills.is_empty());
    }
}
