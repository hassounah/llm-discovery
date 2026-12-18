//! The invariants every scenario checks (2.2-A15).

use std::collections::HashSet;

use llm_discovery_agent_core::AgentEvent;

/// Exactly one terminal event and it is last; a `Failed` that comes first is the only event; every call in
/// the outcome is answered; ids are unique in the turn.
pub fn check(events: &[AgentEvent]) {
    assert!(!events.is_empty(), "a run delivers at least one event");
    let terminals = events.iter().filter(|e| e.is_terminal()).count();
    assert_eq!(terminals, 1, "exactly one terminal event: {terminals}");
    assert!(
        events.last().is_some_and(AgentEvent::is_terminal),
        "the terminal event is last"
    );
    if matches!(events[0], AgentEvent::Failed(_)) {
        assert_eq!(
            events.len(),
            1,
            "a Failed that comes first is the only event"
        );
    }
    if let Some(outcome) = events.iter().find_map(AgentEvent::as_outcome) {
        let mut seen = HashSet::new();
        for step in &outcome.steps {
            for call in &step.message.tool_calls {
                assert!(
                    step.tools
                        .iter()
                        .any(|exchange| exchange.call.id == call.id),
                    "call {} of step {} is unanswered",
                    call.id,
                    step.index
                );
                assert!(
                    seen.insert(call.id.clone()),
                    "call id {} is reused in the turn",
                    call.id
                );
            }
        }
    }
}
