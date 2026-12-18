//! Tests of `call_model` live in `tests/turn_loop.rs`; this module holds the unit tests of the pure helpers.

use serde_json::json;

use super::*;

#[test]
fn scrub_value_cleans_nested_strings_only() {
    let redactor = Redactor::new().with_secret("s3cret-value").unwrap();
    let value = json!({"a": "x s3cret-value y", "n": 3, "l": ["s3cret-value", true]});
    let clean = scrub_value(&redactor, &value);
    assert!(!clean.to_string().contains("s3cret-value"));
    assert_eq!(clean["n"], 3);
}

#[test]
fn scrub_value_cleans_object_keys() {
    let redactor = Redactor::without_patterns()
        .with_secret("CANARY-key-1")
        .unwrap();
    let clean = scrub_value(&redactor, &json!({"CANARY-key-1": {"CANARY-key-1": 1}}));
    assert!(!clean.to_string().contains("CANARY-key-1"));
}

#[test]
fn scrub_event_cleans_tool_progress_notes_and_sub_agent_events() {
    let redactor = Redactor::without_patterns()
        .with_secret("CANARY-progress-1")
        .unwrap();
    let note = scrub_event(
        &redactor,
        AgentEvent::ToolUpdate {
            call_id: "c".to_owned(),
            update: ToolProgress::note("saw CANARY-progress-1"),
        },
    );
    assert!(!format!("{note:?}").contains("CANARY-progress-1"));
    assert!(format!("{note:?}").contains("saw"));
    let nested = scrub_event(
        &redactor,
        AgentEvent::ToolUpdate {
            call_id: "c".to_owned(),
            update: ToolProgress::sub_agent(
                1,
                AgentEvent::ToolStarted {
                    call: ToolCall::new("i", "t", json!({"q": "CANARY-progress-1"})),
                },
            ),
        },
    );
    assert!(!format!("{nested:?}").contains("CANARY-progress-1"));
}

#[test]
fn protocol_fault_needs_tool_calls_finish_with_nothing_else() {
    use llm_discovery_client::AiMessage;
    let empty = ChatResponse::new(AiMessage::new(""), FinishReason::ToolCalls);
    assert!(is_protocol_fault(&empty));
    let text = ChatResponse::new(AiMessage::new("hi"), FinishReason::ToolCalls);
    assert!(!is_protocol_fault(&text));
    let stop = ChatResponse::new(AiMessage::new(""), FinishReason::Stop);
    assert!(!is_protocol_fault(&stop));
}

#[test]
fn reasoning_from_server_and_tags_joins() {
    assert_eq!(
        join_reasoning(Some("a"), Some("b".into())).as_deref(),
        Some("ab")
    );
    assert_eq!(join_reasoning(Some(""), None), None);
    assert_eq!(join_reasoning(None, Some("b".into())).as_deref(), Some("b"));
}

#[test]
fn scrub_exchange_cleans_arguments_decision_and_result_text() {
    use std::time::Duration;

    let redactor = Redactor::without_patterns()
        .with_secret("CANARY-exchange-1")
        .unwrap();
    let call = ToolCall::new("c", "t", json!({"q": "CANARY-exchange-1", "n": 3}));
    let text = ToolExchange::new(
        call.clone(),
        Decision::rewritten(json!({"q": "CANARY-exchange-1"})),
        ToolResult::output(ToolOutput::text("found CANARY-exchange-1")),
        Duration::ZERO,
    );
    let clean = scrub_exchange(&redactor, &text);
    assert!(!format!("{clean:?}").contains("CANARY-exchange-1"));
    assert_eq!(clean.call.arguments["n"], 3);
    let value = ToolExchange::new(
        call.clone(),
        Decision::Allowed,
        ToolResult::output(ToolOutput::json(json!({"k": ["CANARY-exchange-1"]}))),
        Duration::ZERO,
    );
    assert!(!format!("{:?}", scrub_exchange(&redactor, &value)).contains("CANARY-exchange-1"));
    let failed = ToolExchange::new(
        call,
        Decision::Allowed,
        ToolResult::error(ToolError::Failed {
            message: "boom CANARY-exchange-1".to_owned(),
        }),
        Duration::ZERO,
    );
    assert!(!format!("{:?}", scrub_exchange(&redactor, &failed)).contains("CANARY-exchange-1"));
    let started = scrub_event(
        &redactor,
        AgentEvent::ToolStarted {
            call: text.call.clone(),
        },
    );
    assert!(!format!("{started:?}").contains("CANARY-exchange-1"));
    let finished = scrub_event(&redactor, AgentEvent::ToolFinished(failed));
    assert!(!format!("{finished:?}").contains("CANARY-exchange-1"));
    assert!(matches!(
        scrub_event(&redactor, AgentEvent::Status(Phase::Summarizing)),
        AgentEvent::Status(_)
    ));
}
