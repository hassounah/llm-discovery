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
