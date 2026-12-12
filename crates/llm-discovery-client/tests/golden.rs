//! T5/T6: unary replies from each dialect family decode to the same `ChatResponse` shape, snapshotted
//! (Ollama native, the generic OpenAI wire, llama.cpp). Each case also snapshots the request body that
//! went out, so a wire change shows up in review.

#![allow(clippy::expect_used)] // test helpers outside `#[test]` fns

use llm_discovery_client::{
    ChatRequest, ClientError, DiscoveredModel, FinishReason, Message, ProviderId, Url, chat_model,
};
use serde_json::Value;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn record(url: &str, provider: ProviderId, openai: bool) -> DiscoveredModel {
    let mut record = DiscoveredModel::at(url, "tiny").expect("record");
    record.endpoint = record.endpoint.with_provider(provider);
    if openai {
        record.endpoint.openai_base_url =
            Some(Url::parse(&format!("{url}/v1")).expect("openai url"));
    }
    record
}

/// Serves `body` at `route`, runs one chat, and returns the outcome with the request body that arrived.
async fn run(
    provider: ProviderId,
    openai: bool,
    route: &str,
    status: u16,
    body: &str,
    request: ChatRequest,
) -> (
    Result<llm_discovery_client::ChatResponse, ClientError>,
    Value,
) {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path(route))
        .respond_with(ResponseTemplate::new(status).set_body_raw(body, "application/json"))
        .mount(&server)
        .await;
    let client = chat_model(&record(&server.uri(), provider, openai), None).expect("client");
    let outcome = client.chat(request).await;
    let received = server.received_requests().await.expect("recorded");
    let sent = serde_json::from_slice(&received.first().expect("one request").body).expect("json");
    (outcome, sent)
}

fn hi() -> ChatRequest {
    ChatRequest::new(vec![Message::human("hi")])
}

const OLLAMA_TEXT: &str = r#"{"model":"tiny","created_at":"2026-01-01T00:00:00Z","message":{"role":"assistant","content":"hello there"},"done":true,"done_reason":"stop","prompt_eval_count":7,"eval_count":3}"#;

const OLLAMA_TOOL: &str = r#"{"model":"tiny","created_at":"2026-01-01T00:00:00Z","message":{"role":"assistant","content":"","tool_calls":[{"function":{"name":"weather","arguments":{"city":"Oslo"}}}]},"done":true,"done_reason":"stop","prompt_eval_count":9,"eval_count":4}"#;

const OLLAMA_THINKING: &str = r#"{"model":"tiny","created_at":"2026-01-01T00:00:00Z","message":{"role":"assistant","content":"42","thinking":"let me think"},"done":true,"done_reason":"length","prompt_eval_count":2,"eval_count":1}"#;

const OPENAI_TEXT: &str = r#"{"id":"c1","object":"chat.completion","created":1,"model":"tiny","choices":[{"index":0,"message":{"role":"assistant","content":"hello there"},"finish_reason":"stop"}],"usage":{"prompt_tokens":7,"completion_tokens":3,"total_tokens":10}}"#;

const OPENAI_TOOL: &str = r#"{"id":"c2","object":"chat.completion","created":1,"model":"tiny","choices":[{"index":0,"message":{"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"weather","arguments":"{\"city\":\"Oslo\"}"}},{"id":"call_2","type":"function","function":{"name":"time","arguments":"{\"zone\":\"CET\"}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":9,"completion_tokens":4,"total_tokens":13}}"#;

const OPENAI_LENGTH: &str = r#"{"id":"c3","object":"chat.completion","created":1,"model":"tiny","choices":[{"index":0,"message":{"role":"assistant","content":"cut o"},"finish_reason":"length"}],"usage":{"prompt_tokens":1,"completion_tokens":2,"total_tokens":3}}"#;

const OPENAI_FILTER: &str = r#"{"id":"c4","object":"chat.completion","created":1,"model":"tiny","choices":[{"index":0,"message":{"role":"assistant","content":""},"finish_reason":"content_filter"}]}"#;

const LLAMA_REASONING: &str = r#"{"id":"c5","object":"chat.completion","created":1,"model":"tiny","choices":[{"index":0,"message":{"role":"assistant","content":"4","reasoning_content":"two plus two"},"finish_reason":"stop"}],"usage":{"prompt_tokens":5,"completion_tokens":6,"total_tokens":11}}"#;

#[tokio::test]
async fn ollama_native_text_tool_call_and_thinking_replies() {
    let (text, sent) = run(
        ProviderId::OLLAMA,
        false,
        "/api/chat",
        200,
        OLLAMA_TEXT,
        hi(),
    )
    .await;
    insta::assert_json_snapshot!("ollama_text", (text.expect("reply"), sent));
    let (tool, _) = run(
        ProviderId::OLLAMA,
        false,
        "/api/chat",
        200,
        OLLAMA_TOOL,
        hi(),
    )
    .await;
    let tool = tool.expect("reply");
    assert_eq!(tool.finish_reason, FinishReason::ToolCalls);
    // Ollama sends no call ids; rig makes one up per reply, so the snapshot redacts it.
    assert!(!tool.tool_calls()[0].id.is_empty());
    let mut shown = serde_json::to_value(&tool).expect("json");
    shown["message"]["tool_calls"][0]["id"] = Value::from("[id]");
    insta::assert_json_snapshot!("ollama_tool_call", shown);
    let (thinking, _) = run(
        ProviderId::OLLAMA,
        false,
        "/api/chat",
        200,
        OLLAMA_THINKING,
        hi(),
    )
    .await;
    insta::assert_json_snapshot!("ollama_thinking_length", thinking.expect("reply"));
}

#[tokio::test]
async fn generic_openai_text_tool_calls_length_and_content_filter() {
    let route = "/v1/chat/completions";
    let (text, sent) = run(ProviderId::VLLM, true, route, 200, OPENAI_TEXT, hi()).await;
    insta::assert_json_snapshot!("generic_text", (text.expect("reply"), sent));
    let (tool, _) = run(ProviderId::VLLM, true, route, 200, OPENAI_TOOL, hi()).await;
    let tool = tool.expect("reply");
    assert_eq!(tool.tool_calls().len(), 2, "two calls, in order");
    assert_eq!(tool.tool_calls()[0].id, "call_1");
    insta::assert_json_snapshot!("generic_tool_calls", tool);
    let (length, _) = run(ProviderId::VLLM, true, route, 200, OPENAI_LENGTH, hi()).await;
    assert_eq!(length.expect("reply").finish_reason, FinishReason::Length);
    let (filtered, _) = run(ProviderId::VLLM, true, route, 200, OPENAI_FILTER, hi()).await;
    let filtered = filtered.expect("reply");
    assert_eq!(filtered.finish_reason, FinishReason::ContentFilter);
    assert_eq!(filtered.usage, None, "no usage object, no usage");
}

#[tokio::test]
async fn llama_cpp_reasoning_content_becomes_reasoning() {
    let (reply, sent) = run(
        ProviderId::LLAMA_CPP,
        true,
        "/v1/chat/completions",
        200,
        LLAMA_REASONING,
        hi(),
    )
    .await;
    insta::assert_json_snapshot!("llama_cpp_reasoning", (reply.expect("reply"), sent));
}

#[tokio::test]
async fn an_undecodable_reply_is_a_decode_error_and_a_5xx_is_a_status_error() {
    let route = "/v1/chat/completions";
    let (bad, _) = run(ProviderId::VLLM, true, route, 200, "{\"nope\":", hi()).await;
    assert!(matches!(bad, Err(ClientError::Decode { .. })), "{bad:?}");
    let (down, _) = run(
        ProviderId::VLLM,
        true,
        route,
        503,
        r#"{"error":"busy"}"#,
        hi(),
    )
    .await;
    let down = down.expect_err("status error");
    assert!(down.is_transient(), "{down:?}");
}

fn many_calls(n: usize, arguments: &str) -> String {
    let calls: Vec<Value> = (0..n)
        .map(|i| {
            serde_json::json!({"id": format!("call_{i}"), "type": "function",
                "function": {"name": "f", "arguments": arguments}})
        })
        .collect();
    serde_json::json!({"id":"m","object":"chat.completion","created":1,"model":"tiny","choices":[{
        "index":0,"message":{"role":"assistant","content":null,"tool_calls":calls},
        "finish_reason":"tool_calls"}]})
    .to_string()
}

#[tokio::test]
async fn the_mapper_caps_tool_calls_at_128_and_arguments_at_1_mib() {
    let route = "/v1/chat/completions";
    let (ok, _) = run(
        ProviderId::VLLM,
        true,
        route,
        200,
        &many_calls(128, "{}"),
        hi(),
    )
    .await;
    assert_eq!(ok.expect("128 calls are fine").tool_calls().len(), 128);

    let (over, _) = run(
        ProviderId::VLLM,
        true,
        route,
        200,
        &many_calls(129, "{}"),
        hi(),
    )
    .await;
    match over {
        Err(ClientError::TooLarge { limit, what, .. }) => {
            assert_eq!((limit, what), (128, "tool calls"));
        }
        other => panic!("expected TooLarge, got {other:?}"),
    }

    let big = format!(r#"{{\"pad\":\"{}\"}}"#, "x".repeat(1024 * 1024));
    let (huge, _) = run(
        ProviderId::VLLM,
        true,
        route,
        200,
        &many_calls(1, &big),
        hi(),
    )
    .await;
    match huge {
        Err(ClientError::TooLarge { limit, .. }) => assert_eq!(limit, 1024 * 1024),
        other => panic!("expected TooLarge, got {other:?}"),
    }
}

fn openai_reply(calls: &[(&str, &str)], finish: &str) -> String {
    let calls: Vec<Value> = calls
        .iter()
        .enumerate()
        .map(|(i, (name, arguments))| {
            serde_json::json!({"id": format!("call_{i}"), "type": "function",
                "function": {"name": name, "arguments": arguments}})
        })
        .collect();
    let message = if calls.is_empty() {
        serde_json::json!({"role": "assistant", "content": "text"})
    } else {
        serde_json::json!({"role": "assistant", "content": null, "tool_calls": calls})
    };
    serde_json::json!({"id":"m","object":"chat.completion","created":1,"model":"tiny","choices":[{
        "index":0,"message":message,"finish_reason":finish}]})
    .to_string()
}

#[tokio::test]
async fn a_length_finish_drops_calls_whose_arguments_do_not_parse() {
    let route = "/v1/chat/completions";
    let body = openai_reply(&[("ok", r#"{"a":1}"#), ("cut", r#"{"city":"Os"#)], "length");
    let (reply, _) = run(ProviderId::VLLM, true, route, 200, &body, hi()).await;
    let reply = reply.expect("reply");
    assert_eq!(reply.finish_reason, FinishReason::Length);
    let names: Vec<&str> = reply.tool_calls().iter().map(|c| c.name.as_str()).collect();
    assert_eq!(names, ["ok"], "only the complete call is returned");

    // The same bad arguments on a normal finish are kept, as text, for the caller to see.
    let body = openai_reply(&[("cut", r#"{"city":"Os"#)], "tool_calls");
    let (reply, _) = run(ProviderId::VLLM, true, route, 200, &body, hi()).await;
    let reply = reply.expect("reply");
    assert_eq!(reply.finish_reason, FinishReason::ToolCalls);
    assert_eq!(reply.tool_calls().len(), 1);
}

#[tokio::test]
async fn a_tool_calls_finish_with_no_call_is_a_stop() {
    let route = "/v1/chat/completions";
    let body = openai_reply(&[], "tool_calls");
    let (reply, _) = run(ProviderId::VLLM, true, route, 200, &body, hi()).await;
    assert_eq!(reply.expect("reply").finish_reason, FinishReason::Stop);
    let body = openai_reply(&[], "length");
    let (reply, _) = run(ProviderId::VLLM, true, route, 200, &body, hi()).await;
    assert_eq!(reply.expect("reply").finish_reason, FinishReason::Length);
}
