//! T8: a tool round trip over each wire. The first reply asks for a call; the second request replays the
//! call and its result, and the server sees both, in order, with the tool declared.

#![allow(clippy::expect_used)] // test helpers outside `#[test]` fns

use llm_discovery_client::{
    ChatModelExt, ChatRequest, DiscoveredModel, Message, ProviderId, ToolChoice, ToolOutput,
    ToolSpec, Url, chat_model,
};
use serde::Deserialize;
use serde_json::{Value, json};
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

#[derive(Debug, Deserialize, PartialEq)]
struct Weather {
    city: String,
}

const OPENAI_CALL: &str = r#"{"id":"a","object":"chat.completion","created":1,"model":"tiny","choices":[{"index":0,"message":{"role":"assistant","content":null,"tool_calls":[{"id":"call_7","type":"function","function":{"name":"weather","arguments":"{\"city\":\"Oslo\"}"}}]},"finish_reason":"tool_calls"}]}"#;
const OPENAI_ANSWER: &str = r#"{"id":"b","object":"chat.completion","created":1,"model":"tiny","choices":[{"index":0,"message":{"role":"assistant","content":"Cold."},"finish_reason":"stop"}]}"#;
const OLLAMA_CALL: &str = r#"{"model":"tiny","created_at":"2026-01-01T00:00:00Z","message":{"role":"assistant","content":"","tool_calls":[{"function":{"name":"weather","arguments":{"city":"Oslo"}}}]},"done":true,"done_reason":"stop"}"#;
const OLLAMA_ANSWER: &str = r#"{"model":"tiny","created_at":"2026-01-01T00:00:00Z","message":{"role":"assistant","content":"Cold."},"done":true,"done_reason":"stop"}"#;

fn record(url: &str, provider: ProviderId, openai: bool) -> DiscoveredModel {
    let mut record = DiscoveredModel::at(url, "tiny").expect("record");
    record.endpoint = record.endpoint.with_provider(provider);
    if openai {
        record.endpoint.openai_base_url =
            Some(Url::parse(&format!("{url}/v1")).expect("openai url"));
    }
    record
}

fn weather_tool() -> ToolSpec {
    ToolSpec::new(
        "weather",
        "Get the weather",
        json!({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}),
    )
}

async fn round_trip(
    provider: ProviderId,
    openai: bool,
    route: &str,
    first: &str,
    second: &str,
    choice: Option<ToolChoice>,
) -> (Vec<Value>, String) {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path(route))
        .respond_with(ResponseTemplate::new(200).set_body_raw(first, "application/json"))
        .up_to_n_times(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path(route))
        .respond_with(ResponseTemplate::new(200).set_body_raw(second, "application/json"))
        .mount(&server)
        .await;
    let client = chat_model(&record(&server.uri(), provider, openai), None).expect("client");

    let mut request =
        ChatRequest::new(vec![Message::human("weather in Oslo?")]).tool(weather_tool());
    if let Some(choice) = choice {
        request = request.tool_choice(choice);
    }
    let reply = client.chat(request.clone()).await.expect("first reply");
    let call = reply.tool_calls().first().expect("a tool call").clone();
    assert_eq!(call.name, "weather");
    let args: Weather = client.tool_arguments(&call).expect("arguments");
    assert_eq!(
        args,
        Weather {
            city: "Oslo".to_owned()
        }
    );

    let follow_up = request
        .message(reply.message.clone())
        .message(Message::tool(&call, ToolOutput::text("-3 C")));
    let answer = client.chat(follow_up).await.expect("second reply");
    let sent = server
        .received_requests()
        .await
        .expect("recorded")
        .iter()
        .map(|r| serde_json::from_slice(&r.body).expect("json body"))
        .collect();
    (sent, answer.text().to_owned())
}

#[tokio::test]
async fn openai_round_trip_replays_the_call_and_its_result() {
    let (sent, answer) = round_trip(
        ProviderId::VLLM,
        true,
        "/v1/chat/completions",
        OPENAI_CALL,
        OPENAI_ANSWER,
        Some(ToolChoice::Required),
    )
    .await;
    assert_eq!(answer, "Cold.");
    assert_eq!(sent[0]["tools"][0]["function"]["name"], "weather");
    assert_eq!(sent[0]["tool_choice"], "required");
    let messages = sent[1]["messages"].as_array().expect("messages");
    let roles: Vec<_> = messages
        .iter()
        .map(|m| m["role"].as_str().expect("role"))
        .collect();
    assert_eq!(roles, ["user", "assistant", "tool"]);
    assert_eq!(messages[1]["tool_calls"][0]["id"], "call_7");
    assert_eq!(messages[2]["tool_call_id"], "call_7");
    assert!(messages[2]["content"].to_string().contains("-3 C"));
}

#[tokio::test]
async fn ollama_round_trip_replays_the_call_and_its_result() {
    let (sent, answer) = round_trip(
        ProviderId::OLLAMA,
        false,
        "/api/chat",
        OLLAMA_CALL,
        OLLAMA_ANSWER,
        None,
    )
    .await;
    assert_eq!(answer, "Cold.");
    assert_eq!(sent[0]["tools"][0]["function"]["name"], "weather");
    let messages = sent[1]["messages"].as_array().expect("messages");
    let roles: Vec<_> = messages
        .iter()
        .map(|m| m["role"].as_str().expect("role"))
        .collect();
    assert_eq!(roles, ["user", "assistant", "tool"]);
    assert_eq!(messages[1]["tool_calls"][0]["function"]["name"], "weather");
    assert_eq!(messages[2]["tool_name"], "weather");
    assert!(
        messages[2]["content"]
            .as_str()
            .expect("content")
            .contains("-3 C")
    );
}
