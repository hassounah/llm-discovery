//! T9: structured output. The schema goes out in the form each wire takes, the reply decodes to the
//! caller's type, and a reply that is not that type is a `StructuredOutput` error that keeps the raw text.
//! The derived-schema cases run only with the `schemars` feature.

#![allow(clippy::expect_used)] // test helpers outside `#[test]` fns

use llm_discovery_client::{
    ChatModelExt, ChatRequest, ClientError, DiscoveredModel, JsonSchemaFormat, Message, ProviderId,
    Url, chat_model,
};
use serde::Deserialize;
use serde_json::{Value, json};
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

#[derive(Debug, Deserialize, PartialEq)]
struct Person {
    name: String,
    age: u32,
}

fn openai_reply(content: &str) -> String {
    json!({"id":"a","object":"chat.completion","created":1,"model":"tiny","choices":[{"index":0,
        "message":{"role":"assistant","content":content},"finish_reason":"stop"}]})
    .to_string()
}

fn ollama_reply(content: &str) -> String {
    json!({"model":"tiny","created_at":"2026-01-01T00:00:00Z",
        "message":{"role":"assistant","content":content},"done":true,"done_reason":"stop"})
    .to_string()
}

fn schema() -> Value {
    json!({"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"}},
        "required":["name","age"]})
}

fn record(url: &str, provider: ProviderId, openai: bool) -> DiscoveredModel {
    let mut record = DiscoveredModel::at(url, "tiny").expect("record");
    record.endpoint = record.endpoint.with_provider(provider);
    if openai {
        record.endpoint.openai_base_url =
            Some(Url::parse(&format!("{url}/v1")).expect("openai url"));
    }
    record
}

async fn serve(route: &str, body: String) -> MockServer {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path(route))
        .respond_with(ResponseTemplate::new(200).set_body_raw(body, "application/json"))
        .mount(&server)
        .await;
    server
}

async fn sent(server: &MockServer) -> Value {
    let received = server.received_requests().await.expect("recorded");
    serde_json::from_slice(&received.first().expect("a request").body).expect("json")
}

#[tokio::test]
async fn openai_structured_sends_a_non_strict_response_format_and_decodes() {
    let server = serve(
        "/v1/chat/completions",
        openai_reply(r#"{"name":"Ada","age":36}"#),
    )
    .await;
    let client = chat_model(&record(&server.uri(), ProviderId::VLLM, true), None).expect("client");
    let person: Person = client
        .structured(ChatRequest::new(vec![Message::human("who?")]), schema())
        .await
        .expect("a person");
    assert_eq!(
        person,
        Person {
            name: "Ada".to_owned(),
            age: 36
        }
    );
    let body = sent(&server).await;
    assert_eq!(body["response_format"]["type"], "json_schema");
    assert_eq!(body["response_format"]["json_schema"]["name"], "response");
    assert_eq!(body["response_format"]["json_schema"]["strict"], false);
    assert_eq!(body["response_format"]["json_schema"]["schema"], schema());
}

#[tokio::test]
async fn ollama_structured_sends_the_schema_as_format() {
    let server = serve("/api/chat", ollama_reply(r#"{"name":"Ada","age":36}"#)).await;
    let client =
        chat_model(&record(&server.uri(), ProviderId::OLLAMA, false), None).expect("client");
    let person: Person = client
        .structured(ChatRequest::new(vec![Message::human("who?")]), schema())
        .await
        .expect("a person");
    assert_eq!(person.name, "Ada");
    assert_eq!(sent(&server).await["format"], schema());
}

#[tokio::test]
async fn a_reply_that_is_not_the_type_keeps_the_raw_text_in_the_error() {
    let server = serve("/v1/chat/completions", openai_reply("not json at all")).await;
    let client = chat_model(&record(&server.uri(), ProviderId::VLLM, true), None).expect("client");
    let error = client
        .structured::<Person>(ChatRequest::new(vec![Message::human("who?")]), schema())
        .await
        .expect_err("not a person");
    match error {
        ClientError::StructuredOutput { raw, .. } => assert_eq!(raw, "not json at all"),
        other => panic!("expected StructuredOutput, got {other:?}"),
    }
}

#[tokio::test]
async fn an_explicit_json_schema_request_decodes_with_parse_json() {
    let server = serve(
        "/v1/chat/completions",
        openai_reply(r#"{"name":"Bo","age":7}"#),
    )
    .await;
    let client = chat_model(&record(&server.uri(), ProviderId::VLLM, true), None).expect("client");
    let request = ChatRequest::new(vec![Message::human("who?")])
        .json_schema(JsonSchemaFormat::new(schema()).name("person").strict(true));
    let person: Person = client
        .chat(request)
        .await
        .expect("reply")
        .parse_json()
        .expect("a person");
    assert_eq!(person.age, 7);
    let body = sent(&server).await;
    assert_eq!(body["response_format"]["json_schema"]["name"], "person");
    assert_eq!(body["response_format"]["json_schema"]["strict"], true);
}

#[cfg(feature = "schemars")]
mod derived {
    use super::*;
    use llm_discovery_client::schemars::JsonSchema;

    #[derive(Debug, Deserialize, PartialEq, JsonSchema)]
    #[schemars(crate = "llm_discovery_client::schemars")]
    struct Typed {
        name: String,
        age: u32,
    }

    #[tokio::test]
    async fn structured_typed_sends_the_derived_schema_and_decodes() {
        let server = serve(
            "/v1/chat/completions",
            openai_reply(r#"{"name":"Ada","age":36}"#),
        )
        .await;
        let client =
            chat_model(&record(&server.uri(), ProviderId::VLLM, true), None).expect("client");
        let typed: Typed = client
            .structured_typed(ChatRequest::new(vec![Message::human("who?")]))
            .await
            .expect("typed");
        assert_eq!(
            typed,
            Typed {
                name: "Ada".to_owned(),
                age: 36
            }
        );
        let schema = &sent(&server).await["response_format"]["json_schema"]["schema"];
        assert_eq!(schema["type"], "object");
        assert!(schema["properties"]["name"].is_object());
        assert!(schema["required"].as_array().expect("required").len() == 2);
    }
}
