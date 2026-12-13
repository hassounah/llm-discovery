//! The live suite (T18, D63): chat, stream, a tool call, `json_schema` and embeddings against a real server.
//!
//! Every test is `#[ignore]`, so `cargo test` never runs one. They are for the nightly `live-llama` and
//! `live-ollama` jobs and for a hand run before a release:
//!
//! ```text
//! LLM_DISCOVERY_CLIENT_LIVE=http://127.0.0.1:8080 LLM_DISCOVERY_CLIENT_LIVE_MODEL=tiny \
//!   cargo test -p llm-discovery-client --locked --test live -- --ignored
//! ```
//!
//! Variables:
//! - `LLM_DISCOVERY_CLIENT_LIVE`: the server's base URL, without `/v1` (required);
//! - `LLM_DISCOVERY_CLIENT_LIVE_MODEL`: the chat model id (required);
//! - `LLM_DISCOVERY_CLIENT_LIVE_PROVIDER`: a provider id, default `llama_cpp` (use `ollama` for Ollama's
//!   native API);
//! - `LLM_DISCOVERY_CLIENT_LIVE_EMBED_MODEL`: an embedding model id; without it the embeddings test is
//!   skipped;
//! - `LLM_DISCOVERY_CLIENT_LIVE_EMBED_URL`: the base URL of the embedding server, default the chat server's;
//! - `LLM_DISCOVERY_CLIENT_LIVE_KEY`: an API key, when the server wants one. It is read into an `ApiKey`
//!   and never printed.
//!
//! Small models are unreliable, so the assertions are about the shape of what comes back (a reply, events
//! that end in `Done`, parseable JSON, a well-formed tool call or a stop), not about its content.

#![allow(clippy::expect_used)] // test helpers outside `#[test]` fns

use llm_discovery_client::ResponseFormat;
use llm_discovery_client::{
    ApiKey, ChatClient, ChatEvent, ChatRequest, DiscoveredModel, EmbeddingClient, EmbeddingRequest,
    FinishReason, Protocol, ProviderId, ToolChoice, ToolSpec, Url, chat_model, embedding_model,
};
use serde::Deserialize;
use serde_json::json;

const BASE: &str = "LLM_DISCOVERY_CLIENT_LIVE";
const MODEL: &str = "LLM_DISCOVERY_CLIENT_LIVE_MODEL";
const PROVIDER: &str = "LLM_DISCOVERY_CLIENT_LIVE_PROVIDER";
const EMBED_MODEL: &str = "LLM_DISCOVERY_CLIENT_LIVE_EMBED_MODEL";
const KEY: &str = "LLM_DISCOVERY_CLIENT_LIVE_KEY";
const EMBED_URL: &str = "LLM_DISCOVERY_CLIENT_LIVE_EMBED_URL";

fn required(name: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| panic!("set {name} to run the live suite"))
}

/// The record for `model` on the server named by the environment.
fn record(model: &str) -> DiscoveredModel {
    record_at(&required(BASE), model)
}

/// The record for `model` on the server at `base`.
fn record_at(base: &str, model: &str) -> DiscoveredModel {
    let provider = std::env::var(PROVIDER).unwrap_or_else(|_| "llama_cpp".to_owned());
    let provider: ProviderId = provider
        .parse()
        .unwrap_or_else(|_| panic!("{PROVIDER} is not a provider id"));
    let mut record = DiscoveredModel::at(base, model).expect("a usable base URL");
    record.endpoint = record.endpoint.with_provider(provider);
    record.endpoint.openai_base_url = Some(
        Url::parse(&format!("{}/v1", base.trim_end_matches('/'))).expect("the OpenAI base URL"),
    );
    record
}

/// The key from the environment, if one is set. Never printed.
fn key() -> Option<ApiKey> {
    ApiKey::from_env(KEY).expect("the live key variable holds a usable key")
}

fn chat_client() -> ChatClient {
    chat_model(&record(&required(MODEL)), key()).expect("a chat client")
}

fn embedding_client() -> Option<EmbeddingClient> {
    let Ok(model) = std::env::var(EMBED_MODEL) else {
        eprintln!("skipped: {EMBED_MODEL} is not set");
        return None;
    };
    let base = std::env::var(EMBED_URL).unwrap_or_else(|_| required(BASE));
    Some(embedding_model(&record_at(&base, &model), key()).expect("an embedding client"))
}

#[tokio::test]
#[ignore = "needs a live server: see the module docs"]
async fn chat_returns_a_reply() {
    let reply = chat_client()
        .chat(ChatRequest::from("Say hello in one short sentence.").max_tokens(64))
        .await
        .expect("a reply");
    assert!(!reply.text().trim().is_empty(), "the reply had no text");
    assert!(
        matches!(
            reply.finish_reason,
            FinishReason::Stop | FinishReason::Length
        ),
        "{:?}",
        reply.finish_reason
    );
}

#[tokio::test]
#[ignore = "needs a live server: see the module docs"]
async fn stream_ends_in_done_and_matches_its_deltas() {
    let client = chat_client();
    let mut stream = client.stream(ChatRequest::from("Count from one to five.").max_tokens(64));
    let mut text = String::new();
    let mut done = None;
    while let Some(event) = stream.next().await {
        match event.expect("no error in the stream") {
            ChatEvent::TextDelta(piece) => text.push_str(&piece),
            ChatEvent::Done(response) => done = Some(response),
            _ => {}
        }
    }
    let done = done.expect("the stream ended without Done");
    assert_eq!(done.text(), text, "Done holds exactly the streamed text");
    assert!(!text.trim().is_empty(), "the stream had no text");
}

#[tokio::test]
#[ignore = "needs a live server: see the module docs"]
async fn a_tool_call_is_well_formed_or_the_model_answers_in_text() {
    let client = chat_client();
    let tool = ToolSpec::new(
        "get_weather",
        "The current weather in a city.",
        json!({"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}),
    );
    let mut request = ChatRequest::from("What is the weather in Oslo? Use the tool.")
        .tool(tool)
        .max_tokens(128);
    if client.protocol() != Protocol::OllamaNative {
        request = request.tool_choice(ToolChoice::Required);
    }
    let reply = client.chat(request).await.expect("a reply");
    for call in reply.tool_calls() {
        assert_eq!(call.name, "get_weather");
        assert!(!call.id.is_empty() || client.protocol() == Protocol::OllamaNative);
        let args: serde_json::Value = call.arguments_as().expect("arguments are JSON");
        assert!(args.is_object(), "{args}");
    }
    assert!(
        !reply.tool_calls().is_empty() || !reply.text().trim().is_empty(),
        "neither a tool call nor text"
    );
}

#[derive(Debug, Deserialize)]
struct Person {
    name: String,
    age: i64,
}

#[tokio::test]
#[ignore = "needs a live server: see the module docs"]
async fn json_schema_gives_parseable_json() {
    // The bounds make the server's grammar close the string and the number, so even a model that
    // rambles fits well inside the token cap. Without them a tiny model can fill the cap inside `name`.
    let schema = json!({
        "type": "object",
        "properties": {
            "name": {"type": "string", "minLength": 1, "maxLength": 24},
            "age": {"type": "integer", "minimum": 0, "maximum": 120}
        },
        "required": ["name", "age"],
        "additionalProperties": false
    });
    // Greedy and seeded, so a failure reproduces on the next run.
    let request = ChatRequest::from("Invent a person: a name and an age. Reply with JSON only.")
        .response_format(ResponseFormat::json_schema(schema))
        .temperature(0.0)
        .seed(7)
        .max_tokens(128);
    let reply = chat_client().chat(request).await.expect("a reply");
    assert_ne!(
        reply.finish_reason,
        FinishReason::Length,
        "the reply was cut off at max_tokens: {:?}",
        reply.text()
    );
    let person: Person = reply
        .parse_json()
        .expect("the reply is JSON for the schema");
    assert!(!person.name.is_empty());
    // The model may invent any name and age; the schema promises the shape and the bounds.
    assert!((0..=120).contains(&person.age), "age {}", person.age);
}

#[tokio::test]
#[ignore = "needs a live server: see the module docs"]
async fn embeddings_have_one_vector_per_input_of_one_width() {
    let Some(client) = embedding_client() else {
        return;
    };
    let inputs = vec!["first text".to_owned(), "second text".to_owned()];
    let out = client
        .embed(EmbeddingRequest::new(inputs))
        .await
        .expect("vectors");
    assert_eq!(out.len(), 2);
    let width = out.dimensions().expect("a width");
    assert!(width > 0);
    assert!(out.iter().all(|v| v.len() == width));
}
