//! T11, the canary: a canary key and a canary prompt go through every call kind while a TRACE-level
//! subscriber records every event and span field in the process.
//!
//! - the key appears in no record at all (D31);
//! - the prompt appears only in records whose target is `rig_core::*` (the client itself logs no prompt);
//! - `Debug` of the clients and of an error holds neither the key nor the name of the backend library.
//!
//! One test, because `tracing` decides once per callsite whether it is enabled: a second test in this
//! process could run first without a subscriber and silence the callsites for the capture.

#![allow(clippy::expect_used)] // test helpers outside `#[test]` fns

use std::fmt::{self, Write as _};
use std::sync::{Arc, Mutex, PoisonError};

use llm_discovery_client::{
    ApiKey, ChatClient, ChatRequest, ClientError, DiscoveredModel, EmbeddingRequest, ProviderId,
    Url, chat_model, embedding_model,
};
use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Metadata, Subscriber};
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

const KEY: &str = "sk-canary-KEY-4f3a9c1d7b2e";
const PROMPT: &str = "PROMPT-canary-ZZ-7731";

/// Every event and span the process emits: `(target, level, rendered fields)`.
#[derive(Clone, Default)]
struct Capture(Arc<Mutex<Vec<(String, String, String)>>>);

struct Fields(String);

impl Visit for Fields {
    fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
        let _ = write!(self.0, "{}={value:?} ", field.name());
    }
}

impl Capture {
    fn push(&self, metadata: &Metadata<'_>, fields: String) {
        self.0.lock().unwrap_or_else(PoisonError::into_inner).push((
            metadata.target().to_owned(),
            metadata.level().to_string(),
            format!("{} {fields}", metadata.name()),
        ));
    }

    fn all(&self) -> Vec<(String, String, String)> {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl Subscriber for Capture {
    fn enabled(&self, _: &Metadata<'_>) -> bool {
        true
    }
    fn new_span(&self, attributes: &Attributes<'_>) -> Id {
        let mut fields = Fields(String::new());
        attributes.record(&mut fields);
        self.push(attributes.metadata(), fields.0);
        Id::from_u64(1)
    }
    fn record(&self, _: &Id, _: &Record<'_>) {}
    fn record_follows_from(&self, _: &Id, _: &Id) {}
    fn event(&self, event: &Event<'_>) {
        let mut fields = Fields(String::new());
        event.record(&mut fields);
        self.push(event.metadata(), fields.0);
    }
    fn enter(&self, _: &Id) {}
    fn exit(&self, _: &Id) {}
}

const CHAT_OK: &str = r#"{"id":"c","object":"chat.completion","created":1,"model":"tiny","choices":[{"index":0,"message":{"role":"assistant","content":"hello"},"finish_reason":"stop"}]}"#;
const EMBED_OK: &str = r#"{"object":"list","data":[{"object":"embedding","index":0,"embedding":[0.5,0.25]}],"model":"tiny"}"#;

fn sse(text: &str) -> String {
    format!(
        "data: {}\n\ndata: {}\n\ndata: [DONE]\n\n",
        serde_json::json!({"id":"c","object":"chat.completion.chunk","created":1,"model":"tiny",
            "choices":[{"index":0,"delta":{"content": text},"finish_reason":null}]}),
        serde_json::json!({"id":"c","object":"chat.completion.chunk","created":1,"model":"tiny",
            "choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}),
    )
}

fn record(server: &MockServer) -> DiscoveredModel {
    let mut record = DiscoveredModel::at(&server.uri(), "tiny").expect("a record");
    record.endpoint = record.endpoint.with_provider(ProviderId::VLLM);
    record.endpoint.openai_base_url =
        Some(Url::parse(&format!("{}/v1", server.uri())).expect("the OpenAI base URL"));
    record
}

fn key() -> ApiKey {
    ApiKey::new(KEY).expect("a usable key")
}

#[tokio::test]
async fn the_key_is_never_logged_and_the_prompt_only_by_rig() {
    let capture = Capture::default();
    tracing::subscriber::set_global_default(capture.clone()).expect("the only subscriber");

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/embeddings"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(EMBED_OK, "application/json"))
        .mount(&server)
        .await;
    // The first chat call is unary, the second streamed, the third fails and echoes the key and the prompt.
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(CHAT_OK, "application/json"))
        .up_to_n_times(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(sse("hi"), "text/event-stream"))
        .up_to_n_times(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(400).set_body_string(format!(
            r#"{{"error":{{"message":"bad request: {KEY} and {PROMPT}"}}}}"#
        )))
        .mount(&server)
        .await;

    let chat: ChatClient = chat_model(&record(&server), Some(key())).expect("a chat client");
    let embedder = embedding_model(&record(&server), Some(key())).expect("an embedding client");

    chat.chat(ChatRequest::from(PROMPT)).await.expect("a reply");
    chat.stream(ChatRequest::from(PROMPT))
        .collect_response()
        .await
        .expect("a streamed reply");
    let failure: ClientError = chat
        .chat(ChatRequest::from(PROMPT))
        .await
        .expect_err("the third call fails");
    embedder
        .embed(EmbeddingRequest::new(vec![PROMPT.to_owned()]))
        .await
        .expect("vectors");

    // Debug of the clients and of the error.
    let mut shown = String::new();
    write!(shown, "{chat:?} {embedder:?} {failure:?} {failure}").expect("write");
    assert!(
        !shown.contains(KEY),
        "the key is in a Debug or Display: {shown}"
    );
    for backend in ["rig_core", "rig::", "Rig"] {
        assert!(
            !format!("{chat:?} {embedder:?}").contains(backend),
            "{backend} shows in a client's Debug"
        );
    }

    // The records. wiremock's own server logs are the test harness, not the client under test.
    let records = capture.all();
    assert!(!records.is_empty(), "the subscriber saw nothing");
    let client_records = records
        .iter()
        .filter(|(target, _, _)| !target.starts_with("wiremock"))
        .collect::<Vec<_>>();
    assert!(
        client_records
            .iter()
            .any(|(target, _, _)| target.starts_with("llm_discovery_client")),
        "the client logged nothing, so this test would pass for any reason"
    );
    for (target, level, text) in &client_records {
        assert!(
            !text.contains(KEY),
            "the key is in a {level} record of {target}: {text}"
        );
        if !target.starts_with("rig") {
            assert!(
                !text.contains(PROMPT),
                "the prompt is in a {level} record of {target}: {text}"
            );
        }
    }
}
