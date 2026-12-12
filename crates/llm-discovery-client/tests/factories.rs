//! The chat and embedding factories through the public API: dispatch, the key's origin, and a unary call
//! against a local server (step 2.3a-1). Responses are the placeholder text-only mapping until 2.3a-2.

#![allow(clippy::expect_used)] // test helpers outside `#[test]` fns

use llm_discovery_client::{
    ApiKey, ClientError, ClientOptions, DiscoveredModel, NoEndpointReason, Protocol, ProviderId,
    Url, chat_model, chat_model_with, embedding_model,
};
use wiremock::matchers::{header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

const CANARY: &str = "s3cr3t-canary-0123456789";

const OLLAMA_REPLY: &str = r#"{"model":"tiny","created_at":"2026-01-01T00:00:00Z","message":{"role":"assistant","content":"hello"},"done":true,"done_reason":"stop","prompt_eval_count":3,"eval_count":2}"#;

const OPENAI_REPLY: &str = r#"{"id":"c1","object":"chat.completion","created":1,"model":"tiny","choices":[{"index":0,"message":{"role":"assistant","content":"hello"},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}"#;

fn record(url: &str, provider: ProviderId) -> DiscoveredModel {
    let mut record = DiscoveredModel::at(url, "tiny").expect("record");
    record.endpoint = record.endpoint.with_provider(provider);
    record
}

#[tokio::test]
async fn an_ollama_record_chats_natively_with_the_key_on_the_request_origin() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/api/chat"))
        .and(header("authorization", format!("Bearer {CANARY}").as_str()))
        .respond_with(ResponseTemplate::new(200).set_body_raw(OLLAMA_REPLY, "application/json"))
        .expect(1)
        .mount(&server)
        .await;
    let client = chat_model(
        &record(&server.uri(), ProviderId::OLLAMA),
        Some(ApiKey::new(CANARY).expect("key")),
    )
    .expect("client");
    assert_eq!(client.protocol(), Protocol::OllamaNative);
    assert_eq!(client.provider(), Some(&ProviderId::OLLAMA));
    let reply = client.chat("hi").await.expect("a reply");
    assert_eq!(reply.text(), "hello");
}

#[tokio::test]
async fn an_openai_compatible_record_uses_openai_base_url_even_on_another_origin() {
    // No same-origin rule between the two URLs (D25): the key goes to the origin requests go to.
    let discovery = MockServer::start().await;
    let gateway = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(header("authorization", format!("Bearer {CANARY}").as_str()))
        .respond_with(ResponseTemplate::new(200).set_body_raw(OPENAI_REPLY, "application/json"))
        .expect(1)
        .mount(&gateway)
        .await;
    let mut record = record(&discovery.uri(), ProviderId::VLLM);
    record.endpoint.openai_base_url =
        Some(Url::parse(&format!("{}/v1", gateway.uri())).expect("url"));
    let client = chat_model(&record, Some(ApiKey::new(CANARY).expect("key"))).expect("client");
    assert_eq!(client.protocol(), Protocol::OpenAiCompatible);
    assert_eq!(client.chat("hi").await.expect("reply").text(), "hello");
    assert!(
        discovery
            .received_requests()
            .await
            .expect("recorded")
            .is_empty(),
        "nothing goes to the discovery origin"
    );
}

#[tokio::test]
async fn with_model_rebinds_the_model_id_on_the_same_transport() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/api/chat"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(OLLAMA_REPLY, "application/json"))
        .mount(&server)
        .await;
    let client = chat_model(&record(&server.uri(), ProviderId::OLLAMA), None).expect("client");
    let other = client.with_model("other");
    other.chat("hi").await.expect("reply");
    let seen = server.received_requests().await.expect("recorded");
    let body: serde_json::Value = serde_json::from_slice(&seen[0].body).expect("json");
    assert_eq!(body["model"], "other");
}

#[test]
fn a_record_with_no_openai_base_url_is_refused_with_its_reason() {
    let record = DiscoveredModel::at("http://127.0.0.1:9", "tiny").expect("record");
    let error = chat_model(&record, None).expect_err("refused");
    assert!(
        matches!(
            error,
            ClientError::NoUsableEndpoint {
                reason: NoEndpointReason::MissingOpenAiBaseUrl,
                ..
            }
        ),
        "{error:?}"
    );
}

#[test]
fn a_key_with_unverified_tls_is_refused_unless_allowed() {
    let record = record("https://127.0.0.1:9", ProviderId::OLLAMA);
    let key = || Some(ApiKey::new(CANARY).expect("key"));
    let options = ClientOptions::builder()
        .accept_invalid_certs(true)
        .build()
        .expect("options");
    let error = chat_model_with(&record, key(), &options).expect_err("refused");
    assert!(
        matches!(error, ClientError::KeyOverUnverifiedTls { .. }),
        "{error:?}"
    );
    assert!(!format!("{error} {error:?}").contains(CANARY));
    let allowed = ClientOptions::builder()
        .accept_invalid_certs(true)
        .send_key_over_unverified_tls(true)
        .build()
        .expect("options");
    chat_model_with(&record, key(), &allowed).expect("allowed");
}

#[test]
fn the_embedding_factory_resolves_the_same_way() {
    let ok = record("http://127.0.0.1:9", ProviderId::OLLAMA);
    embedding_model(&ok, None).expect("client");
    let bare = DiscoveredModel::at("http://127.0.0.1:9", "tiny").expect("record");
    assert!(matches!(
        embedding_model(&bare, None),
        Err(ClientError::NoUsableEndpoint { .. })
    ));
}

#[test]
fn the_clients_debug_never_shows_the_key_or_rig() {
    let client = chat_model(
        &record("http://127.0.0.1:9", ProviderId::OLLAMA),
        Some(ApiKey::new(CANARY).expect("key")),
    )
    .expect("client");
    let text = format!("{client:?}");
    assert!(
        !text.contains(CANARY) && !text.contains("rig_core") && !text.contains("Rig"),
        "{text}"
    );
}
