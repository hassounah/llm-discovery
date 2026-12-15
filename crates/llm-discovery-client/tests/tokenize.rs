//! A-5: `count_tokens` against wiremock servers, one wire per provider (3.4-A1 to A4).

#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::sync::Arc;

use llm_discovery_client::mock::MockChatModel;
use llm_discovery_client::{
    ApiKey, ChatClient, ChatModel, ChatRequest, ClientOptions, DiscoveredModel, Message, Protocol,
    ProviderId, TokenCount, chat_model_with,
};
use serde_json::json;
use wiremock::matchers::{body_json, header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

const KEY: &str = "sk-tokenize-KEY-91ac03e7d5";

fn client(server: &MockServer, provider: ProviderId, options: &ClientOptions) -> ChatClient {
    let mut record = DiscoveredModel::at(&server.uri(), "tiny").expect("a record");
    record.endpoint = record.endpoint.with_provider(provider);
    let key = ApiKey::new(KEY).expect("a key");
    chat_model_with(&record, Some(key), options).expect("a client")
}

fn request() -> ChatRequest {
    ChatRequest::new(vec![Message::human("hello world")])
}

#[tokio::test]
async fn llama_cpp_posts_content_and_counts_the_ids() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/tokenize"))
        .and(header("authorization", format!("Bearer {KEY}").as_str()))
        .and(body_json(json!({"content": "hello world\n"})))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"tokens": [1, 2, 3]})))
        .expect(1)
        .mount(&server)
        .await;
    let c = client(&server, ProviderId::LLAMA_CPP, &ClientOptions::default());
    let got = c.count_tokens(request()).await.expect("a count");
    assert_eq!(got, Some(TokenCount::new(3, false)));
}

#[tokio::test]
async fn vllm_and_sglang_post_model_and_prompt_and_read_count() {
    for provider in [ProviderId::VLLM, ProviderId::SGLANG] {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/tokenize"))
            .and(body_json(
                json!({"model": "tiny", "prompt": "hello world\n"}),
            ))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(json!({"count": 7, "max_model_len": 4096, "tokens": [1, 2]})),
            )
            .expect(1)
            .mount(&server)
            .await;
        let c = client(&server, provider.clone(), &ClientOptions::default());
        let got = c.count_tokens(request()).await.expect("a count");
        assert_eq!(got, Some(TokenCount::new(7, false)), "{provider:?}");
    }
}

#[tokio::test]
async fn a_reply_with_only_tokens_uses_their_length() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/tokenize"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"tokens": [5, 6, 7, 8]})))
        .mount(&server)
        .await;
    let c = client(&server, ProviderId::VLLM, &ClientOptions::default());
    assert_eq!(
        c.count_tokens(request()).await.expect("a count"),
        Some(TokenCount::new(4, false))
    );
}

#[tokio::test]
async fn a_reply_with_neither_field_is_a_decode_error() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/tokenize"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"other": 1})))
        .mount(&server)
        .await;
    let c = client(&server, ProviderId::VLLM, &ClientOptions::default());
    c.count_tokens(request()).await.expect_err("a decode error");
}

#[tokio::test]
async fn a_404_405_or_501_is_none() {
    for status in [404, 405, 501] {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/tokenize"))
            .respond_with(ResponseTemplate::new(status))
            .expect(1)
            .mount(&server)
            .await;
        let c = client(&server, ProviderId::LLAMA_CPP, &ClientOptions::default());
        assert_eq!(
            c.count_tokens(request()).await.expect("ok"),
            None,
            "{status}"
        );
    }
}

#[tokio::test]
async fn a_500_that_echoes_the_key_is_an_error_without_the_key() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/tokenize"))
        .respond_with(
            ResponseTemplate::new(500).set_body_string(format!("boom, you sent Bearer {KEY}")),
        )
        .mount(&server)
        .await;
    let c = client(&server, ProviderId::VLLM, &ClientOptions::default());
    let err = c.count_tokens(request()).await.expect_err("an error");
    let shown = format!("{err} {err:?}");
    assert!(!shown.contains(KEY), "{shown}");
    assert!(!shown.contains("91ac03e7d5"), "{shown}");
}

/// 3.4 L-4: the transport reads a non-2xx body only up to 64 KiB and stops without an error, so a hostile server
/// cannot make a failed tokenize call cost memory or an oversized message; the reply is still the status error.
#[tokio::test]
async fn an_oversized_error_body_is_cut_and_still_the_status_error() {
    let server = MockServer::start().await;
    let huge = format!("{KEY} {}", "x".repeat(5 * 1024 * 1024));
    Mock::given(method("POST"))
        .and(path("/tokenize"))
        .respond_with(ResponseTemplate::new(500).set_body_string(huge.clone()))
        .mount(&server)
        .await;
    let c = client(&server, ProviderId::VLLM, &ClientOptions::default());
    let err = c.count_tokens(request()).await.expect_err("an error");
    let shown = format!("{err} {err:?}");
    assert!(shown.len() < 128 * 1024, "{} bytes", shown.len());
    assert!(!shown.contains(KEY), "the key is scrubbed");

    // an oversized body on a 404 is still "no tokenize route"
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/tokenize"))
        .respond_with(ResponseTemplate::new(404).set_body_string(huge))
        .mount(&server)
        .await;
    let c = client(&server, ProviderId::LLAMA_CPP, &ClientOptions::default());
    assert_eq!(c.count_tokens(request()).await.expect("ok"), None);
}

#[tokio::test]
async fn the_request_goes_only_to_the_bound_origin() {
    let bound = MockServer::start().await;
    let other = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/tokenize"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"count": 2})))
        .mount(&bound)
        .await;
    // The other server answers anything: if it were reached it would be seen below.
    Mock::given(wiremock::matchers::any())
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"count": 99})))
        .mount(&other)
        .await;
    let c = client(&bound, ProviderId::VLLM, &ClientOptions::default());
    let got = c.count_tokens(request()).await.expect("a count");
    assert_eq!(got, Some(TokenCount::new(2, false)));
    let seen = bound.received_requests().await.expect("recorded");
    assert_eq!(seen.len(), 1);
    // the Host header carries the host and port the client dialled
    let host = seen[0]
        .headers
        .get("host")
        .expect("a host header")
        .to_str()
        .expect("text");
    let bound_addr = bound.address();
    assert_eq!(host, format!("{}:{}", bound_addr.ip(), bound_addr.port()));
    assert!(
        other
            .received_requests()
            .await
            .expect("recorded")
            .is_empty()
    );
}

#[tokio::test]
async fn an_unknown_provider_and_ollama_native_are_none_without_a_request() {
    let server = MockServer::start().await;
    Mock::given(wiremock::matchers::any())
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"count": 1})))
        .mount(&server)
        .await;
    let c = client(&server, ProviderId::LM_STUDIO, &ClientOptions::default());
    assert_eq!(c.count_tokens(request()).await.expect("ok"), None);
    // Ollama has no tokenize route this crate could verify (K12), so it is `Ok(None)` too.
    let native = ClientOptions::builder()
        .protocol(Protocol::OllamaNative)
        .build()
        .expect("options");
    let c = client(&server, ProviderId::OLLAMA, &native);
    assert_eq!(c.count_tokens(request()).await.expect("ok"), None);
    assert!(
        server
            .received_requests()
            .await
            .expect("recorded")
            .is_empty()
    );
}

#[tokio::test]
async fn arc_box_and_ref_forward_count_tokens_to_the_wire() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/tokenize"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"count": 11})))
        .expect(3)
        .mount(&server)
        .await;
    let c = client(&server, ProviderId::VLLM, &ClientOptions::default());
    let want = Some(TokenCount::new(11, false));
    let arc: Arc<dyn ChatModel> = Arc::new(c.clone());
    let boxed: Box<dyn ChatModel> = Box::new(c.clone());
    assert_eq!(arc.count_tokens(&request()).await.expect("arc"), want);
    assert_eq!(boxed.count_tokens(&request()).await.expect("box"), want);
    let by_ref: &dyn ChatModel = &&c;
    assert_eq!(by_ref.count_tokens(&request()).await.expect("ref"), want);
}

#[tokio::test]
async fn the_mock_answers_what_it_was_given() {
    let none = MockChatModel::new("m");
    assert_eq!(none.count_tokens(&request()).await.expect("ok"), None);
    let some = MockChatModel::new("m").with_token_count(Some(42));
    assert_eq!(
        some.count_tokens(&request()).await.expect("ok"),
        Some(TokenCount::new(42, false))
    );
    assert!(some.requests().is_empty(), "a count is not a request");
}

#[test]
fn the_wrapping_docs_list_count_tokens() {
    let src = include_str!("../src/chat.rs");
    assert!(src.contains("`scrub_server_text`,\n/// `describe` and `count_tokens`"));
}
