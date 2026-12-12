//! The walking skeleton (step 2.2b): rig's chat wires sending through the crate's own transport.
//!
//! Four calls against wiremock (Ollama native and OpenAI-compatible, each unary and streamed), then the
//! transport errors coming back out of rig by downcast (F3): `Redirect`, `TooLarge` and `Stalled`.
//!
//! Run serially: `cargo test -p llm-discovery-client --lib backend::rig -- --test-threads=1`.

use std::time::Duration;

use futures_util::StreamExt;
use rig_core::completion::CompletionRequest;
use rig_core::driver::DynModel;
use rig_core::error::ProviderError;
use rig_core::http_client::{Error as HttpError, HttpClientExt};
use rig_core::operation::Completion;
use rig_core::streaming::{Item, StreamEvent};
use url::Url;
use wiremock::matchers::{header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

use super::chat;
use crate::dispatch::Target;
use crate::key::ApiKey;
use crate::options::{ClientOptions, ClientOptionsBuilder, Protocol};
use crate::transport::{Phase, Transport, TransportError};

const CANARY: &str = "s3cr3t-canary";

fn options(f: impl FnOnce(ClientOptionsBuilder) -> ClientOptionsBuilder) -> ClientOptions {
    f(ClientOptions::builder()).build().expect("options")
}

/// A chat model for `protocol` against `server`, with the key `CANARY`.
fn model(server: &MockServer, protocol: Protocol, options: &ClientOptions) -> DynModel<Completion> {
    let base = match protocol {
        Protocol::OllamaNative => server.uri(),
        _ => format!("{}/v1", server.uri()),
    };
    let origin = Url::parse(&server.uri()).expect("url").origin();
    let key = ApiKey::new(CANARY).expect("key");
    let transport = Transport::new(origin.clone(), Some(&key), options).expect("transport");
    let origin_url = Url::parse(&server.uri()).expect("url");
    let target = Target {
        protocol,
        provider: None,
        origin,
        origin_url,
        base,
        model: "tiny".to_owned(),
    };
    chat(&target, transport)
}

fn request() -> CompletionRequest {
    CompletionRequest::new("say hi")
}

const OLLAMA_REPLY: &str = r#"{"model":"tiny","created_at":"2026-01-01T00:00:00Z","message":{"role":"assistant","content":"hello"},"done":true,"done_reason":"stop","prompt_eval_count":3,"eval_count":2}"#;

const OLLAMA_STREAM: &str = concat!(
    r#"{"model":"tiny","created_at":"2026-01-01T00:00:00Z","message":{"role":"assistant","content":"hel"},"done":false}"#,
    "\n",
    r#"{"model":"tiny","created_at":"2026-01-01T00:00:00Z","message":{"role":"assistant","content":"lo"},"done":false}"#,
    "\n",
    r#"{"model":"tiny","created_at":"2026-01-01T00:00:01Z","message":{"role":"assistant","content":""},"done":true,"done_reason":"stop","prompt_eval_count":3,"eval_count":2}"#,
    "\n",
);

const OPENAI_REPLY: &str = r#"{"id":"c1","object":"chat.completion","created":1,"model":"tiny","choices":[{"index":0,"message":{"role":"assistant","content":"hello"},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}"#;

const OPENAI_STREAM: &str = concat!(
    r#"data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"tiny","choices":[{"index":0,"delta":{"role":"assistant","content":"hel"},"finish_reason":null}]}"#,
    "\n\n",
    r#"data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"tiny","choices":[{"index":0,"delta":{"content":"lo"},"finish_reason":null}]}"#,
    "\n\n",
    r#"data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"tiny","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#,
    "\n\n",
    "data: [DONE]\n\n",
);

/// The text of every `Text` event of a streamed reply, in order.
// rig's error type is large; a test helper may return it as is.
#[allow(clippy::result_large_err)]
async fn streamed_text(model: &DynModel<Completion>) -> Result<String, ProviderError> {
    let mut stream = model.stream(request())?;
    let mut text = String::new();
    while let Some(item) = stream.next().await {
        if let Item::Event(StreamEvent::Text { text: piece, .. }) = item? {
            text.push_str(&piece);
        }
    }
    Ok(text)
}

/// The transport error a rig failure carries, recovered by downcast (F3).
fn transport_error(error: &ProviderError) -> &TransportError {
    let ProviderError::Http(http) = error else {
        panic!("expected ProviderError::Http, got {error:?}");
    };
    let (HttpError::Transient(inner) | HttpError::Permanent(inner)) = &**http else {
        panic!("expected a boxed transport error, got {http:?}");
    };
    inner
        .downcast_ref::<TransportError>()
        .unwrap_or_else(|| panic!("not a TransportError: {inner:?}"))
}

#[tokio::test]
async fn ollama_native_unary() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/api/chat"))
        .and(header("authorization", format!("Bearer {CANARY}").as_str()))
        .respond_with(ResponseTemplate::new(200).set_body_raw(OLLAMA_REPLY, "application/json"))
        .expect(1)
        .mount(&server)
        .await;
    let m = model(&server, Protocol::OllamaNative, &ClientOptions::default());
    let reply = m.call(request()).await.expect("a reply");
    assert_eq!(reply.text(), "hello");
}

#[tokio::test]
async fn ollama_native_streamed() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/api/chat"))
        .respond_with(
            ResponseTemplate::new(200).set_body_raw(OLLAMA_STREAM, "application/x-ndjson"),
        )
        .expect(1)
        .mount(&server)
        .await;
    let m = model(&server, Protocol::OllamaNative, &ClientOptions::default());
    assert_eq!(streamed_text(&m).await.expect("a stream"), "hello");
}

#[tokio::test]
async fn openai_compatible_unary() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(header("authorization", format!("Bearer {CANARY}").as_str()))
        .respond_with(ResponseTemplate::new(200).set_body_raw(OPENAI_REPLY, "application/json"))
        .expect(1)
        .mount(&server)
        .await;
    let m = model(
        &server,
        Protocol::OpenAiCompatible,
        &ClientOptions::default(),
    );
    let reply = m.call(request()).await.expect("a reply");
    assert_eq!(reply.text(), "hello");
}

#[tokio::test]
async fn openai_compatible_streamed() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(OPENAI_STREAM, "text/event-stream"))
        .expect(1)
        .mount(&server)
        .await;
    let m = model(
        &server,
        Protocol::OpenAiCompatible,
        &ClientOptions::default(),
    );
    assert_eq!(streamed_text(&m).await.expect("a stream"), "hello");
}

#[tokio::test]
async fn a_redirect_comes_back_through_rig_as_a_downcastable_transport_error() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(
            ResponseTemplate::new(302).insert_header("location", "http://elsewhere.invalid/x"),
        )
        .mount(&server)
        .await;
    let m = model(
        &server,
        Protocol::OpenAiCompatible,
        &ClientOptions::default(),
    );
    let error = m.call(request()).await.expect_err("a redirect fails");
    assert!(
        matches!(
            transport_error(&error),
            TransportError::Redirect { status: 302 }
        ),
        "{error:?}"
    );
    // The `Location` is never kept.
    assert!(!format!("{error:?}").contains("elsewhere"), "{error:?}");
    let error = streamed_text(&m).await.expect_err("a redirect fails");
    assert!(
        matches!(
            transport_error(&error),
            TransportError::Redirect { status: 302 }
        ),
        "{error:?}"
    );
}

#[tokio::test]
async fn a_unary_body_over_the_limit_is_too_large() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(OPENAI_REPLY, "application/json"))
        .mount(&server)
        .await;
    let options = options(|b| b.max_response_bytes(100));
    let m = model(&server, Protocol::OpenAiCompatible, &options);
    let error = m.call(request()).await.expect_err("too large");
    assert!(
        matches!(
            transport_error(&error),
            TransportError::TooLarge { limit: 100, .. }
        ),
        "{error:?}"
    );
}

#[tokio::test]
async fn a_stream_over_the_limit_is_too_large() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(OPENAI_STREAM, "text/event-stream"))
        .mount(&server)
        .await;
    let options = options(|b| b.max_stream_bytes(150));
    let m = model(&server, Protocol::OpenAiCompatible, &options);
    let error = streamed_text(&m).await.expect_err("too large");
    assert!(
        matches!(
            transport_error(&error),
            TransportError::TooLarge { what: "stream", .. }
        ),
        "{error:?}"
    );
}

#[tokio::test]
async fn a_server_that_never_answers_is_a_first_byte_stall_on_both_paths() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_raw(OPENAI_REPLY, "application/json")
                .set_delay(Duration::from_millis(3000)),
        )
        .mount(&server)
        .await;
    let options = options(|b| b.first_byte_timeout(Some(Duration::from_millis(300))));
    let m = model(&server, Protocol::OpenAiCompatible, &options);
    let error = m.call(request()).await.expect_err("a stall");
    assert!(
        matches!(
            transport_error(&error),
            TransportError::Stalled {
                phase: Phase::FirstByte,
                ..
            }
        ),
        "{error:?}"
    );
    let error = streamed_text(&m).await.expect_err("a stall");
    assert!(
        matches!(
            transport_error(&error),
            TransportError::Stalled {
                phase: Phase::FirstByte,
                ..
            }
        ),
        "{error:?}"
    );
}

#[tokio::test]
async fn an_error_status_keeps_its_status_and_a_bounded_body() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(500).set_body_string("x".repeat(200 * 1024)))
        .mount(&server)
        .await;
    let m = model(
        &server,
        Protocol::OpenAiCompatible,
        &ClientOptions::default(),
    );
    let error = m.call(request()).await.expect_err("a 500");
    let text = format!("{error:?}");
    assert!(
        text.len() < 128 * 1024,
        "the error body is capped, got {} bytes",
        text.len()
    );
}

#[tokio::test]
async fn a_streamed_error_status_is_a_provider_reply_and_multipart_is_refused() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(429).set_body_string("slow down"))
        .mount(&server)
        .await;
    let m = model(
        &server,
        Protocol::OpenAiCompatible,
        &ClientOptions::default(),
    );
    let error = streamed_text(&m).await.expect_err("a 429");
    assert!(format!("{error:?}").contains("429"), "{error:?}");

    let origin = Url::parse(&server.uri()).expect("url").origin();
    let transport = Transport::new(origin, None, &ClientOptions::default()).expect("transport");
    let req = rig_core::http_client::Request::post(server.uri())
        .body(rig_core::http_client::MultipartForm::new())
        .expect("request");
    let error = HttpClientExt::send_multipart(&transport, req)
        .await
        .err()
        .expect("refused");
    let HttpError::Permanent(inner) = &error else {
        panic!("expected Permanent, got {error:?}");
    };
    assert!(matches!(
        inner.downcast_ref::<TransportError>(),
        Some(TransportError::InvalidRequest { .. })
    ));
}
