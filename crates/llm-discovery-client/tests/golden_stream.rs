//! Golden request bodies for streamed chat and embeddings (T5, S12; step 2.3b), and the embedding checks of
//! D53. Each test captures what the client put on the wire at a local wiremock server and snapshots it.
//!
//! Run: `cargo test -p llm-discovery-client --test golden_stream`.

#![allow(clippy::expect_used)] // test helpers outside `#[test]` fns

use llm_discovery_client::{
    ChatEvent, ChatRequest, ClientError, DiscoveredModel, EmbeddingClient, EmbeddingRequest,
    ProviderId, Url, chat_model, embedding_model,
};
use serde_json::{Value, json};
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn record(server: &MockServer, provider: ProviderId) -> DiscoveredModel {
    let mut record = DiscoveredModel::at(&server.uri(), "tiny").expect("record");
    record.endpoint = record.endpoint.with_provider(provider);
    record.endpoint.openai_base_url =
        Some(Url::parse(&format!("{}/v1", server.uri())).expect("url"));
    record
}

fn extra(value: &Value) -> serde_json::Map<String, Value> {
    value.as_object().expect("an object").clone()
}

async fn sent_body(server: &MockServer) -> Value {
    let seen = server.received_requests().await.expect("recorded");
    assert_eq!(seen.len(), 1, "exactly one request");
    serde_json::from_slice(&seen[0].body).expect("a JSON body")
}

const OLLAMA_END: &str = r#"{"model":"tiny","created_at":"2026-01-01T00:00:01Z","message":{"role":"assistant","content":"ok"},"done":true,"done_reason":"stop"}"#;
const OPENAI_END: &str = concat!(
    r#"data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"tiny","choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":"stop"}]}"#,
    "\n\ndata: [DONE]\n\n"
);

async fn drain(client: &llm_discovery_client::ChatClient, request: ChatRequest) {
    let mut stream = client.stream(request);
    while let Some(event) = stream.next().await {
        if let Ok(ChatEvent::Done(_)) = event {
            return;
        }
        event.expect("no error");
    }
}

#[tokio::test]
async fn the_ollama_stream_body_carries_options_for_loose_extra_keys() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/api/chat"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(OLLAMA_END, "application/x-ndjson"))
        .mount(&server)
        .await;
    let client = chat_model(&record(&server, ProviderId::OLLAMA), None).expect("client");
    let request = ChatRequest::from("hi")
        .temperature(0.2)
        .max_tokens(64)
        .extra_body(extra(
            &json!({"keep_alive": "5m", "think": false, "num_ctx": 4096, "seed": 7}),
        ));
    drain(&client, request).await;
    insta::assert_json_snapshot!("ollama_stream_extra_body", sent_body(&server).await);
}

#[tokio::test]
async fn the_ollama_stream_body_merges_an_explicit_options_object() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/api/chat"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(OLLAMA_END, "application/x-ndjson"))
        .mount(&server)
        .await;
    let client = chat_model(&record(&server, ProviderId::OLLAMA), None).expect("client");
    let request = ChatRequest::from("hi").temperature(0.2).extra_body(extra(
        &json!({"options": {"num_ctx": 1024, "top_k": 5}, "seed": 7}),
    ));
    drain(&client, request).await;
    insta::assert_json_snapshot!("ollama_stream_explicit_options", sent_body(&server).await);
}

#[tokio::test]
async fn the_openai_stream_body_merges_extra_keys_at_the_top_level() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(OPENAI_END, "text/event-stream"))
        .mount(&server)
        .await;
    let client = chat_model(&record(&server, ProviderId::VLLM), None).expect("client");
    let request = ChatRequest::from("hi").max_tokens(64).extra_body(extra(
        &json!({"top_k": 5, "chat_template_kwargs": {"enable_thinking": false}}),
    ));
    drain(&client, request).await;
    insta::assert_json_snapshot!("openai_stream_extra_body", sent_body(&server).await);
}

// ---- Embeddings ----

fn embedder(server: &MockServer, provider: ProviderId) -> EmbeddingClient {
    embedding_model(&record(server, provider), None).expect("client")
}

fn inputs(n: usize) -> Vec<String> {
    (0..n).map(|i| format!("text {i}")).collect()
}

#[tokio::test]
async fn an_openai_embedding_request_has_the_golden_body_and_orders_by_index() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/embeddings"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "object": "list", "model": "tiny",
            "data": [
                {"object": "embedding", "index": 1, "embedding": [0.3, 0.4]},
                {"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}
            ],
            "usage": {"prompt_tokens": 4, "total_tokens": 4}
        })))
        .mount(&server)
        .await;
    let mut request = EmbeddingRequest::new(inputs(2))
        .dimensions(2)
        .truncate(true);
    request.extra_body = Some(extra(&json!({"encoding_format": "float"})));
    let out = embedder(&server, ProviderId::VLLM)
        .embed(request)
        .await
        .expect("vectors");
    assert_eq!(out.vectors, vec![vec![0.1, 0.2], vec![0.3, 0.4]]);
    assert_eq!(out.dimensions(), Some(2));
    assert_eq!(out.usage.as_ref().and_then(|u| u.input_tokens), Some(4));
    insta::assert_json_snapshot!("openai_embedding_body", sent_body(&server).await);
}

#[tokio::test]
async fn an_ollama_embedding_request_puts_loose_extra_keys_in_options() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/api/embed"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "model": "tiny", "embeddings": [[0.1, 0.2, 0.3]], "prompt_eval_count": 2
        })))
        .mount(&server)
        .await;
    let mut request = EmbeddingRequest::new(inputs(1))
        .dimensions(3)
        .truncate(false);
    request.extra_body = Some(extra(&json!({"keep_alive": "1m", "num_ctx": 512})));
    let out = embedder(&server, ProviderId::OLLAMA)
        .embed(request)
        .await
        .expect("vectors");
    assert_eq!(out.len(), 1);
    assert_eq!(out.usage.as_ref().and_then(|u| u.input_tokens), Some(2));
    insta::assert_json_snapshot!("ollama_embedding_body", sent_body(&server).await);
}

async fn embed_error(reply: Value, request: EmbeddingRequest, provider: ProviderId) -> ClientError {
    let server = MockServer::start().await;
    let route = if provider == ProviderId::OLLAMA {
        "/api/embed"
    } else {
        "/v1/embeddings"
    };
    Mock::given(method("POST"))
        .and(path(route))
        .respond_with(ResponseTemplate::new(200).set_body_json(reply))
        .mount(&server)
        .await;
    embedder(&server, provider)
        .embed(request)
        .await
        .expect_err("an error")
}

#[tokio::test]
async fn a_wrong_vector_count_or_width_is_a_decode_error_naming_both_numbers() {
    let count = embed_error(
        json!({"embeddings": [[0.1, 0.2]]}),
        EmbeddingRequest::new(inputs(2)),
        ProviderId::OLLAMA,
    )
    .await;
    assert!(matches!(count, ClientError::Decode { .. }), "{count:?}");
    assert!(
        format!("{count}").contains("1 vectors for 2 inputs"),
        "{count}"
    );

    let width = embed_error(
        json!({"embeddings": [[0.1, 0.2]]}),
        EmbeddingRequest::new(inputs(1)).dimensions(3),
        ProviderId::OLLAMA,
    )
    .await;
    assert!(matches!(width, ClientError::Decode { .. }), "{width:?}");
    assert!(
        format!("{width}").contains("asked for 3 dimensions, the server returned 2"),
        "{width}"
    );

    let ragged = embed_error(
        json!({"data": [{"index": 0, "embedding": [0.1]}, {"index": 1, "embedding": [0.1, 0.2]}]}),
        EmbeddingRequest::new(inputs(2)),
        ProviderId::VLLM,
    )
    .await;
    assert!(matches!(ragged, ClientError::Decode { .. }), "{ragged:?}");

    let gap = embed_error(
        json!({"data": [{"index": 0, "embedding": [0.1]}, {"index": 5, "embedding": [0.2]}]}),
        EmbeddingRequest::new(inputs(2)),
        ProviderId::VLLM,
    )
    .await;
    assert!(matches!(gap, ClientError::Decode { .. }), "{gap:?}");
}

#[tokio::test]
async fn an_embedding_reply_that_is_not_json_is_a_decode_error() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/embeddings"))
        .respond_with(ResponseTemplate::new(200).set_body_raw("<html>no</html>", "text/html"))
        .mount(&server)
        .await;
    let error = embedder(&server, ProviderId::VLLM)
        .embed(EmbeddingRequest::new(inputs(1)))
        .await
        .expect_err("an error");
    assert!(matches!(error, ClientError::Decode { .. }), "{error:?}");
}

#[tokio::test]
async fn embedding_http_errors_map_like_chat_errors() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/embeddings"))
        .respond_with(ResponseTemplate::new(401).set_body_raw("nope", "text/plain"))
        .mount(&server)
        .await;
    let client = embedder(&server, ProviderId::VLLM);
    let error = client
        .embed(EmbeddingRequest::new(inputs(1)))
        .await
        .expect_err("401");
    assert!(
        matches!(
            error,
            ClientError::Unauthorized {
                status: 401,
                key_sent: false,
                ..
            }
        ),
        "{error:?}"
    );

    let busy = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/embeddings"))
        .respond_with(
            ResponseTemplate::new(400)
                .set_body_json(json!({"error": {"message": "input too long"}})),
        )
        .mount(&busy)
        .await;
    let error = embedder(&busy, ProviderId::VLLM)
        .embed(EmbeddingRequest::new(inputs(1)))
        .await
        .expect_err("400");
    assert!(
        matches!(error, ClientError::Status { status: 400, .. }),
        "{error:?}"
    );
    assert!(format!("{error}").contains("input too long"), "{error}");
}

#[tokio::test]
async fn reserved_keys_and_empty_inputs_are_refused_before_any_io() {
    let server = MockServer::start().await;
    let client = embedder(&server, ProviderId::VLLM);
    let mut request = EmbeddingRequest::new(inputs(1));
    request.extra_body = Some(extra(&json!({"input": ["smuggled"]})));
    assert!(matches!(
        client.embed(request).await,
        Err(ClientError::InvalidRequest { .. })
    ));
    assert!(matches!(
        client.embed(EmbeddingRequest::new(Vec::new())).await,
        Err(ClientError::InvalidRequest { .. })
    ));
    assert!(
        server
            .received_requests()
            .await
            .expect("recorded")
            .is_empty()
    );
}

#[tokio::test]
async fn reserved_embedding_keys_match_in_any_case_like_the_chat_ones() {
    let server = MockServer::start().await;
    let client = embedder(&server, ProviderId::VLLM);
    for key in ["Model", "MODEL", "Input", "iNPUT"] {
        let mut request = EmbeddingRequest::new(inputs(1));
        request.extra_body = Some(extra(&json!({ key: "smuggled" })));
        assert!(
            matches!(
                client.embed(request).await,
                Err(ClientError::InvalidRequest { .. })
            ),
            "{key} was not refused"
        );
    }
    assert!(
        server
            .received_requests()
            .await
            .expect("recorded")
            .is_empty()
    );
}

#[tokio::test]
async fn an_ollama_options_value_that_is_not_an_object_is_refused() {
    let server = MockServer::start().await;
    let client = embedder(&server, ProviderId::OLLAMA);
    let mut request = EmbeddingRequest::new(inputs(1));
    request.extra_body = Some(extra(&json!({"options": 5})));
    assert!(matches!(
        client.embed(request).await,
        Err(ClientError::InvalidRequest { .. })
    ));
    assert!(
        server
            .received_requests()
            .await
            .expect("recorded")
            .is_empty()
    );
}

#[tokio::test]
async fn an_ollama_explicit_options_object_is_the_base_for_loose_keys() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/api/embed"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"embeddings": [[0.5]]})))
        .mount(&server)
        .await;
    let mut request = EmbeddingRequest::new(inputs(1));
    request.extra_body = Some(extra(
        &json!({"options": {"num_ctx": 1, "top_k": 2}, "num_ctx": 9}),
    ));
    embedder(&server, ProviderId::OLLAMA)
        .embed(request)
        .await
        .expect("vectors");
    let body = sent_body(&server).await;
    assert_eq!(body["options"], json!({"num_ctx": 9, "top_k": 2}));
}

#[tokio::test]
async fn an_unreachable_embedding_server_is_a_connect_error() {
    let client = embedding_model(&closed_port_record(), None).expect("client");
    let error = client
        .embed(EmbeddingRequest::new(inputs(1)))
        .await
        .expect_err("down");
    assert!(matches!(error, ClientError::Connect { .. }), "{error:?}");
}

/// A record whose address was free a moment ago and has nothing listening.
fn closed_port_record() -> DiscoveredModel {
    let addr = std::net::TcpListener::bind("127.0.0.1:0")
        .expect("bind")
        .local_addr()
        .expect("addr");
    let mut record = DiscoveredModel::at(&format!("http://{addr}"), "tiny").expect("record");
    record.endpoint = record.endpoint.with_provider(ProviderId::VLLM);
    record.endpoint.openai_base_url = Some(Url::parse(&format!("http://{addr}/v1")).expect("url"));
    record
}
