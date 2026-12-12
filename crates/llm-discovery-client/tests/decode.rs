//! Stream decoding through the public API (T6, step 2.3b): SSE text and reasoning, parallel tool calls with
//! ordinals, Ollama NDJSON and tools, `[DONE]` without a finish reason, `Truncated`, the D27 limits and the
//! error replies. Every test talks to a local wiremock server.
//!
//! Run serially: `cargo test -p llm-discovery-client --test decode -- --test-threads=1`.

#![allow(clippy::expect_used)] // test helpers outside `#[test]` fns

use std::time::{Duration, Instant};

use llm_discovery_client::{
    ApiKey, ChatClient, ChatEvent, ChatRequest, ClientError, ClientOptions, DiscoveredModel,
    FinishReason, ProviderId, StallPhase, Url, chat_model, chat_model_with,
};
use serde_json::{Value, json};
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

const CANARY: &str = "s3cr3t-canary-0123456789";

fn record(url: &str, provider: ProviderId) -> DiscoveredModel {
    let mut record = DiscoveredModel::at(url, "tiny").expect("record");
    record.endpoint = record.endpoint.with_provider(provider);
    record
}

/// An OpenAI-compatible client (vLLM's dialect) on `server`.
fn openai(server: &MockServer, key: Option<&str>) -> ChatClient {
    openai_with(server, key, &ClientOptions::default())
}

fn openai_with(server: &MockServer, key: Option<&str>, options: &ClientOptions) -> ChatClient {
    let mut record = record(&server.uri(), ProviderId::VLLM);
    record.endpoint.openai_base_url =
        Some(Url::parse(&format!("{}/v1", server.uri())).expect("url"));
    let key = key.map(|k| ApiKey::new(k).expect("key"));
    chat_model_with(&record, key, options).expect("client")
}

fn ollama(server: &MockServer) -> ChatClient {
    chat_model(&record(&server.uri(), ProviderId::OLLAMA), None).expect("client")
}

fn chunk(delta: &Value, finish: Option<&str>) -> String {
    let body = json!({"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "tiny",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]});
    format!("data: {body}\n\n")
}

fn sse(parts: &[String]) -> String {
    format!("{}data: [DONE]\n\n", parts.concat())
}

async fn serve_sse(server: &MockServer, body: String) {
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(body, "text/event-stream"))
        .mount(server)
        .await;
}

async fn collect(client: &ChatClient) -> Vec<Result<ChatEvent, ClientError>> {
    let mut stream = client.stream("hi");
    let mut out = Vec::new();
    while let Some(event) = stream.next().await {
        out.push(event);
    }
    out
}

fn done(events: &[Result<ChatEvent, ClientError>]) -> &llm_discovery_client::ChatResponse {
    match events.last() {
        Some(Ok(ChatEvent::Done(response))) => response,
        other => panic!("the stream did not end in Done: {other:?}"),
    }
}

#[tokio::test]
async fn sse_text_and_reasoning_arrive_as_deltas_and_fold_into_done() {
    let server = MockServer::start().await;
    serve_sse(
        &server,
        sse(&[
            chunk(
                &json!({"role": "assistant", "reasoning_content": "think "}),
                None,
            ),
            chunk(&json!({"reasoning_content": "hard"}), None),
            chunk(&json!({"content": "hel"}), None),
            chunk(&json!({"content": "lo"}), None),
            chunk(&json!({}), Some("stop")),
        ]),
    )
    .await;
    let events = collect(&openai(&server, None)).await;
    let kinds: Vec<_> = events
        .iter()
        .map(|e| match e.as_ref().expect("no error") {
            ChatEvent::TextDelta(t) => format!("text:{t}"),
            ChatEvent::ReasoningDelta(t) => format!("reasoning:{t}"),
            ChatEvent::Done(_) => "done".to_owned(),
            other => format!("{other:?}"),
        })
        .collect();
    assert_eq!(
        kinds,
        [
            "reasoning:think ",
            "reasoning:hard",
            "text:hel",
            "text:lo",
            "done"
        ]
    );
    let response = done(&events);
    assert_eq!(response.text(), "hello");
    assert_eq!(response.message.reasoning.as_deref(), Some("think hard"));
    assert_eq!(response.finish_reason, FinishReason::Stop);
}

#[tokio::test]
async fn two_parallel_tool_calls_get_ordinals_0_and_1_and_the_id_only_at_the_end() {
    let server = MockServer::start().await;
    let call = |index: u64, id: &str, name: &str, args: &str| {
        chunk(
            &json!({"tool_calls": [{"index": index, "id": id, "type": "function",
                "function": {"name": name, "arguments": args}}]}),
            None,
        )
    };
    let more = |index: u64, args: &str| {
        chunk(
            &json!({"tool_calls": [{"index": index, "function": {"arguments": args}}]}),
            None,
        )
    };
    serve_sse(
        &server,
        sse(&[
            call(0, "call_a", "get_weather", "{\"city\":"),
            call(1, "call_b", "get_time", "{\"zone\":"),
            more(0, "\"Oslo\"}"),
            more(1, "\"UTC\"}"),
            chunk(&json!({}), Some("tool_calls")),
        ]),
    )
    .await;
    let events = collect(&openai(&server, None)).await;
    let ok: Vec<_> = events
        .iter()
        .map(|e| e.as_ref().expect("no error"))
        .collect();
    let starts: Vec<_> = ok
        .iter()
        .filter_map(|e| match e {
            ChatEvent::ToolCallStart { index, name, .. } => Some((*index, name.as_str())),
            _ => None,
        })
        .collect();
    assert_eq!(starts, [(0, "get_weather"), (1, "get_time")]);
    let deltas: Vec<_> = ok
        .iter()
        .filter_map(|e| match e {
            ChatEvent::ToolCallDelta {
                index, arguments, ..
            } => Some((*index, arguments.as_str())),
            _ => None,
        })
        .collect();
    assert!(deltas.iter().any(|(i, _)| *i == 0) && deltas.iter().any(|(i, _)| *i == 1));
    let ends: Vec<_> = ok
        .iter()
        .filter_map(|e| match e {
            ChatEvent::ToolCallEnd(call) => {
                Some((call.id.as_str(), call.name.as_str(), &call.arguments))
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        ends,
        [
            ("call_a", "get_weather", &json!({"city": "Oslo"})),
            ("call_b", "get_time", &json!({"zone": "UTC"}))
        ]
    );
    let response = done(&events);
    assert_eq!(response.finish_reason, FinishReason::ToolCalls);
    assert_eq!(response.tool_calls().len(), 2);
}

#[tokio::test]
async fn done_without_a_finish_reason_is_truncated_not_a_guessed_stop() {
    // rig only counts a reply as ended by the provider's finish chunk; a bare `[DONE]` could follow a cut
    // reply, so the text already streamed stands but no `Done` is invented.
    let server = MockServer::start().await;
    serve_sse(&server, sse(&[chunk(&json!({"content": "hi"}), None)])).await;
    let events = collect(&openai(&server, None)).await;
    assert!(
        matches!(events.first(), Some(Ok(ChatEvent::TextDelta(t))) if t == "hi"),
        "{events:?}"
    );
    assert!(
        matches!(events.last(), Some(Err(ClientError::Truncated { .. }))),
        "{events:?}"
    );
    assert!(events.iter().all(|e| !matches!(e, Ok(ChatEvent::Done(_)))));
}

#[tokio::test]
async fn a_stream_cut_before_the_end_is_truncated_in_band() {
    let server = MockServer::start().await;
    // No finish reason and no [DONE]: the body just ends.
    serve_sse(&server, chunk(&json!({"content": "hi"}), None)).await;
    let events = collect(&openai(&server, None)).await;
    assert!(
        matches!(events.last(), Some(Err(ClientError::Truncated { .. }))),
        "{events:?}"
    );
    assert!(events.iter().all(|e| !matches!(e, Ok(ChatEvent::Done(_)))));
}

const OLLAMA_STREAM: &str = concat!(
    r#"{"model":"tiny","created_at":"2026-01-01T00:00:00Z","message":{"role":"assistant","content":"hel"},"done":false}"#,
    "\n",
    r#"{"model":"tiny","created_at":"2026-01-01T00:00:00Z","message":{"role":"assistant","content":"lo"},"done":false}"#,
    "\n",
    r#"{"model":"tiny","created_at":"2026-01-01T00:00:01Z","message":{"role":"assistant","content":""},"done":true,"done_reason":"stop","prompt_eval_count":3,"eval_count":2}"#,
    "\n",
);

#[tokio::test]
async fn ollama_ndjson_streams_text_and_reports_usage() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/api/chat"))
        .respond_with(
            ResponseTemplate::new(200).set_body_raw(OLLAMA_STREAM, "application/x-ndjson"),
        )
        .mount(&server)
        .await;
    let events = collect(&ollama(&server)).await;
    let text: String = events
        .iter()
        .filter_map(|e| match e {
            Ok(ChatEvent::TextDelta(t)) => Some(t.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(text, "hello");
    let response = done(&events);
    assert_eq!(response.finish_reason, FinishReason::Stop);
    let usage = response.usage.as_ref().expect("usage");
    assert_eq!(
        (usage.input_tokens, usage.output_tokens),
        (Some(3), Some(2))
    );
}

#[tokio::test]
async fn ollama_native_streams_a_tool_call() {
    let server = MockServer::start().await;
    let body = concat!(
        r#"{"model":"tiny","created_at":"2026-01-01T00:00:00Z","message":{"role":"assistant","content":"","tool_calls":[{"function":{"name":"get_weather","arguments":{"city":"Oslo"}}}]},"done":false}"#,
        "\n",
        r#"{"model":"tiny","created_at":"2026-01-01T00:00:01Z","message":{"role":"assistant","content":""},"done":true,"done_reason":"stop"}"#,
        "\n",
    );
    Mock::given(method("POST"))
        .and(path("/api/chat"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(body, "application/x-ndjson"))
        .mount(&server)
        .await;
    let events = collect(&ollama(&server)).await;
    let response = done(&events);
    assert_eq!(response.finish_reason, FinishReason::ToolCalls);
    let calls = response.tool_calls();
    assert_eq!(
        (calls[0].name.as_str(), &calls[0].arguments),
        ("get_weather", &json!({"city": "Oslo"}))
    );
    assert!(
        events
            .iter()
            .any(|e| matches!(e, Ok(ChatEvent::ToolCallStart { index: 0, .. })))
    );
    assert!(
        events
            .iter()
            .any(|e| matches!(e, Ok(ChatEvent::ToolCallEnd(_))))
    );
}

// ---- Limits (D27) ----

#[tokio::test]
async fn a_huge_server_tool_call_index_is_only_a_map_key() {
    let server = MockServer::start().await;
    let call = |index: u64| {
        chunk(
            &json!({"tool_calls": [{"index": index, "id": "x", "type": "function",
                "function": {"name": "f", "arguments": "{}"}}]}),
            None,
        )
    };
    serve_sse(
        &server,
        sse(&[
            call(4_000_000_000),
            call(7),
            chunk(&json!({}), Some("tool_calls")),
        ]),
    )
    .await;
    let events = collect(&openai(&server, None)).await;
    let starts: Vec<usize> = events
        .iter()
        .filter_map(|e| match e {
            Ok(ChatEvent::ToolCallStart { index, .. }) => Some(*index),
            _ => None,
        })
        .collect();
    assert_eq!(
        starts,
        [0, 1],
        "ordinals follow first appearance, not the server's numbers"
    );
    assert_eq!(done(&events).tool_calls().len(), 2);
}

#[tokio::test]
async fn more_than_128_tool_calls_end_the_stream_with_too_large() {
    let server = MockServer::start().await;
    let parts: Vec<String> = (0..130u64)
        .map(|i| {
            chunk(
                &json!({"tool_calls": [{"index": i, "id": format!("c{i}"), "type": "function",
                    "function": {"name": "f", "arguments": "{}"}}]}),
                None,
            )
        })
        .collect();
    serve_sse(&server, sse(&parts)).await;
    let events = collect(&openai(&server, None)).await;
    assert!(
        matches!(
            events.last(),
            Some(Err(ClientError::TooLarge { limit: 128, .. }))
        ),
        "{:?}",
        events.last()
    );
    let starts = events
        .iter()
        .filter(|e| matches!(e, Ok(ChatEvent::ToolCallStart { .. })))
        .count();
    assert_eq!(starts, 128);
}

#[tokio::test]
async fn more_than_1_mib_of_arguments_for_one_call_is_too_large() {
    let server = MockServer::start().await;
    let fragment = "x".repeat(64 * 1024);
    let mut parts = vec![chunk(
        &json!({"tool_calls": [{"index": 0, "id": "c", "type": "function",
            "function": {"name": "f", "arguments": "{\"a\":\""}}]}),
        None,
    )];
    for _ in 0..17 {
        parts.push(chunk(
            &json!({"tool_calls": [{"index": 0, "function": {"arguments": fragment}}]}),
            None,
        ));
    }
    serve_sse(&server, sse(&parts)).await;
    let events = collect(&openai(&server, None)).await;
    assert!(
        matches!(events.last(), Some(Err(ClientError::TooLarge { limit, .. })) if *limit == 1 << 20),
        "{:?}",
        events.last().map(|e| e.as_ref().map(|_| ()))
    );
}

#[tokio::test]
async fn a_stream_over_the_byte_limit_is_too_large_and_stops() {
    let server = MockServer::start().await;
    let parts: Vec<String> = (0..200)
        .map(|_| chunk(&json!({"content": "0123456789"}), None))
        .collect();
    serve_sse(&server, sse(&parts)).await;
    let options = ClientOptions::builder()
        .max_stream_bytes(4096)
        .build()
        .expect("options");
    let events = collect(&openai_with(&server, None, &options)).await;
    assert!(
        matches!(events.last(), Some(Err(ClientError::TooLarge { .. }))),
        "{:?}",
        events.last()
    );
    assert!(events.iter().all(|e| !matches!(e, Ok(ChatEvent::Done(_)))));
}

/// A stream with one text part, one reasoning part and `calls` tool calls: `calls + 2` parts in all.
fn parts_stream(calls: u64) -> Vec<String> {
    let mut parts = vec![
        chunk(&json!({"reasoning_content": "r"}), None),
        chunk(&json!({"content": "t"}), None),
    ];
    for i in 0..calls {
        parts.push(chunk(
            &json!({"tool_calls": [{"index": i, "id": format!("c{i}"), "type": "function",
                "function": {"name": "f", "arguments": "{}"}}]}),
            None,
        ));
    }
    parts.push(chunk(&json!({}), Some("tool_calls")));
    parts
}

#[tokio::test]
async fn exactly_128_parts_in_a_reply_pass() {
    let server = MockServer::start().await;
    serve_sse(&server, sse(&parts_stream(126))).await;
    let events = collect(&openai(&server, None)).await;
    let response = done(&events);
    assert_eq!(response.tool_calls().len(), 126);
}

#[tokio::test]
async fn the_129th_part_in_a_reply_is_too_large() {
    let server = MockServer::start().await;
    // 127 calls (under the tool-call cap of 128) plus the text and reasoning parts make 129 parts.
    serve_sse(&server, sse(&parts_stream(127))).await;
    let events = collect(&openai(&server, None)).await;
    match events.last() {
        Some(Err(error @ ClientError::TooLarge { limit: 128, .. })) => {
            assert!(error.to_string().contains("parts per reply"), "{error}");
        }
        other => panic!("expected TooLarge for parts per reply, got {other:?}"),
    }
    assert!(events.iter().all(|e| !matches!(e, Ok(ChatEvent::Done(_)))));
}

#[tokio::test]
async fn reasoning_and_text_alternating_200_times_do_not_hit_the_parts_cap() {
    let server = MockServer::start().await;
    let mut parts = Vec::new();
    for _ in 0..200 {
        parts.push(chunk(&json!({"reasoning_content": "r"}), None));
        parts.push(chunk(&json!({"content": "t"}), None));
    }
    parts.push(chunk(&json!({}), Some("stop")));
    serve_sse(&server, sse(&parts)).await;
    let events = collect(&openai(&server, None)).await;
    let response = done(&events);
    // Pinned: each switch is a delta on the same two parts, so a long interleaved reply is not capped, and
    // the folded text and reasoning keep every piece in order.
    assert_eq!(response.text(), "t".repeat(200));
    assert_eq!(
        response.message.reasoning.as_deref(),
        Some("r".repeat(200).as_str())
    );
}

#[tokio::test]
async fn exactly_1_mib_of_arguments_for_one_call_passes() {
    let server = MockServer::start().await;
    let head = "{\"a\":\"";
    let tail = "\"}";
    let filler = (1 << 20) - head.len() - tail.len();
    let mut parts = vec![chunk(
        &json!({"tool_calls": [{"index": 0, "id": "c", "type": "function",
            "function": {"name": "f", "arguments": head}}]}),
        None,
    )];
    let mut left = filler;
    while left > 0 {
        let n = left.min(64 * 1024);
        parts.push(chunk(
            &json!({"tool_calls": [{"index": 0, "function": {"arguments": "x".repeat(n)}}]}),
            None,
        ));
        left -= n;
    }
    parts.push(chunk(
        &json!({"tool_calls": [{"index": 0, "function": {"arguments": tail}}]}),
        None,
    ));
    parts.push(chunk(&json!({}), Some("tool_calls")));
    serve_sse(&server, sse(&parts)).await;
    let events = collect(&openai(&server, None)).await;
    let response = done(&events);
    assert_eq!(response.tool_calls().len(), 1);
    let args = response.tool_calls()[0].arguments.clone();
    assert_eq!(args["a"].as_str().map(str::len), Some(filler));
}

#[tokio::test]
async fn fifty_thousand_small_fragments_finish_within_a_bound() {
    // K16: rig re-parses index-less fragments, which is quadratic; the caps keep it bounded. This pins the
    // wall clock so a change that makes it worse is noticed.
    let server = MockServer::start().await;
    let mut parts = vec![chunk(
        &json!({"tool_calls": [{"index": 0, "id": "c", "type": "function",
            "function": {"name": "f", "arguments": "{\"a\":\""}}]}),
        None,
    )];
    for _ in 0..50_000 {
        parts.push(chunk(
            &json!({"tool_calls": [{"index": 0, "function": {"arguments": "ab"}}]}),
            None,
        ));
    }
    parts.push(chunk(
        &json!({"tool_calls": [{"index": 0, "function": {"arguments": "\"}"}}]}),
        None,
    ));
    parts.push(chunk(&json!({}), Some("tool_calls")));
    serve_sse(&server, sse(&parts)).await;
    let started = Instant::now();
    let events = collect(&openai(&server, None)).await;
    let took = started.elapsed();
    assert_eq!(done(&events).tool_calls().len(), 1);
    assert!(
        took < Duration::from_secs(30),
        "50k fragments took {took:?}"
    );
}

// ---- Error replies ----

#[tokio::test]
async fn a_400_json_body_gives_a_status_error_with_the_parsed_message() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(400).set_body_raw(
            r#"{"error":{"message":"context length exceeded","type":"invalid_request_error"}}"#,
            "application/json",
        ))
        .mount(&server)
        .await;
    let events = collect(&openai(&server, None)).await;
    let [Err(error)] = events.as_slice() else {
        panic!("{events:?}")
    };
    assert!(
        matches!(error, ClientError::Status { status: 400, .. }),
        "{error:?}"
    );
    assert!(
        format!("{error}").contains("context length exceeded"),
        "{error}"
    );
}

#[tokio::test]
async fn a_401_names_whether_a_key_was_sent_and_never_shows_it() {
    for key in [Some(CANARY), None] {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(
                ResponseTemplate::new(401).set_body_raw(format!("bad key {CANARY}"), "text/plain"),
            )
            .mount(&server)
            .await;
        let events = collect(&openai(&server, key)).await;
        let [Err(error)] = events.as_slice() else {
            panic!("{events:?}")
        };
        assert!(
            matches!(error, ClientError::Unauthorized { status: 401, key_sent, .. } if *key_sent == key.is_some()),
            "{error:?}"
        );
        assert!(!format!("{error} {error:?}").contains("canary"));
    }
}

#[tokio::test]
async fn a_403_is_unauthorized_too() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(403).set_body_raw("forbidden", "text/plain"))
        .mount(&server)
        .await;
    let events = collect(&openai(&server, Some(CANARY))).await;
    assert!(
        matches!(
            events.as_slice(),
            [Err(ClientError::Unauthorized { status: 403, .. })]
        ),
        "{events:?}"
    );
}

#[tokio::test]
async fn a_500_html_page_is_a_status_error_without_markup_noise() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(500).set_body_raw(
            "<html><body><h1>Internal Server Error</h1></body></html>",
            "text/html",
        ))
        .mount(&server)
        .await;
    let events = collect(&openai(&server, None)).await;
    let [Err(error)] = events.as_slice() else {
        panic!("{events:?}")
    };
    assert!(
        matches!(error, ClientError::Status { status: 500, .. }),
        "{error:?}"
    );
}

#[tokio::test]
async fn a_redirect_is_refused_and_never_followed() {
    let server = MockServer::start().await;
    let elsewhere = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(302)
                .insert_header("location", format!("{}/steal", elsewhere.uri()).as_str()),
        )
        .mount(&server)
        .await;
    let events = collect(&openai(&server, Some(CANARY))).await;
    assert!(
        matches!(
            events.as_slice(),
            [Err(ClientError::Redirect { status: 302, .. })]
        ),
        "{events:?}"
    );
    assert!(
        elsewhere
            .received_requests()
            .await
            .expect("recorded")
            .is_empty()
    );
    assert!(!format!("{events:?}").contains(&elsewhere.uri()));
}

#[tokio::test]
async fn silence_after_the_headers_is_a_first_byte_stall() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_delay(Duration::from_secs(5)))
        .mount(&server)
        .await;
    let options = ClientOptions::builder()
        .first_byte_timeout(Some(Duration::from_millis(200)))
        .build()
        .expect("options");
    let events = collect(&openai_with(&server, None, &options)).await;
    assert!(
        matches!(
            events.as_slice(),
            [Err(ClientError::Stalled {
                phase: StallPhase::FirstByte,
                ..
            })]
        ),
        "{events:?}"
    );
}

// ---- Cancellation ----

#[tokio::test]
async fn dropping_the_stream_closes_the_connection() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    // A server that sends the headers and one event, then waits for the client to go away.
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let closed = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.expect("accept");
        let mut request = vec![0u8; 8192];
        let _ = socket.read(&mut request).await.expect("request");
        let event = chunk(&json!({"content": "first"}), None);
        let head = "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\n\r\n";
        socket.write_all(head.as_bytes()).await.expect("head");
        socket
            .write_all(format!("{:x}\r\n{event}\r\n", event.len()).as_bytes())
            .await
            .expect("event");
        // The client drops its stream: reading ends with EOF or a reset.
        let mut buf = [0u8; 64];
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                match socket.read(&mut buf).await {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {}
                }
            }
        })
        .await
        .is_ok()
    });
    let mut record = record(&format!("http://{addr}"), ProviderId::VLLM);
    record.endpoint.openai_base_url = Some(Url::parse(&format!("http://{addr}/v1")).expect("url"));
    let client = chat_model(&record, None).expect("client");
    let mut stream = client.stream(ChatRequest::from("hi"));
    let first = stream.next().await.expect("an event").expect("no error");
    assert_eq!(first, ChatEvent::TextDelta("first".to_owned()));
    drop(stream);
    assert!(
        closed.await.expect("server task"),
        "the server never saw the connection close"
    );
}

// ---- Finish reasons, backend errors and embedding transport errors ----

#[tokio::test]
async fn finish_reasons_map_and_unknown_ones_are_kept_as_text() {
    for (wire, expected) in [
        ("length", FinishReason::Length),
        ("content_filter", FinishReason::ContentFilter),
        // A `tool_calls` finish with no call in the reply is a plain stop.
        ("tool_calls", FinishReason::Stop),
        ("stop", FinishReason::Stop),
    ] {
        let server = MockServer::start().await;
        serve_sse(
            &server,
            sse(&[
                chunk(&json!({"content": "x"}), None),
                chunk(&json!({}), Some(wire)),
            ]),
        )
        .await;
        let events = collect(&openai(&server, None)).await;
        assert_eq!(done(&events).finish_reason, expected, "{wire}");
    }
    let server = MockServer::start().await;
    serve_sse(
        &server,
        sse(&[
            chunk(&json!({"content": "x"}), None),
            chunk(&json!({}), Some("novel_reason")),
        ]),
    )
    .await;
    let events = collect(&openai(&server, None)).await;
    assert!(
        matches!(&done(&events).finish_reason, FinishReason::Other(r) if r == "novel_reason"),
        "{:?}",
        done(&events).finish_reason
    );
}

#[tokio::test]
async fn an_unreachable_server_is_a_connect_error_in_band() {
    let client = chat_model(&closed_port_record(), None).expect("client");
    let events = collect(&client).await;
    assert!(
        matches!(events.as_slice(), [Err(ClientError::Connect { .. })]),
        "{events:?}"
    );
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

#[tokio::test]
async fn an_error_object_inside_the_stream_ends_it_with_an_error_not_a_done() {
    let server = MockServer::start().await;
    let body = format!(
        "{}data: {}\n\n",
        chunk(&json!({"content": "partial"}), None),
        json!({"error": {"message": "model crashed", "type": "server_error"}})
    );
    serve_sse(&server, body).await;
    let events = collect(&openai(&server, None)).await;
    assert!(
        matches!(events.first(), Some(Ok(ChatEvent::TextDelta(_)))),
        "{events:?}"
    );
    assert!(matches!(events.last(), Some(Err(_))), "{events:?}");
    assert!(events.iter().all(|e| !matches!(e, Ok(ChatEvent::Done(_)))));
}

#[tokio::test]
async fn tool_call_ordinals_ignore_the_text_part_that_came_first() {
    let server = MockServer::start().await;
    serve_sse(
        &server,
        sse(&[
            chunk(&json!({"content": "let me check"}), None),
            chunk(
                &json!({"tool_calls": [{"index": 0, "id": "c", "type": "function",
                    "function": {"name": "f", "arguments": "{}"}}]}),
                None,
            ),
            chunk(&json!({}), Some("tool_calls")),
        ]),
    )
    .await;
    let events = collect(&openai(&server, None)).await;
    let starts: Vec<usize> = events
        .iter()
        .filter_map(|e| match e {
            Ok(ChatEvent::ToolCallStart { index, .. }) => Some(*index),
            _ => None,
        })
        .collect();
    assert_eq!(
        starts,
        [0],
        "rig numbers the text part 0; the tool call is still ordinal 0"
    );
}

#[tokio::test]
async fn a_tool_call_cut_off_by_length_is_not_returned_as_a_call() {
    let server = MockServer::start().await;
    serve_sse(
        &server,
        sse(&[
            chunk(
                &json!({"tool_calls": [{"index": 0, "id": "c", "type": "function",
                    "function": {"name": "f", "arguments": "{\"city\":\"Os"}}]}),
                None,
            ),
            chunk(&json!({}), Some("length")),
        ]),
    )
    .await;
    let events = collect(&openai(&server, None)).await;
    let response = done(&events);
    assert_eq!(response.finish_reason, FinishReason::Length);
    assert!(
        response.tool_calls().is_empty(),
        "{:?}",
        response.tool_calls()
    );
}

#[tokio::test]
async fn a_cut_off_call_is_not_announced_as_ended_but_a_finished_one_is() {
    let server = MockServer::start().await;
    serve_sse(
        &server,
        sse(&[
            chunk(
                &json!({"tool_calls": [{"index": 0, "id": "done", "type": "function",
                    "function": {"name": "f", "arguments": "{\"a\":1}"}}]}),
                None,
            ),
            chunk(
                &json!({"tool_calls": [{"index": 1, "id": "cut", "type": "function",
                    "function": {"name": "g", "arguments": "{\"city\":\"Os"}}]}),
                None,
            ),
            chunk(&json!({}), Some("length")),
        ]),
    )
    .await;
    let events = collect(&openai(&server, None)).await;
    let ended: Vec<_> = events
        .iter()
        .filter_map(|event| match event {
            Ok(ChatEvent::ToolCallEnd(call)) => Some(call.id.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(ended, ["done"], "only the finished call is announced");
    let response = done(&events);
    assert_eq!(response.tool_calls().len(), 1);
    assert_eq!(response.tool_calls()[0].id, "done");
    assert!(
        matches!(events.last(), Some(Ok(ChatEvent::Done(_)))),
        "Done stays last"
    );
}
