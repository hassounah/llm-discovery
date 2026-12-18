//! Request mapping (D12, D20) and `map_error` (D13), checked on the bodies that reach the server and on
//! hand-built rig errors.
#![allow(clippy::expect_used)]

use std::sync::Arc;
use std::time::Duration;

use http::HeaderMap;
use llm_discovery::ProviderId;
use rig_core::ProviderResponseError;
use rig_core::driver::DynModel;
use rig_core::error::ProviderError;
use rig_core::http_client::{Error as HttpError, StatusCode};
use rig_core::operation::Completion;
use serde_json::{Value, json};
use url::Url;
use wiremock::matchers::method;
use wiremock::{Mock, MockServer, ResponseTemplate};

use super::super::chat;
use super::super::http::to_http_error;
use super::{ErrorContext, map_error, request};
use crate::chat::{ChatRequest, FinishReason, ReasoningEffort, ResponseFormat};
use crate::dispatch::Target;
use crate::error::{ClientError, ErrorKind, Scrubber, StallPhase};
use crate::key::ApiKey;
use crate::message::{
    AiMessage, ContentPart, Message, SystemMessage, ToolCall, ToolChoice, ToolMessage, ToolOutput,
    ToolSpec,
};
use crate::options::{ClientOptions, Protocol};
use crate::transport::{Phase, Transport, TransportError};

const CANARY: &str = "s3cr3t-canary-0123456789";

/// Sends `req` to a server that answers 500 and returns the JSON body it received.
async fn body_for(protocol: Protocol, provider: Option<ProviderId>, req: &ChatRequest) -> Value {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(500).set_body_string("{}"))
        .mount(&server)
        .await;
    let base = match protocol {
        Protocol::OllamaNative => server.uri(),
        _ => format!("{}/v1", server.uri()),
    };
    let origin = Url::parse(&server.uri()).expect("url").origin();
    let transport =
        Transport::new(origin.clone(), None, &ClientOptions::default()).expect("transport");
    let origin_url = Url::parse(&server.uri()).expect("url");
    let target = Target {
        protocol,
        provider,
        origin,
        origin_url,
        base,
        model: "tiny".to_owned(),
    };
    let model: DynModel<Completion> = chat(&target, transport);
    let mapped = request(req, protocol).expect("maps");
    let result = model.call(mapped).await;
    assert!(
        matches!(result, Err(ProviderError::ProviderResponse(_))),
        "the request must reach the server: {result:?}"
    );
    let seen = server.received_requests().await.expect("recorded");
    assert_eq!(seen.len(), 1, "one request");
    serde_json::from_slice(&seen[0].body).expect("json body")
}

async fn openai(req: &ChatRequest) -> Value {
    body_for(Protocol::OpenAiCompatible, None, req).await
}

async fn ollama(req: &ChatRequest) -> Value {
    body_for(Protocol::OllamaNative, Some(ProviderId::OLLAMA), req).await
}

fn hi() -> ChatRequest {
    ChatRequest::new(vec![Message::system("be brief"), Message::human("hi")])
}

// ---- OpenAI-compatible bodies

#[tokio::test]
async fn openai_sampling_options_land_at_the_top_level() {
    let req = hi()
        .temperature(0.5)
        .max_tokens(10)
        .top_p(0.9)
        .seed(7)
        .stop(vec!["END".into()])
        .reasoning_effort(ReasoningEffort::Low);
    assert_eq!(
        openai(&req).await,
        json!({
            "model": "tiny",
            "messages": [
                {"role": "system", "content": [{"type": "text", "text": "be brief"}]},
                {"role": "user", "content": "hi"},
            ],
            "temperature": 0.5,
            "max_tokens": 10,
            "top_p": 0.9,
            "seed": 7,
            "stop": ["END"],
            "reasoning_effort": "low",
        })
    );
}

#[tokio::test]
async fn openai_extra_body_merges_at_the_top_level_and_wins() {
    // S12, OpenAI-compatible: the whole map is merged at the top level, nested objects included, and an
    // entry the caller names replaces the one the options set.
    let req = hi()
        .top_p(0.9)
        .extra("top_p", json!(0.1))
        .extra("chat_template_kwargs", json!({"enable_thinking": false}))
        .extra("options", json!({"stays": "here"}));
    let body = openai(&req).await;
    assert_eq!(body["top_p"], json!(0.1));
    assert_eq!(
        body["chat_template_kwargs"],
        json!({"enable_thinking": false})
    );
    assert_eq!(
        body["options"],
        json!({"stays": "here"}),
        "no `options` special case"
    );
    assert!(body.get("keep_alive").is_none());
}

#[tokio::test]
async fn openai_every_reasoning_effort_has_its_word() {
    for (effort, word) in [
        (ReasoningEffort::None, "none"),
        (ReasoningEffort::Low, "low"),
        (ReasoningEffort::Medium, "medium"),
        (ReasoningEffort::High, "high"),
    ] {
        let body = openai(&hi().reasoning_effort(effort)).await;
        assert_eq!(body["reasoning_effort"], json!(word));
    }
}

#[tokio::test]
async fn openai_tools_and_tool_choice() {
    let spec = ToolSpec::new("get_weather", "weather", json!({"type": "object"}));
    for (choice, expected) in [
        (ToolChoice::Auto, json!("auto")),
        (ToolChoice::None, json!("none")),
        (ToolChoice::Required, json!("required")),
        (
            ToolChoice::Tool {
                name: "get_weather".into(),
            },
            json!({"type": "function", "function": {"name": "get_weather"}}),
        ),
    ] {
        let body = openai(&hi().tool(spec.clone()).tool_choice(choice)).await;
        assert_eq!(body["tool_choice"], expected);
        assert_eq!(
            body["tools"],
            json!([{"type": "function", "function": {
                "name": "get_weather", "description": "weather", "parameters": {"type": "object"}
            }}])
        );
    }
}

#[tokio::test]
async fn openai_replays_tool_calls_and_results_with_the_name_found_from_the_call() {
    let call = ToolCall::new("call_1", "get_weather", json!({"city": "Oslo"}));
    let req = ChatRequest::new(vec![
        Message::human("weather?"),
        AiMessage::new("").with_tool_call(call).into(),
        // No name: looked up from the call (D8).
        ToolMessage::new("call_1", ToolOutput::json(json!({"temp": 3}))).into(),
    ])
    .tool(ToolSpec::new(
        "get_weather",
        "weather",
        json!({"type": "object"}),
    ));
    let body = openai(&req).await;
    let messages = body["messages"].as_array().expect("messages");
    assert_eq!(messages.len(), 3);
    assert_eq!(messages[1]["role"], json!("assistant"));
    assert_eq!(messages[1]["tool_calls"][0]["id"], json!("call_1"));
    assert_eq!(
        messages[1]["tool_calls"][0]["function"]["name"],
        json!("get_weather")
    );
    assert_eq!(messages[2]["role"], json!("tool"));
    assert_eq!(messages[2]["tool_call_id"], json!("call_1"));
}

#[tokio::test]
async fn openai_response_format_json_schema_keeps_the_name_and_strict_flag() {
    let schema = json!({"type": "object", "properties": {"a": {"type": "string"}}});
    for strict in [false, true] {
        let format = crate::chat::JsonSchemaFormat::new(schema.clone())
            .name("answer")
            .strict(strict);
        let body = openai(&hi().response_format(ResponseFormat::JsonSchema(format))).await;
        assert_eq!(
            body["response_format"],
            json!({"type": "json_schema", "json_schema": {
                "name": "answer", "strict": strict, "schema": schema
            }})
        );
    }
}

#[tokio::test]
async fn openai_response_format_json_object() {
    let body = openai(&hi().response_format(ResponseFormat::json_object())).await;
    assert_eq!(body["response_format"], json!({"type": "json_object"}));
}

#[tokio::test]
async fn an_openai_provider_dialect_uses_the_same_body_shape() {
    let req = hi().max_tokens(5);
    let generic = openai(&req).await;
    let vllm = body_for(Protocol::OpenAiCompatible, Some(ProviderId::VLLM), &req).await;
    assert_eq!(generic, vllm);
}

// ---- Ollama native bodies

#[tokio::test]
async fn ollama_sampling_options_go_inside_options() {
    let req = hi()
        .temperature(0.5)
        .max_tokens(10)
        .top_p(0.9)
        .seed(7)
        .stop(vec!["END".into()]);
    assert_eq!(
        ollama(&req).await,
        json!({
            "model": "tiny",
            "stream": false,
            "messages": [
                {"role": "system", "content": "be brief"},
                {"role": "user", "content": "hi"},
            ],
            "options": {
                "temperature": 0.5, "num_predict": 10, "top_p": 0.9, "seed": 7, "stop": ["END"]
            },
        })
    );
}

#[tokio::test]
async fn ollama_extra_body_known_keys_stay_top_level_and_the_rest_go_in_options() {
    // S12, Ollama native: `keep_alive`, `think` and `format` stay at the top; `num_ctx` goes inside
    // `options`; an explicit `options` object merges with them.
    let req = hi()
        .extra("keep_alive", json!("5m"))
        .extra("think", json!(true))
        .extra("num_ctx", json!(4096))
        .extra("options", json!({"num_gpu": 1}));
    let body = ollama(&req).await;
    assert_eq!(body["keep_alive"], json!("5m"));
    assert_eq!(body["think"], json!(true));
    assert_eq!(body["options"]["num_ctx"], json!(4096));
    assert_eq!(body["options"]["num_gpu"], json!(1));
    assert!(body.get("num_ctx").is_none(), "num_ctx is a model option");
}

#[tokio::test]
async fn ollama_reasoning_effort_becomes_think() {
    let body = ollama(&hi().reasoning_effort(ReasoningEffort::Low)).await;
    assert_eq!(body["think"], json!("low"));
}

#[tokio::test]
async fn ollama_response_format_uses_format() {
    let body = ollama(&hi().response_format(ResponseFormat::json_object())).await;
    assert_eq!(body["format"], json!("json"));
    let schema = json!({"type": "object"});
    let body = ollama(&hi().response_format(ResponseFormat::json_schema(schema.clone()))).await;
    assert_eq!(body["format"], schema);
}

#[tokio::test]
async fn ollama_tools_use_the_native_function_shape() {
    let body = ollama(&hi().tool(ToolSpec::new("t", "d", json!({"type": "object"})))).await;
    assert_eq!(
        body["tools"],
        json!([{"type": "function", "function": {
            "name": "t", "description": "d", "parameters": {"type": "object"}
        }}])
    );
}

#[tokio::test]
async fn the_callers_extra_body_wins_over_the_json_mode_field() {
    let req = hi()
        .response_format(ResponseFormat::json_object())
        .extra("response_format", json!({"type": "text"}));
    assert_eq!(
        openai(&req).await["response_format"],
        json!({"type": "text"})
    );
}

// ---- request mapping without a server

fn refused(req: &ChatRequest) -> String {
    match request(req, Protocol::OpenAiCompatible) {
        Err(ClientError::InvalidRequest { reason, .. }) => reason,
        other => panic!("expected InvalidRequest, got {other:?}"),
    }
}

#[test]
fn an_empty_history_is_refused() {
    assert!(refused(&ChatRequest::new(Vec::new())).contains("no messages"));
}

#[test]
fn a_tool_message_with_no_name_and_no_matching_call_is_refused() {
    let req = ChatRequest::new(vec![
        Message::human("x"),
        ToolMessage::new("nope", ToolOutput::text("r")).into(),
    ]);
    assert!(refused(&req).contains("no earlier tool call"));
}

#[test]
fn an_empty_tool_name_is_refused() {
    assert!(refused(&hi().tool(ToolSpec::new("", "d", json!({})))).contains("tool name"));
    let call = ToolCall::new("1", "", json!({}));
    let req = ChatRequest::new(vec![
        Message::human("x"),
        AiMessage::new("").with_tool_call(call).into(),
    ]);
    assert!(refused(&req).contains("tool name"));
}

#[test]
fn a_system_message_with_a_non_text_part_is_refused() {
    let part = ContentPart::image_bytes(&[1, 2, 3], "image/png");
    let req = ChatRequest::new(vec![
        SystemMessage::new(vec![ContentPart::text("a"), part]).into(),
        Message::human("x"),
    ]);
    assert!(refused(&req).contains("only hold text"));
}

#[test]
fn a_non_finite_sampling_value_is_refused() {
    assert!(refused(&hi().temperature(f64::NAN)).contains("temperature"));
    assert!(refused(&hi().top_p(f64::INFINITY)).contains("top_p"));
}

#[test]
fn multi_part_system_text_joins_with_a_newline() {
    let req = ChatRequest::new(vec![
        SystemMessage::new(vec![ContentPart::text("a"), ContentPart::text("b")]).into(),
        Message::human("x"),
    ]);
    let mapped = request(&req, Protocol::OllamaNative).expect("maps");
    let first = mapped.chat_history.first().expect("first");
    assert_eq!(
        serde_json::to_value(&**first).expect("json"),
        json!({"role": "system", "content": "a\nb"})
    );
}

#[test]
fn extra_body_is_kept_as_a_json_object() {
    let mut extra = serde_json::Map::new();
    extra.insert("k".to_owned(), json!([1]));
    let mapped =
        request(&hi().extra_body(extra.clone()), Protocol::OpenAiCompatible).expect("maps");
    assert_eq!(mapped.additional_params, Some(Value::Object(extra)));
    let none = request(&hi(), Protocol::OpenAiCompatible).expect("maps");
    assert_eq!(none.additional_params, None);
}

// ---- map_error

fn key() -> ApiKey {
    ApiKey::new(CANARY).expect("key")
}

fn ctx(key: Option<&ApiKey>) -> ErrorContext<'_> {
    ErrorContext {
        origin: "http://127.0.0.1:11434",
        model: "tiny",
        key,
    }
}

fn mapped(error: &ProviderError) -> ClientError {
    map_error(error, &ctx(Some(&key())))
}

fn transport(error: TransportError) -> ProviderError {
    ProviderError::Http(Arc::new(to_http_error(error)))
}

#[test]
fn a_401_or_403_is_unauthorized_and_says_whether_a_key_was_sent() {
    for status in [401_u16, 403] {
        let error =
            ProviderError::from_http_response(StatusCode::from_u16(status).expect("status"), "{}");
        let sent = map_error(&error, &ctx(Some(&key())));
        assert!(
            matches!(&sent, ClientError::Unauthorized { status: s, key_sent: true, .. } if *s == status),
            "{sent:?}"
        );
        let unsent = map_error(&error, &ctx(None));
        assert!(
            matches!(
                &unsent,
                ClientError::Unauthorized {
                    key_sent: false,
                    ..
                }
            ),
            "{unsent:?}"
        );
        assert_eq!(sent.kind(), ErrorKind::Auth);
    }
}

#[test]
fn another_status_keeps_the_scrubbed_body_and_message() {
    let body = format!(r#"{{"error":{{"message":"bad key {CANARY}"}}}}"#);
    let error = ProviderError::from_http_response(StatusCode::BAD_REQUEST, body);
    let ClientError::Status {
        status,
        message,
        body,
        ..
    } = mapped(&error)
    else {
        panic!("expected Status");
    };
    assert_eq!(status, 400);
    assert!(!body.contains(CANARY), "{body}");
    assert!(!message.expect("message").contains(CANARY));
}

#[test]
fn map_error_reads_retry_after_from_the_reply_headers() {
    let reply = |value: Option<&str>| {
        let mut headers = HeaderMap::new();
        if let Some(value) = value {
            headers.insert("retry-after", value.parse().expect("a header value"));
        }
        ProviderError::ProviderResponse(
            ProviderResponseError::new(StatusCode::TOO_MANY_REQUESTS, "slow down")
                .with_headers(Some(headers)),
        )
    };
    assert_eq!(
        mapped(&reply(Some("3"))).retry_after(),
        Some(Duration::from_secs(3))
    );
    assert_eq!(
        mapped(&reply(Some("Wed, 21 Oct 2026 07:28:00 GMT"))).retry_after(),
        None
    );
    assert_eq!(mapped(&reply(None)).retry_after(), None);
    // Headers that were not captured at all.
    let bare = ProviderError::from_http_response(StatusCode::TOO_MANY_REQUESTS, "slow down");
    assert_eq!(mapped(&bare).retry_after(), None);
}

#[test]
fn a_5xx_is_a_retryable_server_error() {
    let error = ProviderError::from_http_response(StatusCode::INTERNAL_SERVER_ERROR, "boom");
    let out = mapped(&error);
    assert_eq!(out.kind(), ErrorKind::Server);
    assert!(out.is_transient());
}

#[test]
fn each_transport_failure_maps_to_its_variant() {
    let cases: Vec<(TransportError, ErrorKind)> = vec![
        (TransportError::KeyOverUnverifiedTls, ErrorKind::Config),
        (
            TransportError::Connect {
                reason: "refused".into(),
            },
            ErrorKind::Connect,
        ),
        (
            TransportError::Tls {
                reason: "bad cert".into(),
            },
            ErrorKind::Tls,
        ),
        (
            TransportError::Redirect { status: 302 },
            ErrorKind::Protocol,
        ),
        (
            TransportError::Stalled {
                phase: Phase::FirstByte,
                after: Duration::from_secs(1),
            },
            ErrorKind::Timeout,
        ),
        (
            TransportError::Timeout {
                after: Duration::from_secs(2),
            },
            ErrorKind::Timeout,
        ),
        (
            TransportError::TooLarge {
                limit: 10,
                what: "unary body",
            },
            ErrorKind::Limit,
        ),
        (
            TransportError::InvalidRequest { reason: "x".into() },
            ErrorKind::Protocol,
        ),
        (
            TransportError::Setup { reason: "x".into() },
            ErrorKind::Protocol,
        ),
        (
            TransportError::Request { reason: "x".into() },
            ErrorKind::Protocol,
        ),
        (TransportError::BodyReset, ErrorKind::Protocol),
    ];
    for (error, kind) in cases {
        let label = format!("{error:?}");
        let out = mapped(&transport(error));
        assert_eq!(out.kind(), kind, "{label} -> {out:?}");
    }
}

#[test]
fn a_connection_reset_while_the_body_is_read_is_a_transient_truncation() {
    let out = mapped(&transport(TransportError::BodyReset));
    assert!(matches!(out, ClientError::Truncated { .. }), "{out:?}");
    assert!(out.is_transient());
}

#[test]
fn a_stall_keeps_its_phase() {
    for (phase, expected) in [
        (Phase::FirstByte, StallPhase::FirstByte),
        (Phase::BetweenChunks, StallPhase::BetweenChunks),
    ] {
        let out = mapped(&transport(TransportError::Stalled {
            phase,
            after: Duration::from_secs(3),
        }));
        assert!(
            matches!(&out, ClientError::Stalled { phase: p, after, .. } if *p == expected && *after == Duration::from_secs(3)),
            "{out:?}"
        );
    }
}

#[test]
fn a_transport_reason_is_scrubbed() {
    let out = mapped(&transport(TransportError::Connect {
        reason: format!("refused, sent {CANARY}"),
    }));
    assert!(!out.to_string().contains(CANARY), "{out}");
    assert!(!format!("{out:?}").contains(CANARY));
}

#[test]
fn an_http_error_that_is_not_ours_becomes_backend_and_is_scrubbed() {
    let other = HttpError::Transient(format!("odd {CANARY}").into());
    let out = mapped(&ProviderError::Http(Arc::new(other)));
    assert!(matches!(out, ClientError::Backend { .. }), "{out:?}");
    assert!(!out.to_string().contains(CANARY));
    let stream_ended = mapped(&ProviderError::Http(Arc::new(HttpError::StreamEnded)));
    assert!(matches!(stream_ended, ClientError::Backend { .. }));
}

#[test]
fn rigs_own_failures_map_to_the_matching_variants() {
    assert!(matches!(
        mapped(&ProviderError::Truncated),
        ClientError::Truncated { .. }
    ));
    assert!(matches!(
        mapped(&ProviderError::Stalled(Duration::from_secs(1))),
        ClientError::Stalled { .. }
    ));
    assert!(matches!(
        mapped(&ProviderError::Response(format!("odd {CANARY}"))),
        ClientError::Decode { .. }
    ));
    assert!(matches!(
        mapped(&ProviderError::Provider("p".into())),
        ClientError::Backend { .. }
    ));
    let json_error = serde_json::from_str::<Value>("{").expect_err("invalid");
    assert!(matches!(
        mapped(&ProviderError::Json(Arc::new(json_error))),
        ClientError::Decode { .. }
    ));
    let built = mapped(&ProviderError::request(format!("bad {CANARY}")));
    assert!(
        matches!(&built, ClientError::InvalidRequest { reason, .. } if !reason.contains(CANARY)),
        "{built:?}"
    );
}

#[test]
fn a_provider_body_without_a_status_is_a_backend_error() {
    let error = ProviderError::from_provider_body(format!("quota {CANARY}"));
    let out = mapped(&error);
    assert!(matches!(&out, ClientError::Backend { .. }), "{out:?}");
    assert!(!out.to_string().contains(CANARY));
}

#[test]
fn no_mapped_error_names_rig() {
    let out = mapped(&transport(TransportError::Connect {
        reason: "refused".into(),
    }));
    let text = format!("{out} {out:?}");
    assert!(
        !text.contains("rig_core") && !text.contains("Rig"),
        "{text}"
    );
}

#[test]
fn a_finish_reason_the_server_wrote_is_scrubbed_and_the_known_names_map() {
    let key = ApiKey::new("s3cr3t-canary-0123456789").expect("key");
    let scrub = Scrubber::new(Some(&key));
    let reason = super::finish_reason(
        Some(rig_core::completion::FinishReason::Other(
            "weird s3cr3t-canary-0123456789".to_owned(),
        )),
        false,
        &scrub,
    );
    match reason {
        FinishReason::Other(text) => assert!(!text.contains("s3cr3t"), "{text}"),
        other => panic!("{other:?}"),
    }
    for (name, expected) in [
        ("stop", FinishReason::Stop),
        ("length", FinishReason::Length),
        ("tool_calls", FinishReason::ToolCalls),
        ("content_filter", FinishReason::ContentFilter),
    ] {
        let got = super::finish_reason(
            Some(rig_core::completion::FinishReason::Other(name.to_owned())),
            false,
            &scrub,
        );
        assert_eq!(got, expected, "{name}");
    }
}
