//! The adapter over the client crate: option choices, event mapping, and hostile text (T16).

use llm_discovery::{DiscoveredModel, ProviderId, TlsStatus};
use llm_discovery_client::mock::MockChatModel;
use llm_discovery_client::{AiMessage, ChatResponse, ToolCall, Usage as ClientUsage};
use serde_json::json;

use super::*;
use crate::chat::task::{ChatEnvelope, ChatMsg, Stop, forward};

fn model_with(tls: TlsStatus) -> DiscoveredModel {
    let mut model = DiscoveredModel::at("https://127.0.0.1:9", "tiny").expect("record");
    model.endpoint = model.endpoint.with_provider(ProviderId::OLLAMA);
    model.endpoint.tls = tls;
    model
}

fn options_text(backend: &ClientBackend, model: &DiscoveredModel) -> String {
    format!("{:?}", backend.options(model).expect("options"))
}

#[test]
fn insecure_applies_only_where_the_scan_did_not_verify_the_certificate() {
    let insecure = ClientBackend::new(true, None);
    let careful = ClientBackend::new(false, None);
    for (tls, accepts) in [
        (TlsStatus::Verified, false),
        (TlsStatus::Unverified, true),
        (TlsStatus::Unknown, true),
        (TlsStatus::None, true),
    ] {
        let text = options_text(&insecure, &model_with(tls.clone()));
        assert_eq!(
            text.contains("accept_invalid_certs: true"),
            accepts,
            "--insecure on {tls:?}: {text}"
        );
        assert!(
            options_text(&careful, &model_with(tls)).contains("accept_invalid_certs: false"),
            "no --insecure keeps verification on"
        );
    }
}

#[test]
fn a_key_is_never_allowed_over_unverified_tls_and_the_stream_is_capped() {
    let text = options_text(
        &ClientBackend::new(true, None),
        &model_with(TlsStatus::Unverified),
    );
    assert!(
        text.contains("send_key_over_unverified_tls: false"),
        "{text}"
    );
    assert!(
        text.contains(&format!("max_stream_bytes: {MAX_STREAM_BYTES}")),
        "{text}"
    );
    assert_eq!(MAX_STREAM_BYTES, 8 * 1024 * 1024);
}

#[test]
fn a_missing_ca_file_is_an_error_not_a_silent_default() {
    let backend = ClientBackend::new(false, Some(PathBuf::from("/nonexistent/ca.pem")));
    let result = backend.start(
        &model_with(TlsStatus::Verified),
        None,
        &[ChatTurn::user("hi")],
    );
    assert!(result.is_err(), "{result:?}");
}

#[test]
fn a_record_the_client_cannot_use_is_refused_with_a_reason() {
    // No provider and no OpenAI base URL: nothing to talk to.
    let bare = DiscoveredModel::at("http://127.0.0.1:9", "tiny").expect("record");
    let error = ClientBackend::default()
        .start(&bare, None, &[ChatTurn::user("hi")])
        .expect_err("refused");
    assert!(!error.is_empty());
}

#[test]
fn an_empty_key_is_refused_and_never_echoed() {
    let error = ClientBackend::default()
        .start(
            &model_with(TlsStatus::Verified),
            Some(String::new()),
            &[ChatTurn::user("hi")],
        )
        .expect_err("refused");
    assert!(!error.contains("s3cr3t"), "{error}");
}

#[test]
fn the_history_maps_roles_in_order() {
    let request = request_of(&[
        ChatTurn::user("one"),
        ChatTurn::assistant("two"),
        ChatTurn::user("three"),
    ]);
    let roles: Vec<_> = request
        .messages
        .iter()
        .map(|m| match m {
            Message::Human(_) => "human",
            Message::Ai(_) => "ai",
            _ => "other",
        })
        .collect();
    assert_eq!(roles, ["human", "ai", "human"]);
}

#[test]
fn events_map_one_to_one_and_tool_call_fragments_are_not_shown() {
    assert_eq!(
        raw_event(ChatEvent::TextDelta("a".into())),
        Some(RawEvent::Text("a".into()))
    );
    assert_eq!(
        raw_event(ChatEvent::ReasoningDelta("r".into())),
        Some(RawEvent::Reasoning("r".into()))
    );
    assert_eq!(raw_event(ChatEvent::tool_call_start(0, "f")), None);
    assert_eq!(raw_event(ChatEvent::tool_call_delta(0, "{")), None);
    let object = ToolCall::new("c1", "get_weather", json!({"city": "Oslo"}));
    assert_eq!(
        raw_event(ChatEvent::ToolCallEnd(object)),
        Some(RawEvent::ToolCall {
            name: "get_weather".into(),
            arguments: r#"{"city":"Oslo"}"#.into(),
        })
    );
    let text = ToolCall::new("c2", "f", json!("{\"cut\":"));
    assert_eq!(
        raw_event(ChatEvent::ToolCallEnd(text)),
        Some(RawEvent::ToolCall {
            name: "f".into(),
            arguments: "{\"cut\":".into(),
        })
    );
}

#[test]
fn done_carries_the_finish_reason_and_usage_when_both_counts_exist() {
    let done = |finish, usage| {
        let mut response = ChatResponse::new(AiMessage::new("x"), finish);
        if let Some(usage) = usage {
            response = response.with_usage(usage);
        }
        raw_event(ChatEvent::Done(response))
    };
    assert_eq!(
        done(
            FinishReason::Length,
            Some(ClientUsage::new(Some(3), Some(2)))
        ),
        Some(RawEvent::Done {
            stop: RawStop::Note("truncated (max tokens)".into()),
            usage: Some(Usage {
                input: 3,
                output: 2
            }),
        })
    );
    assert_eq!(
        done(
            FinishReason::ContentFilter,
            Some(ClientUsage::new(Some(3), None))
        ),
        Some(RawEvent::Done {
            stop: RawStop::Note("finished: content_filter".into()),
            usage: None,
        })
    );
    assert_eq!(
        done(FinishReason::Other("weird".into()), None),
        Some(RawEvent::Done {
            stop: RawStop::Note("finished: weird".into()),
            usage: None,
        })
    );
}

/// What a turn on `model` sends through the sanitising boundary.
async fn run(model: MockChatModel) -> Vec<ChatEnvelope> {
    let mut handle = spawn_turn(
        Arc::new(model),
        ChatRequest::from("hi"),
        model_with(TlsStatus::Verified),
    );
    let (out, mut seen) = mpsc::channel(64);
    forward(1, handle.take_events(), out).await;
    let mut all = Vec::new();
    while let Some(envelope) = seen.recv().await {
        all.push(envelope);
    }
    all
}

#[tokio::test]
async fn a_scripted_turn_streams_and_ends_with_done() {
    let reply = ChatResponse::new(AiMessage::new("hello"), FinishReason::Stop);
    let mock = MockChatModel::new("tiny").reply_stream(vec![
        ChatEvent::TextDelta("hel".into()),
        ChatEvent::TextDelta("lo".into()),
        ChatEvent::Done(reply),
    ]);
    let all = run(mock).await;
    assert_eq!(all.len(), 3);
    assert!(matches!(
        &all[2].msg,
        ChatMsg::Done {
            stop: Stop::Completed,
            ..
        }
    ));
    assert!(all.iter().all(|e| e.generation == 1));
}

#[tokio::test]
async fn hostile_server_text_reaches_the_pane_without_control_or_bidi_characters() {
    const HOSTILE: &str =
        "a\u{1b}[31mred\u{1b}]52;c;AAAA\u{7}\u{202e}evil\u{200b}\u{feff}z\r\u{9b}";
    let reply = ChatResponse::new(
        AiMessage::new(HOSTILE),
        FinishReason::Other(format!("{HOSTILE}\nnext line")),
    );
    let mock = MockChatModel::new("tiny").reply_stream(vec![
        ChatEvent::TextDelta(HOSTILE.into()),
        ChatEvent::ReasoningDelta(HOSTILE.into()),
        ChatEvent::ToolCallEnd(ToolCall::new(
            "c",
            format!("tool{HOSTILE}"),
            json!({"k": HOSTILE}),
        )),
        ChatEvent::Done(reply),
    ]);
    let all = run(mock).await;
    assert_eq!(all.len(), 4);
    let mut shown = Vec::new();
    for envelope in &all {
        match &envelope.msg {
            ChatMsg::Text(t) | ChatMsg::Reasoning(t) | ChatMsg::Error(t) => shown.push(t.as_str()),
            ChatMsg::ToolCall { name, arguments } => {
                shown.push(name.as_str());
                shown.push(arguments.as_str());
            }
            ChatMsg::Done {
                stop: Stop::Note(t),
                ..
            } => shown.push(t.as_str()),
            _ => {}
        }
    }
    assert_eq!(shown.len(), 5);
    for text in shown {
        for c in text.chars() {
            let allowed = !c.is_control() || c == '\n' || c == '\t';
            assert!(allowed, "{c:?} in {text:?}");
            assert!(
                !matches!(c, '\u{202e}' | '\u{200b}' | '\u{feff}'),
                "{c:?} in {text:?}"
            );
        }
    }
}

#[tokio::test]
async fn an_unreachable_server_ends_the_turn_with_one_error_event() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().expect("addr");
    drop(listener);
    let mut model = DiscoveredModel::at(&format!("http://{addr}"), "tiny").expect("record");
    model.endpoint = model.endpoint.with_provider(ProviderId::OLLAMA);
    let mut handle = ClientBackend::default()
        .start(&model, None, &[ChatTurn::user("hi")])
        .expect("a turn starts");
    let (out, mut seen) = mpsc::channel(8);
    forward(7, handle.take_events(), out).await;
    let first = seen.recv().await.expect("an event");
    assert!(matches!(first.msg, ChatMsg::Error(_)), "{first:?}");
    assert!(seen.recv().await.is_none());
}

#[tokio::test]
async fn cancelling_the_handle_stops_the_task() {
    // A script that never ends its stream: the model yields one event and then the mock is exhausted, so
    // use a client against a closed port instead and just check cancel does not panic and closes the channel.
    let mock = MockChatModel::new("tiny").reply_stream(vec![ChatEvent::TextDelta("x".into())]);
    let mut handle = spawn_turn(
        Arc::new(mock),
        ChatRequest::from("hi"),
        model_with(TlsStatus::Verified),
    );
    handle.cancel();
    assert!(handle.events.recv().await.is_none());
}

// ---- Error wording (UX-H1): real `ClientError`s from small raw servers ----

const KEY_CANARY: &str = "sk-tui-wording-canary-5e2d91";

/// A server that answers its first request with `reply` (when given) and then, if `hold`, keeps the
/// connection open and silent for a few seconds. Returns the base URL.
fn raw_server(reply: Option<&'static str>, hold: bool) -> String {
    use std::io::{Read, Write};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
    let port = listener.local_addr().expect("addr").port();
    std::thread::spawn(move || {
        let Ok((mut socket, _)) = listener.accept() else {
            return;
        };
        let mut buf = [0_u8; 4096];
        let _ = socket.read(&mut buf);
        if let Some(reply) = reply {
            let _ = socket.write_all(reply.as_bytes());
            let _ = socket.flush();
        }
        if hold {
            std::thread::sleep(std::time::Duration::from_secs(4));
        }
    });
    format!("127.0.0.1:{port}")
}

/// A record for the server at `host_port`, on the OpenAI-compatible wire, with `scheme`.
fn record_for(scheme: &str, host_port: &str) -> DiscoveredModel {
    let base = format!("{scheme}://{host_port}");
    let mut record = DiscoveredModel::at(&base, "tiny").expect("record");
    record.endpoint = record.endpoint.with_provider(ProviderId::VLLM);
    record.endpoint.openai_base_url =
        Some(llm_discovery_client::Url::parse(&format!("{base}/v1")).expect("url"));
    record
}

/// The error a chat on `record` returns, with `key` and `options`.
async fn error_of(
    record: &DiscoveredModel,
    key: Option<&str>,
    options: &ClientOptions,
) -> ClientError {
    let key = key.map(|k| ApiKey::new(k).expect("a key"));
    let client = chat_model_with(record, key, options).expect("a client");
    client
        .chat(ChatRequest::from("hi"))
        .await
        .expect_err("the call fails")
}

const UNAUTHORIZED: &str =
    "HTTP/1.1 401 Unauthorized\r\ncontent-length: 0\r\nconnection: close\r\n\r\n";

#[tokio::test]
async fn a_stall_before_the_first_byte_says_the_model_may_be_loading() {
    let record = record_for("http", &raw_server(None, true));
    let options = ClientOptions::builder()
        .first_byte_timeout(Some(std::time::Duration::from_millis(300)))
        .build()
        .expect("options");
    let error = error_of(&record, None, &options).await;
    assert!(
        matches!(
            error,
            ClientError::Stalled {
                phase: llm_discovery_client::StallPhase::FirstByte,
                ..
            }
        ),
        "{error:?}"
    );
    let text = describe(&error, &record);
    assert!(text.starts_with("no reply after "), "{text}");
    assert!(
        text.ends_with("the model may still be loading. Alt-A retries"),
        "{text}"
    );
    for library_advice in ["first_byte_timeout", "stream()", "raise"] {
        assert!(!text.contains(library_advice), "{text}");
    }
}

#[tokio::test]
async fn a_stall_between_chunks_gets_the_same_wording() {
    // The head and one SSE comment chunk, then silence: the idle timer runs from the first chunk.
    let head = "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\n\r\n6\r\n: hi\n\n\r\n";
    let record = record_for("http", &raw_server(Some(head), true));
    let options = ClientOptions::builder()
        .stream_idle_timeout(Some(std::time::Duration::from_millis(300)))
        .build()
        .expect("options");
    let client = chat_model_with(&record, None, &options).expect("a client");
    let error = client
        .stream(ChatRequest::from("hi"))
        .collect_response()
        .await
        .expect_err("the stream stalls");
    assert!(
        matches!(
            error,
            ClientError::Stalled {
                phase: llm_discovery_client::StallPhase::BetweenChunks,
                ..
            }
        ),
        "{error:?}"
    );
    let text = describe(&error, &record);
    assert!(text.starts_with("no reply after "), "{text}");
    assert!(text.contains("Alt-A retries"), "{text}");
    assert!(!text.contains("stream_idle_timeout"), "{text}");
}

#[tokio::test]
async fn a_401_without_a_key_names_the_variable_and_the_rescan() {
    let record = record_for("http", &raw_server(Some(UNAUTHORIZED), false));
    let error = error_of(&record, None, &ClientOptions::default()).await;
    assert!(
        matches!(
            error,
            ClientError::Unauthorized {
                key_sent: false,
                ..
            }
        ),
        "{error:?}"
    );
    let text = describe(&error, &record);
    assert_eq!(text, key_choice::required_notice(Some(&ProviderId::VLLM)));
    assert!(text.contains("LLM_DISCOVERY_TOKEN_VLLM"), "{text}");
    assert!(text.contains("press `s` to rescan"), "{text}");
    assert!(!text.contains("pass one to the factory"), "{text}");
}

#[tokio::test]
async fn a_401_with_a_key_names_the_variable_it_came_from_and_never_the_key() {
    let mut record = record_for("http", &raw_server(Some(UNAUTHORIZED), false));
    record.endpoint.credential_tier = Some(llm_discovery::CredentialTier::Provider);
    let error = error_of(&record, Some(KEY_CANARY), &ClientOptions::default()).await;
    assert!(
        matches!(error, ClientError::Unauthorized { key_sent: true, .. }),
        "{error:?}"
    );
    let text = describe(&error, &record);
    assert_eq!(text, "the key from LLM_DISCOVERY_TOKEN_VLLM was refused");
    assert!(!text.contains(KEY_CANARY));

    // A key with no variable behind it (set in code) is refused without naming one.
    let mut programmatic = record_for("http", &raw_server(Some(UNAUTHORIZED), false));
    programmatic.endpoint.credential_tier = Some(llm_discovery::CredentialTier::Host);
    let error = error_of(&programmatic, Some(KEY_CANARY), &ClientOptions::default()).await;
    assert_eq!(describe(&error, &programmatic), "the key was refused");
}

#[tokio::test]
async fn a_tls_failure_says_to_start_the_tui_with_ca_file() {
    // An https URL on a server that speaks plain HTTP: the handshake cannot succeed.
    let record = record_for("https", &raw_server(Some(UNAUTHORIZED), false));
    let error = error_of(&record, Some(KEY_CANARY), &ClientOptions::default()).await;
    assert!(matches!(error, ClientError::Tls { .. }), "{error:?}");
    let text = describe(&error, &record);
    assert!(text.contains("--ca-file <file>"), "{text}");
    assert!(
        !text.contains("pass the server's CA with ca_file"),
        "{text}"
    );
    assert!(!text.contains(KEY_CANARY));
}

#[tokio::test]
async fn every_other_error_keeps_the_library_text() {
    let record = record_for(
        "http",
        &raw_server(
            Some(
                "HTTP/1.1 500 Internal Server Error\r\ncontent-length: 0\r\nconnection: close\r\n\r\n",
            ),
            false,
        ),
    );
    let error = error_of(&record, None, &ClientOptions::default()).await;
    assert!(
        matches!(error, ClientError::Status { status: 500, .. }),
        "{error:?}"
    );
    assert_eq!(describe(&error, &record), error.to_string());
}
