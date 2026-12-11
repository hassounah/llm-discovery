//! The adapter over the client crate: option choices, event mapping, and hostile text (T16).

use llm_discovery::{DiscoveredModel, ProviderId, TlsStatus};
use llm_discovery_client::mock::MockChatModel;
use llm_discovery_client::{AiMessage, ChatResponse, ToolCall, Usage as ClientUsage};
use serde_json::json;

use super::*;
use crate::chat::task::{ChatEnvelope, ChatMsg, Finish, forward};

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
            finish: RawFinish::Length,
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
            finish: RawFinish::Other("content_filter".into()),
            usage: None,
        })
    );
    assert_eq!(
        done(FinishReason::Other("weird".into()), None),
        Some(RawEvent::Done {
            finish: RawFinish::Other("weird".into()),
            usage: None,
        })
    );
}

/// What a turn on `model` sends through the sanitising boundary.
async fn run(model: MockChatModel) -> Vec<ChatEnvelope> {
    let mut handle = spawn_turn(Arc::new(model), ChatRequest::from("hi"));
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
            finish: Finish::Stop,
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
                finish: Finish::Other(t),
                ..
            } => shown.push(t.as_str()),
            ChatMsg::Done { .. } => {}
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
    let mut handle = spawn_turn(Arc::new(mock), ChatRequest::from("hi"));
    handle.cancel();
    assert!(handle.events.recv().await.is_none());
}
