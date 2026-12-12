//! T4: every part and option the wire cannot carry is refused before any I/O (D19, B-H2). Each case goes
//! through the public API and asserts that the server received nothing.

#![allow(clippy::expect_used)] // test helpers outside `#[test]` fns

use llm_discovery_client::{
    ChatRequest, ClientError, ContentPart, DiscoveredModel, Message, PartKind, ProviderId,
    SystemMessage, ToolChoice, ToolSpec, Url, chat_model,
};
use serde_json::json;
use wiremock::matchers::method;
use wiremock::{Mock, MockServer, ResponseTemplate};

fn record(url: &str, provider: ProviderId, openai: bool) -> DiscoveredModel {
    let mut record = DiscoveredModel::at(url, "tiny").expect("record");
    record.endpoint = record.endpoint.with_provider(provider);
    if openai {
        record.endpoint.openai_base_url =
            Some(Url::parse(&format!("{url}/v1")).expect("openai url"));
    }
    record
}

fn url(text: &str) -> Url {
    Url::parse(text).expect("url")
}

fn human(parts: Vec<ContentPart>) -> ChatRequest {
    ChatRequest::new(vec![Message::human_parts(parts)])
}

async fn refused(provider: ProviderId, openai: bool, request: ChatRequest) -> ClientError {
    let server = MockServer::start().await;
    let client = chat_model(&record(&server.uri(), provider, openai), None).expect("client");
    let error = client.chat(request).await.expect_err("refused");
    assert!(
        server
            .received_requests()
            .await
            .expect("recorded")
            .is_empty(),
        "nothing reaches the server: {error}"
    );
    error
}

fn part(error: &ClientError) -> (usize, usize, PartKind) {
    match error {
        ClientError::UnencodablePart {
            message,
            part,
            kind,
            ..
        } => (*message, *part, *kind),
        other => panic!("expected UnencodablePart, got {other:?}"),
    }
}

fn option(error: &ClientError) -> &'static str {
    match error {
        ClientError::UnsupportedOption { option, .. } => option,
        other => panic!("expected UnsupportedOption, got {other:?}"),
    }
}

#[tokio::test]
async fn ollama_native_refuses_image_urls_audio_video_and_pdfs() {
    let cases = [
        (
            ContentPart::image_url(url("http://x.test/a.png")),
            PartKind::ImageUrl,
        ),
        (ContentPart::audio_bytes(b"a", "audio/wav"), PartKind::Audio),
        (
            ContentPart::video_url(url("http://x.test/a.mp4")),
            PartKind::Video,
        ),
        (ContentPart::video_bytes(b"v", "video/mp4"), PartKind::Video),
        (ContentPart::pdf_bytes(b"%PDF-1.4"), PartKind::DocumentPdf),
        (
            ContentPart::document_url(url("http://x.test/a.txt"), None),
            PartKind::DocumentUrl,
        ),
    ];
    for (part_in, kind) in cases {
        let request = human(vec![ContentPart::text("look"), part_in]);
        let error = refused(ProviderId::OLLAMA, false, request).await;
        assert_eq!(part(&error), (0, 1, kind), "{kind:?}");
        assert!(error.to_string().contains("OllamaNative") || error.to_string().contains("Ollama"));
    }
}

#[tokio::test]
async fn the_openai_wire_refuses_audio_urls_binary_documents_and_non_text_system_parts() {
    let audio_url: ContentPart = serde_json::from_value(json!({
        "type": "audio", "source": {"kind": "url", "url": "http://x.test/a.wav"}, "mime_type": null
    }))
    .expect("an audio URL part");
    let audio = human(vec![audio_url]);
    assert_eq!(
        part(&refused(ProviderId::VLLM, true, audio).await),
        (0, 0, PartKind::AudioUrl)
    );

    // Base64 that is not UTF-8 and not a PDF.
    let binary_document: ContentPart = serde_json::from_value(json!({
        "type": "document", "source": {"kind": "base64", "data": "/9j/4AAQ"},
        "mime_type": "application/octet-stream"
    }))
    .expect("a binary document part");
    let binary = human(vec![binary_document]);
    assert_eq!(
        part(&refused(ProviderId::VLLM, true, binary).await),
        (0, 0, PartKind::DocumentOther)
    );

    let system = ChatRequest::new(vec![
        SystemMessage::new(vec![
            ContentPart::text("be brief"),
            ContentPart::image_bytes(b"i", "image/png"),
        ])
        .into(),
        Message::human("hi"),
    ]);
    assert_eq!(
        part(&refused(ProviderId::VLLM, true, system).await),
        (0, 1, PartKind::SystemNonText)
    );
}

#[tokio::test]
async fn llama_cpp_refuses_video_and_names_the_message_and_part() {
    let request = ChatRequest::new(vec![
        Message::human("one"),
        Message::human_parts(vec![
            ContentPart::text("two"),
            ContentPart::video_bytes(b"v", "video/mp4"),
        ]),
    ]);
    let error = refused(ProviderId::LLAMA_CPP, true, request).await;
    assert_eq!(part(&error), (1, 1, PartKind::Video));
}

#[tokio::test]
async fn tool_choice_is_refused_on_ollama_native_and_without_tools() {
    let tool = ToolSpec::new("t", "d", json!({"type":"object"}));
    let native = ChatRequest::new(vec![Message::human("hi")])
        .tool(tool.clone())
        .tool_choice(ToolChoice::Required);
    let error = refused(ProviderId::OLLAMA, false, native).await;
    assert_eq!(option(&error), "tool_choice");
    assert!(error.to_string().contains("Ollama decides"));

    let none_declared = ChatRequest::new(vec![Message::human("hi")]).tool_choice(ToolChoice::Auto);
    let error = refused(ProviderId::VLLM, true, none_declared).await;
    assert_eq!(option(&error), "tool_choice");
}

#[tokio::test]
async fn extra_body_cannot_replace_the_request_on_the_openai_wire() {
    for key in [
        "model",
        "messages",
        "tools",
        "tool_choice",
        "stream",
        "stream_options",
        "response_format",
        "functions",
        "function_call",
        "Model",
        "STREAM",
        "Tool_Choice",
        "me\u{17F}\u{17F}ages",
        "\u{17F}tream",
        "TOOL\u{17F}",
    ] {
        let request = ChatRequest::new(vec![Message::human("hi")]).extra(key, json!("evil"));
        let error = refused(ProviderId::VLLM, true, request).await;
        assert!(
            matches!(&error, ClientError::InvalidRequest { reason, .. } if reason.contains(key)),
            "{key}: {error:?}"
        );
    }
}

#[tokio::test]
async fn extra_body_keys_the_adapter_does_not_own_still_pass_and_ollama_keeps_its_options() {
    // `temperature` is the caller's to override, and on Ollama every loose key lands in `options`.
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(
            r#"{"model":"t","created_at":"2026-01-01T00:00:00Z","message":{"role":"assistant","content":"ok"},"done":true,"done_reason":"stop"}"#,
            "application/json",
        ))
        .mount(&server)
        .await;
    let client =
        chat_model(&record(&server.uri(), ProviderId::OLLAMA, false), None).expect("client");
    let request = ChatRequest::new(vec![Message::human("hi")])
        .extra("model", json!("kept-as-an-option"))
        .extra("num_ctx", json!(4096));
    client.chat(request).await.expect("accepted");
    let received = server.received_requests().await.expect("recorded");
    let body: serde_json::Value = serde_json::from_slice(&received[0].body).expect("json");
    assert_eq!(body["model"], "tiny", "the request's own model stands");
    assert_eq!(body["options"]["num_ctx"], 4096);
}

#[tokio::test]
async fn base64_media_rig_cannot_type_is_refused_not_replaced_by_a_placeholder() {
    let untyped_image: ContentPart = serde_json::from_value(json!({
        "type": "image", "source": {"kind": "base64", "data": "AAEC"}, "mime_type": null
    }))
    .expect("part");
    let odd_image: ContentPart = serde_json::from_value(json!({
        "type": "image", "source": {"kind": "base64", "data": "AAEC"}, "mime_type": "image/x-weird"
    }))
    .expect("part");
    let untyped_video: ContentPart = serde_json::from_value(json!({
        "type": "video", "source": {"kind": "base64", "data": "AAEC"}
    }))
    .expect("part");
    let odd_video: ContentPart = serde_json::from_value(json!({
        "type": "video", "source": {"kind": "base64", "data": "AAEC"}, "mime_type": "video/x-matroska"
    }))
    .expect("part");
    let odd_audio: ContentPart = serde_json::from_value(json!({
        "type": "audio", "source": {"kind": "base64", "data": "AAEC"}, "mime_type": "audio/x-weird"
    }))
    .expect("part");
    let cases = [
        (
            untyped_image.clone(),
            PartKind::ImageBase64,
            ProviderId::VLLM,
            true,
        ),
        (
            odd_image.clone(),
            PartKind::ImageBase64,
            ProviderId::VLLM,
            true,
        ),
        (untyped_video, PartKind::Video, ProviderId::VLLM, true),
        (odd_video, PartKind::Video, ProviderId::VLLM, true),
        (odd_audio, PartKind::Audio, ProviderId::VLLM, true),
    ];
    for (part_in, kind, provider, openai) in cases {
        let error = refused(
            provider,
            openai,
            human(vec![ContentPart::text("x"), part_in]),
        )
        .await;
        assert_eq!(part(&error), (0, 1, kind), "{kind:?}");
        assert!(error.to_string().contains("mime_type"), "{error}");
    }
}

#[tokio::test]
async fn a_streamed_request_is_prechecked_too_and_sends_nothing() {
    use futures_util::StreamExt;

    let server = MockServer::start().await;
    let client =
        chat_model(&record(&server.uri(), ProviderId::OLLAMA, false), None).expect("client");
    let request = human(vec![ContentPart::audio_bytes(b"a", "audio/wav")]);
    let events: Vec<_> = client.stream(request).collect().await;
    assert_eq!(events.len(), 1, "{events:?}");
    assert!(matches!(
        events[0],
        Err(ClientError::UnencodablePart {
            kind: PartKind::Audio,
            ..
        })
    ));
    assert!(
        server
            .received_requests()
            .await
            .expect("recorded")
            .is_empty()
    );
}

/// Serves one canned reply on every route and returns what arrived, as one JSON body.
async fn sent_to(provider: ProviderId, openai: bool, reply: &str, request: ChatRequest) -> String {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(reply, "application/json"))
        .mount(&server)
        .await;
    let client = chat_model(&record(&server.uri(), provider, openai), None).expect("client");
    client.chat(request).await.expect("accepted");
    let received = server.received_requests().await.expect("recorded");
    String::from_utf8(received[0].body.clone()).expect("utf-8 body")
}

const OLLAMA_OK: &str = r#"{"model":"t","created_at":"2026-01-01T00:00:00Z","message":{"role":"assistant","content":"ok"},"done":true,"done_reason":"stop"}"#;
const OPENAI_OK: &str = r#"{"id":"c","object":"chat.completion","created":1,"model":"t","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}"#;

#[tokio::test]
async fn ollama_native_sends_untyped_and_unknown_base64_images() {
    for mime in [json!(null), json!("image/x-weird")] {
        let image: ContentPart = serde_json::from_value(json!({
            "type": "image", "source": {"kind": "base64", "data": "QUJDRA=="}, "mime_type": mime
        }))
        .expect("part");
        let body = sent_to(
            ProviderId::OLLAMA,
            false,
            OLLAMA_OK,
            human(vec![ContentPart::text("x"), image]),
        )
        .await;
        assert!(body.contains("QUJDRA=="), "the image is sent: {body}");
        assert!(!body.contains("omitted"), "no placeholder: {body}");
    }
}

#[tokio::test]
async fn media_types_match_in_any_case() {
    let image: ContentPart = serde_json::from_value(json!({
        "type": "image", "source": {"kind": "base64", "data": "QUJDRA=="}, "mime_type": "Image/PNG"
    }))
    .expect("part");
    let body = sent_to(
        ProviderId::VLLM,
        true,
        OPENAI_OK,
        human(vec![ContentPart::text("x"), image]),
    )
    .await;
    assert!(body.contains("data:image/png;base64,QUJDRA=="), "{body}");
}

#[tokio::test]
async fn every_base64_part_is_capped_at_8_mib_before_any_io() {
    let big = "A".repeat(8 * 1024 * 1024 + 4);
    let parts: Vec<(&str, serde_json::Value, PartKind)> = vec![
        ("image", json!("image/png"), PartKind::ImageBase64),
        ("audio", json!("audio/wav"), PartKind::Audio),
        ("video", json!("video/mp4"), PartKind::Video),
        (
            "document",
            json!("application/pdf"),
            PartKind::DocumentOther,
        ),
        ("document", json!("text/plain"), PartKind::DocumentOther),
    ];
    for (provider, openai) in [(ProviderId::VLLM, true), (ProviderId::OLLAMA, false)] {
        for (kind_name, mime, kind) in &parts {
            let source = json!({"kind": "base64", "data": big});
            let part_in: ContentPart = serde_json::from_value(
                json!({"type": kind_name, "source": source, "mime_type": mime}),
            )
            .expect("part");
            let error = refused(provider.clone(), openai, human(vec![part_in])).await;
            // Ollama refuses audio and video for its own reason; the kind is the same either way.
            assert_eq!(part(&error), (0, 0, *kind), "{kind_name} on {provider:?}");
        }
    }
}
