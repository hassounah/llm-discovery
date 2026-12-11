//! K2 conformance: rig substitutes a text placeholder for a part or a tool image it cannot send. `precheck`
//! refuses every such part first (D19), so no accepted request may ever carry one. Each case sends what the
//! wire accepts and asserts that no placeholder constant of rig appears in the captured body.

#![allow(clippy::expect_used)] // test helpers outside `#[test]` fns

use llm_discovery::{DiscoveredModel, ProviderId};
use rig_core::completion::history::{
    AUDIO_UNSENDABLE, DOCUMENT_UNSENDABLE, IMAGE_OMITTED, IMAGE_UNSENDABLE, TOOL_IMAGE_ATTACHED,
    TOOL_IMAGE_OMITTED, TOOL_IMAGES_HEADING, VIDEO_UNSENDABLE,
};
use url::Url;
use wiremock::matchers::method;
use wiremock::{Mock, MockServer, ResponseTemplate};

use crate::chat::ChatRequest;
use crate::message::{ContentPart, Message, ToolCall, ToolOutput};

const PLACEHOLDERS: [&str; 8] = [
    IMAGE_OMITTED,
    TOOL_IMAGE_OMITTED,
    IMAGE_UNSENDABLE,
    AUDIO_UNSENDABLE,
    VIDEO_UNSENDABLE,
    DOCUMENT_UNSENDABLE,
    TOOL_IMAGE_ATTACHED,
    TOOL_IMAGES_HEADING,
];

const OPENAI_REPLY: &str = r#"{"id":"c","object":"chat.completion","created":1,"model":"tiny","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}"#;
const OLLAMA_REPLY: &str = r#"{"model":"tiny","created_at":"2026-01-01T00:00:00Z","message":{"role":"assistant","content":"ok"},"done":true,"done_reason":"stop"}"#;

fn url(text: &str) -> Url {
    Url::parse(text).expect("url")
}

/// Sends `request` over the wire of `provider` and returns the body the server received.
async fn captured(provider: ProviderId, openai: bool, request: ChatRequest) -> String {
    let server = MockServer::start().await;
    let reply = if openai { OPENAI_REPLY } else { OLLAMA_REPLY };
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(reply, "application/json"))
        .mount(&server)
        .await;
    let mut record = DiscoveredModel::at(&server.uri(), "tiny").expect("record");
    record.endpoint = record.endpoint.with_provider(provider);
    if openai {
        record.endpoint.openai_base_url = Some(url(&format!("{}/v1", server.uri())));
    }
    let client = crate::chat_model(&record, None).expect("client");
    client.chat(request).await.expect("the request is accepted");
    let received = server.received_requests().await.expect("recorded");
    String::from_utf8(received.first().expect("a request").body.clone()).expect("utf-8 body")
}

fn assert_clean(body: &str, what: &str) {
    for placeholder in PLACEHOLDERS {
        assert!(
            !body.contains(placeholder),
            "{what}: rig's placeholder {placeholder:?} reached the wire: {body}"
        );
    }
}

fn human(parts: Vec<ContentPart>) -> ChatRequest {
    ChatRequest::new(vec![Message::human_parts(parts)])
}

#[tokio::test]
async fn accepted_parts_on_the_openai_wire_never_carry_a_placeholder() {
    let cases = [
        ("image bytes", ContentPart::image_bytes(b"png", "image/png")),
        (
            "image url",
            ContentPart::image_url(url("http://x.test/a.png")),
        ),
        ("audio bytes", ContentPart::audio_bytes(b"wav", "audio/wav")),
        ("video bytes", ContentPart::video_bytes(b"mp4", "video/mp4")),
        ("pdf", ContentPart::pdf_bytes(b"%PDF-1.4")),
        ("text document", ContentPart::document_text("plain")),
    ];
    for (what, part) in cases {
        let body = captured(
            ProviderId::VLLM,
            true,
            human(vec![ContentPart::text("look"), part]),
        )
        .await;
        assert_clean(&body, what);
    }
}

#[tokio::test]
async fn accepted_parts_on_ollama_native_never_carry_a_placeholder() {
    let cases = [
        ("image bytes", ContentPart::image_bytes(b"png", "image/png")),
        ("text document", ContentPart::document_text("plain")),
    ];
    for (what, part) in cases {
        let body = captured(
            ProviderId::OLLAMA,
            false,
            human(vec![ContentPart::text("look"), part]),
        )
        .await;
        assert_clean(&body, what);
    }
}

#[tokio::test]
async fn tool_results_never_carry_a_placeholder_on_either_wire() {
    let call = ToolCall::new("call_1", "look", serde_json::json!({}));
    for (provider, openai) in [(ProviderId::VLLM, true), (ProviderId::OLLAMA, false)] {
        for output in [
            ToolOutput::text("seen"),
            ToolOutput::json(serde_json::json!({"n": 1})),
        ] {
            let request = ChatRequest::new(vec![
                Message::human("go"),
                crate::message::AiMessage::new("")
                    .with_tool_call(call.clone())
                    .into(),
                Message::tool(&call, output),
            ])
            .tool(crate::message::ToolSpec::new(
                "look",
                "look",
                serde_json::json!({"type": "object"}),
            ));
            let body = captured(provider.clone(), openai, request).await;
            assert_clean(&body, "tool result");
        }
    }
}

/// Whatever `precheck` lets through for a base64 media type must leave no placeholder in the body; the
/// types it refuses never reach the wire. A new rig that maps fewer types makes this fail, not a user.
#[tokio::test]
async fn every_media_type_is_either_refused_or_sent_without_a_placeholder() {
    let features = super::dialects::features(
        crate::options::Protocol::OpenAiCompatible,
        Some(&ProviderId::VLLM),
    );
    let mut sent = 0;
    let mut refused = 0;
    for mime in [
        "image/png",
        "image/jpeg",
        "image/gif",
        "image/webp",
        "image/heic",
        "image/svg+xml",
        "image/x-weird",
        "",
    ] {
        let part: ContentPart = serde_json::from_value(serde_json::json!({
            "type": "image", "source": {"kind": "base64", "data": "AAEC"},
            "mime_type": (!mime.is_empty()).then_some(mime)
        }))
        .expect("part");
        let request = human(vec![ContentPart::text("look"), part]);
        if crate::backend::precheck(
            crate::options::Protocol::OpenAiCompatible,
            features,
            &request,
        )
        .is_ok()
        {
            let body = captured(ProviderId::VLLM, true, request).await;
            assert_clean(&body, mime);
            sent += 1;
        } else {
            refused += 1;
        }
    }
    assert!(sent >= 4 && refused >= 2, "sent {sent}, refused {refused}");
}
