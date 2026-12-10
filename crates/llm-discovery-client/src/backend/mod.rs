//! Backend selection. The rig backend is the only one (private, D1).
//!
//! [`Backend`] is the internal seam the clients sit on: `ChatClient` and `EmbeddingClient` hold an
//! `Arc<dyn Backend>`, so they are complete before the rig wiring (2.3a-1) exists. Step 2.3a-2 adds
//! `precheck` below it.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use base64::Engine as _;

use crate::chat::{ChatRequest, ChatResponse, ChatStream};
use crate::embed::{EmbeddingRequest, Embeddings};
use crate::error::{ClientError, PartKind};
use crate::message::{ContentPart, DocumentSource, MediaSource, Message};
use crate::options::Protocol;

mod rig;

pub(crate) use rig::RigBackend;

/// A boxed, sendable future.
pub(crate) type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// What a chat or embedding client needs from the wire below it. Every error it returns has already
/// been through the scrub pipeline.
pub(crate) trait Backend: Send + Sync {
    /// One unary chat call.
    fn chat(&self, request: ChatRequest) -> BoxFuture<'_, Result<ChatResponse, ClientError>>;

    /// One streamed chat call. Errors arrive in-band.
    fn stream(&self, request: ChatRequest) -> ChatStream;

    /// One embedding call.
    fn embed(&self, request: EmbeddingRequest) -> BoxFuture<'_, Result<Embeddings, ClientError>>;

    /// The same endpoint and transport, bound to another model id.
    fn with_model(&self, model_id: &str) -> Arc<dyn Backend>;
}

/// What a wire accepts beyond its protocol: the facts of the dialect that `precheck` needs (D19).
#[derive(Debug, Clone, Copy)]
pub(crate) struct WireFeatures {
    /// Whether `response_format` reaches the model.
    pub(crate) response_format: bool,
    /// Whether tools reach the model.
    pub(crate) tools: bool,
    /// Whether the server takes `video_url` parts.
    pub(crate) video: bool,
}

/// Refuses what the wire format cannot express, before any I/O (D19). It never reads `card.features`
/// (R8): it reflects only what the format can carry, and everything else (a model that cannot see images,
/// a server that rejects audio) is sent as it is and answered by the server.
///
/// The table is §6.2 of the TRD: every `N (ours)` cell is refused here, so that rig never substitutes a
/// placeholder for a part or drops an option.
///
/// # Errors
///
/// [`ClientError::UnencodablePart`] naming the message and part, or [`ClientError::UnsupportedOption`].
pub(crate) fn precheck(
    protocol: Protocol,
    features: WireFeatures,
    request: &ChatRequest,
) -> Result<(), ClientError> {
    let native = protocol == Protocol::OllamaNative;
    for (m, message) in request.messages.iter().enumerate() {
        match message {
            Message::System(system) => {
                for (p, part) in system.content.iter().enumerate() {
                    if !matches!(part, ContentPart::Text { .. }) {
                        return Err(ClientError::unencodable_part(
                            m,
                            p,
                            PartKind::SystemNonText,
                            protocol,
                            "move non-text parts to a user message",
                        ));
                    }
                }
            }
            Message::Human(human) => {
                for (p, part) in human.content.iter().enumerate() {
                    if let Some((kind, advice)) = refused_part(native, features, part) {
                        return Err(ClientError::unencodable_part(m, p, kind, protocol, advice));
                    }
                }
            }
            Message::Ai(_) | Message::Tool(_) => {}
        }
    }
    if request.tool_choice.is_some() {
        if native {
            return Err(ClientError::unsupported_option(
                "tool_choice",
                protocol,
                "omit tool_choice; Ollama decides",
            ));
        }
        if request.tools.is_empty() {
            return Err(ClientError::unsupported_option(
                "tool_choice",
                protocol,
                "declare a tool, or omit tool_choice",
            ));
        }
    }
    if !request.tools.is_empty() && !features.tools {
        return Err(ClientError::unsupported_option(
            "tools",
            protocol,
            "this server takes no tools; omit them",
        ));
    }
    if request.response_format.is_some() && !features.response_format {
        return Err(ClientError::unsupported_option(
            "response_format",
            protocol,
            "this server takes no response_format; ask for JSON in the prompt and use parse_json",
        ));
    }
    Ok(())
}

/// The `N (ours)` cells for one user part.
fn refused_part(
    native: bool,
    features: WireFeatures,
    part: &ContentPart,
) -> Option<(PartKind, &'static str)> {
    match part {
        ContentPart::Text { .. } => None,
        ContentPart::Image { source, .. } => match source {
            MediaSource::Url { .. } if native => Some((
                PartKind::ImageUrl,
                "download the image and send it as base64",
            )),
            _ => None,
        },
        ContentPart::Audio { source, .. } => {
            if native {
                Some((
                    PartKind::Audio,
                    "Ollama's native API takes no audio; use an OpenAI-compatible endpoint",
                ))
            } else if matches!(source, MediaSource::Url { .. }) {
                Some((PartKind::AudioUrl, "send the audio as base64"))
            } else {
                None
            }
        }
        ContentPart::Video { .. } => {
            if native {
                Some((
                    PartKind::Video,
                    "Ollama's native API takes no video; use an OpenAI-compatible endpoint",
                ))
            } else if !features.video {
                Some((
                    PartKind::Video,
                    "this server takes no video_url; send frames as images",
                ))
            } else {
                None
            }
        }
        ContentPart::Document { source, mime_type } => match source {
            DocumentSource::Text { .. } => None,
            DocumentSource::Url { .. } => Some((
                PartKind::DocumentUrl,
                "download the document and send it as base64, or send its text",
            )),
            DocumentSource::Base64 { data } => {
                if is_pdf(data, mime_type.as_deref()) {
                    native.then_some((
                        PartKind::DocumentPdf,
                        "extract the text and send it as a text document",
                    ))
                } else if utf8_from_base64(data).is_some() {
                    None
                } else {
                    Some((
                        PartKind::DocumentOther,
                        "send UTF-8 text as a text document",
                    ))
                }
            }
        },
    }
}

/// Whether a base64 document is a PDF, by its media type or by its `%PDF-` magic.
pub(crate) fn is_pdf(data: &str, mime_type: Option<&str>) -> bool {
    mime_type.is_some_and(|m| m.eq_ignore_ascii_case("application/pdf"))
        || data.starts_with("JVBER")
}

/// The text of a base64 document, when its bytes are UTF-8.
pub(crate) fn utf8_from_base64(data: &str) -> Option<String> {
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(data)
        .ok()?;
    String::from_utf8(bytes).ok()
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use url::Url;

    use super::*;
    use crate::message::{ToolChoice, ToolSpec};

    const ALL: WireFeatures = WireFeatures {
        response_format: true,
        tools: true,
        video: true,
    };

    fn human(parts: Vec<ContentPart>) -> ChatRequest {
        ChatRequest::new(vec![Message::human_parts(parts)])
    }

    fn tool() -> ToolSpec {
        ToolSpec::new("t", "d", json!({"type": "object"}))
    }

    #[test]
    fn what_every_wire_can_carry_passes() {
        let url = Url::parse("http://x.test/a.png").expect("url");
        let request = human(vec![
            ContentPart::text("hi"),
            ContentPart::image_bytes(b"i", "image/png"),
            ContentPart::document_text("plain"),
        ]);
        for protocol in [Protocol::OllamaNative, Protocol::OpenAiCompatible] {
            assert!(precheck(protocol, ALL, &request).is_ok(), "{protocol:?}");
        }
        // An image URL is fine on the OpenAI wire, and so are audio bytes and a PDF.
        let rich = human(vec![
            ContentPart::image_url(url),
            ContentPart::audio_bytes(b"a", "audio/wav"),
            ContentPart::pdf_bytes(b"%PDF-1.4"),
        ]);
        assert!(precheck(Protocol::OpenAiCompatible, ALL, &rich).is_ok());
    }

    #[test]
    fn a_utf8_base64_document_is_text_and_a_binary_one_is_not() {
        let text = human(vec![ContentPart::Document {
            source: DocumentSource::Base64 {
                data: base64::engine::general_purpose::STANDARD.encode("héllo"),
            },
            mime_type: Some("text/plain".to_owned()),
        }]);
        assert!(precheck(Protocol::OpenAiCompatible, ALL, &text).is_ok());
        assert!(precheck(Protocol::OllamaNative, ALL, &text).is_ok());
        let binary = human(vec![ContentPart::Document {
            source: DocumentSource::Base64 {
                data: base64::engine::general_purpose::STANDARD.encode([0xff, 0xfe, 0x00]),
            },
            mime_type: None,
        }]);
        assert!(matches!(
            precheck(Protocol::OpenAiCompatible, ALL, &binary),
            Err(ClientError::UnencodablePart {
                kind: PartKind::DocumentOther,
                ..
            })
        ));
        assert_eq!(utf8_from_base64("not base64!"), None);
        assert!(is_pdf("JVBERi0x", None));
        assert!(is_pdf("AAAA", Some("Application/PDF")));
        assert!(!is_pdf("AAAA", Some("text/plain")));
    }

    #[test]
    fn a_dialect_without_the_feature_refuses_the_option() {
        let no_tools = WireFeatures {
            tools: false,
            ..ALL
        };
        let with_tool = ChatRequest::new(vec![Message::human("hi")]).tool(tool());
        let error =
            precheck(Protocol::OpenAiCompatible, no_tools, &with_tool).expect_err("refused");
        assert!(matches!(
            error,
            ClientError::UnsupportedOption {
                option: "tools",
                ..
            }
        ));
        let no_format = WireFeatures {
            response_format: false,
            ..ALL
        };
        let with_format = ChatRequest::new(vec![Message::human("hi")])
            .response_format(crate::chat::ResponseFormat::json_object());
        let error =
            precheck(Protocol::OpenAiCompatible, no_format, &with_format).expect_err("refused");
        assert!(matches!(
            error,
            ClientError::UnsupportedOption {
                option: "response_format",
                ..
            }
        ));
        assert!(precheck(Protocol::OpenAiCompatible, ALL, &with_format).is_ok());
    }

    #[test]
    fn tool_choice_needs_a_declared_tool_and_is_refused_natively() {
        let base = ChatRequest::new(vec![Message::human("hi")]);
        let declared = base.clone().tool(tool()).tool_choice(ToolChoice::Required);
        assert!(precheck(Protocol::OpenAiCompatible, ALL, &declared).is_ok());
        assert!(precheck(Protocol::OllamaNative, ALL, &declared).is_err());
        let orphan = base.tool_choice(ToolChoice::Auto);
        assert!(precheck(Protocol::OpenAiCompatible, ALL, &orphan).is_err());
    }

    #[test]
    fn video_follows_the_dialect_on_the_openai_wire() {
        let request = human(vec![ContentPart::video_bytes(b"v", "video/mp4")]);
        assert!(precheck(Protocol::OpenAiCompatible, ALL, &request).is_ok());
        let no_video = WireFeatures {
            video: false,
            ..ALL
        };
        assert!(precheck(Protocol::OpenAiCompatible, no_video, &request).is_err());
    }
}
