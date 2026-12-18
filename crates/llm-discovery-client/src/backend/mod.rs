//! Backend selection. The rig backend is the only one (private, D1).
//!
//! [`Backend`] is the internal seam the clients sit on: `ChatClient` and `EmbeddingClient` hold an
//! `Arc<dyn Backend>`, so they are complete before the rig wiring (2.3a-1) exists. Step 2.3a-2 adds
//! `precheck` below it.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use base64::Engine as _;

use crate::chat::{ChatRequest, ChatResponse, ChatStream, TokenCount};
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

    /// The model ids the server lists, as it wrote them (D6). A backend that cannot list refuses.
    fn list_models(&self) -> BoxFuture<'_, Result<Vec<String>, ClientError>> {
        Box::pin(async {
            Err(ClientError::invalid_request(
                "this backend cannot list models",
            ))
        })
    }

    /// How many tokens the server counts in `request`, when it has a route for it; `Ok(None)` when it has
    /// none or the backend does not know one. The future does not borrow `request`.
    fn count_tokens(
        &self,
        request: &ChatRequest,
    ) -> BoxFuture<'_, Result<Option<TokenCount>, ClientError>> {
        let _ = request;
        Box::pin(std::future::ready(Ok(None)))
    }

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
    /// Whether the wire can type a base64 part of a class from its media type; an untyped part would be
    /// replaced by a placeholder text (K2), so it is refused.
    pub(crate) typed: fn(MediaClass, Option<&str>) -> bool,
}

/// The three kinds of base64 media a user message may hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MediaClass {
    /// An image.
    Image,
    /// Audio.
    Audio,
    /// Video.
    Video,
}

/// The most base64 text one part may carry (8 MiB; about 6 MiB of bytes): images, audio, video and documents.
const MAX_BASE64_PART: usize = 8 * 1024 * 1024;

/// The `extra_body` keys that are the request itself on the OpenAI-compatible wire: a caller may not
/// replace them (the typed fields set what they carry).
const RESERVED_KEYS: [&str; 9] = [
    "model",
    "messages",
    "tools",
    "tool_choice",
    "stream",
    "stream_options",
    "response_format",
    "functions",
    "function_call",
];

/// Whether `key` names a reserved request key to a server. Go's `encoding/json` matches keys with
/// Unicode case folding, so `ſ` (U+017F) reads as `s` and `K` (U+212A) as `k`; both are folded before the
/// ASCII case-insensitive comparison.
fn is_reserved(key: &str) -> bool {
    is_one_of(key, &RESERVED_KEYS)
}

/// Whether `key` names one of `reserved` to a server, with the folding of [`is_reserved`]. Embedding
/// requests use it with their own list.
pub(crate) fn is_one_of(key: &str, reserved: &[&str]) -> bool {
    let folded: String = key
        .chars()
        .map(|c| match c {
            '\u{17F}' => 's',
            '\u{212A}' => 'k',
            other => other,
        })
        .collect();
    reserved
        .iter()
        .any(|reserved| reserved.eq_ignore_ascii_case(&folded))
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
    if !native
        && let Some(extra) = &request.extra_body
        && let Some(key) = extra.keys().find(|k| is_reserved(k))
    {
        return Err(ClientError::invalid_request(&format!(
            "`{key}` cannot be set through extra_body on the OpenAI-compatible wire; use the typed field"
        )));
    }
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

/// The advice for base64 media rig cannot type.
const UNTYPED: &str =
    "set a mime_type the wire knows (for example image/png, audio/wav, video/mp4)";

/// The kind of a base64 part over [`MAX_BASE64_PART`], checked before any other rule of the part.
fn oversized(part: &ContentPart) -> Option<PartKind> {
    match part {
        ContentPart::Image {
            source: MediaSource::Base64 { data },
            ..
        } if data.len() > MAX_BASE64_PART => Some(PartKind::ImageBase64),
        ContentPart::Audio {
            source: MediaSource::Base64 { data },
            ..
        } if data.len() > MAX_BASE64_PART => Some(PartKind::Audio),
        ContentPart::Video {
            source: MediaSource::Base64 { data },
            ..
        } if data.len() > MAX_BASE64_PART => Some(PartKind::Video),
        ContentPart::Document {
            source: DocumentSource::Base64 { data },
            ..
        } if data.len() > MAX_BASE64_PART => Some(PartKind::DocumentOther),
        _ => None,
    }
}

/// The `N (ours)` cells for one user part.
fn refused_part(
    native: bool,
    features: WireFeatures,
    part: &ContentPart,
) -> Option<(PartKind, &'static str)> {
    if let Some(kind) = oversized(part) {
        return Some((
            kind,
            "a part over 8 MiB of base64 cannot be sent; send less data",
        ));
    }
    match part {
        ContentPart::Text { .. } => None,
        ContentPart::Image { source, mime_type } => match source {
            MediaSource::Url { .. } if native => Some((
                PartKind::ImageUrl,
                "download the image and send it as base64",
            )),
            MediaSource::Base64 { .. }
                if !native && !(features.typed)(MediaClass::Image, mime_type.as_deref()) =>
            {
                Some((PartKind::ImageBase64, UNTYPED))
            }
            _ => None,
        },
        ContentPart::Audio { source, mime_type } => {
            if native {
                Some((
                    PartKind::Audio,
                    "Ollama's native API takes no audio; use an OpenAI-compatible endpoint",
                ))
            } else if matches!(source, MediaSource::Url { .. }) {
                Some((PartKind::AudioUrl, "send the audio as base64"))
            } else if !(features.typed)(MediaClass::Audio, mime_type.as_deref()) {
                Some((PartKind::Audio, UNTYPED))
            } else {
                None
            }
        }
        ContentPart::Video { source, mime_type } => {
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
            } else if matches!(source, MediaSource::Base64 { .. })
                && !(features.typed)(MediaClass::Video, mime_type.as_deref())
            {
                Some((PartKind::Video, UNTYPED))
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
                } else if data.len() > MAX_BASE64_PART {
                    Some((
                        PartKind::DocumentOther,
                        "a document over 8 MiB cannot be sent; send the relevant text",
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

/// Whether a base64 document is a PDF, by its media type or by its `%PDF-` magic (`JVBERi0` in base64).
pub(crate) fn is_pdf(data: &str, mime_type: Option<&str>) -> bool {
    mime_type.is_some_and(|m| m.eq_ignore_ascii_case("application/pdf"))
        || data.starts_with("JVBERi0")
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

    fn typed(_: MediaClass, mime: Option<&str>) -> bool {
        mime.is_some()
    }

    const ALL: WireFeatures = WireFeatures {
        response_format: true,
        tools: true,
        video: true,
        typed,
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
    fn the_exact_pdf_magic_and_a_size_cap_decide_a_document_form() {
        assert!(is_pdf("JVBERi0xLjQ=", None));
        assert!(!is_pdf("JVBERkdH", None), "JVBER alone is not %PDF-");
        let huge = human(vec![ContentPart::Document {
            source: DocumentSource::Base64 {
                data: "A".repeat(MAX_BASE64_PART + 4),
            },
            mime_type: Some("text/plain".to_owned()),
        }]);
        assert!(matches!(
            precheck(Protocol::OpenAiCompatible, ALL, &huge),
            Err(ClientError::UnencodablePart {
                kind: PartKind::DocumentOther,
                ..
            })
        ));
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
