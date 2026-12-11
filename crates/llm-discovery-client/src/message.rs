//! Messages and content parts (TRD 4.3: D8, D9, D10, D45, D55).

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Deserializer, Serialize};
use url::Url;

use crate::error::{ClientError, Scrubber};

/// One turn of a conversation.
///
/// Serialized with a `role` tag. `content` on system and human messages also deserializes from a bare
/// string; serialization always writes the canonical list of parts.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "role", rename_all = "snake_case")]
pub enum Message {
    /// Instructions for the model.
    System(SystemMessage),
    /// A turn from the user.
    Human(HumanMessage),
    /// A turn from the model.
    Ai(AiMessage),
    /// The result of a tool call.
    Tool(ToolMessage),
}

impl Message {
    /// A system message with one text part.
    #[must_use]
    pub fn system(text: impl Into<String>) -> Self {
        SystemMessage::new(vec![ContentPart::text(text)]).into()
    }

    /// A human message with one text part.
    #[must_use]
    pub fn human(text: impl Into<String>) -> Self {
        Self::human_parts(vec![ContentPart::text(text)])
    }

    /// A human message made of the given parts (text, images, ...).
    #[must_use]
    pub fn human_parts(parts: Vec<ContentPart>) -> Self {
        HumanMessage::new(parts).into()
    }

    /// An AI message with text only.
    #[must_use]
    pub fn ai(text: impl Into<String>) -> Self {
        AiMessage::new(text).into()
    }

    /// The answer to `call`: copies its id and name.
    #[must_use]
    pub fn tool(call: &ToolCall, output: ToolOutput) -> Self {
        ToolMessage::new(call.id.clone(), output)
            .with_name(call.name.clone())
            .into()
    }
}

impl From<SystemMessage> for Message {
    fn from(m: SystemMessage) -> Self {
        Self::System(m)
    }
}
impl From<HumanMessage> for Message {
    fn from(m: HumanMessage) -> Self {
        Self::Human(m)
    }
}
impl From<AiMessage> for Message {
    fn from(m: AiMessage) -> Self {
        Self::Ai(m)
    }
}
impl From<ToolMessage> for Message {
    fn from(m: ToolMessage) -> Self {
        Self::Tool(m)
    }
}

/// Accepts `"Hi"` or `[{"type":"text","text":"Hi"}]`.
fn parts_or_string<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<ContentPart>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Either {
        Text(String),
        Parts(Vec<ContentPart>),
    }
    Ok(match Either::deserialize(d)? {
        Either::Text(t) => vec![ContentPart::text(t)],
        Either::Parts(p) => p,
    })
}

/// Instructions for the model.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct SystemMessage {
    /// The parts. Only text is sendable.
    #[serde(deserialize_with = "parts_or_string")]
    pub content: Vec<ContentPart>,
}

impl SystemMessage {
    /// A system message from parts.
    #[must_use]
    pub fn new(content: Vec<ContentPart>) -> Self {
        Self { content }
    }
}

/// A turn from the user.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct HumanMessage {
    /// The parts.
    #[serde(deserialize_with = "parts_or_string")]
    pub content: Vec<ContentPart>,
}

impl HumanMessage {
    /// A human message from parts.
    #[must_use]
    pub fn new(content: Vec<ContentPart>) -> Self {
        Self { content }
    }
}

/// The model's turn: text plus tool calls (hence `text`, not `content`).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct AiMessage {
    /// The reply text.
    #[serde(default)]
    pub text: String,
    /// The tools the model asked for.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    /// The model's reasoning text, when the server sends it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<String>,
}

impl AiMessage {
    /// A message with text and nothing else.
    #[must_use]
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            tool_calls: Vec::new(),
            reasoning: None,
        }
    }

    /// Appends one tool call.
    #[must_use]
    pub fn with_tool_call(mut self, call: ToolCall) -> Self {
        self.tool_calls.push(call);
        self
    }

    /// Replaces the tool calls.
    #[must_use]
    pub fn with_tool_calls(mut self, calls: Vec<ToolCall>) -> Self {
        self.tool_calls = calls;
        self
    }

    /// Sets the reasoning text.
    #[must_use]
    pub fn with_reasoning(mut self, reasoning: impl Into<String>) -> Self {
        self.reasoning = Some(reasoning.into());
        self
    }
}

/// The result of one tool call.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolMessage {
    /// The id of the call this answers.
    pub tool_call_id: String,
    /// The tool's name. When absent it is looked up from the matching call in the history.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// What the tool returned.
    pub result: ToolOutput,
    /// Whether the tool failed.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub is_error: bool,
}

impl ToolMessage {
    /// An answer to the call `tool_call_id`.
    #[must_use]
    pub fn new(tool_call_id: impl Into<String>, result: ToolOutput) -> Self {
        Self {
            tool_call_id: tool_call_id.into(),
            name: None,
            result,
            is_error: false,
        }
    }

    /// Sets the tool name.
    #[must_use]
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    /// Marks the result as a failure.
    #[must_use]
    pub fn with_error(mut self, is_error: bool) -> Self {
        self.is_error = is_error;
        self
    }
}

/// What a tool returned.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ToolOutput {
    /// Plain text.
    #[non_exhaustive]
    Text {
        /// The text.
        text: String,
    },
    /// A JSON value.
    #[non_exhaustive]
    Json {
        /// The value.
        value: serde_json::Value,
    },
}

impl ToolOutput {
    /// Text output.
    #[must_use]
    pub fn text(t: impl Into<String>) -> Self {
        Self::Text { text: t.into() }
    }

    /// JSON output.
    #[must_use]
    pub fn json(v: serde_json::Value) -> Self {
        Self::Json { value: v }
    }
}

/// One piece of a message.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentPart {
    /// Text.
    #[non_exhaustive]
    Text {
        /// The text.
        text: String,
    },
    /// An image.
    #[non_exhaustive]
    Image {
        /// Where the bytes are.
        source: MediaSource,
        /// The MIME type, when known.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        mime_type: Option<String>,
    },
    /// Audio.
    #[non_exhaustive]
    Audio {
        /// Where the bytes are.
        source: MediaSource,
        /// The MIME type, when known.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        mime_type: Option<String>,
    },
    /// Video.
    #[non_exhaustive]
    Video {
        /// Where the bytes are.
        source: MediaSource,
        /// The MIME type, when known.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        mime_type: Option<String>,
    },
    /// A document.
    #[non_exhaustive]
    Document {
        /// Where the content is.
        source: DocumentSource,
        /// The MIME type, when known.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        mime_type: Option<String>,
    },
}

fn base64_media(bytes: &[u8]) -> MediaSource {
    MediaSource::Base64 {
        data: STANDARD.encode(bytes),
    }
}

impl ContentPart {
    /// A text part.
    #[must_use]
    pub fn text(t: impl Into<String>) -> Self {
        Self::Text { text: t.into() }
    }

    /// An image at a URL.
    #[must_use]
    pub fn image_url(url: Url) -> Self {
        Self::Image {
            source: MediaSource::Url { url },
            mime_type: None,
        }
    }

    /// An image from bytes, base64-encoded here.
    #[must_use]
    pub fn image_bytes(bytes: &[u8], mime_type: &str) -> Self {
        Self::Image {
            source: base64_media(bytes),
            mime_type: Some(mime_type.to_owned()),
        }
    }

    /// Audio from bytes, base64-encoded here.
    #[must_use]
    pub fn audio_bytes(bytes: &[u8], mime_type: &str) -> Self {
        Self::Audio {
            source: base64_media(bytes),
            mime_type: Some(mime_type.to_owned()),
        }
    }

    /// Video at a URL.
    #[must_use]
    pub fn video_url(url: Url) -> Self {
        Self::Video {
            source: MediaSource::Url { url },
            mime_type: None,
        }
    }

    /// Video from bytes, base64-encoded here.
    #[must_use]
    pub fn video_bytes(bytes: &[u8], mime_type: &str) -> Self {
        Self::Video {
            source: base64_media(bytes),
            mime_type: Some(mime_type.to_owned()),
        }
    }

    /// A PDF from bytes, base64-encoded here.
    #[must_use]
    pub fn pdf_bytes(bytes: &[u8]) -> Self {
        Self::Document {
            source: DocumentSource::Base64 {
                data: STANDARD.encode(bytes),
            },
            mime_type: Some("application/pdf".to_owned()),
        }
    }

    /// A document given as text.
    #[must_use]
    pub fn document_text(text: impl Into<String>) -> Self {
        Self::Document {
            source: DocumentSource::Text { text: text.into() },
            mime_type: None,
        }
    }

    /// A document at a URL.
    #[must_use]
    pub fn document_url(url: Url, mime_type: Option<&str>) -> Self {
        Self::Document {
            source: DocumentSource::Url { url },
            mime_type: mime_type.map(str::to_owned),
        }
    }
}

/// Where media bytes are.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MediaSource {
    /// A URL the server fetches.
    #[non_exhaustive]
    Url {
        /// The URL.
        url: Url,
    },
    /// Base64 text (standard alphabet, padded).
    #[non_exhaustive]
    Base64 {
        /// The encoded bytes.
        data: String,
    },
}

/// Where a document's content is.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DocumentSource {
    /// A URL the server fetches.
    #[non_exhaustive]
    Url {
        /// The URL.
        url: Url,
    },
    /// Base64 text (standard alphabet, padded).
    #[non_exhaustive]
    Base64 {
        /// The encoded bytes.
        data: String,
    },
    /// The document text itself.
    #[non_exhaustive]
    Text {
        /// The text.
        text: String,
    },
}

/// A tool the model may call.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolSpec {
    /// The tool name.
    pub name: String,
    /// What the tool does, for the model.
    pub description: String,
    /// The JSON schema of the arguments.
    pub parameters: serde_json::Value,
}

impl ToolSpec {
    /// A tool with a hand-written JSON schema.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        parameters: serde_json::Value,
    ) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            parameters,
        }
    }

    /// A tool whose argument schema comes from `T`.
    #[cfg(feature = "schemars")]
    #[cfg_attr(docsrs, doc(cfg(feature = "schemars")))]
    #[must_use]
    pub fn from_type<T: crate::schema::JsonSchema>(
        name: impl Into<String>,
        description: impl Into<String>,
    ) -> Self {
        Self::new(name, description, crate::schema::schema_of::<T>())
    }
}

/// A tool call the model made. A reply holds only calls the model finished: one the token cap cut off
/// (see [`FinishReason::Length`](crate::FinishReason::Length)) is dropped, never returned half-built.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    /// The call id, echoed in the answering [`ToolMessage`].
    pub id: String,
    /// The tool name.
    pub name: String,
    /// The arguments the model sent. Text that is not JSON is kept as `Value::String`.
    pub arguments: serde_json::Value,
}

impl ToolCall {
    /// A tool call.
    #[must_use]
    pub fn new(
        id: impl Into<String>,
        name: impl Into<String>,
        arguments: serde_json::Value,
    ) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            arguments,
        }
    }

    /// Parses the arguments; a `Value::String` holding JSON text is parsed too.
    ///
    /// The error text is sanitized and capped but knows no API key. When the call came from a client that
    /// holds a key, use [`ChatModelExt::tool_arguments`](crate::ChatModelExt::tool_arguments), which also
    /// removes the key.
    ///
    /// # Errors
    ///
    /// [`ClientError::Decode`] when the arguments do not match `T`.
    pub fn arguments_as<T: DeserializeOwned>(&self) -> Result<T, ClientError> {
        self.arguments_cleaned(|text, cap| Scrubber::none().clean(text, cap))
    }

    /// [`arguments_as`](Self::arguments_as) with a text cleaner: the clients pass the one that removes
    /// their API key, so a key the model echoed into the arguments never reaches the error.
    pub(crate) fn arguments_cleaned<T: DeserializeOwned>(
        &self,
        clean: impl Fn(&str, usize) -> String,
    ) -> Result<T, ClientError> {
        let parsed = match &self.arguments {
            // JSON text inside a string is parsed; when it is not JSON, the string itself is the
            // value (so `arguments_as::<String>()` works on a plain string).
            serde_json::Value::String(text) => serde_json::from_str(text)
                .or_else(|_| serde_json::from_value(self.arguments.clone())),
            value => serde_json::from_value(value.clone()),
        };
        parsed.map_err(|e| {
            // The name came from the server too: a key echoed into it is removed like the reason's.
            let name = clean(&format!("tool call '{}'", self.name), 256);
            ClientError::decode_with(&name, None, &e.to_string(), clean)
        })
    }
}

/// How the model may pick tools.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ToolChoice {
    /// The model decides.
    Auto,
    /// No tool call.
    None,
    /// The model must call some tool.
    Required,
    /// The model must call this tool.
    #[non_exhaustive]
    Tool {
        /// The tool name.
        name: String,
    },
}

impl ToolChoice {
    /// Forces the tool called `name`.
    #[must_use]
    pub fn tool(name: impl Into<String>) -> Self {
        Self::Tool { name: name.into() }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn roundtrip<T: Serialize + DeserializeOwned + PartialEq + std::fmt::Debug>(v: &T) {
        let json = serde_json::to_string(v).unwrap();
        assert_eq!(&serde_json::from_str::<T>(&json).unwrap(), v, "{json}");
    }

    fn url(s: &str) -> Url {
        Url::parse(s).unwrap()
    }

    fn conversation() -> Vec<Message> {
        let call = ToolCall::new("call_1", "weather", json!({"city": "Oslo"}));
        vec![
            Message::system("Be brief."),
            Message::human_parts(vec![
                ContentPart::text("What is this?"),
                ContentPart::image_url(url("https://example.com/a.png")),
                ContentPart::image_bytes(&[1, 2, 3], "image/png"),
                ContentPart::audio_bytes(b"abc", "audio/wav"),
                ContentPart::video_url(url("https://example.com/v.mp4")),
                ContentPart::video_bytes(b"v", "video/mp4"),
                ContentPart::pdf_bytes(b"%PDF"),
                ContentPart::document_text("notes"),
                ContentPart::document_url(
                    url("https://example.com/d.pdf"),
                    Some("application/pdf"),
                ),
            ]),
            AiMessage::new("Checking.")
                .with_reasoning("need weather")
                .with_tool_call(call.clone())
                .into(),
            Message::tool(&call, ToolOutput::json(json!({"temp": 3}))),
            ToolMessage::new("call_2", ToolOutput::text("boom"))
                .with_error(true)
                .into(),
            Message::ai("It is 3 degrees."),
        ]
    }

    #[test]
    fn every_message_and_part_round_trips() {
        for m in conversation() {
            roundtrip(&m);
        }
        for c in [
            ToolChoice::Auto,
            ToolChoice::None,
            ToolChoice::Required,
            ToolChoice::tool("weather"),
        ] {
            roundtrip(&c);
        }
        roundtrip(&ToolSpec::new("t", "d", json!({"type": "object"})));
        roundtrip(&ToolOutput::text("x"));
        roundtrip(&ToolOutput::json(json!([1, 2])));
    }

    #[test]
    fn full_conversation_json_snapshot() {
        insta::assert_json_snapshot!(conversation());
    }

    #[test]
    fn canonical_wire_shape_and_bare_string_content() {
        assert_eq!(
            serde_json::to_value(Message::human("Hi")).unwrap(),
            json!({"role": "human", "content": [{"type": "text", "text": "Hi"}]})
        );
        let from_string: Message =
            serde_json::from_value(json!({"role": "human", "content": "Hi"})).unwrap();
        assert_eq!(from_string, Message::human("Hi"));
        let sys: Message =
            serde_json::from_value(json!({"role": "system", "content": "Be brief."})).unwrap();
        assert_eq!(sys, Message::system("Be brief."));
        // And the string form re-serializes canonically.
        assert_eq!(
            serde_json::to_value(&from_string).unwrap()["content"][0]["type"],
            "text"
        );
    }

    #[test]
    fn ai_message_uses_text_and_skips_empty_fields() {
        assert_eq!(
            serde_json::to_value(Message::ai("x")).unwrap(),
            json!({"role": "ai", "text": "x"})
        );
        let m: Message = serde_json::from_value(json!({"role": "ai"})).unwrap();
        assert_eq!(m, Message::ai(""));
    }

    #[test]
    fn tool_message_copies_id_and_name_from_the_call() {
        let call = ToolCall::new("c9", "search", json!({}));
        let Message::Tool(m) = Message::tool(&call, ToolOutput::text("ok")) else {
            panic!("not a tool message");
        };
        assert_eq!(m.tool_call_id, "c9");
        assert_eq!(m.name.as_deref(), Some("search"));
        assert!(!m.is_error);
        let v = serde_json::to_value(ToolMessage::new("c1", ToolOutput::text("x"))).unwrap();
        assert!(v.get("name").is_none() && v.get("is_error").is_none());
    }

    #[test]
    fn media_helpers_base64_encode() {
        let ContentPart::Image { source, mime_type } =
            ContentPart::image_bytes(&[0xff, 0x00, 0x10], "image/jpeg")
        else {
            panic!("not an image");
        };
        assert_eq!(
            source,
            MediaSource::Base64 {
                data: "/wAQ".to_owned()
            }
        );
        assert_eq!(mime_type.as_deref(), Some("image/jpeg"));
        let ContentPart::Document { source, mime_type } = ContentPart::pdf_bytes(b"%PDF") else {
            panic!("not a document");
        };
        assert_eq!(
            source,
            DocumentSource::Base64 {
                data: "JVBERg==".to_owned()
            }
        );
        assert_eq!(mime_type.as_deref(), Some("application/pdf"));
    }

    #[test]
    fn with_tool_calls_replaces_and_with_tool_call_appends() {
        let a = ToolCall::new("1", "a", json!(null));
        let b = ToolCall::new("2", "b", json!(null));
        let m = AiMessage::new("")
            .with_tool_call(a.clone())
            .with_tool_call(b.clone());
        assert_eq!(m.tool_calls, vec![a.clone(), b]);
        assert_eq!(m.with_tool_calls(vec![a.clone()]).tool_calls, vec![a]);
    }

    #[test]
    fn arguments_as_parses_values_and_json_text() {
        #[derive(Deserialize, PartialEq, Debug)]
        struct Args {
            city: String,
        }
        let want = Args {
            city: "Oslo".into(),
        };
        let object = ToolCall::new("1", "w", json!({"city": "Oslo"}));
        assert_eq!(object.arguments_as::<Args>().unwrap(), want);
        let text = ToolCall::new("1", "w", json!("{\"city\":\"Oslo\"}"));
        assert_eq!(text.arguments_as::<Args>().unwrap(), want);
        let bad = ToolCall::new("1", "w", json!("not json"));
        assert!(matches!(
            bad.arguments_as::<Args>(),
            Err(ClientError::Decode { .. })
        ));
        let wrong = ToolCall::new("1", "w", json!({"town": 1}));
        assert!(matches!(
            wrong.arguments_as::<Args>(),
            Err(ClientError::Decode { .. })
        ));
    }

    #[test]
    fn scrubbed_arguments_hide_an_echoed_key() {
        let key = crate::key::ApiKey::new("sk-canary-0123456789abcdef").unwrap();
        let call = ToolCall::new("1", "w", json!("sk-canary-0123456789abcdef"));
        let Err(err) =
            call.arguments_cleaned::<u32>(|t, cap| Scrubber::new(Some(&key)).clean(t, cap))
        else {
            panic!("expected an error");
        };
        let shown = format!("{err} {err:?}");
        assert!(!shown.contains("canary"), "{shown}");
    }

    #[test]
    fn arguments_as_a_string_works_on_plain_text() {
        let plain = ToolCall::new("1", "w", json!("Oslo"));
        assert_eq!(plain.arguments_as::<String>().unwrap(), "Oslo");
        let quoted = ToolCall::new("1", "w", json!("\"Oslo\""));
        assert_eq!(quoted.arguments_as::<String>().unwrap(), "Oslo");
    }

    #[test]
    fn decode_errors_from_arguments_are_sanitized() {
        let call = ToolCall::new("1", "w\u{1b}[31m\u{202E}x", json!("not json"));
        let Err(ClientError::Decode {
            origin,
            model,
            reason,
        }) = call.arguments_as::<serde_json::Map<String, serde_json::Value>>()
        else {
            panic!("expected Decode");
        };
        assert_eq!(origin, "tool call 'w[31mx'");
        assert_eq!(model, None);
        assert!(
            !reason.contains('\u{1b}') && reason.len() <= 512,
            "{reason}"
        );
        // serde echoes unexpected input in its message; ESC and BiDi bytes must not survive.
        let hostile = ToolCall::new("1", "w", json!("{\"\u{1b}[31m\u{202E}k\": 1}"));
        let err = hostile.arguments_as::<Vec<u8>>().unwrap_err();
        let shown = format!("{err} {err:?}");
        assert!(
            !shown.contains('\u{1b}') && !shown.contains('\u{202E}'),
            "{shown}"
        );
    }

    #[test]
    fn wrong_typed_content_and_unknown_roles_are_rejected() {
        for bad in [
            json!({"role": "human", "content": 5}),
            json!({"role": "human", "content": [5]}),
            json!({"role": "human", "content": [{"type": "hologram"}]}),
            json!({"role": "robot", "content": "hi"}),
            json!({"content": "no role"}),
            json!({"role": "tool", "tool_call_id": 1, "result": {"type": "text", "text": "x"}}),
        ] {
            assert!(
                serde_json::from_value::<Message>(bad.clone()).is_err(),
                "{bad}"
            );
        }
    }

    #[test]
    fn non_exhaustive_variants_serialize_with_their_tags() {
        assert_eq!(
            serde_json::to_value(ToolChoice::tool("x")).unwrap(),
            json!({"type": "tool", "name": "x"})
        );
        assert_eq!(
            serde_json::to_value(ToolChoice::None).unwrap(),
            json!({"type": "none"})
        );
        assert_eq!(
            serde_json::to_value(ContentPart::image_url(url("https://h/a.png"))).unwrap(),
            json!({"type": "image", "source": {"kind": "url", "url": "https://h/a.png"}})
        );
    }
}
