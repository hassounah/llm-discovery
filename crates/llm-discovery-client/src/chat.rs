//! Chat requests, responses, events and model info (TRD 4.4). The traits, `ChatStream` and
//! `ChatClient` arrive in step 2.1c.

use std::fmt;

use llm_discovery::ProviderId;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use url::Url;

use crate::error::{ClientError, Scrubber, origin_text};
use crate::message::{AiMessage, Message, ToolCall, ToolChoice, ToolSpec};
use crate::options::Protocol;

/// A chat request. Build one with [`ChatRequest::new`] and the setters, or convert from a message list,
/// one [`Message`] or a string (one human turn).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ChatRequest {
    /// The conversation so far.
    pub messages: Vec<Message>,
    /// The tools the model may call.
    #[serde(default)]
    pub tools: Vec<ToolSpec>,
    /// How the model may pick tools.
    pub tool_choice: Option<ToolChoice>,
    /// Sampling temperature.
    pub temperature: Option<f64>,
    /// The cap on generated tokens.
    pub max_tokens: Option<u64>,
    /// Nucleus sampling.
    pub top_p: Option<f64>,
    /// Stop sequences.
    #[serde(default)]
    pub stop: Vec<String>,
    /// A sampling seed.
    pub seed: Option<u64>,
    /// The reply format.
    pub response_format: Option<ResponseFormat>,
    /// How hard the model should think.
    pub reasoning_effort: Option<ReasoningEffort>,
    /// Extra JSON fields for the request body; placement depends on the protocol.
    pub extra_body: Option<serde_json::Map<String, serde_json::Value>>,
}

impl ChatRequest {
    /// A request with these messages.
    #[must_use]
    pub fn new(messages: Vec<Message>) -> Self {
        Self {
            messages,
            ..Self::default()
        }
    }

    /// Replaces the messages.
    #[must_use]
    pub fn messages(mut self, m: Vec<Message>) -> Self {
        self.messages = m;
        self
    }

    /// Appends one message.
    #[must_use]
    pub fn message(mut self, m: impl Into<Message>) -> Self {
        self.messages.push(m.into());
        self
    }

    /// Replaces the tools.
    #[must_use]
    pub fn tools(mut self, t: Vec<ToolSpec>) -> Self {
        self.tools = t;
        self
    }

    /// Appends one tool.
    #[must_use]
    pub fn tool(mut self, t: ToolSpec) -> Self {
        self.tools.push(t);
        self
    }

    /// Sets the tool choice.
    #[must_use]
    pub fn tool_choice(mut self, c: ToolChoice) -> Self {
        self.tool_choice = Some(c);
        self
    }

    /// Sets the temperature.
    #[must_use]
    pub fn temperature(mut self, t: f64) -> Self {
        self.temperature = Some(t);
        self
    }

    /// Sets the generated-token cap.
    #[must_use]
    pub fn max_tokens(mut self, n: u64) -> Self {
        self.max_tokens = Some(n);
        self
    }

    /// Sets `top_p`.
    #[must_use]
    pub fn top_p(mut self, p: f64) -> Self {
        self.top_p = Some(p);
        self
    }

    /// Sets the stop sequences.
    #[must_use]
    pub fn stop(mut self, s: Vec<String>) -> Self {
        self.stop = s;
        self
    }

    /// Sets the seed.
    #[must_use]
    pub fn seed(mut self, s: u64) -> Self {
        self.seed = Some(s);
        self
    }

    /// Sets the reply format.
    #[must_use]
    pub fn response_format(mut self, f: ResponseFormat) -> Self {
        self.response_format = Some(f);
        self
    }

    /// Asks for JSON matching a schema.
    #[must_use]
    pub fn json_schema(self, f: JsonSchemaFormat) -> Self {
        self.response_format(ResponseFormat::JsonSchema(f))
    }

    /// Sets the reasoning effort.
    #[must_use]
    pub fn reasoning_effort(mut self, e: ReasoningEffort) -> Self {
        self.reasoning_effort = Some(e);
        self
    }

    /// Replaces the extra body fields.
    #[must_use]
    pub fn extra_body(mut self, body: serde_json::Map<String, serde_json::Value>) -> Self {
        self.extra_body = Some(body);
        self
    }

    /// Merges one extra body field, replacing an existing one with the same key.
    #[must_use]
    pub fn extra(mut self, key: &str, value: serde_json::Value) -> Self {
        self.extra_body
            .get_or_insert_with(serde_json::Map::new)
            .insert(key.to_owned(), value);
        self
    }
}

impl From<Vec<Message>> for ChatRequest {
    fn from(messages: Vec<Message>) -> Self {
        Self::new(messages)
    }
}

impl From<Message> for ChatRequest {
    fn from(message: Message) -> Self {
        Self::new(vec![message])
    }
}

impl From<&str> for ChatRequest {
    fn from(text: &str) -> Self {
        Message::human(text).into()
    }
}

impl From<String> for ChatRequest {
    fn from(text: String) -> Self {
        Message::human(text).into()
    }
}

/// The reply format.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponseFormat {
    /// Any JSON object.
    JsonObject,
    /// JSON matching a schema.
    JsonSchema(JsonSchemaFormat),
}

impl ResponseFormat {
    /// Any JSON object.
    #[must_use]
    pub fn json_object() -> Self {
        Self::JsonObject
    }

    /// JSON matching `schema`, with the default name and `strict` off.
    #[must_use]
    pub fn json_schema(schema: serde_json::Value) -> Self {
        Self::JsonSchema(JsonSchemaFormat::new(schema))
    }
}

/// A JSON schema reply format.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JsonSchemaFormat {
    /// The schema name sent to the server.
    pub name: String,
    /// The JSON schema.
    pub schema: serde_json::Value,
    /// Ask the server to enforce the schema strictly. Several local servers reject the field.
    pub strict: bool,
}

impl JsonSchemaFormat {
    /// A format named `response`, not strict.
    #[must_use]
    pub fn new(schema: serde_json::Value) -> Self {
        Self {
            name: "response".to_owned(),
            schema,
            strict: false,
        }
    }

    /// Sets the schema name.
    #[must_use]
    pub fn name(mut self, n: impl Into<String>) -> Self {
        self.name = n.into();
        self
    }

    /// Sets strict mode.
    #[must_use]
    pub fn strict(mut self, s: bool) -> Self {
        self.strict = s;
        self
    }
}

/// How hard the model should think.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningEffort {
    /// No reasoning.
    None,
    /// Little reasoning.
    Low,
    /// Moderate reasoning.
    Medium,
    /// A lot of reasoning.
    High,
}

/// A complete reply.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatResponse {
    /// The model's turn.
    pub message: AiMessage,
    /// Why the reply ended.
    pub finish_reason: FinishReason,
    /// Token counts, when the server sent them.
    pub usage: Option<Usage>,
}

impl ChatResponse {
    /// A reply with no usage.
    #[must_use]
    pub fn new(message: AiMessage, finish_reason: FinishReason) -> Self {
        Self {
            message,
            finish_reason,
            usage: None,
        }
    }

    /// Sets the usage.
    #[must_use]
    pub fn with_usage(mut self, u: Usage) -> Self {
        self.usage = Some(u);
        self
    }

    /// The reply text.
    #[must_use]
    pub fn text(&self) -> &str {
        &self.message.text
    }

    /// The tool calls in the reply.
    #[must_use]
    pub fn tool_calls(&self) -> &[ToolCall] {
        &self.message.tool_calls
    }

    /// Parses the reply text as JSON.
    ///
    /// # Errors
    ///
    /// [`ClientError::StructuredOutput`] when the text is not the requested JSON. Text before the JSON
    /// (such as think tags) is not stripped; the error carries the (capped) raw text.
    pub fn parse_json<T: DeserializeOwned>(&self) -> Result<T, ClientError> {
        self.parse_json_scrubbed(Scrubber::none())
    }

    /// [`parse_json`](Self::parse_json) with the client's key scrubber, so an echoed key never reaches
    /// the error. The clients call this one.
    pub(crate) fn parse_json_scrubbed<T: DeserializeOwned>(
        &self,
        scrub: Scrubber<'_>,
    ) -> Result<T, ClientError> {
        serde_json::from_str(self.text())
            .map_err(|e| ClientError::structured_output(&e.to_string(), self.text(), scrub))
    }
}

/// Why a reply ended. Serializes as a plain string; unknown strings become [`FinishReason::Other`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FinishReason {
    /// The model finished.
    Stop,
    /// The token cap was reached.
    Length,
    /// The model asked for tool calls.
    ToolCalls,
    /// The server filtered the content.
    ContentFilter,
    /// Any other reason, as the server wrote it. Do not build this with one of the names above
    /// (`"stop"`, `"length"`, `"tool_calls"`, `"content_filter"`): it would read back as the named
    /// variant.
    Other(String),
}

impl FinishReason {
    fn as_str(&self) -> &str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
            Self::ToolCalls => "tool_calls",
            Self::ContentFilter => "content_filter",
            Self::Other(s) => s,
        }
    }
}

impl Serialize for FinishReason {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for FinishReason {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let s = String::deserialize(d)?;
        Ok(match s.as_str() {
            "stop" => Self::Stop,
            "length" => Self::Length,
            "tool_calls" => Self::ToolCalls,
            "content_filter" => Self::ContentFilter,
            _ => Self::Other(s),
        })
    }
}

/// Token counts.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Usage {
    /// Prompt tokens.
    pub input_tokens: Option<u64>,
    /// Generated tokens.
    pub output_tokens: Option<u64>,
    /// Reasoning tokens, when reported separately.
    pub reasoning_tokens: Option<u64>,
}

impl Usage {
    /// Usage with input and output counts.
    #[must_use]
    pub fn new(input_tokens: Option<u64>, output_tokens: Option<u64>) -> Self {
        Self {
            input_tokens,
            output_tokens,
            reasoning_tokens: None,
        }
    }

    /// Sets the reasoning token count.
    #[must_use]
    pub fn with_reasoning_tokens(mut self, n: u64) -> Self {
        self.reasoning_tokens = Some(n);
        self
    }

    /// Input plus output, or `None` when neither is known. A missing side counts as zero.
    #[must_use]
    pub fn total_tokens(&self) -> Option<u64> {
        match (self.input_tokens, self.output_tokens) {
            (None, None) => None,
            (i, o) => Some(i.unwrap_or(0).saturating_add(o.unwrap_or(0))),
        }
    }
}

/// One event of a streamed reply.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum ChatEvent {
    /// A piece of reply text.
    TextDelta(String),
    /// A piece of reasoning text.
    ReasoningDelta(String),
    /// A tool call began. The id arrives only in [`ChatEvent::ToolCallEnd`].
    #[non_exhaustive]
    ToolCallStart {
        /// The call's position in the reply.
        index: usize,
        /// The tool name.
        name: String,
    },
    /// A piece of a tool call's JSON arguments.
    #[non_exhaustive]
    ToolCallDelta {
        /// The call's position in the reply.
        index: usize,
        /// The text fragment.
        arguments: String,
    },
    /// A tool call is complete; it carries the id.
    ToolCallEnd(ToolCall),
    /// The reply is complete.
    Done(ChatResponse),
}

impl ChatEvent {
    /// A [`ChatEvent::ToolCallStart`].
    #[must_use]
    pub fn tool_call_start(index: usize, name: impl Into<String>) -> Self {
        Self::ToolCallStart {
            index,
            name: name.into(),
        }
    }

    /// A [`ChatEvent::ToolCallDelta`].
    #[must_use]
    pub fn tool_call_delta(index: usize, arguments: impl Into<String>) -> Self {
        Self::ToolCallDelta {
            index,
            arguments: arguments.into(),
        }
    }
}

/// What a client knows about its model.
///
/// `Debug` prints the origin as `scheme://host:port` only, so a record's userinfo, path or query never
/// reaches a log through it.
#[non_exhaustive]
#[derive(Clone, PartialEq, Eq)]
pub struct ModelInfo {
    /// The model id.
    pub model_id: String,
    /// The provider, when known.
    pub provider: Option<ProviderId>,
    /// The request origin, when known.
    pub origin: Option<Url>,
    /// The protocol in use, when known.
    pub protocol: Option<Protocol>,
}

impl ModelInfo {
    /// Info with only the model id.
    #[must_use]
    pub fn new(model_id: impl Into<String>) -> Self {
        Self {
            model_id: model_id.into(),
            provider: None,
            origin: None,
            protocol: None,
        }
    }
}

impl fmt::Debug for ModelInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ModelInfo")
            .field("model_id", &self.model_id)
            .field("provider", &self.provider)
            .field("origin", &self.origin.as_ref().map(origin_text))
            .field("protocol", &self.protocol)
            .finish()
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

    fn full_request() -> ChatRequest {
        ChatRequest::new(vec![Message::system("s")])
            .message(Message::human("hi"))
            .tool(ToolSpec::new("t", "d", json!({"type": "object"})))
            .tool_choice(ToolChoice::tool("t"))
            .temperature(0.5)
            .max_tokens(64)
            .top_p(0.9)
            .stop(vec!["END".into()])
            .seed(7)
            .json_schema(
                JsonSchemaFormat::new(json!({"type": "object"}))
                    .name("x")
                    .strict(true),
            )
            .reasoning_effort(ReasoningEffort::High)
            .extra("think", json!(false))
    }

    #[test]
    fn requests_and_formats_round_trip() {
        roundtrip(&full_request());
        roundtrip(&ChatRequest::default());
        roundtrip(&ResponseFormat::json_object());
        roundtrip(&ResponseFormat::json_schema(json!({})));
        for e in [
            ReasoningEffort::None,
            ReasoningEffort::Low,
            ReasoningEffort::Medium,
            ReasoningEffort::High,
        ] {
            roundtrip(&e);
        }
    }

    #[test]
    fn setters_fill_the_fields() {
        let r = full_request();
        assert_eq!(r.messages.len(), 2);
        assert_eq!((r.tools.len(), r.stop.len()), (1, 1));
        assert_eq!(r.tool_choice, Some(ToolChoice::tool("t")));
        assert_eq!(
            (r.temperature, r.top_p, r.max_tokens, r.seed),
            (Some(0.5), Some(0.9), Some(64), Some(7))
        );
        assert_eq!(r.reasoning_effort, Some(ReasoningEffort::High));
        assert_eq!(r.extra_body.as_ref().unwrap()["think"], json!(false));
        let swapped = r.clone().messages(vec![]).tools(vec![]);
        assert!(swapped.messages.is_empty() && swapped.tools.is_empty());
        let mut body = serde_json::Map::new();
        body.insert("a".into(), json!(1));
        let r = r.extra_body(body).extra("b", json!(2)).extra("a", json!(3));
        let body = r.extra_body.unwrap();
        assert_eq!((body["a"].clone(), body["b"].clone()), (json!(3), json!(2)));
        assert_eq!(
            ChatRequest::default()
                .response_format(ResponseFormat::json_object())
                .response_format,
            Some(ResponseFormat::JsonObject)
        );
    }

    #[test]
    fn json_schema_format_defaults() {
        let f = JsonSchemaFormat::new(json!(true));
        assert_eq!((f.name.as_str(), f.strict), ("response", false));
    }

    #[test]
    fn from_impls_build_one_turn() {
        let expected = ChatRequest::new(vec![Message::human("Hi")]);
        assert_eq!(ChatRequest::from("Hi"), expected);
        assert_eq!(ChatRequest::from(String::from("Hi")), expected);
        assert_eq!(ChatRequest::from(Message::human("Hi")), expected);
        assert_eq!(ChatRequest::from(vec![Message::human("Hi")]), expected);
    }

    #[test]
    fn finish_reason_is_a_plain_string_and_unknown_becomes_other() {
        for (r, s) in [
            (FinishReason::Stop, "stop"),
            (FinishReason::Length, "length"),
            (FinishReason::ToolCalls, "tool_calls"),
            (FinishReason::ContentFilter, "content_filter"),
            (FinishReason::Other("weird".into()), "weird"),
        ] {
            assert_eq!(serde_json::to_value(&r).unwrap(), json!(s));
            assert_eq!(serde_json::from_value::<FinishReason>(json!(s)).unwrap(), r);
        }
        assert_eq!(
            serde_json::from_value::<FinishReason>(json!("brand_new")).unwrap(),
            FinishReason::Other("brand_new".into())
        );
    }

    #[test]
    fn response_round_trips_and_accessors_work() {
        let call = ToolCall::new("1", "t", json!({}));
        let resp = ChatResponse::new(
            AiMessage::new("hello").with_tool_call(call.clone()),
            FinishReason::ToolCalls,
        )
        .with_usage(Usage::new(Some(3), Some(4)).with_reasoning_tokens(2));
        roundtrip(&resp);
        assert_eq!(resp.text(), "hello");
        assert_eq!(resp.tool_calls(), &[call]);
        assert_eq!(resp.usage.unwrap().reasoning_tokens, Some(2));
    }

    #[test]
    fn usage_totals() {
        assert_eq!(Usage::default().total_tokens(), None);
        assert_eq!(Usage::new(Some(3), Some(4)).total_tokens(), Some(7));
        assert_eq!(Usage::new(Some(3), None).total_tokens(), Some(3));
        assert_eq!(Usage::new(None, Some(4)).total_tokens(), Some(4));
        assert_eq!(
            Usage::new(Some(u64::MAX), Some(1)).total_tokens(),
            Some(u64::MAX)
        );
    }

    #[test]
    fn parse_json_decodes_or_reports_the_raw_text() {
        #[derive(Deserialize, Debug, PartialEq)]
        struct Out {
            n: u32,
        }
        let ok = ChatResponse::new(AiMessage::new("{\"n\":5}"), FinishReason::Stop);
        assert_eq!(ok.parse_json::<Out>().unwrap(), Out { n: 5 });
        let bad = ChatResponse::new(
            AiMessage::new("<think>x</think>{\"n\":5}"),
            FinishReason::Stop,
        );
        match bad.parse_json::<Out>() {
            Err(ClientError::StructuredOutput { raw, .. }) => assert!(raw.starts_with("<think>")),
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn event_helpers_build_the_struct_variants() {
        assert_eq!(
            ChatEvent::tool_call_start(1, "t"),
            ChatEvent::ToolCallStart {
                index: 1,
                name: "t".into()
            }
        );
        assert_eq!(
            ChatEvent::tool_call_delta(1, "{"),
            ChatEvent::ToolCallDelta {
                index: 1,
                arguments: "{".into()
            }
        );
    }

    #[test]
    fn model_info_new_has_only_the_id() {
        let info = ModelInfo::new("m");
        assert_eq!(info.model_id, "m");
        assert!(info.provider.is_none() && info.origin.is_none() && info.protocol.is_none());
    }

    #[test]
    fn model_info_debug_prints_only_scheme_host_and_port() {
        let mut info = ModelInfo::new("m");
        info.origin = Some(
            Url::parse("https://user:s3cr3t-canary@h.example:8443/v1/x?k=s3cr3t-canary").unwrap(),
        );
        info.protocol = Some(Protocol::OllamaNative);
        let shown = format!("{info:?} {info:#?}");
        assert!(shown.contains("https://h.example:8443"), "{shown}");
        for secret in ["canary", "user", "/v1/x", "k="] {
            assert!(!shown.contains(secret), "{secret} in {shown}");
        }
    }

    #[test]
    fn the_scrubbed_parse_hides_an_echoed_key() {
        let key = crate::key::ApiKey::new("sk-canary-0123456789abcdef").unwrap();
        let resp = ChatResponse::new(
            AiMessage::new("your key sk-canary-0123456789abcdef is wrong"),
            FinishReason::Stop,
        );
        let Err(err) = resp.parse_json_scrubbed::<u32>(Scrubber::new(Some(&key))) else {
            panic!("expected an error");
        };
        let shown = format!("{err} {err:?}");
        assert!(
            !shown.contains("canary") && shown.contains("[redacted]"),
            "{shown}"
        );
    }

    #[test]
    fn parse_json_error_text_is_sanitized_and_capped() {
        let resp = ChatResponse::new(
            AiMessage::new(format!("\u{1b}[31m\u{202E}{}", "x".repeat(6000))),
            FinishReason::Stop,
        );
        let Err(ClientError::StructuredOutput { reason, raw }) = resp.parse_json::<u32>() else {
            panic!("expected StructuredOutput");
        };
        assert!(!reason.contains('\u{1b}') && !reason.contains('\u{202E}'));
        assert!(reason.len() <= 512, "{}", reason.len());
        assert!(!raw.contains('\u{1b}') && raw.len() <= 4096);
    }

    #[test]
    fn a_structured_reason_with_escape_bytes_is_clean() {
        // serde's own message echoes the offending token; an ESC inside a string key is quoted back.
        let resp = ChatResponse::new(AiMessage::new("{\"a\u{1b}[31m\": }"), FinishReason::Stop);
        let err = resp.parse_json::<serde_json::Value>().unwrap_err();
        assert!(!err.to_string().contains('\u{1b}'), "{err}");
    }

    #[test]
    fn unknown_finish_reasons_and_bad_shapes_are_rejected_or_kept() {
        assert!(
            serde_json::from_value::<ChatResponse>(
                json!({"message": {"text": 1}, "finish_reason": "stop"})
            )
            .is_err()
        );
        assert!(serde_json::from_value::<FinishReason>(json!(7)).is_err());
    }
}
