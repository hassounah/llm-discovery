//! Chat requests, responses, events and model info, and the chat traits, `ChatStream` and `ChatClient`.

use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use futures_core::Stream;
use futures_util::stream;
use llm_discovery::{ModelCard, ModelFeature, ProviderId};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use url::Url;

use crate::backend::Backend;
use crate::error::{ClientError, MAX_RAW_BYTES, MAX_TEXT_BYTES, Scrubber, origin_text};
use crate::key::ApiKey;
use crate::message::{AiMessage, Message, ToolCall, ToolChoice, ToolSpec};
use crate::options::Protocol;
use crate::support::Support;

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

    /// Checks what no server can accept whatever its protocol: a sampling value that is not a finite
    /// number. The per-protocol checks are `precheck`'s (2.3a-2).
    pub(crate) fn validate(&self) -> Result<(), ClientError> {
        for (name, value) in [("temperature", self.temperature), ("top_p", self.top_p)] {
            if value.is_some_and(|v| !v.is_finite()) {
                return Err(ClientError::invalid_request(&format!(
                    "{name} must be a finite number"
                )));
            }
        }
        Ok(())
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

    /// The tool calls in the reply. The client never runs a tool: the caller runs tools. Run each call, add
    /// a [`Message::tool`] with its output to the history, and call the model again.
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
    ///
    /// The error text is sanitized and capped but knows no API key. [`ChatModelExt::structured`] parses
    /// and also removes the key of the client that made the call.
    pub fn parse_json<T: DeserializeOwned>(&self) -> Result<T, ClientError> {
        serde_json::from_str(self.text()).map_err(|e| {
            ClientError::structured_output(&e.to_string(), self.text(), Scrubber::none())
        })
    }
}

/// Why a reply ended. Serializes as a plain string; unknown strings become [`FinishReason::Other`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FinishReason {
    /// The model finished.
    Stop,
    /// The token cap was reached. A tool call the cap cut off is never in the reply's tool calls: only
    /// calls the model finished are returned, so a reply that ends here may carry fewer calls than the
    /// model began (or none), and its text may be cut mid-sentence.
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

/// The wire form of [`ModelInfo`]: the origin is only ever `scheme://host:port`.
#[derive(Serialize)]
struct ModelInfoOut<'a> {
    model_id: &'a str,
    provider: Option<&'a ProviderId>,
    origin: Option<String>,
    protocol: Option<Protocol>,
}

#[derive(Deserialize)]
struct ModelInfoIn {
    model_id: String,
    #[serde(default)]
    provider: Option<ProviderId>,
    #[serde(default)]
    origin: Option<String>,
    #[serde(default)]
    protocol: Option<Protocol>,
}

impl Serialize for ModelInfo {
    /// Writes the origin as `scheme://host:port`: userinfo, path, query and fragment never reach the
    /// output. An origin that has no host form (an opaque one) is written as absent.
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        ModelInfoOut {
            model_id: &self.model_id,
            provider: self.provider.as_ref(),
            origin: self
                .origin
                .as_ref()
                .map(origin_text)
                .filter(|text| text != "null"),
            protocol: self.protocol,
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for ModelInfo {
    /// Reads the origin back into a `Url`. A value with a path other than `/`, a query, a fragment or
    /// userinfo is rejected: a stored file must not smuggle a secret into a later log line.
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let wire = ModelInfoIn::deserialize(deserializer)?;
        let origin = wire
            .origin
            .map(|text| parse_origin(&text).map_err(serde::de::Error::custom))
            .transpose()?;
        Ok(Self {
            model_id: wire.model_id,
            provider: wire.provider,
            origin,
            protocol: wire.protocol,
        })
    }
}

/// Parses a bare `scheme://host[:port]` origin; anything more is an error that does not echo it.
fn parse_origin(text: &str) -> Result<Url, &'static str> {
    const BAD: &str =
        "invalid origin: expected scheme://host[:port] with no userinfo, path, query or fragment";
    let url = Url::parse(text).map_err(|_| BAD)?;
    let bare = url.path() == "/"
        && url.query().is_none()
        && url.fragment().is_none()
        && url.username().is_empty()
        && url.password().is_none()
        && url.host().is_some();
    if bare { Ok(url) } else { Err(BAD) }
}

/// A chat model: the object-safe trait that [`ChatClient`] and the [mock](crate::mock) implement, and
/// that you can implement for your own fakes.
///
/// The methods take a concrete [`ChatRequest`] so the trait stays object-safe; use [`ChatModelExt`] (or
/// the inherent methods of [`ChatClient`]) for `impl Into<ChatRequest>`. Methods added after 0.1.0 always
/// have a default body.
///
/// # Wrapping a client
///
/// A wrapper that holds a [`ChatClient`] (a logging layer, say) must forward `scrub_server_text`,
/// `describe` and `count_tokens` as well as the three calls. `scrub_server_text` is a hidden method: it is how errors raised
/// from a reply (`structured`, `tool_arguments`) remove the client's API key from server text. A wrapper
/// that keeps the default one loses that scrub, and a key a server echoed into a reply can then reach
/// those errors.
pub trait ChatModel: Send + Sync {
    /// The model id this client talks to.
    fn model_id(&self) -> &str;

    /// What the server reported about a feature. Never enforced.
    fn supports(&self, feature: &ModelFeature) -> Support;

    /// One unary call.
    fn chat(
        &self,
        request: ChatRequest,
    ) -> Pin<Box<dyn Future<Output = Result<ChatResponse, ClientError>> + Send + '_>>;

    /// One streamed call.
    fn stream(&self, request: ChatRequest) -> ChatStream;

    /// What the client knows about its model. The default has only the model id.
    fn describe(&self) -> ModelInfo {
        ModelInfo::new(self.model_id())
    }

    /// Cleans server text for an error this model raises (control characters removed, capped, and the
    /// client's API key removed). The default knows no key. Used by [`ChatModelExt::structured`]; a fake
    /// need not override it, but a wrapper of a [`ChatClient`] must forward it.
    #[doc(hidden)]
    fn scrub_server_text(&self, text: &str, cap: usize) -> String {
        Scrubber::none().clean(text, cap)
    }

    /// How many tokens the server counts in `request`, when it can say. The count is **advisory**: it is
    /// taken over the request flattened to text (the messages, the tool calls and results, and the tool
    /// schemas), not over the server's chat template; [`TokenCount::templated`] says whether the server
    /// applied its template. Media parts are not counted.
    ///
    /// The default is `Ok(None)`, which means "this model cannot count". A [`ChatClient`] counts on
    /// llama.cpp, vLLM and SGLang, through the server's `/tokenize` route at the bound origin, and
    /// answers `Ok(None)` for every other provider and for the native Ollama protocol. A server that has no
    /// such route (a 404) gives `Ok(None)` too.
    ///
    /// # Errors
    ///
    /// Any other failure of the call, with the same scrubbing as a chat call.
    fn count_tokens(
        &self,
        request: &ChatRequest,
    ) -> Pin<Box<dyn Future<Output = Result<Option<TokenCount>, ClientError>> + Send + '_>> {
        let _ = request;
        Box::pin(std::future::ready(Ok(None)))
    }
}

/// A token count from a server (`ChatModel::count_tokens`).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenCount {
    /// How many tokens the server counted.
    pub tokens: u64,
    /// Whether the count includes the server's chat template. When it does not, the real prompt is longer by
    /// the template's own tokens.
    pub templated: bool,
}

impl TokenCount {
    /// A count.
    #[must_use]
    pub fn new(tokens: u64, templated: bool) -> Self {
        Self { tokens, templated }
    }
}

impl ChatRequest {
    /// The request as plain text, for a server that counts tokens over text: every text part, tool call
    /// (name and arguments), tool result and tool schema, one per line. Media parts are left out.
    pub(crate) fn flattened_text(&self) -> String {
        use crate::message::{ContentPart, ToolOutput};
        let mut out = String::new();
        let mut line = |text: &str| {
            out.push_str(text);
            out.push('\n');
        };
        let parts = |content: &[ContentPart], line: &mut dyn FnMut(&str)| {
            for part in content {
                if let ContentPart::Text { text } = part {
                    line(text);
                }
            }
        };
        for message in &self.messages {
            match message {
                Message::System(m) => parts(&m.content, &mut line),
                Message::Human(m) => parts(&m.content, &mut line),
                Message::Ai(m) => {
                    line(&m.text);
                    for call in &m.tool_calls {
                        line(&call.name);
                        line(&call.arguments.to_string());
                    }
                }
                Message::Tool(m) => match &m.result {
                    ToolOutput::Text { text } => line(text),
                    ToolOutput::Json { value } => line(&value.to_string()),
                },
            }
        }
        for tool in &self.tools {
            line(&tool.name);
            line(&tool.description);
            line(&tool.parameters.to_string());
        }
        out
    }
}

/// Helpers over any [`ChatModel`], including `dyn ChatModel`. Blanket-implemented; never implement it.
pub trait ChatModelExt: ChatModel {
    /// One call, returning just the model's message.
    fn invoke(
        &self,
        request: impl Into<ChatRequest>,
    ) -> impl Future<Output = Result<AiMessage, ClientError>> + Send;

    /// Asks for JSON matching `schema` and parses the reply as `T`.
    ///
    /// This **overrides** the request's `response_format` with a non-strict JSON schema named
    /// `response`; several local servers reject `strict`. For full control, set
    /// [`ChatRequest::json_schema`], call `chat`, then [`ChatResponse::parse_json`].
    ///
    /// # Errors
    ///
    /// Any error of the call, or [`ClientError::StructuredOutput`] when the reply is not `T`.
    fn structured<T: DeserializeOwned + Send + 'static>(
        &self,
        request: impl Into<ChatRequest>,
        schema: serde_json::Value,
    ) -> impl Future<Output = Result<T, ClientError>> + Send;

    /// Decodes a tool call's arguments as `T`, removing this client's API key from the error text if the
    /// model echoed it. Prefer it to [`ToolCall::arguments_as`] for calls that came from a keyed client.
    ///
    /// # Errors
    ///
    /// [`ClientError::Decode`] when the arguments do not match `T`.
    fn tool_arguments<T: DeserializeOwned>(&self, call: &ToolCall) -> Result<T, ClientError>;

    /// [`structured`](Self::structured) with the schema derived from `T`.
    #[cfg(feature = "schemars")]
    #[cfg_attr(docsrs, doc(cfg(feature = "schemars")))]
    fn structured_typed<T: DeserializeOwned + crate::schema::JsonSchema + Send + 'static>(
        &self,
        request: impl Into<ChatRequest>,
    ) -> impl Future<Output = Result<T, ClientError>> + Send;
}

impl<M: ChatModel + ?Sized> ChatModelExt for M {
    fn tool_arguments<T: DeserializeOwned>(&self, call: &ToolCall) -> Result<T, ClientError> {
        call.arguments_cleaned(|text, cap| self.scrub_server_text(text, cap))
    }

    fn invoke(
        &self,
        request: impl Into<ChatRequest>,
    ) -> impl Future<Output = Result<AiMessage, ClientError>> + Send {
        let request = request.into();
        async move { Ok(self.chat(request).await?.message) }
    }

    fn structured<T: DeserializeOwned + Send + 'static>(
        &self,
        request: impl Into<ChatRequest>,
        schema: serde_json::Value,
    ) -> impl Future<Output = Result<T, ClientError>> + Send {
        let request = request
            .into()
            .json_schema(JsonSchemaFormat::new(schema).name("response").strict(false));
        async move {
            let response = self.chat(request).await?;
            serde_json::from_str(response.text()).map_err(|e| ClientError::StructuredOutput {
                reason: self.scrub_server_text(&e.to_string(), MAX_TEXT_BYTES),
                raw: self.scrub_server_text(response.text(), MAX_RAW_BYTES),
            })
        }
    }

    #[cfg(feature = "schemars")]
    fn structured_typed<T: DeserializeOwned + crate::schema::JsonSchema + Send + 'static>(
        &self,
        request: impl Into<ChatRequest>,
    ) -> impl Future<Output = Result<T, ClientError>> + Send {
        self.structured(request, crate::schema::schema_of::<T>())
    }
}

type EventStream = Pin<Box<dyn Stream<Item = Result<ChatEvent, ClientError>> + Send>>;

/// A stream of chat events. It implements [`futures_core::Stream`], and the inherent methods need no
/// imports. Errors arrive in-band; [`ChatEvent::Done`] is the last item of a successful stream; dropping
/// the stream cancels the request.
pub struct ChatStream {
    inner: EventStream,
}

impl ChatStream {
    /// A stream that yields `events` in order, for fakes and tests.
    pub fn from_events(events: impl IntoIterator<Item = Result<ChatEvent, ClientError>>) -> Self {
        let items: Vec<_> = events.into_iter().collect();
        Self::from_stream(stream::iter(items))
    }

    /// Wraps any stream of events. Used by the backends.
    pub(crate) fn from_stream(
        events: impl Stream<Item = Result<ChatEvent, ClientError>> + Send + 'static,
    ) -> Self {
        Self {
            inner: Box::pin(events),
        }
    }

    /// The next event, or `None` at the end.
    pub async fn next(&mut self) -> Option<Result<ChatEvent, ClientError>> {
        std::future::poll_fn(|cx| self.inner.as_mut().poll_next(cx)).await
    }

    /// Reads the stream to its [`ChatEvent::Done`] and returns that response.
    ///
    /// # Errors
    ///
    /// The first error in the stream, or [`ClientError::Decode`] when it ends without `Done`.
    pub async fn collect_response(self) -> Result<ChatResponse, ClientError> {
        self.collect_with(|_| {}).await
    }

    /// Like [`collect_response`](Self::collect_response), calling `f` on every event first, to print
    /// deltas while collecting.
    ///
    /// # Errors
    ///
    /// As for `collect_response`.
    pub async fn collect_with(
        mut self,
        mut f: impl FnMut(&ChatEvent) + Send,
    ) -> Result<ChatResponse, ClientError> {
        while let Some(item) = self.next().await {
            let event = item?;
            f(&event);
            if let ChatEvent::Done(response) = event {
                return Ok(response);
            }
        }
        Err(ClientError::decode(
            "the reply stream",
            None,
            "the stream ended without a final event",
            Scrubber::none(),
        ))
    }

    /// The text deltas only, as a stream of strings. The stream ends after the first error.
    pub fn text(self) -> impl Stream<Item = Result<String, ClientError>> + Send {
        stream::unfold(Some(self), |state| async move {
            let mut events = state?;
            loop {
                match events.next().await {
                    None => return None,
                    Some(Err(e)) => return Some((Err(e), None)),
                    Some(Ok(ChatEvent::TextDelta(text))) => return Some((Ok(text), Some(events))),
                    Some(Ok(_)) => {}
                }
            }
        })
    }
}

impl Stream for ChatStream {
    type Item = Result<ChatEvent, ClientError>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.inner.as_mut().poll_next(cx)
    }
}

impl fmt::Debug for ChatStream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ChatStream").finish_non_exhaustive()
    }
}

struct ChatInner {
    backend: Arc<dyn Backend>,
    info: ModelInfo,
    card: Option<ModelCard>,
    key: Option<ApiKey>,
}

/// A chat client for one model on one endpoint: the concrete type behind [`ChatModel`].
///
/// Cloning is cheap (a shared handle). `Debug` prints the provider, origin (`scheme://host:port`), model
/// id and protocol; never the key.
#[derive(Clone)]
pub struct ChatClient {
    inner: Arc<ChatInner>,
}

impl ChatClient {
    /// Assembles a client from its parts. The factories (2.3a-1) are the only callers.
    pub(crate) fn from_parts(
        backend: Arc<dyn Backend>,
        info: ModelInfo,
        card: Option<ModelCard>,
        key: Option<ApiKey>,
    ) -> Self {
        Self {
            inner: Arc::new(ChatInner {
                backend,
                info,
                card,
                key,
            }),
        }
    }

    /// One unary call. Shadows the trait method so `client.chat("Hi")` works.
    ///
    /// # Errors
    ///
    /// [`ClientError::InvalidRequest`] for a request that cannot be sent, otherwise whatever the call
    /// returns.
    pub fn chat(
        &self,
        request: impl Into<ChatRequest>,
    ) -> impl Future<Output = Result<ChatResponse, ClientError>> + Send + '_ {
        // Converted before the future exists, so the future is `Send` whatever the argument type is.
        let request = request.into();
        async move {
            request.validate()?;
            self.inner.backend.chat(request).await
        }
    }

    /// One streamed call. A request that cannot be sent is the first (and only) item of the stream.
    pub fn stream(&self, request: impl Into<ChatRequest>) -> ChatStream {
        let request = request.into();
        match request.validate() {
            Ok(()) => self.inner.backend.stream(request),
            Err(e) => ChatStream::from_events([Err(e)]),
        }
    }

    /// How many tokens the server counts in `request`; see [`ChatModel::count_tokens`]. The request is
    /// validated first, as a chat call's is.
    ///
    /// # Errors
    ///
    /// [`ClientError::InvalidRequest`] for a request that cannot be sent, otherwise whatever the call
    /// returns.
    pub fn count_tokens(
        &self,
        request: impl Into<ChatRequest>,
    ) -> impl Future<Output = Result<Option<TokenCount>, ClientError>> + Send + '_ {
        let request = request.into();
        async move {
            request.validate()?;
            self.inner.backend.count_tokens(&request).await
        }
    }

    /// The provider, when the record named one.
    #[must_use]
    pub fn provider(&self) -> Option<&ProviderId> {
        self.inner.info.provider.as_ref()
    }

    /// The protocol in use.
    #[must_use]
    pub fn protocol(&self) -> Protocol {
        self.inner.info.protocol.unwrap_or(Protocol::Auto)
    }

    /// The model's card, when the client was built from one.
    #[must_use]
    pub fn card(&self) -> Option<&ModelCard> {
        self.inner.card.as_ref()
    }

    /// The same endpoint and transport, for another model. The new client has no card, so
    /// [`supports`](ChatModel::supports) is `Unknown`.
    #[must_use]
    pub fn with_model(&self, model_id: &str) -> ChatClient {
        let mut info = self.inner.info.clone();
        info.model_id = model_id.to_owned();
        ChatClient::from_parts(
            self.inner.backend.with_model(model_id),
            info,
            None,
            self.inner.key.clone(),
        )
    }
}

impl ChatModel for ChatClient {
    fn model_id(&self) -> &str {
        &self.inner.info.model_id
    }

    fn supports(&self, feature: &ModelFeature) -> Support {
        self.inner
            .card
            .as_ref()
            .map_or(Support::Unknown, |card| Support::of_card(card, feature))
    }

    fn chat(
        &self,
        request: ChatRequest,
    ) -> Pin<Box<dyn Future<Output = Result<ChatResponse, ClientError>> + Send + '_>> {
        Box::pin(ChatClient::chat(self, request))
    }

    fn stream(&self, request: ChatRequest) -> ChatStream {
        ChatClient::stream(self, request)
    }

    fn describe(&self) -> ModelInfo {
        self.inner.info.clone()
    }

    fn scrub_server_text(&self, text: &str, cap: usize) -> String {
        Scrubber::new(self.inner.key.as_ref()).clean(text, cap)
    }

    fn count_tokens(
        &self,
        request: &ChatRequest,
    ) -> Pin<Box<dyn Future<Output = Result<Option<TokenCount>, ClientError>> + Send + '_>> {
        Box::pin(ChatClient::count_tokens(self, request.clone()))
    }
}

/// Forwards every method, including the hidden `scrub_server_text` and `count_tokens`, so a wrapper never
/// loses the key scrub or the count. A hand-written wrapper of a [`ChatModel`] must forward
/// `scrub_server_text`, `describe` and `count_tokens` too.
macro_rules! forward_chat_model {
    ($($ty:ty),+) => {$(
        impl<M: ChatModel + ?Sized> ChatModel for $ty {
            fn model_id(&self) -> &str {
                (**self).model_id()
            }

            fn supports(&self, feature: &ModelFeature) -> Support {
                (**self).supports(feature)
            }

            fn chat(
                &self,
                request: ChatRequest,
            ) -> Pin<Box<dyn Future<Output = Result<ChatResponse, ClientError>> + Send + '_>> {
                (**self).chat(request)
            }

            fn stream(&self, request: ChatRequest) -> ChatStream {
                (**self).stream(request)
            }

            fn describe(&self) -> ModelInfo {
                (**self).describe()
            }

            fn scrub_server_text(&self, text: &str, cap: usize) -> String {
                (**self).scrub_server_text(text, cap)
            }

            fn count_tokens(
                &self,
                request: &ChatRequest,
            ) -> Pin<Box<dyn Future<Output = Result<Option<TokenCount>, ClientError>> + Send + '_>> {
                (**self).count_tokens(request)
            }
        }
    )+};
}

forward_chat_model!(Arc<M>, Box<M>, &M);

impl fmt::Debug for ChatClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ChatClient")
            .field("provider", &self.inner.info.provider)
            .field("origin", &self.inner.info.origin.as_ref().map(origin_text))
            .field("model", &self.inner.info.model_id)
            .field("protocol", &self.inner.info.protocol)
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

    const DIRTY_ORIGIN: &str =
        "https://user:secret@host:8443/v1/chat?api_key=sk-abcdefghijklmnopqrstu";

    fn info_with_origin(origin: &str) -> ModelInfo {
        let mut info = ModelInfo::new("tiny");
        info.provider = Some(ProviderId::VLLM);
        info.origin = Some(Url::parse(origin).unwrap());
        info.protocol = Some(Protocol::OpenAiCompatible);
        info
    }

    #[test]
    fn model_info_serializes_only_the_origin_and_round_trips() {
        let info = info_with_origin(DIRTY_ORIGIN);
        let json = serde_json::to_string(&info).unwrap();
        assert!(json.contains(r#""origin":"https://host:8443""#), "{json}");
        for leak in ["user", "secret", "v1", "api_key", "sk-"] {
            assert!(!json.contains(leak), "{leak} in {json}");
        }
        let back: ModelInfo = serde_json::from_str(&json).unwrap();
        assert_eq!(back.model_id, "tiny");
        assert_eq!(back.provider, Some(ProviderId::VLLM));
        assert_eq!(back.protocol, Some(Protocol::OpenAiCompatible));
        assert_eq!(back.origin.unwrap().as_str(), "https://host:8443/");
        // A second trip is stable.
        let again = serde_json::to_string(&info_with_origin("https://host:8443")).unwrap();
        assert_eq!(again, json);
    }

    #[test]
    fn model_info_without_optionals_round_trips() {
        let info = ModelInfo::new("tiny");
        let json = serde_json::to_string(&info).unwrap();
        assert_eq!(
            json,
            r#"{"model_id":"tiny","provider":null,"origin":null,"protocol":null}"#
        );
        assert_eq!(serde_json::from_str::<ModelInfo>(&json).unwrap(), info);
        // The optional keys may be missing.
        let sparse: ModelInfo = serde_json::from_str(r#"{"model_id":"tiny"}"#).unwrap();
        assert_eq!(sparse, info);
    }

    #[test]
    fn model_info_origin_with_default_port_and_opaque_origin() {
        let json = serde_json::to_string(&info_with_origin("http://localhost/x")).unwrap();
        assert!(json.contains(r#""origin":"http://localhost""#), "{json}");
        let opaque = serde_json::to_string(&info_with_origin("data:text/plain,hi")).unwrap();
        assert!(opaque.contains(r#""origin":null"#), "{opaque}");
    }

    #[test]
    fn model_info_deserialize_rejects_an_origin_with_more_than_scheme_host_port() {
        for bad in [
            "https://host:8443/v1",
            "https://host:8443?x=1",
            "https://host:8443/#frag",
            "https://user@host:8443",
            "https://user:pw@host:8443",
            "not a url",
            "",
        ] {
            let json = format!(r#"{{"model_id":"tiny","origin":"{bad}"}}"#);
            let error = serde_json::from_str::<ModelInfo>(&json)
                .unwrap_err()
                .to_string();
            assert!(error.contains("invalid origin"), "{bad:?}: {error}");
            // The message never echoes the rejected value.
            assert!(!error.contains("pw") && !error.contains("host:"), "{error}");
        }
        for good in [
            "https://host:8443",
            "https://host:8443/",
            "http://127.0.0.1:11434",
        ] {
            let json = format!(r#"{{"model_id":"tiny","origin":"{good}"}}"#);
            serde_json::from_str::<ModelInfo>(&json).expect(good);
        }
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
        for fragment in ["canary", "user", "/v1/x", "k="] {
            assert!(!shown.contains(fragment), "{fragment} in {shown}");
        }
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

    // --- 2.1c: traits, ChatStream, ChatClient ---

    use std::sync::Mutex;

    use futures_util::StreamExt;

    use crate::backend::BoxFuture;
    use crate::embed::{EmbeddingRequest, Embeddings};
    use crate::mock::MockChatModel;

    /// A backend that answers from a fixed text and records what it was asked.
    struct FakeBackend {
        model: String,
        text: String,
        seen: Mutex<Vec<ChatRequest>>,
    }

    impl FakeBackend {
        fn new(model: &str, text: &str) -> Arc<Self> {
            Arc::new(Self {
                model: model.to_owned(),
                text: text.to_owned(),
                seen: Mutex::new(Vec::new()),
            })
        }
    }

    impl Backend for FakeBackend {
        fn chat(&self, request: ChatRequest) -> BoxFuture<'_, Result<ChatResponse, ClientError>> {
            self.seen.lock().unwrap().push(request);
            let reply = ChatResponse::new(
                AiMessage::new(format!("{}:{}", self.model, self.text)),
                FinishReason::Stop,
            );
            Box::pin(async move { Ok(reply) })
        }

        fn stream(&self, request: ChatRequest) -> ChatStream {
            self.seen.lock().unwrap().push(request);
            let done = ChatResponse::new(AiMessage::new(self.text.clone()), FinishReason::Stop);
            ChatStream::from_events([
                Ok(ChatEvent::TextDelta(self.text.clone())),
                Ok(ChatEvent::Done(done)),
            ])
        }

        fn embed(
            &self,
            _request: EmbeddingRequest,
        ) -> BoxFuture<'_, Result<Embeddings, ClientError>> {
            Box::pin(async { Ok(Embeddings::new(vec![])) })
        }

        fn with_model(&self, model_id: &str) -> Arc<dyn Backend> {
            FakeBackend::new(model_id, &self.text)
        }
    }

    fn info() -> ModelInfo {
        let mut info = ModelInfo::new("llama3");
        info.origin = Some(Url::parse("http://user:pw@127.0.0.1:11434/v1?k=s3cr3t").unwrap());
        info.protocol = Some(Protocol::OllamaNative);
        info
    }

    fn client(text: &str, key: Option<&str>) -> ChatClient {
        ChatClient::from_parts(
            FakeBackend::new("llama3", text),
            info(),
            None,
            key.map(|k| ApiKey::new(k).unwrap()),
        )
    }

    #[tokio::test]
    async fn chat_client_takes_anything_that_converts_and_validates_first() {
        let c = client("hi", None);
        assert_eq!(c.chat("Hi").await.unwrap().text(), "llama3:hi");
        assert_eq!(
            c.chat(vec![Message::human("a")]).await.unwrap().text(),
            "llama3:hi"
        );
        let err = c.chat(ChatRequest::from("x").temperature(f64::NAN)).await;
        assert!(
            matches!(&err, Err(ClientError::InvalidRequest { reason }) if reason.contains("temperature")),
            "{err:?}"
        );
        let err = c.chat(ChatRequest::from("x").top_p(f64::INFINITY)).await;
        assert!(matches!(err, Err(ClientError::InvalidRequest { .. })));
        // The same checks guard the stream path, in-band.
        let mut s = c.stream(ChatRequest::from("x").temperature(f64::NAN));
        assert!(matches!(
            s.next().await,
            Some(Err(ClientError::InvalidRequest { .. }))
        ));
        assert!(s.next().await.is_none());
    }

    #[tokio::test]
    async fn the_trait_object_path_calls_the_same_backend() {
        let c = client("hi", None);
        let model: &dyn ChatModel = &c;
        assert_eq!(model.model_id(), "llama3");
        assert_eq!(model.chat("Hi".into()).await.unwrap().text(), "llama3:hi");
        let response = model.stream("Hi".into()).collect_response().await.unwrap();
        assert_eq!(response.text(), "hi");
        assert_eq!(model.invoke("Hi").await.unwrap().text, "llama3:hi");
    }

    #[test]
    fn accessors_describe_with_model_and_debug() {
        let c = client("hi", Some("sk-canary-0123456789abcdef"));
        assert_eq!(c.protocol(), Protocol::OllamaNative);
        assert!(c.provider().is_none() && c.card().is_none());
        assert_eq!(c.describe().model_id, "llama3");
        assert_eq!(c.supports(&ModelFeature::Tools), Support::Unknown);
        let shown = format!("{c:?}");
        for fragment in ["canary", "user", "pw", "s3cr3t", "/v1", "rig-core", "Rig"] {
            assert!(!shown.contains(fragment), "{fragment} in {shown}");
        }
        assert!(shown.contains("http://127.0.0.1:11434"), "{shown}");
        let other = c.with_model("qwen");
        assert_eq!(other.model_id(), "qwen");
        assert_eq!(c.model_id(), "llama3");
        assert!(other.card().is_none());
        // The key survives `with_model`: the new client still scrubs it.
        assert_eq!(
            other.scrub_server_text("x sk-canary-0123456789abcdef y", 512),
            "x [redacted] y"
        );
        // A bare client has no protocol until the factory sets one.
        let bare =
            ChatClient::from_parts(FakeBackend::new("m", ""), ModelInfo::new("m"), None, None);
        assert_eq!(bare.protocol(), Protocol::Auto);
    }

    #[test]
    fn supports_follows_the_card() {
        let mut card = ModelCard::new("llama3");
        card.enriched = true;
        card.features = [ModelFeature::Tools].into_iter().collect();
        let c = ChatClient::from_parts(FakeBackend::new("llama3", ""), info(), Some(card), None);
        assert_eq!(c.supports(&ModelFeature::Tools), Support::Reported);
        assert_eq!(c.supports(&ModelFeature::Vision), Support::NotReported);
        assert!(c.card().is_some());
        // The new client has no card.
        assert_eq!(
            c.with_model("other").supports(&ModelFeature::Tools),
            Support::Unknown
        );
    }

    #[tokio::test]
    async fn structured_overrides_the_response_format_and_parses() {
        #[derive(Deserialize, Debug, PartialEq)]
        struct City {
            name: String,
        }
        let model = MockChatModel::new("m").reply(ChatResponse::new(
            AiMessage::new(r#"{"name":"Oslo"}"#),
            FinishReason::Stop,
        ));
        let schema = json!({"type": "object"});
        let city: City = model
            .structured(
                ChatRequest::from("x").response_format(ResponseFormat::json_object()),
                schema.clone(),
            )
            .await
            .unwrap();
        assert_eq!(
            city,
            City {
                name: "Oslo".into()
            }
        );
        let sent = &model.requests()[0];
        assert_eq!(
            sent.response_format,
            Some(ResponseFormat::json_schema(schema.clone())),
            "structured replaces the caller's format"
        );
        match &sent.response_format {
            Some(ResponseFormat::JsonSchema(f)) => {
                assert_eq!((f.name.as_str(), f.strict), ("response", false));
            }
            other => panic!("unexpected {other:?}"),
        }
    }

    #[tokio::test]
    async fn structured_scrubs_the_key_from_a_bad_reply() {
        let key = "sk-canary-0123456789abcdef";
        let c = client(&format!("you sent {key}"), Some(key));
        let err = c
            .structured::<u32>("x", json!({}))
            .await
            .expect_err("not a number");
        let shown = format!("{err} {err:?}");
        assert!(!shown.contains("canary"), "{shown}");
        assert!(matches!(err, ClientError::StructuredOutput { .. }));
        // Through a client with no key the same text passes (nothing to hide).
        let plain = client(&format!("you sent {key}"), None);
        let err = plain.structured::<u32>("x", json!({})).await.unwrap_err();
        assert!(format!("{err:?}").contains("canary"));
    }

    #[tokio::test]
    async fn stream_helpers_collect_text_and_report_missing_done() {
        let done = ChatResponse::new(AiMessage::new("ab"), FinishReason::Stop);
        let events = || {
            ChatStream::from_events([
                Ok(ChatEvent::ReasoningDelta("r".into())),
                Ok(ChatEvent::TextDelta("a".into())),
                Ok(ChatEvent::TextDelta("b".into())),
                Ok(ChatEvent::Done(done.clone())),
            ])
        };
        let texts: Vec<_> = events().text().collect().await;
        assert_eq!(texts.len(), 2);
        assert_eq!(texts[1].as_ref().unwrap(), "b");
        let mut seen = Vec::new();
        let got = events()
            .collect_with(|e| {
                if let ChatEvent::TextDelta(t) = e {
                    seen.push(t.clone());
                }
            })
            .await
            .unwrap();
        assert_eq!(
            (got, seen),
            (done.clone(), vec!["a".to_owned(), "b".to_owned()])
        );
        // No Done: an error, not a made-up response.
        let err = ChatStream::from_events([Ok(ChatEvent::TextDelta("a".into()))])
            .collect_response()
            .await
            .unwrap_err();
        assert!(matches!(err, ClientError::Decode { .. }), "{err:?}");
        // The first error wins, and `text()` ends after it.
        let boom = || ClientError::backend("o", "boom", Scrubber::none());
        let err = ChatStream::from_events([Err(boom())])
            .collect_response()
            .await
            .unwrap_err();
        assert!(err.to_string().contains("boom"));
        let items: Vec<_> = ChatStream::from_events([
            Ok(ChatEvent::TextDelta("a".into())),
            Err(boom()),
            Ok(ChatEvent::TextDelta("never".into())),
        ])
        .text()
        .collect()
        .await;
        assert_eq!(items.len(), 2);
        assert!(items[1].is_err());
        assert_eq!(
            format!("{:?}", ChatStream::from_events([])),
            "ChatStream { .. }"
        );
    }

    #[test]
    fn tool_arguments_hide_the_clients_key_and_a_keyless_client_shows_the_text() {
        let key = "sk-canary-0123456789abcdef";
        let call = ToolCall::new("1", "w", json!(key));
        let keyed = client("", Some(key));
        let err = keyed.tool_arguments::<u32>(&call).unwrap_err();
        let shown = format!("{err} {err:?}");
        assert!(
            !shown.contains("canary") && shown.contains("[redacted]"),
            "{shown}"
        );
        // Through a trait object and an Arc as well.
        let shared: Arc<dyn ChatModel> = Arc::new(client("", Some(key)));
        let err = shared.tool_arguments::<u32>(&call).unwrap_err();
        assert!(!format!("{err:?}").contains("canary"));
        // No key: nothing to hide, so the echoed text is still there.
        let err = client("", None).tool_arguments::<u32>(&call).unwrap_err();
        assert!(format!("{err:?}").contains("canary"));
        let ok: u32 = keyed
            .tool_arguments(&ToolCall::new("1", "w", json!(7)))
            .unwrap();
        assert_eq!(ok, 7);
    }

    #[tokio::test]
    async fn forwarding_impls_keep_the_scrub_and_describe() {
        let key = "sk-canary-0123456789abcdef";
        let c = client(&format!("echo {key}"), Some(key));
        let boxed: Box<dyn ChatModel> = Box::new(c.clone());
        let arc: Arc<ChatClient> = Arc::new(c.clone());
        let by_ref: &ChatClient = &c;
        for m in [&boxed as &dyn ChatModel, &arc, &by_ref] {
            assert_eq!(m.model_id(), "llama3");
            assert_eq!(m.describe().model_id, "llama3");
            assert_eq!(m.supports(&ModelFeature::Tools), Support::Unknown);
            assert_eq!(m.scrub_server_text(key, 512), "[redacted]");
            let err = m.structured::<u32>("x", json!({})).await.unwrap_err();
            assert!(!format!("{err:?}").contains("canary"), "{err:?}");
            assert_eq!(
                m.chat("x".into()).await.unwrap().text(),
                format!("llama3:echo {key}")
            );
            assert!(m.stream("x".into()).collect_response().await.is_ok());
        }
    }

    #[test]
    fn chat_returns_a_send_future_for_a_non_send_argument() {
        #[allow(dead_code)] // held only to make the type non-Send
        struct NotSend(std::rc::Rc<()>);
        impl From<NotSend> for ChatRequest {
            fn from(_: NotSend) -> Self {
                ChatRequest::default()
            }
        }
        fn assert_send<T: Send>(_: &T) {}
        let c = client("hi", None);
        let future = c.chat(NotSend(std::rc::Rc::new(())));
        assert_send(&future);
    }
    #[test]
    fn a_default_scrub_hides_nothing_and_sanitizes() {
        struct Fake;
        impl ChatModel for Fake {
            fn model_id(&self) -> &str {
                "f"
            }
            fn supports(&self, _: &ModelFeature) -> Support {
                Support::Unknown
            }
            fn chat(
                &self,
                _: ChatRequest,
            ) -> Pin<Box<dyn Future<Output = Result<ChatResponse, ClientError>> + Send + '_>>
            {
                Box::pin(async { Err(ClientError::backend("o", "r", Scrubber::none())) })
            }
            fn stream(&self, _: ChatRequest) -> ChatStream {
                ChatStream::from_events([])
            }
        }
        assert_eq!(Fake.scrub_server_text("a\u{1b}b", 512), "ab");
        assert_eq!(Fake.describe(), ModelInfo::new("f"));
    }
}
