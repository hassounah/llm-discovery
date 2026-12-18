//! Request mapping and error mapping between this crate's types and rig's (D12, D13, D20).
//!
//! [`request`] turns a [`ChatRequest`] into rig's `CompletionRequest`; [`map_error`] turns rig's
//! `ProviderError` into a [`ClientError`] through the scrub pipeline. The unary response mapper arrives in
//! step 2.3a-2 and the stream mapper in 2.3b.
//!
//! rig sits in `backend/rig/` only (D18).

use std::collections::HashMap;

use rig_core::completion::message::ToolChoice as RigToolChoice;
use rig_core::completion::message::{
    AssistantContent, AudioMediaType, CallId, DocumentMediaType, ImageMediaType, MimeType,
    ToolCall as RigToolCall, ToolFunction, ToolName, ToolResultContent, UserContent,
    VideoMediaType,
};
use rig_core::completion::{
    AssistantMessage, CompletionRequest, CompletionResponse, Effort, FinishReason as RigFinish,
    Message as RigMessage, OnUnsupported, Reasoning, ToolDefinition,
};
use rig_core::error::ProviderError;
use rig_core::http_client::Error as HttpError;
use serde_json::{Map, Value, json};

use crate::backend::{MediaClass, is_pdf, utf8_from_base64};
use crate::chat::{
    ChatRequest, ChatResponse, FinishReason, ReasoningEffort, ResponseFormat, Usage,
};
use crate::error::{ClientError, MAX_TEXT_BYTES, Scrubber, StallPhase, parse_retry_after};
use crate::key::ApiKey;
use crate::message::{
    AiMessage, ContentPart, DocumentSource, MediaSource, Message, ToolCall, ToolChoice, ToolOutput,
    ToolSpec,
};
use crate::options::Protocol;
use crate::transport::{Phase, TransportError};

/// What `map_error` needs to know about the client that failed.
pub(crate) struct ErrorContext<'a> {
    /// The request origin, as text.
    pub(crate) origin: &'a str,
    /// The model id.
    pub(crate) model: &'a str,
    /// The client's key, to scrub from server text, when it sent one.
    pub(crate) key: Option<&'a ApiKey>,
}

impl ErrorContext<'_> {
    pub(super) fn scrub(&self) -> Scrubber<'_> {
        Scrubber::new(self.key)
    }
}

/// Maps a rig failure to the crate's error (D13). Every server-derived string goes through the scrub
/// pipeline, and no URL is ever kept: the transport already left it out of its own errors.
pub(crate) fn map_error(error: &ProviderError, ctx: &ErrorContext<'_>) -> ClientError {
    let (origin, model, scrub) = (ctx.origin, ctx.model, ctx.scrub());
    match error {
        ProviderError::Http(http) => map_http(http, ctx),
        ProviderError::ProviderResponse(reply) | ProviderError::InvalidAuthentication(reply) => {
            match reply.status.map(|s| s.as_u16()) {
                Some(status @ (401 | 403)) => {
                    ClientError::unauthorized(origin, model, status, ctx.key.is_some())
                }
                Some(status) => {
                    let retry_after = reply.headers.as_ref().and_then(parse_retry_after);
                    ClientError::status_error(
                        origin,
                        model,
                        status,
                        &reply.body,
                        retry_after,
                        scrub,
                    )
                }
                None => ClientError::backend(origin, &reply.body, scrub),
            }
        }
        ProviderError::Json(e) => ClientError::decode(origin, Some(model), &e.to_string(), scrub),
        ProviderError::Response(reason) => ClientError::decode(origin, Some(model), reason, scrub),
        ProviderError::MismatchedDimensions { .. } => {
            ClientError::decode(origin, Some(model), &error.to_string(), scrub)
        }
        ProviderError::Truncated => ClientError::truncated(origin, model),
        ProviderError::Stalled(after) => {
            ClientError::stalled(origin, model, *after, StallPhase::BetweenChunks)
        }
        ProviderError::Request(reason) => {
            ClientError::invalid_request(&scrub.clean(&reason.to_string(), MAX_TEXT_BYTES))
        }
        ProviderError::UnsupportedOption(option) => {
            ClientError::invalid_request(&scrub.clean(&option.to_string(), MAX_TEXT_BYTES))
        }
        other => ClientError::backend(origin, &other.to_string(), scrub),
    }
}

/// A transport failure travels inside rig's boxed HTTP error; recover it by downcast (F3).
fn map_http(http: &HttpError, ctx: &ErrorContext<'_>) -> ClientError {
    let (origin, model, scrub) = (ctx.origin, ctx.model, ctx.scrub());
    let (HttpError::Transient(inner) | HttpError::Permanent(inner)) = http else {
        return ClientError::backend(origin, &http.to_string(), scrub);
    };
    let Some(error) = inner.downcast_ref::<TransportError>() else {
        return ClientError::backend(origin, &http.to_string(), scrub);
    };
    match error {
        TransportError::KeyOverUnverifiedTls => ClientError::key_over_unverified_tls(origin),
        TransportError::Connect { reason } => ClientError::connect(origin, model, reason, scrub),
        TransportError::Tls { reason } => ClientError::tls(origin, model, reason, scrub),
        TransportError::Redirect { status } => ClientError::redirect(origin, model, *status),
        TransportError::Stalled { phase, after } => ClientError::stalled(
            origin,
            model,
            *after,
            match phase {
                Phase::FirstByte => StallPhase::FirstByte,
                Phase::BetweenChunks => StallPhase::BetweenChunks,
            },
        ),
        TransportError::Timeout { after } => ClientError::timeout(origin, model, *after),
        TransportError::BodyReset => ClientError::truncated(origin, model),
        TransportError::TooLarge { limit, what } => {
            ClientError::too_large(origin, model, *limit, what)
        }
        TransportError::InvalidRequest { reason }
        | TransportError::Setup { reason }
        | TransportError::Request { reason } => ClientError::backend(origin, reason, scrub),
    }
}

/// Maps a request to rig's (D12, D20). The caller has already run the precheck (D19), so a part the wire
/// cannot express is refused before this runs; the few refusals here are for input rig cannot represent at
/// all.
///
/// - `extra_body` becomes `additional_params`. rig places it by protocol: merged at the top level of the
///   OpenAI-compatible body, and on Ollama native split by key (the known top-level keys stay at the top,
///   every other key goes inside `options`).
/// - `response_format` becomes the protocol's own field in the body: `response_format` on OpenAI-compatible, `format`
///   on Ollama.
/// - `on_unsupported(Error)` makes rig refuse an option it would drop (D20).
///
/// # Errors
///
/// [`ClientError::InvalidRequest`] for an empty history, an empty tool name, a tool result whose tool name
/// cannot be found, a system message with a non-text part.
pub(crate) fn request(
    request: &ChatRequest,
    protocol: Protocol,
) -> Result<CompletionRequest, ClientError> {
    request.validate()?;
    let mut history = history(&request.messages)?;
    // rig takes the last message as the prompt and the rest as the history before it.
    let prompt = history
        .pop()
        .ok_or_else(|| ClientError::invalid_request("the request has no messages"))?;
    let mut out = CompletionRequest::new(prompt)
        .messages(history)
        .on_unsupported(OnUnsupported::Error);

    for spec in &request.tools {
        out = out.tool(tool_definition(spec)?);
    }
    if let Some(choice) = &request.tool_choice {
        out = out.tool_choice(match choice {
            ToolChoice::Auto => RigToolChoice::Auto,
            ToolChoice::None => RigToolChoice::None,
            ToolChoice::Required => RigToolChoice::Required,
            ToolChoice::Tool { name } => RigToolChoice::Specific {
                function_names: vec![tool_name(name)?],
            },
        });
    }
    if let Some(t) = request.temperature {
        out = out.temperature(t);
    }
    if let Some(n) = request.max_tokens {
        out = out.max_tokens(n);
    }
    let native = protocol == Protocol::OllamaNative;
    let mut extra = Map::new();
    if native {
        // Ollama's own mapping takes these into `options` and `think`.
        if let Some(p) = request.top_p {
            out = out.top_p(p);
        }
        if let Some(seed) = request.seed {
            out = out.seed(seed);
        }
        if !request.stop.is_empty() {
            out = out.stop(request.stop.iter().cloned());
        }
        if let Some(effort) = request.reasoning_effort {
            out = out.reasoning(reasoning(effort));
        }
    } else {
        // rig knows no option mapping for a gateway dialect and, under `on_unsupported(Error)`, refuses
        // these. They are standard Chat Completions fields, so they go in the body as they are.
        if let Some(p) = request.top_p {
            extra.insert("top_p".to_owned(), json!(p));
        }
        if let Some(seed) = request.seed {
            extra.insert("seed".to_owned(), json!(seed));
        }
        if !request.stop.is_empty() {
            extra.insert("stop".to_owned(), json!(request.stop));
        }
        if let Some(effort) = request.reasoning_effort {
            extra.insert(
                "reasoning_effort".to_owned(),
                json!(match effort {
                    ReasoningEffort::None => "none",
                    ReasoningEffort::Low => "low",
                    ReasoningEffort::Medium => "medium",
                    ReasoningEffort::High => "high",
                }),
            );
        }
    }

    // `response_format` goes in the body directly, so the caller's `strict` and name are honoured; rig's
    // own `output_schema` always sends `strict: true`. Whether the wire accepts it is the precheck's
    // question (D19).
    match &request.response_format {
        Some(ResponseFormat::JsonSchema(format)) if native => {
            extra.insert("format".to_owned(), format.schema.clone());
        }
        Some(ResponseFormat::JsonSchema(format)) => {
            extra.insert(
                "response_format".to_owned(),
                json!({"type": "json_schema", "json_schema": {
                    "name": format.name,
                    "strict": format.strict,
                    "schema": format.schema,
                }}),
            );
        }
        Some(ResponseFormat::JsonObject) if native => {
            extra.insert("format".to_owned(), json!("json"));
        }
        Some(ResponseFormat::JsonObject) => {
            extra.insert("response_format".to_owned(), json!({"type": "json_object"}));
        }
        None => {}
    }

    // The caller's own `extra_body` entries win over every one set above.
    extra.extend(request.extra_body.clone().unwrap_or_default());
    if !extra.is_empty() {
        out.additional_params = Some(Value::Object(extra));
    }
    Ok(out)
}

fn reasoning(effort: ReasoningEffort) -> Reasoning {
    match effort {
        ReasoningEffort::None => Reasoning::Off,
        ReasoningEffort::Low => Reasoning::Effort(Effort::Low),
        ReasoningEffort::Medium => Reasoning::Effort(Effort::Medium),
        ReasoningEffort::High => Reasoning::Effort(Effort::High),
    }
}

fn tool_name(name: &str) -> Result<ToolName, ClientError> {
    ToolName::new(name).map_err(|_| ClientError::invalid_request("a tool name is empty"))
}

fn tool_definition(spec: &ToolSpec) -> Result<ToolDefinition, ClientError> {
    Ok(ToolDefinition {
        name: tool_name(&spec.name)?,
        description: spec.description.clone(),
        parameters: spec.parameters.clone(),
        annotations: Default::default(),
    })
}

/// The tool names by call id, for tool messages that carry no name (D8).
fn call_names(messages: &[Message]) -> HashMap<&str, &str> {
    messages
        .iter()
        .filter_map(|m| match m {
            Message::Ai(ai) => Some(ai.tool_calls.iter()),
            _ => None,
        })
        .flatten()
        .map(|call| (call.id.as_str(), call.name.as_str()))
        .collect()
}

fn history(messages: &[Message]) -> Result<Vec<RigMessage>, ClientError> {
    let names = call_names(messages);
    messages
        .iter()
        .map(|message| match message {
            Message::System(m) => Ok(RigMessage::System {
                content: system_text(&m.content)?,
            }),
            Message::Human(m) => Ok(RigMessage::User {
                content: m.content.iter().map(user_part).collect(),
            }),
            Message::Ai(m) => assistant(m),
            Message::Tool(m) => {
                let name = m
                    .name
                    .as_deref()
                    .or_else(|| names.get(m.tool_call_id.as_str()).copied())
                    .ok_or_else(|| {
                        ClientError::invalid_request(
                            "a tool message names no tool and matches no earlier tool call",
                        )
                    })?;
                let content = match &m.result {
                    ToolOutput::Text { text } => ToolResultContent::text(text.clone()),
                    ToolOutput::Json { value } => ToolResultContent::json(value.clone()),
                };
                let mut part = UserContent::tool_result(
                    CallId::from_wire(m.tool_call_id.clone()),
                    tool_name(name)?,
                    vec![content],
                );
                if let UserContent::ToolResult(result) = &mut part {
                    result.is_error = m.is_error;
                }
                Ok(RigMessage::User {
                    content: vec![part],
                })
            }
        })
        .collect()
}

/// A system message is text only on every wire; parts join with a newline.
fn system_text(parts: &[ContentPart]) -> Result<String, ClientError> {
    let mut text = String::new();
    for part in parts {
        let ContentPart::Text { text: t } = part else {
            return Err(ClientError::invalid_request(
                "a system message can only hold text",
            ));
        };
        if !text.is_empty() {
            text.push('\n');
        }
        text.push_str(t);
    }
    Ok(text)
}

/// An assistant turn replays its text and tool calls. Its reasoning is not sent back: no wire takes it.
fn assistant(message: &AiMessage) -> Result<RigMessage, ClientError> {
    let mut content = Vec::new();
    if !message.text.is_empty() {
        content.push(AssistantContent::text(message.text.clone()));
    }
    for call in &message.tool_calls {
        content.push(AssistantContent::ToolCall(RigToolCall::from_wire(
            call.id.clone(),
            ToolFunction::new(tool_name(&call.name)?, call.arguments.clone()),
        )));
    }
    Ok(RigMessage::Assistant(AssistantMessage::new(content)))
}

fn user_part(part: &ContentPart) -> UserContent {
    match part {
        ContentPart::Text { text } => UserContent::text(text.clone()),
        ContentPart::Image { source, mime_type } => {
            let media = mime_type.as_deref().and_then(image_type);
            match source {
                MediaSource::Url { url } => UserContent::image_url(url.to_string(), media, None),
                MediaSource::Base64 { data } => {
                    UserContent::image_base64(data.clone(), media, None)
                }
            }
        }
        ContentPart::Audio { source, mime_type } => {
            let media = mime_type.as_deref().and_then(audio_type);
            match source {
                MediaSource::Url { url } => UserContent::audio_url(url.to_string(), media),
                MediaSource::Base64 { data } => UserContent::audio_base64(data.clone(), media),
            }
        }
        ContentPart::Video { source, mime_type } => {
            let media = mime_type.as_deref().and_then(video_type);
            match source {
                MediaSource::Url { url } => UserContent::video_url(url.to_string(), media),
                MediaSource::Base64 { data } => UserContent::video_base64(data.clone(), media),
            }
        }
        ContentPart::Document { source, mime_type } => {
            let media = mime_type.as_deref().and_then(document_type);
            match source {
                DocumentSource::Url { url } => UserContent::document_url(url.to_string(), media),
                DocumentSource::Base64 { data } => {
                    if is_pdf(data, mime_type.as_deref()) {
                        UserContent::document_base64(data.clone(), Some(DocumentMediaType::PDF))
                    } else if let Some(text) = utf8_from_base64(data) {
                        // A UTF-8 document is text on every wire (§6.2).
                        UserContent::document_text(text, media)
                    } else {
                        UserContent::document_base64(data.clone(), media)
                    }
                }
                DocumentSource::Text { text } => UserContent::document_text(text.clone(), media),
            }
        }
    }
}

/// The most content blocks and the most tool calls a reply may hold (D27).
pub(super) const MAX_ITEMS: usize = 128;
/// The most bytes of arguments one tool call may hold (D27).
pub(super) const MAX_ARGUMENT_BYTES: usize = 1024 * 1024;

/// Media types are case-insensitive (RFC 2045): rig matches them in lower case.
fn image_type(mime: &str) -> Option<ImageMediaType> {
    ImageMediaType::from_mime_type(&mime.to_ascii_lowercase())
}

fn audio_type(mime: &str) -> Option<AudioMediaType> {
    AudioMediaType::from_mime_type(&mime.to_ascii_lowercase())
}

fn video_type(mime: &str) -> Option<VideoMediaType> {
    VideoMediaType::from_mime_type(&mime.to_ascii_lowercase())
}

fn document_type(mime: &str) -> Option<DocumentMediaType> {
    DocumentMediaType::from_mime_type(&mime.to_ascii_lowercase())
}

/// Whether rig can type a base64 part of this class from `mime_type`. A part it cannot type is replaced by
/// a placeholder text, which `precheck` must refuse first (K2).
pub(crate) fn media_type_known(class: MediaClass, mime_type: Option<&str>) -> bool {
    let Some(mime) = mime_type else {
        return false;
    };
    match class {
        MediaClass::Image => image_type(mime).is_some(),
        MediaClass::Audio => audio_type(mime).is_some(),
        MediaClass::Video => video_type(mime).is_some(),
    }
}

/// The finished tool calls of a reply, in order, under the D27 caps. A call that rig marks unfinished
/// (cut off by the token cap) is never returned: its arguments are not what the model meant to send.
///
/// # Errors
///
/// [`ClientError::TooLarge`] for more than 128 calls or content blocks, or a call whose arguments pass 1 MiB.
pub(super) fn finished_calls(
    reply: &CompletionResponse,
    ctx: &ErrorContext<'_>,
) -> Result<Vec<ToolCall>, ClientError> {
    let (origin, model) = (ctx.origin, ctx.model);
    // Counted before anything is copied, tool calls first (they are also content blocks).
    if reply.tool_calls().count() > MAX_ITEMS {
        return Err(ClientError::too_large(
            origin,
            model,
            MAX_ITEMS,
            "tool calls",
        ));
    }
    if reply.choice.len() > MAX_ITEMS {
        return Err(ClientError::too_large(origin, model, MAX_ITEMS, "choices"));
    }
    let unfinished: Vec<_> = reply.unfinished_calls().map(|call| &call.id).collect();
    let mut calls = Vec::new();
    for call in reply.tool_calls() {
        if unfinished.contains(&&call.id) {
            continue;
        }
        let size = call
            .function
            .invalid_arguments
            .as_ref()
            .map_or_else(|| call.function.raw_arguments().len(), String::len);
        if size > MAX_ARGUMENT_BYTES {
            return Err(ClientError::too_large(
                origin,
                model,
                MAX_ARGUMENT_BYTES,
                "bytes of tool call arguments",
            ));
        }
        let arguments = match &call.function.invalid_arguments {
            Some(raw) => Value::String(raw.clone()),
            None => Value::Object(call.function.arguments.clone()),
        };
        calls.push(ToolCall::new(
            call.id.wire().into_owned(),
            call.function.name.to_string(),
            arguments,
        ));
    }
    Ok(calls)
}

/// How a reply ended. A reason the server wrote itself goes through the scrub pipeline.
pub(super) fn finish_reason(
    finish: Option<RigFinish>,
    has_tool_calls: bool,
    scrub: &Scrubber<'_>,
) -> FinishReason {
    match finish {
        Some(RigFinish::Stop) | None if has_tool_calls => FinishReason::ToolCalls,
        Some(RigFinish::Stop) | None => FinishReason::Stop,
        Some(RigFinish::Length) => FinishReason::Length,
        Some(RigFinish::ToolCalls) => FinishReason::ToolCalls,
        Some(RigFinish::ContentFilter) => FinishReason::ContentFilter,
        Some(RigFinish::Other(reason)) => match reason.as_str() {
            "stop" => FinishReason::Stop,
            "length" => FinishReason::Length,
            "tool_calls" => FinishReason::ToolCalls,
            "content_filter" => FinishReason::ContentFilter,
            _ => FinishReason::Other(scrub.clean(&reason, MAX_TEXT_BYTES)),
        },
        Some(_) => FinishReason::Other("unknown".to_owned()),
    }
}

/// The token counts of a reply, or nothing when the server sent none.
pub(super) fn usage_of(usage: &rig_core::completion::Usage) -> Option<Usage> {
    if usage.input_tokens.is_none()
        && usage.output_tokens.is_none()
        && usage.reasoning_tokens.is_none()
    {
        return None;
    }
    let mut counts = Usage::new(usage.input_tokens, usage.output_tokens);
    counts.reasoning_tokens = usage.reasoning_tokens;
    Some(counts)
}

/// The reply as the crate's own type, from its finished calls: the text, the reasoning, the calls, how the
/// reply ended and the counts. Shared by the unary and the stream mapper.
///
/// A reply that ended on the token cap (`Length`) loses the calls whose arguments are not valid JSON: they
/// were cut off in the middle. A `ToolCalls` finish with no call left maps to `Stop`.
pub(super) fn chat_response(
    reply: &CompletionResponse,
    mut calls: Vec<ToolCall>,
    scrub: &Scrubber<'_>,
) -> ChatResponse {
    let mut finish = finish_reason(reply.finish_reason(), !calls.is_empty(), scrub);
    if finish == FinishReason::Length {
        calls.retain(|call| !call.arguments.is_string());
    } else if finish == FinishReason::ToolCalls && calls.is_empty() {
        finish = FinishReason::Stop;
    }
    let mut message = AiMessage::new(reply.text()).with_tool_calls(calls);
    let reasoning = reply.reasoning();
    if !reasoning.is_empty() {
        message = message.with_reasoning(reasoning);
    }
    let mut out = ChatResponse::new(message, finish);
    out.usage = usage_of(&reply.usage);
    out
}

/// Maps rig's unary reply to the crate's (D11, D27).
///
/// # Errors
///
/// [`ClientError::TooLarge`] past the D27 caps; [`ClientError::Backend`] for a reply that carries an error
/// or was aborted.
pub(crate) fn response(
    reply: &CompletionResponse,
    ctx: &ErrorContext<'_>,
) -> Result<ChatResponse, ClientError> {
    if let Some(error) = reply.error.as_ref().or(reply.aborted.as_ref()) {
        return Err(ClientError::backend(ctx.origin, error, ctx.scrub()));
    }
    let calls = finished_calls(reply, ctx)?;
    Ok(chat_response(reply, calls, &ctx.scrub()))
}

#[cfg(test)]
#[path = "convert_tests.rs"]
mod tests;
