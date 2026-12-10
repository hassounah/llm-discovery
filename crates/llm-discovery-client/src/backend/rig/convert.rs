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
    AssistantMessage, CompletionRequest, Effort, Message as RigMessage, OnUnsupported, Reasoning,
    ToolDefinition,
};
use rig_core::error::ProviderError;
use rig_core::http_client::Error as HttpError;
use serde_json::{Map, Value, json};

use crate::chat::{ChatRequest, ReasoningEffort, ResponseFormat};
use crate::error::{ClientError, MAX_TEXT_BYTES, Scrubber, StallPhase};
use crate::key::ApiKey;
use crate::message::{
    AiMessage, ContentPart, DocumentSource, MediaSource, Message, ToolChoice, ToolOutput, ToolSpec,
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
    fn scrub(&self) -> Scrubber<'_> {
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
                    ClientError::status_error(origin, model, status, &reply.body, scrub)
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
            let media = mime_type
                .as_deref()
                .and_then(ImageMediaType::from_mime_type);
            match source {
                MediaSource::Url { url } => UserContent::image_url(url.to_string(), media, None),
                MediaSource::Base64 { data } => {
                    UserContent::image_base64(data.clone(), media, None)
                }
            }
        }
        ContentPart::Audio { source, mime_type } => {
            let media = mime_type
                .as_deref()
                .and_then(AudioMediaType::from_mime_type);
            match source {
                MediaSource::Url { url } => UserContent::audio_url(url.to_string(), media),
                MediaSource::Base64 { data } => UserContent::audio_base64(data.clone(), media),
            }
        }
        ContentPart::Video { source, mime_type } => {
            let media = mime_type
                .as_deref()
                .and_then(VideoMediaType::from_mime_type);
            match source {
                MediaSource::Url { url } => UserContent::video_url(url.to_string(), media),
                MediaSource::Base64 { data } => UserContent::video_base64(data.clone(), media),
            }
        }
        ContentPart::Document { source, mime_type } => {
            let media = mime_type
                .as_deref()
                .and_then(DocumentMediaType::from_mime_type);
            match source {
                DocumentSource::Url { url } => UserContent::document_url(url.to_string(), media),
                DocumentSource::Base64 { data } => {
                    UserContent::document_base64(data.clone(), media)
                }
                DocumentSource::Text { text } => UserContent::document_text(text.clone(), media),
            }
        }
    }
}

#[cfg(test)]
#[path = "convert_tests.rs"]
mod tests;
