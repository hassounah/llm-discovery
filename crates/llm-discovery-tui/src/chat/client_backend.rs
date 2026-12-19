//! The chat backend over `llm-discovery-client` (D33, D34), behind the `chat` feature.
//!
//! It only maps [`ChatEvent`]s to [`RawEvent`]s: strings stay exactly as the server sent them, and
//! [`forward`](super::task::forward) is the one place that makes them safe to draw (D59). The key arrives
//! from [`key_choice`] and is wrapped in an `ApiKey` here; it is never logged, and this
//! module installs no tracing subscriber (D31).

use std::path::PathBuf;
use std::sync::Arc;

use llm_discovery::{DiscoveredModel, TlsStatus, credential_env_var};
use llm_discovery_client::{
    ApiKey, ChatEvent, ChatModel, ChatRequest, ClientError, ClientOptions, FinishReason, Message,
    chat_model_with,
};
use serde_json::Value;
use tokio::sync::mpsc;

use super::key_choice;
use super::task::{RawEvent, RawStop, Usage};
use super::{ChatBackend, ChatHandle, ChatTurn, Role};

/// The cap on one streamed reply, smaller than the library's default: a pane has no use for 32 MiB.
const MAX_STREAM_BYTES: usize = 8 * 1024 * 1024;
/// Events buffered between the stream task and the loop.
const CHANNEL_DEPTH: usize = 64;

/// Starts turns with `llm-discovery-client`, with the TLS choices the command line made.
#[derive(Debug, Clone, Default)]
pub struct ClientBackend {
    insecure: bool,
    ca_file: Option<PathBuf>,
}

impl ClientBackend {
    /// A backend. `insecure` is `--insecure`: it accepts an invalid certificate only for a record whose
    /// scan did not verify one. `ca_file` is `--ca-file`.
    #[must_use]
    pub fn new(insecure: bool, ca_file: Option<PathBuf>) -> Self {
        Self { insecure, ca_file }
    }

    /// The client options for `model`: the default timers, the stream cap, `--ca-file`, and
    /// `--insecure` only where the scan did not verify the certificate. `send_key_over_unverified_tls`
    /// is never set, so a key cannot go over an unchecked connection.
    fn options(&self, model: &DiscoveredModel) -> Result<ClientOptions, String> {
        let mut builder = ClientOptions::builder().max_stream_bytes(MAX_STREAM_BYTES);
        if let Some(path) = &self.ca_file {
            builder = builder.ca_file(path.clone());
        }
        if self.insecure && model.endpoint.tls != TlsStatus::Verified {
            builder = builder.accept_invalid_certs(true);
        }
        builder.build().map_err(|e| e.to_string())
    }
}

impl ChatBackend for ClientBackend {
    fn start(
        &self,
        model: &DiscoveredModel,
        key: Option<String>,
        history: &[ChatTurn],
    ) -> Result<ChatHandle, String> {
        let options = self.options(model)?;
        let key = key
            .map(|k| ApiKey::new(k).map_err(|e| e.to_string()))
            .transpose()?;
        let client = chat_model_with(model, key, &options).map_err(|e| describe(&e, model))?;
        Ok(spawn_turn(
            Arc::new(client),
            request_of(history),
            model.clone(),
        ))
    }
}

/// An error as the TUI user should read it: the library's `Display`, except where its advice names a
/// library option the TUI user cannot set. The wording is built only from the error's kind, its variant's
/// fields (already scrubbed by the client) and environment variable *names*; no key value and no fresh
/// `to_string()` of a body or a transport error is involved.
fn describe(error: &ClientError, model: &DiscoveredModel) -> String {
    let provider = model.endpoint.provider.as_ref();
    match error {
        ClientError::Stalled { after, .. } => format!(
            "no reply after {} s; the model may still be loading. Alt-A retries",
            after.as_secs()
        ),
        ClientError::Unauthorized {
            key_sent: false, ..
        } => key_choice::required_notice(provider),
        ClientError::Unauthorized { key_sent: true, .. } => {
            match model
                .endpoint
                .credential_tier
                .and_then(|tier| credential_env_var(tier, provider))
            {
                Some(var) => format!("the key from {var} was refused"),
                None => "the key was refused".to_owned(),
            }
        }
        ClientError::Tls { origin, reason, .. } => format!(
            "TLS with {origin} failed: {reason}; start the TUI with --ca-file <file> to trust this server"
        ),
        other => other.to_string(),
    }
}

/// The request history as client messages.
fn request_of(history: &[ChatTurn]) -> ChatRequest {
    ChatRequest::new(
        history
            .iter()
            .map(|turn| match turn.role {
                Role::User => Message::human(turn.text.clone()),
                Role::Assistant => Message::ai(turn.text.clone()),
            })
            .collect(),
    )
}

/// Streams `request` on a task and hands its events to the loop. Aborting the task (the handle's
/// `cancel`) drops the stream, which closes the connection.
fn spawn_turn(
    model: Arc<dyn ChatModel>,
    request: ChatRequest,
    record: DiscoveredModel,
) -> ChatHandle {
    let (tx, rx) = mpsc::channel(CHANNEL_DEPTH);
    let task = tokio::spawn(async move {
        let mut stream = model.stream(request);
        while let Some(item) = stream.next().await {
            let (event, last) = match item {
                Ok(event) => match raw_event(event) {
                    Some(raw) => {
                        let last = matches!(raw, RawEvent::Done { .. });
                        (raw, last)
                    }
                    None => continue,
                },
                Err(error) => (RawEvent::Error(describe(&error, &record)), true),
            };
            if tx.send(event).await.is_err() || last {
                return;
            }
        }
    });
    ChatHandle::new(rx, Some(task.abort_handle()))
}

/// One client event as a raw event. Tool-call starts and fragments are not shown: the finished call is.
fn raw_event(event: ChatEvent) -> Option<RawEvent> {
    match event {
        ChatEvent::TextDelta(text) => Some(RawEvent::Text(text)),
        ChatEvent::ReasoningDelta(text) => Some(RawEvent::Reasoning(text)),
        ChatEvent::ToolCallEnd(call) => Some(RawEvent::ToolCall {
            name: call.name,
            arguments: match call.arguments {
                Value::String(raw) => raw,
                other => other.to_string(),
            },
        }),
        ChatEvent::Done(response) => {
            let usage = response.usage.as_ref().and_then(|u| {
                Some(Usage {
                    input: u.input_tokens?,
                    output: u.output_tokens?,
                })
            });
            Some(RawEvent::Done {
                stop: match response.finish_reason {
                    FinishReason::Stop | FinishReason::ToolCalls => RawStop::Completed,
                    FinishReason::Length => RawStop::Note("truncated (max tokens)".to_owned()),
                    FinishReason::ContentFilter => {
                        RawStop::Note("finished: content_filter".to_owned())
                    }
                    FinishReason::Other(other) => RawStop::Note(format!("finished: {other}")),
                    _ => RawStop::Note("finished: unknown".to_owned()),
                },
                usage,
            })
        }
        // Starts and fragments of tool calls (and any event added later) are not drawn.
        _ => None,
    }
}

#[cfg(test)]
#[path = "client_backend_tests.rs"]
mod tests;
