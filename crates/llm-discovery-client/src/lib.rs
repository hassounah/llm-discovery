//! # llm-discovery-client
//! Rust 1.97.1+. One typed client for the LLM servers `llm-discovery` finds.
//!
//! | I want to…                         | Call                                      |
//! |------------------------------------|-------------------------------------------|
//! | chat with one model                | [`chat_model`] → [`ChatClient`]           |
//! | embed text                         | [`embedding_model`] → [`EmbeddingClient`] |
//! | list or switch models on a server  | `endpoint_client` → `EndpointClient`      |
//! | build a record without a scan      | [`DiscoveredModel::at`]                   |
//! | test without a server              | [`mock::MockChatModel`]                   |
//!
//! [`ChatModel`] is the trait, [`ChatClient`] the concrete type, [`chat_model()`](chat_model) the factory.
//!
//! The client connects to whatever the record names; checking that a record comes from a
//! source you trust is the caller's job.
#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

use std::sync::Arc;

use url::Url as ParsedUrl;

mod backend;
#[cfg(feature = "blocking")]
#[cfg_attr(docsrs, doc(cfg(feature = "blocking")))]
pub mod blocking;
mod chat;
mod dispatch;
mod embed;
mod endpoint;
mod error;
mod key;
mod message;
pub mod mock;
mod options;
mod schema;
mod support;
mod transport;

pub use chat::{
    ChatClient, ChatEvent, ChatModel, ChatModelExt, ChatRequest, ChatResponse, ChatStream,
    FinishReason, JsonSchemaFormat, ModelInfo, ReasoningEffort, ResponseFormat, Usage,
};
pub use embed::{EmbeddingClient, EmbeddingModel, EmbeddingModelExt, EmbeddingRequest, Embeddings};
pub use error::{ApiKeyError, ClientError, ErrorKind, NoEndpointReason, PartKind, StallPhase};
pub use key::ApiKey;
pub use llm_discovery::{
    DiscoveredEndpoint, DiscoveredModel, EndpointUrlError, ModelCard, ModelFeature, ProbeReport,
    ProviderId,
};
pub use message::{
    AiMessage, ContentPart, DocumentSource, HumanMessage, MediaSource, Message, SystemMessage,
    ToolCall, ToolChoice, ToolMessage, ToolOutput, ToolSpec,
};
pub use options::{ClientOptions, ClientOptionsBuilder, Protocol};
pub use support::Support;
pub use url::Url;

#[cfg(feature = "schemars")]
#[cfg_attr(docsrs, doc(cfg(feature = "schemars")))]
pub use schema::schemars;

/// A chat client for the model a record names, with default [`ClientOptions`].
///
/// A factory does no network I/O: it resolves the record to a protocol and a request origin (D15, D16),
/// builds one transport bound to that origin, and returns. The `api_key` is sent only to that origin.
///
/// The client connects to whatever the record names; checking that a record comes from a source you
/// trust is the caller's job.
///
/// ```
/// use llm_discovery_client::{chat_model, DiscoveredModel, ProviderId};
///
/// let mut record = DiscoveredModel::at("http://127.0.0.1:11434", "llama3")?;
/// record.endpoint = record.endpoint.with_provider(ProviderId::OLLAMA);
/// let client = chat_model(&record, None)?;
/// assert_eq!(client.provider(), Some(&ProviderId::OLLAMA));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Errors
///
/// [`ClientError::NoUsableEndpoint`] when the record names nothing the client can talk to (an OpenAI-
/// compatible protocol with no `openai_base_url`, a URL with userinfo, a query or a fragment, an
/// unsupported scheme, an empty model id), and [`ClientError::KeyOverUnverifiedTls`] for a key with
/// `accept_invalid_certs`.
pub fn chat_model(
    model: &DiscoveredModel,
    api_key: Option<ApiKey>,
) -> Result<ChatClient, ClientError> {
    chat_model_with(model, api_key, &ClientOptions::default())
}

/// [`chat_model`] with explicit [`ClientOptions`].
///
/// The client connects to whatever the record names; checking that a record comes from a source you
/// trust is the caller's job.
///
/// # Errors
///
/// The same as [`chat_model`].
pub fn chat_model_with(
    model: &DiscoveredModel,
    api_key: Option<ApiKey>,
    options: &ClientOptions,
) -> Result<ChatClient, ClientError> {
    let (backend, info) = bind(model, api_key.as_ref(), options)?;
    Ok(ChatClient::from_parts(
        backend,
        info,
        Some(model.card.clone()),
        api_key,
    ))
}

/// An embedding client for the model a record names, with default [`ClientOptions`].
///
/// A factory does no network I/O; see [`chat_model`].
///
/// The client connects to whatever the record names; checking that a record comes from a source you
/// trust is the caller's job.
///
/// # Errors
///
/// The same as [`chat_model`].
pub fn embedding_model(
    model: &DiscoveredModel,
    api_key: Option<ApiKey>,
) -> Result<EmbeddingClient, ClientError> {
    embedding_model_with(model, api_key, &ClientOptions::default())
}

/// [`embedding_model`] with explicit [`ClientOptions`].
///
/// The client connects to whatever the record names; checking that a record comes from a source you
/// trust is the caller's job.
///
/// # Errors
///
/// The same as [`chat_model`].
pub fn embedding_model_with(
    model: &DiscoveredModel,
    api_key: Option<ApiKey>,
    options: &ClientOptions,
) -> Result<EmbeddingClient, ClientError> {
    let (backend, info) = bind(model, api_key.as_ref(), options)?;
    Ok(EmbeddingClient::from_parts(
        backend,
        info,
        Some(model.card.clone()),
    ))
}

/// Resolves a record, builds the transport bound to its request origin, and returns the backend and the
/// public description of what it is bound to.
fn bind(
    record: &DiscoveredModel,
    key: Option<&ApiKey>,
    options: &ClientOptions,
) -> Result<(Arc<dyn backend::Backend>, ModelInfo), ClientError> {
    let target = dispatch::resolve(record, options.protocol)?;
    let origin = target.origin.ascii_serialization();
    let transport = transport::Transport::new(target.origin.clone(), key, options).map_err(
        |error| match error {
            transport::TransportError::KeyOverUnverifiedTls => {
                ClientError::key_over_unverified_tls(&origin)
            }
            other => ClientError::backend(&origin, &other.to_string(), error::Scrubber::none()),
        },
    )?;
    let mut info = ModelInfo::new(target.model.clone());
    info.provider.clone_from(&target.provider);
    info.origin = ParsedUrl::parse(&origin).ok();
    info.protocol = Some(target.protocol);
    let backend = backend::RigBackend::new(target, transport, key.cloned());
    Ok((Arc::new(backend), info))
}
