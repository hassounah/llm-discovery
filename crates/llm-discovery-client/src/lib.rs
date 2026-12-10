//! # llm-discovery-client
//! Rust 1.97.1+. One typed client for the LLM servers `llm-discovery` finds.
//!
//! | I want to…                         | Call                                      |
//! |------------------------------------|-------------------------------------------|
//! | chat with one model                | `chat_model` → `ChatClient`               |
//! | embed text                         | `embedding_model` → `EmbeddingClient`     |
//! | list or switch models on a server  | `endpoint_client` → `EndpointClient`      |
//! | build a record without a scan      | `DiscoveredModel::at(url, model_id)`      |
//! | test without a server              | `mock::MockChatModel`                     |
//!
//! `ChatModel` is the trait, `ChatClient` the concrete type, `chat_model()` the factory.
//!
//! The client connects to whatever the record names; checking that a record comes from a
//! source you trust is the caller's job.
#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

// `backend`, `dispatch` and `transport` have no caller until the factories land (2.3a-1); the allows go then.
#[allow(dead_code)]
mod backend;
#[cfg(feature = "blocking")]
#[cfg_attr(docsrs, doc(cfg(feature = "blocking")))]
pub mod blocking;
mod chat;
#[allow(dead_code)]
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
#[allow(dead_code)]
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
