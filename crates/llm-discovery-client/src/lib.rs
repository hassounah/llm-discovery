//! # llm-discovery-client
//! Rust 1.97.1+. One typed client for the LLM servers `llm-discovery` finds.
//!
//! | I want to…                         | Call                                      |
//! |------------------------------------|-------------------------------------------|
//! | chat with one model                | [`chat_model`] → [`ChatClient`]           |
//! | embed text                         | [`embedding_model`] → [`EmbeddingClient`] |
//! | list or switch models on a server  | [`endpoint_client`] → [`EndpointClient`]  |
//! | build a record without a scan      | [`DiscoveredModel::at`]                   |
//! | test without a server              | [`mock::MockChatModel`]                   |
//!
//! [`ChatModel`] is the trait, [`ChatClient`] the concrete type, [`chat_model()`](chat_model) the factory.
//!
//! The client connects to whatever the record names; checking that a record comes from a
//! source you trust is the caller's job.
//!
//! # A record built by hand
//!
//! [`DiscoveredModel::at`] gives a record that names no provider, and the client needs the wire. Name the
//! provider for an Ollama server, or give the OpenAI-compatible base URL for any other:
//!
//! ```
//! use llm_discovery_client::{chat_model, DiscoveredModel, ProviderId, Url};
//!
//! // An Ollama server (native wire).
//! let mut ollama = DiscoveredModel::at("http://127.0.0.1:11434", "llama3")?;
//! ollama.endpoint = ollama.endpoint.with_provider(ProviderId::OLLAMA);
//! assert!(chat_model(&ollama, None).is_ok());
//!
//! // Any OpenAI-compatible server (vLLM, llama.cpp, ...).
//! let mut other = DiscoveredModel::at("http://127.0.0.1:8000", "my-model")?;
//! other.endpoint = other.endpoint.with_openai_base_url(Url::parse("http://127.0.0.1:8000/v1")?);
//! assert!(chat_model(&other, None).is_ok());
//!
//! // Without either, the factory says which URL is missing.
//! let bare = DiscoveredModel::at("http://127.0.0.1:8000", "my-model")?;
//! assert!(chat_model(&bare, None).is_err());
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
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
    FinishReason, JsonSchemaFormat, ModelInfo, ReasoningEffort, ResponseFormat, TokenCount, Usage,
};
pub use embed::{EmbeddingClient, EmbeddingModel, EmbeddingModelExt, EmbeddingRequest, Embeddings};
pub use endpoint::EndpointClient;
pub use error::{
    ApiKeyError, ClientError, ContextOverflow, ErrorKind, NoEndpointReason, PartKind, StallPhase,
};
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

/// Troubleshooting: the errors the client returns and what to do about each.
#[cfg(doc)]
#[doc = include_str!("../docs/errors.md")]
pub mod troubleshooting {}

/// The providers: which wire each uses, what each server accepts and what the client refuses before sending.
#[cfg(doc)]
#[doc = include_str!("../docs/providers.md")]
pub mod providers {}

#[cfg(feature = "schemars")]
#[cfg_attr(docsrs, doc(cfg(feature = "schemars")))]
pub use schema::schemars;

/// A chat client for the model a record names, with default [`ClientOptions`].
///
/// A factory does no network I/O: it resolves the record to a protocol and a request origin,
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

/// An endpoint client for a server, with default [`ClientOptions`].
///
/// A factory does no network I/O; see [`chat_model`]. The client is bound to the endpoint's request
/// origin (`base_url` for Ollama native, `openai_base_url` otherwise) and the `api_key` goes only there.
///
/// The client connects to whatever the record names; checking that a record comes from a source you
/// trust is the caller's job.
///
/// # Errors
///
/// [`ClientError::NoUsableEndpoint`] when the endpoint names nothing the client can talk to (an
/// OpenAI-compatible protocol with no `openai_base_url`, a URL with userinfo, a query or a fragment, an
/// unsupported scheme), and [`ClientError::KeyOverUnverifiedTls`] for a key with `accept_invalid_certs`.
pub fn endpoint_client(
    endpoint: &DiscoveredEndpoint,
    api_key: Option<ApiKey>,
) -> Result<EndpointClient, ClientError> {
    endpoint_client_with(endpoint, api_key, &ClientOptions::default())
}

/// [`endpoint_client`] with explicit [`ClientOptions`].
///
/// The client connects to whatever the record names; checking that a record comes from a source you
/// trust is the caller's job.
///
/// # Errors
///
/// The same as [`endpoint_client`].
pub fn endpoint_client_with(
    endpoint: &DiscoveredEndpoint,
    api_key: Option<ApiKey>,
    options: &ClientOptions,
) -> Result<EndpointClient, ClientError> {
    let target = dispatch::resolve_endpoint(endpoint, "", options.protocol)?;
    let transport = connect(&target, api_key.as_ref(), options)?;
    Ok(EndpointClient::new(
        endpoint, target, transport, api_key, options,
    ))
}

/// Builds the transport bound to the target's request origin.
fn connect(
    target: &dispatch::Target,
    key: Option<&ApiKey>,
    options: &ClientOptions,
) -> Result<transport::Transport, ClientError> {
    let origin = target.origin.ascii_serialization();
    transport::Transport::new(target.origin.clone(), key, options).map_err(|error| match error {
        transport::TransportError::KeyOverUnverifiedTls => {
            ClientError::key_over_unverified_tls(&origin)
        }
        other => ClientError::backend(&origin, &other.to_string(), error::Scrubber::none()),
    })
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
    let transport = connect(&target, key, options)?;
    let mut info = ModelInfo::new(target.model.clone());
    info.provider.clone_from(&target.provider);
    info.origin = ParsedUrl::parse(&origin).ok();
    info.protocol = Some(target.protocol);
    let backend = backend::RigBackend::new(target, transport, key.cloned(), options.backend_logs);
    Ok((Arc::new(backend), info))
}

#[cfg(test)]
mod confinement {
    //! D18: rig and schemars stay behind their modules, so a rig release cannot leak into the public API.

    use std::fs;
    use std::path::{Path, PathBuf};

    fn sources(dir: &Path, out: &mut Vec<PathBuf>) {
        for entry in fs::read_dir(dir).expect("read dir") {
            let path = entry.expect("entry").path();
            if path.is_dir() {
                sources(&path, out);
            } else if path.extension().is_some_and(|e| e == "rs") {
                out.push(path);
            }
        }
    }

    /// The rules a code line breaks, given the file it is in (a path under `src/`, with `/`).
    fn broken_by(file: &str, line: &str) -> Vec<&'static str> {
        let in_rig = file.starts_with("backend/rig/");
        let rig =
            line.contains("rig_core") || line.contains("rig_http") || line.contains("use rig_");
        [
            (rig && !in_rig, "rig outside backend/rig/"),
            (line.contains("rig_reqwest"), "rig_reqwest"),
            (
                in_rig && line.contains("from_env"),
                "from_env inside backend/rig/",
            ),
            (
                line.contains("schemars::") && file != "schema.rs",
                "schemars:: outside schema.rs",
            ),
        ]
        .into_iter()
        .filter_map(|(hit, what)| hit.then_some(what))
        .collect()
    }

    #[test]
    fn rig_and_schemars_stay_behind_their_modules() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut files = Vec::new();
        sources(&root, &mut files);
        assert!(files.len() > 10, "the scan found {} files", files.len());
        let mut violations = Vec::new();
        for file in &files {
            let rel = file
                .strip_prefix(&root)
                .expect("under src")
                .to_string_lossy()
                .replace('\\', "/");
            let text = fs::read_to_string(file).expect("read");
            // This test names what it forbids; it is the end of lib.rs, and only there is it not scanned.
            let own = rel == "lib.rs";
            let lines = text
                .lines()
                .take_while(|l| !(own && l.starts_with("mod confinement")))
                .filter(|l| !l.trim_start().starts_with("//"));
            for line in lines {
                for what in broken_by(&rel, line) {
                    violations.push(format!("{rel}: {what}: {}", line.trim()));
                }
            }
        }
        assert!(
            violations.is_empty(),
            "D18 violations:\n{}",
            violations.join("\n")
        );
    }

    #[test]
    fn the_rules_catch_each_leak() {
        let rig = "use rig_core::completion::Message;";
        assert_eq!(broken_by("chat.rs", rig), ["rig outside backend/rig/"]);
        assert!(broken_by("backend/rig/convert.rs", rig).is_empty());
        assert_eq!(
            broken_by("lib.rs", "use rig_new::x;"),
            ["rig outside backend/rig/"]
        );
        assert_eq!(
            broken_by("lib.rs", "use rig_http::x;"),
            ["rig outside backend/rig/"]
        );
        assert_eq!(
            broken_by("backend/rig/http.rs", "use rig_reqwest::x;"),
            ["rig_reqwest"]
        );
        assert_eq!(
            broken_by("backend/rig/openai.rs", "Client::from_env()"),
            ["from_env inside backend/rig/"]
        );
        assert!(broken_by("key.rs", "ApiKey::from_env(v)").is_empty());
        assert_eq!(
            broken_by("backend/rig/convert.rs", "schemars::schema_for!(T)"),
            ["schemars:: outside schema.rs"]
        );
        assert!(broken_by("schema.rs", "schemars::schema_for!(T)").is_empty());
    }
}
