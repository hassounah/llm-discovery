//! Public-path check (UM4): every path the facade promises resolves through `llm_discovery_agent::`.
//! Each later step adds its lines inside the right feature block.

#![allow(unused_imports)]

use llm_discovery_agent::mock::MockChatModel;
use llm_discovery_agent::{
    CancelToken, ChatModel, ChatModelExt, ChatStream, DiscoveredEndpoint, DiscoveredModel,
    EndpointUrlError, ProviderId, Url, session_format, troubleshooting,
};

#[test]
fn default_paths_resolve() {
    let _ = ProviderId::OLLAMA;
    let _: Option<MockChatModel> = None;
    let _: Option<CancelToken> = None;
    let _: Option<Url> = None;
    let _: Option<DiscoveredEndpoint> = None;
    let _: Option<DiscoveredModel> = None;
    let _: Option<EndpointUrlError> = None;
    let _: Option<&dyn ChatModel> = None;
    let _: Option<ChatStream> = None;
}

#[cfg(feature = "blocking")]
mod blocking_paths {}

#[cfg(feature = "schemars")]
mod schemars_paths {}

#[cfg(feature = "file-store")]
mod file_store_paths {}
