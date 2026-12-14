#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

pub use llm_discovery::CancelToken;
pub use llm_discovery_client::mock;
pub use llm_discovery_client::{
    ChatModel, ChatModelExt, ChatStream, DiscoveredEndpoint, DiscoveredModel, EndpointUrlError,
    ProviderId, Url,
};

/// Troubleshooting: the errors and stops the agent returns and what to do about each.
pub mod troubleshooting {
    #![doc = include_str!("../docs/errors.md")]
}

/// The on-disk session format (format v1) that the file store reads and writes.
pub mod session_format {
    #![doc = include_str!("../docs/session-format.md")]
}
