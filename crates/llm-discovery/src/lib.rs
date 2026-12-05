//! Discover self-hosted LLM providers on localhost or a network range and list their models.
//!
//! This crate is under early development; the scan logic is added step by step. The public type
//! shape declared here is frozen at plan step 1.0.

#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]
// The skeleton declares crate-private interfaces ahead of their users. Removed once the pipeline
// (plan steps 2.3 to 3.4) consumes them.
#![allow(dead_code)]

mod cancel;
mod capability;
mod credentials;
mod error;
mod event;
mod http;
mod model;
mod options;
mod outcome;
mod pipeline;
mod provider;
mod sanitize;
mod scanner;
mod target;
#[cfg(test)]
mod test_support;

pub use cancel::CancelToken;
pub use capability::{Capabilities, CapabilitiesParseError, Capability};
pub use credentials::{
    Credential, CredentialError, CredentialKind, CredentialTier, Credentials, HostMatcher,
};
pub use error::{NoHostsReason, ProbeError, ScanError, TargetParseError, UnreachableKind};
pub use event::{
    AliveMethod, CredentialOutcome, Permits, Progress, ScanEvent, ScanFailure, ScanSummary,
    ScanWarning, StageStats,
};
pub use futures_util::StreamExt;
pub use model::{
    AuthStatus, Confidence, DiscoveredEndpoint, DiscoveredModel, Identification, LoadState,
    ModelCard, ModelFeature, Source, TlsStatus,
};
pub use options::{
    ConnectTimeout, HostOrder, Limits, OptionsError, ScanOptions, ScanOptionsBuilder,
};
pub use outcome::{OpenPort, ProbeReport, ScanOutcome};
pub use provider::{
    PortPlan, ProviderDef, ProviderDefError, ProviderId, ProviderIdError, Providers, ProvidersError,
};
pub use sanitize::sanitize_display;
pub use scanner::{
    ModelAccumulator, ScanStream, Scanner, probe, probe_with, scan, scan_stream, scan_stream_with,
    scan_with,
};
pub use target::{Hint, HostRef, Target, Targets, TargetsPreview};
