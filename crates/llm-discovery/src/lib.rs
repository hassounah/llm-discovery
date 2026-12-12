#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

#[cfg(feature = "blocking")]
#[cfg_attr(docsrs, doc(cfg(feature = "blocking")))]
pub mod blocking;
mod cancel;
mod capability;
mod collect;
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
// The helpers are shared with the integration tests, so a unit-test build does not use every one.
#[cfg(test)]
#[allow(dead_code)]
mod test_support;

pub use cancel::CancelToken;
pub use capability::{Capabilities, CapabilitiesParseError, Capability};
pub use credentials::{
    Credential, CredentialError, CredentialKind, CredentialTier, Credentials, HostMatcher,
    credential_env_var,
};
pub use error::{NoHostsReason, ProbeError, ScanError, TargetParseError, UnreachableKind};
pub use event::{
    AliveMethod, CredentialOutcome, Permits, Progress, ScanEvent, ScanFailure, ScanSummary,
    ScanWarning, StageStats,
};
pub use model::{
    AuthStatus, Confidence, DiscoveredEndpoint, DiscoveredModel, EndpointUrlError, Identification,
    LoadState, ModelCard, ModelFeature, Source, TlsStatus,
};
pub use options::{
    ConnectTimeout, HostOrder, Limits, OptionsError, ScanOptions, ScanOptionsBuilder,
};
pub use outcome::{OpenPort, ProbeReport, ScanOutcome};
pub use provider::{
    PortPlan, ProviderDef, ProviderDefError, ProviderId, ProviderIdError, Providers, ProvidersError,
};
#[cfg(feature = "unstable-provider-dsl")]
pub use provider::{ProviderDefBuilder, dsl};
pub use sanitize::{sanitize_display, sanitize_multiline};
pub use scanner::{
    ModelAccumulator, ScanStream, Scanner, probe, probe_with, scan, scan_stream, scan_stream_with,
    scan_with,
};
pub use target::{Hint, HostRef, Target, Targets, TargetsPreview};

/// Troubleshooting: why a scan found nothing, with one section per error code.
#[cfg(doc)]
// The page quotes TUI strings such as `<ID>` and `<NAME>` as placeholders, not as HTML.
#[allow(rustdoc::invalid_html_tags)]
#[doc = include_str!("../docs/troubleshooting.md")]
pub mod troubleshooting {}

/// The built-in providers, their default ports and their public fingerprints.
#[cfg(doc)]
#[doc = include_str!("../docs/providers.md")]
pub mod providers {}
