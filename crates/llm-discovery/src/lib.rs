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
// The eligibility resolver is consumed by the credential flow (plan step 2.5).
#[allow(dead_code)]
mod credentials;
mod error;
mod event;
// The transport contract and stage interfaces are declared ahead of their users. Each allow is
// removed once the pipeline (plan steps 2.1 to 3.4) consumes the module.
#[allow(dead_code)]
mod http;
mod model;
mod options;
mod outcome;
#[allow(dead_code)]
mod pipeline;
// The evaluator, DSL accessors and registry internals are consumed by identification (plan steps
// 2.2 and 2.3); the allow is removed then.
#[allow(dead_code)]
mod provider;
// The id and warning sanitizers are consumed by the identify and enrich stages (plan step 2.3).
#[allow(dead_code)]
mod sanitize;
mod scanner;
// Expansion, scope, resolution and preparation are consumed by the driver (plan step 3.3a).
#[allow(dead_code)]
mod target;
#[cfg(test)]
#[allow(dead_code)]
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
#[cfg(feature = "unstable-provider-dsl")]
pub use provider::{ProviderDefBuilder, dsl};
pub use sanitize::sanitize_display;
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
