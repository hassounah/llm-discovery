//! Compile-time checks of the public API shape (plan step 1.0).
//!
//! - Every public type is `Send + Sync + 'static`.
//! - Secrets are not `Serialize`.
//! - Result types have no `Default`.

use serde::Serialize;
use static_assertions::{assert_impl_all, assert_not_impl_any};

use llm_discovery::{
    AliveMethod, AuthStatus, CancelToken, Capabilities, CapabilitiesParseError, Capability,
    Confidence, ConnectTimeout, Credential, CredentialError, CredentialKind, CredentialOutcome,
    CredentialTier, Credentials, DiscoveredEndpoint, DiscoveredModel, Hint, HostMatcher, HostOrder,
    HostRef, Identification, Limits, LoadState, ModelAccumulator, ModelCard, ModelFeature,
    NoHostsReason, OpenPort, OptionsError, Permits, PortPlan, ProbeError, ProbeReport, Progress,
    ProviderDef, ProviderDefError, ProviderId, ProviderIdError, Providers, ProvidersError,
    ScanError, ScanEvent, ScanFailure, ScanOptions, ScanOptionsBuilder, ScanOutcome, ScanStream,
    ScanSummary, ScanWarning, Scanner, Source, StageStats, Target, TargetParseError, Targets,
    TargetsPreview, TlsStatus, UnreachableKind,
};

/// Asserts `Send + Sync + 'static` for each listed type.
macro_rules! send_sync_static {
    ($($t:ty),+ $(,)?) => {
        $(assert_impl_all!($t: Send, Sync);)+
        const _: fn() = || {
            fn is_static<T: 'static>() {}
            $(is_static::<$t>();)+
        };
    };
}

send_sync_static!(
    AliveMethod,
    AuthStatus,
    CancelToken,
    Capabilities,
    CapabilitiesParseError,
    Capability,
    Confidence,
    ConnectTimeout,
    Credential,
    CredentialError,
    CredentialKind,
    CredentialOutcome,
    CredentialTier,
    Credentials,
    DiscoveredEndpoint,
    DiscoveredModel,
    Hint,
    HostMatcher,
    HostOrder,
    HostRef,
    Identification,
    Limits,
    LoadState,
    ModelAccumulator,
    ModelCard,
    ModelFeature,
    NoHostsReason,
    OpenPort,
    OptionsError,
    Permits,
    PortPlan,
    ProbeError,
    ProbeReport,
    Progress,
    ProviderDef,
    ProviderDefError,
    ProviderId,
    ProviderIdError,
    Providers,
    ProvidersError,
    ScanError,
    ScanEvent,
    ScanFailure,
    ScanOptions,
    ScanOptionsBuilder,
    ScanOutcome,
    ScanStream,
    ScanSummary,
    ScanWarning,
    Scanner,
    Source,
    StageStats,
    Target,
    TargetParseError,
    Targets,
    TargetsPreview,
    TlsStatus,
    UnreachableKind,
);

// Secrets are never serializable.
assert_not_impl_any!(Credential: Serialize);
assert_not_impl_any!(Credentials: Serialize);

// Result types have no `Default` (OI-3): a missing required field is a deserialization error, never
// a silently trusting default.
assert_not_impl_any!(
    DiscoveredEndpoint: Default
);
assert_not_impl_any!(DiscoveredModel: Default);
assert_not_impl_any!(ModelCard: Default);
assert_not_impl_any!(Identification: Default);
assert_not_impl_any!(ScanOutcome: Default);
assert_not_impl_any!(ProbeReport: Default);
assert_not_impl_any!(ScanSummary: Default);
assert_not_impl_any!(StageStats: Default);
assert_not_impl_any!(OpenPort: Default);
assert_not_impl_any!(Progress: Default);
assert_not_impl_any!(HostRef: Default);
assert_not_impl_any!(TargetsPreview: Default);

// Result and event types do serialize.
assert_impl_all!(DiscoveredModel: Serialize);
assert_impl_all!(ScanEvent: Serialize);
assert_impl_all!(ScanOutcome: Serialize);

#[test]
fn compile_time_assertions_hold() {
    // The assertions above are checked at compile time; this test exists so the file is reported.
}

#[test]
fn stream_ext_is_reexported() {
    fn needs_stream_ext<S: llm_discovery::StreamExt>() {}
    needs_stream_ext::<ScanStream>();
}
