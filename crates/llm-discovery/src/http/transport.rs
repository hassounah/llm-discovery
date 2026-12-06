//! The option-neutral transport contract (TRD 3.6.7).
//!
//! Whether the real transport is built on reqwest (option A) or a hand-written hyper connector
//! (option B) is decided at Gate 0; this contract does not change either way.

use std::future::Future;
use std::net::IpAddr;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use crate::credentials::Credential;
use crate::model::TlsStatus;
use crate::pipeline::limits::MemPermit;

/// The URL scheme of an origin.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Scheme {
    /// Plain HTTP.
    Http,
    /// HTTP over TLS.
    Https,
}

/// Where a request goes: scheme, host and port, plus the addresses it may connect to.
///
/// Pinning is fail-closed: a hostname origin connects only to `pin`, and nothing is ever resolved at
/// request time.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Origin {
    pub(crate) scheme: Scheme,
    /// The hostname or IP literal, used for SNI and certificate verification.
    pub(crate) host: String,
    pub(crate) port: u16,
    /// The scanned, in-scope addresses this origin may connect to. The real transport keeps one
    /// client and pool per (name, pin set), so several endpoints may share a name with different
    /// sets (for example `[ip]` each) without ever sharing a connection.
    pub(crate) pin: Vec<IpAddr>,
}

/// The HTTP method of a request. Only GET and, for enrichment, POST with a JSON body exist.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Method {
    Get,
    PostJson,
}

/// A request to one path of an origin. Absolute URLs and arbitrary headers cannot be expressed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RequestSpec {
    pub(crate) method: Method,
    /// An origin-relative path starting with a single `/`.
    pub(crate) path: String,
    /// The JSON body, for `PostJson` only.
    pub(crate) body: Option<Vec<u8>>,
}

/// Which byte cap applies to a response body.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BodyClass {
    /// Identify bodies other than model lists.
    Fingerprint,
    /// Model-list bodies.
    List,
    /// Enrich bodies.
    Enrich,
}

/// A response body, parsed once and shared.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum ParsedBody {
    Empty,
    Text(String),
    Json(serde_json::Value),
}

/// A completed response: status, selected headers and the parsed body.
#[derive(Debug, Clone)]
pub(crate) struct Fetched {
    pub(crate) status: u16,
    /// Lower-cased names of the headers the library cares about, with their values.
    pub(crate) headers: Vec<(String, String)>,
    pub(crate) body: Arc<ParsedBody>,
    /// The memory-budget charge for `body`, released when the last clone of this response drops,
    /// so the budget bounds the bodies that are alive. `None` without a budget, and for canned
    /// responses in tests.
    pub(crate) charge: Option<Arc<MemPermit>>,
    /// The TLS state of the connection that produced this response: `None` for plain HTTP,
    /// `Verified`, or `Unverified` under `accept_invalid_certs`. Failures are `FetchError::Tls`.
    pub(crate) tls: TlsStatus,
}

/// How a connection attempt failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ConnectKind {
    Refused,
    Unreachable,
    TimedOut,
    Other,
}

/// Why TLS failed. The `Other` text is server-influenced, so it is sanitized and capped at 256 bytes
/// before it is stored.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum TlsFailure {
    UnknownIssuer,
    NameMismatch,
    Expired,
    Other(String),
}

/// Why a fetch failed.
#[derive(Debug, thiserror::Error)]
pub(crate) enum FetchError {
    #[error("connect failed: {0:?}")]
    Connect(ConnectKind),
    #[error("TLS failed: {0:?}")]
    Tls(TlsFailure),
    /// A parse error, or EOF or reset before the headers.
    #[error("protocol error")]
    Protocol,
    #[error("timed out")]
    Timeout,
    #[error("response body exceeded its limit")]
    BodyTooLarge,
    /// The scan's memory budget has no room for the body right now. Resource pressure, not a
    /// fault of the server: nothing waits for room, so tasks holding bodies cannot deadlock.
    #[error("the scan's memory budget is exhausted")]
    BudgetExhausted,
    /// Out of file descriptors. Triggers backoff and a retry that does not count against budgets.
    #[error("out of file descriptors")]
    Emfile,
    /// A redirect that policy refuses to follow.
    #[error("redirect refused")]
    Redirect,
    #[error("transport error: {0}")]
    Other(#[source] Box<dyn std::error::Error + Send + Sync>),
}

/// The future returned by [`Transport::fetch`].
pub(crate) type FetchFuture<'a> =
    Pin<Box<dyn Future<Output = Result<Fetched, FetchError>> + Send + 'a>>;

/// The transport contract. The real transport and `FakeTransport` both implement it.
pub(crate) trait Transport: Send + Sync {
    /// Fetches one request from one origin.
    ///
    /// `auth` is attached only when the caller has decided the origin is entitled to it (after a
    /// 401 or 403 challenge). Authenticated requests never follow redirects.
    fn fetch<'a>(
        &'a self,
        origin: &'a Origin,
        req: &'a RequestSpec,
        class: BodyClass,
        auth: Option<&'a Credential>,
        timeout: Duration,
    ) -> FetchFuture<'a>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use static_assertions::assert_impl_all;

    assert_impl_all!(Origin: Send, Sync);
    assert_impl_all!(RequestSpec: Send, Sync);
    assert_impl_all!(Fetched: Send, Sync);
    assert_impl_all!(FetchError: Send, Sync);

    #[test]
    fn fetch_error_messages_are_stable() {
        assert_eq!(FetchError::Timeout.to_string(), "timed out");
        assert_eq!(FetchError::Emfile.to_string(), "out of file descriptors");
        assert_eq!(
            FetchError::Connect(ConnectKind::Refused).to_string(),
            "connect failed: Refused"
        );
        let other = FetchError::Other("boom".into());
        assert_eq!(other.to_string(), "transport error: boom");
    }

    #[test]
    fn origin_is_comparable() {
        let a = Origin {
            scheme: Scheme::Http,
            host: "gpu1".into(),
            port: 8000,
            pin: vec!["10.0.0.5".parse().unwrap()],
        };
        assert_eq!(a.clone(), a);
    }
}
