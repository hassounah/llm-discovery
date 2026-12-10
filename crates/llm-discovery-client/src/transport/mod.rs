//! The client's HTTP transport: one reqwest client bound to one request origin.
//!
//! - **D24:** every request's origin is compared with the bound origin before any I/O. A request to
//!   another origin is refused before a header is inserted, so the API key can only go to the origin the
//!   client was built for. Only then is exactly one sensitive `Authorization` header added.
//! - **D26:** no proxies (`no_proxy()`), no redirects (a 3xx is [`TransportError::Redirect`] and never
//!   carries `Location`), HTTP/1.1 only, and no global `read_timeout` (timers come in step 2.2-ii).
//! - **D31:** logs at `debug` only: operation, origin, path without the query, status and latency.
//!
//! This mirrors the core's client (`llm-discovery`, `http/client.rs`) on purpose; the TLS side is
//! duplicated in step 2.2-ii with cross-reference comments (K11).
// First used by `backend::rig::http` in step 2.2b.
#![allow(dead_code)]

use std::error::Error as StdError;
use std::sync::Arc;
use std::time::Instant;

use bytes::Bytes;
use http::header::AUTHORIZATION;
use http::{HeaderValue, Request};
use reqwest::redirect::Policy;
use rustls::ClientConfig;
use rustls::crypto::{CryptoProvider, ring};
use rustls_platform_verifier::Verifier;
use url::{Origin, Url};

use crate::key::ApiKey;
use crate::options::ClientOptions;

/// The text of the refusal for a request to another origin (D24).
const OTHER_ORIGIN: &str = "request to another origin refused";

/// A transport failure. Private to the crate: it travels through rig's boxed HTTP error and is
/// recovered by a downcast in `backend::rig::convert::map_error` (F3).
#[derive(Debug, thiserror::Error)]
pub(crate) enum TransportError {
    /// The request itself is refused before any I/O.
    #[error("invalid request: {reason}")]
    InvalidRequest {
        /// Why.
        reason: String,
    },
    /// The transport could not be set up.
    #[error("could not set up the transport: {reason}")]
    Setup {
        /// Why.
        reason: String,
    },
    /// The TCP connection could not be made. The text never contains the URL.
    #[error("could not connect: {reason}")]
    Connect {
        /// Why, without the URL.
        reason: String,
    },
    /// The server answered with a 3xx. The `Location` is never kept.
    #[error("the server answered with a redirect (HTTP {status})")]
    Redirect {
        /// The status code.
        status: u16,
    },
    /// Any other failure to send the request or get the response headers. The text never contains
    /// the URL.
    #[error("request failed: {reason}")]
    Request {
        /// Why, without the URL.
        reason: String,
    },
}

/// One reqwest client bound to one origin, with an optional API key.
///
/// Cloning shares the client and the key (reference counts).
#[derive(Clone)]
pub(crate) struct Transport {
    inner: Arc<Inner>,
}

struct Inner {
    client: reqwest::Client,
    origin: Origin,
    /// `scheme://host:port`, for logs.
    origin_text: String,
    /// The sensitive `Authorization: Bearer ...` value.
    key: Option<HeaderValue>,
}

impl Transport {
    /// Builds a transport bound to `origin`.
    ///
    /// # Errors
    ///
    /// [`TransportError::Setup`] for an opaque origin or a client that cannot be built.
    pub(crate) fn new(
        origin: Origin,
        key: Option<&ApiKey>,
        options: &ClientOptions,
    ) -> Result<Self, TransportError> {
        if !origin.is_tuple() {
            return Err(TransportError::Setup {
                reason: "the origin is not a scheme, host and port".to_owned(),
            });
        }
        let tls = tls_config().map_err(|e| TransportError::Setup {
            reason: format!("TLS configuration: {e}"),
        })?;
        let client = reqwest::Client::builder()
            .no_proxy()
            .redirect(Policy::none())
            .http1_only()
            .tcp_nodelay(true)
            .connect_timeout(options.connect_timeout)
            .user_agent(options.user_agent.as_str())
            .tls_backend_preconfigured(tls)
            .build()
            .map_err(|e| TransportError::Setup {
                reason: describe(e),
            })?;
        Ok(Self {
            inner: Arc::new(Inner {
                client,
                origin_text: origin.ascii_serialization(),
                origin,
                key: key.map(ApiKey::header_value),
            }),
        })
    }

    /// The origin this transport is bound to.
    pub(crate) fn origin(&self) -> &Origin {
        &self.inner.origin
    }

    /// Sends a request and returns the response once its headers arrive. The body is not read.
    ///
    /// # Errors
    ///
    /// [`TransportError::InvalidRequest`] before any I/O when the request is for another origin, and
    /// the other variants for failures after it.
    pub(crate) async fn send(
        &self,
        req: Request<Bytes>,
    ) -> Result<reqwest::Response, TransportError> {
        self.execute("send", req).await
    }

    /// Like [`send`](Self::send), for a response whose body is read as a stream.
    ///
    /// # Errors
    ///
    /// As [`send`](Self::send).
    pub(crate) async fn send_streaming(
        &self,
        req: Request<Bytes>,
    ) -> Result<reqwest::Response, TransportError> {
        self.execute("send_streaming", req).await
    }

    async fn execute(
        &self,
        operation: &'static str,
        req: Request<Bytes>,
    ) -> Result<reqwest::Response, TransportError> {
        let path = req.uri().path().to_owned();
        let request = self.prepare(req)?;
        let started = Instant::now();
        let outcome = self.inner.client.execute(request).await;
        let latency_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        match outcome {
            Ok(response) => {
                let status = response.status();
                tracing::debug!(
                    operation,
                    origin = %self.inner.origin_text,
                    path = %path,
                    status = status.as_u16(),
                    latency_ms,
                    "llm-discovery-client request finished"
                );
                if status.is_redirection() {
                    return Err(TransportError::Redirect {
                        status: status.as_u16(),
                    });
                }
                Ok(response)
            }
            Err(e) => {
                let connect = e.is_connect();
                tracing::debug!(
                    operation,
                    origin = %self.inner.origin_text,
                    path = %path,
                    latency_ms,
                    connect,
                    "llm-discovery-client request failed"
                );
                let reason = describe(e);
                Err(if connect {
                    TransportError::Connect { reason }
                } else {
                    TransportError::Request { reason }
                })
            }
        }
    }

    /// The origin gate and the key header, with no I/O.
    ///
    /// The gate runs first: a refused request is returned as an error before any header is touched.
    /// Then every caller-supplied `Authorization` header is removed and, with a key, exactly one
    /// sensitive one is added.
    pub(crate) fn prepare(
        &self,
        mut req: Request<Bytes>,
    ) -> Result<reqwest::Request, TransportError> {
        let target = Url::parse(&req.uri().to_string()).map_err(|_| refused())?;
        if target.origin() != self.inner.origin {
            return Err(refused());
        }
        req.headers_mut().remove(AUTHORIZATION);
        if let Some(key) = &self.inner.key {
            req.headers_mut().insert(AUTHORIZATION, key.clone());
        }
        reqwest::Request::try_from(req).map_err(|e| TransportError::InvalidRequest {
            reason: describe(e),
        })
    }
}

fn refused() -> TransportError {
    TransportError::InvalidRequest {
        reason: OTHER_ORIGIN.to_owned(),
    }
}

/// A reqwest error as text, without the URL (S-L2): the error with its URL removed, then each source
/// in its chain.
fn describe(e: reqwest::Error) -> String {
    let e = e.without_url();
    let mut text = e.to_string();
    let mut source = e.source();
    while let Some(s) = source {
        text.push_str(": ");
        text.push_str(&s.to_string());
        source = s.source();
    }
    text
}

/// The ring provider, passed explicitly. Mirrors `llm-discovery`'s `http/tls.rs` (K11); the trust modes
/// arrive in step 2.2-ii.
#[allow(deprecated)] // `ring::default_provider`: ring only, no aws-lc (Gate 0).
fn provider() -> Arc<CryptoProvider> {
    Arc::new(ring::default_provider())
}

/// The platform verifier with ring and HTTP/1.1 only.
fn tls_config() -> Result<ClientConfig, rustls::Error> {
    let provider = provider();
    let mut config = ClientConfig::builder_with_provider(Arc::clone(&provider))
        .with_safe_default_protocol_versions()?
        .dangerous()
        .with_custom_certificate_verifier(Arc::new(Verifier::new(provider)?))
        .with_no_client_auth();
    config.alpn_protocols = vec![b"http/1.1".to_vec()];
    Ok(config)
}

#[cfg(test)]
mod tests;
