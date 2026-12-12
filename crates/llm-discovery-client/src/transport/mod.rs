//! The client's HTTP transport: one reqwest client bound to one request origin.
//!
//! - **D24:** every request's origin is compared with the bound origin before any I/O. A request to
//!   another origin is refused before a header is inserted, so the API key can only go to the origin the
//!   client was built for. Only then is exactly one sensitive `Authorization` header added.
//! - **D26:** no proxies (`no_proxy()`), no redirects (a 3xx is [`TransportError::Redirect`] and never
//!   carries `Location`), HTTP/1.1 only, and no global `read_timeout`.
//! - **D23, D27:** the first-byte and idle timers, the optional total deadline and the body limits live
//!   in [`timers`]; the response bodies are read through [`Body`] and [`BodyStream`].
//! - **D29, D30:** the TLS trust mode comes from the options ([`tls`]), and a key is never sent over
//!   unverified TLS unless the options say so.
//! - **D31:** logs at `debug` only: operation, origin, path without the query, status and latency.
//!
//! This mirrors the core's client (`llm-discovery`, `http/client.rs`) on purpose; the TLS side is
//! duplicated in [`tls`] with cross-reference comments (K11).

mod timers;
mod tls;

use std::error::Error as StdError;
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use http::header::AUTHORIZATION;
use http::{HeaderMap, HeaderValue, Request, StatusCode};
use llm_discovery::sanitize_display;
use reqwest::redirect::Policy;
use tokio::time::{Instant, timeout_at};
use url::{Origin, Url};

use crate::key::ApiKey;
use crate::options::ClientOptions;
pub(crate) use timers::{Body, BodyStream, Phase};
use timers::{BodyReader, ERROR_BODY_BYTES, Timers};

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
    /// An API key was given while certificate checks are off (D29).
    #[error("an API key would be sent without certificate verification")]
    KeyOverUnverifiedTls,
    /// The TCP connection could not be made. The text never contains the URL.
    #[error("could not connect: {reason}")]
    Connect {
        /// Why, without the URL.
        reason: String,
    },
    /// The TLS handshake failed. The text is sanitized and capped.
    #[error("TLS failed: {reason}")]
    Tls {
        /// Why.
        reason: String,
    },
    /// The server answered with a 3xx. The `Location` is never kept.
    #[error("the server answered with a redirect (HTTP {status})")]
    Redirect {
        /// The status code.
        status: u16,
    },
    /// The first-byte or idle timer expired.
    #[error("nothing received for {after:?} ({phase:?})")]
    Stalled {
        /// Which timer.
        phase: Phase,
        /// The limit that expired.
        after: Duration,
    },
    /// The total deadline (`request_timeout`) expired.
    #[error("the request took longer than {after:?}")]
    Timeout {
        /// The limit that expired.
        after: Duration,
    },
    /// A body limit was exceeded.
    #[error("the reply exceeded {limit} bytes ({what})")]
    TooLarge {
        /// The limit in bytes.
        limit: usize,
        /// Which limit.
        what: &'static str,
    },
    /// The connection broke while the reply body was being read (a reset or an early close).
    #[error("the connection closed while the reply was being read")]
    BodyReset,
    /// Any other failure to send the request or read the response. The text never contains the URL.
    #[error("request failed: {reason}")]
    Request {
        /// Why, without the URL.
        reason: String,
    },
}

/// A unary response: the headers, and the body to read.
#[derive(Debug)]
pub(crate) struct Reply {
    /// The status.
    pub(crate) status: StatusCode,
    /// The headers.
    pub(crate) headers: HeaderMap,
    /// The body, not yet read.
    pub(crate) body: Body,
}

/// A streamed response: the headers, and the chunks.
pub(crate) struct StreamReply {
    /// The status.
    pub(crate) status: StatusCode,
    /// The headers.
    pub(crate) headers: HeaderMap,
    /// The chunks, under the timers and limits.
    pub(crate) stream: BodyStream,
}

impl std::fmt::Debug for StreamReply {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StreamReply")
            .field("status", &self.status)
            .finish_non_exhaustive()
    }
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
    first_byte_timeout: Option<Duration>,
    stream_idle_timeout: Option<Duration>,
    request_timeout: Option<Duration>,
    max_response_bytes: usize,
    max_stream_bytes: usize,
}

impl Transport {
    /// Builds a transport bound to `origin`.
    ///
    /// # Errors
    ///
    /// [`TransportError::Setup`] for an opaque origin or a client that cannot be built, and
    /// [`TransportError::KeyOverUnverifiedTls`] for a key with `accept_invalid_certs` unless
    /// `send_key_over_unverified_tls` is set (D29).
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
        if key.is_some() && options.accept_invalid_certs && !options.send_key_over_unverified_tls {
            return Err(TransportError::KeyOverUnverifiedTls);
        }
        let tls = tls::build(&tls::TrustMode::of(options)).map_err(|e| TransportError::Setup {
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
                first_byte_timeout: options.first_byte_timeout,
                stream_idle_timeout: options.stream_idle_timeout,
                request_timeout: options.request_timeout,
                max_response_bytes: options.max_response_bytes,
                max_stream_bytes: options.max_stream_bytes,
            }),
        })
    }

    /// The origin this transport is bound to.
    pub(crate) fn origin(&self) -> &Origin {
        &self.inner.origin
    }

    /// Sends a request and returns the response once its headers arrive. The body is read through
    /// [`Reply::body`], under the timers and limits.
    ///
    /// # Errors
    ///
    /// [`TransportError::InvalidRequest`] before any I/O when the request is for another origin, and
    /// the other variants for failures after it.
    pub(crate) async fn send(&self, req: Request<Bytes>) -> Result<Reply, TransportError> {
        let (response, timers) = self.execute("send", req).await?;
        let status = response.status();
        let headers = response.headers().clone();
        let (limit, truncate) = if status.is_success() {
            (self.inner.max_response_bytes, false)
        } else {
            (ERROR_BODY_BYTES, true)
        };
        Ok(Reply {
            status,
            headers,
            body: Body::new(BodyReader::new(response, timers), limit, truncate),
        })
    }

    /// Like [`send`](Self::send), for a response whose body is read as a stream.
    ///
    /// # Errors
    ///
    /// As [`send`](Self::send).
    pub(crate) async fn send_streaming(
        &self,
        req: Request<Bytes>,
    ) -> Result<StreamReply, TransportError> {
        let (response, mut timers) = self.execute("send_streaming", req).await?;
        let status = response.status();
        let headers = response.headers().clone();
        // The idle timer is the stream's gap limit; the first byte keeps its own limit.
        timers.idle = self.inner.stream_idle_timeout;
        let (limit, truncate) = if status.is_success() {
            (self.inner.max_stream_bytes, false)
        } else {
            (ERROR_BODY_BYTES, true)
        };
        Ok(StreamReply {
            status,
            headers,
            stream: timers::body_stream(BodyReader::new(response, timers), limit, truncate),
        })
    }

    async fn execute(
        &self,
        operation: &'static str,
        req: Request<Bytes>,
    ) -> Result<(reqwest::Response, Timers), TransportError> {
        let path = req.uri().path().to_owned();
        let mut request = self.prepare(req)?;
        *request.timeout_mut() = self.inner.request_timeout;
        let started = Instant::now();
        let timers = Timers::start(
            started,
            self.inner.first_byte_timeout,
            // Unary bodies use the same idle gap as streams.
            self.inner.stream_idle_timeout,
            self.inner.request_timeout,
        );
        let sending = self.inner.client.execute(request);
        let outcome = match timers.first_byte_deadline {
            Some(deadline) => timeout_at(deadline, sending).await.ok(),
            None => Some(sending.await),
        };
        let latency_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        let Some(outcome) = outcome else {
            tracing::debug!(
                operation,
                origin = %self.inner.origin_text,
                path = %path,
                latency_ms,
                "llm-discovery-client request stalled before the first byte"
            );
            return Err(TransportError::Stalled {
                phase: Phase::FirstByte,
                after: self.inner.first_byte_timeout.unwrap_or_default(),
            });
        };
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
                Ok((response, timers))
            }
            Err(e) => {
                tracing::debug!(
                    operation,
                    origin = %self.inner.origin_text,
                    path = %path,
                    latency_ms,
                    connect = e.is_connect(),
                    "llm-discovery-client request failed"
                );
                Err(self.classify(e))
            }
        }
    }

    /// Sorts a failure to send into TLS, connect, total timeout or other.
    fn classify(&self, e: reqwest::Error) -> TransportError {
        if let Some(reason) = tls::tls_failure(&e) {
            return TransportError::Tls {
                reason: sanitize_display(&reason).into_owned(),
            };
        }
        if e.is_connect() {
            return TransportError::Connect {
                reason: describe(e),
            };
        }
        if e.is_timeout() {
            return TransportError::Timeout {
                after: self.inner.request_timeout.unwrap_or_default(),
            };
        }
        TransportError::Request {
            reason: describe(e),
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

#[cfg(test)]
mod tests;
