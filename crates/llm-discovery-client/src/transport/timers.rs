//! Body reading with the D23 timers and the D27 limits.
//!
//! The first-byte timer runs from the moment the request is sent until the first body chunk, so a
//! server that sends headers and then withholds the body is a `FirstByte` stall. After the first chunk
//! an idle timer restarts on every chunk. The optional total deadline is reqwest's per-request timeout.

use std::pin::Pin;
use std::time::Duration;

use bytes::{Bytes, BytesMut};
use futures_core::Stream;
use futures_util::stream;
use tokio::time::{Instant, timeout, timeout_at};

use super::TransportError;

/// Bytes allowed since the last `\n` on a stream (bounds an SSE event or an NDJSON line).
pub(crate) const MAX_LINE_BYTES: usize = 4 * 1024 * 1024;
/// The most of a non-2xx body that is read; the rest is dropped without an error.
pub(crate) const ERROR_BODY_BYTES: usize = 64 * 1024;

/// Which timer expired.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Phase {
    /// No body byte arrived in time.
    FirstByte,
    /// The body stopped part-way.
    BetweenChunks,
}

/// The time limits of one call.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Timers {
    /// The first-byte limit.
    pub(crate) first_byte: Option<Duration>,
    /// The gap allowed between chunks after the first.
    pub(crate) idle: Option<Duration>,
    /// The total deadline, for error reports (reqwest enforces it).
    pub(crate) request: Option<Duration>,
    /// When the first-byte limit ends, counted from the send.
    pub(crate) first_byte_deadline: Option<Instant>,
}

impl Timers {
    /// Timers for a call that starts at `started`.
    pub(crate) fn start(
        started: Instant,
        first_byte: Option<Duration>,
        idle: Option<Duration>,
        request: Option<Duration>,
    ) -> Self {
        Self {
            first_byte,
            idle,
            request,
            first_byte_deadline: first_byte.map(|d| started + d),
        }
    }
}

/// Maps a reqwest body error.
pub(super) fn body_error(e: reqwest::Error, request: Option<Duration>) -> TransportError {
    if e.is_timeout() {
        return TransportError::Timeout {
            after: request.unwrap_or_default(),
        };
    }
    // Any other failure while the body is read (reqwest reports a reset or an early close as a body or
    // decode error; the client asks for no content encoding) is a truncated reply.
    TransportError::BodyReset
}

/// Reads a response body chunk by chunk under the timers.
pub(crate) struct BodyReader {
    response: reqwest::Response,
    timers: Timers,
    seen_first: bool,
}

impl BodyReader {
    pub(super) fn new(response: reqwest::Response, timers: Timers) -> Self {
        Self {
            response,
            timers,
            seen_first: false,
        }
    }

    /// The declared body length, when the server gave one.
    pub(crate) fn content_length(&self) -> Option<u64> {
        self.response.content_length()
    }

    /// The next chunk, `None` at the end of the body.
    pub(crate) async fn next(&mut self) -> Result<Option<Bytes>, TransportError> {
        let request = self.timers.request;
        let chunk = self.response.chunk();
        let outcome = if self.seen_first {
            match self.timers.idle {
                Some(after) => {
                    timeout(after, chunk)
                        .await
                        .map_err(|_| TransportError::Stalled {
                            phase: Phase::BetweenChunks,
                            after,
                        })?
                }
                None => chunk.await,
            }
        } else {
            match (self.timers.first_byte_deadline, self.timers.first_byte) {
                (Some(deadline), Some(after)) => {
                    timeout_at(deadline, chunk)
                        .await
                        .map_err(|_| TransportError::Stalled {
                            phase: Phase::FirstByte,
                            after,
                        })?
                }
                _ => chunk.await,
            }
        };
        let chunk = outcome.map_err(|e| body_error(e, request))?;
        if chunk.is_some() {
            self.seen_first = true;
        }
        Ok(chunk)
    }
}

/// A unary response body, read whole under the timers and a size limit.
pub(crate) struct Body {
    reader: BodyReader,
    limit: usize,
    /// A non-2xx body: read at most `limit` bytes and drop the rest without an error.
    truncate: bool,
}

impl Body {
    pub(super) fn new(reader: BodyReader, limit: usize, truncate: bool) -> Self {
        Self {
            reader,
            limit,
            truncate,
        }
    }

    /// Like [`bytes`](Self::bytes), with the limit lowered to `cap` when `cap` is smaller. A truncated
    /// (non-2xx) body keeps its own limit.
    ///
    /// # Errors
    ///
    /// As [`bytes`](Self::bytes).
    pub(crate) async fn bytes_capped(mut self, cap: usize) -> Result<Bytes, TransportError> {
        if !self.truncate {
            self.limit = self.limit.min(cap);
        }
        self.bytes().await
    }

    /// Reads the whole body.
    ///
    /// # Errors
    ///
    /// `Stalled` when a timer expires, `TooLarge` when a 2xx body is over the limit, `Timeout` for the
    /// total deadline and `Request` for any other read failure.
    pub(crate) async fn bytes(mut self) -> Result<Bytes, TransportError> {
        let limit = self.limit;
        let too_large = || TransportError::TooLarge {
            limit,
            what: "response body",
        };
        if !self.truncate
            && self
                .reader
                .content_length()
                .is_some_and(|n| usize::try_from(n).map_or(true, |n| n > self.limit))
        {
            return Err(too_large());
        }
        let mut buf = BytesMut::new();
        while let Some(chunk) = self.reader.next().await? {
            if self.truncate {
                let room = self.limit - buf.len();
                buf.extend_from_slice(chunk.get(..room.min(chunk.len())).unwrap_or_default());
                if buf.len() >= self.limit {
                    break;
                }
            } else {
                if buf.len() + chunk.len() > self.limit {
                    return Err(too_large());
                }
                buf.extend_from_slice(&chunk);
            }
        }
        Ok(buf.freeze())
    }
}

/// The chunks of a streamed body.
pub(crate) type BodyStream = Pin<Box<dyn Stream<Item = Result<Bytes, TransportError>> + Send>>;

struct StreamState {
    reader: BodyReader,
    total: usize,
    since_newline: usize,
    max_total: usize,
    /// A non-2xx body: stop quietly after `max_total` bytes.
    truncate: bool,
    done: bool,
}

/// A streamed body under the timers, the total limit and the line limit.
pub(super) fn body_stream(reader: BodyReader, max_total: usize, truncate: bool) -> BodyStream {
    let state = StreamState {
        reader,
        total: 0,
        since_newline: 0,
        max_total,
        truncate,
        done: false,
    };
    Box::pin(stream::unfold(state, |mut s| async move {
        if s.done {
            return None;
        }
        match s.reader.next().await {
            Ok(None) => None,
            Err(e) => {
                s.done = true;
                Some((Err(e), s))
            }
            Ok(Some(mut chunk)) => {
                let room = s.max_total - s.total;
                if chunk.len() > room {
                    if !s.truncate {
                        s.done = true;
                        return Some((
                            Err(TransportError::TooLarge {
                                limit: s.max_total,
                                what: "stream",
                            }),
                            s,
                        ));
                    }
                    chunk.truncate(room);
                    s.done = true;
                }
                s.total += chunk.len();
                if s.truncate {
                    s.done |= s.total >= s.max_total;
                } else {
                    s.since_newline = match chunk.iter().rposition(|b| *b == b'\n') {
                        Some(at) => chunk.len() - at - 1,
                        None => s.since_newline + chunk.len(),
                    };
                    if s.since_newline > MAX_LINE_BYTES {
                        s.done = true;
                        return Some((
                            Err(TransportError::TooLarge {
                                limit: MAX_LINE_BYTES,
                                what: "line or event",
                            }),
                            s,
                        ));
                    }
                }
                Some((Ok(chunk), s))
            }
        }
    }))
}

impl std::fmt::Debug for Body {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Body")
            .field("limit", &self.limit)
            .field("truncate", &self.truncate)
            .finish_non_exhaustive()
    }
}
