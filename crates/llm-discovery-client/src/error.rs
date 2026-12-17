//! Errors and the scrub pipeline for server text.
//!
//! Every server-derived string in an error passes through [`Scrubber::clean`]: decode `\uXXXX`
//! escapes, scrub the API key, strip hidden characters (`sanitize_multiline`, which keeps no cap) and
//! fold newlines, scrub again (the stripping can reassemble a key that was split by zero-width
//! characters), cut to the cap on a char boundary, then drop a trailing fragment of the key that the
//! cap left behind.

use std::time::Duration;

use http::HeaderMap;
use http::header::RETRY_AFTER;
use llm_discovery::{sanitize_display, sanitize_multiline};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use url::Url;

use crate::key::ApiKey;
pub use crate::key::ApiKeyError;
use crate::options::Protocol;

/// The most text a server-derived error field keeps.
pub(crate) const MAX_TEXT_BYTES: usize = 512;
/// The most raw reply text a `StructuredOutput` error keeps.
pub(crate) const MAX_RAW_BYTES: usize = 4096;
/// The shortest key prefix that is scrubbed when the cap leaves one at the end.
const MIN_PARTIAL_KEY: usize = 8;
const REDACTED: &str = "[redacted]";

/// Scrubs server text for one client. Borrows the key; it never copies it.
#[derive(Clone, Copy)]
pub(crate) struct Scrubber<'a> {
    key: Option<&'a str>,
}

impl<'a> Scrubber<'a> {
    /// A scrubber for text from a server that was sent `key`.
    pub(crate) fn new(key: Option<&'a ApiKey>) -> Self {
        Self {
            key: key.map(ApiKey::secret).filter(|k| !k.is_empty()),
        }
    }

    /// A scrubber with no key to hide, for text that did not come from a keyed request.
    pub(crate) fn none() -> Self {
        Self { key: None }
    }

    fn redact(&self, text: &str) -> String {
        match self.key {
            Some(key) => text.replace(key, REDACTED),
            None => text.to_owned(),
        }
    }

    /// The scrub pipeline, cut to `cap` bytes.
    pub(crate) fn clean(&self, text: &str, cap: usize) -> String {
        // The raw text is redacted first: a key with a backslash in it matches before any decoding.
        let raw_scrubbed = self.redact(text);
        let decoded = decode_json_escapes(&raw_scrubbed);
        let first = self.redact(&decoded);
        let stripped = sanitize_multiline(&first);
        // A key split by a newline or a tab is found by removing those characters; the text is only
        // flattened that way when it does contain the key.
        let joined: String = stripped
            .chars()
            .filter(|c| !matches!(c, '\n' | '\t' | '\r'))
            .collect();
        let base: String = if self.key.is_some_and(|k| joined.contains(k)) {
            joined
        } else {
            stripped
                .chars()
                .map(|c| if matches!(c, '\n' | '\t') { ' ' } else { c })
                .collect()
        };
        let mut out = cut(&self.redact(&base), cap).to_owned();
        if let Some(key) = self.key {
            // The cap may leave the start of the key at the end; dropping it can expose another.
            loop {
                let before = out.len();
                for n in (MIN_PARTIAL_KEY..=key.len().min(out.len())).rev() {
                    if key.is_char_boundary(n) && out.ends_with(&key[..n]) {
                        out.truncate(out.len() - n);
                        break;
                    }
                }
                if out.len() == before {
                    break;
                }
            }
        }
        out
    }
}

/// Cuts `text` to at most `cap` bytes on a char boundary.
fn cut(text: &str, cap: usize) -> &str {
    let mut end = text.len().min(cap);
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

/// Replaces JSON string escapes (`\/ \\ \" \b \f \n \r \t` and `\uXXXX` with surrogate pairs) by the
/// characters they stand for, so a key echoed in escaped form is found by the scrub. Other text,
/// including a malformed escape, is kept.
fn decode_json_escapes(text: &str) -> String {
    if !text.contains('\\') {
        return text.to_owned();
    }
    let hex = |s: &str| {
        s.bytes()
            .all(|b| b.is_ascii_hexdigit())
            .then(|| u32::from_str_radix(s, 16).ok())
            .flatten()
    };
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find('\\') {
        out.push_str(&rest[..at]);
        let after = &rest[at + 1..];
        let simple = after.chars().next().and_then(|c| match c {
            '/' | '\\' | '"' => Some(c),
            'b' => Some('\u{8}'),
            'f' => Some('\u{c}'),
            'n' => Some('\n'),
            'r' => Some('\r'),
            't' => Some('\t'),
            _ => None,
        });
        if let Some(c) = simple {
            out.push(c);
            rest = &after[1..];
            continue;
        }
        if !after.starts_with('u') {
            out.push('\\');
            rest = after;
            continue;
        }
        let after = &after[1..];
        let unit = after.get(..4).and_then(hex);
        let decoded = match unit {
            Some(hi @ 0xD800..=0xDBFF) => after
                .get(4..6)
                .filter(|s| *s == "\\u")
                .and_then(|_| after.get(6..10))
                .and_then(hex)
                .filter(|lo| (0xDC00..=0xDFFF).contains(lo))
                .and_then(|lo| char::from_u32(0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00)))
                .map(|c| (c, 10)),
            Some(u) => char::from_u32(u).map(|c| (c, 4)),
            None => None,
        };
        match decoded {
            Some((c, used)) => {
                out.push(c);
                rest = &after[used..];
            }
            None => {
                out.push_str("\\u");
                rest = after;
            }
        }
    }
    out.push_str(rest);
    out
}

/// `scheme://host:port` of a URL: the only form of a URL that an error prints.
pub(crate) fn origin_text(url: &Url) -> String {
    url.origin().ascii_serialization()
}

/// Everything the client can fail with. The `troubleshooting` page (docs.rs: `llm_discovery_client::troubleshooting`,
/// source `docs/errors.md`) says what to do about each [`ErrorKind`].
#[non_exhaustive]
#[derive(Debug, thiserror::Error)]
pub enum ClientError {
    /// The record names nothing the client can talk to.
    #[non_exhaustive]
    #[error("cannot talk to model '{model}': {reason}")]
    NoUsableEndpoint {
        /// The model id.
        model: String,
        /// Why the record is unusable.
        reason: NoEndpointReason,
    },
    /// An option is invalid.
    #[non_exhaustive]
    #[error("invalid option {option}: {reason}")]
    Options {
        /// The option name.
        option: &'static str,
        /// What is wrong with it.
        reason: String,
    },
    /// The API key is unusable.
    #[error(transparent)]
    ApiKey(#[from] ApiKeyError),
    /// A key was about to travel over a connection whose certificate is not verified.
    #[non_exhaustive]
    #[error(
        "{origin}: refusing to send an API key over unverified TLS; verify the certificate (ca_file) or set send_key_over_unverified_tls"
    )]
    KeyOverUnverifiedTls {
        /// The request origin, `scheme://host:port`.
        origin: String,
    },
    /// The request is invalid.
    #[non_exhaustive]
    #[error("invalid request: {reason}")]
    InvalidRequest {
        /// What is wrong with it.
        reason: String,
    },
    /// A message part cannot be sent over the chosen protocol.
    #[non_exhaustive]
    #[error("message {message}, part {part}: {kind} cannot be sent over {protocol}; {advice}")]
    UnencodablePart {
        /// The message index.
        message: usize,
        /// The part index.
        part: usize,
        /// What the part is.
        kind: PartKind,
        /// The protocol in use.
        protocol: Protocol,
        /// What to send instead.
        advice: &'static str,
    },
    /// A request option cannot be sent over the chosen protocol.
    #[non_exhaustive]
    #[error("{option} cannot be sent over {protocol}; {advice}")]
    UnsupportedOption {
        /// The option name.
        option: &'static str,
        /// The protocol in use.
        protocol: Protocol,
        /// What to do instead.
        advice: &'static str,
    },
    /// The connection could not be made.
    #[non_exhaustive]
    #[error(
        "could not connect to {origin} (model '{model}'): {reason}; check that the server is running and the URL is right"
    )]
    Connect {
        /// The request origin.
        origin: String,
        /// The model id.
        model: String,
        /// Why (scrubbed).
        reason: String,
    },
    /// The TLS handshake failed.
    #[non_exhaustive]
    #[error("TLS with {origin} failed: {reason}; pass the server's CA with ca_file")]
    Tls {
        /// The request origin.
        origin: String,
        /// The model id.
        model: String,
        /// Why (scrubbed).
        reason: String,
    },
    /// The server answered 401 or 403.
    #[non_exhaustive]
    #[error("{}", unauthorized_text(.origin, .model, *.status, *.key_sent))]
    Unauthorized {
        /// The request origin.
        origin: String,
        /// The model id.
        model: String,
        /// The HTTP status.
        status: u16,
        /// Whether a key was sent. `false`: pass one to the factory. `true`: the key was rejected.
        key_sent: bool,
    },
    /// The server answered with another error status.
    #[non_exhaustive]
    #[error("{origin} answered HTTP {status} for '{model}': {}", message.as_deref().unwrap_or(body))]
    Status {
        /// The request origin.
        origin: String,
        /// The model id.
        model: String,
        /// The HTTP status.
        status: u16,
        /// The server's own message, parsed from the common error shapes (scrubbed).
        message: Option<String>,
        /// The start of the body (scrubbed).
        body: String,
        /// The server's `Retry-After` hint, when it sent delta-seconds. An HTTP-date, or any value that
        /// is not a plain number of seconds, gives `None`.
        retry_after: Option<Duration>,
    },
    /// The server answered with a redirect. Redirects are never followed.
    #[non_exhaustive]
    #[error("{origin} answered with a redirect (HTTP {status}); point the record at the final URL")]
    Redirect {
        /// The request origin.
        origin: String,
        /// The model id.
        model: String,
        /// The HTTP status.
        status: u16,
    },
    /// The server sent nothing for too long.
    #[non_exhaustive]
    #[error("{origin} sent nothing for {after:?} ('{model}'): {phase}")]
    Stalled {
        /// The request origin.
        origin: String,
        /// The model id.
        model: String,
        /// How long the client waited.
        after: Duration,
        /// Which timer fired.
        phase: StallPhase,
    },
    /// The server closed the connection before the reply was complete.
    #[non_exhaustive]
    #[error("{origin} ('{model}'): the connection closed mid-reply; retry")]
    Truncated {
        /// The request origin.
        origin: String,
        /// The model id.
        model: String,
    },
    /// The reply is larger than a limit.
    #[non_exhaustive]
    #[error("{}", too_large_text(.origin, *.limit, .what))]
    TooLarge {
        /// The request origin.
        origin: String,
        /// The model id.
        model: String,
        /// The limit: bytes, or a count when `what` names items.
        limit: usize,
        /// Which limit.
        what: &'static str,
    },
    /// The total deadline passed.
    #[non_exhaustive]
    #[error("the request to {origin} took longer than {after:?} (request_timeout)")]
    Timeout {
        /// The request origin.
        origin: String,
        /// The model id.
        model: String,
        /// The deadline.
        after: Duration,
    },
    /// The reply (or tool-call arguments) could not be read.
    #[non_exhaustive]
    #[error("could not read the reply from {origin}: {reason}")]
    Decode {
        /// Where the data came from.
        origin: String,
        /// The model id, when the data came from a model call.
        model: Option<String>,
        /// What went wrong (scrubbed).
        reason: String,
    },
    /// The reply is not the requested JSON.
    #[non_exhaustive]
    #[error("the reply is not the requested JSON: {reason}")]
    StructuredOutput {
        /// What went wrong (scrubbed).
        reason: String,
        /// The reply text, scrubbed and capped at 4 KiB.
        raw: String,
    },
    /// Any other backend failure, sanitized. Never carries a backend type.
    #[non_exhaustive]
    #[error("backend error from {origin}: {reason}")]
    Backend {
        /// The request origin.
        origin: String,
        /// What went wrong (scrubbed).
        reason: String,
    },
}

/// The text of a `TooLarge`: a byte limit says so and names the option to raise (when there is one); a
/// count says what was counted.
fn too_large_text(origin: &str, limit: usize, what: &str) -> String {
    let (bytes, option) = match what {
        "response body" | "unary body" => (true, Some("max_response_bytes")),
        "stream" => (true, Some("max_stream_bytes")),
        "line or event" | "tool-call arguments" => (true, None),
        _ => (false, None),
    };
    match (bytes, option) {
        (true, Some(option)) => {
            format!("the reply from {origin} exceeded {limit} bytes ({what}); raise {option}")
        }
        (true, None) => {
            format!("the reply from {origin} exceeded {limit} bytes ({what}); this limit is fixed")
        }
        (false, _) => format!("the reply from {origin} has more than {limit} {what}"),
    }
}

fn unauthorized_text(origin: &str, model: &str, status: u16, key_sent: bool) -> String {
    let what = if key_sent {
        "the API key was rejected"
    } else {
        "it needs an API key; pass one to the factory"
    };
    format!("{origin} answered HTTP {status} for '{model}': {what}")
}

impl ClientError {
    /// What kind of failure this is, for branching.
    #[must_use]
    pub fn kind(&self) -> ErrorKind {
        match self {
            Self::NoUsableEndpoint { .. }
            | Self::Options { .. }
            | Self::ApiKey(_)
            | Self::KeyOverUnverifiedTls { .. }
            | Self::InvalidRequest { .. } => ErrorKind::Config,
            Self::UnencodablePart { .. } | Self::UnsupportedOption { .. } => ErrorKind::Unsupported,
            Self::Connect { .. } => ErrorKind::Connect,
            Self::Tls { .. } => ErrorKind::Tls,
            Self::Unauthorized { .. } => ErrorKind::Auth,
            Self::Status { .. } => ErrorKind::Server,
            Self::Redirect { .. }
            | Self::Truncated { .. }
            | Self::Decode { .. }
            | Self::Backend { .. } => ErrorKind::Protocol,
            Self::Stalled { .. } | Self::Timeout { .. } => ErrorKind::Timeout,
            Self::TooLarge { .. } => ErrorKind::Limit,
            Self::StructuredOutput { .. } => ErrorKind::Output,
        }
    }

    /// Whether trying again may succeed: HTTP 408, 425, 429 and 5xx, a failed connection, a stalled server
    /// and a reply the server cut short ([`ClientError::Truncated`]). The total deadline
    /// ([`ClientError::Timeout`]) is not transient: raise `request_timeout` instead. The client never
    /// retries on its own.
    #[must_use]
    pub fn is_transient(&self) -> bool {
        match self {
            Self::Status { status, .. } => matches!(status, 408 | 425 | 429 | 500..=599),
            Self::Connect { .. } | Self::Stalled { .. } | Self::Truncated { .. } => true,
            _ => false,
        }
    }

    /// The HTTP status, for the variants that carry one.
    #[must_use]
    pub fn status(&self) -> Option<u16> {
        match self {
            Self::Status { status, .. }
            | Self::Unauthorized { status, .. }
            | Self::Redirect { status, .. } => Some(*status),
            _ => None,
        }
    }

    /// The server's `Retry-After` hint, for a [`ClientError::Status`] whose reply carried one as a
    /// number of seconds. An HTTP-date, or a value that is not a plain non-negative integer, gives
    /// `None`. The value is the server's own: cap it before sleeping on it.
    #[must_use]
    pub fn retry_after(&self) -> Option<Duration> {
        match self {
            Self::Status { retry_after, .. } => *retry_after,
            _ => None,
        }
    }

    /// Whether this error says the request did not fit the model's context window, and the numbers when
    /// the server gave them.
    ///
    /// Only a [`ClientError::Status`] with HTTP 400, 413 or 422 (TGI's validation status) is classified,
    /// and only when the server's own message matches one of its known patterns (llama.cpp, vLLM,
    /// SGLang, TGI and LiteLLM; see `docs/providers.md` for each pattern and its source). `kind()` still
    /// says [`ErrorKind::Server`]. Only numbers are parsed out of the text; none of it is kept.
    #[must_use]
    pub fn context_overflow(&self) -> Option<ContextOverflow> {
        let Self::Status {
            status: 400 | 413 | 422,
            message,
            body,
            ..
        } = self
        else {
            return None;
        };
        let text = message.as_deref().unwrap_or(body).to_lowercase();
        let body = body.to_lowercase();
        let hit = OVERFLOW_PATTERNS
            .iter()
            .any(|p| text.contains(p) || body.contains(p));
        if !hit {
            return None;
        }
        // The numbers may sit in the message or, for llama.cpp, in the JSON fields of the body.
        let find = |markers: &[&str]| {
            markers
                .iter()
                .find_map(|m| number_after(&text, m).or_else(|| number_after(&body, m)))
        };
        Some(ContextOverflow {
            limit: find(LIMIT_MARKERS),
            requested: find(REQUESTED_MARKERS),
        })
    }
}

/// What a context-window rejection says about the sizes, as far as the server said. See
/// [`ClientError::context_overflow`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ContextOverflow {
    /// The model's context limit in tokens, when the server said it.
    pub limit: Option<u64>,
    /// The size of the rejected request in tokens, when the server said it.
    pub requested: Option<u64>,
}

impl ContextOverflow {
    /// A classification with the given sizes.
    #[must_use]
    pub fn new(limit: Option<u64>, requested: Option<u64>) -> Self {
        Self { limit, requested }
    }
}

/// Lower-case fragments of the context-window rejections, one group per server (the source of each is
/// in `docs/providers.md`).
const OVERFLOW_PATTERNS: &[&str] = &[
    // llama.cpp
    "exceeds the available context size",
    "is larger than the max context size",
    // vLLM (and the OpenAI-compatible servers that copy it)
    "maximum context length is",
    // SGLang
    "exceeds the model's maximum context length",
    "exceeds the maximum allowed length",
    // TGI
    "`inputs` must have less than",
    "`inputs` tokens + `max_new_tokens` must be <=",
    // LiteLLM
    "contextwindowexceedederror",
    "context_length_exceeded",
];

/// Where a limit follows, in the order they are tried.
const LIMIT_MARKERS: &[&str] = &[
    "maximum context length is",
    "maximum context length of",
    "maximum allowed length (",
    "`inputs` must have less than",
    "must be <=",
    "available context size (",
    "max context size (",
    "n_ctx",
];

/// Where the request's size follows, in the order they are tried.
const REQUESTED_MARKERS: &[&str] = &[
    "you requested a total of",
    "you requested",
    "your request has",
    "your prompt contains at least",
    "your prompt contains",
    "input length (",
    "given:",
    "request (",
    "input (",
    "n_prompt_tokens",
];

/// The unsigned number that follows `marker` in `text`, after spaces and the punctuation that
/// separates a label from its value (`"n_ctx":4096`, `(4096 tokens)`, `Given: 5000`).
fn number_after(text: &str, marker: &str) -> Option<u64> {
    let rest = &text[text.find(marker)? + marker.len()..];
    let rest = rest.trim_start_matches([' ', '\t', '"', ':', '=', '(']);
    let end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    rest[..end].parse().ok()
}

/// Reads a `Retry-After` header as delta-seconds. An HTTP-date, a sign, a fraction, an exponent, an
/// empty value or one past `u64` gives `None`.
pub(crate) fn parse_retry_after(headers: &HeaderMap) -> Option<Duration> {
    let text = headers.get(RETRY_AFTER)?.to_str().ok()?.trim();
    if text.is_empty() || !text.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    text.parse().ok().map(Duration::from_secs)
}

// The constructors below scrub server text; `map_error` and the clients call them.
impl ClientError {
    /// A `Connect` error.
    pub(crate) fn connect(origin: &str, model: &str, reason: &str, scrub: Scrubber<'_>) -> Self {
        // The transport's wrapper text repeats what the message already says.
        let mut reason = reason;
        for prefix in ["error sending request: ", "client error (Connect): "] {
            reason = reason.strip_prefix(prefix).unwrap_or(reason);
        }
        Self::Connect {
            origin: shown(origin),
            model: shown(model),
            reason: scrub.clean(reason, MAX_TEXT_BYTES),
        }
    }

    /// A `Tls` error.
    pub(crate) fn tls(origin: &str, model: &str, reason: &str, scrub: Scrubber<'_>) -> Self {
        Self::Tls {
            origin: shown(origin),
            model: shown(model),
            reason: scrub.clean(reason, MAX_TEXT_BYTES),
        }
    }

    /// An `InvalidRequest` error. The reason is text the crate wrote, sanitized anyway.
    pub(crate) fn invalid_request(reason: &str) -> Self {
        Self::InvalidRequest {
            reason: shown(reason),
        }
    }

    /// An `UnencodablePart` error: the wire format cannot express the part.
    pub(crate) fn unencodable_part(
        message: usize,
        part: usize,
        kind: PartKind,
        protocol: Protocol,
        advice: &'static str,
    ) -> Self {
        Self::UnencodablePart {
            message,
            part,
            kind,
            protocol,
            advice,
        }
    }

    /// An `UnsupportedOption` error: the option cannot be sent over the protocol.
    pub(crate) fn unsupported_option(
        option: &'static str,
        protocol: Protocol,
        advice: &'static str,
    ) -> Self {
        Self::UnsupportedOption {
            option,
            protocol,
            advice,
        }
    }

    /// A `NoUsableEndpoint` error.
    pub(crate) fn no_usable_endpoint(model: &str, reason: NoEndpointReason) -> Self {
        Self::NoUsableEndpoint {
            model: shown(model),
            reason,
        }
    }

    /// An `Options` error. The reason may quote a caller-supplied value.
    pub(crate) fn options(option: &'static str, reason: &str) -> Self {
        Self::Options {
            option,
            reason: shown(reason),
        }
    }

    /// A `KeyOverUnverifiedTls` error.
    pub(crate) fn key_over_unverified_tls(origin: &str) -> Self {
        Self::KeyOverUnverifiedTls {
            origin: shown(origin),
        }
    }

    /// An `Unauthorized` error.
    pub(crate) fn unauthorized(origin: &str, model: &str, status: u16, key_sent: bool) -> Self {
        Self::Unauthorized {
            origin: shown(origin),
            model: shown(model),
            status,
            key_sent,
        }
    }

    /// A `Redirect` error.
    pub(crate) fn redirect(origin: &str, model: &str, status: u16) -> Self {
        Self::Redirect {
            origin: shown(origin),
            model: shown(model),
            status,
        }
    }

    /// A `Stalled` error.
    pub(crate) fn stalled(origin: &str, model: &str, after: Duration, phase: StallPhase) -> Self {
        Self::Stalled {
            origin: shown(origin),
            model: shown(model),
            after,
            phase,
        }
    }

    /// A `Truncated` error.
    pub(crate) fn truncated(origin: &str, model: &str) -> Self {
        Self::Truncated {
            origin: shown(origin),
            model: shown(model),
        }
    }

    /// A `TooLarge` error.
    pub(crate) fn too_large(origin: &str, model: &str, limit: usize, what: &'static str) -> Self {
        Self::TooLarge {
            origin: shown(origin),
            model: shown(model),
            limit,
            what,
        }
    }

    /// A `Timeout` error.
    pub(crate) fn timeout(origin: &str, model: &str, after: Duration) -> Self {
        Self::Timeout {
            origin: shown(origin),
            model: shown(model),
            after,
        }
    }

    /// A `Status` error from the raw (already size-capped) body: the `message` is parsed from the
    /// common `{"error":{"message":..}}`, `{"error":".."}` and `{"detail":".."}` shapes, and both it
    /// and the body go through the scrub pipeline.
    pub(crate) fn status_error(
        origin: &str,
        model: &str,
        status: u16,
        raw_body: &str,
        retry_after: Option<Duration>,
        scrub: Scrubber<'_>,
    ) -> Self {
        Self::Status {
            origin: shown(origin),
            model: shown(model),
            status,
            // The key is redacted before the JSON is parsed: parsing decodes escapes, which could turn a
            // key written with a literal backslash into something that no longer matches.
            message: parse_error_message(&scrub.redact(raw_body))
                .map(|m| scrub.clean(&m, MAX_TEXT_BYTES)),
            body: scrub.clean(raw_body, MAX_TEXT_BYTES),
            retry_after,
        }
    }

    /// A `Decode` error. `origin` and `model` are sanitized too: either can come from a record or a
    /// server.
    pub(crate) fn decode(
        origin: &str,
        model: Option<&str>,
        reason: &str,
        scrub: Scrubber<'_>,
    ) -> Self {
        Self::decode_with(origin, model, reason, |text, cap| scrub.clean(text, cap))
    }

    /// A `Decode` error whose reason is cleaned by `clean(text, cap)`, for callers that hold the scrub
    /// behind a trait method rather than a [`Scrubber`].
    pub(crate) fn decode_with(
        origin: &str,
        model: Option<&str>,
        reason: &str,
        clean: impl FnOnce(&str, usize) -> String,
    ) -> Self {
        Self::Decode {
            origin: shown(origin),
            model: model.map(shown),
            reason: clean(reason, MAX_TEXT_BYTES),
        }
    }

    /// A `Backend` error.
    pub(crate) fn backend(origin: &str, reason: &str, scrub: Scrubber<'_>) -> Self {
        Self::Backend {
            origin: shown(origin),
            reason: scrub.clean(reason, MAX_TEXT_BYTES),
        }
    }

    /// A `StructuredOutput` error: `reason` is capped at 512 bytes and `raw` at 4 KiB, both scrubbed.
    pub(crate) fn structured_output(reason: &str, raw: &str, scrub: Scrubber<'_>) -> Self {
        Self::StructuredOutput {
            reason: scrub.clean(reason, MAX_TEXT_BYTES),
            raw: scrub.clean(raw, MAX_RAW_BYTES),
        }
    }
}

/// An origin, model id or option reason as an error prints it: no control or BiDi characters.
fn shown(text: &str) -> String {
    sanitize_display(text).into_owned()
}

/// The server's message from the common error body shapes, if there is one.
fn parse_error_message(body: &str) -> Option<String> {
    let value: Value = serde_json::from_str(body).ok()?;
    let text = |v: &Value| v.as_str().map(str::to_owned);
    match value.get("error") {
        Some(Value::String(s)) => return Some(s.clone()),
        Some(error) => {
            if let Some(m) = error.get("message").and_then(text) {
                return Some(m);
            }
        }
        None => {}
    }
    value.get("detail").and_then(text)
}

/// Why a record cannot be used.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum NoEndpointReason {
    /// The record has no `openai_base_url`.
    #[error(
        "the record has no openai_base_url; call DiscoveredEndpoint::with_provider or with_openai_base_url"
    )]
    MissingOpenAiBaseUrl,
    /// The URL scheme is not http or https.
    #[error("only http and https URLs are supported")]
    UnsupportedScheme,
    /// The URL has a username or password.
    #[error("the URL contains credentials; pass the key as an ApiKey instead")]
    UserinfoInUrl,
    /// The URL has a query or fragment.
    #[error("the URL has a query or fragment; use the bare origin or base path")]
    QueryInUrl,
    /// The model id is empty.
    #[error("the model id is empty")]
    EmptyModelId,
    /// The model is served from another origin than the endpoint client's.
    #[error(
        "the model is served from a different origin than this endpoint client; use chat_model() for it"
    )]
    OtherEndpoint,
}

/// What a message part is, for `UnencodablePart`.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum PartKind {
    /// A system message part that is not text.
    #[error("a non-text system part")]
    SystemNonText,
    /// An image given by URL.
    #[error("an image URL")]
    ImageUrl,
    /// A base64 image.
    #[error("a base64 image")]
    ImageBase64,
    /// Audio.
    #[error("audio")]
    Audio,
    /// Audio given by URL.
    #[error("an audio URL")]
    AudioUrl,
    /// Video.
    #[error("video")]
    Video,
    /// A PDF.
    #[error("a PDF")]
    DocumentPdf,
    /// A binary document that is not a PDF.
    #[error("a binary document")]
    DocumentOther,
    /// A document given by URL.
    #[error("a document URL")]
    DocumentUrl,
}

/// Which timer expired in a `Stalled` error.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum StallPhase {
    /// Nothing arrived after the request was sent.
    #[error(
        "no first byte; the model may still be loading — raise first_byte_timeout, or use stream()"
    )]
    FirstByte,
    /// The reply stopped part-way.
    #[error("the reply stopped mid-way; raise stream_idle_timeout for slow models")]
    BetweenChunks,
}

/// A coarse class of [`ClientError`], for branching.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorKind {
    /// The caller's setup is wrong: the record, an option, the key or the request.
    Config,
    /// The server refused the credentials, or wants some.
    Auth,
    /// The connection could not be made.
    Connect,
    /// The TLS handshake failed.
    Tls,
    /// A timer or deadline expired.
    Timeout,
    /// The server answered with an error status.
    Server,
    /// The reply broke the protocol: a redirect, a cut-off or unreadable reply.
    Protocol,
    /// The request uses something the protocol cannot carry.
    Unsupported,
    /// A size limit was exceeded.
    Limit,
    /// The reply is not the requested output.
    Output,
}

/// A fixed lowercase word for the class (`"timeout"`, `"connect"`), safe to put in a message.
impl std::fmt::Display for ErrorKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Config => "config",
            Self::Auth => "auth",
            Self::Connect => "connect",
            Self::Tls => "tls",
            Self::Timeout => "timeout",
            Self::Server => "server",
            Self::Protocol => "protocol",
            Self::Unsupported => "unsupported",
            Self::Limit => "limit",
            Self::Output => "output",
        })
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    const KEY: &str = "sk-canary-0123456789abcdef";

    fn key() -> ApiKey {
        ApiKey::new(KEY).unwrap()
    }

    fn scrub(key: &ApiKey) -> Scrubber<'_> {
        Scrubber::new(Some(key))
    }

    #[test]
    fn the_key_is_scrubbed_wherever_it_sits() {
        let key = key();
        let s = scrub(&key);
        assert_eq!(
            s.clean(&format!("bad {KEY} here"), 512),
            "bad [redacted] here"
        );
        let at_the_cap = format!("{}{KEY}", "x".repeat(500));
        let cleaned = s.clean(&at_the_cap, 512);
        assert!(
            !cleaned.contains("canary") && cleaned.len() <= 512,
            "{cleaned}"
        );
        let long = format!("{}{KEY}{}", "y".repeat(500), "z".repeat(600));
        assert!(!s.clean(&long, 512).contains("sk-canary"));
    }

    #[test]
    fn a_key_split_by_zero_width_characters_is_still_scrubbed() {
        let key = key();
        let split = KEY.replace("canary", "ca\u{200B}nary");
        let cleaned = scrub(&key).clean(&format!("echo {split}"), 512);
        assert_eq!(cleaned, "echo [redacted]");
    }

    #[test]
    fn a_json_escaped_key_is_scrubbed() {
        let key = key();
        let escaped = "sk-\\u0063anary-0123456789abcdef";
        let cleaned = scrub(&key).clean(&format!("{{\"message\":\"{escaped}\"}}"), 512);
        assert!(
            !cleaned.contains("anary") && cleaned.contains("[redacted]"),
            "{cleaned}"
        );
        let err = ClientError::status_error(
            "http://h:1",
            "m",
            400,
            &format!("{{\"error\":{{\"message\":\"bad {escaped}\"}}}}"),
            None,
            scrub(&key),
        );
        let ClientError::Status { message, body, .. } = &err else {
            panic!("wrong variant");
        };
        assert_eq!(message.as_deref(), Some("bad [redacted]"));
        assert!(!body.contains("anary"), "{body}");
        assert!(!format!("{err} {err:?}").contains("sk-canary"));
    }

    #[test]
    fn a_key_prefix_left_at_the_cap_is_dropped() {
        let key = key();
        // The cap leaves the first 8 bytes of the key at the end: dropped.
        let text = format!("{}{}", "a".repeat(504), &KEY[..10]);
        assert_eq!(scrub(&key).clean(&text, 512), "a".repeat(504));
        // A whole prefix that fits exactly is dropped too.
        let exact = format!("{}{}", "a".repeat(502), &KEY[..10]);
        assert_eq!(scrub(&key).clean(&exact, 512), "a".repeat(502));
        // Fewer than 8 bytes are kept.
        let short = format!("{}{}", "a".repeat(505), &KEY[..7]);
        assert!(scrub(&key).clean(&short, 512).ends_with(&KEY[..7]));
    }

    #[test]
    fn control_and_bidi_characters_never_survive() {
        let cleaned = Scrubber::none().clean("a\u{1b}[31mb\u{202E}c\r\nd\te\u{2028}f", 512);
        assert_eq!(cleaned, "a[31mbc d ef");
    }

    #[test]
    fn the_cap_falls_on_a_char_boundary() {
        let cleaned = Scrubber::none().clean(&"\u{e9}".repeat(400), 512);
        assert_eq!(cleaned.len(), 512);
        let tiny = Scrubber::none().clean("\u{e9}\u{e9}", 3);
        assert_eq!(tiny, "\u{e9}");
    }

    #[test]
    fn u_escapes_decode_pairs_and_leave_malformed_ones() {
        assert_eq!(decode_json_escapes("a\\u0041b"), "aAb");
        assert_eq!(decode_json_escapes("\\ud83d\\ude00"), "\u{1F600}");
        assert_eq!(decode_json_escapes("\\ud83d alone"), "\\ud83d alone");
        assert_eq!(decode_json_escapes("\\u12"), "\\u12");
        assert_eq!(decode_json_escapes("\\uzzzz"), "\\uzzzz");
        assert_eq!(decode_json_escapes("plain"), "plain");
    }

    #[test]
    fn status_message_shapes_are_parsed() {
        let msg = |body: &str| parse_error_message(body);
        assert_eq!(
            msg("{\"error\":{\"message\":\"nope\"}}").as_deref(),
            Some("nope")
        );
        assert_eq!(msg("{\"error\":\"plain\"}").as_deref(), Some("plain"));
        assert_eq!(msg("{\"detail\":\"d\"}").as_deref(), Some("d"));
        assert_eq!(msg("{\"detail\":[1]}"), None);
        assert_eq!(msg("{\"error\":{\"code\":1}}"), None);
        assert_eq!(msg("<html>oops</html>"), None);
    }

    #[test]
    fn status_falls_back_to_the_body_in_display() {
        let e = ClientError::status_error(
            "http://h:1",
            "m",
            500,
            "<html>\nboom</html>",
            None,
            Scrubber::none(),
        );
        assert_eq!(
            e.to_string(),
            "http://h:1 answered HTTP 500 for 'm': <html> boom</html>"
        );
        let e = ClientError::status_error(
            "http://h:1",
            "m",
            400,
            "{\"error\":\"bad\"}",
            None,
            Scrubber::none(),
        );
        assert_eq!(e.to_string(), "http://h:1 answered HTTP 400 for 'm': bad");
    }

    fn one_of_each() -> Vec<ClientError> {
        let origin = || "http://127.0.0.1:11434".to_owned();
        let model = || "llama3".to_owned();
        vec![
            ClientError::NoUsableEndpoint {
                model: model(),
                reason: NoEndpointReason::MissingOpenAiBaseUrl,
            },
            ClientError::Options {
                option: "user_agent",
                reason: "must not be empty".into(),
            },
            ClientError::ApiKey(ApiKeyError::Empty),
            ClientError::KeyOverUnverifiedTls { origin: origin() },
            ClientError::InvalidRequest {
                reason: "request to another origin refused".into(),
            },
            ClientError::UnencodablePart {
                message: 1,
                part: 2,
                kind: PartKind::ImageUrl,
                protocol: Protocol::OllamaNative,
                advice: "send the image as base64",
            },
            ClientError::UnsupportedOption {
                option: "seed",
                protocol: Protocol::OpenAiCompatible,
                advice: "drop it",
            },
            ClientError::Connect {
                origin: origin(),
                model: model(),
                reason: "connection refused".into(),
            },
            ClientError::Tls {
                origin: origin(),
                model: model(),
                reason: "unknown issuer".into(),
            },
            ClientError::Unauthorized {
                origin: origin(),
                model: model(),
                status: 401,
                key_sent: false,
            },
            ClientError::Unauthorized {
                origin: origin(),
                model: model(),
                status: 403,
                key_sent: true,
            },
            ClientError::status_error(
                &origin(),
                "llama3",
                429,
                "{\"error\":{\"message\":\"slow down\"}}",
                None,
                Scrubber::none(),
            ),
            ClientError::status_error(
                &origin(),
                "llama3",
                502,
                "bad gateway",
                None,
                Scrubber::none(),
            ),
            ClientError::Redirect {
                origin: origin(),
                model: model(),
                status: 302,
            },
            ClientError::Stalled {
                origin: origin(),
                model: model(),
                after: Duration::from_secs(600),
                phase: StallPhase::FirstByte,
            },
            ClientError::Stalled {
                origin: origin(),
                model: model(),
                after: Duration::from_secs(300),
                phase: StallPhase::BetweenChunks,
            },
            ClientError::Truncated {
                origin: origin(),
                model: model(),
            },
            ClientError::TooLarge {
                origin: origin(),
                model: model(),
                limit: 33_554_432,
                what: "unary body",
            },
            ClientError::Timeout {
                origin: origin(),
                model: model(),
                after: Duration::from_secs(30),
            },
            ClientError::decode(
                &origin(),
                Some("llama3"),
                "expected value at line 1",
                Scrubber::none(),
            ),
            ClientError::structured_output("expected value", "not json", Scrubber::none()),
            ClientError::backend(&origin(), "something odd", Scrubber::none()),
        ]
    }

    #[test]
    fn display_snapshot_of_every_variant_and_sub_enum() {
        let mut lines: Vec<String> = one_of_each().iter().map(ToString::to_string).collect();
        for r in [
            NoEndpointReason::MissingOpenAiBaseUrl,
            NoEndpointReason::UnsupportedScheme,
            NoEndpointReason::UserinfoInUrl,
            NoEndpointReason::QueryInUrl,
            NoEndpointReason::EmptyModelId,
            NoEndpointReason::OtherEndpoint,
        ] {
            lines.push(format!("NoEndpointReason: {r}"));
        }
        for k in [
            PartKind::SystemNonText,
            PartKind::ImageUrl,
            PartKind::ImageBase64,
            PartKind::Audio,
            PartKind::AudioUrl,
            PartKind::Video,
            PartKind::DocumentPdf,
            PartKind::DocumentOther,
            PartKind::DocumentUrl,
        ] {
            lines.push(format!("PartKind: {k}"));
        }
        for p in [StallPhase::FirstByte, StallPhase::BetweenChunks] {
            lines.push(format!("StallPhase: {p}"));
        }
        for e in [
            ApiKeyError::Empty,
            ApiKeyError::InvalidCharacter,
            ApiKeyError::NotUnicode { var: "K".into() },
            ApiKeyError::Missing { var: "K".into() },
        ] {
            lines.push(format!("ApiKeyError: {e}"));
        }
        for p in [
            Protocol::Auto,
            Protocol::OpenAiCompatible,
            Protocol::OllamaNative,
        ] {
            lines.push(format!("Protocol: {p}"));
        }
        insta::assert_snapshot!(lines.join("\n"));
    }

    #[test]
    fn the_kind_table() {
        use ErrorKind::*;
        let kinds: Vec<ErrorKind> = one_of_each().iter().map(ClientError::kind).collect();
        assert_eq!(
            kinds,
            vec![
                Config,
                Config,
                Config,
                Config,
                Config,
                Unsupported,
                Unsupported,
                Connect,
                Tls,
                Auth,
                Auth,
                Server,
                Server,
                Protocol,
                Timeout,
                Timeout,
                Protocol,
                Limit,
                Timeout,
                Protocol,
                Output,
                Protocol
            ]
        );
    }

    #[test]
    fn a_too_large_error_names_the_unit_and_the_option_to_raise() {
        let shown = |limit: usize, what: &'static str| {
            ClientError::too_large("http://h:1", "m", limit, what).to_string()
        };
        assert!(shown(7, "unary body").contains("7 bytes"));
        assert!(shown(7, "unary body").contains("raise max_response_bytes"));
        assert!(shown(7, "response body").contains("raise max_response_bytes"));
        assert!(shown(9, "stream").contains("9 bytes"));
        assert!(shown(9, "stream").contains("raise max_stream_bytes"));
        assert!(shown(5, "line or event").contains("this limit is fixed"));
        assert!(shown(5, "tool-call arguments").contains("5 bytes"));
        assert_eq!(
            shown(10_000, "model ids"),
            "the reply from http://h:1 has more than 10000 model ids"
        );
    }

    #[test]
    fn a_connect_error_drops_the_transport_wrapper_text_and_names_a_fix() {
        let error = ClientError::connect(
            "http://h:1",
            "m",
            "error sending request: client error (Connect): tcp connect error: Connection refused",
            Scrubber::none(),
        );
        let text = error.to_string();
        assert!(!text.contains("error sending request"), "{text}");
        assert!(!text.contains("client error (Connect)"), "{text}");
        assert!(
            text.contains("tcp connect error: Connection refused"),
            "{text}"
        );
        assert!(
            text.ends_with("check that the server is running and the URL is right"),
            "{text}"
        );
    }

    #[test]
    fn transient_and_status_follow_the_retry_table() {
        let status =
            |s: u16| ClientError::status_error("http://h:1", "m", s, "", None, Scrubber::none());
        for s in [408, 425, 429, 500, 502, 599] {
            assert!(status(s).is_transient(), "{s}");
        }
        for s in [400, 404, 422, 499, 600] {
            assert!(!status(s).is_transient(), "{s}");
        }
        let all = one_of_each();
        let transient: Vec<bool> = all.iter().map(ClientError::is_transient).collect();
        // Connect, the 429, the 502, both Stalled variants and Truncated; the total deadline is not.
        assert_eq!(transient.iter().filter(|t| **t).count(), 6, "{transient:?}");
        assert!(all[7].is_transient() && all[14].is_transient() && all[15].is_transient());
        assert!(all[16].is_transient(), "Truncated is transient");
        assert!(
            !all[18].is_transient(),
            "the total deadline is not transient"
        );
        assert!(matches!(all[18], ClientError::Timeout { .. }));
        let statuses: Vec<Option<u16>> = all.iter().map(ClientError::status).collect();
        assert_eq!(statuses[9], Some(401));
        assert_eq!(statuses[11], Some(429));
        assert_eq!(statuses[13], Some(302));
        assert_eq!(statuses[0], None);
    }

    #[test]
    fn decode_sanitizes_origin_model_and_reason() {
        let e = ClientError::decode(
            "tool call '\u{1b}[31mname\u{202E}'",
            Some("m\u{1b}[0m"),
            "bad\u{1b}[31m value\u{202E}",
            Scrubber::none(),
        );
        let ClientError::Decode {
            origin,
            model,
            reason,
        } = &e
        else {
            panic!("wrong variant");
        };
        assert_eq!(origin, "tool call '[31mname'");
        assert_eq!(model.as_deref(), Some("m[0m"));
        assert_eq!(reason, "bad[31m value");
    }

    #[test]
    fn structured_output_scrubs_and_caps_reason_and_raw() {
        let key = key();
        let e = ClientError::structured_output(
            &format!("\u{1b}[31mexpected {KEY}{}", "r".repeat(600)),
            &format!("a\u{1b}[31mb {KEY} {}", "\u{e9}".repeat(5000)),
            scrub(&key),
        );
        let ClientError::StructuredOutput { reason, raw } = &e else {
            panic!("wrong variant");
        };
        assert!(reason.starts_with("[31mexpected [redacted]") && reason.len() <= MAX_TEXT_BYTES);
        assert!(raw.starts_with("a[31mb [redacted] ") && raw.len() <= MAX_RAW_BYTES);
        assert!(!raw.contains('\u{1b}') && !reason.contains('\u{1b}'));
        assert_eq!(
            ClientError::structured_output("expected value", "x", Scrubber::none()).to_string(),
            "the reply is not the requested JSON: expected value"
        );
    }

    #[test]
    fn the_origin_text_has_no_path_query_or_credentials() {
        let url = Url::parse("https://user:s3cr3t-canary@host.example:8443/v1/x?k=s3cr3t-canary")
            .unwrap();
        assert_eq!(origin_text(&url), "https://host.example:8443");
    }

    #[test]
    fn scrubber_without_a_key_only_sanitizes() {
        assert_eq!(Scrubber::new(None).clean("plain", 512), "plain");
    }

    /// JSON-escapes a string the way a server echoing it inside a JSON string would.
    fn json_escaped(s: &str) -> String {
        let quoted = serde_json::to_string(s).unwrap();
        quoted[1..quoted.len() - 1].to_owned()
    }

    #[test]
    fn keys_with_json_special_characters_are_scrubbed_raw_and_escaped() {
        for text in [
            "sk-ab/cd\"ef\\gh-0123456789",
            "sk-ab\\ncd-0123456789",
            "sk-ab\\u0041-0123456789",
            "sk-slash/only-0123456789",
        ] {
            let key = ApiKey::new(text).unwrap();
            let scrub = Scrubber::new(Some(&key));
            let escaped = json_escaped(text);
            let forms = [
                text.to_owned(),
                escaped.clone(),
                escaped.replace('/', "\\/"),
                text.replace('/', "\\/"),
            ];
            for form in forms {
                let body = format!("{{\"error\":{{\"message\":\"bad {form} end\"}}}}");
                let err = ClientError::status_error("http://h:1", "m", 400, &body, None, scrub);
                let shown = format!("{err} {err:?}");
                assert!(!shown.contains(text), "{text} / {form}: {shown}");
                assert!(!shown.contains(&escaped), "{text} / {form}: {shown}");
                let ClientError::Status { body, message, .. } = err else {
                    panic!("expected Status");
                };
                assert!(!body.contains("0123456789"), "{text} / {form}: {body}");
                assert!(
                    !message.unwrap_or_default().contains("0123456789"),
                    "{text} / {form}"
                );
                let so = ClientError::structured_output(&form, &form, scrub);
                let dec = ClientError::decode("o", Some("m"), &form, scrub);
                let shown = format!("{so:?} {dec:?}");
                assert!(!shown.contains("0123456789"), "{text} / {form}: {shown}");
            }
        }
    }

    #[test]
    fn a_key_split_by_a_newline_or_a_tab_is_scrubbed() {
        let key = key();
        for sep in ["\n", "\t", "\r\n", "\\n", "\\t"] {
            let text = format!("x {}{sep}{} y", &KEY[..10], &KEY[10..]);
            let cleaned = scrub(&key).clean(&text, 512);
            assert!(!cleaned.contains("0123456789"), "{sep:?}: {cleaned}");
            assert!(!cleaned.contains("canary"), "{sep:?}: {cleaned}");
        }
        // Text without the key keeps its line structure as spaces.
        assert_eq!(scrub(&key).clean("a\nb\tc", 512), "a b c");
    }

    #[test]
    fn overlapping_key_fragments_at_the_cap_are_all_dropped() {
        let key = key();
        let text = format!("{}{KEY}{}", "a".repeat(480), &KEY[..16]);
        let cleaned = scrub(&key).clean(&text, 512);
        assert!(!cleaned.contains("canary"), "{cleaned}");
        // Two partial keys back to back at the cap: both go.
        let doubled = format!("{}{}{}", "a".repeat(490), &KEY[..9], &KEY[..9]);
        assert_eq!(scrub(&key).clean(&doubled, 512), "a".repeat(490));
    }

    #[test]
    fn every_variant_sanitizes_origin_and_model() {
        let dirty = "h\u{1b}[31m\u{202E}x";
        let clean_text = "h[31mx";
        let none = Scrubber::none();
        let errors = [
            ClientError::connect(dirty, dirty, "r", none),
            ClientError::tls(dirty, dirty, "r", none),
            ClientError::status_error(dirty, dirty, 500, "b", None, none),
            ClientError::decode(dirty, Some(dirty), "r", none),
            ClientError::backend(dirty, "r", none),
            ClientError::no_usable_endpoint(dirty, NoEndpointReason::EmptyModelId),
            ClientError::options("user_agent", dirty),
            ClientError::key_over_unverified_tls(dirty),
            ClientError::unauthorized(dirty, dirty, 401, true),
            ClientError::redirect(dirty, dirty, 302),
            ClientError::stalled(dirty, dirty, Duration::from_secs(1), StallPhase::FirstByte),
            ClientError::truncated(dirty, dirty),
            ClientError::too_large(dirty, dirty, 5, "unary body"),
            ClientError::timeout(dirty, dirty, Duration::from_secs(1)),
        ];
        for err in errors {
            let shown = format!("{err} {err:?}");
            assert!(
                !shown.contains('\u{1b}') && !shown.contains('\u{202E}'),
                "{shown}"
            );
            assert!(shown.contains(clean_text), "{shown}");
        }
    }

    const ERRORS_PAGE: &str = include_str!("../docs/errors.md");

    /// The kind after `kind` (`None` is the start). The match has no wildcard, so a new `ErrorKind` fails
    /// to compile here until it is chained in; `every_kind` walks the chain, so there is no separate list
    /// to forget, and the page test then needs a row for it.
    fn next_kind(kind: Option<ErrorKind>) -> Option<ErrorKind> {
        match kind {
            None => Some(ErrorKind::Config),
            Some(ErrorKind::Config) => Some(ErrorKind::Auth),
            Some(ErrorKind::Auth) => Some(ErrorKind::Connect),
            Some(ErrorKind::Connect) => Some(ErrorKind::Tls),
            Some(ErrorKind::Tls) => Some(ErrorKind::Timeout),
            Some(ErrorKind::Timeout) => Some(ErrorKind::Server),
            Some(ErrorKind::Server) => Some(ErrorKind::Protocol),
            Some(ErrorKind::Protocol) => Some(ErrorKind::Unsupported),
            Some(ErrorKind::Unsupported) => Some(ErrorKind::Limit),
            Some(ErrorKind::Limit) => Some(ErrorKind::Output),
            Some(ErrorKind::Output) => None,
        }
    }

    fn every_kind() -> Vec<ErrorKind> {
        std::iter::successors(next_kind(None), |k| next_kind(Some(*k))).collect()
    }

    /// The phase after `phase`, by the same scheme as `next_kind`.
    fn next_phase(phase: Option<StallPhase>) -> Option<StallPhase> {
        match phase {
            None => Some(StallPhase::FirstByte),
            Some(StallPhase::FirstByte) => Some(StallPhase::BetweenChunks),
            Some(StallPhase::BetweenChunks) => None,
        }
    }

    fn every_phase() -> Vec<StallPhase> {
        std::iter::successors(next_phase(None), |p| next_phase(Some(*p))).collect()
    }

    #[test]
    fn the_errors_page_has_a_row_for_every_error_kind() {
        for kind in every_kind() {
            let row = format!("| `{kind:?}` |");
            assert!(
                ERRORS_PAGE.contains(&row),
                "docs/errors.md has no row {row} in its ErrorKind table"
            );
        }
    }

    #[test]
    fn the_errors_page_names_each_stall_phase_and_the_option_to_raise() {
        for phase in every_phase() {
            match phase {
                StallPhase::FirstByte => {
                    assert!(ERRORS_PAGE.contains("StallPhase::FirstByte"));
                    assert!(ERRORS_PAGE.contains("`first_byte_timeout`"));
                }
                StallPhase::BetweenChunks => {
                    assert!(ERRORS_PAGE.contains("StallPhase::BetweenChunks"));
                    assert!(ERRORS_PAGE.contains("`stream_idle_timeout`"));
                }
            }
        }
        for option in [
            "`connect_timeout`",
            "`request_timeout`",
            "`max_response_bytes`",
        ] {
            assert!(ERRORS_PAGE.contains(option), "{option}");
        }
        // The stall messages themselves name the same options.
        assert!(
            StallPhase::FirstByte
                .to_string()
                .contains("first_byte_timeout")
        );
        assert!(
            StallPhase::BetweenChunks
                .to_string()
                .contains("stream_idle_timeout")
        );
    }

    #[test]
    fn the_errors_page_has_the_troubleshooting_items() {
        for needle in [
            "--jinja",
            "--mmproj",
            "--media-allow-private-urls",
            "num_ctx",
            "--enable-auto-tool-choice",
            "The caller runs tools",
            "first_byte_timeout",
        ] {
            assert!(ERRORS_PAGE.contains(needle), "the page lacks {needle}");
        }
    }

    const ALL_KINDS: [ErrorKind; 10] = [
        ErrorKind::Config,
        ErrorKind::Auth,
        ErrorKind::Connect,
        ErrorKind::Tls,
        ErrorKind::Timeout,
        ErrorKind::Server,
        ErrorKind::Protocol,
        ErrorKind::Unsupported,
        ErrorKind::Limit,
        ErrorKind::Output,
    ];

    #[test]
    fn every_error_kind_round_trips_and_its_names_are_pinned() {
        let mut names = Vec::new();
        for kind in ALL_KINDS {
            let json = serde_json::to_string(&kind).expect("serialize");
            let back: ErrorKind = serde_json::from_str(&json).expect("deserialize");
            assert_eq!(back, kind, "{json}");
            names.push(json);
        }
        insta::assert_snapshot!(names.join("\n"));
        // `Hash` is part of the contract: a kind keys a map.
        let set: std::collections::HashSet<ErrorKind> = ALL_KINDS.into_iter().collect();
        assert_eq!(set.len(), ALL_KINDS.len());
    }

    fn headers(value: &str) -> HeaderMap {
        let mut map = HeaderMap::new();
        map.insert(RETRY_AFTER, value.parse().expect("a header value"));
        map
    }

    #[test]
    fn retry_after_reads_delta_seconds_only() {
        assert_eq!(
            parse_retry_after(&headers("3")),
            Some(Duration::from_secs(3))
        );
        assert_eq!(
            parse_retry_after(&headers(" 120 ")),
            Some(Duration::from_secs(120))
        );
        assert_eq!(parse_retry_after(&headers("0")), Some(Duration::ZERO));
        assert_eq!(
            parse_retry_after(&headers("18446744073709551615")),
            Some(Duration::from_secs(u64::MAX))
        );
        for hostile in [
            "Wed, 21 Oct 2026 07:28:00 GMT",
            "-1",
            "+5",
            "abc",
            "1e3",
            "2.5",
            "",
            "   ",
            "99999999999999999999999",
            "3 4",
        ] {
            assert_eq!(parse_retry_after(&headers(hostile)), None, "{hostile:?}");
        }
        assert_eq!(parse_retry_after(&HeaderMap::new()), None);
    }

    #[test]
    fn retry_after_leaves_display_kind_and_transience_alone() {
        let with = |retry_after| {
            ClientError::status_error(
                "http://h:1",
                "m",
                429,
                "{\"error\":\"slow down\"}",
                retry_after,
                Scrubber::none(),
            )
        };
        let (a, b) = (with(None), with(Some(Duration::from_secs(3))));
        assert_eq!(a.to_string(), b.to_string());
        assert_eq!(a.kind(), b.kind());
        assert_eq!(a.is_transient(), b.is_transient());
        assert!(b.is_transient());
        assert_eq!(a.retry_after(), None);
        assert_eq!(b.retry_after(), Some(Duration::from_secs(3)));
        let other = ClientError::timeout("http://h:1", "m", Duration::from_secs(1));
        assert_eq!(other.retry_after(), None);
    }

    fn rejected(status: u16, body: &str) -> ClientError {
        ClientError::status_error("http://h:1", "m", status, body, None, Scrubber::none())
    }

    fn overflow(limit: Option<u64>, requested: Option<u64>) -> Option<ContextOverflow> {
        Some(ContextOverflow::new(limit, requested))
    }

    #[test]
    fn each_server_context_rejection_is_classified_with_and_without_numbers() {
        // (server, status, body, the numbers it carries)
        let cases: Vec<(&str, u16, &str, Option<ContextOverflow>)> = vec![
            (
                "llama.cpp, numbers in the message",
                400,
                r#"{"error":{"code":400,"message":"request (5000 tokens) exceeds the available context size (4096 tokens), try increasing it","type":"exceed_context_size_error","n_prompt_tokens":5000,"n_ctx":4096}}"#,
                overflow(Some(4096), Some(5000)),
            ),
            (
                "llama.cpp, input form",
                400,
                r#"{"error":{"code":400,"message":"input (5000 tokens) is larger than the max context size (4096 tokens). skipping","type":"exceed_context_size_error"}}"#,
                overflow(Some(4096), Some(5000)),
            ),
            (
                "llama.cpp, numbers only in the JSON fields",
                400,
                r#"{"error":{"code":400,"message":"the request exceeds the available context size, try increasing it","type":"exceed_context_size_error"},"n_prompt_tokens":5000,"n_ctx":4096}"#,
                overflow(Some(4096), Some(5000)),
            ),
            (
                "llama.cpp, no numbers",
                400,
                r#"{"error":{"code":400,"message":"the request exceeds the available context size, try increasing it","type":"exceed_context_size_error"}}"#,
                overflow(None, None),
            ),
            (
                "vLLM, prompt form",
                400,
                r#"{"error":{"message":"This model's maximum context length is 4096 tokens. However, your prompt contains 5000 input tokens, which exceeds this limit even without any output tokens. Please reduce the length of the input prompt.","type":"BadRequestError","code":400}}"#,
                overflow(Some(4096), Some(5000)),
            ),
            (
                "vLLM, at least",
                400,
                r#"{"error":{"message":"This model's maximum context length is 4096 tokens. However, your prompt contains at least 4097 input tokens, which exceeds this limit even without any output tokens."}}"#,
                overflow(Some(4096), Some(4097)),
            ),
            (
                "vLLM, request form",
                400,
                r#"{"object":"error","message":"This model's maximum context length is 4096 tokens. However, your request has 5000 input tokens. Please reduce the length of the input messages.","type":"BadRequestError","code":400}"#,
                overflow(Some(4096), Some(5000)),
            ),
            (
                "vLLM, completion form",
                400,
                r#"{"error":{"message":"This model's maximum context length is 4096 tokens. However, you requested 5100 tokens (5000 in the messages, 100 in the completion)."}}"#,
                overflow(Some(4096), Some(5100)),
            ),
            (
                "vLLM, no numbers",
                400,
                r#"{"error":{"message":"This model's maximum context length is exceeded"}}"#,
                overflow(None, None),
            ),
            (
                "SGLang",
                400,
                r#"{"object":"error","message":"Requested token count exceeds the model's maximum context length. This model's maximum context length is 4096 tokens on this server. You requested a total of 5100 tokens: 5000 tokens from the input messages and 100 tokens for the completion. Please reduce the number of tokens in the input messages or the completion to fit within the limit.","type":"BadRequestError","code":400}"#,
                overflow(Some(4096), Some(5100)),
            ),
            (
                "SGLang, input form",
                400,
                "Input length (5000 tokens) exceeds the maximum allowed length (4096 tokens). This model's maximum context length is 4096 tokens on this server. ",
                overflow(Some(4096), Some(5000)),
            ),
            (
                "TGI",
                422,
                r#"{"error":"Input validation error: `inputs` must have less than 4096 tokens. Given: 5000","error_type":"validation"}"#,
                overflow(Some(4096), Some(5000)),
            ),
            (
                "TGI, total form",
                422,
                r#"{"error":"Input validation error: `inputs` tokens + `max_new_tokens` must be <= 4096. Given: 5000 `inputs` tokens and 100 `max_new_tokens`","error_type":"validation"}"#,
                overflow(Some(4096), Some(5000)),
            ),
            (
                "LiteLLM",
                400,
                r#"{"error":{"message":"litellm.ContextWindowExceededError: ContextWindowExceededError: OpenAIException - Input tokens exceed the configured limit","type":"invalid_request_error","code":"400"}}"#,
                overflow(None, None),
            ),
            (
                "OpenAI code",
                400,
                r#"{"error":{"message":"too long","code":"context_length_exceeded"}}"#,
                overflow(None, None),
            ),
        ];
        for (server, status, body, want) in cases {
            assert_eq!(rejected(status, body).context_overflow(), want, "{server}");
        }
    }

    #[test]
    fn a_status_that_is_not_an_overflow_is_not_classified() {
        for (status, body) in [
            (400, r#"{"error":{"message":"unknown parameter: foo"}}"#),
            (400, ""),
            (500, "This model's maximum context length is 4096 tokens."),
            (404, "This model's maximum context length is 4096 tokens."),
            (
                422,
                r#"{"error":"Template error: missing variable","error_type":"template"}"#,
            ),
            (
                429,
                "the request exceeds the available context size, try increasing it",
            ),
        ] {
            assert_eq!(
                rejected(status, body).context_overflow(),
                None,
                "{status} {body}"
            );
        }
        let unauthorized = ClientError::unauthorized("http://h:1", "m", 401, false);
        assert_eq!(unauthorized.context_overflow(), None);
    }

    #[test]
    fn a_413_is_classified_and_kind_does_not_change() {
        let error = rejected(413, "This model's maximum context length is 8192 tokens.");
        assert_eq!(error.context_overflow(), overflow(Some(8192), None));
        assert_eq!(error.kind(), ErrorKind::Server);
    }

    #[test]
    fn hostile_numbers_in_a_rejection_do_not_panic_or_parse() {
        for body in [
            "This model's maximum context length is 99999999999999999999999 tokens.",
            "This model's maximum context length is -5 tokens. your request has abc",
            "This model's maximum context length is",
            "n_ctx",
        ] {
            let found = rejected(400, body).context_overflow();
            if let Some(found) = found {
                assert_eq!(found.limit, None, "{body}");
                assert_eq!(found.requested, None, "{body}");
            }
        }
    }

    #[test]
    fn context_overflow_serializes_with_its_field_names() {
        let value = ContextOverflow::new(Some(4096), None);
        let json = serde_json::to_string(&value).expect("serialize");
        assert_eq!(json, r#"{"limit":4096,"requested":null}"#);
        let back: ContextOverflow = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back, value);
    }
}
