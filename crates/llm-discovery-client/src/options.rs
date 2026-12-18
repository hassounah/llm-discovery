//! Client options (validated in `build()`) and the protocol choice.

use std::fmt;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Duration;

use rustls_pki_types::CertificateDer;
use rustls_pki_types::pem::PemObject;
use serde::{Deserialize, Serialize};

use crate::error::ClientError;

const MIB: usize = 1024 * 1024;
/// The cap on a CA file or PEM blob.
const MAX_CA_BYTES: usize = MIB;
const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const DEFAULT_FIRST_BYTE_TIMEOUT: Duration = Duration::from_secs(600);
const DEFAULT_STREAM_IDLE_TIMEOUT: Duration = Duration::from_secs(300);
const DEFAULT_MAX_BYTES: usize = 32 * MIB;

/// Which wire protocol to speak.
///
/// The serde names are `auto`, `openai_compatible` and `ollama_native`. They are pinned: a stored
/// session file carries them.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum Protocol {
    /// Choose from the provider: Ollama native for Ollama, OpenAI-compatible otherwise.
    #[default]
    #[serde(rename = "auto")]
    Auto,
    /// The OpenAI-compatible `/v1` API.
    #[serde(rename = "openai_compatible")]
    OpenAiCompatible,
    /// Ollama's native `/api` API.
    #[serde(rename = "ollama_native")]
    OllamaNative,
}

impl fmt::Display for Protocol {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Auto => "automatic",
            Self::OpenAiCompatible => "OpenAI-compatible",
            Self::OllamaNative => "Ollama native",
        })
    }
}

/// Settings for the client factories. Build one with [`ClientOptions::builder`]; `default()` is the
/// same as a builder with no settings.
///
/// Every phase is timed by default. With `first_byte_timeout(None)` and `stream_idle_timeout(None)` a
/// stalled server can hold the connection forever. There is no address, scope or proxy option: the
/// client connects to whatever the record names, and never uses ambient proxy settings.
#[derive(Clone)]
pub struct ClientOptions {
    pub(crate) ca: Vec<CertificateDer<'static>>,
    pub(crate) accept_invalid_certs: bool,
    pub(crate) send_key_over_unverified_tls: bool,
    pub(crate) protocol: Protocol,
    pub(crate) connect_timeout: Duration,
    pub(crate) first_byte_timeout: Option<Duration>,
    pub(crate) stream_idle_timeout: Option<Duration>,
    pub(crate) request_timeout: Option<Duration>,
    pub(crate) max_response_bytes: usize,
    pub(crate) max_stream_bytes: usize,
    pub(crate) user_agent: String,
    pub(crate) backend_logs: bool,
}

impl Default for ClientOptions {
    fn default() -> Self {
        Self {
            ca: Vec::new(),
            accept_invalid_certs: false,
            send_key_over_unverified_tls: false,
            protocol: Protocol::Auto,
            connect_timeout: DEFAULT_CONNECT_TIMEOUT,
            first_byte_timeout: Some(DEFAULT_FIRST_BYTE_TIMEOUT),
            stream_idle_timeout: Some(DEFAULT_STREAM_IDLE_TIMEOUT),
            request_timeout: None,
            max_response_bytes: DEFAULT_MAX_BYTES,
            max_stream_bytes: DEFAULT_MAX_BYTES,
            user_agent: default_user_agent(),
            backend_logs: false,
        }
    }
}

impl fmt::Debug for ClientOptions {
    /// Prints every setting except the CA certificates, which show only as a count.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ClientOptions")
            .field("ca_certificates", &self.ca.len())
            .field("accept_invalid_certs", &self.accept_invalid_certs)
            .field(
                "send_key_over_unverified_tls",
                &self.send_key_over_unverified_tls,
            )
            .field("protocol", &self.protocol)
            .field("connect_timeout", &self.connect_timeout)
            .field("first_byte_timeout", &self.first_byte_timeout)
            .field("stream_idle_timeout", &self.stream_idle_timeout)
            .field("request_timeout", &self.request_timeout)
            .field("max_response_bytes", &self.max_response_bytes)
            .field("max_stream_bytes", &self.max_stream_bytes)
            .field("user_agent", &self.user_agent)
            .field("backend_logs", &self.backend_logs)
            .finish()
    }
}

impl ClientOptions {
    /// Starts a builder with the defaults.
    #[must_use]
    pub fn builder() -> ClientOptionsBuilder {
        ClientOptionsBuilder::default()
    }
}

fn default_user_agent() -> String {
    format!("llm-discovery-client/{}", env!("CARGO_PKG_VERSION"))
}

/// Builds [`ClientOptions`]. Nothing is checked until [`build`](Self::build).
#[derive(Default)]
pub struct ClientOptionsBuilder {
    ca_file: Option<PathBuf>,
    ca_pem: Option<Vec<u8>>,
    accept_invalid_certs: bool,
    send_key_over_unverified_tls: bool,
    protocol: Protocol,
    connect_timeout: Option<Duration>,
    first_byte_timeout: Option<Option<Duration>>,
    stream_idle_timeout: Option<Option<Duration>>,
    request_timeout: Option<Duration>,
    max_response_bytes: Option<usize>,
    max_stream_bytes: Option<usize>,
    user_agent: Option<String>,
    backend_logs: bool,
}

impl fmt::Debug for ClientOptionsBuilder {
    /// Prints every setting except the contents of `ca_pem`, which show only as a byte count.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ClientOptionsBuilder")
            .field("ca_file", &self.ca_file)
            .field(
                "ca_pem",
                &self.ca_pem.as_ref().map(|b| format!("<{} bytes>", b.len())),
            )
            .field("accept_invalid_certs", &self.accept_invalid_certs)
            .field(
                "send_key_over_unverified_tls",
                &self.send_key_over_unverified_tls,
            )
            .field("protocol", &self.protocol)
            .field("connect_timeout", &self.connect_timeout)
            .field("first_byte_timeout", &self.first_byte_timeout)
            .field("stream_idle_timeout", &self.stream_idle_timeout)
            .field("request_timeout", &self.request_timeout)
            .field("max_response_bytes", &self.max_response_bytes)
            .field("max_stream_bytes", &self.max_stream_bytes)
            .field("user_agent", &self.user_agent)
            .field("backend_logs", &self.backend_logs)
            .finish()
    }
}

impl ClientOptionsBuilder {
    /// Trusts the certificates in a PEM file, in addition to the built-in roots.
    ///
    /// The file is read in [`build`](Self::build), capped at 1 MiB. Only `CERTIFICATE` blocks are
    /// used; a file with none is an error.
    #[must_use]
    pub fn ca_file(mut self, path: impl Into<PathBuf>) -> Self {
        self.ca_file = Some(path.into());
        self
    }

    /// Trusts the certificates in PEM text, in addition to the built-in roots (1 MiB cap).
    #[must_use]
    pub fn ca_pem(mut self, pem: impl Into<Vec<u8>>) -> Self {
        self.ca_pem = Some(pem.into());
        self
    }

    /// Skips certificate verification. Sending an API key then fails with `KeyOverUnverifiedTls`
    /// unless [`send_key_over_unverified_tls`](Self::send_key_over_unverified_tls) is also set.
    #[must_use]
    pub fn accept_invalid_certs(mut self, yes: bool) -> Self {
        self.accept_invalid_certs = yes;
        self
    }

    /// Allows an API key to be sent although certificate verification is off.
    #[must_use]
    pub fn send_key_over_unverified_tls(mut self, yes: bool) -> Self {
        self.send_key_over_unverified_tls = yes;
        self
    }

    /// Overrides the protocol choice. Default [`Protocol::Auto`].
    #[must_use]
    pub fn protocol(mut self, p: Protocol) -> Self {
        self.protocol = p;
        self
    }

    /// The limit for the TCP connect and TLS handshake. Default 10 s.
    #[must_use]
    pub fn connect_timeout(mut self, d: Duration) -> Self {
        self.connect_timeout = Some(d);
        self
    }

    /// The time from sending the request to the first byte of the reply, for unary calls and streams.
    /// Default `Some(600 s)`. `None` disables it, so a stalled server can hold the connection forever.
    #[must_use]
    pub fn first_byte_timeout(mut self, d: Option<Duration>) -> Self {
        self.first_byte_timeout = Some(d);
        self
    }

    /// The gap between two body chunks after the first. Default `Some(300 s)`. `None` disables it, so a server that stops mid-reply can hold the connection forever.
    #[must_use]
    pub fn stream_idle_timeout(mut self, d: Option<Duration>) -> Self {
        self.stream_idle_timeout = Some(d);
        self
    }

    /// An optional total deadline per call. Default `None`.
    #[must_use]
    pub fn request_timeout(mut self, d: Option<Duration>) -> Self {
        self.request_timeout = d;
        self
    }

    /// The cap on a unary reply body. Default 32 MiB.
    ///
    /// The cap counts bytes on the wire. A tool call's arguments are held parsed, and parsed JSON takes
    /// many times the memory of its text (a long array of small numbers is the worst case, around 16 times),
    /// in more than one copy while the reply is built. Size this cap, and `max_stream_bytes`, for the memory
    /// you can spare for a reply from a server you do not trust, not for the size of a normal reply.
    ///
    /// [`probe_models`](crate::EndpointClient::probe_models) hands this cap to the core's probe, which
    /// needs at least 64 KiB per body and reads at most 4 MiB: a value outside that range is clamped for the
    /// probe (the connect timeout, 50 ms to 30 s, and the request timeout, 100 ms to 120 s, are clamped to
    /// the core's ranges the same way). Calls through the chat and embedding clients use the value as
    /// given.
    #[must_use]
    pub fn max_response_bytes(mut self, n: usize) -> Self {
        self.max_response_bytes = Some(n);
        self
    }

    /// The cap on a whole stream. Default 32 MiB.
    ///
    /// Like [`max_response_bytes`](Self::max_response_bytes) it counts wire bytes; the parsed tool-call
    /// arguments of the final reply take many times that in memory (up to about 16 times), so lower it
    /// when the server is not trusted.
    #[must_use]
    pub fn max_stream_bytes(mut self, n: usize) -> Self {
        self.max_stream_bytes = Some(n);
        self
    }

    /// The `User-Agent` header. Default `llm-discovery-client/<version>`.
    #[must_use]
    pub fn user_agent(mut self, ua: impl Into<String>) -> Self {
        self.user_agent = Some(ua.into());
        self
    }

    /// Lets the HTTP and model library behind the client write its own log records to your `tracing`
    /// subscriber. Default `false`: they are dropped.
    ///
    /// **Why it is off.** That library logs what the server sent, word for word, before this crate can
    /// scrub it: the message of an error the server sends in the middle of a stream, a finish reason it does
    /// not know, the ids of tool calls, the id and model of a reply. A server, or a gateway in front of one,
    /// can put your API key in such text (a message like "invalid key sk-..."), and can put control
    /// characters in it that a terminal or a log viewer acts on. The errors you get back are scrubbed; those
    /// records are not, and they are written at `WARN` and `INFO`, which most applications keep.
    ///
    /// **What you still get with it off.** This crate's own records: the operation, origin, model,
    /// protocol, status and latency of each call, at `DEBUG`, including the transport's request records.
    /// They hold no key, no body and no server text.
    ///
    /// **What else is dropped.** The library also reads the reply body, and the records of the HTTP
    /// libraries underneath it (hyper, reqwest) that are emitted during that read are dropped with its own.
    /// Turning the option on brings them back, with the same caveat: use it only against servers you trust.
    ///
    /// **When to turn it on.** To debug a call against a server you trust, in a log that you treat as
    /// secret. The library's records carry whole request and reply bodies at `TRACE`, so filter its
    /// targets to the level you need (the README's "Security" section names them and gives a filter), and
    /// never leave this on in production against a server you do not run.
    #[must_use]
    pub fn backend_logs(mut self, yes: bool) -> Self {
        self.backend_logs = yes;
        self
    }

    /// Checks every setting and reads the CA file.
    ///
    /// # Errors
    ///
    /// [`ClientError::Options`] naming the first invalid option: a `user_agent` that is empty or not
    /// printable ASCII, a zero limit or timeout, or a CA file or PEM that is unreadable, over 1 MiB, or
    /// holds no valid certificate.
    pub fn build(self) -> Result<ClientOptions, ClientError> {
        let defaults = ClientOptions::default();
        let connect_timeout = self.connect_timeout.unwrap_or(defaults.connect_timeout);
        let first_byte_timeout = self
            .first_byte_timeout
            .unwrap_or(defaults.first_byte_timeout);
        let stream_idle_timeout = self
            .stream_idle_timeout
            .unwrap_or(defaults.stream_idle_timeout);
        let max_response_bytes = self
            .max_response_bytes
            .unwrap_or(defaults.max_response_bytes);
        let max_stream_bytes = self.max_stream_bytes.unwrap_or(defaults.max_stream_bytes);
        let user_agent = self.user_agent.unwrap_or(defaults.user_agent);

        non_zero_duration("connect_timeout", Some(connect_timeout))?;
        non_zero_duration("first_byte_timeout", first_byte_timeout)?;
        non_zero_duration("stream_idle_timeout", stream_idle_timeout)?;
        non_zero_duration("request_timeout", self.request_timeout)?;
        non_zero_bytes("max_response_bytes", max_response_bytes)?;
        non_zero_bytes("max_stream_bytes", max_stream_bytes)?;
        validate_user_agent(&user_agent)?;

        let mut ca = Vec::new();
        if let Some(path) = &self.ca_file {
            ca.extend(load_ca_file(path)?);
        }
        if let Some(pem) = &self.ca_pem {
            ca.extend(parse_ca_pem("ca_pem", pem)?);
        }

        Ok(ClientOptions {
            ca,
            accept_invalid_certs: self.accept_invalid_certs,
            send_key_over_unverified_tls: self.send_key_over_unverified_tls,
            protocol: self.protocol,
            connect_timeout,
            first_byte_timeout,
            stream_idle_timeout,
            request_timeout: self.request_timeout,
            max_response_bytes,
            max_stream_bytes,
            user_agent,
            backend_logs: self.backend_logs,
        })
    }
}

fn invalid(option: &'static str, reason: impl Into<String>) -> ClientError {
    ClientError::options(option, &reason.into())
}

fn non_zero_duration(option: &'static str, d: Option<Duration>) -> Result<(), ClientError> {
    match d {
        Some(d) if d.is_zero() => Err(invalid(option, "must not be zero; use None to disable it")),
        _ => Ok(()),
    }
}

fn non_zero_bytes(option: &'static str, n: usize) -> Result<(), ClientError> {
    if n == 0 {
        Err(invalid(option, "must not be zero"))
    } else {
        Ok(())
    }
}

/// A user agent must be non-empty printable ASCII: no CR, LF, NUL, tab or other controls.
fn validate_user_agent(ua: &str) -> Result<(), ClientError> {
    if ua.is_empty() {
        return Err(invalid("user_agent", "must not be empty"));
    }
    if !ua.bytes().all(|b| (0x20..=0x7e).contains(&b)) {
        return Err(invalid(
            "user_agent",
            "must be printable ASCII (0x20..=0x7E) with no control characters",
        ));
    }
    Ok(())
}

/// Reads a regular CA file of at most 1 MiB and returns its certificates.
fn load_ca_file(path: &Path) -> Result<Vec<CertificateDer<'static>>, ClientError> {
    let io_err =
        |e: std::io::Error| invalid("ca_file", format!("{}: {}", path.display(), e.kind()));
    if !std::fs::metadata(path).map_err(io_err)?.is_file() {
        return Err(invalid(
            "ca_file",
            format!("{}: not a regular file", path.display()),
        ));
    }
    let file = File::open(path).map_err(io_err)?;
    let mut bytes = Vec::new();
    file.take(MAX_CA_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(io_err)?;
    parse_ca_pem("ca_file", &bytes)
}

/// Keeps only `CERTIFICATE` PEM blocks. Zero certificates, a malformed one or more than 1 MiB is an error.
fn parse_ca_pem(
    option: &'static str,
    pem: &[u8],
) -> Result<Vec<CertificateDer<'static>>, ClientError> {
    if pem.len() > MAX_CA_BYTES {
        return Err(invalid(option, "larger than 1 MiB"));
    }
    let certs = CertificateDer::pem_slice_iter(pem)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| invalid(option, "not valid PEM certificates"))?;
    if certs.is_empty() {
        return Err(invalid(option, "contains no certificate"));
    }
    Ok(certs)
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use super::*;

    #[test]
    fn protocol_round_trips_with_pinned_wire_names() {
        for (protocol, name) in [
            (Protocol::Auto, "\"auto\""),
            (Protocol::OpenAiCompatible, "\"openai_compatible\""),
            (Protocol::OllamaNative, "\"ollama_native\""),
        ] {
            assert_eq!(serde_json::to_string(&protocol).unwrap(), name);
            assert_eq!(serde_json::from_str::<Protocol>(name).unwrap(), protocol);
        }
        assert!(serde_json::from_str::<Protocol>("\"open_ai_compatible\"").is_err());
    }

    fn pem() -> Vec<u8> {
        // A well-formed PEM certificate block (the bytes need only be valid base64; the
        // PEM layer does not parse X.509).
        b"-----BEGIN CERTIFICATE-----\nMIIBAAECAwQFBgc=\n-----END CERTIFICATE-----\n".to_vec()
    }

    fn option_of(e: ClientError) -> &'static str {
        match e {
            ClientError::Options { option, .. } => option,
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn defaults_match_the_design() {
        let o = ClientOptions::default();
        assert_eq!(o.connect_timeout, Duration::from_secs(10));
        assert_eq!(o.first_byte_timeout, Some(Duration::from_secs(600)));
        assert_eq!(o.stream_idle_timeout, Some(Duration::from_secs(300)));
        assert_eq!(o.request_timeout, None);
        assert_eq!(o.max_response_bytes, 32 * MIB);
        assert_eq!(o.max_stream_bytes, 32 * MIB);
        assert_eq!(o.protocol, Protocol::Auto);
        assert!(!o.accept_invalid_certs && !o.send_key_over_unverified_tls);
        assert!(o.ca.is_empty());
        assert!(o.user_agent.starts_with("llm-discovery-client/"));
        assert!(
            !o.backend_logs,
            "the backend library's records are off by default"
        );
    }

    #[test]
    fn backend_logs_is_off_until_asked_for_and_shows_in_debug() {
        let on = ClientOptions::builder().backend_logs(true).build().unwrap();
        assert!(on.backend_logs);
        assert!(format!("{on:?}").contains("backend_logs: true"));
        let builder = ClientOptions::builder().backend_logs(true);
        assert!(format!("{builder:?}").contains("backend_logs: true"));
        let off = ClientOptions::builder()
            .backend_logs(true)
            .backend_logs(false);
        assert!(!off.build().unwrap().backend_logs);
    }

    #[test]
    fn default_equals_an_empty_builder() {
        let built = ClientOptions::builder().build().unwrap();
        assert_eq!(
            format!("{built:?}"),
            format!("{:?}", ClientOptions::default())
        );
        assert_eq!(built.user_agent, ClientOptions::default().user_agent);
    }

    #[test]
    fn setters_take_effect_and_none_disables_timers() {
        let o = ClientOptions::builder()
            .protocol(Protocol::OllamaNative)
            .connect_timeout(Duration::from_secs(1))
            .first_byte_timeout(None)
            .stream_idle_timeout(Some(Duration::from_secs(2)))
            .request_timeout(Some(Duration::from_secs(3)))
            .max_response_bytes(10)
            .max_stream_bytes(20)
            .accept_invalid_certs(true)
            .send_key_over_unverified_tls(true)
            .user_agent("tui/1")
            .build()
            .unwrap();
        assert_eq!(o.protocol, Protocol::OllamaNative);
        assert_eq!(o.connect_timeout, Duration::from_secs(1));
        assert_eq!(o.first_byte_timeout, None);
        assert_eq!(o.stream_idle_timeout, Some(Duration::from_secs(2)));
        assert_eq!(o.request_timeout, Some(Duration::from_secs(3)));
        assert_eq!((o.max_response_bytes, o.max_stream_bytes), (10, 20));
        assert!(o.accept_invalid_certs && o.send_key_over_unverified_tls);
        assert_eq!(o.user_agent, "tui/1");
    }

    #[test]
    fn zero_limits_and_timeouts_are_rejected_by_name() {
        let cases: Vec<(&str, ClientOptionsBuilder)> = vec![
            (
                "connect_timeout",
                ClientOptions::builder().connect_timeout(Duration::ZERO),
            ),
            (
                "first_byte_timeout",
                ClientOptions::builder().first_byte_timeout(Some(Duration::ZERO)),
            ),
            (
                "stream_idle_timeout",
                ClientOptions::builder().stream_idle_timeout(Some(Duration::ZERO)),
            ),
            (
                "request_timeout",
                ClientOptions::builder().request_timeout(Some(Duration::ZERO)),
            ),
            (
                "max_response_bytes",
                ClientOptions::builder().max_response_bytes(0),
            ),
            (
                "max_stream_bytes",
                ClientOptions::builder().max_stream_bytes(0),
            ),
        ];
        for (name, builder) in cases {
            assert_eq!(option_of(builder.build().unwrap_err()), name);
        }
    }

    #[test]
    fn user_agent_must_be_printable_ascii() {
        for bad in ["", "a\nb", "a\r\nX-Evil: 1", "a\0b", "a\tb", "caf\u{e9}"] {
            let e = ClientOptions::builder()
                .user_agent(bad)
                .build()
                .unwrap_err();
            assert_eq!(option_of(e), "user_agent", "{bad:?}");
        }
        assert!(
            ClientOptions::builder()
                .user_agent("my app/1.0 (x)")
                .build()
                .is_ok()
        );
    }

    #[test]
    fn error_display_names_the_option() {
        let e = ClientOptions::builder()
            .max_stream_bytes(0)
            .build()
            .unwrap_err();
        assert_eq!(
            e.to_string(),
            "invalid option max_stream_bytes: must not be zero"
        );
    }

    #[test]
    fn ca_pem_is_parsed_and_debug_hides_bytes() {
        let b = ClientOptions::builder().ca_pem(pem());
        assert!(format!("{b:?}").contains("<"));
        assert!(!format!("{b:?}").contains("MIIB"));
        let o = b.build().unwrap();
        assert_eq!(o.ca.len(), 1);
        assert!(format!("{o:?}").contains("ca_certificates: 1"));
        assert!(!format!("{o:?}").contains("MIIB"));
    }

    #[test]
    fn ca_pem_rejects_empty_garbage_and_oversize() {
        for bad in [
            b"".to_vec(),
            b"not a certificate".to_vec(),
            b"-----BEGIN CERTIFICATE-----\n!!\n-----END CERTIFICATE-----\n".to_vec(),
        ] {
            let e = ClientOptions::builder().ca_pem(bad).build().unwrap_err();
            assert_eq!(option_of(e), "ca_pem");
        }
        let e = ClientOptions::builder()
            .ca_pem(vec![b'x'; MAX_CA_BYTES + 1])
            .build()
            .unwrap_err();
        assert!(e.to_string().contains("larger than 1 MiB"));
    }

    #[test]
    fn ca_file_is_read_in_build() {
        let dir = std::env::temp_dir().join(format!("llmdc-ca-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let good = dir.join("ca.pem");
        File::create(&good).unwrap().write_all(&pem()).unwrap();
        let builder = ClientOptions::builder().ca_file(&good);
        assert_eq!(builder.build().unwrap().ca.len(), 1);

        let big = dir.join("big.pem");
        File::create(&big)
            .unwrap()
            .write_all(&vec![b'x'; MAX_CA_BYTES + 1])
            .unwrap();
        let e = ClientOptions::builder().ca_file(&big).build().unwrap_err();
        assert_eq!(option_of(e), "ca_file");

        let missing = ClientOptions::builder()
            .ca_file(dir.join("nope.pem"))
            .build()
            .unwrap_err();
        assert_eq!(option_of(missing), "ca_file");
        let not_file = ClientOptions::builder().ca_file(&dir).build().unwrap_err();
        assert!(not_file.to_string().contains("not a regular file"));

        // File and PEM are combined.
        let both = ClientOptions::builder()
            .ca_file(&good)
            .ca_pem(pem())
            .build()
            .unwrap();
        assert_eq!(both.ca.len(), 2);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn protocol_display_and_default() {
        assert_eq!(Protocol::default(), Protocol::Auto);
        assert_eq!(Protocol::Auto.to_string(), "automatic");
        assert_eq!(Protocol::OpenAiCompatible.to_string(), "OpenAI-compatible");
        assert_eq!(Protocol::OllamaNative.to_string(), "Ollama native");
    }
}
