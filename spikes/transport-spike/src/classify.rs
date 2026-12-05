//! `FetchError` and the `source()`-chain classifier (property 3).

use std::error::Error;
use std::fmt;
use std::io;

use rustls::CertificateError;

/// Why a connect failed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ConnectKind {
    /// Connection refused.
    Refused,
    /// Network or host unreachable.
    Unreachable,
    /// Connect timed out.
    TimedOut,
    /// Anything else, including an unpinned host (fail closed).
    Other,
}

/// Why a TLS handshake failed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TlsFailure {
    /// The chain does not lead to a trusted root.
    UnknownIssuer,
    /// The certificate is not valid for the requested name.
    NameMismatch,
    /// The certificate has expired.
    Expired,
    /// Anything else. Contains server-controlled text; capped at 256 bytes here and sanitized in
    /// the real library.
    Other(String),
}

/// Transport-level failure classes (TRD 3.6.7).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FetchError {
    /// Could not connect.
    Connect(ConnectKind),
    /// TLS failure.
    Tls(TlsFailure),
    /// Parse error, EOF or reset before headers, truncated body.
    Protocol,
    /// The per-request deadline expired.
    Timeout,
    /// The body exceeded its cap.
    BodyTooLarge,
    /// Out of file descriptors.
    Emfile,
    /// A redirect was refused.
    Redirect,
    /// Unclassified.
    Other(String),
}

impl FetchError {
    /// A stable short name used by the classification table.
    pub fn kind(&self) -> &'static str {
        match self {
            FetchError::Connect(ConnectKind::Refused) => "connect-refused",
            FetchError::Connect(ConnectKind::Unreachable) => "connect-unreachable",
            FetchError::Connect(ConnectKind::TimedOut) => "connect-timed-out",
            FetchError::Connect(ConnectKind::Other) => "connect-other",
            FetchError::Tls(TlsFailure::UnknownIssuer) => "tls-unknown-issuer",
            FetchError::Tls(TlsFailure::NameMismatch) => "tls-name-mismatch",
            FetchError::Tls(TlsFailure::Expired) => "tls-expired",
            FetchError::Tls(TlsFailure::Other(_)) => "tls-other",
            FetchError::Protocol => "protocol",
            FetchError::Timeout => "timeout",
            FetchError::BodyTooLarge => "body-too-large",
            FetchError::Emfile => "emfile",
            FetchError::Redirect => "redirect",
            FetchError::Other(_) => "other",
        }
    }
}

impl fmt::Display for FetchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.kind())
    }
}

impl Error for FetchError {}

/// Marker error returned by the pinning resolver for a name that is not in the pin map.
#[derive(Debug)]
pub struct UnpinnedHost(pub String);

impl fmt::Display for UnpinnedHost {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "host {:?} is not in the pin map", self.0)
    }
}

impl Error for UnpinnedHost {}

#[derive(Default)]
struct Findings {
    emfile: bool,
    tls: Option<TlsFailure>,
    unpinned: bool,
    io_kind: Option<io::ErrorKind>,
    hyper_protocol: bool,
}

const EMFILE_CODES: &[i32] = &[
    24,    // EMFILE (Linux, macOS)
    23,    // ENFILE (Linux, macOS)
    10024, // WSAEMFILE (Windows)
];

fn inspect(e: &(dyn Error + 'static), f: &mut Findings) {
    if let Some(io_err) = e.downcast_ref::<io::Error>() {
        if io_err
            .raw_os_error()
            .is_some_and(|c| EMFILE_CODES.contains(&c))
        {
            f.emfile = true;
        }
        f.io_kind.get_or_insert(io_err.kind());
        // `io::Error::source()` skips the wrapped error, so descend explicitly.
        if let Some(inner) = io_err.get_ref() {
            walk(inner as &(dyn Error + 'static), f);
        }
    } else if let Some(tls) = e.downcast_ref::<rustls::Error>() {
        f.tls.get_or_insert_with(|| classify_rustls(tls));
    } else if let Some(h) = e.downcast_ref::<hyper::Error>() {
        if h.is_parse() || h.is_parse_status() || h.is_incomplete_message() || h.is_closed() {
            f.hyper_protocol = true;
        }
    } else if e.downcast_ref::<UnpinnedHost>().is_some() {
        f.unpinned = true;
    }
}

fn walk(e: &(dyn Error + 'static), f: &mut Findings) {
    let mut cur = Some(e);
    while let Some(x) = cur {
        inspect(x, f);
        cur = x.source();
    }
}

fn classify_rustls(e: &rustls::Error) -> TlsFailure {
    match e {
        rustls::Error::InvalidCertificate(c) => match c {
            CertificateError::UnknownIssuer => TlsFailure::UnknownIssuer,
            CertificateError::NotValidForName | CertificateError::NotValidForNameContext { .. } => {
                TlsFailure::NameMismatch
            }
            CertificateError::Expired | CertificateError::ExpiredContext { .. } => {
                TlsFailure::Expired
            }
            other => TlsFailure::Other(cap(format!("{other:?}"))),
        },
        other => TlsFailure::Other(cap(other.to_string())),
    }
}

fn cap(mut s: String) -> String {
    if s.len() > 256 {
        let mut end = 256;
        while !s.is_char_boundary(end) {
            end -= 1;
        }
        s.truncate(end);
    }
    s
}

/// Classify a `reqwest::Error` by walking its `source()` chain.
pub fn classify(err: &reqwest::Error) -> FetchError {
    let mut f = Findings::default();
    walk(err, &mut f);
    if f.emfile {
        return FetchError::Emfile;
    }
    if let Some(t) = f.tls {
        return FetchError::Tls(t);
    }
    if f.unpinned {
        return FetchError::Connect(ConnectKind::Other);
    }
    if err.is_timeout() {
        return if err.is_connect() {
            FetchError::Connect(ConnectKind::TimedOut)
        } else {
            FetchError::Timeout
        };
    }
    if err.is_connect() {
        return FetchError::Connect(match f.io_kind {
            Some(io::ErrorKind::ConnectionRefused) => ConnectKind::Refused,
            Some(io::ErrorKind::NetworkUnreachable | io::ErrorKind::HostUnreachable) => {
                ConnectKind::Unreachable
            }
            Some(io::ErrorKind::TimedOut) => ConnectKind::TimedOut,
            _ => ConnectKind::Other,
        });
    }
    if f.hyper_protocol
        || matches!(
            f.io_kind,
            Some(
                io::ErrorKind::ConnectionReset
                    | io::ErrorKind::UnexpectedEof
                    | io::ErrorKind::BrokenPipe
                    | io::ErrorKind::ConnectionAborted
            )
        )
    {
        return FetchError::Protocol;
    }
    // `reqwest::Error::is_body()` / `is_decode()` after a truncated body surface as hyper errors above.
    FetchError::Other(cap(err.to_string()))
}

/// One row of the classification table.
pub struct Expect {
    /// Harness behaviour name.
    pub case: &'static str,
    /// Expected `FetchError::kind()` on every OS.
    pub expected: &'static str,
    /// Additional kinds tolerated on Windows (measured variance).
    pub windows_also: &'static [&'static str],
}

/// The classification table: expected outcome per harness behaviour, with the Windows allowed-variance
/// column measured by CI run (see the Gate 0 outcome).
pub const TABLE: &[Expect] = &[
    Expect {
        case: "accept_never_answer",
        expected: "timeout",
        windows_also: &[],
    },
    Expect {
        case: "close_immediately",
        expected: "protocol",
        windows_also: &[],
    },
    Expect {
        case: "garbage",
        expected: "protocol",
        windows_also: &[],
    },
    Expect {
        case: "tls_bytes_on_plain",
        expected: "protocol",
        windows_also: &[],
    },
    Expect {
        case: "lying_content_length",
        expected: "protocol",
        windows_also: &[],
    },
    Expect {
        case: "truncated_chunked",
        expected: "protocol",
        windows_also: &[],
    },
    Expect {
        case: "huge_header",
        expected: "protocol",
        windows_also: &[],
    },
    // Windows retries a refused loopback connect for about two seconds, so it can race the 2 s
    // client connect timeout (measured: one CI run refused, another timed out).
    Expect {
        case: "refused",
        expected: "connect-refused",
        windows_also: &["connect-timed-out"],
    },
    Expect {
        case: "http400_to_tls_client",
        expected: "tls-other",
        windows_also: &[],
    },
    Expect {
        case: "self_signed",
        expected: "tls-unknown-issuer",
        windows_also: &[],
    },
    Expect {
        case: "name_mismatch",
        expected: "tls-name-mismatch",
        windows_also: &[],
    },
    Expect {
        case: "expired",
        expected: "tls-expired",
        windows_also: &[],
    },
    Expect {
        case: "unpinned_host",
        expected: "connect-other",
        windows_also: &[],
    },
];
