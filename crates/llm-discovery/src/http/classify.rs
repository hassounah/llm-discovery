//! Error classification by walking the `source()` chain (TRD 3.6.7, property 3).

use std::error::Error;
use std::fmt;
use std::io;

use rustls::CertificateError;

use super::transport::{ConnectKind, FetchError, TlsFailure};
use crate::sanitize::sanitize_warning;

/// Marker error returned by the pinning resolver for a name that is not in the pin map.
#[derive(Debug)]
pub(crate) struct UnpinnedHost(pub(crate) String);

impl fmt::Display for UnpinnedHost {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "host {:?} is not in the pin map", self.0)
    }
}

impl Error for UnpinnedHost {}

impl FetchError {
    /// A stable short name, used by the classification table in tests.
    #[cfg(test)]
    pub(crate) fn kind(&self) -> &'static str {
        match self {
            Self::Connect(ConnectKind::Refused) => "connect-refused",
            Self::Connect(ConnectKind::Unreachable) => "connect-unreachable",
            Self::Connect(ConnectKind::TimedOut) => "connect-timed-out",
            Self::Connect(ConnectKind::Other) => "connect-other",
            Self::Tls(TlsFailure::UnknownIssuer) => "tls-unknown-issuer",
            Self::Tls(TlsFailure::NameMismatch) => "tls-name-mismatch",
            Self::Tls(TlsFailure::Expired) => "tls-expired",
            Self::Tls(TlsFailure::Other(_)) => "tls-other",
            Self::Protocol => "protocol",
            Self::Timeout => "timeout",
            Self::BodyTooLarge => "body-too-large",
            Self::BudgetExhausted => "budget-exhausted",
            Self::Emfile => "emfile",
            Self::Redirect => "redirect",
            Self::Other(_) => "other",
        }
    }
}

#[derive(Default)]
struct Findings {
    emfile: bool,
    tls: Option<TlsFailure>,
    unpinned: bool,
    io_kind: Option<io::ErrorKind>,
    hyper_protocol: bool,
}

/// `EMFILE` and `ENFILE` on Linux and macOS, `WSAEMFILE` on Windows.
const EMFILE_CODES: &[i32] = &[24, 23, 10024];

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

/// Server-influenced text (certificate names) is sanitized and capped at 256 bytes (Sec M2).
fn safe(text: &str) -> String {
    sanitize_warning(text).into_owned()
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
            other => TlsFailure::Other(safe(&format!("{other:?}"))),
        },
        other => TlsFailure::Other(safe(&other.to_string())),
    }
}

/// Classifies a `reqwest::Error` by walking its `source()` chain.
pub(crate) fn classify(err: &reqwest::Error) -> FetchError {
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
    FetchError::Other(safe(&err.to_string()).into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rustls_errors_map_to_their_classes() {
        use rustls::Error as E;
        assert_eq!(
            classify_rustls(&E::InvalidCertificate(CertificateError::UnknownIssuer)),
            TlsFailure::UnknownIssuer
        );
        assert_eq!(
            classify_rustls(&E::InvalidCertificate(CertificateError::NotValidForName)),
            TlsFailure::NameMismatch
        );
        assert_eq!(
            classify_rustls(&E::InvalidCertificate(CertificateError::Expired)),
            TlsFailure::Expired
        );
        assert!(matches!(
            classify_rustls(&E::InvalidCertificate(CertificateError::BadSignature)),
            TlsFailure::Other(_)
        ));
        assert!(matches!(
            classify_rustls(&E::DecryptError),
            TlsFailure::Other(_)
        ));
    }

    #[test]
    fn a_hostile_certificate_name_is_sanitized_and_capped() {
        // Server-controlled names reach the reason through `Debug` and `Display`.
        let hostile = format!("\u{1b}[2J\u{202e}{}", "n".repeat(600));
        let e = rustls::Error::General(hostile);
        let TlsFailure::Other(reason) = classify_rustls(&e) else {
            panic!("expected Other")
        };
        assert!(!reason.contains('\u{1b}'), "{reason:?}");
        assert!(!reason.contains('\u{202e}'), "{reason:?}");
        assert!(reason.len() <= 256, "{}", reason.len());
        let name_bytes = format!(
            "{:?}",
            CertificateError::Other(rustls::OtherError(std::sync::Arc::new(UnpinnedHost(
                "\u{1b}evil".into()
            )),))
        );
        let TlsFailure::Other(reason) =
            classify_rustls(&rustls::Error::InvalidCertificate(CertificateError::Other(
                rustls::OtherError(std::sync::Arc::new(UnpinnedHost("\u{1b}evil".into()))),
            )))
        else {
            panic!("expected Other")
        };
        assert!(name_bytes.contains("evil"));
        assert!(!reason.contains('\u{1b}'), "{reason:?}");
    }

    #[test]
    fn kinds_are_stable() {
        assert_eq!(FetchError::Timeout.kind(), "timeout");
        assert_eq!(FetchError::Emfile.kind(), "emfile");
        assert_eq!(FetchError::Redirect.kind(), "redirect");
        assert_eq!(FetchError::BodyTooLarge.kind(), "body-too-large");
        assert_eq!(FetchError::Protocol.kind(), "protocol");
        assert_eq!(
            FetchError::Connect(ConnectKind::Unreachable).kind(),
            "connect-unreachable"
        );
        assert_eq!(FetchError::Other("x".into()).kind(), "other");
        assert_eq!(
            FetchError::Tls(TlsFailure::Other("x".into())).kind(),
            "tls-other"
        );
    }
}
