//! Scan targets, hints and the scope preview.
//!
//! Parsing lives in `parse`, address arithmetic and host iteration in `expand`, the address-class
//! guard in `scope`, local interfaces in `local`, name resolution in `resolve`, and the glue that
//! turns a target list into a scan's hosts in `prepare`.

pub(crate) mod expand;
pub(crate) mod local;
pub(crate) mod parse;
pub(crate) mod prepare;
pub(crate) mod resolve;
pub(crate) mod scope;

use std::fmt;
use std::net::{IpAddr, Ipv4Addr};
use std::str::FromStr;

use ipnet::IpNet;
use serde::{Deserialize, Serialize};
use url::Url;

use crate::error::TargetParseError;
use crate::options::ScanOptions;
use crate::provider::ProviderId;

/// Something to scan: a network, a range, an address or a hostname.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Target {
    /// A CIDR block such as `192.168.1.0/24` or `fd00::/120`.
    Cidr(IpNet),
    /// An inclusive range such as `10.0.0.10-10.0.0.40` (short IPv4 form `10.0.0.10-40` is accepted
    /// when parsing).
    Range {
        /// First address of the range.
        start: IpAddr,
        /// Last address of the range.
        end: IpAddr,
    },
    /// A single address.
    Ip(IpAddr),
    /// A hostname. It is resolved at scan start, and every in-scope A/AAAA answer is scanned.
    Hostname(String),
    /// The networks of this machine's interfaces. Written `@local` or `@localnet` when parsing.
    LocalSubnets,
}

impl Target {
    /// The networks of this machine's interfaces.
    #[must_use]
    pub fn local() -> Self {
        Self::LocalSubnets
    }

    /// Parses a single host: an IP address or a hostname.
    ///
    /// # Errors
    ///
    /// Returns [`TargetParseError`] when the text is neither.
    pub fn host(name_or_ip: &str) -> Result<Self, TargetParseError> {
        match parse::parse_target(name_or_ip)? {
            t @ (Self::Ip(_) | Self::Hostname(_)) => Ok(t),
            other => Err(TargetParseError::BadHostname {
                input: parse::redact(name_or_ip.trim()),
                reason: format!(
                    "expected one address or host name, but this is {}; use Target::from_str for it",
                    other.kind()
                ),
                suggestion: None,
            }),
        }
    }

    /// The number of addresses the target covers, or `None` for hostnames and local subnets.
    ///
    /// IPv4 CIDR blocks shorter than /31 do not count their network and broadcast addresses, and
    /// the scope guard is not applied: this is the size of the target as written.
    #[must_use]
    pub fn host_count(&self) -> Option<u128> {
        expand::target_addrs(self).map(|s| s.len())
    }

    fn kind(&self) -> &'static str {
        match self {
            Self::Cidr(_) => "a CIDR block",
            Self::Range { .. } => "an address range",
            Self::Ip(_) => "an address",
            Self::Hostname(_) => "a host name",
            Self::LocalSubnets => "the local subnets",
        }
    }
}

impl FromStr for Target {
    type Err = TargetParseError;

    /// Accepts `192.168.1.0/24`, `fd00::/120`, `10.0.0.10-10.0.0.40`, `10.0.0.10-40`, an address,
    /// a host name, and `@local` (or `@localnet`).
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        parse::parse_target(s)
    }
}

impl fmt::Display for Target {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cidr(net) => write!(f, "{net}"),
            Self::Range { start, end } => write!(f, "{start}-{end}"),
            Self::Ip(ip) => write!(f, "{ip}"),
            Self::Hostname(name) => f.write_str(name),
            Self::LocalSubnets => f.write_str("@local"),
        }
    }
}

/// A list of targets. Parses `"a, b c"` (comma and/or whitespace separated).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Targets(Vec<Target>);

impl Targets {
    /// Parses a comma and/or whitespace separated list.
    ///
    /// # Errors
    ///
    /// Returns [`TargetParseError::InList`] naming the failing element.
    pub fn parse(s: &str) -> Result<Self, TargetParseError> {
        parse::split_list(s)
            .enumerate()
            .map(|(index, token)| {
                parse::parse_target(token).map_err(|source| TargetParseError::InList {
                    index,
                    token: parse::redact(token),
                    source: Box::new(source),
                })
            })
            .collect::<Result<Vec<_>, _>>()
            .map(Self)
    }

    /// Whether the list is empty. An empty list makes a scan fail with `NoHosts`.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Iterates the targets in order.
    pub fn iter(&self) -> impl Iterator<Item = &Target> {
        self.0.iter()
    }

    /// What a scan with these options would cover, without DNS or network traffic.
    #[must_use]
    pub fn preview(&self, options: &ScanOptions) -> TargetsPreview {
        prepare::preview(self, options)
    }
}

impl FromStr for Targets {
    type Err = TargetParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl From<Target> for Targets {
    fn from(t: Target) -> Self {
        Self(vec![t])
    }
}

impl From<Vec<Target>> for Targets {
    fn from(v: Vec<Target>) -> Self {
        Self(v)
    }
}

impl<const N: usize> From<[Target; N]> for Targets {
    fn from(a: [Target; N]) -> Self {
        Self(Vec::from(a))
    }
}

impl FromIterator<Target> for Targets {
    fn from_iter<T: IntoIterator<Item = Target>>(iter: T) -> Self {
        Self(iter.into_iter().collect())
    }
}

/// What a scan would cover, computed without DNS or network traffic by [`Targets::preview`].
///
/// The counts equal the actual expansion (checked by a property test in step 1.1). The TUI uses
/// this for its scope preview.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TargetsPreview {
    /// Deduplicated in-scope literal hosts.
    pub literal_hosts: u128,
    /// Hostnames that are still unresolved and so not counted in `literal_hosts`.
    pub unresolved_hostnames: Vec<String>,
    /// Local ranges after the /24 clamp.
    pub local_ranges: Vec<IpNet>,
    /// Number of literal addresses dropped by the address-class guard.
    pub out_of_scope: u128,
    /// Whether the literal hosts already exceed `max_hosts`.
    pub exceeds_max_hosts: bool,
}

/// An address together with the hostname it was reached by, when there is one.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct HostRef {
    /// The IP address.
    pub ip: IpAddr,
    /// The hostname the address was resolved from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hostname: Option<String>,
}

impl HostRef {
    // Used by target resolution in plan step 1.1.
    #[allow(dead_code)]
    pub(crate) fn from_ip(ip: IpAddr) -> Self {
        Self { ip, hostname: None }
    }

    /// The placeholder host for an endpoint built from a name that was never resolved: the
    /// unspecified IPv4 address plus the name. Only `DiscoveredEndpoint::new` creates it.
    pub(crate) fn unresolved(name: String) -> Self {
        Self {
            ip: IpAddr::V4(Ipv4Addr::UNSPECIFIED),
            hostname: Some(name),
        }
    }
}

/// A previously known endpoint origin. Never persisted by the library.
///
/// The origin is `scheme://host:port` with no userinfo, query or fragment.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "HintRepr", into = "HintRepr")]
pub struct Hint {
    origin: Url,
    provider: Option<ProviderId>,
}

#[derive(Serialize, Deserialize)]
struct HintRepr {
    origin: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    provider: Option<ProviderId>,
}

impl TryFrom<HintRepr> for Hint {
    type Error = TargetParseError;

    fn try_from(repr: HintRepr) -> Result<Self, Self::Error> {
        let url = Url::parse(&repr.origin).map_err(|e| TargetParseError::InvalidHint {
            input: redact_userinfo(&repr.origin),
            reason: e.to_string(),
        })?;
        let hint = Hint::new(url)?;
        Ok(match repr.provider {
            Some(p) => hint.with_provider(p),
            None => hint,
        })
    }
}

impl From<Hint> for HintRepr {
    fn from(h: Hint) -> Self {
        Self {
            origin: h.origin.as_str().to_owned(),
            provider: h.provider,
        }
    }
}

/// Whether `s` is a URL scheme (`[A-Za-z][A-Za-z0-9+.-]*`).
fn is_scheme(s: &str) -> bool {
    let mut chars = s.chars();
    chars.next().is_some_and(|c| c.is_ascii_alphabetic())
        && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '.' | '-'))
}

/// Replaces everything up to the **last** `@` of `raw` (after an optional scheme) with `***@`.
///
/// This is for error text and logs, so it errs on the side of hiding too much. A password may
/// contain `/`, `?`, `#` or `@` unescaped in a malformed URL, so the authority cannot be found
/// by looking for the first delimiter: everything before the last `@` is treated as userinfo.
/// It works with a scheme (`http://u:p@h`) and without one (`u:p@h:80`).
pub(crate) fn redact_userinfo(raw: &str) -> String {
    let (prefix, rest) = match raw.split_once("://") {
        Some((scheme, rest)) if is_scheme(scheme) => (format!("{scheme}://"), rest),
        _ => (String::new(), raw),
    };
    match rest.rsplit_once('@') {
        Some((_, after)) => format!("{prefix}***@{after}"),
        None => raw.to_owned(),
    }
}

impl Hint {
    /// Builds a hint from an origin URL. A path is normalised to `/`.
    ///
    /// # Errors
    ///
    /// Rejects userinfo, schemes other than http and https, queries and fragments, and URLs without a
    /// host. Userinfo is redacted to `***` in the error.
    pub fn new(origin: Url) -> Result<Self, TargetParseError> {
        let invalid = |reason: &str| TargetParseError::InvalidHint {
            input: redact_userinfo(origin.as_str()),
            reason: reason.to_owned(),
        };
        if !origin.username().is_empty() || origin.password().is_some() {
            return Err(invalid("put credentials in Credentials, not the URL"));
        }
        if !matches!(origin.scheme(), "http" | "https") {
            return Err(invalid("only http and https origins are supported"));
        }
        if origin.query().is_some() {
            return Err(invalid("an origin must not have a query"));
        }
        if origin.fragment().is_some() {
            return Err(invalid("an origin must not have a fragment"));
        }
        if origin.host_str().is_none() {
            return Err(invalid("an origin needs a host"));
        }
        let mut origin = origin;
        origin.set_path("/");
        Ok(Self {
            origin,
            provider: None,
        })
    }

    /// Records which provider the origin is expected to be.
    #[must_use]
    pub fn with_provider(mut self, p: ProviderId) -> Self {
        self.provider = Some(p);
        self
    }

    /// The origin URL.
    #[must_use]
    pub fn origin(&self) -> &Url {
        &self.origin
    }

    /// The expected provider, when known.
    #[must_use]
    pub fn provider(&self) -> Option<&ProviderId> {
        self.provider.as_ref()
    }
}

impl FromStr for Hint {
    type Err = TargetParseError;

    /// Accepts a full origin URL, or `host:port` which means `http://host:port`.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let text = if s.contains("://") {
            s.to_owned()
        } else {
            format!("http://{s}")
        };
        let url = Url::parse(&text).map_err(|e| TargetParseError::InvalidHint {
            input: parse::redact(s),
            reason: e.to_string(),
        })?;
        Self::new(url)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hint(s: &str) -> Result<Hint, TargetParseError> {
        s.parse()
    }

    #[test]
    fn host_port_means_http() {
        let h = hint("192.168.1.20:11434").unwrap();
        assert_eq!(h.origin().as_str(), "http://192.168.1.20:11434/");
        assert!(h.provider().is_none());
        let h = h.with_provider(ProviderId::OLLAMA);
        assert_eq!(h.provider(), Some(&ProviderId::OLLAMA));
    }

    #[test]
    fn path_is_normalised_to_root() {
        let h = hint("http://10.0.0.1:8000/v1/models").unwrap();
        assert_eq!(h.origin().path(), "/");
    }

    #[test]
    fn rejects_userinfo_scheme_query_fragment() {
        for (input, needle) in [
            (
                "http://user:hunter2@10.0.0.1:8000",
                "put credentials in Credentials",
            ),
            ("ftp://10.0.0.1:21", "only http and https"),
            ("http://10.0.0.1:8000/?a=b", "query"),
            ("http://10.0.0.1:8000/#frag", "fragment"),
        ] {
            let err = hint(input).unwrap_err();
            assert!(err.to_string().contains(needle), "{input}: {err}");
        }
    }

    #[test]
    fn userinfo_is_redacted_in_error_text() {
        let err = hint("http://user:canary-pass@10.0.0.1:8000").unwrap_err();
        let shown = format!("{err} {err:?}");
        assert!(!shown.contains("canary-pass"), "{shown}");
        assert!(shown.contains("***"), "{shown}");
    }

    #[test]
    fn redaction_hides_passwords_with_url_delimiters() {
        const PW: &str = "pw-canary";
        for (input, expected) in [
            (
                format!("http://admin:{PW}/x#y@host:8080"),
                "http://***@host:8080",
            ),
            (
                format!("http://admin:{PW}#ss@host:8080"),
                "http://***@host:8080",
            ),
            (
                format!("http://admin:{PW}?q@host:8080/p"),
                "http://***@host:8080/p",
            ),
            (format!("http://a:{PW}@@host:80"), "http://***@host:80"),
            (
                format!("user:{PW}@host:80/r?u=http://x"),
                "***@host:80/r?u=http://x",
            ),
            (format!("{PW}@10.0.0.1:99999"), "***@10.0.0.1:99999"),
            ("http://host:80/p".to_owned(), "http://host:80/p"),
            ("host:80".to_owned(), "host:80"),
        ] {
            let shown = redact_userinfo(&input);
            assert_eq!(shown, expected, "{input}");
            assert!(!shown.contains(PW), "{input}: {shown}");
        }
    }

    #[test]
    fn userinfo_is_redacted_when_the_input_has_no_scheme() {
        // `host:port` form with userinfo and an unparsable port: the URL parser fails, and the raw
        // input must not reach the error.
        for input in ["user:canary-pass@host:99999", "canary-pass@10.0.0.1:99999"] {
            let err = hint(input).unwrap_err();
            let shown = format!("{err} {err:?}");
            assert!(
                matches!(err, TargetParseError::InvalidHint { .. }),
                "{shown}"
            );
            assert!(!shown.contains("canary-pass"), "{input}: {shown}");
            assert!(shown.contains("***@"), "{input}: {shown}");
        }
    }

    #[test]
    fn deserialization_revalidates() {
        let ok: Hint =
            serde_json::from_str(r#"{"origin":"http://10.0.0.1:8000/","provider":"vllm"}"#)
                .unwrap();
        assert_eq!(ok.provider(), Some(&ProviderId::VLLM));
        let json = serde_json::to_string(&ok).unwrap();
        assert_eq!(serde_json::from_str::<Hint>(&json).unwrap(), ok);
        assert!(serde_json::from_str::<Hint>(r#"{"origin":"http://u:p@10.0.0.1/"}"#).is_err());
        assert!(serde_json::from_str::<Hint>(r#"{"origin":"not a url"}"#).is_err());
    }

    #[test]
    fn target_display_and_conversions() {
        assert_eq!(Target::local().to_string(), "@local");
        assert_eq!(
            Target::Ip("10.0.0.1".parse().unwrap()).to_string(),
            "10.0.0.1"
        );
        assert_eq!(Target::Hostname("gpu1".into()).to_string(), "gpu1");
        let range = Target::Range {
            start: "10.0.0.10".parse().unwrap(),
            end: "10.0.0.40".parse().unwrap(),
        };
        assert_eq!(range.to_string(), "10.0.0.10-10.0.0.40");
        let cidr = Target::Cidr("192.168.1.0/24".parse().unwrap());
        assert_eq!(cidr.to_string(), "192.168.1.0/24");

        assert!(Targets::default().is_empty());
        let one: Targets = Target::local().into();
        assert_eq!(one.iter().count(), 1);
        let two: Targets = [Target::local(), cidr.clone()].into();
        assert_eq!(two.iter().count(), 2);
        let from_vec: Targets = vec![cidr.clone()].into();
        let collected: Targets = [cidr].into_iter().collect();
        assert_eq!(from_vec, collected);
    }

    #[test]
    fn host_ref_skips_missing_hostname() {
        let h = HostRef::from_ip("10.0.0.1".parse().unwrap());
        assert_eq!(serde_json::to_string(&h).unwrap(), r#"{"ip":"10.0.0.1"}"#);
        let back: HostRef = serde_json::from_str(r#"{"ip":"10.0.0.1"}"#).unwrap();
        assert_eq!(back, h);
    }
}
