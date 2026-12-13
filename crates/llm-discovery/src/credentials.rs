//! Credentials and the tiers they are resolved from.
//!
//! Credentials are never serialized and never appear in `Debug`, `Display`, events or errors.
//! [`Credential`] keeps its secret in a [`SecretString`], and the header built for a request is marked
//! sensitive, so it prints as `Sensitive` even inside a `HeaderMap`. Zeroization is best effort: the
//! secret is copied once per request into that header value.
//!
//! Which credential an endpoint may receive is decided by [`resolve`], a pure function over an
//! [`EligibilityCtx`]. The rules are TRD 3.3.7 and are exercised row by row in the tests below.

use std::ffi::OsString;
use std::fmt;
use std::net::IpAddr;

use hyper::header::{AUTHORIZATION, HeaderName, HeaderValue};
use ipnet::IpNet;
use secrecy::{ExposeSecret, SecretString};
use serde::{Deserialize, Serialize};

use crate::model::{Confidence, TlsStatus};
use crate::provider::ProviderId;

/// The environment variable read for the global credential.
const ENV_GLOBAL: &str = "LLM_DISCOVERY_TOKEN";
/// The prefix of per-provider variables; the rest is [`ProviderId::env_suffix`].
const ENV_PROVIDER_PREFIX: &str = "LLM_DISCOVERY_TOKEN_";
/// Header names are echoed in errors, so they are capped.
const MAX_NAME_IN_ERROR: usize = 64;

/// The shape of a [`Credential`], without its secret.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CredentialKind {
    /// `Authorization: Bearer <token>`.
    Bearer,
    /// A custom header.
    Header,
    /// `Authorization: Basic <base64(user:password)>`.
    Basic,
}

/// A single secret. Opaque: `Debug` prints `Credential(Bearer, <redacted>)` and it is not `Serialize`.
#[derive(Clone)]
pub struct Credential {
    kind: CredentialKind,
    secret: SecretString,
    header_name: Option<HeaderName>,
}

/// Request headers that credentials may never use: framing, connection management and cookies
/// (`Proxy-*` is handled separately). Matching is case-insensitive.
const DENIED_HEADERS: &[&str] = &[
    "host",
    "content-length",
    "transfer-encoding",
    "connection",
    "cookie",
    "upgrade",
    "te",
    "trailer",
    "keep-alive",
];

fn is_denied(lowercase_name: &str) -> bool {
    DENIED_HEADERS.contains(&lowercase_name) || lowercase_name.starts_with("proxy-")
}

/// A header name made safe to print: no control characters, capped.
fn printable(name: &str) -> String {
    name.chars()
        .map(|c| if c.is_control() { '?' } else { c })
        .take(MAX_NAME_IN_ERROR)
        .collect()
}

impl Credential {
    /// A bearer token.
    ///
    /// The token is checked when the header is built, so a token containing CR, LF or other control
    /// characters is never sent (and is never echoed in an error).
    #[must_use]
    pub fn bearer(token: impl Into<String>) -> Self {
        Self {
            kind: CredentialKind::Bearer,
            secret: SecretString::from(token.into()),
            header_name: None,
        }
    }

    /// A custom header. Hop-by-hop and framing headers (`Host`, `Content-Length`,
    /// `Transfer-Encoding`, `Connection`, `Cookie`, `Upgrade`, `TE`, `Trailer`, `Keep-Alive`,
    /// `Proxy-*`) are refused, as is any value containing CR or LF.
    ///
    /// # Errors
    ///
    /// Returns a [`CredentialError`] that never contains the header value.
    pub fn header(name: &str, value: impl Into<String>) -> Result<Self, CredentialError> {
        let value = SecretString::from(value.into());
        let header_name = HeaderName::from_bytes(name.as_bytes()).map_err(|_| {
            CredentialError::InvalidHeaderName {
                name: printable(name),
            }
        })?;
        if is_denied(header_name.as_str()) {
            return Err(CredentialError::ForbiddenHeader {
                name: header_name.as_str().to_owned(),
            });
        }
        let cred = Self {
            kind: CredentialKind::Header,
            secret: value,
            header_name: Some(header_name),
        };
        // Validate now so a bad value is reported where it was written.
        cred.to_header()?;
        Ok(cred)
    }

    /// HTTP Basic credentials.
    ///
    /// Per RFC 7617 the user name must not contain `:`; a user name that does is sent as given and
    /// the server will read it differently.
    #[must_use]
    pub fn basic(user: impl Into<String>, password: impl Into<String>) -> Self {
        let joined = format!("{}:{}", user.into(), password.into());
        Self {
            kind: CredentialKind::Basic,
            secret: SecretString::from(joined),
            header_name: None,
        }
    }

    /// The credential's shape. Reveals no secret.
    #[must_use]
    pub fn kind(&self) -> CredentialKind {
        self.kind
    }

    /// Builds the request header. The value is marked sensitive.
    ///
    /// # Errors
    ///
    /// `InvalidHeaderValue` when the secret contains characters a header cannot carry. The error
    /// names the header, never the value.
    pub(crate) fn to_header(&self) -> Result<(HeaderName, HeaderValue), CredentialError> {
        let name = self.header_name.clone().unwrap_or(AUTHORIZATION);
        let invalid = || CredentialError::InvalidHeaderValue {
            name: name.as_str().to_owned(),
        };
        let mut value = match self.kind {
            CredentialKind::Bearer => {
                HeaderValue::from_str(&format!("Bearer {}", self.secret.expose_secret()))
            }
            CredentialKind::Basic => HeaderValue::from_str(&format!(
                "Basic {}",
                base64_encode(self.secret.expose_secret().as_bytes())
            )),
            CredentialKind::Header => HeaderValue::from_str(self.secret.expose_secret()),
        }
        .map_err(|_| invalid())?;
        value.set_sensitive(true);
        Ok((name, value))
    }
}

impl fmt::Debug for Credential {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Credential({:?}, <redacted>)", self.kind)
    }
}

/// Standard base64 with padding (RFC 4648). Small enough to not need a dependency.
fn base64_encode(input: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b = [
            chunk[0],
            chunk.get(1).copied().unwrap_or(0),
            chunk.get(2).copied().unwrap_or(0),
        ];
        let n = (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2]);
        for (i, shift) in [18u32, 12, 6, 0].into_iter().enumerate() {
            if i <= chunk.len() {
                let idx = usize::try_from((n >> shift) & 0x3f).unwrap_or(0);
                out.push(char::from(ALPHABET[idx]));
            } else {
                out.push('=');
            }
        }
    }
    out
}

/// Why a [`Credential`] could not be built. Never contains the secret value.
#[non_exhaustive]
#[derive(Debug, thiserror::Error)]
pub enum CredentialError {
    /// The header name is not allowed for credentials.
    #[error("header '{name}' cannot be used for credentials")]
    ForbiddenHeader {
        /// The rejected header name.
        name: String,
    },
    /// The header name is not a valid HTTP header name.
    #[error("invalid header name '{name}'")]
    InvalidHeaderName {
        /// The rejected header name.
        name: String,
    },
    /// The header value is not valid (for example it contains CR or LF).
    #[error("invalid value for header '{name}'")]
    InvalidHeaderValue {
        /// The header the value was meant for.
        name: String,
    },
}

/// Selects the hosts a credential applies to.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum HostMatcher {
    /// One host and port.
    ///
    /// A hostname matches the name the endpoint was reached by: see [`Host`](Self::Host).
    Endpoint {
        /// IP literal or hostname.
        host: String,
        /// TCP port.
        port: u16,
    },
    /// Every port on one host (IP literal or name).
    ///
    /// **First name wins.** When two target names resolve to the same address (`a.lan` and `b.lan`
    /// both at `10.0.0.5`), the endpoint is reached, and requested with `Host` and SNI, as the first
    /// name in your target list only. A matcher for the second name does not match it, so the key
    /// is not sent for that matcher and a more general tier applies instead. Match by the IP
    /// address, or list the name you want to match first.
    Host(String),
    /// Every address in a network.
    Net(IpNet),
}

/// Which tier of [`Credentials`] supplied a credential.
#[non_exhaustive]
#[derive(Debug, Copy, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CredentialTier {
    /// Matched an exact host and port.
    Endpoint,
    /// Matched a host.
    Host,
    /// Matched a network.
    Net,
    /// The identified provider's key.
    Provider,
    /// The global credential.
    Global,
}

/// The environment variable that supplies a credential of `tier`, when one does.
///
/// `LLM_DISCOVERY_TOKEN` for [`CredentialTier::Global`] and `LLM_DISCOVERY_TOKEN_<ID>` for
/// [`CredentialTier::Provider`], with the id normalised as [`Credentials::from_env`] does it. The
/// `Provider` tier needs the provider: without one the answer is `None`, as it is for
/// [`CredentialTier::Endpoint`], [`CredentialTier::Host`] and [`CredentialTier::Net`], which are set
/// only in code.
#[must_use]
pub fn credential_env_var(tier: CredentialTier, provider: Option<&ProviderId>) -> Option<String> {
    match tier {
        CredentialTier::Global => Some(ENV_GLOBAL.to_owned()),
        CredentialTier::Provider => {
            provider.map(|id| format!("{ENV_PROVIDER_PREFIX}{}", id.env_suffix()))
        }
        CredentialTier::Endpoint | CredentialTier::Host | CredentialTier::Net => None,
    }
}

/// Credentials offered to endpoints that challenge for them.
///
/// Resolution goes from most to least specific: Endpoint, Host, Net (longest prefix), Provider,
/// Global. Deliberately not `Serialize`; `Debug` is redacted.
#[derive(Clone, Default)]
pub struct Credentials {
    global: Option<Credential>,
    providers: Vec<(ProviderId, Credential)>,
    /// Provider keys read from the environment, keyed by [`ProviderId::env_suffix`]. Kept apart so
    /// that `a-b` and `a_b`, which share a variable, both find their key.
    env_providers: Vec<(String, Credential)>,
    hosts: Vec<(HostMatcher, Credential)>,
    port_guess_providers: Vec<ProviderId>,
}

fn env_name_matches(var: &str, wanted: &str) -> bool {
    if cfg!(windows) {
        var.eq_ignore_ascii_case(wanted)
    } else {
        var == wanted
    }
}

/// Keeps the environment pairs whose name and value are both valid Unicode. `std::env::vars`
/// panics on any other pair, including ones that have nothing to do with this crate (PR #18
/// review M3), and no credential variable can be one of them.
fn utf8_pairs(
    vars: impl IntoIterator<Item = (OsString, OsString)>,
) -> impl Iterator<Item = (String, String)> {
    vars.into_iter()
        .filter_map(|(name, value)| Some((name.into_string().ok()?, value.into_string().ok()?)))
}

impl Credentials {
    /// Empty credentials.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Shortcut for a global bearer token.
    #[must_use]
    pub fn bearer(token: impl Into<String>) -> Self {
        Self::new().global(Credential::bearer(token))
    }

    /// Reads `LLM_DISCOVERY_TOKEN` (global) and `LLM_DISCOVERY_TOKEN_<ID>` (per provider, using
    /// [`ProviderId::env_suffix`]) from the environment.
    ///
    /// Values are trimmed, and empty or invalid ones are ignored. Custom ids such as `a-b` and `a_b`
    /// share `LLM_DISCOVERY_TOKEN_A_B`, so both receive that key.
    #[must_use]
    pub fn from_env() -> Self {
        Self::from_vars(utf8_pairs(std::env::vars_os()))
    }

    /// [`from_env`](Self::from_env) over an explicit set of variables.
    pub(crate) fn from_vars<I>(vars: I) -> Self
    where
        I: IntoIterator<Item = (String, String)>,
    {
        let mut out = Self::new();
        for (name, value) in vars {
            let token = value.trim();
            if token.is_empty() {
                continue;
            }
            let is_global = env_name_matches(&name, ENV_GLOBAL);
            let suffix = name
                .get(..ENV_PROVIDER_PREFIX.len())
                .filter(|p| env_name_matches(p, ENV_PROVIDER_PREFIX))
                .and_then(|_| name.get(ENV_PROVIDER_PREFIX.len()..))
                .filter(|s| {
                    !s.is_empty()
                        && s.chars()
                            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
                })
                .map(str::to_ascii_uppercase);
            if !is_global && suffix.is_none() {
                continue;
            }
            let cred = Credential::bearer(token);
            if cred.to_header().is_err() {
                // Name only: the value must never reach a log line.
                tracing::warn!(
                    variable = %printable(&name),
                    "ignoring an unusable credential in the environment"
                );
                continue;
            }
            if is_global {
                out.global = Some(cred);
            } else if let Some(s) = suffix {
                out.env_providers.retain(|(existing, _)| *existing != s);
                out.env_providers.push((s, cred));
            }
        }
        out
    }

    /// Sets the global credential.
    #[must_use]
    pub fn global(mut self, c: Credential) -> Self {
        self.global = Some(c);
        self
    }

    /// Sets the credential for one provider, replacing an earlier one for the same id.
    #[must_use]
    pub fn for_provider(mut self, id: ProviderId, c: Credential) -> Self {
        self.providers.retain(|(existing, _)| *existing != id);
        self.providers.push((id, c));
        self
    }

    /// Sets the credential for hosts matching `m`, replacing an earlier one for the same matcher.
    #[must_use]
    pub fn for_host(mut self, m: HostMatcher, c: Credential) -> Self {
        self.hosts.retain(|(existing, _)| *existing != m);
        self.hosts.push((m, c));
        self
    }

    /// Opts in to sending this provider's key to a `PortGuess` endpoint.
    ///
    /// Use it for providers whose public fingerprint can be auth-gated, such as LM Studio with tokens
    /// enabled. Default: never.
    #[must_use]
    pub fn allow_provider_key_on_port_guess(mut self, id: ProviderId) -> Self {
        if !self.port_guess_providers.contains(&id) {
            self.port_guess_providers.push(id);
        }
        self
    }

    /// Whether a global credential is set.
    #[must_use]
    pub fn has_global(&self) -> bool {
        self.global.is_some()
    }

    /// Whether no credential of any tier is set.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.global.is_none()
            && self.providers.is_empty()
            && self.env_providers.is_empty()
            && self.hosts.is_empty()
    }

    fn provider_key(&self, id: &ProviderId) -> Option<&Credential> {
        self.providers
            .iter()
            .find(|(p, _)| p == id)
            .map(|(_, c)| c)
            .or_else(|| {
                let suffix = id.env_suffix();
                self.env_providers
                    .iter()
                    .find(|(s, _)| *s == suffix)
                    .map(|(_, c)| c)
            })
    }
}

impl fmt::Debug for Credentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Credentials")
            .field("global", &self.global.as_ref().map(|_| "<redacted>"))
            .field(
                "providers",
                &(self.providers.len() + self.env_providers.len()),
            )
            .field("hosts", &self.hosts.len())
            .finish()
    }
}

/// How an endpoint reached the scan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HintKind {
    /// Found by the sweep.
    None,
    /// An explicit `hints` entry.
    Explicit,
    /// A `cached_hints` entry. No tier is eligible (D3).
    Cached,
}

/// Everything the eligibility decision depends on.
#[derive(Debug, Clone)]
pub(crate) struct EligibilityCtx<'a> {
    /// The name the endpoint was reached by, when it has one.
    pub(crate) hostname: Option<&'a str>,
    /// The endpoint's address.
    pub(crate) ip: IpAddr,
    /// The endpoint's port.
    pub(crate) port: u16,
    /// Covered by the caller's targets (or the URL passed to `probe`) and passed the address guard.
    pub(crate) in_scope: bool,
    /// How the endpoint reached the scan.
    pub(crate) hint_kind: HintKind,
    /// A hint whose address lies outside the target intervals.
    pub(crate) out_of_target: bool,
    /// The identified provider, if any.
    pub(crate) provider: Option<&'a ProviderId>,
    /// The identification confidence.
    pub(crate) confidence: Confidence,
    /// The matching rule worked without authentication (a public fingerprint).
    pub(crate) public: bool,
    /// The identification is ambiguous (an emulation guard was blocked or unknown).
    pub(crate) ambiguous: bool,
    /// The TLS status of the connection.
    pub(crate) tls: &'a TlsStatus,
    /// `send_credentials_over_unverified_tls`.
    pub(crate) allow_unverified_tls: bool,
}

fn same_host(matcher: &str, ctx: &EligibilityCtx<'_>) -> bool {
    let wanted = matcher.trim_matches(['[', ']']);
    if let Ok(ip) = wanted.parse::<IpAddr>() {
        return ip.to_canonical() == ctx.ip.to_canonical();
    }
    let wanted = wanted.trim_end_matches('.');
    ctx.hostname
        .is_some_and(|h| h.trim_end_matches('.').eq_ignore_ascii_case(wanted))
}

/// Chooses the credential an endpoint may receive, or `None`.
///
/// The order is Endpoint, Host, Net (longest prefix), Provider, Global. A tier that is not
/// eligible is skipped, and a more general tier is still tried. When several matchers of the same
/// tier match, the first one added wins (Net: the longest prefix).
pub(crate) fn resolve<'c>(
    creds: &'c Credentials,
    ctx: &EligibilityCtx<'_>,
) -> Option<(CredentialTier, &'c Credential)> {
    // D3: a cached hint never receives a credential, whatever matches.
    if ctx.hint_kind == HintKind::Cached {
        return None;
    }
    // Credentials are never sent after a TLS failure.
    if matches!(ctx.tls, TlsStatus::Failed { .. }) {
        return None;
    }

    if let Some((_, c)) = creds.hosts.iter().find(|(m, _)| {
        matches!(m, HostMatcher::Endpoint { host, port } if *port == ctx.port && same_host(host, ctx))
    }) {
        return Some((CredentialTier::Endpoint, c));
    }
    if let Some((_, c)) = creds
        .hosts
        .iter()
        .find(|(m, _)| matches!(m, HostMatcher::Host(host) if same_host(host, ctx)))
    {
        return Some((CredentialTier::Host, c));
    }
    let ip = ctx.ip.to_canonical();
    if let Some((_, c)) = creds
        .hosts
        .iter()
        .filter_map(|(m, c)| match m {
            HostMatcher::Net(net) if net.contains(&ip) => Some((net.prefix_len(), c)),
            _ => None,
        })
        .max_by_key(|(len, _)| *len)
    {
        return Some((CredentialTier::Net, c));
    }

    // Provider and Global follow the endpoint's trust, not the caller's matchers.
    // Defence in depth: an endpoint outside the scope never gets a Provider or Global key, even
    // when it is not flagged as an out-of-target hint.
    if !ctx.in_scope || ctx.out_of_target {
        return None;
    }
    if matches!(ctx.tls, TlsStatus::Unverified) && !ctx.allow_unverified_tls {
        return None;
    }
    if let Some(id) = ctx.provider.filter(|_| !ctx.ambiguous) {
        let eligible = match ctx.confidence {
            Confidence::Confirmed | Confidence::Probable => ctx.public,
            Confidence::PortGuess => creds.port_guess_providers.contains(id),
            Confidence::Unidentified | Confidence::Declared => false,
        };
        if eligible {
            if let Some(c) = creds.provider_key(id) {
                return Some((CredentialTier::Provider, c));
            }
        }
    }
    if ctx.in_scope {
        if let Some(c) = &creds.global {
            return Some((CredentialTier::Global, c));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use std::collections::hash_map::RandomState;
    use std::hash::BuildHasher;
    use std::time::Instant;

    use super::*;

    /// A fresh value on every call, so no credential in these tests comes from a literal. CodeQL's
    /// hard-coded-credential rule traces any literal argument through `format!`, so this takes none.
    fn fresh() -> String {
        let r = RandomState::new().hash_one((Instant::now(), std::process::id()));
        format!("canary-{r:016x}")
    }

    #[test]
    fn debug_never_prints_the_secret() {
        let canary = &fresh();
        let c = Credential::bearer(canary);
        assert_eq!(format!("{c:?}"), "Credential(Bearer, <redacted>)");
        let b = Credential::basic("alice", canary);
        assert_eq!(format!("{b:?}"), "Credential(Basic, <redacted>)");
        let h = Credential::header("X-Api-Key", canary).unwrap();
        assert_eq!(format!("{h:?}"), "Credential(Header, <redacted>)");
        let creds = Credentials::bearer(canary)
            .for_provider(ProviderId::VLLM, Credential::bearer(canary))
            .for_host(
                HostMatcher::Host("10.0.0.5".into()),
                Credential::bearer(canary),
            );
        let rendered = format!("{creds:?} {creds:#?}");
        assert!(!rendered.contains(canary.as_str()), "{rendered}");
    }

    #[test]
    fn the_built_header_is_sensitive_and_absent_from_debug_output() {
        let canary = &fresh();
        for cred in [
            Credential::bearer(canary),
            Credential::basic("alice", canary),
            Credential::header("X-Api-Key", canary).unwrap(),
        ] {
            let (name, value) = cred.to_header().unwrap();
            assert!(value.is_sensitive());
            let mut map = hyper::HeaderMap::new();
            map.insert(name, value.clone());
            let shown = format!("{map:?} {value:?} {map:#?}");
            assert!(!shown.contains(canary.as_str()), "{shown}");
            assert!(shown.contains("Sensitive"), "{shown}");
        }
    }

    #[test]
    fn header_shapes() {
        let (n, v) = Credential::bearer("tok").to_header().unwrap();
        assert_eq!(
            (n.as_str(), v.to_str().unwrap()),
            ("authorization", "Bearer tok")
        );
        // The encoder itself is checked against the RFC 4648 vectors below.
        let (user, pass) = (fresh(), fresh());
        let (n, v) = Credential::basic(&user, &pass).to_header().unwrap();
        let want = format!(
            "Basic {}",
            base64_encode(format!("{user}:{pass}").as_bytes())
        );
        assert_eq!(
            (n.as_str(), v.to_str().unwrap()),
            ("authorization", want.as_str())
        );
        let (n, v) = Credential::header("X-Api-Key", "k")
            .unwrap()
            .to_header()
            .unwrap();
        assert_eq!((n.as_str(), v.to_str().unwrap()), ("x-api-key", "k"));
        // Authorization is allowed as a custom header (some gateways want a raw key there).
        assert!(Credential::header("Authorization", "raw-key").is_ok());
    }

    #[test]
    fn base64_matches_the_rfc_4648_vectors() {
        for (input, want) in [
            ("", ""),
            ("f", "Zg=="),
            ("fo", "Zm8="),
            ("foo", "Zm9v"),
            ("foob", "Zm9vYg=="),
            ("fooba", "Zm9vYmE="),
            ("foobar", "Zm9vYmFy"),
        ] {
            assert_eq!(base64_encode(input.as_bytes()), want, "{input:?}");
        }
        assert_eq!(base64_encode(&[0xff, 0xfe, 0xfd]), "//79");
    }

    #[test]
    fn denied_and_invalid_header_names() {
        let canary = &fresh();
        for name in [
            "Host",
            "host",
            "Content-Length",
            "Transfer-Encoding",
            "Connection",
            "Cookie",
            "Upgrade",
            "TE",
            "Trailer",
            "Keep-Alive",
            "Proxy-Authorization",
            "proxy-connection",
            "PROXY-X",
        ] {
            let e = Credential::header(name, canary).unwrap_err();
            assert!(
                matches!(e, CredentialError::ForbiddenHeader { .. }),
                "{name}"
            );
        }
        for name in ["", "bad name", "bad:name", "new\nline", "\u{fc}nicode"] {
            let e = Credential::header(name, canary).unwrap_err();
            assert!(
                matches!(e, CredentialError::InvalidHeaderName { .. }),
                "{name:?}"
            );
            assert!(!e.to_string().contains('\n'));
        }
    }

    #[test]
    fn values_with_control_characters_are_rejected_and_never_echoed() {
        let canary = &fresh();
        for value in [
            format!("{canary}\r\nX-Injected: 1"),
            format!("{canary}\n"),
            format!("a\r{canary}"),
            format!("{canary}\0"),
            format!("{canary}\u{7f}"),
            format!("{canary}\u{e9}"),
        ] {
            let e = Credential::header("X-Api-Key", value).unwrap_err();
            assert!(matches!(e, CredentialError::InvalidHeaderValue { .. }));
            let shown = format!("{e} {e:?}");
            assert!(!shown.contains(canary.as_str()), "{shown}");
        }
        // A bearer token with CR/LF cannot become a header either.
        let e = Credential::bearer(format!("{canary}\r\nX: 1"))
            .to_header()
            .unwrap_err();
        let shown = format!("{e} {e:?}");
        assert!(!shown.contains(canary.as_str()), "{shown}");
        assert!(shown.contains("authorization"));
        let e = Credential::header("Host", canary).unwrap_err();
        assert!(!format!("{e} {e:?}").contains(canary.as_str()));
    }

    #[test]
    fn kinds_and_emptiness() {
        assert_eq!(Credential::bearer("t").kind(), CredentialKind::Bearer);
        assert_eq!(
            Credential::basic(fresh(), fresh()).kind(),
            CredentialKind::Basic
        );
        assert_eq!(
            Credential::header("X-K", "v").unwrap().kind(),
            CredentialKind::Header
        );
        let empty = Credentials::new();
        assert!(empty.is_empty());
        assert!(!empty.has_global());
        let with_global = Credentials::bearer("t");
        assert!(with_global.has_global());
        assert!(!with_global.is_empty());
    }

    #[test]
    fn later_entries_replace_earlier_ones() {
        let creds = Credentials::new()
            .for_provider(ProviderId::VLLM, Credential::bearer("a"))
            .for_provider(ProviderId::VLLM, Credential::bearer("b"))
            .for_host(
                HostMatcher::Host("10.0.0.5".into()),
                Credential::bearer("a"),
            )
            .for_host(
                HostMatcher::Host("10.0.0.5".into()),
                Credential::bearer("b"),
            )
            .allow_provider_key_on_port_guess(ProviderId::LM_STUDIO)
            .allow_provider_key_on_port_guess(ProviderId::LM_STUDIO);
        assert_eq!(creds.providers.len(), 1);
        assert_eq!(creds.hosts.len(), 1);
        assert_eq!(creds.port_guess_providers.len(), 1);
        assert!(!creds.is_empty());
    }

    #[test]
    fn tier_serializes_snake_case() {
        assert_eq!(
            serde_json::to_string(&CredentialTier::Provider).unwrap(),
            "\"provider\""
        );
    }

    fn vars(list: &[(&str, &str)]) -> Vec<(String, String)> {
        list.iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect()
    }

    fn bearer_value(c: &Credential) -> String {
        c.to_header().unwrap().1.to_str().unwrap().to_owned()
    }

    #[cfg(unix)]
    #[test]
    fn a_non_unicode_variable_is_skipped_and_the_others_are_read() {
        use std::os::unix::ffi::OsStringExt;
        // PR #18 review M3: `std::env::vars` panics on these; the real `from_env` goes through
        // `vars_os` and this filter.
        let bad_value = OsString::from_vec(vec![b'k', 0xff, 0xfe]);
        let bad_name = OsString::from_vec(vec![b'B', 0xff]);
        let pairs = vec![
            (OsString::from("JUNK"), bad_value.clone()),
            (bad_name, OsString::from("v")),
            (OsString::from("LLM_DISCOVERY_TOKEN_OLLAMA"), bad_value),
            (
                OsString::from("LLM_DISCOVERY_TOKEN"),
                OsString::from("good"),
            ),
        ];
        let c = Credentials::from_vars(utf8_pairs(pairs));
        assert_eq!(bearer_value(c.global.as_ref().unwrap()), "Bearer good");
        assert!(c.env_providers.is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn from_env_survives_a_non_unicode_variable_in_a_child_process() {
        use std::os::unix::ffi::OsStringExt;
        let exe = std::env::current_exe().unwrap();
        let out = std::process::Command::new(exe)
            .args([
                "--exact",
                "credentials::tests::from_env_child",
                "--nocapture",
                "--test-threads=1",
            ])
            .env("LLMD_CHILD_CASE", "env_non_unicode")
            .env("LLM_DISCOVERY_TOKEN", "good")
            .env("UNRELATED", OsString::from_vec(vec![0xff, 0xfe]))
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            out.status.success() && stdout.contains("CHILD_OK env_non_unicode"),
            "stdout: {stdout}\nstderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn from_env_child() {
        if !crate::test_support::child::in_child("env_non_unicode") {
            return;
        }
        let c = Credentials::from_env();
        assert_eq!(bearer_value(c.global.as_ref().unwrap()), "Bearer good");
        println!("CHILD_OK env_non_unicode");
    }

    #[test]
    fn from_vars_reads_global_and_provider_tokens() {
        let c = Credentials::from_vars(vars(&[
            ("PATH", "/usr/bin"),
            ("LLM_DISCOVERY_TOKEN", "  global-tok\n"),
            ("LLM_DISCOVERY_TOKEN_VLLM", "vllm-tok"),
            ("LLM_DISCOVERY_TOKEN_LLAMA_CPP", "cpp-tok"),
            ("LLM_DISCOVERY_TOKEN_EMPTY", "   "),
            ("LLM_DISCOVERY_TOKEN_", "nameless"),
            ("LLM_DISCOVERY_TOKENX", "wrong-name"),
            ("LLM_DISCOVERY_TOKEN_BAD", "line\nbreak"),
            ("llm_discovery_token_lower", "lower"),
        ]));
        assert!(c.has_global());
        assert_eq!(
            bearer_value(c.global.as_ref().unwrap()),
            "Bearer global-tok"
        );
        assert_eq!(
            bearer_value(c.provider_key(&ProviderId::VLLM).unwrap()),
            "Bearer vllm-tok"
        );
        assert_eq!(
            bearer_value(c.provider_key(&ProviderId::LLAMA_CPP).unwrap()),
            "Bearer cpp-tok"
        );
        assert!(c.provider_key(&ProviderId::OLLAMA).is_none());
        assert_eq!(
            c.env_providers.len(),
            if cfg!(windows) { 3 } else { 2 },
            "empty, nameless and invalid entries are ignored"
        );
        assert!(!format!("{c:?}").contains("tok"));
    }

    #[test]
    fn env_suffix_collisions_share_one_variable_and_explicit_keys_win() {
        let a_b = ProviderId::custom("a-b").unwrap();
        let a_u = ProviderId::custom("a_b").unwrap();
        let c = Credentials::from_vars(vars(&[("LLM_DISCOVERY_TOKEN_A_B", "shared")]));
        assert!(c.provider_key(&a_b).is_some());
        assert!(c.provider_key(&a_u).is_some());
        let explicit = c.for_provider(a_b.clone(), Credential::bearer("explicit"));
        assert_eq!(
            bearer_value(explicit.provider_key(&a_b).unwrap()),
            "Bearer explicit"
        );
        assert_eq!(
            bearer_value(explicit.provider_key(&a_u).unwrap()),
            "Bearer shared"
        );
    }

    // ---- Eligibility: TRD 3.3.7 worked example ----

    fn creds() -> Credentials {
        Credentials::new()
            .global(Credential::bearer("G"))
            .for_provider(ProviderId::VLLM, Credential::bearer("P"))
            .for_host(
                HostMatcher::Net("10.0.0.0/24".parse().unwrap()),
                Credential::bearer("N"),
            )
            .for_host(
                HostMatcher::Host("10.0.0.5".into()),
                Credential::bearer("H"),
            )
            .for_host(
                HostMatcher::Endpoint {
                    host: "10.0.0.5".into(),
                    port: 8000,
                },
                Credential::bearer("E"),
            )
    }

    static VERIFIED: TlsStatus = TlsStatus::Verified;
    static UNVERIFIED: TlsStatus = TlsStatus::Unverified;
    static FAILED: std::sync::LazyLock<TlsStatus> =
        std::sync::LazyLock::new(|| TlsStatus::Failed {
            reason: "x".to_owned(),
        });

    /// An in-scope sweep finding identified as `provider` by a public rule.
    fn ctx<'a>(ip: &str, port: u16, provider: Option<&'a ProviderId>) -> EligibilityCtx<'a> {
        EligibilityCtx {
            hostname: None,
            ip: ip.parse().unwrap(),
            port,
            in_scope: true,
            hint_kind: HintKind::None,
            out_of_target: false,
            provider,
            confidence: Confidence::Probable,
            public: true,
            ambiguous: false,
            tls: &VERIFIED,
            allow_unverified_tls: false,
        }
    }

    /// The chosen tier and the secret as the letter used in the worked example.
    fn pick(c: &Credentials, ctx: &EligibilityCtx<'_>) -> Option<(CredentialTier, String)> {
        resolve(c, ctx).map(|(tier, cred)| {
            let v = bearer_value(cred);
            (tier, v.trim_start_matches("Bearer ").to_owned())
        })
    }

    fn got(c: &Credentials, ctx: &EligibilityCtx<'_>) -> Option<String> {
        pick(c, ctx).map(|(_, s)| s)
    }

    #[test]
    fn row1_endpoint_tier_beats_everything_for_vllm_probable() {
        let c = ctx("10.0.0.5", 8000, Some(&ProviderId::VLLM));
        assert_eq!(
            pick(&creds(), &c),
            Some((CredentialTier::Endpoint, "E".into()))
        );
    }

    #[test]
    fn row2_host_tier_for_another_port_on_the_host() {
        let c = ctx("10.0.0.5", 8001, Some(&ProviderId::VLLM));
        assert_eq!(pick(&creds(), &c), Some((CredentialTier::Host, "H".into())));
    }

    #[test]
    fn row3_net_tier_for_another_host_in_the_network() {
        let c = ctx("10.0.0.7", 8000, Some(&ProviderId::VLLM));
        assert_eq!(pick(&creds(), &c), Some((CredentialTier::Net, "N".into())));
    }

    #[test]
    fn row4_provider_tier_outside_the_matchers_with_a_public_rule() {
        let c = ctx("10.1.0.7", 8000, Some(&ProviderId::VLLM));
        assert_eq!(
            pick(&creds(), &c),
            Some((CredentialTier::Provider, "P".into()))
        );
    }

    #[test]
    fn row5_port_guess_litellm_gets_the_global_key_not_a_provider_key() {
        let mut c = ctx("10.1.0.7", 4000, Some(&ProviderId::LITELLM));
        c.confidence = Confidence::PortGuess;
        c.public = false;
        let with_litellm_key = creds().for_provider(ProviderId::LITELLM, Credential::bearer("LL"));
        assert_eq!(
            pick(&with_litellm_key, &c),
            Some((CredentialTier::Global, "G".into()))
        );
    }

    #[test]
    fn row6_out_of_target_hint_only_gets_endpoint_host_or_net_tiers() {
        let mut c = ctx("203.0.113.9", 8000, Some(&ProviderId::VLLM));
        c.in_scope = false;
        c.out_of_target = true;
        c.hint_kind = HintKind::Explicit;
        assert_eq!(pick(&creds(), &c), None);
        let by_endpoint = Credentials::new().global(Credential::bearer("G")).for_host(
            HostMatcher::Endpoint {
                host: "203.0.113.9".into(),
                port: 8000,
            },
            Credential::bearer("E"),
        );
        assert_eq!(got(&by_endpoint, &c), Some("E".into()));
        let by_host = Credentials::bearer("G").for_host(
            HostMatcher::Host("203.0.113.9".into()),
            Credential::bearer("H"),
        );
        assert_eq!(got(&by_host, &c), Some("H".into()));
        let by_net = Credentials::bearer("G").for_host(
            HostMatcher::Net("203.0.113.0/24".parse().unwrap()),
            Credential::bearer("N"),
        );
        assert_eq!(got(&by_net, &c), Some("N".into()));
    }

    #[test]
    fn row7_cached_hint_inside_the_targets_gets_nothing_even_when_endpoint_matches() {
        let mut c = ctx("10.0.0.5", 8000, Some(&ProviderId::VLLM));
        c.hint_kind = HintKind::Cached;
        assert_eq!(pick(&creds(), &c), None);
        assert_eq!(got(&Credentials::bearer("G"), &c), None);
    }

    #[test]
    fn row8_ambiguous_probable_gets_global_not_the_provider_key() {
        let mut c = ctx("10.1.0.9", 8000, Some(&ProviderId::VLLM));
        c.ambiguous = true;
        assert_eq!(
            pick(&creds(), &c),
            Some((CredentialTier::Global, "G".into()))
        );
        let mut c = ctx("10.0.0.7", 8000, Some(&ProviderId::VLLM));
        c.ambiguous = true;
        assert_eq!(got(&creds(), &c), Some("N".into()));
        let mut c = ctx("10.0.0.5", 8001, Some(&ProviderId::VLLM));
        c.ambiguous = true;
        assert_eq!(got(&creds(), &c), Some("H".into()));
        let only_provider =
            Credentials::new().for_provider(ProviderId::VLLM, Credential::bearer("P"));
        let mut c = ctx("10.1.0.9", 8000, Some(&ProviderId::VLLM));
        c.ambiguous = true;
        assert_eq!(got(&only_provider, &c), None);
    }

    // ---- Eligibility: the rest of the acceptance list ----

    #[test]
    fn provider_tier_needs_a_public_rule_and_a_confident_identification() {
        let only_provider =
            Credentials::new().for_provider(ProviderId::VLLM, Credential::bearer("P"));
        let mut c = ctx("10.1.0.7", 8000, Some(&ProviderId::VLLM));
        assert_eq!(got(&only_provider, &c), Some("P".into()));
        c.confidence = Confidence::Confirmed;
        assert_eq!(got(&only_provider, &c), Some("P".into()));
        c.public = false;
        assert_eq!(
            got(&only_provider, &c),
            None,
            "a rule that needed auth is not public"
        );
        c.public = true;
        c.confidence = Confidence::Unidentified;
        assert_eq!(got(&only_provider, &c), None);
        c.confidence = Confidence::Probable;
        c.provider = Some(&ProviderId::OLLAMA);
        assert_eq!(
            got(&only_provider, &c),
            None,
            "the key is for another provider"
        );
        c.provider = None;
        assert_eq!(got(&only_provider, &c), None);
    }

    #[test]
    fn port_guess_provider_key_needs_the_explicit_opt_in() {
        let base = Credentials::new().for_provider(ProviderId::LM_STUDIO, Credential::bearer("LM"));
        let mut c = ctx("10.1.0.7", 1234, Some(&ProviderId::LM_STUDIO));
        c.confidence = Confidence::PortGuess;
        c.public = false;
        assert_eq!(got(&base, &c), None, "default: never on a PortGuess");
        let opted_in = base.allow_provider_key_on_port_guess(ProviderId::LM_STUDIO);
        assert_eq!(got(&opted_in, &c), Some("LM".into()));
        let other = Credentials::new()
            .for_provider(ProviderId::VLLM, Credential::bearer("P"))
            .allow_provider_key_on_port_guess(ProviderId::LM_STUDIO);
        let mut v = ctx("10.1.0.7", 8000, Some(&ProviderId::VLLM));
        v.confidence = Confidence::PortGuess;
        v.public = false;
        assert_eq!(got(&other, &v), None, "the opt-in is per provider");
        c.ambiguous = true;
        assert_eq!(got(&opted_in, &c), None);
        c.ambiguous = false;
        c.out_of_target = true;
        assert_eq!(got(&opted_in, &c), None);
    }

    #[test]
    fn provider_tier_is_withheld_when_not_in_scope_even_if_not_out_of_target() {
        let only_provider =
            Credentials::new().for_provider(ProviderId::VLLM, Credential::bearer("P"));
        let mut c = ctx("10.1.0.7", 8000, Some(&ProviderId::VLLM));
        assert_eq!(
            got(&only_provider, &c),
            Some("P".into()),
            "positive control"
        );
        c.in_scope = false;
        c.out_of_target = false;
        assert_eq!(got(&only_provider, &c), None);
    }

    #[test]
    fn global_tier_needs_the_endpoint_to_be_in_scope_for_any_identification_state() {
        let g = Credentials::bearer("G");
        for conf in [
            Confidence::Confirmed,
            Confidence::Probable,
            Confidence::PortGuess,
            Confidence::Unidentified,
        ] {
            let mut c = ctx("10.1.0.7", 8000, None);
            c.confidence = conf;
            c.public = false;
            assert_eq!(got(&g, &c), Some("G".into()), "{conf:?}");
        }
        let mut c = ctx("10.1.0.7", 8000, None);
        c.in_scope = false;
        assert_eq!(got(&g, &c), None);
        let mut c = ctx("10.1.0.7", 8000, None);
        c.out_of_target = true;
        assert_eq!(got(&g, &c), None);
    }

    #[test]
    fn unverified_tls_withholds_provider_and_global_unless_opted_in() {
        let all = creds();
        let mut p = ctx("10.1.0.7", 8000, Some(&ProviderId::VLLM));
        p.tls = &UNVERIFIED;
        assert_eq!(got(&all, &p), None, "P and G are both withheld");
        p.allow_unverified_tls = true;
        assert_eq!(
            got(&all, &p),
            Some("P".into()),
            "positive control: opt-in sends P"
        );
        let mut g = ctx("10.1.0.7", 4000, None);
        g.tls = &UNVERIFIED;
        assert_eq!(got(&all, &g), None);
        g.allow_unverified_tls = true;
        assert_eq!(
            got(&all, &g),
            Some("G".into()),
            "positive control: opt-in sends G"
        );
        // The Endpoint, Host and Net tiers are the caller's explicit choice and still apply.
        let mut e = ctx("10.0.0.5", 8000, Some(&ProviderId::VLLM));
        e.tls = &UNVERIFIED;
        assert_eq!(got(&all, &e), Some("E".into()));
        let mut n = ctx("10.0.0.7", 8000, None);
        n.tls = &UNVERIFIED;
        assert_eq!(got(&all, &n), Some("N".into()));
    }

    #[test]
    fn nothing_is_sent_after_a_tls_failure() {
        let mut c = ctx("10.0.0.5", 8000, Some(&ProviderId::VLLM));
        c.tls = &FAILED;
        c.allow_unverified_tls = true;
        assert_eq!(got(&creds(), &c), None);
    }

    #[test]
    fn net_tier_uses_the_longest_prefix_and_canonical_addresses() {
        let c = Credentials::new()
            .for_host(
                HostMatcher::Net("10.0.0.0/8".parse().unwrap()),
                Credential::bearer("wide"),
            )
            .for_host(
                HostMatcher::Net("10.0.0.0/24".parse().unwrap()),
                Credential::bearer("narrow"),
            )
            .for_host(
                HostMatcher::Net("10.0.0.0/16".parse().unwrap()),
                Credential::bearer("mid"),
            );
        assert_eq!(got(&c, &ctx("10.0.0.9", 80, None)), Some("narrow".into()));
        assert_eq!(got(&c, &ctx("10.0.9.9", 80, None)), Some("mid".into()));
        assert_eq!(got(&c, &ctx("10.9.9.9", 80, None)), Some("wide".into()));
        assert_eq!(got(&c, &ctx("11.0.0.1", 80, None)), None);
        assert_eq!(
            got(&c, &ctx("::ffff:10.0.0.9", 80, None)),
            Some("narrow".into())
        );
    }

    #[test]
    fn host_matchers_match_names_and_ip_literals_case_insensitively() {
        let c = Credentials::new()
            .for_host(
                HostMatcher::Host("GPU1.lan".into()),
                Credential::bearer("by-name"),
            )
            .for_host(
                HostMatcher::Host("fd00::5".into()),
                Credential::bearer("by-v6"),
            )
            .for_host(
                HostMatcher::Endpoint {
                    host: "10.0.0.9".into(),
                    port: 9000,
                },
                Credential::bearer("by-endpoint"),
            );
        let mut named = ctx("10.0.0.5", 8000, None);
        named.hostname = Some("gpu1.lan.");
        assert_eq!(got(&c, &named), Some("by-name".into()));
        assert_eq!(
            got(&c, &ctx("10.0.0.5", 8000, None)),
            None,
            "no hostname, no name match"
        );
        assert_eq!(got(&c, &ctx("fd00::5", 80, None)), Some("by-v6".into()));
        assert_eq!(
            got(&c, &ctx("10.0.0.9", 9000, None)),
            Some("by-endpoint".into())
        );
        assert_eq!(
            got(&c, &ctx("10.0.0.9", 9001, None)),
            None,
            "port must match"
        );
    }

    #[test]
    fn credentials_are_not_serialize() {
        static_assertions::assert_not_impl_any!(Credential: serde::Serialize);
        static_assertions::assert_not_impl_any!(Credentials: serde::Serialize);
    }

    #[test]
    fn credential_env_var_names_the_variable_for_each_tier() {
        let ollama = ProviderId::OLLAMA;
        assert_eq!(
            credential_env_var(CredentialTier::Global, None).as_deref(),
            Some("LLM_DISCOVERY_TOKEN")
        );
        assert_eq!(
            credential_env_var(CredentialTier::Global, Some(&ollama)).as_deref(),
            Some("LLM_DISCOVERY_TOKEN")
        );
        assert_eq!(
            credential_env_var(CredentialTier::Provider, Some(&ollama)).as_deref(),
            Some("LLM_DISCOVERY_TOKEN_OLLAMA")
        );
        assert_eq!(credential_env_var(CredentialTier::Provider, None), None);
        for tier in [
            CredentialTier::Endpoint,
            CredentialTier::Host,
            CredentialTier::Net,
        ] {
            assert_eq!(credential_env_var(tier, Some(&ollama)), None, "{tier:?}");
        }
    }

    #[test]
    fn credential_env_var_matches_from_env_naming_for_every_built_in_and_custom_ids() {
        let custom = ProviderId::custom("my-llama_x").expect("id");
        let ids: Vec<&ProviderId> = ProviderId::builtin_ids().iter().chain([&custom]).collect();
        for id in ids {
            let name = credential_env_var(CredentialTier::Provider, Some(id)).expect("a name");
            let creds = Credentials::from_vars([(name.clone(), "tok".to_owned())]);
            assert!(
                creds.provider_key(id).is_some(),
                "{name} did not reach {id:?}"
            );
        }
        let creds = Credentials::from_vars([(
            credential_env_var(CredentialTier::Global, None).expect("a name"),
            "tok".to_owned(),
        )]);
        assert!(creds.has_global());
    }
}
