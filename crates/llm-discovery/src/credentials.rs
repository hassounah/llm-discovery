//! Credentials and the tiers they are resolved from.
//!
//! Credentials are never serialized and never appear in `Debug`, `Display`, events or errors.
//! Header validation, `from_env` and tier resolution land in plan step 1.3.

use std::fmt;

use ipnet::IpNet;
use secrecy::SecretString;
use serde::{Deserialize, Serialize};

use crate::provider::ProviderId;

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
    header_name: Option<String>,
}

impl Credential {
    /// A bearer token.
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
        let _ = (name, value.into());
        unimplemented!("Credential::header validation lands in plan step 1.3")
    }

    /// HTTP Basic credentials.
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
}

impl fmt::Debug for Credential {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Credential({:?}, <redacted>)", self.kind)
    }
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
    Endpoint {
        /// IP literal or hostname.
        host: String,
        /// TCP port.
        port: u16,
    },
    /// Every port on one host (IP literal or name).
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

/// Credentials offered to endpoints that challenge for them.
///
/// Resolution goes from most to least specific: Endpoint, Host, Net (longest prefix), Provider,
/// Global. Deliberately not `Serialize`; `Debug` is redacted.
#[derive(Clone, Default)]
pub struct Credentials {
    global: Option<Credential>,
    providers: Vec<(ProviderId, Credential)>,
    hosts: Vec<(HostMatcher, Credential)>,
    port_guess_providers: Vec<ProviderId>,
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
    /// Custom ids such as `a-b` and `a_b` share `LLM_DISCOVERY_TOKEN_A_B`.
    #[must_use]
    pub fn from_env() -> Self {
        unimplemented!("Credentials::from_env lands in plan step 1.3")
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
        self.global.is_none() && self.providers.is_empty() && self.hosts.is_empty()
    }
}

impl fmt::Debug for Credentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Credentials")
            .field("global", &self.global.as_ref().map(|_| "<redacted>"))
            .field("providers", &self.providers.len())
            .field("hosts", &self.hosts.len())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn debug_never_prints_the_secret() {
        let c = Credential::bearer("s3cr3t-canary");
        assert_eq!(format!("{c:?}"), "Credential(Bearer, <redacted>)");
        let b = Credential::basic("alice", "s3cr3t-canary");
        assert_eq!(format!("{b:?}"), "Credential(Basic, <redacted>)");
        let creds = Credentials::bearer("s3cr3t-canary")
            .for_provider(ProviderId::VLLM, Credential::bearer("s3cr3t-canary"));
        let rendered = format!("{creds:?}");
        assert!(!rendered.contains("s3cr3t-canary"), "{rendered}");
    }

    #[test]
    fn kinds_and_emptiness() {
        assert_eq!(Credential::bearer("t").kind(), CredentialKind::Bearer);
        assert_eq!(Credential::basic("u", "p").kind(), CredentialKind::Basic);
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
}
