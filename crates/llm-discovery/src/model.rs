//! Discovered endpoints and models.
//!
//! Result types have public fields, are `#[non_exhaustive]`, and implement `Serialize` and
//! `Deserialize`. They have no `Default`: a missing required field is a deserialization error.
//! Field-level serde defaults appear only on optional and collection fields.

use std::collections::BTreeSet;
use std::fmt;
use std::net::IpAddr;

use serde::de::{self, Deserializer};
use serde::ser::Serializer;
use serde::{Deserialize, Serialize};
use url::{Host, Url};

use crate::credentials::CredentialTier;
use crate::provider::{ProviderId, Providers};
use crate::sanitize;
use crate::target::HostRef;

/// Serde helpers that write URLs without a trailing slash.
pub(crate) mod url_serde {
    use super::{Deserialize, Deserializer, Serializer, Url, de};

    pub(crate) fn serialize<S: Serializer>(url: &Url, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(url.as_str().trim_end_matches('/'))
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Url, D::Error> {
        let raw = String::deserialize(d)?;
        Url::parse(&raw).map_err(de::Error::custom)
    }
}

/// Serde helpers for optional URLs written without a trailing slash.
mod opt_url_serde {
    use super::{Deserialize, Deserializer, Serializer, Url, de};

    pub(super) fn serialize<S: Serializer>(url: &Option<Url>, s: S) -> Result<S::Ok, S::Error> {
        match url {
            Some(u) => s.serialize_str(u.as_str().trim_end_matches('/')),
            None => s.serialize_none(),
        }
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Option<Url>, D::Error> {
        let raw = Option::<String>::deserialize(d)?;
        raw.map(|r| Url::parse(&r).map_err(de::Error::custom))
            .transpose()
    }
}

/// Serde helpers for URL lists written without trailing slashes.
mod vec_url_serde {
    use super::{Deserialize, Deserializer, Serializer, Url, de};
    use serde::ser::SerializeSeq;

    pub(super) fn serialize<S: Serializer>(urls: &[Url], s: S) -> Result<S::Ok, S::Error> {
        let mut seq = s.serialize_seq(Some(urls.len()))?;
        for u in urls {
            seq.serialize_element(u.as_str().trim_end_matches('/'))?;
        }
        seq.end()
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<Url>, D::Error> {
        Vec::<String>::deserialize(d)?
            .iter()
            .map(|r| Url::parse(r).map_err(de::Error::custom))
            .collect()
    }
}

/// A server that answered, with how it was identified.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiscoveredEndpoint {
    /// The origin, for example `http://192.168.1.20:11434` (no trailing slash).
    #[serde(with = "url_serde")]
    pub base_url: Url,
    /// The OpenAI-compatible base, for example `http://192.168.1.20:11434/v1`.
    #[serde(
        default,
        with = "opt_url_serde",
        skip_serializing_if = "Option::is_none"
    )]
    pub openai_base_url: Option<Url>,
    /// The host the endpoint was found on.
    pub host: HostRef,
    /// The TCP port.
    pub port: u16,
    /// The identified provider, when there is one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider: Option<ProviderId>,
    /// The provider's display name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider_name: Option<String>,
    /// The server version, resolved before `ProviderIdentified`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    /// How the provider was identified.
    pub identification: Identification,
    /// Whether the endpoint wanted credentials.
    pub auth: AuthStatus,
    /// The TLS state of the connection.
    pub tls: TlsStatus,
    /// How the endpoint reached the scan.
    pub source: Source,
    /// The credential tier of a key the scan sent for this record's provider, when it set `auth` to
    /// `Authenticated` or `Rejected`.
    ///
    /// `None` for every other `auth`, for records built by hand and for records from older caches. It is
    /// also `None` when the scan sent a provider's key to a guessed provider and the endpoint then
    /// turned out to be another one: the tier would name a variable whose key was never sent here.
    /// [`credential_env_var`](crate::credential_env_var) names the variable behind a tier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub credential_tier: Option<CredentialTier>,
    /// The same server seen at other local addresses.
    ///
    /// Populated on stream and outcome endpoints; empty on model copies.
    #[serde(default, with = "vec_url_serde", skip_serializing_if = "Vec::is_empty")]
    pub also_reachable_at: Vec<Url>,
}

impl fmt::Display for DiscoveredEndpoint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let provider = self.provider.as_ref().map_or("unknown", ProviderId::as_str);
        write!(
            f,
            "{provider}  {}",
            self.base_url.as_str().trim_end_matches('/')
        )
    }
}

impl DiscoveredEndpoint {
    /// An endpoint for a server the caller names, without a scan.
    ///
    /// `origin` must be `http` or `https` with a host, no username or password, no query or fragment,
    /// and a path of `/` or none. The rest is an honest unknown: no provider, `Unidentified`,
    /// `AuthStatus::Unknown`, no credential tier, [`TlsStatus::None`] for http and [`TlsStatus::Unknown`]
    /// for https, and [`Source::Manual`].
    ///
    /// A host name is not resolved: the record gets the unspecified address plus the name, and
    /// [`has_resolved_host`](Self::has_resolved_host) is `false`. Only this constructor makes that
    /// placeholder.
    ///
    /// # Errors
    ///
    /// Returns an [`EndpointUrlError`] naming the problem. It shows only `scheme://host:port`, never the
    /// path, query or credentials.
    pub fn new(origin: &Url) -> Result<Self, EndpointUrlError> {
        let redacted = || {
            let mut s = format!("{}://", origin.scheme());
            if let Some(host) = origin.host_str() {
                s.push_str(host);
            }
            if let Some(port) = origin.port() {
                s.push_str(&format!(":{port}"));
            }
            s.push_str(" (path and query removed)");
            s
        };
        let https = match origin.scheme() {
            "http" => false,
            "https" => true,
            _ => return Err(EndpointUrlError::UnsupportedScheme { origin: redacted() }),
        };
        let host = match origin.host() {
            None => return Err(EndpointUrlError::NoHost),
            Some(Host::Ipv4(ip)) => HostRef::from_ip(IpAddr::V4(ip)),
            Some(Host::Ipv6(ip)) => HostRef::from_ip(IpAddr::V6(ip)),
            Some(Host::Domain(name)) => HostRef::unresolved(name.to_owned()),
        };
        if !origin.username().is_empty() || origin.password().is_some() {
            return Err(EndpointUrlError::Userinfo { origin: redacted() });
        }
        if !matches!(origin.path(), "" | "/")
            || origin.query().is_some()
            || origin.fragment().is_some()
        {
            return Err(EndpointUrlError::NotAnOrigin { origin: redacted() });
        }
        let port = origin
            .port_or_known_default()
            .unwrap_or(if https { 443 } else { 80 });
        Ok(Self {
            base_url: origin.clone(),
            openai_base_url: None,
            host,
            port,
            provider: None,
            provider_name: None,
            version: None,
            identification: Identification {
                confidence: Confidence::Unidentified,
                rule: None,
                ambiguous: false,
                alternatives: Vec::new(),
            },
            auth: AuthStatus::Unknown,
            tls: if https {
                TlsStatus::Unknown
            } else {
                TlsStatus::None
            },
            source: Source::Manual,
            credential_tier: None,
            also_reachable_at: Vec::new(),
        })
    }

    /// Labels the endpoint with a provider the caller knows it is.
    ///
    /// Sets [`Confidence::Declared`] and clears any rule, ambiguity and alternatives. For a built-in
    /// provider it also sets the display name and the OpenAI-compatible base URL.
    #[must_use]
    pub fn with_provider(mut self, provider: ProviderId) -> Self {
        if let Some(def) = Providers::builtin().get(&provider) {
            self.provider_name = Some(sanitize::sanitize_display(def.display_name()).into_owned());
            let mut url = self.base_url.clone();
            url.set_path(def.openai_base_path());
            self.openai_base_url = Some(url);
        }
        self.provider = Some(provider);
        self.identification = Identification {
            confidence: Confidence::Declared,
            rule: None,
            ambiguous: false,
            alternatives: Vec::new(),
        };
        self
    }

    /// Sets the OpenAI-compatible base URL.
    #[must_use]
    pub fn with_openai_base_url(mut self, url: Url) -> Self {
        self.openai_base_url = Some(url);
        self
    }

    /// Whether the host is a real address. `false` for an endpoint made by [`DiscoveredEndpoint::new`]
    /// from a host name, which has not been resolved.
    #[must_use]
    pub fn has_resolved_host(&self) -> bool {
        !self.host.ip.is_unspecified()
    }
}

/// How a provider was identified.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Identification {
    /// How sure the identification is.
    pub confidence: Confidence,
    /// The name of the rule that matched: `+`-joined lowercase check tags.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rule: Option<String>,
    /// Whether an emulation guard was blocked or unknown, so another provider may be behind it.
    ///
    /// This field alone carries a serde default, because `false` is skipped when serializing.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub ambiguous: bool,
    /// Other providers the endpoint could be.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub alternatives: Vec<ProviderId>,
}

/// How sure an identification is.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Confidence {
    /// A strong, specific rule matched.
    Confirmed,
    /// A weaker rule matched.
    Probable,
    /// Only the port suggested the provider.
    PortGuess,
    /// Nothing matched.
    Unidentified,
    /// The caller named the provider; nothing was probed. Never produced by a scan.
    Declared,
}

/// Whether an endpoint required credentials.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuthStatus {
    /// Answered without credentials.
    NotRequired,
    /// Demanded credentials and none were available.
    Required,
    /// Accepted the credentials offered.
    Authenticated,
    /// Rejected the credentials offered.
    Rejected,
    /// Not determined.
    Unknown,
}

/// The TLS state of an endpoint.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TlsStatus {
    /// Plain HTTP.
    None,
    /// The certificate verified.
    Verified,
    /// The certificate was not verified (`accept_invalid_certs`).
    Unverified,
    /// The handshake or verification failed.
    Failed {
        /// The sanitized, length-capped reason.
        reason: String,
    },
    /// Not determined, as for a record built by hand for an https origin. Never produced by a scan.
    Unknown,
}

/// How an endpoint reached the scan.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    /// Found by scanning the targets.
    Target,
    /// Supplied as a hint.
    Hint,
    /// Probed directly with `probe`.
    Probe,
    /// Built by the caller, not found by a scan.
    Manual,
}

/// One model on one endpoint. What `scan()` returns and what the TUI copies.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiscoveredModel {
    /// The JSON interchange version. Currently 1.
    pub schema_version: u32,
    /// The endpoint serving the model. `also_reachable_at` is always empty here.
    pub endpoint: DiscoveredEndpoint,
    /// The model's details.
    pub card: ModelCard,
}

impl DiscoveredModel {
    /// A record for an endpoint and a model, built without a scan.
    #[must_use]
    pub fn new(endpoint: DiscoveredEndpoint, card: ModelCard) -> Self {
        Self {
            schema_version: 1,
            endpoint,
            card,
        }
    }

    /// A record for the server at `url` and the model `model_id`, built without a scan.
    ///
    /// # Errors
    ///
    /// Returns an [`EndpointUrlError`] when `url` is not an origin, as [`DiscoveredEndpoint::new`]
    /// describes. A string that is not a URL at all reports [`EndpointUrlError::NoHost`], so the error
    /// never repeats the input.
    pub fn at(url: &str, model_id: &str) -> Result<Self, EndpointUrlError> {
        let origin = Url::parse(url).map_err(|_| EndpointUrlError::NoHost)?;
        Ok(Self::new(
            DiscoveredEndpoint::new(&origin)?,
            ModelCard::new(model_id),
        ))
    }

    /// The model id to send in requests.
    #[must_use]
    pub fn id(&self) -> &str {
        &self.card.id
    }

    /// The endpoint origin.
    #[must_use]
    pub fn base_url(&self) -> &Url {
        &self.endpoint.base_url
    }

    /// The OpenAI-compatible base URL, when the provider has one.
    #[must_use]
    pub fn openai_base_url(&self) -> Option<&Url> {
        self.endpoint.openai_base_url.as_ref()
    }

    /// The provider, when identified.
    #[must_use]
    pub fn provider(&self) -> Option<&ProviderId> {
        self.endpoint.provider.as_ref()
    }

    /// The upsert key: the endpoint origin and the model id.
    #[must_use]
    pub fn key(&self) -> (Url, String) {
        (self.endpoint.base_url.clone(), self.card.id.clone())
    }
}

impl fmt::Display for DiscoveredModel {
    /// Formats as `ollama  http://192.168.1.20:11434/v1  llama3.2:latest`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let provider = self.provider().map_or("unknown", ProviderId::as_str);
        let url = self.openai_base_url().unwrap_or_else(|| self.base_url());
        write!(
            f,
            "{provider}  {}  {}",
            url.as_str().trim_end_matches('/'),
            self.card.id
        )
    }
}

/// A model's details. Every id and string comes from an untrusted server and is sanitized.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelCard {
    /// The exact id to send.
    pub id: String,
    /// A friendlier name, when the server gives one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display_name: Option<String>,
    /// The context the server will accept right now.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub served_context_length: Option<u64>,
    /// The model's trained or maximum context.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trained_context_length: Option<u64>,
    /// What the model can do.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub features: BTreeSet<ModelFeature>,
    /// The quantization, for example `Q4_K_M`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quantization: Option<String>,
    /// The parameter count, for example `3.2B`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameter_size: Option<String>,
    /// The model family, for example `llama`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub family: Option<String>,
    /// The file format, for example `gguf`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
    /// The size on disk in bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size_bytes: Option<u64>,
    /// Whether the model is loaded.
    pub load_state: LoadState,
    /// Whether the model is a remote passthrough (LiteLLM only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remote: Option<bool>,
    /// Whether enrichment ran for this card.
    pub enriched: bool,
}

impl ModelCard {
    /// A card with only an id and a load state, as a model list produces it.
    pub(crate) fn basic(id: String, load_state: LoadState) -> Self {
        Self {
            id,
            display_name: None,
            served_context_length: None,
            trained_context_length: None,
            features: BTreeSet::new(),
            quantization: None,
            parameter_size: None,
            family: None,
            format: None,
            size_bytes: None,
            load_state,
            remote: None,
            enriched: false,
        }
    }

    /// A card for a model the caller names, with only an id and an unknown load state.
    ///
    /// Infallible: the id is taken as given. For ids from a server, use [`ModelCard::new_checked`].
    #[must_use]
    pub fn new(id: impl Into<String>) -> Self {
        Self::basic(id.into(), LoadState::Unknown)
    }

    /// Like [`ModelCard::new`], but applies the scan's id rule: `None` for an id that is empty, longer
    /// than 512 bytes, or contains hidden or invisible characters.
    #[must_use]
    pub fn new_checked(id: &str) -> Option<Self> {
        sanitize::valid_id(id).map(Self::new)
    }
}

/// Why a URL is not a usable endpoint origin. Every variant prints only `scheme://host:port` and
/// "(path and query removed)", never the path, query or credentials.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum EndpointUrlError {
    /// The scheme is not `http` or `https`.
    #[error("{origin}: only http and https are supported")]
    UnsupportedScheme {
        /// The redacted origin, `scheme://host:port (path and query removed)`.
        origin: String,
    },
    /// The URL has no host.
    #[error("the URL has no host")]
    NoHost,
    /// The URL carries a username or password.
    #[error("{origin}: the URL must not contain credentials")]
    Userinfo {
        /// The redacted origin, `scheme://host:port (path and query removed)`.
        origin: String,
    },
    /// The URL has a path, query or fragment.
    #[error("{origin}: expected an origin (scheme://host:port) with no path, query or fragment")]
    NotAnOrigin {
        /// The redacted origin, `scheme://host:port (path and query removed)`.
        origin: String,
    },
}

/// What a model can do. `Other` carries a provider-specific feature name.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ModelFeature {
    /// Chat completion.
    Chat,
    /// Text completion.
    Completion,
    /// Embeddings.
    Embedding,
    /// Re-ranking.
    Rerank,
    /// Image input.
    Vision,
    /// Tool calling. Set only from the provider's own signal (a capability field, SGLang's
    /// `tool_call_parser` or llama.cpp's chat-template caps). A missing `Tools` means *not reported*,
    /// not *unsupported*.
    Tools,
    /// Reasoning traces.
    Reasoning,
    /// Audio input or output.
    Audio,
    /// Any other feature, as the bare string the server reported.
    Other(String),
}

impl ModelFeature {
    fn as_name(&self) -> &str {
        match self {
            Self::Chat => "chat",
            Self::Completion => "completion",
            Self::Embedding => "embedding",
            Self::Rerank => "rerank",
            Self::Vision => "vision",
            Self::Tools => "tools",
            Self::Reasoning => "reasoning",
            Self::Audio => "audio",
            Self::Other(s) => s,
        }
    }
}

impl Serialize for ModelFeature {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_name())
    }
}

impl<'de> Deserialize<'de> for ModelFeature {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        Ok(match s.as_str() {
            "chat" => Self::Chat,
            "completion" => Self::Completion,
            "embedding" => Self::Embedding,
            "rerank" => Self::Rerank,
            "vision" => Self::Vision,
            "tools" => Self::Tools,
            "reasoning" => Self::Reasoning,
            "audio" => Self::Audio,
            _ => Self::Other(s),
        })
    }
}

/// Whether a model is resident in memory.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoadState {
    /// Loaded and ready.
    Loaded,
    /// Available but not loaded.
    NotLoaded,
    /// Loading now.
    Loading,
    /// Idle and unloaded to save memory.
    Sleeping,
    /// The server does not say.
    #[default]
    Unknown,
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn sample_endpoint() -> DiscoveredEndpoint {
        DiscoveredEndpoint {
            base_url: Url::parse("http://192.168.1.20:11434").unwrap(),
            openai_base_url: Some(Url::parse("http://192.168.1.20:11434/v1").unwrap()),
            host: HostRef::from_ip("192.168.1.20".parse().unwrap()),
            port: 11434,
            provider: Some(ProviderId::OLLAMA),
            provider_name: Some("Ollama".into()),
            version: Some("0.13.1".into()),
            identification: Identification {
                confidence: Confidence::Probable,
                rule: Some("root_text+api_version".into()),
                ambiguous: false,
                alternatives: vec![],
            },
            auth: AuthStatus::NotRequired,
            tls: TlsStatus::None,
            source: Source::Target,
            credential_tier: None,
            also_reachable_at: vec![],
        }
    }

    pub(crate) fn sample_model() -> DiscoveredModel {
        DiscoveredModel {
            schema_version: 1,
            endpoint: sample_endpoint(),
            card: ModelCard {
                id: "llama3.2:latest".into(),
                display_name: None,
                served_context_length: Some(4096),
                trained_context_length: Some(131_072),
                features: BTreeSet::from([ModelFeature::Completion, ModelFeature::Tools]),
                quantization: Some("Q4_K_M".into()),
                parameter_size: Some("3.2B".into()),
                family: Some("llama".into()),
                format: Some("gguf".into()),
                size_bytes: Some(2_019_393_189),
                load_state: LoadState::Loaded,
                remote: None,
                enriched: true,
            },
        }
    }

    #[test]
    fn display_matches_the_documented_shape() {
        let m = sample_model();
        assert_eq!(
            m.to_string(),
            "ollama  http://192.168.1.20:11434/v1  llama3.2:latest"
        );
        assert_eq!(m.endpoint.to_string(), "ollama  http://192.168.1.20:11434");
        assert_eq!(m.id(), "llama3.2:latest");
        assert_eq!(m.provider(), Some(&ProviderId::OLLAMA));
        assert_eq!(
            m.key(),
            (m.base_url().clone(), "llama3.2:latest".to_owned())
        );
    }

    #[test]
    fn documented_json_shape_round_trips() {
        let m = sample_model();
        let value = serde_json::to_value(&m).unwrap();
        assert_eq!(value["endpoint"]["base_url"], "http://192.168.1.20:11434");
        assert_eq!(
            value["endpoint"]["openai_base_url"],
            "http://192.168.1.20:11434/v1"
        );
        assert_eq!(value["endpoint"]["tls"]["kind"], "none");
        assert_eq!(value["endpoint"]["auth"], "not_required");
        assert!(
            value["endpoint"]["identification"]
                .get("ambiguous")
                .is_none()
        );
        assert_eq!(
            value["card"]["features"],
            serde_json::json!(["completion", "tools"])
        );
        let back: DiscoveredModel = serde_json::from_value(value).unwrap();
        assert_eq!(back, m);
    }

    #[test]
    fn required_fields_stay_required() {
        let m = sample_model();
        let mut value = serde_json::to_value(&m).unwrap();
        value["card"].as_object_mut().unwrap().remove("enriched");
        assert!(serde_json::from_value::<DiscoveredModel>(value).is_err());
        let mut value = serde_json::to_value(&m).unwrap();
        value.as_object_mut().unwrap().remove("schema_version");
        assert!(serde_json::from_value::<DiscoveredModel>(value).is_err());
    }

    #[test]
    fn ambiguous_round_trips_when_true() {
        let mut m = sample_model();
        m.endpoint.identification.ambiguous = true;
        m.endpoint.identification.alternatives = vec![ProviderId::LOCALAI];
        let back: DiscoveredModel =
            serde_json::from_str(&serde_json::to_string(&m).unwrap()).unwrap();
        assert!(back.endpoint.identification.ambiguous);
        assert_eq!(
            back.endpoint.identification.alternatives,
            vec![ProviderId::LOCALAI]
        );
    }

    #[test]
    fn model_feature_serializes_as_bare_strings() {
        assert_eq!(
            serde_json::to_string(&ModelFeature::Vision).unwrap(),
            "\"vision\""
        );
        assert_eq!(
            serde_json::to_string(&ModelFeature::Other("fim".into())).unwrap(),
            "\"fim\""
        );
        let parsed: ModelFeature = serde_json::from_str("\"tools\"").unwrap();
        assert_eq!(parsed, ModelFeature::Tools);
        let unknown: ModelFeature = serde_json::from_str("\"speculative\"").unwrap();
        assert_eq!(unknown, ModelFeature::Other("speculative".into()));
    }

    #[test]
    fn tls_status_is_internally_tagged() {
        let failed = TlsStatus::Failed {
            reason: "unknown issuer".into(),
        };
        assert_eq!(
            serde_json::to_value(&failed).unwrap(),
            serde_json::json!({"kind": "failed", "reason": "unknown issuer"})
        );
        let back: TlsStatus = serde_json::from_str(r#"{"kind":"verified"}"#).unwrap();
        assert_eq!(back, TlsStatus::Verified);
    }

    #[test]
    fn trd_example_card_snapshot() {
        let json = serde_json::to_string_pretty(&sample_model()).unwrap();
        insta::assert_snapshot!("trd_example_card", json);
    }

    #[test]
    fn unknown_fields_are_accepted_and_optional_ones_default() {
        let mut value = serde_json::to_value(sample_model()).unwrap();
        value["future_field"] = serde_json::json!(1);
        value["card"]["another"] = serde_json::json!("x");
        value["endpoint"].as_object_mut().unwrap().remove("version");
        let back: DiscoveredModel = serde_json::from_value(value).unwrap();
        assert_eq!(back.endpoint.version, None);
        assert!(back.endpoint.also_reachable_at.is_empty());
    }

    #[test]
    fn urls_never_serialize_with_a_trailing_slash() {
        let mut m = sample_model();
        m.endpoint.also_reachable_at = vec![Url::parse("http://127.0.0.1:11434").unwrap()];
        let value = serde_json::to_value(&m).unwrap();
        assert_eq!(
            value["endpoint"]["also_reachable_at"],
            serde_json::json!(["http://127.0.0.1:11434"])
        );
        let back: DiscoveredModel = serde_json::from_value(value.clone()).unwrap();
        assert_eq!(back, m);
        assert_eq!(value["endpoint"]["base_url"], "http://192.168.1.20:11434");
    }

    #[test]
    fn load_state_defaults_to_unknown() {
        assert_eq!(LoadState::default(), LoadState::Unknown);
    }

    #[test]
    fn model_card_new_is_unchecked_and_unknown() {
        let card = ModelCard::new("llama3:8b");
        assert_eq!(card.id, "llama3:8b");
        assert_eq!(card.load_state, LoadState::Unknown);
        assert!(!card.enriched);
        assert_eq!(ModelCard::new(String::from("")).id, "");
    }

    #[test]
    fn model_card_new_checked_applies_the_id_rule() {
        assert_eq!(ModelCard::new_checked("ok-id").unwrap().id, "ok-id");
        assert!(ModelCard::new_checked("").is_none());
        assert!(ModelCard::new_checked("a\u{1b}b").is_none());
        assert!(ModelCard::new_checked("a\u{200b}b").is_none());
        assert!(ModelCard::new_checked(&"x".repeat(513)).is_none());
    }

    #[test]
    fn endpoint_url_error_display_names_the_origin_only() {
        let origin = "ftp://host:2121 (path and query removed)".to_owned();
        let e = EndpointUrlError::UnsupportedScheme {
            origin: origin.clone(),
        };
        assert_eq!(
            e.to_string(),
            format!("{origin}: only http and https are supported")
        );
        assert_eq!(EndpointUrlError::NoHost.to_string(), "the URL has no host");
        let e = EndpointUrlError::Userinfo {
            origin: origin.clone(),
        };
        assert!(e.to_string().contains("must not contain credentials"));
        let e = EndpointUrlError::NotAnOrigin { origin };
        assert!(e.to_string().contains("no path, query or fragment"));
    }

    fn origin(s: &str) -> Result<DiscoveredEndpoint, EndpointUrlError> {
        DiscoveredEndpoint::new(&Url::parse(s).unwrap())
    }

    #[test]
    fn new_accepts_http_ip_origin() {
        let ep = origin("http://192.168.1.20:11434").unwrap();
        assert_eq!(ep.port, 11434);
        assert_eq!(ep.host.ip, "192.168.1.20".parse::<IpAddr>().unwrap());
        assert!(ep.host.hostname.is_none());
        assert!(ep.has_resolved_host());
        assert_eq!(ep.tls, TlsStatus::None);
        assert_eq!(ep.source, Source::Manual);
        assert_eq!(ep.auth, AuthStatus::Unknown);
        assert_eq!(ep.identification.confidence, Confidence::Unidentified);
        assert!(ep.provider.is_none() && ep.openai_base_url.is_none());
    }

    #[test]
    fn new_accepts_https_name_with_sentinel_host_and_default_port() {
        let ep = origin("https://llm.example.com/").unwrap();
        assert_eq!(ep.port, 443);
        assert_eq!(ep.tls, TlsStatus::Unknown);
        assert!(!ep.has_resolved_host());
        assert_eq!(ep.host.hostname.as_deref(), Some("llm.example.com"));
        assert_eq!(origin("http://localhost").unwrap().port, 80);
        assert!(origin("http://[::1]:8080").unwrap().has_resolved_host());
    }

    #[test]
    fn new_rejects_each_bad_origin_without_leaking() {
        let e = origin("ftp://user:s3cr3t-canary@host:2121/p?q=1").unwrap_err();
        assert!(matches!(e, EndpointUrlError::UnsupportedScheme { .. }));
        assert_eq!(
            e.to_string(),
            "ftp://host:2121 (path and query removed): only http and https are supported"
        );
        let e = DiscoveredEndpoint::new(
            &Url::parse("http:/").unwrap_or_else(|_| Url::parse("file:///tmp").unwrap()),
        )
        .unwrap_err();
        assert!(matches!(e, EndpointUrlError::UnsupportedScheme { .. }));
        let e = origin("http://user:s3cr3t-canary@host:8080/p?k=s3cr3t-canary").unwrap_err();
        assert!(matches!(e, EndpointUrlError::Userinfo { .. }));
        assert!(!e.to_string().contains("canary"));
        assert!(!e.to_string().contains("/p"));
        assert!(
            e.to_string()
                .starts_with("http://host:8080 (path and query removed)")
        );
        let e = origin("http://u@host").unwrap_err();
        assert!(matches!(e, EndpointUrlError::Userinfo { .. }));
        for bad in [
            "http://host/v1",
            "http://host/?k=s3cr3t-canary",
            "http://host/#frag",
        ] {
            let e = origin(bad).unwrap_err();
            assert!(matches!(e, EndpointUrlError::NotAnOrigin { .. }), "{bad}");
            assert!(!e.to_string().contains("canary"));
        }
    }

    #[test]
    fn at_reports_no_host_for_text_that_is_not_a_url() {
        let e = DiscoveredModel::at("not a url", "m").unwrap_err();
        assert_eq!(e, EndpointUrlError::NoHost);
    }

    #[test]
    fn with_provider_declares_and_sets_openai_base_for_builtins() {
        let ep = origin("http://10.0.0.5:11434")
            .unwrap()
            .with_provider(ProviderId::OLLAMA);
        assert_eq!(ep.provider, Some(ProviderId::OLLAMA));
        assert_eq!(ep.provider_name.as_deref(), Some("Ollama"));
        assert_eq!(ep.identification.confidence, Confidence::Declared);
        assert_eq!(
            ep.openai_base_url.unwrap().as_str(),
            "http://10.0.0.5:11434/v1"
        );
        let custom = origin("http://10.0.0.5:9")
            .unwrap()
            .with_provider(ProviderId::custom("acme").unwrap());
        assert_eq!(custom.identification.confidence, Confidence::Declared);
        assert!(custom.provider_name.is_none() && custom.openai_base_url.is_none());
    }

    #[test]
    fn with_openai_base_url_sets_it() {
        let u = Url::parse("http://h:1/api/v1").unwrap();
        let ep = origin("http://h:1")
            .unwrap()
            .with_openai_base_url(u.clone());
        assert_eq!(ep.openai_base_url, Some(u));
    }

    #[test]
    fn declared_orders_after_unidentified() {
        assert!(Confidence::Declared > Confidence::Unidentified);
    }

    #[test]
    fn discovered_model_at_and_new() {
        let m = DiscoveredModel::at("http://localhost:11434", "llama3").unwrap();
        assert_eq!(m.id(), "llama3");
        assert_eq!(m.schema_version, 1);
        assert_eq!(m.base_url().as_str(), "http://localhost:11434/");
        assert!(DiscoveredModel::at("http://h/path", "m").is_err());
    }

    #[test]
    fn manual_records_round_trip_through_json() {
        for url in ["http://localhost:11434", "https://h.example:8443"] {
            let m = DiscoveredModel::at(url, "m").unwrap();
            let json = serde_json::to_string(&m).unwrap();
            assert_eq!(serde_json::from_str::<DiscoveredModel>(&json).unwrap(), m);
        }
        let mut ep = sample_endpoint();
        ep.identification.confidence = Confidence::Declared;
        let json = serde_json::to_value(&ep).unwrap();
        assert_eq!(json["identification"]["confidence"], "declared");
        assert_eq!(json["source"], "target");
        assert_eq!(serde_json::to_value(Source::Manual).unwrap(), "manual");
        assert_eq!(
            serde_json::to_value(TlsStatus::Unknown).unwrap()["kind"],
            "unknown"
        );
    }

    #[test]
    fn credential_tier_round_trips_and_an_old_record_deserializes_to_none() {
        let mut ep = sample_endpoint();
        assert_eq!(ep.credential_tier, None);
        let json = serde_json::to_value(&ep).unwrap();
        assert!(json.get("credential_tier").is_none(), "none is skipped");
        let back: DiscoveredEndpoint = serde_json::from_value(json).unwrap();
        assert_eq!(back.credential_tier, None);
        for tier in [
            CredentialTier::Endpoint,
            CredentialTier::Host,
            CredentialTier::Net,
            CredentialTier::Provider,
            CredentialTier::Global,
        ] {
            ep.credential_tier = Some(tier);
            let json = serde_json::to_value(&ep).unwrap();
            let back: DiscoveredEndpoint = serde_json::from_value(json.clone()).unwrap();
            assert_eq!(back.credential_tier, Some(tier));
            assert!(json["credential_tier"].is_string());
        }
    }

    #[test]
    fn the_d43_constructors_leave_the_tier_unset() {
        let ep = DiscoveredEndpoint::new(&Url::parse("http://h:1").unwrap()).unwrap();
        assert_eq!(ep.credential_tier, None);
    }
}
