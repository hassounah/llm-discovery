//! Discovered endpoints and models.
//!
//! Result types have public fields, are `#[non_exhaustive]`, and implement `Serialize` and
//! `Deserialize`. They have no `Default`: a missing required field is a deserialization error.
//! Field-level serde defaults appear only on optional and collection fields.

use std::collections::BTreeSet;
use std::fmt;

use serde::de::{self, Deserializer};
use serde::ser::Serializer;
use serde::{Deserialize, Serialize};
use url::Url;

use crate::provider::ProviderId;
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
    /// Tool calling.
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
        let origin = "ftp://host:21 (path and query removed)".to_owned();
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
}
