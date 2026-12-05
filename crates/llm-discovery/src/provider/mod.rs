//! Provider identifiers and the provider registry.
//!
//! Step 1.0 declares the public shape. The registry mechanics, `FromStr` suggestions and the built-in
//! table land in plan steps 1.4 and 2.2.

#![deny(clippy::indexing_slicing)]

mod def;

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fmt;
use std::str::FromStr;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

pub use def::{ProviderDef, ProviderDefError};

const MAX_ID_LEN: usize = 48;

/// A stable, validated provider id: `[a-z0-9_-]{1,48}`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct ProviderId(Cow<'static, str>);

impl ProviderId {
    /// Ollama (`"ollama"`).
    pub const OLLAMA: Self = Self(Cow::Borrowed("ollama"));
    /// vLLM (`"vllm"`).
    pub const VLLM: Self = Self(Cow::Borrowed("vllm"));
    /// SGLang (`"sglang"`).
    pub const SGLANG: Self = Self(Cow::Borrowed("sglang"));
    /// llama.cpp server (`"llama_cpp"`).
    pub const LLAMA_CPP: Self = Self(Cow::Borrowed("llama_cpp"));
    /// LM Studio (`"lm_studio"`).
    pub const LM_STUDIO: Self = Self(Cow::Borrowed("lm_studio"));
    /// KoboldCpp (`"koboldcpp"`).
    pub const KOBOLDCPP: Self = Self(Cow::Borrowed("koboldcpp"));
    /// TabbyAPI (`"tabby_api"`).
    pub const TABBY_API: Self = Self(Cow::Borrowed("tabby_api"));
    /// LocalAI (`"localai"`).
    pub const LOCALAI: Self = Self(Cow::Borrowed("localai"));
    /// Xinference (`"xinference"`).
    pub const XINFERENCE: Self = Self(Cow::Borrowed("xinference"));
    /// Hugging Face Text Generation Inference (`"tgi"`).
    pub const TGI: Self = Self(Cow::Borrowed("tgi"));
    /// LiteLLM proxy (`"litellm"`).
    pub const LITELLM: Self = Self(Cow::Borrowed("litellm"));
    /// The generic OpenAI-compatible fallback (`"openai_compatible"`).
    pub const OPENAI_COMPATIBLE: Self = Self(Cow::Borrowed("openai_compatible"));

    /// Creates a custom id.
    ///
    /// # Errors
    ///
    /// Returns [`ProviderIdError`] unless the id matches `[a-z0-9_-]{1,48}`.
    pub fn custom(id: impl Into<String>) -> Result<Self, ProviderIdError> {
        let id = id.into();
        let valid = !id.is_empty()
            && id.len() <= MAX_ID_LEN
            && id
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-');
        if valid {
            Ok(Self(Cow::Owned(id)))
        } else {
            Err(ProviderIdError { id })
        }
    }

    /// The id as a string slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// The upper-case environment suffix: `-` becomes `_`, so `llama_cpp` gives `LLAMA_CPP`.
    #[must_use]
    pub fn env_suffix(&self) -> String {
        self.0
            .chars()
            .map(|c| {
                if c == '-' {
                    '_'
                } else {
                    c.to_ascii_uppercase()
                }
            })
            .collect()
    }

    /// The twelve built-in ids: the eleven providers plus the OpenAI-compatible fallback.
    #[must_use]
    pub fn builtin_ids() -> &'static [ProviderId] {
        static BUILTIN: [ProviderId; 12] = [
            ProviderId::OLLAMA,
            ProviderId::VLLM,
            ProviderId::SGLANG,
            ProviderId::LLAMA_CPP,
            ProviderId::LM_STUDIO,
            ProviderId::KOBOLDCPP,
            ProviderId::TABBY_API,
            ProviderId::LOCALAI,
            ProviderId::XINFERENCE,
            ProviderId::TGI,
            ProviderId::LITELLM,
            ProviderId::OPENAI_COMPATIBLE,
        ];
        &BUILTIN
    }
}

/// A provider id that does not match `[a-z0-9_-]{1,48}`.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("invalid provider id '{id}': ids must match [a-z0-9_-]{{1,48}}")]
pub struct ProviderIdError {
    id: String,
}

impl TryFrom<String> for ProviderId {
    type Error = ProviderIdError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::custom(value)
    }
}

impl From<ProviderId> for String {
    fn from(id: ProviderId) -> Self {
        id.0.into_owned()
    }
}

impl FromStr for ProviderId {
    type Err = ProvidersError;

    /// Accepts known ids only, with a "did you mean" suggestion for near misses.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let _ = s;
        unimplemented!("ProviderId::from_str lands in plan step 1.4")
    }
}

impl fmt::Display for ProviderId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// The provider registry used by a scan.
///
/// Disabled definitions still act as emulation guards.
#[derive(Debug, Clone)]
pub struct Providers {
    entries: Vec<(Arc<ProviderDef>, bool)>,
}

impl Default for Providers {
    fn default() -> Self {
        Self::builtin()
    }
}

impl Providers {
    /// All built-in providers and the OpenAI-compatible fallback, all enabled.
    #[must_use]
    pub fn builtin() -> Self {
        unimplemented!("the built-in provider table lands in plan step 2.2")
    }

    /// Enables only `ids`. The others are kept, disabled, so they still act as guards.
    ///
    /// # Errors
    ///
    /// Returns [`ProvidersError::UnknownProvider`] for an id that is not registered.
    pub fn only(ids: impl IntoIterator<Item = ProviderId>) -> Result<Self, ProvidersError> {
        let _ = ids.into_iter().next();
        unimplemented!("registry mechanics land in plan step 1.4")
    }

    /// Adds a definition, or replaces the one with the same id.
    #[must_use]
    pub fn with(mut self, def: ProviderDef) -> Self {
        let _ = &mut self.entries;
        let _ = def;
        unimplemented!("registry mechanics land in plan step 1.4")
    }

    /// Disables a provider. It still acts as an emulation guard.
    ///
    /// # Errors
    ///
    /// Returns [`ProvidersError::UnknownProvider`] for an id that is not registered.
    pub fn without(self, id: ProviderId) -> Result<Self, ProvidersError> {
        let _ = id;
        unimplemented!("registry mechanics land in plan step 1.4")
    }

    /// Replaces a provider's default ports.
    ///
    /// # Errors
    ///
    /// Returns [`ProvidersError::UnknownProvider`] for an id that is not registered.
    pub fn set_ports(
        self,
        id: ProviderId,
        ports: impl IntoIterator<Item = u16>,
    ) -> Result<Self, ProvidersError> {
        let _ = (id, ports.into_iter().next());
        unimplemented!("registry mechanics land in plan step 1.4")
    }

    /// Adds ports to a provider's defaults.
    ///
    /// # Errors
    ///
    /// Returns [`ProvidersError::UnknownProvider`] for an id that is not registered.
    pub fn add_ports(
        self,
        id: ProviderId,
        ports: impl IntoIterator<Item = u16>,
    ) -> Result<Self, ProvidersError> {
        let _ = (id, ports.into_iter().next());
        unimplemented!("registry mechanics land in plan step 1.4")
    }

    /// Adds ports to every provider ("also check 8081 for everything").
    #[must_use]
    pub fn add_ports_all(self, ports: impl IntoIterator<Item = u16>) -> Self {
        let _ = ports.into_iter().next();
        unimplemented!("registry mechanics land in plan step 1.4")
    }

    /// The enabled definitions.
    pub fn enabled(&self) -> impl Iterator<Item = &ProviderDef> {
        self.entries
            .iter()
            .filter(|(_, enabled)| *enabled)
            .map(|(def, _)| def.as_ref())
    }

    /// Looks a definition up by id, enabled or not.
    #[must_use]
    pub fn get(&self, id: &ProviderId) -> Option<&ProviderDef> {
        self.entries
            .iter()
            .map(|(def, _)| def.as_ref())
            .find(|def| def.id() == id)
    }

    /// The deduplicated, sorted ports to sweep, with each port's provider affinity.
    #[must_use]
    pub fn port_plan(&self) -> PortPlan {
        unimplemented!("port plans land in plan step 1.4")
    }
}

/// The ports a sweep covers and which providers each port is affine to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PortPlan {
    ports: Vec<u16>,
    affinity: BTreeMap<u16, Vec<ProviderId>>,
}

/// Why a registry operation failed.
#[non_exhaustive]
#[derive(Debug, thiserror::Error)]
pub enum ProvidersError {
    /// The id is not registered.
    #[error("unknown provider '{id}'{suggestion}; valid ids: {valid}")]
    UnknownProvider {
        /// The id that was given.
        id: String,
        /// A ` (did you mean 'x'?)` style suffix, or empty.
        suggestion: String,
        /// The valid ids, comma separated.
        valid: String,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants_have_the_documented_strings() {
        assert_eq!(ProviderId::OLLAMA.as_str(), "ollama");
        assert_eq!(ProviderId::LLAMA_CPP.as_str(), "llama_cpp");
        assert_eq!(ProviderId::LM_STUDIO.as_str(), "lm_studio");
        assert_eq!(ProviderId::TABBY_API.as_str(), "tabby_api");
        assert_eq!(
            ProviderId::OPENAI_COMPATIBLE.to_string(),
            "openai_compatible"
        );
        assert_eq!(ProviderId::builtin_ids().len(), 12);
    }

    #[test]
    fn custom_ids_are_validated() {
        assert!(ProviderId::custom("my-gateway_2").is_ok());
        for bad in ["", "Upper", "with space", "a/b", &"x".repeat(49)] {
            assert!(ProviderId::custom(bad).is_err(), "{bad:?}");
        }
        assert!(ProviderId::custom("x".repeat(48)).is_ok());
        let err = ProviderId::custom("Bad").unwrap_err();
        assert_eq!(
            err.to_string(),
            "invalid provider id 'Bad': ids must match [a-z0-9_-]{1,48}"
        );
    }

    #[test]
    fn env_suffix_upper_cases_and_maps_dashes() {
        assert_eq!(ProviderId::LLAMA_CPP.env_suffix(), "LLAMA_CPP");
        assert_eq!(ProviderId::custom("a-b").unwrap().env_suffix(), "A_B");
        assert_eq!(ProviderId::custom("a_b").unwrap().env_suffix(), "A_B");
    }

    #[test]
    fn serde_round_trips_and_revalidates() {
        let json = serde_json::to_string(&ProviderId::VLLM).unwrap();
        assert_eq!(json, "\"vllm\"");
        let back: ProviderId = serde_json::from_str(&json).unwrap();
        assert_eq!(back, ProviderId::VLLM);
        assert!(serde_json::from_str::<ProviderId>("\"Not Valid\"").is_err());
    }

    #[test]
    fn unknown_provider_message_shape() {
        let e = ProvidersError::UnknownProvider {
            id: "sglan".into(),
            suggestion: " (did you mean 'sglang'?)".into(),
            valid: "ollama, sglang".into(),
        };
        assert_eq!(
            e.to_string(),
            "unknown provider 'sglan' (did you mean 'sglang'?); valid ids: ollama, sglang"
        );
    }
}
