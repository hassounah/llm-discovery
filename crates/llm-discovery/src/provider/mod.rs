//! Provider identifiers, definitions and the provider registry.
//!
//! The built-in table is in [`builtin`] (TRD 3.4); candidate ordering and guard resolution are in
//! [`order`].

#![deny(clippy::indexing_slicing)]

pub(crate) mod apply;
mod builtin;
mod def;
#[cfg(feature = "unstable-provider-dsl")]
pub mod dsl;
#[cfg(not(feature = "unstable-provider-dsl"))]
pub(crate) mod dsl;
pub(crate) mod eval;
#[cfg(test)]
pub(crate) mod matrix_tests;
pub(crate) mod order;

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::str::FromStr;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

#[cfg(feature = "unstable-provider-dsl")]
pub use def::ProviderDefBuilder;
#[cfg(not(feature = "unstable-provider-dsl"))]
#[allow(unused_imports)]
pub(crate) use def::ProviderDefBuilder;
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
        let known = Self::builtin_ids();
        if let Some(found) = known.iter().find(|id| id.as_str() == s) {
            return Ok(found.clone());
        }
        Err(unknown_provider(s, known.iter()))
    }
}

/// The error for an id that is not registered, with a "did you mean" suggestion for near misses.
fn unknown_provider<'a>(
    given: &str,
    valid: impl Iterator<Item = &'a ProviderId> + Clone,
) -> ProvidersError {
    // Short ids (`tgi`) tolerate one edit only, or every three-letter word would match.
    let limit = if given.chars().count() <= 4 { 1 } else { 2 };
    let suggestion = valid
        .clone()
        .map(|id| (strsim::damerau_levenshtein(given, id.as_str()), id))
        .filter(|(distance, _)| *distance <= limit)
        .min_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(b.1)))
        .map(|(_, id)| format!(" (did you mean '{id}'?)"))
        .unwrap_or_default();
    let valid = valid.map(ProviderId::as_str).collect::<Vec<_>>().join(", ");
    ProvidersError::UnknownProvider {
        id: crate::sanitize::sanitize_display(given)
            .chars()
            .take(48)
            .collect(),
        suggestion,
        valid,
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
        Self::from_defs(builtin::definitions())
    }

    /// Enables only `ids`. The others are kept, disabled, so they still act as guards.
    ///
    /// # Errors
    ///
    /// Returns [`ProvidersError::UnknownProvider`] for an id that is not registered.
    pub fn only(ids: impl IntoIterator<Item = ProviderId>) -> Result<Self, ProvidersError> {
        Self::builtin().restrict_to(ids)
    }

    /// A registry of exactly these definitions, all enabled. A later definition replaces an earlier
    /// one with the same id.
    pub(crate) fn from_defs(defs: impl IntoIterator<Item = ProviderDef>) -> Self {
        defs.into_iter().fold(
            Self {
                entries: Vec::new(),
            },
            Self::with,
        )
    }

    /// Enables only `ids` and disables the rest, which still act as guards.
    pub(crate) fn restrict_to(
        mut self,
        ids: impl IntoIterator<Item = ProviderId>,
    ) -> Result<Self, ProvidersError> {
        let mut wanted = BTreeSet::new();
        for id in ids {
            self.require(&id)?;
            wanted.insert(id);
        }
        for (def, enabled) in &mut self.entries {
            *enabled = wanted.contains(def.id());
        }
        Ok(self)
    }

    /// Checks that `id` is registered, with a suggestion from the registered ids if not.
    fn require(&self, id: &ProviderId) -> Result<(), ProvidersError> {
        if self.get(id).is_some() {
            Ok(())
        } else {
            Err(unknown_provider(
                id.as_str(),
                self.entries.iter().map(|(def, _)| def.id()),
            ))
        }
    }

    /// Adds a definition, or replaces the one with the same id. A replaced definition keeps its
    /// position and its enabled state; a new one is enabled.
    #[must_use]
    pub fn with(mut self, def: ProviderDef) -> Self {
        let slot = self.entries.iter_mut().find(|(d, _)| d.id() == def.id());
        match slot {
            Some((existing, _)) => *existing = Arc::new(def),
            None => self.entries.push((Arc::new(def), true)),
        }
        self
    }

    /// Disables a provider. It still acts as an emulation guard.
    ///
    /// # Errors
    ///
    /// Returns [`ProvidersError::UnknownProvider`] for an id that is not registered.
    pub fn without(mut self, id: ProviderId) -> Result<Self, ProvidersError> {
        self.require(&id)?;
        for (def, enabled) in &mut self.entries {
            if def.id() == &id {
                *enabled = false;
            }
        }
        Ok(self)
    }

    /// Replaces a provider's default ports.
    ///
    /// # Errors
    ///
    /// Returns [`ProvidersError::UnknownProvider`] for an id that is not registered.
    pub fn set_ports(
        mut self,
        id: ProviderId,
        ports: impl IntoIterator<Item = u16>,
    ) -> Result<Self, ProvidersError> {
        self.require(&id)?;
        let ports: Vec<u16> = ports.into_iter().collect();
        for (def, _) in &mut self.entries {
            if def.id() == &id {
                Arc::make_mut(def).set_ports(ports.iter().copied());
            }
        }
        Ok(self)
    }

    /// Adds ports to a provider's defaults.
    ///
    /// # Errors
    ///
    /// Returns [`ProvidersError::UnknownProvider`] for an id that is not registered.
    pub fn add_ports(
        mut self,
        id: ProviderId,
        ports: impl IntoIterator<Item = u16>,
    ) -> Result<Self, ProvidersError> {
        self.require(&id)?;
        let ports: Vec<u16> = ports.into_iter().collect();
        for (def, _) in &mut self.entries {
            if def.id() == &id {
                Arc::make_mut(def).add_ports(ports.iter().copied());
            }
        }
        Ok(self)
    }

    /// Adds ports to every provider ("also check 8081 for everything"), disabled ones and the
    /// fallback included. Port 0 is ignored.
    #[must_use]
    pub fn add_ports_all(mut self, ports: impl IntoIterator<Item = u16>) -> Self {
        let ports: Vec<u16> = ports.into_iter().collect();
        for (def, _) in &mut self.entries {
            Arc::make_mut(def).add_ports(ports.iter().copied());
        }
        self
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
    ///
    /// ```
    /// use llm_discovery::Providers;
    ///
    /// let plan = Providers::builtin().port_plan();
    /// // The ports of the provider table in the crate documentation.
    /// assert_eq!(
    ///     plan.ports(),
    ///     [1234, 3000, 4000, 5000, 5001, 8000, 8080, 9931, 9997, 11434, 30000]
    /// );
    /// ```
    #[must_use]
    pub fn port_plan(&self) -> PortPlan {
        let mut affinity: BTreeMap<u16, Vec<(u16, ProviderId)>> = BTreeMap::new();
        for def in self.enabled() {
            for port in def.default_ports() {
                affinity
                    .entry(*port)
                    .or_default()
                    .push((def.priority(), def.id().clone()));
            }
        }
        let ports = affinity.keys().copied().collect();
        let affinity = affinity
            .into_iter()
            .map(|(port, mut owners)| {
                owners.sort();
                (port, owners.into_iter().map(|(_, id)| id).collect())
            })
            .collect();
        PortPlan { ports, affinity }
    }
}

/// The ports a sweep covers and which providers each port is affine to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PortPlan {
    ports: Vec<u16>,
    affinity: BTreeMap<u16, Vec<ProviderId>>,
}

impl PortPlan {
    /// The deduplicated, sorted ports of the enabled providers.
    #[must_use]
    pub fn ports(&self) -> &[u16] {
        &self.ports
    }

    /// The enabled providers expected on `port`, by priority then id; empty for a port outside the
    /// plan.
    #[must_use]
    pub fn providers_on(&self, port: u16) -> &[ProviderId] {
        self.affinity.get(&port).map_or(&[], Vec::as_slice)
    }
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

    fn def(id: &str, priority: u16, ports: &[u16]) -> ProviderDef {
        use crate::provider::dsl::{Check, Expect, Rule};
        ProviderDefBuilder::new(ProviderId::custom(id).unwrap(), id)
            .priority(priority)
            .ports(ports.iter().copied())
            .rule(Rule::weak("r", vec![Check::get("/x", Expect::Success)]))
            .build()
            .unwrap()
    }

    fn registry() -> Providers {
        Providers::from_defs([
            def("alpha", 20, &[8000, 8080]),
            def("beta", 10, &[8080]),
            def("gamma", 30, &[]),
        ])
    }

    fn ids(p: &Providers) -> Vec<String> {
        p.enabled().map(|d| d.id().to_string()).collect()
    }

    #[test]
    fn from_str_accepts_known_ids_only() {
        assert_eq!("ollama".parse::<ProviderId>().unwrap(), ProviderId::OLLAMA);
        for id in ProviderId::builtin_ids() {
            assert_eq!(id.as_str().parse::<ProviderId>().unwrap(), *id);
        }
        let e = "Ollama".parse::<ProviderId>().unwrap_err();
        assert!(matches!(e, ProvidersError::UnknownProvider { .. }));
    }

    #[test]
    fn from_str_suggests_near_misses() {
        let e = "sglan".parse::<ProviderId>().unwrap_err();
        assert!(
            e.to_string().starts_with(
                "unknown provider 'sglan' (did you mean 'sglang'?); valid ids: ollama, "
            ),
            "{e}"
        );
        let e = "olama".parse::<ProviderId>().unwrap_err().to_string();
        assert!(e.contains("did you mean 'ollama'?"), "{e}");
        let e = "llamacpp".parse::<ProviderId>().unwrap_err().to_string();
        assert!(e.contains("did you mean 'llama_cpp'?"), "{e}");
        // Far from everything, and short ids tolerate one edit only.
        for far in ["banana", "zzzzzz", "xyz", "tg", ""] {
            let e = far.parse::<ProviderId>().unwrap_err().to_string();
            if far == "tg" {
                assert!(e.contains("did you mean 'tgi'?"), "{e}");
            } else {
                assert!(!e.contains("did you mean"), "{far}: {e}");
            }
        }
    }

    #[test]
    fn from_str_error_never_echoes_control_characters_or_long_input() {
        let nasty = format!("\u{1b}[31mred{}", "x".repeat(500));
        let e = nasty.parse::<ProviderId>().unwrap_err().to_string();
        assert!(!e.contains('\u{1b}'), "{e:?}");
        assert!(e.len() < 400, "{}", e.len());
    }

    #[test]
    fn with_adds_or_replaces_in_place() {
        let r = registry().with(def("delta", 5, &[1]));
        assert_eq!(ids(&r), ["alpha", "beta", "gamma", "delta"]);
        let r = r.without(ProviderId::custom("beta").unwrap()).unwrap();
        let r = r.with(def("beta", 99, &[7]));
        let beta = ProviderId::custom("beta").unwrap();
        assert_eq!(r.get(&beta).unwrap().priority(), 99);
        assert_eq!(r.get(&beta).unwrap().default_ports(), [7]);
        assert!(
            !ids(&r).contains(&"beta".to_owned()),
            "replace keeps the disabled state"
        );
        assert_eq!(r.entries.len(), 4);
    }

    #[test]
    fn restrict_to_disables_the_rest_but_keeps_them() {
        let alpha = ProviderId::custom("alpha").unwrap();
        let r = registry().restrict_to([alpha.clone()]).unwrap();
        assert_eq!(ids(&r), ["alpha"]);
        assert!(r.get(&ProviderId::custom("beta").unwrap()).is_some());
        let none = registry().restrict_to([]).unwrap();
        assert!(ids(&none).is_empty());
        let e = registry()
            .restrict_to([ProviderId::custom("alpa").unwrap()])
            .unwrap_err();
        assert_eq!(
            e.to_string(),
            "unknown provider 'alpa' (did you mean 'alpha'?); valid ids: alpha, beta, gamma"
        );
    }

    #[test]
    fn without_disables_and_rejects_unknown_ids() {
        let r = registry()
            .without(ProviderId::custom("alpha").unwrap())
            .unwrap();
        assert_eq!(ids(&r), ["beta", "gamma"]);
        assert!(r.get(&ProviderId::custom("alpha").unwrap()).is_some());
        assert!(registry().without(ProviderId::VLLM).is_err());
    }

    #[test]
    fn port_edits_normalize_and_reject_unknown_ids() {
        let alpha = ProviderId::custom("alpha").unwrap();
        let r = registry().set_ports(alpha.clone(), [9, 9, 0, 3]).unwrap();
        assert_eq!(r.get(&alpha).unwrap().default_ports(), [3, 9]);
        let r = r.add_ports(alpha.clone(), [3, 4]).unwrap();
        assert_eq!(r.get(&alpha).unwrap().default_ports(), [3, 4, 9]);
        assert!(registry().set_ports(ProviderId::TGI, [1]).is_err());
        assert!(registry().add_ports(ProviderId::TGI, [1]).is_err());
        let all = registry().add_ports_all([8081, 0]);
        for d in all.entries.iter().map(|(d, _)| d) {
            assert!(d.default_ports().contains(&8081), "{}", d.id());
            assert!(!d.default_ports().contains(&0));
        }
    }

    #[test]
    fn edits_do_not_touch_clones() {
        let original = registry();
        let edited = original.clone().add_ports_all([1]);
        let alpha = ProviderId::custom("alpha").unwrap();
        assert_eq!(original.get(&alpha).unwrap().default_ports(), [8000, 8080]);
        assert_eq!(edited.get(&alpha).unwrap().default_ports(), [1, 8000, 8080]);
    }

    #[test]
    fn port_plan_is_sorted_deduplicated_and_ordered_by_priority() {
        let plan = registry().port_plan();
        assert_eq!(plan.ports(), [8000, 8080]);
        let on = |port: u16| {
            plan.providers_on(port)
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
        };
        assert_eq!(on(8080), ["beta", "alpha"]);
        assert_eq!(on(8000), ["alpha"]);
        assert!(on(1).is_empty());
    }

    #[test]
    fn port_plan_skips_disabled_providers() {
        let r = registry()
            .without(ProviderId::custom("alpha").unwrap())
            .unwrap();
        let plan = r.port_plan();
        assert_eq!(plan.ports(), [8080]);
        assert_eq!(plan.providers_on(8080).len(), 1);
        let none = registry().restrict_to([]).unwrap().port_plan();
        assert!(none.ports().is_empty());
    }

    #[test]
    fn equal_priorities_order_by_id() {
        let r = Providers::from_defs([def("zed", 10, &[1]), def("abc", 10, &[1])]);
        let plan = r.port_plan();
        let order: Vec<_> = plan
            .providers_on(1)
            .iter()
            .map(ToString::to_string)
            .collect();
        assert_eq!(order, ["abc", "zed"]);
    }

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
