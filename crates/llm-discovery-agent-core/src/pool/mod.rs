//! The model pool (TRD 4.10, D30, D83, D88, D94).
//!
//! Step 2.1 declares the data, the two selection traits and the pool handle over a single slot. Ranking,
//! the builder, limits with priority, refresh and health are step 2.4.

mod builder;
mod health;
pub(crate) mod iface;
mod limits;
mod refresh;
mod select;
mod traits;

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Duration;

pub use builder::ModelPoolBuilder;
pub use limits::OriginLimits;
pub use traits::{ModelSelector, RecordSource};

use llm_discovery::{DiscoveredModel, ModelCard, ModelFeature, ProviderId};
use llm_discovery_client::{ChatModel, ModelInfo, Protocol, Url};
use serde::{Deserialize, Serialize};

use crate::config::ms;
use iface::{SingleSlot, SlotSource};

/// Per-slot options.
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::SlotOptions;
///
/// let options = SlotOptions::new().with_window(8192).with_reply_reserve(1024);
/// assert_eq!(options.window, Some(8192));
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct SlotOptions {
    /// The served window, such as Ollama's `num_ctx` (D88).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub window: Option<u64>,
    /// Tokens kept free for the reply, for reasoning models (D36).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reply_reserve: Option<u64>,
    /// The tier label (D83).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tier: Option<SlotTier>,
}

impl SlotOptions {
    /// No options.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the served window.
    #[must_use]
    pub fn with_window(mut self, window: u64) -> Self {
        self.window = Some(window);
        self
    }

    /// Sets the reply reserve.
    #[must_use]
    pub fn with_reply_reserve(mut self, reserve: u64) -> Self {
        self.reply_reserve = Some(reserve);
        self
    }

    /// Sets the tier.
    #[must_use]
    pub fn with_tier(mut self, tier: SlotTier) -> Self {
        self.tier = Some(tier);
        self
    }
}

/// Whether a slot may serve a turn (D83).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SlotTrust {
    /// Selectable.
    #[default]
    Trusted,
    /// Never selected until promoted.
    Quarantined,
}

/// An app label for a group of slots, such as `local`, `lan` or `cloud`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SlotTier(pub String);

impl SlotTier {
    /// A tier.
    #[must_use]
    pub fn new(label: impl Into<String>) -> Self {
        Self(label.into())
    }
}

/// What the loop needs from a model.
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::ModelRequirements;
///
/// assert!(ModelRequirements::default().prefer_loaded);
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelRequirements {
    /// Features the model must have.
    pub features: BTreeSet<ModelFeature>,
    /// The smallest acceptable window.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_context: Option<u64>,
    /// Whether a loaded model ranks first: true.
    pub prefer_loaded: bool,
    /// Acceptable providers; empty means any.
    pub providers: Vec<ProviderId>,
    /// Acceptable model ids; empty means any.
    pub models: Vec<String>,
}

impl ModelRequirements {
    /// The default requirements.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Requires a feature.
    #[must_use]
    pub fn with_feature(mut self, feature: ModelFeature) -> Self {
        self.features.insert(feature);
        self
    }

    /// Sets the smallest window.
    #[must_use]
    pub fn with_min_context(mut self, tokens: u64) -> Self {
        self.min_context = Some(tokens);
        self
    }

    /// Sets whether a loaded model ranks first.
    #[must_use]
    pub fn with_prefer_loaded(mut self, yes: bool) -> Self {
        self.prefer_loaded = yes;
        self
    }

    /// Limits the providers.
    #[must_use]
    pub fn with_providers(mut self, providers: Vec<ProviderId>) -> Self {
        self.providers = providers;
        self
    }

    /// Limits the model ids.
    #[must_use]
    pub fn with_models(mut self, models: Vec<String>) -> Self {
        self.models = models;
        self
    }
}

impl Default for ModelRequirements {
    fn default() -> Self {
        Self {
            features: BTreeSet::new(),
            min_context: None,
            prefer_loaded: true,
            providers: Vec::new(),
            models: Vec::new(),
        }
    }
}

/// When the loop moves to the next model (D83, D108).
///
/// # Example
///
/// ```
/// use std::time::Duration;
/// use llm_discovery_agent_core::FallbackPolicy;
///
/// assert_eq!(FallbackPolicy::default().cooldown, Duration::from_secs(30));
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FallbackPolicy {
    /// Whether an auth failure moves on: false.
    pub on_auth: bool,
    /// Whether the fallback stays in the tier: false.
    pub same_tier_only: bool,
    /// How long a failed slot rests: 30 s.
    #[serde(rename = "cooldown_ms", with = "ms")]
    pub cooldown: Duration,
}

impl FallbackPolicy {
    /// The default policy.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets whether an auth failure moves on.
    #[must_use]
    pub fn with_on_auth(mut self, yes: bool) -> Self {
        self.on_auth = yes;
        self
    }

    /// Sets whether the fallback stays in the tier.
    #[must_use]
    pub fn with_same_tier_only(mut self, yes: bool) -> Self {
        self.same_tier_only = yes;
        self
    }

    /// Sets the cool-down.
    #[must_use]
    pub fn with_cooldown(mut self, d: Duration) -> Self {
        self.cooldown = d;
        self
    }
}

impl Default for FallbackPolicy {
    fn default() -> Self {
        Self {
            on_auth: false,
            same_tier_only: false,
            cooldown: Duration::from_secs(30),
        }
    }
}

/// Which refreshed records are accepted (D83).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum RefreshScope {
    /// Only origins the pool already has.
    #[default]
    KnownOrigins,
    /// Only the listed origins.
    #[non_exhaustive]
    Allowlist {
        /// The origins.
        origins: Vec<Url>,
    },
    /// Any origin.
    Any,
}

impl RefreshScope {
    /// An allowlist.
    #[must_use]
    pub fn allowlist(origins: Vec<Url>) -> Self {
        Self::Allowlist { origins }
    }
}

/// How a record from a new origin is treated (D83).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NewOriginTrust {
    /// Becomes a quarantined slot.
    #[default]
    Quarantine,
    /// Becomes a trusted slot.
    Trust,
}

/// The pool's answer to "every model failed" (D83).
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::{NewOriginTrust, RefreshPolicy, RefreshScope};
///
/// let policy = RefreshPolicy::default();
/// assert_eq!((policy.scope, policy.max_records, policy.new_origins), (RefreshScope::KnownOrigins, 32, NewOriginTrust::Quarantine));
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RefreshPolicy {
    /// Which origins are accepted: `KnownOrigins`.
    pub scope: RefreshScope,
    /// The most records taken: 32.
    pub max_records: u32,
    /// How long the source may take: 30 s.
    #[serde(rename = "timeout_ms", with = "ms")]
    pub timeout: Duration,
    /// How new origins are treated: `Quarantine`.
    pub new_origins: NewOriginTrust,
}

impl RefreshPolicy {
    /// The default policy.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the scope.
    #[must_use]
    pub fn with_scope(mut self, scope: RefreshScope) -> Self {
        self.scope = scope;
        self
    }

    /// Sets the most records.
    #[must_use]
    pub fn with_max_records(mut self, n: u32) -> Self {
        self.max_records = n;
        self
    }

    /// Sets the timeout.
    #[must_use]
    pub fn with_timeout(mut self, d: Duration) -> Self {
        self.timeout = d;
        self
    }

    /// Sets how new origins are treated.
    #[must_use]
    pub fn with_new_origins(mut self, trust: NewOriginTrust) -> Self {
        self.new_origins = trust;
        self
    }
}

impl Default for RefreshPolicy {
    fn default() -> Self {
        Self {
            scope: RefreshScope::KnownOrigins,
            max_records: 32,
            timeout: Duration::from_secs(30),
            new_origins: NewOriginTrust::Quarantine,
        }
    }
}

/// What the library knows about a server's behaviour (D25.9, D41).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ServerTraits {
    /// The server cuts an oversized prompt without an error (D41).
    pub silently_truncates: bool,
    /// The server needs non-leading system messages merged (D25.9).
    pub merge_non_leading_system: bool,
}

impl ServerTraits {
    /// Derives the traits from what the client knows about its model: Ollama truncates silently, and the
    /// OpenAI-compatible local servers want one leading system message.
    #[must_use]
    pub fn derive(info: &ModelInfo) -> Self {
        let ollama = info.provider.as_ref() == Some(&ProviderId::OLLAMA);
        let native_ollama = info.protocol == Some(Protocol::OllamaNative);
        Self {
            silently_truncates: ollama || native_ollama,
            merge_non_leading_system: info.provider.is_some(),
        }
    }
}

/// One model the pool can use.
#[non_exhaustive]
#[derive(Clone)]
pub struct ModelSlot {
    /// The client.
    pub model: Arc<dyn ChatModel>,
    /// What discovery knew.
    pub card: Option<ModelCard>,
    /// The record the slot was built from.
    pub record: Option<DiscoveredModel>,
    /// The server's behaviour.
    pub traits: ServerTraits,
    /// The slot's options.
    pub options: SlotOptions,
    /// Whether the slot may serve turns.
    pub trust: SlotTrust,
}

impl ModelSlot {
    /// A trusted slot with default options and traits derived from the client.
    #[must_use]
    pub fn new(model: Arc<dyn ChatModel>, card: Option<ModelCard>) -> Self {
        let traits = ServerTraits::derive(&model.describe());
        Self {
            model,
            card,
            record: None,
            traits,
            options: SlotOptions::default(),
            trust: SlotTrust::Trusted,
        }
    }

    /// Sets the options.
    #[must_use]
    pub fn with_options(mut self, options: SlotOptions) -> Self {
        self.options = options;
        self
    }

    /// Sets the trust.
    #[must_use]
    pub fn with_trust(mut self, trust: SlotTrust) -> Self {
        self.trust = trust;
        self
    }

    /// Sets the traits.
    #[must_use]
    pub fn with_traits(mut self, traits: ServerTraits) -> Self {
        self.traits = traits;
        self
    }

    /// What the client knows about the model.
    #[must_use]
    pub fn info(&self) -> ModelInfo {
        self.model.describe()
    }
}

impl std::fmt::Debug for ModelSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ModelSlot")
            .field("model", &self.model.describe())
            .field("options", &self.options)
            .field("trust", &self.trust)
            .finish_non_exhaustive()
    }
}

/// The models a turn can use. Clones share slots, health, calibration and limits (D30).
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::{mock::MockChatModel, ModelPool};
///
/// let pool = ModelPool::single(MockChatModel::new("m"));
/// assert_eq!(pool.slots().len(), 1);
/// ```
#[derive(Clone)]
pub struct ModelPool {
    slots: Arc<Vec<ModelSlot>>,
    limits: OriginLimits,
    source: Arc<dyn SlotSource>,
}

impl ModelPool {
    /// A pool of one model.
    #[must_use]
    pub fn single(model: impl ChatModel + 'static) -> Self {
        Self::from_model(Arc::new(model))
    }

    fn from_model(model: Arc<dyn ChatModel>) -> Self {
        let slot = ModelSlot::new(model, None);
        let slots = Arc::new(vec![slot]);
        let limits = OriginLimits::new();
        let source: Arc<dyn SlotSource> = Arc::new(SingleSlot::new(Arc::clone(&slots)));
        Self {
            slots,
            limits,
            source,
        }
    }

    /// The slots.
    #[must_use]
    pub fn slots(&self) -> Vec<ModelSlot> {
        self.slots.as_ref().clone()
    }

    /// The ranking for `need`, for display and tests.
    #[must_use]
    pub fn select(&self, need: &ModelRequirements) -> Vec<ModelInfo> {
        self.source
            .select(need)
            .into_iter()
            .filter_map(|r| self.slots.get(r.index()))
            .map(ModelSlot::info)
            .collect()
    }

    /// Makes a quarantined origin trusted (D83). Returns whether anything changed.
    pub fn promote(&self, origin: &Url) -> bool {
        let _ = origin;
        false
    }

    /// The per-origin limits.
    #[must_use]
    pub fn origin_limits(&self) -> &OriginLimits {
        &self.limits
    }

    /// The slot source the loop reads (crate-private until step 2.4b).
    #[cfg_attr(not(test), allow(dead_code))] // read by the loop in step 2.2
    pub(crate) fn source(&self) -> &Arc<dyn SlotSource> {
        &self.source
    }

    /// The slot behind `slot`.
    #[cfg_attr(not(test), allow(dead_code))] // read by the loop in step 2.2
    pub(crate) fn slot(&self, slot: &iface::SlotRef) -> Option<&ModelSlot> {
        self.slots.get(slot.index())
    }
}

impl From<Arc<dyn ChatModel>> for ModelPool {
    fn from(model: Arc<dyn ChatModel>) -> Self {
        Self::from_model(model)
    }
}

impl std::fmt::Debug for ModelPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ModelPool")
            .field("slots", &self.slots)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use llm_discovery_client::mock::MockChatModel;

    use super::*;

    #[test]
    fn defaults_are_the_documented_values() {
        let need = ModelRequirements::default();
        assert!(
            need.prefer_loaded
                && need.features.is_empty()
                && need.providers.is_empty()
                && need.models.is_empty()
        );
        assert!(need.min_context.is_none());
        let fallback = FallbackPolicy::default();
        assert!(!fallback.on_auth && !fallback.same_tier_only);
        assert_eq!(fallback.cooldown, Duration::from_secs(30));
        let refresh = RefreshPolicy::default();
        assert_eq!(refresh.scope, RefreshScope::KnownOrigins);
        assert_eq!(
            (refresh.max_records, refresh.timeout),
            (32, Duration::from_secs(30))
        );
        assert_eq!(refresh.new_origins, NewOriginTrust::Quarantine);
        assert_eq!(
            serde_json::from_str::<ModelRequirements>("{}").unwrap(),
            need
        );
        assert_eq!(
            serde_json::from_str::<FallbackPolicy>("{}").unwrap(),
            fallback
        );
        assert_eq!(
            serde_json::from_str::<RefreshPolicy>("{}").unwrap(),
            refresh
        );
        assert_eq!(
            serde_json::from_str::<SlotOptions>("{}").unwrap(),
            SlotOptions::default()
        );
        assert_eq!(
            serde_json::to_value(&fallback).unwrap()["cooldown_ms"],
            30_000
        );
        assert_eq!(
            serde_json::to_value(&refresh).unwrap()["timeout_ms"],
            30_000
        );
    }

    #[test]
    fn data_round_trips() {
        let need = ModelRequirements::new()
            .with_feature(ModelFeature::Tools)
            .with_min_context(8192)
            .with_prefer_loaded(false)
            .with_providers(vec![ProviderId::OLLAMA])
            .with_models(vec!["m".to_owned()]);
        let json = serde_json::to_string(&need).unwrap();
        assert_eq!(
            serde_json::from_str::<ModelRequirements>(&json).unwrap(),
            need
        );
        let scope = RefreshScope::allowlist(vec![Url::parse("http://h:1/").unwrap()]);
        let policy = RefreshPolicy::new()
            .with_scope(scope)
            .with_max_records(2)
            .with_new_origins(NewOriginTrust::Trust);
        let json = serde_json::to_string(&policy).unwrap();
        assert_eq!(
            serde_json::from_str::<RefreshPolicy>(&json).unwrap(),
            policy
        );
        let options = SlotOptions::new()
            .with_window(1)
            .with_reply_reserve(2)
            .with_tier(SlotTier::new("lan"));
        let json = serde_json::to_string(&options).unwrap();
        assert_eq!(serde_json::from_str::<SlotOptions>(&json).unwrap(), options);
        assert_eq!(
            serde_json::to_string(&SlotTrust::Quarantined).unwrap(),
            "\"quarantined\""
        );
        assert_eq!(SlotTrust::default(), SlotTrust::Trusted);
    }

    #[test]
    fn server_traits_follow_the_provider() {
        let plain = ModelInfo::new("m");
        assert_eq!(ServerTraits::derive(&plain), ServerTraits::default());
    }

    #[test]
    fn a_single_model_pool_has_one_slot_and_one_ranking() {
        let pool = ModelPool::single(MockChatModel::new("m"));
        let slots = pool.slots();
        assert_eq!(slots.len(), 1);
        assert_eq!(slots[0].trust, SlotTrust::Trusted);
        assert_eq!(slots[0].info().model_id, "m");
        let ranked = pool.select(&ModelRequirements::default());
        assert_eq!(ranked.len(), 1);
        assert_eq!(ranked[0].model_id, "m");
        let shared: Arc<dyn ChatModel> = Arc::new(MockChatModel::new("n"));
        let from_arc = ModelPool::from(shared);
        assert_eq!(from_arc.slots()[0].info().model_id, "n");
        assert!(!from_arc.promote(&Url::parse("http://h:1/").unwrap()));
        let _ = from_arc.origin_limits();
        assert!(format!("{from_arc:?}").contains("ModelPool"));
    }

    #[test]
    fn slot_builders_set_their_fields() {
        let model: Arc<dyn ChatModel> = Arc::new(MockChatModel::new("m"));
        let slot = ModelSlot::new(model, None)
            .with_options(SlotOptions::new().with_window(4))
            .with_trust(SlotTrust::Quarantined)
            .with_traits(ServerTraits {
                silently_truncates: true,
                merge_non_leading_system: false,
            });
        assert_eq!(slot.options.window, Some(4));
        assert_eq!(slot.trust, SlotTrust::Quarantined);
        assert!(slot.traits.silently_truncates);
        assert!(format!("{slot:?}").contains("ModelSlot"));
    }
}
