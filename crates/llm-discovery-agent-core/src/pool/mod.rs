//! The model pool (TRD 4.10, D30, D83, D88, D94).
//!
//! Step 2.1 declared the data, the two selection traits and the pool handle over a single slot. Step 2.4 adds
//! the builder, the filter and ranking (`select`), the origin limiters (`limits`), the cool-down and the real
//! `SlotSource` (`health`) and record refresh (`refresh`). Every pool, `ModelPool::single` and
//! `From<Arc<dyn ChatModel>>` included, serves the loop through that real source.

mod builder;
pub(crate) mod health;
pub(crate) mod iface;
mod limits;
mod refresh;
pub(crate) mod select;
pub(crate) mod state;
mod traits;

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Duration;

pub use builder::ModelPoolBuilder;
pub use limits::OriginLimits;
pub use traits::{InOrder, ModelSelector, RecordSource};

use llm_discovery::{DiscoveredModel, ModelCard, ModelFeature, ProviderId};
use llm_discovery_client::{ChatModel, ModelInfo, Protocol, Url};
use serde::{Deserialize, Serialize};

use crate::config::ms;
use crate::error::ConfigError;
use health::PoolSource;
use iface::SlotSource;
use state::{Parts, PoolState};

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
    /// Whether the fallback stays in the tier: false. A slot on a tier then never falls back to a slot of
    /// another tier, and a refresh is not asked for either: refreshed records have no tier, so none could be
    /// used (see [`RefreshPolicy`]). With the default, the summary stage may send the conversation to a
    /// trusted slot of another tier, or of another provider (D83).
    pub same_tier_only: bool,
    /// How long a failed slot rests: 30 s. Any failure that moves on rests it for the full time, a malformed
    /// reply (a protocol fault) too, so one bad reply from the only good model rests it for every turn until
    /// the time is up; a pool whose slots are all resting still picks one of them.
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

    /// Sets the cool-down. `validate` rejects one above [`MAX_COOLDOWN`] (an hour).
    #[must_use]
    pub fn with_cooldown(mut self, d: Duration) -> Self {
        self.cooldown = d;
        self
    }

    /// Checks the policy.
    ///
    /// # Errors
    ///
    /// A `ConfigError` naming `fallback.cooldown` when the cool-down is above an hour. The agent builder runs
    /// this at `build()`; the pool also clamps the cool-down it applies, so a value that was not validated can
    /// not overflow a clock.
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.cooldown > MAX_COOLDOWN {
            return Err(ConfigError::new(
                "fallback.cooldown",
                "the cool-down is longer than one hour; use a shorter one",
            ));
        }
        Ok(())
    }
}

/// The longest a failed slot may rest (D108): one hour.
pub const MAX_COOLDOWN: Duration = Duration::from_secs(3600);

/// The origin a record's client sends to, given what the client reports: one definition for the builder's key
/// closure, a refresh and [`ModelPool::send_origin`].
pub(crate) fn send_origin_of(info: &ModelInfo, record: &DiscoveredModel) -> Url {
    info.origin
        .clone()
        .unwrap_or_else(|| record.base_url().clone())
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
/// A refreshed record joins without a tier, so a turn on a tiered slot with
/// [`FallbackPolicy::same_tier_only`] set does not ask for a refresh. When several turns need a refresh at once
/// the source is called once and the others take its answer. A refresh that fails is not shared: the turns
/// waiting on it each call the source in turn, each bounded by its own deadline.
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
    /// The most slots a pool holds, builder slots included: 128. A refreshed record over the cap makes room
    /// by evicting the oldest quarantined slot; a trusted slot is never evicted, and with no quarantined slot
    /// left the record is refused with `Warning::RecordRejected`.
    pub max_slots: u32,
    /// The most quarantined slots: 32. Over it the oldest quarantined slot is evicted first.
    pub max_quarantined: u32,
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

    /// Sets the most slots in the pool.
    #[must_use]
    pub fn with_max_slots(mut self, n: u32) -> Self {
        self.max_slots = n;
        self
    }

    /// Sets the most quarantined slots.
    #[must_use]
    pub fn with_max_quarantined(mut self, n: u32) -> Self {
        self.max_quarantined = n;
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
            max_slots: 128,
            max_quarantined: 32,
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
    /// Derives the traits from what the client knows about its model (D25.9, D41).
    ///
    /// Ollama truncates an oversized prompt silently: the provider is `ollama` or the protocol is
    /// `OllamaNative`. The OpenAI-compatible protocol wants one leading system message, so a later one becomes
    /// a `[system notice]` human message: the protocol is `OpenAiCompatible`, or it is not known and the
    /// provider is a known one other than Ollama. A model that says nothing gets neither.
    ///
    /// This is a heuristic over what the client reports: a provider the library does not know that speaks the
    /// OpenAI protocol gets the merge only when its protocol says so, and a server that truncates silently
    /// behind another name is not detected. Set the traits yourself with [`ModelSlot::with_traits`] when you
    /// know better.
    #[must_use]
    pub fn derive(info: &ModelInfo) -> Self {
        let ollama = info.provider.as_ref() == Some(&ProviderId::OLLAMA);
        let native_ollama = info.protocol == Some(Protocol::OllamaNative);
        let openai_compatible = match info.protocol {
            Some(Protocol::OpenAiCompatible) => true,
            Some(Protocol::OllamaNative) => false,
            Some(Protocol::Auto) | None => info.provider.is_some() && !ollama,
            // a protocol this version does not know
            Some(_) => false,
        };
        Self {
            silently_truncates: ollama || native_ollama,
            merge_non_leading_system: openai_compatible,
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
    state: Arc<PoolState>,
    source: Arc<dyn SlotSource>,
}

impl ModelPool {
    /// A pool of one model.
    #[must_use]
    pub fn single(model: impl ChatModel + 'static) -> Self {
        Self::from_model(Arc::new(model))
    }

    /// A builder for a pool of several models (D30).
    #[must_use]
    pub fn builder() -> ModelPoolBuilder {
        ModelPoolBuilder::new()
    }

    /// The origin the client built for `record` sends its requests to: the record's `openai_base_url`, or its
    /// `base_url` for the native Ollama protocol. It is not always the origin of `base_url`.
    ///
    /// This is the origin to bind an API key to, in a `ModelPoolBuilder::records` closure (which is given it) and
    /// in a [`RecordSource`]: compare the whole origin with the key's, never `base_url`'s. The pool cannot tell
    /// which origin a returned key was meant for, so a source that matches on `base_url` can attach a key to a
    /// record that sends elsewhere.
    ///
    /// The client is built with the default options (`Protocol::Auto`). A pool built with a fixed
    /// `ClientOptions::protocol` can pick another endpoint of the record, and so another origin: for that, use
    /// the origin the `records` closure is given, which comes from the pool's own options.
    ///
    /// # Errors
    ///
    /// [`crate::AgentError::Client`] when no client can be built for the record.
    pub fn send_origin(record: &DiscoveredModel) -> Result<Url, crate::error::AgentError> {
        let client = llm_discovery_client::chat_model_with(
            record,
            None,
            &llm_discovery_client::ClientOptions::default(),
        )?;
        Ok(send_origin_of(&client.describe(), record))
    }

    /// The single-slot pool.
    fn from_model(model: Arc<dyn ChatModel>) -> Self {
        let state = Arc::new(PoolState::new(
            vec![ModelSlot::new(model, None)],
            Parts::default(),
        ));
        Self::from_state(state)
    }

    /// A pool over built state, served by the real source.
    pub(crate) fn from_state(state: Arc<PoolState>) -> Self {
        let source: Arc<dyn SlotSource> = Arc::new(PoolSource::new(Arc::clone(&state)));
        Self { state, source }
    }

    /// A snapshot of the slots. It does not change when the pool does; call again to see a refresh.
    ///
    /// An evicted quarantined slot leaves a quarantined placeholder in its position until a later record
    /// reuses it, so positions never move.
    #[must_use]
    pub fn slots(&self) -> Arc<[ModelSlot]> {
        self.state.slots()
    }

    /// The ranking for `need`, for display and tests.
    #[must_use]
    pub fn select(&self, need: &ModelRequirements) -> Vec<ModelInfo> {
        self.source
            .select(need)
            .into_iter()
            .filter_map(|r| self.state.slot(r.index()))
            .map(|slot| slot.info())
            .collect()
    }

    /// Makes a quarantined origin trusted (D83). Returns whether anything changed.
    pub fn promote(&self, origin: &Url) -> bool {
        self.state.promote(origin)
    }

    /// The per-origin limits.
    #[must_use]
    pub fn origin_limits(&self) -> &OriginLimits {
        &self.state.limits
    }

    /// The slot source the loop reads.
    pub(crate) fn source(&self) -> &Arc<dyn SlotSource> {
        &self.source
    }

    /// The slot behind `slot`.
    pub(crate) fn slot(&self, slot: &iface::SlotRef) -> Option<ModelSlot> {
        self.state.slot(slot.index())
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
            .field("slots", &self.state.live_slots())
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
    fn server_traits_follow_the_provider_and_the_protocol() {
        let info = |provider: Option<ProviderId>, protocol: Option<Protocol>| {
            let mut info = ModelInfo::new("m");
            info.provider = provider;
            info.protocol = protocol;
            info
        };
        let derive = |provider, protocol| ServerTraits::derive(&info(provider, protocol));
        let traits = |silently_truncates, merge_non_leading_system| ServerTraits {
            silently_truncates,
            merge_non_leading_system,
        };
        // a model that says nothing gets nothing
        assert_eq!(derive(None, None), ServerTraits::default());
        // Ollama truncates silently, by provider or by protocol, and wants no merge on its native protocol
        assert_eq!(derive(Some(ProviderId::OLLAMA), None), traits(true, false));
        assert_eq!(
            derive(Some(ProviderId::OLLAMA), Some(Protocol::OllamaNative)),
            traits(true, false)
        );
        assert_eq!(
            derive(None, Some(Protocol::OllamaNative)),
            traits(true, false)
        );
        // OpenAI-compatible servers get the `[system notice]` rule; Ollama's own /v1 still truncates
        assert_eq!(
            derive(None, Some(Protocol::OpenAiCompatible)),
            traits(false, true)
        );
        assert_eq!(
            derive(Some(ProviderId::OLLAMA), Some(Protocol::OpenAiCompatible)),
            traits(true, true)
        );
        assert_eq!(
            derive(Some(ProviderId::LM_STUDIO), Some(Protocol::Auto)),
            traits(false, true)
        );
        assert_eq!(
            derive(Some(ProviderId::LM_STUDIO), None),
            traits(false, true)
        );
    }

    #[test]
    fn slots_derive_their_traits_from_the_client() {
        let model: Arc<dyn ChatModel> = Arc::new(MockChatModel::new("m"));
        assert_eq!(ModelSlot::new(model, None).traits, ServerTraits::default());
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
