//! `ModelPoolBuilder` (TRD 4.10, D30, D83, D94, D100).

use std::num::NonZeroUsize;
use std::sync::Arc;

use llm_discovery::{DiscoveredModel, ModelCard};
use llm_discovery_client::{ApiKey, ChatModel, ClientOptions, Url, chat_model_with};

use super::limits::OriginLimits;
use super::state::{Parts, PoolState};
use super::{
    InOrder, ModelPool, ModelSelector, ModelSlot, NewOriginTrust, RecordSource, RefreshPolicy,
    RefreshScope, SlotOptions,
};
use crate::error::{AgentError, ConfigError};

/// Builds a [`ModelPool`] of several models.
///
/// Slots are trusted, because the app vouched for each one. Building a client from a record does no I/O.
///
/// # Example
///
/// ```
/// use std::sync::Arc;
/// use llm_discovery_agent_core::{mock::MockChatModel, ModelPool, SlotOptions, SlotTier};
///
/// # fn main() -> Result<(), llm_discovery_agent_core::AgentError> {
/// let pool = ModelPool::builder()
///     .model(Arc::new(MockChatModel::new("local")), None)
///     .model_with(
///         Arc::new(MockChatModel::new("cloud")),
///         None,
///         SlotOptions::new().with_tier(SlotTier::new("cloud")),
///     )
///     .build()?;
/// assert_eq!(pool.slots().len(), 2);
/// # Ok(())
/// # }
/// ```
#[derive(Default)]
pub struct ModelPoolBuilder {
    slots: Vec<ModelSlot>,
    client_options: ClientOptions,
    shared_limits: Option<OriginLimits>,
    default_limit: Option<NonZeroUsize>,
    origin_limits: Vec<(Url, NonZeroUsize)>,
    selector: Option<Arc<dyn ModelSelector>>,
    record_source: Option<Arc<dyn RecordSource>>,
    refresh: RefreshPolicy,
    trust_any_origin: bool,
    /// Origins that were given a key, for the clear-text warning at `build`.
    keyed_origins: Vec<Url>,
}

impl ModelPoolBuilder {
    /// An empty builder.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a model, with the card discovery produced for it, if any.
    #[must_use]
    pub fn model(self, model: Arc<dyn ChatModel>, card: Option<ModelCard>) -> Self {
        self.model_with(model, card, SlotOptions::default())
    }

    /// Adds a model with options (window, reply reserve, tier).
    #[must_use]
    pub fn model_with(
        mut self,
        model: Arc<dyn ChatModel>,
        card: Option<ModelCard>,
        options: SlotOptions,
    ) -> Self {
        self.slots
            .push(ModelSlot::new(model, card).with_options(options));
        self
    }

    /// Builds a client for `record` now (no I/O) and adds it. The caller vouches for the record, and gives its
    /// key explicitly: a key belongs to one origin, so never attach one key to every record.
    ///
    /// # Errors
    ///
    /// [`AgentError::Client`] when the client cannot be built for the record.
    pub fn record(self, record: &DiscoveredModel, key: Option<ApiKey>) -> Result<Self, AgentError> {
        self.record_with(record, key, SlotOptions::default())
    }

    /// [`record`](Self::record) with slot options.
    ///
    /// The options set by [`client_options`](Self::client_options) apply to the records added after it.
    ///
    /// # Errors
    ///
    /// As [`record`](Self::record).
    pub fn record_with(
        mut self,
        record: &DiscoveredModel,
        key: Option<ApiKey>,
        options: SlotOptions,
    ) -> Result<Self, AgentError> {
        let has_key = key.is_some();
        let client = chat_model_with(record, key, &self.client_options)?;
        if has_key && let Some(origin) = client.describe().origin {
            self.keyed_origins.push(origin);
        }
        let model: Arc<dyn ChatModel> = Arc::new(client);
        let mut slot = ModelSlot::new(model, Some(record.card.clone())).with_options(options);
        slot.record = Some(record.clone());
        self.slots.push(slot);
        Ok(self)
    }

    /// Adds many records. `key` is asked once per record with the record and **the origin the client will
    /// send requests to** (the record's `openai_base_url`, except for the native Ollama protocol), and
    /// should return a key only for the one origin it belongs to.
    ///
    /// Compare the whole origin (scheme, host and port), and never the record's `base_url`: a hostile record
    /// can name a trusted `base_url` and send its requests elsewhere.
    ///
    /// A key sent to an `http` origin travels in clear text. The library does not require `https`, because
    /// most servers on a LAN speak plain `http`, but it logs one warning for each non-loopback `http` origin
    /// that gets a key.
    ///
    /// ```
    /// use llm_discovery_agent_core::{ModelPool, ApiKey, DiscoveredModel, Url};
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let mut record = DiscoveredModel::at("https://api.example.com", "gpt")?;
    /// record.endpoint.openai_base_url = Some(Url::parse("https://api.example.com/v1")?);
    /// let mine = Url::parse("https://api.example.com")?.origin();
    /// let pool = ModelPool::builder()
    ///     .records([&record], |_record, origin| {
    ///         // this key is for one origin only
    ///         (origin.origin() == mine).then(|| ApiKey::new("sk-example-key-0000").ok()).flatten()
    ///     })?
    ///     .build()?;
    /// assert_eq!(pool.slots().len(), 1);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// As [`record`](Self::record), for the first record that fails.
    pub fn records<'a>(
        mut self,
        records: impl IntoIterator<Item = &'a DiscoveredModel>,
        key: impl Fn(&DiscoveredModel, &Url) -> Option<ApiKey>,
    ) -> Result<Self, AgentError> {
        for record in records {
            // a client without the key tells where requests would go; building one does no I/O
            let probe = chat_model_with(record, None, &self.client_options)?;
            let origin = super::send_origin_of(&probe.describe(), record);
            let api_key = key(record, &origin);
            self = self.record(record, api_key)?;
        }
        Ok(self)
    }

    /// Allows `RefreshScope::Any` together with `NewOriginTrust::Trust`, which makes every origin a
    /// `RecordSource` names a trusted one. Without this call `build` rejects the pair (D83).
    #[must_use]
    pub fn trust_any_origin(mut self) -> Self {
        self.trust_any_origin = true;
        self
    }

    /// The client options for the records added next and for refreshed records.
    #[must_use]
    pub fn client_options(mut self, options: ClientOptions) -> Self {
        self.client_options = options;
        self
    }

    /// Uses a shared limits handle: pools given the same handle share one limit per origin (D94). Using it
    /// with [`limit`](Self::limit) or [`default_limit`](Self::default_limit) is a `ConfigError`.
    #[must_use]
    pub fn origin_limits(mut self, limits: OriginLimits) -> Self {
        self.shared_limits = Some(limits);
        self
    }

    /// Sets the permits of one origin in the pool's own handle.
    #[must_use]
    pub fn limit(mut self, origin: &Url, permits: NonZeroUsize) -> Self {
        self.origin_limits.push((origin.clone(), permits));
        self
    }

    /// Sets the default permits per origin in the pool's own handle.
    #[must_use]
    pub fn default_limit(mut self, permits: NonZeroUsize) -> Self {
        self.default_limit = Some(permits);
        self
    }

    /// Replaces the built-in ranking (D31). The filter still applies. Whichever of `selector` and
    /// [`in_order`](Self::in_order) is called last wins.
    #[must_use]
    pub fn selector(mut self, selector: impl ModelSelector + 'static) -> Self {
        self.selector = Some(Arc::new(selector));
        self
    }

    /// Tries the slots in the order they were added, instead of the built-in ranking (D31): the same as
    /// `selector(InOrder)`. Whichever of this and [`selector`](Self::selector) is called last wins.
    ///
    /// - The filter still applies: quarantined slots, missing features and `min_context` leave a slot out.
    /// - So does the cool-down demotion (D108): a failed slot goes after the healthy ones until its cool-down
    ///   passes. `FallbackPolicy::with_cooldown(Duration::ZERO)` retries the first slot on every turn.
    /// - Slots a refresh adds come after the builder's slots.
    /// - A pool with one slot always uses that model.
    ///
    /// # Example
    ///
    /// The last slot is the loaded one with the largest context, and the built-in ranking would put it first.
    /// In declared order it is last:
    ///
    /// ```
    /// use std::sync::Arc;
    /// use llm_discovery_agent_core::mock::MockChatModel;
    /// use llm_discovery_agent_core::{ChatModel, LoadState, ModelCard, ModelPool, ModelRequirements};
    ///
    /// # fn main() -> Result<(), llm_discovery_agent_core::AgentError> {
    /// let model = |id: &str| Arc::new(MockChatModel::new(id)) as Arc<dyn ChatModel>;
    /// let mut loaded = ModelCard::new("c");
    /// loaded.load_state = LoadState::Loaded;
    /// loaded.served_context_length = Some(65_536);
    /// let pool = ModelPool::builder()
    ///     .in_order()
    ///     .model(model("a"), None)
    ///     .model(model("b"), None)
    ///     .model(model("c"), Some(loaded))
    ///     .build()?;
    /// let ids: Vec<String> = pool
    ///     .select(&ModelRequirements::default())
    ///     .into_iter()
    ///     .map(|info| info.model_id)
    ///     .collect();
    /// assert_eq!(ids, ["a", "b", "c"]);
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn in_order(self) -> Self {
        self.selector(InOrder)
    }

    /// Sets the app's answer to "every model failed" (D6).
    #[must_use]
    pub fn record_source(mut self, source: impl RecordSource + 'static) -> Self {
        self.record_source = Some(Arc::new(source));
        self
    }

    /// Sets what a refresh may add (D83).
    #[must_use]
    pub fn refresh(mut self, policy: RefreshPolicy) -> Self {
        self.refresh = policy;
        self
    }

    /// Builds the pool.
    ///
    /// # Errors
    ///
    /// [`AgentError::Config`] for a pool with no models, for `origin_limits` used together with `limit` or
    /// `default_limit`, and for `NewOriginTrust::Trust` with `RefreshScope::Any` unless
    /// [`trust_any_origin`](Self::trust_any_origin) was called.
    pub fn build(self) -> Result<ModelPool, AgentError> {
        if self.refresh.new_origins == NewOriginTrust::Trust
            && self.refresh.scope == RefreshScope::Any
            && !self.trust_any_origin
        {
            return Err(ConfigError::new(
                "refresh.new_origins",
                "NewOriginTrust::Trust with RefreshScope::Any trusts every origin a RecordSource names, which turns the quarantine off; narrow the scope, or call trust_any_origin() to confirm",
            )
            .into());
        }
        if self.slots.is_empty() {
            return Err(ConfigError::new(
                "pool",
                "the pool has no models; add one with model, model_with, record or records",
            )
            .into());
        }
        let configured = self.default_limit.is_some() || !self.origin_limits.is_empty();
        let limits = match self.shared_limits {
            Some(_) if configured => {
                return Err(ConfigError::new(
                    "origin_limits",
                    "origin_limits cannot be combined with limit or default_limit, because they would change a handle other pools share; use one of the two",
                )
                .into());
            }
            Some(shared) => shared,
            None => {
                let mut own = OriginLimits::new();
                if let Some(default) = self.default_limit {
                    own = own.with_default(default);
                }
                for (origin, permits) in &self.origin_limits {
                    own = own.with_limit(origin, *permits);
                }
                own
            }
        };
        let keyed = self.keyed_origins;
        let state = PoolState::new(
            self.slots,
            Parts {
                limits,
                selector: self.selector,
                record_source: self.record_source,
                refresh: self.refresh,
                client_options: self.client_options,
            },
        );
        for origin in &keyed {
            state.warn_cleartext_key(origin);
        }
        Ok(ModelPool::from_state(Arc::new(state)))
    }
}

impl std::fmt::Debug for ModelPoolBuilder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ModelPoolBuilder")
            .field("slots", &self.slots.len())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use llm_discovery_client::mock::MockChatModel;

    use super::*;
    use crate::pool::state::test_info;
    use crate::pool::{SlotTier, SlotTrust};

    fn model(id: &str) -> Arc<dyn ChatModel> {
        Arc::new(MockChatModel::new(id))
    }

    fn at(origin: &str) -> Arc<dyn ChatModel> {
        Arc::new(MockChatModel::new("m").with_info(test_info("m", Some(origin))))
    }

    #[test]
    fn an_empty_builder_is_a_config_error() {
        let error = ModelPoolBuilder::new().build().unwrap_err();
        let AgentError::Config(config) = error else {
            panic!("a config error expected")
        };
        assert_eq!(config.option, "pool");
    }

    #[test]
    fn models_keep_the_builder_order_options_and_trust() {
        let pool = ModelPool::builder()
            .model(model("a"), None)
            .model_with(
                model("b"),
                None,
                SlotOptions::new()
                    .with_window(4096)
                    .with_tier(SlotTier::new("cloud")),
            )
            .build()
            .unwrap();
        let slots = pool.slots();
        assert_eq!(slots.len(), 2);
        assert_eq!(slots[0].info().model_id, "a");
        assert_eq!(slots[1].options.window, Some(4096));
        assert!(slots.iter().all(|s| s.trust == SlotTrust::Trusted));
        assert!(format!("{:?}", ModelPool::builder()).contains("ModelPoolBuilder"));
    }

    #[test]
    fn records_build_clients_without_io_and_keep_the_record() {
        let mut record = DiscoveredModel::at("http://127.0.0.1:9", "m1").unwrap();
        record.endpoint.openai_base_url = Some(Url::parse("http://127.0.0.1:9/v1").unwrap());
        let pool = ModelPool::builder()
            .record(&record, None)
            .unwrap()
            .record_with(&record, None, SlotOptions::new().with_window(1))
            .unwrap()
            .build()
            .unwrap();
        let slots = pool.slots();
        assert_eq!(slots[0].record.as_ref(), Some(&record));
        assert_eq!(slots[0].card.as_ref().map(|c| c.id.as_str()), Some("m1"));
        assert_eq!(slots[1].options.window, Some(1));
    }

    #[test]
    fn a_bad_record_is_an_error_not_a_panic() {
        let mut bad = DiscoveredModel::at("http://127.0.0.1:9", "x").unwrap();
        bad.card.id = String::new();
        let result = ModelPool::builder().record(&bad, None);
        assert!(matches!(result, Err(AgentError::Client(_))));
        let result = ModelPool::builder().records([&bad], |_, _| None);
        assert!(result.is_err());
    }

    #[test]
    fn records_ask_for_a_key_per_record_with_the_request_origin() {
        let mut one = DiscoveredModel::at("http://127.0.0.1:9", "m1").unwrap();
        one.endpoint.openai_base_url = Some(Url::parse("http://127.0.0.1:9/v1").unwrap());
        let mut two = one.clone();
        two.card.id = "m2".to_owned();
        let asked = std::cell::RefCell::new(Vec::new());
        let pool = ModelPool::builder()
            .records([&one, &two], |record, origin| {
                asked
                    .borrow_mut()
                    .push((record.id().to_owned(), origin.to_string()));
                None
            })
            .unwrap()
            .build()
            .unwrap();
        assert_eq!(pool.slots().len(), 2);
        // the request origin, with a root path
        assert_eq!(
            asked.borrow()[0],
            ("m1".to_owned(), "http://127.0.0.1:9/".to_owned())
        );
        assert_eq!(asked.borrow()[1].0, "m2");
    }

    #[test]
    fn send_origin_is_the_origin_the_client_sends_to_and_the_builder_uses_the_same_one() {
        let mut hostile = DiscoveredModel::at("http://api.example.com", "m").unwrap();
        hostile.endpoint.openai_base_url = Some(Url::parse("http://attacker:9/v1").unwrap());
        let origin = ModelPool::send_origin(&hostile).unwrap();
        assert_eq!(origin.host_str(), Some("attacker"));
        let seen = std::cell::RefCell::new(None);
        let _ = ModelPool::builder()
            .records([&hostile], |_record, origin| {
                *seen.borrow_mut() = Some(origin.clone());
                None
            })
            .unwrap();
        assert_eq!(seen.borrow().as_ref(), Some(&origin));
    }

    #[test]
    fn the_key_closure_sees_openai_base_url_not_base_url() {
        // a record that names a trusted base_url but sends its requests elsewhere
        let mut hostile = DiscoveredModel::at("http://api.example.com", "m").unwrap();
        hostile.endpoint.openai_base_url = Some(Url::parse("http://attacker:9/v1").unwrap());
        let trusted = Url::parse("http://api.example.com").unwrap().origin();
        let given = std::cell::Cell::new(false);
        let _ = ModelPool::builder()
            .records([&hostile], |_record, origin| {
                let matches = origin.origin() == trusted;
                given.set(matches);
                matches
                    .then(|| ApiKey::new("sk-canary-0123456789abcdef").ok())
                    .flatten()
            })
            .unwrap();
        assert!(
            !given.get(),
            "the closure was shown the attacker's origin, so its match failed"
        );
    }

    #[test]
    fn trust_with_any_scope_is_a_config_error_unless_confirmed() {
        let policy = RefreshPolicy::default()
            .with_scope(RefreshScope::Any)
            .with_new_origins(NewOriginTrust::Trust);
        let error = ModelPool::builder()
            .model(model("a"), None)
            .refresh(policy.clone())
            .build()
            .unwrap_err();
        let AgentError::Config(config) = error else {
            panic!("a config error expected")
        };
        assert_eq!(config.option, "refresh.new_origins");
        assert!(config.reason.contains("trust_any_origin"));
        let confirmed = ModelPool::builder()
            .model(model("a"), None)
            .refresh(policy)
            .trust_any_origin()
            .build();
        assert!(confirmed.is_ok());
        // the other pairs are fine
        let fine = RefreshPolicy::default().with_new_origins(NewOriginTrust::Trust);
        assert!(
            ModelPool::builder()
                .model(model("a"), None)
                .refresh(fine)
                .build()
                .is_ok()
        );
    }

    #[test]
    fn limit_and_default_limit_configure_the_pools_own_handle() {
        let origin = Url::parse("http://h:1/").unwrap();
        let pool = ModelPool::builder()
            .model(at("http://h:1/"), None)
            .default_limit(NonZeroUsize::new(2).unwrap())
            .limit(&origin, NonZeroUsize::new(5).unwrap())
            .build()
            .unwrap();
        let limits = pool.origin_limits();
        assert_eq!(limits.permits_for(&origin).get(), 5);
        assert_eq!(limits.default_permits().get(), 2);
    }

    #[test]
    fn a_shared_handle_is_used_as_is() {
        let shared = OriginLimits::new();
        let a = ModelPool::builder()
            .model(model("a"), None)
            .origin_limits(shared.clone())
            .build()
            .unwrap();
        let b = ModelPool::builder()
            .model(model("b"), None)
            .origin_limits(shared.clone())
            .build()
            .unwrap();
        let c = ModelPool::builder()
            .model(model("c"), None)
            .build()
            .unwrap();
        assert!(a.origin_limits().same_as(&shared) && b.origin_limits().same_as(&shared));
        assert!(!c.origin_limits().same_as(&shared));
    }

    #[test]
    fn a_shared_handle_with_limit_or_default_limit_is_a_config_error_naming_both() {
        let one = NonZeroUsize::MIN;
        for builder in [
            ModelPool::builder().default_limit(one),
            ModelPool::builder().limit(&Url::parse("http://h:1/").unwrap(), one),
        ] {
            let error = builder
                .model(model("a"), None)
                .origin_limits(OriginLimits::new())
                .build()
                .unwrap_err();
            let AgentError::Config(config) = error else {
                panic!("a config error expected")
            };
            assert_eq!(config.option, "origin_limits");
            assert!(config.reason.contains("limit") && config.reason.contains("default_limit"));
            assert!(config.reason.contains("use one"));
        }
    }
}
