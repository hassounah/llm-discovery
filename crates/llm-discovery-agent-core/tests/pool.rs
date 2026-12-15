//! T5, the pool cases of step 2.4 that the public API reaches: the builder, the ranking table, the filter, the
//! selector, the limits handle, the server traits and the canary. The cases that need the loop (fallback,
//! `ModelSwitched`, refresh in a turn, two agents on one origin) are in `pool_turn.rs`; the limiter, the
//! cool-down and refresh themselves are tested in the crate (`cargo test --lib pool`).

// The helper functions below are test code that clippy cannot see as tests.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::io::ErrorKind;
use std::net::TcpListener;
use std::num::NonZeroUsize;
use std::sync::Arc;

use llm_discovery_agent_core::mock::MockChatModel;
use llm_discovery_agent_core::{
    AgentError, ApiKey, ChatModel, ConfigError, DiscoveredModel, InOrder, LoadState, ModelCard,
    ModelFeature, ModelInfo, ModelPool, ModelPoolBuilder, ModelRequirements, ModelSelector,
    ModelSlot, OriginLimits, Protocol, ProviderId, ServerTraits, SlotOptions, SlotTier, Support,
    Url,
};

const CANARY: &str = "sk-canary-0123456789-abcdef";

fn model(id: &str) -> Arc<dyn ChatModel> {
    Arc::new(MockChatModel::new(id))
}

fn card(load: LoadState, served: Option<u64>) -> ModelCard {
    let mut card = ModelCard::new("c");
    card.load_state = load;
    card.served_context_length = served;
    card
}

fn names(pool: &ModelPool, need: &ModelRequirements) -> Vec<String> {
    pool.select(need).into_iter().map(|i| i.model_id).collect()
}

fn config_error(result: Result<ModelPool, AgentError>) -> ConfigError {
    match result {
        Err(AgentError::Config(config)) => config,
        other => panic!("a config error expected, got {other:?}"),
    }
}

/// A record for a server on `port`, with an OpenAI-compatible base so the client can be built.
fn record(port: u16, id: &str) -> DiscoveredModel {
    let origin = format!("http://127.0.0.1:{port}");
    let mut record = DiscoveredModel::at(&origin, id).unwrap();
    record.endpoint.openai_base_url = Some(Url::parse(&format!("{origin}/v1")).unwrap());
    record
}

// 2.4-A3 ----------------------------------------------------------------------------------------------------

#[test]
fn the_ranking_table_reported_loaded_context_and_builder_order() {
    let pool = ModelPool::builder()
        .model(model("unknown"), None)
        .model(
            Arc::new(
                MockChatModel::new("reported").with_support(ModelFeature::Tools, Support::Reported),
            ),
            None,
        )
        .model(model("cold"), Some(card(LoadState::NotLoaded, Some(4096))))
        .model(model("loaded"), Some(card(LoadState::Loaded, Some(2048))))
        .model(model("big"), Some(card(LoadState::NotLoaded, Some(65536))))
        .build()
        .unwrap();
    // with no requirement: loaded first, then the larger served context, then the builder order
    let plain = ModelRequirements::default();
    assert_eq!(
        names(&pool, &plain),
        ["loaded", "big", "cold", "unknown", "reported"]
    );
    // prefer_loaded off: the context decides
    let cold_first = plain.clone().with_prefer_loaded(false);
    assert_eq!(
        names(&pool, &cold_first),
        ["big", "cold", "loaded", "unknown", "reported"]
    );
    // a required feature: Reported beats Unknown first, whatever the load state
    let tools = plain.with_feature(ModelFeature::Tools);
    assert_eq!(names(&pool, &tools)[0], "reported");
}

#[test]
fn the_filter_drops_known_absent_features_small_contexts_and_other_providers() {
    let mut ollama = ModelInfo::new("ollama-model");
    ollama.provider = Some(ProviderId::OLLAMA);
    let pool = ModelPool::builder()
        .model(
            Arc::new(
                MockChatModel::new("no-tools")
                    .with_support(ModelFeature::Tools, Support::NotReported),
            ),
            None,
        )
        .model(model("small"), Some(card(LoadState::Unknown, Some(1000))))
        .model(
            Arc::new(MockChatModel::new("ollama-model").with_info(ollama)),
            None,
        )
        .model(model("fine"), Some(card(LoadState::Unknown, Some(16000))))
        .build()
        .unwrap();
    let need = ModelRequirements::default()
        .with_feature(ModelFeature::Tools)
        .with_min_context(4096);
    assert_eq!(names(&pool, &need), ["fine", "ollama-model"]);
    let only_ollama = ModelRequirements::default().with_providers(vec![ProviderId::OLLAMA]);
    assert_eq!(names(&pool, &only_ollama), ["ollama-model"]);
    let by_id = ModelRequirements::default().with_models(vec!["small".to_owned()]);
    assert_eq!(names(&pool, &by_id), ["small"]);
    let nothing = ModelRequirements::default().with_models(vec!["absent".to_owned()]);
    assert!(names(&pool, &nothing).is_empty());
}

#[test]
fn a_window_set_on_the_slot_counts_as_the_served_context() {
    let pool = ModelPool::builder()
        .model(model("plain"), Some(card(LoadState::Unknown, Some(8192))))
        .model_with(model("wide"), None, SlotOptions::new().with_window(65536))
        .build()
        .unwrap();
    assert_eq!(
        names(&pool, &ModelRequirements::default()),
        ["wide", "plain"]
    );
    let need = ModelRequirements::default().with_min_context(16384);
    assert_eq!(names(&pool, &need), ["wide"]);
}

// 2.4-A7 ----------------------------------------------------------------------------------------------------

struct Reverse;

impl ModelSelector for Reverse {
    fn rank(&self, slots: &[ModelSlot], _need: &ModelRequirements) -> Vec<usize> {
        (0..slots.len()).rev().collect()
    }
}

struct Panics;

impl ModelSelector for Panics {
    fn rank(&self, _slots: &[ModelSlot], _need: &ModelRequirements) -> Vec<usize> {
        panic!("the app's selector panics");
    }
}

#[test]
fn a_selector_replaces_the_ranking_and_a_panic_gives_the_builtin_one() {
    let reversed = ModelPool::builder()
        .model(model("a"), None)
        .model(model("b"), None)
        .selector(Reverse)
        .build()
        .unwrap();
    assert_eq!(names(&reversed, &ModelRequirements::default()), ["b", "a"]);
    let panicking = ModelPool::builder()
        .model(model("a"), None)
        .model(model("b"), None)
        .selector(Panics)
        .build()
        .unwrap();
    assert_eq!(
        names(&panicking, &ModelRequirements::default()),
        ["a", "b"],
        "the built-in ranking"
    );
}

#[test]
fn in_order_keeps_builder_order_and_the_last_of_in_order_and_selector_wins() {
    // the loaded slot with the largest context is added last: the ranking would put it first
    let build = |builder: ModelPoolBuilder| {
        builder
            .model(model("a"), None)
            .model(model("b"), Some(card(LoadState::NotLoaded, Some(4096))))
            .model(model("c"), Some(card(LoadState::Loaded, Some(65536))))
            .build()
            .unwrap()
    };
    let need = ModelRequirements::default();
    assert_eq!(names(&build(ModelPool::builder()), &need)[0], "c");
    let declared = build(ModelPool::builder().in_order());
    assert_eq!(names(&declared, &need), ["a", "b", "c"]);
    // a known absent feature is still filtered out
    let pool = ModelPool::builder()
        .in_order()
        .model(
            Arc::new(
                MockChatModel::new("no-tools")
                    .with_support(ModelFeature::Tools, Support::NotReported),
            ),
            None,
        )
        .model(model("any"), None)
        .build()
        .unwrap();
    let tools = ModelRequirements::default().with_feature(ModelFeature::Tools);
    assert_eq!(names(&pool, &tools), ["any"]);
    // `selector` after `in_order` wins, and `in_order` after `selector` wins
    let reversed = build(ModelPool::builder().in_order().selector(Reverse));
    assert_eq!(names(&reversed, &need), ["c", "b", "a"]);
    let declared = build(ModelPool::builder().selector(Reverse).in_order());
    assert_eq!(names(&declared, &need), ["a", "b", "c"]);
    // a pool of one slot always uses that model
    let single = ModelPool::builder()
        .in_order()
        .model(model("only"), None)
        .build()
        .unwrap();
    assert_eq!(names(&single, &need), ["only"]);
    // the shipped selector is public and works through `selector` too
    let explicit = build(ModelPool::builder().selector(InOrder));
    assert_eq!(names(&explicit, &need), ["a", "b", "c"]);
}

// 2.4-A6, A11 -----------------------------------------------------------------------------------------------

#[test]
fn origin_limits_new_with_default_and_with_limit_work_and_clones_share() {
    let a = Url::parse("http://a:1/").unwrap();
    let b = Url::parse("http://b:1/").unwrap();
    let limits = OriginLimits::new();
    assert_eq!(limits.default_permits().get(), 1);
    let limits = limits
        .with_default(NonZeroUsize::new(2).unwrap())
        .with_limit(&a, NonZeroUsize::new(4).unwrap());
    assert_eq!(
        (limits.permits_for(&a).get(), limits.permits_for(&b).get()),
        (4, 2)
    );
    let clone = limits.clone();
    let _ = limits.with_limit(&b, NonZeroUsize::new(7).unwrap());
    assert_eq!(
        clone.permits_for(&b).get(),
        7,
        "a clone shares the configuration"
    );
}

#[test]
fn the_pools_own_limits_are_configured_by_limit_and_default_limit() {
    let origin = Url::parse("http://h:1/").unwrap();
    let pool = ModelPool::builder()
        .model(model("a"), None)
        .default_limit(NonZeroUsize::new(3).unwrap())
        .limit(&origin, NonZeroUsize::new(5).unwrap())
        .build()
        .unwrap();
    assert_eq!(pool.origin_limits().permits_for(&origin).get(), 5);
    assert_eq!(pool.origin_limits().default_permits().get(), 3);
    // a clone of the pool shares the handle
    let clone = pool.clone();
    assert_eq!(clone.origin_limits().permits_for(&origin).get(), 5);
}

#[test]
fn a_shared_handle_with_limit_or_default_limit_names_both_and_says_use_one() {
    let one = NonZeroUsize::MIN;
    let origin = Url::parse("http://h:1/").unwrap();
    let with_default = ModelPool::builder()
        .model(model("a"), None)
        .origin_limits(OriginLimits::new())
        .default_limit(one)
        .build();
    let with_limit = ModelPool::builder()
        .model(model("a"), None)
        .origin_limits(OriginLimits::new())
        .limit(&origin, one)
        .build();
    for result in [with_default, with_limit] {
        let error = config_error(result);
        assert_eq!(error.option, "origin_limits");
        assert!(error.reason.contains("limit") && error.reason.contains("default_limit"));
        assert!(error.reason.contains("use one"), "{}", error.reason);
    }
}

#[test]
fn an_empty_pool_is_a_config_error() {
    assert_eq!(config_error(ModelPool::builder().build()).option, "pool");
}

// 2.4-A8 ----------------------------------------------------------------------------------------------------

#[test]
fn records_make_no_io_and_a_bad_record_is_an_error() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let port = listener.local_addr().unwrap().port();
    let one = record(port, "m1");
    let two = record(port, "m2");
    let key = ApiKey::new("a-test-key-0123456789").unwrap();
    let pool = ModelPool::builder()
        .record(&one, Some(key))
        .unwrap()
        .record_with(&two, None, SlotOptions::new().with_window(4096))
        .unwrap()
        .records([&one, &two], |_, _| None)
        .unwrap()
        .build()
        .unwrap();
    assert_eq!(pool.slots().len(), 4);
    assert_eq!(pool.slots()[1].options.window, Some(4096));
    match listener.accept() {
        Err(error) if error.kind() == ErrorKind::WouldBlock => {}
        other => panic!("the server received a connection: {other:?}"),
    }
    let mut bad = record(port, "x");
    bad.card.id = String::new();
    assert!(matches!(
        ModelPool::builder().record(&bad, None),
        Err(AgentError::Client(_))
    ));
    assert!(ModelPool::builder().records([&bad], |_, _| None).is_err());
}

#[test]
fn the_key_closure_of_records_is_asked_once_per_record_and_can_bind_to_an_origin() {
    let one = record(9, "m1");
    let two = record(10, "m2");
    let keyed = ApiKey::new("a-test-key-0123456789").unwrap();
    let pool = ModelPool::builder()
        .records([&one, &two], |_, origin| {
            // only the first origin gets a key
            (origin.port() == Some(9)).then(|| keyed.clone())
        })
        .unwrap()
        .build()
        .unwrap();
    assert_eq!(pool.slots().len(), 2);
}

// 2.4-A9 ----------------------------------------------------------------------------------------------------

#[test]
fn the_debug_of_a_slot_and_a_pool_built_from_a_record_with_a_key_holds_no_canary() {
    let key = ApiKey::new(CANARY).unwrap();
    let pool = ModelPool::builder()
        .record(&record(9, "m"), Some(key))
        .unwrap()
        .build()
        .unwrap();
    let slot = pool.slots()[0].clone();
    let shown = format!("{slot:?} {pool:?} {:?}", ModelPool::builder());
    assert!(
        !shown.contains(CANARY) && !shown.contains("canary"),
        "{shown}"
    );
    assert!(shown.contains("ModelSlot") && shown.contains("ModelPool"));
}

// 2.4-A10 ---------------------------------------------------------------------------------------------------

#[test]
fn server_traits_derive_from_the_provider_and_the_protocol() {
    let info = |provider: Option<ProviderId>, protocol: Option<Protocol>| {
        let mut info = ModelInfo::new("m");
        info.provider = provider;
        info.protocol = protocol;
        info
    };
    let ollama = ServerTraits::derive(&info(Some(ProviderId::OLLAMA), None));
    assert!(ollama.silently_truncates && !ollama.merge_non_leading_system);
    let native = ServerTraits::derive(&info(None, Some(Protocol::OllamaNative)));
    assert!(native.silently_truncates);
    let compatible = ServerTraits::derive(&info(None, Some(Protocol::OpenAiCompatible)));
    assert!(!compatible.silently_truncates && compatible.merge_non_leading_system);
    assert_eq!(
        ServerTraits::derive(&info(None, None)),
        ServerTraits::default()
    );
}

// 2.4-A5, tiers ---------------------------------------------------------------------------------------------

#[test]
fn promoting_an_origin_that_has_no_quarantined_slot_changes_nothing() {
    let pool = ModelPool::builder()
        .model_with(
            model("a"),
            None,
            SlotOptions::new().with_tier(SlotTier::new("lan")),
        )
        .build()
        .unwrap();
    assert!(!pool.promote(&Url::parse("http://elsewhere:1/").unwrap()));
}

#[test]
fn pools_are_send_and_sync() {
    fn check<T: Send + Sync>() {}
    check::<ModelPool>();
    check::<ModelSlot>();
    check::<OriginLimits>();
    check::<llm_discovery_agent_core::ModelPoolBuilder>();
}
