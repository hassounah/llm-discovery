//! Step 2.4b: the real pool in a turn. Fallback (D32), the cool-down (D108), approvals across a switch (D79),
//! refresh (D6, D83), the origin permit (D93, D94) and the no-model case (D110). `ModelPool::single` and
//! `From<Arc<dyn ChatModel>>` run through the real pool in every other loop test, which is 2.4b-A1.

#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;

use std::net::TcpListener;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use llm_discovery_agent_core::mock::{MockChatModel, MockFailure};
use llm_discovery_agent_core::testing::ScriptedApprover;
use llm_discovery_agent_core::{
    AgentBuilder, AgentConfig, AgentError, AgentEvent, ApprovalDecision, BoxFuture, BudgetKind,
    CancelReason, ChatEvent, ChatModel, DiscoveredModel, FallbackPolicy, FnTool, LoadState,
    ModelCard, ModelFeature, ModelInfo, ModelPool, ModelRequirements, OriginLimits, Phase,
    RecordSource, RefreshPolicy, RefreshScope, StopReason, Support, ToolOutput, ToolSpec,
    ToolTraits, Url, Warning,
};
use serde_json::json;
use tokio::time::Instant;

use common::{asks, call, drain, invariants, outcome, said};

/// A mock that tests keep a handle to.
fn shared(model: MockChatModel) -> (Arc<MockChatModel>, Arc<dyn ChatModel>) {
    let model = Arc::new(model);
    let dynamic: Arc<dyn ChatModel> = Arc::clone(&model) as Arc<dyn ChatModel>;
    (model, dynamic)
}

fn info_at(id: &str, origin: &str) -> ModelInfo {
    let mut info = ModelInfo::new(id);
    info.origin = Some(Url::parse(origin).unwrap());
    info
}

fn pool_of(models: Vec<Arc<dyn ChatModel>>) -> ModelPool {
    let mut builder = ModelPool::builder();
    for model in models {
        builder = builder.model(model, None);
    }
    builder.build().unwrap()
}

fn switched(events: &[AgentEvent]) -> Vec<(String, String)> {
    events
        .iter()
        .filter_map(|e| match e {
            AgentEvent::ModelSwitched { from, to, .. } => {
                Some((from.model_id.clone(), to.model_id.clone()))
            }
            _ => None,
        })
        .collect()
}

fn resets(events: &[AgentEvent]) -> usize {
    events
        .iter()
        .filter(|e| matches!(e, AgentEvent::StepReset { .. }))
        .count()
}

fn three_failures(model: MockChatModel) -> MockChatModel {
    model
        .fail(MockFailure::Status(500))
        .fail(MockFailure::Status(500))
        .fail(MockFailure::Status(500))
}

async fn ask(agent: &llm_discovery_agent_core::Agent<()>, text: &str) -> Vec<AgentEvent> {
    let events = drain(agent.ask(text)).await;
    invariants::check(&events);
    events
}

// 2.4b-A2 -------------------------------------------------------------------------------------------------

#[tokio::test(start_paused = true)]
async fn a2_the_turn_moves_to_the_secondary_the_primary_rests_and_is_preferred_again_after() {
    let (primary, p) = shared(three_failures(MockChatModel::new("primary")).reply(said("back")));
    let (secondary, s) = shared(
        MockChatModel::new("secondary")
            .reply(said("one"))
            .reply(said("two")),
    );
    let agent = AgentBuilder::new(pool_of(vec![p, s])).build().unwrap();

    let first = ask(&agent, "go").await;
    assert_eq!(
        switched(&first),
        vec![("primary".to_owned(), "secondary".to_owned())]
    );
    let done = outcome(&first);
    assert!(done.stop.is_completed());
    assert_eq!(done.model.as_ref().unwrap().model_id, "secondary");
    assert_eq!(primary.requests().len(), 3, "every retry was used");

    // the next turn: the primary is in its cool-down and ranks last
    let second = ask(&agent, "again").await;
    assert!(switched(&second).is_empty());
    assert_eq!(
        outcome(&second).model.as_ref().unwrap().model_id,
        "secondary"
    );
    assert_eq!(
        primary.requests().len(),
        3,
        "the resting primary was not asked"
    );

    // after the cool-down (30 s) the primary is preferred again
    tokio::time::advance(Duration::from_secs(31)).await;
    let third = ask(&agent, "later").await;
    assert_eq!(outcome(&third).model.as_ref().unwrap().model_id, "primary");
    assert_eq!(secondary.requests().len(), 2);
}

fn failing_thrice(id: &str, origin: &str, failure: MockFailure) -> MockChatModel {
    MockChatModel::new(id)
        .with_info(info_at(id, origin))
        .fail(failure)
        .fail(failure)
        .fail(failure)
}

fn pool_at(models: Vec<Arc<MockChatModel>>) -> ModelPool {
    pool_of(
        models
            .into_iter()
            .map(|m| m as Arc<dyn ChatModel>)
            .collect(),
    )
}

/// Gate 3, backend M1: a connect failure is the origin's, so its other slots are skipped and rest too.
#[tokio::test(start_paused = true)]
async fn m1_a_connect_failure_skips_and_cools_every_slot_at_the_origin() {
    let down = "http://down.example:1/";
    let up = "http://up.example:1/";
    let a = Arc::new(failing_thrice("a", down, MockFailure::Connect));
    let b = Arc::new(
        MockChatModel::new("b")
            .with_info(info_at("b", down))
            .reply(said("b")),
    );
    let c = Arc::new(
        MockChatModel::new("c")
            .with_info(info_at("c", up))
            .reply(said("one"))
            .reply(said("two")),
    );
    let agent = AgentBuilder::new(pool_at(vec![
        Arc::clone(&a),
        Arc::clone(&b),
        Arc::clone(&c),
    ]))
    .build()
    .unwrap();
    let first = ask(&agent, "go").await;
    assert_eq!(
        switched(&first),
        vec![("a".to_owned(), "c".to_owned())],
        "b shares a's dead origin and is skipped"
    );
    assert!(b.requests().is_empty(), "b was not asked");
    // the next turn: b rests with a, so c is asked first
    let second = ask(&agent, "again").await;
    assert!(switched(&second).is_empty());
    assert!(b.requests().is_empty());
    assert_eq!(a.requests().len(), 3, "a was not asked again either");
}

/// A failure of the model (here a 500) stays that slot's: its neighbour at the same origin is still tried.
#[tokio::test(start_paused = true)]
async fn m1_a_model_failure_leaves_the_slots_at_the_same_origin_alone() {
    let origin = "http://one.example:1/";
    let a = Arc::new(failing_thrice("a", origin, MockFailure::Status(500)));
    let b = Arc::new(
        MockChatModel::new("b")
            .with_info(info_at("b", origin))
            .reply(said("b")),
    );
    let agent = AgentBuilder::new(pool_at(vec![Arc::clone(&a), Arc::clone(&b)]))
        .build()
        .unwrap();
    let events = ask(&agent, "go").await;
    assert_eq!(switched(&events), vec![("a".to_owned(), "b".to_owned())]);
    assert_eq!(b.requests().len(), 1);
}

/// A timeout stays the slot's: on a gateway, one slow model must not rest the others at its origin. The
/// neighbour is tried, and is not cooled for the next turn.
#[tokio::test(start_paused = true)]
async fn m1_a_timeout_leaves_the_slots_at_the_same_origin_alone() {
    let origin = "http://gateway.example:1/";
    let a = Arc::new(failing_thrice("a", origin, MockFailure::Timeout));
    let b = Arc::new(
        MockChatModel::new("b")
            .with_info(info_at("b", origin))
            .reply(said("one"))
            .reply(said("two")),
    );
    let agent = AgentBuilder::new(pool_at(vec![Arc::clone(&a), Arc::clone(&b)]))
        .build()
        .unwrap();
    let first = ask(&agent, "go").await;
    assert_eq!(switched(&first), vec![("a".to_owned(), "b".to_owned())]);
    assert_eq!(b.requests().len(), 1, "b was tried, not skipped");
    let second = ask(&agent, "again").await;
    assert!(switched(&second).is_empty());
    assert_eq!(b.requests().len(), 2, "b was not cooled with a");
}

/// An `in_order` pool whose first slot fails for a whole step.
fn in_order_agent(
    cooldown: Duration,
) -> (
    Arc<MockChatModel>,
    Arc<MockChatModel>,
    llm_discovery_agent_core::Agent<()>,
) {
    let (first, f) = shared(three_failures(MockChatModel::new("first")).reply(said("back")));
    let (second, s) = shared(
        MockChatModel::new("second")
            .reply(said("one"))
            .reply(said("two")),
    );
    // The second slot is loaded and has the larger context, so the default selector would rank it first: only
    // `in_order` makes the first one the first choice.
    let card = |id: &str, load: LoadState, served: u64| {
        let mut card = ModelCard::new(id);
        card.load_state = load;
        card.served_context_length = Some(served);
        card
    };
    let pool = ModelPool::builder()
        .model(f, Some(card("first", LoadState::NotLoaded, 4096)))
        .model(s, Some(card("second", LoadState::Loaded, 65536)))
        .in_order()
        .build()
        .unwrap();
    let config =
        AgentConfig::default().with_fallback(FallbackPolicy::default().with_cooldown(cooldown));
    (
        first,
        second,
        AgentBuilder::new(pool).config(config).build().unwrap(),
    )
}

#[tokio::test(start_paused = true)]
async fn in_order_a_failed_first_slot_falls_back_and_the_cooldown_decides_the_next_turn() {
    // during the cool-down the next turn starts on the second slot
    let (first, second, agent) = in_order_agent(Duration::from_secs(30));
    let one = ask(&agent, "go").await;
    assert_eq!(
        switched(&one),
        vec![("first".to_owned(), "second".to_owned())]
    );
    assert_eq!(outcome(&one).model.as_ref().unwrap().model_id, "second");
    assert_eq!(first.requests().len(), 3, "every retry was used");
    let two = ask(&agent, "again").await;
    assert!(switched(&two).is_empty(), "it started on the second slot");
    assert_eq!(outcome(&two).model.as_ref().unwrap().model_id, "second");
    assert_eq!(
        first.requests().len(),
        3,
        "the resting first slot was not asked"
    );
    assert_eq!(second.requests().len(), 2);

    // with no cool-down the next turn starts on the first slot again
    let (first, second, agent) = in_order_agent(Duration::ZERO);
    let one = ask(&agent, "go").await;
    assert_eq!(
        switched(&one),
        vec![("first".to_owned(), "second".to_owned())]
    );
    let two = ask(&agent, "again").await;
    assert!(switched(&two).is_empty());
    assert_eq!(outcome(&two).model.as_ref().unwrap().model_id, "first");
    assert_eq!(first.requests().len(), 4, "the first slot was asked again");
    assert_eq!(second.requests().len(), 1);
}

#[tokio::test(start_paused = true)]
async fn a2_auth_overflow_and_config_errors_do_not_move_on_and_on_auth_adds_auth_only() {
    for failure in [
        MockFailure::Unauthorized,
        MockFailure::ContextOverflow {
            limit: None,
            requested: None,
        },
    ] {
        let (_, p) = shared(MockChatModel::new("primary").fail(failure));
        let (secondary, s) = shared(MockChatModel::new("secondary").reply(said("x")));
        let agent = AgentBuilder::new(pool_of(vec![p, s])).build().unwrap();
        let events = ask(&agent, "go").await;
        assert!(switched(&events).is_empty());
        assert!(!outcome(&events).stop.is_completed());
        assert!(secondary.requests().is_empty(), "no fallback");
    }

    // on_auth(true): Auth moves on
    let (_, p) = shared(MockChatModel::new("primary").fail(MockFailure::Unauthorized));
    let (_, s) = shared(MockChatModel::new("secondary").reply(said("x")));
    let config = AgentConfig::default().with_fallback(FallbackPolicy::default().with_on_auth(true));
    let agent = AgentBuilder::new(pool_of(vec![p, s]))
        .config(config.clone())
        .build()
        .unwrap();
    let events = ask(&agent, "go").await;
    assert_eq!(switched(&events).len(), 1);
    assert!(outcome(&events).stop.is_completed());

    // on_auth does not add the overflow
    let (_, p) = shared(
        MockChatModel::new("primary").fail(MockFailure::ContextOverflow {
            limit: None,
            requested: None,
        }),
    );
    let (secondary, s) = shared(MockChatModel::new("secondary").reply(said("x")));
    let agent = AgentBuilder::new(pool_of(vec![p, s]))
        .config(config)
        .build()
        .unwrap();
    let events = ask(&agent, "go").await;
    assert!(switched(&events).is_empty());
    assert!(secondary.requests().is_empty());
}

#[tokio::test(start_paused = true)]
async fn a2_same_tier_only_keeps_the_fallback_inside_the_tier() {
    use llm_discovery_agent_core::{SlotOptions, SlotTier};
    let (_, p) = shared(three_failures(MockChatModel::new("primary")));
    let (other, o) = shared(MockChatModel::new("other").reply(said("x")));
    let (same, s) = shared(MockChatModel::new("same").reply(said("y")));
    let pool = ModelPool::builder()
        .model_with(p, None, SlotOptions::new().with_tier(SlotTier::new("a")))
        .model_with(o, None, SlotOptions::new().with_tier(SlotTier::new("b")))
        .model_with(s, None, SlotOptions::new().with_tier(SlotTier::new("a")))
        .build()
        .unwrap();
    let config =
        AgentConfig::default().with_fallback(FallbackPolicy::default().with_same_tier_only(true));
    let agent = AgentBuilder::new(pool).config(config).build().unwrap();
    let events = ask(&agent, "go").await;
    assert_eq!(
        switched(&events),
        vec![("primary".to_owned(), "same".to_owned())]
    );
    assert!(other.requests().is_empty());
    assert_eq!(same.requests().len(), 1);
}

#[test]
fn a2_a_cooldown_over_an_hour_is_a_build_error_naming_the_option() {
    let (_, p) = shared(MockChatModel::new("m"));
    let config = AgentConfig::default()
        .with_fallback(FallbackPolicy::default().with_cooldown(Duration::from_secs(2 * 3600)));
    let error = AgentBuilder::<()>::new(pool_of(vec![p]))
        .config(config)
        .build()
        .map(drop)
        .unwrap_err();
    let AgentError::Config(config) = error else {
        panic!("a config error expected")
    };
    assert_eq!(config.option, "fallback.cooldown");
}

// 2.4b-A3 -------------------------------------------------------------------------------------------------

#[tokio::test(start_paused = true)]
async fn a3_mid_stream_failures_reset_the_step_then_exhaust_into_the_cooldown() {
    let half = || vec![ChatEvent::TextDelta("half".into())];
    let (primary, p) = shared(
        MockChatModel::new("primary")
            .reply_stream_then_fail(half(), MockFailure::Status(500))
            .reply_stream_then_fail(half(), MockFailure::Status(500))
            .reply_stream_then_fail(half(), MockFailure::Status(500)),
    );
    let (_, s) = shared(
        MockChatModel::new("secondary")
            .reply(said("one"))
            .reply(said("two")),
    );
    let config = AgentConfig::default()
        .with_retry(llm_discovery_agent_core::RetryPolicy::default().with_retry_mid_stream(true));
    let agent = AgentBuilder::new(pool_of(vec![p, s]))
        .config(config)
        .build()
        .unwrap();
    let first = ask(&agent, "go").await;
    // two retries, then the move to the secondary voids the third partial reply too
    assert_eq!(resets(&first), 3);
    assert_eq!(switched(&first).len(), 1);
    assert!(outcome(&first).stop.is_completed());
    assert_eq!(primary.requests().len(), 3);
    // exhausting the retries put the slot in its cool-down: the next turn starts on the secondary
    let second = ask(&agent, "again").await;
    assert!(switched(&second).is_empty());
    assert_eq!(primary.requests().len(), 3);
}

// 2.4b-A4 -------------------------------------------------------------------------------------------------

#[tokio::test(start_paused = true)]
async fn a4_an_approval_given_on_one_slot_is_asked_again_on_the_fallback() {
    let runs = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&runs);
    let danger = FnTool::<()>::new(
        ToolSpec::new("danger", "a tool", json!({"type": "object"})),
        move |_: serde_json::Value, _cx| {
            let counter = Arc::clone(&counter);
            async move {
                counter.fetch_add(1, Ordering::SeqCst);
                Ok(ToolOutput::text("ran"))
            }
        },
    )
    .with_traits(ToolTraits::new().with_requires_approval(true));
    let approver = Arc::new(ScriptedApprover::new(vec![
        ApprovalDecision::approve(),
        ApprovalDecision::approve(),
    ]));
    // slot A asks for the call and then fails; slot B is asked to continue and issues the same call again
    let (_, a) = shared(three_failures(
        MockChatModel::new("a").reply(asks(vec![call("c1", "danger")])),
    ));
    let (_, b) = shared(
        MockChatModel::new("b")
            .reply(asks(vec![call("c1", "danger")]))
            .reply(said("done")),
    );
    let agent = AgentBuilder::new(pool_of(vec![a, b]))
        .tool(danger)
        .approver(Arc::clone(&approver))
        .build()
        .unwrap();
    let events = ask(&agent, "go").await;
    assert_eq!(switched(&events).len(), 1);
    assert!(outcome(&events).stop.is_completed());
    let requests = approver.requests();
    assert_eq!(requests.len(), 2, "asked again on the fallback slot");
    assert_ne!(requests[0].approval_id, requests[1].approval_id);
    assert_eq!(runs.load(Ordering::SeqCst), 2);
}

// 2.4b-A5 -------------------------------------------------------------------------------------------------

/// A record source that answers with fixed records and counts its calls.
struct Counting {
    calls: AtomicUsize,
    records: Vec<DiscoveredModel>,
}

impl RecordSource for Counting {
    fn refresh<'a>(
        &'a self,
        _exhausted: &'a [ModelInfo],
    ) -> BoxFuture<'a, Vec<(DiscoveredModel, Option<llm_discovery_agent_core::ApiKey>)>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let records = self.records.iter().map(|r| (r.clone(), None)).collect();
        Box::pin(std::future::ready(records))
    }
}

/// A port nothing listens on.
fn dead_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

fn record_at(port: u16, id: &str) -> DiscoveredModel {
    let origin = format!("http://127.0.0.1:{port}");
    let mut record = DiscoveredModel::at(&origin, id).unwrap();
    record.endpoint.openai_base_url = Some(Url::parse(&format!("{origin}/v1")).unwrap());
    record
}

#[tokio::test(start_paused = true)]
async fn a5_when_every_slot_fails_the_source_is_asked_once_and_a_quarantined_record_is_never_used()
{
    let (known, other) = (dead_port(), dead_port());
    let origin = format!("http://127.0.0.1:{known}/");
    let (_, primary) = shared(three_failures(
        MockChatModel::new("primary").with_info(info_at("primary", &origin)),
    ));
    let source = Arc::new(Counting {
        calls: AtomicUsize::new(0),
        records: vec![
            // at a known origin: joins as trusted, and is tried (it fails too: nothing listens)
            record_at(known, "fresh"),
            // at a new origin: quarantined, and never used
            record_at(other, "stranger"),
        ],
    });
    struct Shared(Arc<Counting>);
    impl RecordSource for Shared {
        fn refresh<'a>(
            &'a self,
            exhausted: &'a [ModelInfo],
        ) -> BoxFuture<'a, Vec<(DiscoveredModel, Option<llm_discovery_agent_core::ApiKey>)>>
        {
            self.0.refresh(exhausted)
        }
    }
    let pool = ModelPool::builder()
        .model(primary, None)
        .record_source(Shared(Arc::clone(&source)))
        .refresh(RefreshPolicy::default().with_scope(RefreshScope::Any))
        .build()
        .unwrap();
    let agent = AgentBuilder::new(pool.clone()).build().unwrap();
    let events = ask(&agent, "go").await;

    assert_eq!(
        source.calls.load(Ordering::SeqCst),
        1,
        "once per turn, though two slots failed after it"
    );
    let refreshed: Vec<u32> = events
        .iter()
        .filter_map(|e| match e {
            AgentEvent::ModelPoolRefreshed { added, .. } => Some(*added),
            _ => None,
        })
        .collect();
    assert_eq!(refreshed, vec![2]);
    // the step was retried on the fresh trusted slot, and on no other
    assert_eq!(
        switched(&events),
        vec![("primary".to_owned(), "fresh".to_owned())]
    );
    assert!(
        events
            .iter()
            .any(|e| matches!(e, AgentEvent::Warning(Warning::RecordQuarantined { .. })))
    );
    assert!(matches!(
        outcome(&events).stop,
        StopReason::ModelFailed { .. }
    ));
    let used: Vec<String> = events
        .iter()
        .filter_map(|e| match e {
            AgentEvent::StepStarted { model, .. } => Some(model.model_id.clone()),
            _ => None,
        })
        .collect();
    assert!(!used.iter().any(|m| m == "stranger"), "{used:?}");
    // a later turn asks again: one refresh per turn, not per pool
    let _ = ask(&agent, "again").await;
    assert_eq!(source.calls.load(Ordering::SeqCst), 2);
}

// 2.4b-A6 -------------------------------------------------------------------------------------------------

fn same_origin_agent(
    model: MockChatModel,
    limits: &OriginLimits,
    tool: Option<FnTool<()>>,
    config: AgentConfig,
) -> (Arc<MockChatModel>, llm_discovery_agent_core::Agent<()>) {
    let info = info_at("m", "http://127.0.0.1:5/");
    let (handle, model) = shared(model.with_info(info));
    let pool = ModelPool::builder()
        .model(model, None)
        .origin_limits(limits.clone())
        .build()
        .unwrap();
    let mut builder = AgentBuilder::new(pool).config(config);
    if let Some(tool) = tool {
        builder = builder.tool(tool);
    }
    (handle, builder.build().unwrap())
}

#[tokio::test(start_paused = true)]
async fn a6_a_second_agent_on_the_origin_waits_and_the_wait_ends_on_cancel_or_deadline() {
    let limits = OriginLimits::new();
    let (_, holder) = same_origin_agent(
        MockChatModel::new("m").hang(),
        &limits,
        None,
        AgentConfig::default(),
    );
    let mut first = holder.ask("hold the permit");
    // the first agent's call is under way
    while let Some(event) = first.next().await {
        if matches!(event, AgentEvent::StepStarted { .. }) {
            break;
        }
    }
    tokio::time::sleep(Duration::from_millis(50)).await;

    // cancel while waiting
    let (_, waiter) = same_origin_agent(
        MockChatModel::new("m").reply(said("never")),
        &limits,
        None,
        AgentConfig::default(),
    );
    let mut run = waiter.ask("wait");
    let handle = run.stop_handle();
    let mut events = Vec::new();
    while let Some(event) = run.next().await {
        if matches!(event, AgentEvent::Status(Phase::WaitingForSlot)) {
            let handle = handle.clone();
            tokio::spawn(async move {
                tokio::time::sleep(Duration::from_secs(2)).await;
                handle.cancel(CancelReason::User);
            });
        }
        events.push(event);
    }
    invariants::check(&events);
    assert!(
        events
            .iter()
            .any(|e| matches!(e, AgentEvent::Status(Phase::WaitingForSlot))),
        "the wait is announced"
    );
    assert!(matches!(
        outcome(&events).stop,
        StopReason::Cancelled {
            reason: CancelReason::User,
            ..
        }
    ));

    // a deadline while waiting
    let config = AgentConfig::default().with_budget(
        llm_discovery_agent_core::Budget::default().with_deadline(Duration::from_secs(3)),
    );
    let (model, deadline) = same_origin_agent(
        MockChatModel::new("m").reply(said("never")),
        &limits,
        None,
        config,
    );
    let started = Instant::now();
    let events = ask(&deadline, "wait").await;
    assert!(matches!(
        outcome(&events).stop,
        StopReason::Budget {
            kind: BudgetKind::Deadline,
            ..
        }
    ));
    assert!(started.elapsed() < Duration::from_secs(5));
    assert!(model.requests().is_empty(), "nothing was sent");
    drop(first);
}

#[tokio::test(start_paused = true)]
async fn a6_no_permit_is_held_across_a_slow_tool_or_a_backoff() {
    let limits = OriginLimits::new();
    let slow = FnTool::<()>::new(
        ToolSpec::new("slow", "a tool", json!({"type": "object"})),
        |_: serde_json::Value, _cx| async {
            tokio::time::sleep(Duration::from_secs(5)).await;
            Ok(ToolOutput::text("ran"))
        },
    );
    let (_, a) = same_origin_agent(
        MockChatModel::new("m")
            .reply(asks(vec![call("c1", "slow")]))
            .reply(said("a done")),
        &limits,
        Some(slow),
        AgentConfig::default(),
    );
    let (_, b) = same_origin_agent(
        MockChatModel::new("m").reply(said("b done")),
        &limits,
        None,
        AgentConfig::default(),
    );
    let start = Instant::now();
    let running = tokio::spawn(async move { drain(a.ask("a")).await });
    tokio::time::sleep(Duration::from_millis(100)).await;
    // the first agent is inside its tool; the second one's model call goes through
    let events = ask(&b, "b").await;
    assert!(outcome(&events).stop.is_completed());
    assert!(
        start.elapsed() < Duration::from_secs(5),
        "waited for the tool: {:?}",
        start.elapsed()
    );
    assert!(outcome(&running.await.unwrap()).stop.is_completed());

    // across a backoff: the first agent's call fails once and waits about a second to retry
    let limits = OriginLimits::new();
    let (_, a) = same_origin_agent(
        MockChatModel::new("m")
            .fail(MockFailure::Status(500))
            .reply(said("a done")),
        &limits,
        None,
        AgentConfig::default(),
    );
    let (_, b) = same_origin_agent(
        MockChatModel::new("m").reply(said("b done")),
        &limits,
        None,
        AgentConfig::default(),
    );
    let start = Instant::now();
    let running = tokio::spawn(async move { drain(a.ask("a")).await });
    tokio::time::sleep(Duration::from_millis(100)).await;
    let events = ask(&b, "b").await;
    assert!(outcome(&events).stop.is_completed());
    assert!(
        start.elapsed() < Duration::from_millis(900),
        "waited for the backoff: {:?}",
        start.elapsed()
    );
    assert!(outcome(&running.await.unwrap()).stop.is_completed());
}

// 2.4b-A7 -------------------------------------------------------------------------------------------------

#[tokio::test]
async fn a7_requirements_no_slot_meets_give_one_failed_event_and_nothing_else() {
    let mut card = ModelCard::new("small");
    card.load_state = LoadState::Unknown;
    card.served_context_length = Some(1000);
    let pool = ModelPool::builder()
        .model(Arc::new(MockChatModel::new("small")), Some(card))
        .build()
        .unwrap();
    let agent = AgentBuilder::<()>::new(pool)
        .requirements(ModelRequirements::default().with_min_context(100_000))
        .build()
        .unwrap();
    let events = drain(agent.ask("go")).await;
    invariants::check(&events);
    assert_eq!(events.len(), 1, "{events:?}");
    assert!(matches!(
        &events[0],
        AgentEvent::Failed(AgentError::NoSuitableModel { .. })
    ));
}

// for_step (M2) ------------------------------------------------------------------------------------------

#[tokio::test]
async fn a_step_that_offers_tools_goes_to_a_slot_that_may_call_them() {
    let tool = || {
        FnTool::<()>::new(
            ToolSpec::new("t", "a tool", json!({"type": "object"})),
            |_: serde_json::Value, _cx| async { Ok(ToolOutput::text("ran")) },
        )
    };
    let build = |tools: bool| {
        let (no_tools, a) = shared(
            MockChatModel::new("no-tools")
                .with_support(ModelFeature::Tools, Support::NotReported)
                .reply(said("from no-tools")),
        );
        let (with_tools, b) =
            shared(MockChatModel::new("with-tools").reply(said("from with-tools")));
        let mut builder = AgentBuilder::new(pool_of(vec![a, b]));
        if tools {
            builder = builder.tool(tool());
        }
        (no_tools, with_tools, builder.build().unwrap())
    };

    // with a tool offered, the slot that is known not to support tools is skipped
    let (no_tools, with_tools, agent) = build(true);
    let events = ask(&agent, "go").await;
    assert!(outcome(&events).stop.is_completed());
    assert!(no_tools.requests().is_empty());
    assert_eq!(with_tools.requests().len(), 1);
    assert_eq!(
        outcome(&events).model.as_ref().unwrap().model_id,
        "with-tools"
    );

    // with no tool offered, the first slot serves
    let (no_tools, with_tools, agent) = build(false);
    let events = ask(&agent, "go").await;
    assert!(outcome(&events).stop.is_completed());
    assert_eq!(no_tools.requests().len(), 1);
    assert!(with_tools.requests().is_empty());
}

// the ModelSwitched event carries the scrubbed failure, never the raw client error ---------------------------

#[tokio::test(start_paused = true)]
async fn a2_model_switched_carries_a_scrubbed_failure_and_a_protocol_fault_moves_on() {
    const SECRET: &str = "sk-canary-switch-5521-ZZ";
    // the failing server echoes the secret in its error body
    let (_, a) = shared(
        MockChatModel::new("a")
            .fail_with_body(500, format!("upstream said {SECRET}"))
            .fail_with_body(500, format!("upstream said {SECRET}"))
            .fail_with_body(500, format!("upstream said {SECRET}")),
    );
    let (_, b) = shared(MockChatModel::new("b").reply(said("fine")));
    let agent = AgentBuilder::new(pool_of(vec![a, b]))
        .redact(SECRET)
        .build()
        .unwrap();
    let events = ask(&agent, "go").await;
    assert!(outcome(&events).stop.is_completed());
    let switched: Vec<_> = events
        .iter()
        .filter_map(|e| match e {
            AgentEvent::ModelSwitched { kind, failure, .. } => Some((*kind, failure.clone())),
            _ => None,
        })
        .collect();
    assert_eq!(switched.len(), 1);
    assert_eq!(switched[0].0, llm_discovery_agent_core::ErrorKind::Server);
    assert!(
        switched[0].1.message.contains("[redacted]"),
        "the echo was there and was scrubbed: {}",
        switched[0].1.message
    );
    let wire = format!("{events:?}");
    assert!(
        !wire.contains(SECRET),
        "the secret reached an event: {wire}"
    );

    // a reply that only breaks the protocol is a transient fault: the turn moves on
    let broken = || {
        llm_discovery_agent_core::ChatResponse::new(
            llm_discovery_agent_core::AiMessage::new(""),
            llm_discovery_agent_core::FinishReason::ToolCalls,
        )
    };
    let (_, a) = shared(MockChatModel::new("a").reply(broken()).reply(broken()));
    let (_, b) = shared(MockChatModel::new("b").reply(said("fine")));
    let agent = AgentBuilder::new(pool_of(vec![a, b])).build().unwrap();
    let events = ask(&agent, "go").await;
    assert!(
        outcome(&events).stop.is_completed(),
        "{:?}",
        outcome(&events).stop
    );
    let kinds: Vec<_> = events
        .iter()
        .filter_map(|e| match e {
            AgentEvent::ModelSwitched { kind, .. } => Some(*kind),
            _ => None,
        })
        .collect();
    assert_eq!(kinds, vec![llm_discovery_agent_core::ErrorKind::Protocol]);
}

// 2.4b review fixes (#352) ---------------------------------------------------------------------------------

/// A record source that waits for `delay` (or for ever), counts its calls and answers with no records.
struct Slow {
    calls: Arc<AtomicUsize>,
    delay: Option<Duration>,
}

impl RecordSource for Slow {
    fn refresh<'a>(
        &'a self,
        _exhausted: &'a [ModelInfo],
    ) -> BoxFuture<'a, Vec<(DiscoveredModel, Option<llm_discovery_agent_core::ApiKey>)>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let delay = self.delay;
        Box::pin(async move {
            match delay {
                Some(d) => tokio::time::sleep(d).await,
                None => std::future::pending::<()>().await,
            }
            Vec::new()
        })
    }
}

fn tool() -> FnTool<()> {
    FnTool::<()>::new(
        ToolSpec::new("t", "a tool", json!({"type": "object"})),
        |_: serde_json::Value, _cx| async { Ok(ToolOutput::text("ran")) },
    )
}

#[tokio::test]
async fn m1_a_tools_step_stays_when_the_only_tools_slot_is_in_another_tier() {
    use llm_discovery_agent_core::{SlotOptions, SlotTier};
    let (no_tools, a) = shared(
        MockChatModel::new("no-tools")
            .with_support(ModelFeature::Tools, Support::NotReported)
            .reply(said("from no-tools")),
    );
    let (with_tools, b) = shared(MockChatModel::new("with-tools").reply(said("from with-tools")));
    let pool = ModelPool::builder()
        .model_with(a, None, SlotOptions::new().with_tier(SlotTier::new("a")))
        .model_with(b, None, SlotOptions::new().with_tier(SlotTier::new("b")))
        .build()
        .unwrap();
    let config =
        AgentConfig::default().with_fallback(FallbackPolicy::default().with_same_tier_only(true));
    let agent = AgentBuilder::new(pool)
        .config(config)
        .tool(tool())
        .build()
        .unwrap();
    let events = ask(&agent, "go").await;
    assert!(outcome(&events).stop.is_completed());
    assert_eq!(no_tools.requests().len(), 1, "the tier is kept");
    assert!(with_tools.requests().is_empty());
}

#[tokio::test(start_paused = true)]
async fn m2_a_cancel_or_deadline_during_the_refresh_ends_the_turn_as_that() {
    let calls = Arc::new(AtomicUsize::new(0));
    let build = |config: AgentConfig| {
        let (_, p) = shared(three_failures(MockChatModel::new("primary")));
        let pool = ModelPool::builder()
            .model(p, None)
            .record_source(Slow {
                calls: Arc::clone(&calls),
                delay: None,
            })
            .refresh(
                RefreshPolicy::default()
                    .with_scope(RefreshScope::Any)
                    .with_timeout(Duration::from_secs(600)),
            )
            .build()
            .unwrap();
        AgentBuilder::new(pool).config(config).build().unwrap()
    };

    let agent = build(AgentConfig::default());
    let mut run = agent.ask("go");
    let handle = run.stop_handle();
    let mut events = Vec::new();
    while let Some(event) = run.next().await {
        if matches!(event, AgentEvent::StepStarted { .. }) {
            let handle = handle.clone();
            tokio::spawn(async move {
                tokio::time::sleep(Duration::from_secs(30)).await;
                handle.cancel(CancelReason::User);
            });
        }
        events.push(event);
    }
    invariants::check(&events);
    assert!(
        matches!(
            outcome(&events).stop,
            StopReason::Cancelled {
                reason: CancelReason::User,
                ..
            }
        ),
        "{:?}",
        outcome(&events).stop
    );

    let config = AgentConfig::default().with_budget(
        llm_discovery_agent_core::Budget::default().with_deadline(Duration::from_secs(60)),
    );
    let events = ask(&build(config), "go").await;
    assert!(
        matches!(
            outcome(&events).stop,
            StopReason::Budget {
                kind: BudgetKind::Deadline,
                ..
            }
        ),
        "{:?}",
        outcome(&events).stop
    );
}

#[tokio::test(start_paused = true)]
async fn m3_concurrent_turns_share_one_refresh() {
    let calls = Arc::new(AtomicUsize::new(0));
    let (_, p) = shared(
        MockChatModel::new("primary")
            .fail(MockFailure::Status(500))
            .fail(MockFailure::Status(500))
            .fail(MockFailure::Status(500))
            .fail(MockFailure::Status(500))
            .fail(MockFailure::Status(500))
            .fail(MockFailure::Status(500))
            .fail(MockFailure::Status(500))
            .fail(MockFailure::Status(500))
            .fail(MockFailure::Status(500)),
    );
    let pool = ModelPool::builder()
        .model(p, None)
        .record_source(Slow {
            calls: Arc::clone(&calls),
            delay: Some(Duration::from_secs(1)),
        })
        .refresh(RefreshPolicy::default().with_scope(RefreshScope::Any))
        .build()
        .unwrap();
    let agents: Vec<_> = (0..3)
        .map(|_| AgentBuilder::new(pool.clone()).build().unwrap())
        .collect();
    let (a, b, c) = tokio::join!(
        ask(&agents[0], "one"),
        ask(&agents[1], "two"),
        ask(&agents[2], "three")
    );
    for events in [&a, &b, &c] {
        assert!(
            events
                .iter()
                .any(|e| matches!(e, AgentEvent::ModelPoolRefreshed { .. })),
            "every turn saw the refresh answer"
        );
    }
    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "three turns, one call of the source"
    );
}

/// Gate 3, backend M3: a refresh that failed is single flight too: the turns behind it do not each wait out
/// the source's timeout, and a turn right after does not start a fresh scan.
#[tokio::test(start_paused = true)]
async fn m3_a_hanging_source_is_waited_for_once_not_once_per_turn() {
    let calls = Arc::new(AtomicUsize::new(0));
    let (_, p) = shared(
        MockChatModel::new("primary")
            .fail(MockFailure::Status(500))
            .fail(MockFailure::Status(500))
            .fail(MockFailure::Status(500))
            .fail(MockFailure::Status(500))
            .fail(MockFailure::Status(500))
            .fail(MockFailure::Status(500))
            .fail(MockFailure::Status(500))
            .fail(MockFailure::Status(500))
            .fail(MockFailure::Status(500))
            .fail(MockFailure::Status(500))
            .fail(MockFailure::Status(500))
            .fail(MockFailure::Status(500)),
    );
    let pool = ModelPool::builder()
        .model(p, None)
        .record_source(Slow {
            calls: Arc::clone(&calls),
            delay: None,
        })
        .refresh(
            RefreshPolicy::default()
                .with_scope(RefreshScope::Any)
                .with_timeout(Duration::from_secs(10)),
        )
        .build()
        .unwrap();
    let agents: Vec<_> = (0..3)
        .map(|_| AgentBuilder::new(pool.clone()).build().unwrap())
        .collect();
    let started = Instant::now();
    let (a, b, c) = tokio::join!(
        ask(&agents[0], "one"),
        ask(&agents[1], "two"),
        ask(&agents[2], "three")
    );
    for events in [&a, &b, &c] {
        assert!(!outcome(events).stop.is_completed());
    }
    assert_eq!(calls.load(Ordering::SeqCst), 1, "one call of the source");
    assert!(
        started.elapsed() < Duration::from_secs(25),
        "the timeout was waited once, not three times: {:?}",
        started.elapsed()
    );
    // a turn right after does not start another scan
    let _ = ask(&agents[0], "four").await;
    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "inside the negative window"
    );
}

#[tokio::test(start_paused = true)]
async fn m4_same_tier_only_on_a_tiered_slot_does_not_refresh() {
    use llm_discovery_agent_core::{SlotOptions, SlotTier};
    let calls = Arc::new(AtomicUsize::new(0));
    let (_, p) = shared(three_failures(MockChatModel::new("primary")));
    let pool = ModelPool::builder()
        .model_with(p, None, SlotOptions::new().with_tier(SlotTier::new("a")))
        .record_source(Slow {
            calls: Arc::clone(&calls),
            delay: Some(Duration::from_secs(1)),
        })
        .refresh(RefreshPolicy::default().with_scope(RefreshScope::Any))
        .build()
        .unwrap();
    let config =
        AgentConfig::default().with_fallback(FallbackPolicy::default().with_same_tier_only(true));
    let agent = AgentBuilder::new(pool).config(config).build().unwrap();
    let events = ask(&agent, "go").await;
    assert!(matches!(
        outcome(&events).stop,
        StopReason::ModelFailed { .. }
    ));
    assert_eq!(
        calls.load(Ordering::SeqCst),
        0,
        "refreshed slots have no tier"
    );
}

#[tokio::test(start_paused = true)]
async fn m4_same_tier_only_on_an_untiered_slot_still_refreshes() {
    use llm_discovery_agent_core::SlotOptions;
    let calls = Arc::new(AtomicUsize::new(0));
    let (_, p) = shared(three_failures(MockChatModel::new("primary")));
    let pool = ModelPool::builder()
        .model_with(p, None, SlotOptions::new())
        .record_source(Slow {
            calls: Arc::clone(&calls),
            delay: Some(Duration::from_secs(1)),
        })
        .refresh(RefreshPolicy::default().with_scope(RefreshScope::Any))
        .build()
        .unwrap();
    let config =
        AgentConfig::default().with_fallback(FallbackPolicy::default().with_same_tier_only(true));
    let agent = AgentBuilder::new(pool).config(config).build().unwrap();
    let events = ask(&agent, "go").await;
    assert!(matches!(
        outcome(&events).stop,
        StopReason::ModelFailed { .. }
    ));
    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "an untiered slot has no tier to keep, so it refreshes"
    );
}

#[cfg(feature = "context")]
#[tokio::test(start_paused = true)]
async fn m5_the_retries_before_an_overflow_are_counted_in_the_redo_numbers() {
    use llm_discovery_agent_core::ResetReason;
    let (_, a) = shared(
        MockChatModel::new("a")
            .fail(MockFailure::Status(500))
            .fail(MockFailure::ContextOverflow {
                limit: Some(8192),
                requested: Some(9000),
            })
            .reply(said("ok")),
    );
    let agent = AgentBuilder::new(pool_of(vec![a])).build().unwrap();
    let history: Vec<_> = (0..80)
        .flat_map(|n| {
            [
                llm_discovery_agent_core::Message::human(format!("q{n} {}", "word ".repeat(50))),
                llm_discovery_agent_core::Message::ai(format!("a{n} {}", "word ".repeat(50))),
            ]
        })
        .collect();
    let events = common::drain(agent.run(
        history,
        llm_discovery_agent_core::TurnInput::text("and now?"),
        llm_discovery_agent_core::RunContext::default(),
    ))
    .await;
    assert!(
        outcome(&events).stop.is_completed(),
        "{:?}",
        outcome(&events).stop
    );
    let steps: Vec<(u32, u32, ResetReason)> = events
        .iter()
        .filter_map(|e| match e {
            AgentEvent::StepReset {
                index,
                attempt,
                reason,
                ..
            } => Some((*index, *attempt, *reason)),
            _ => None,
        })
        .collect();
    assert_eq!(
        steps,
        vec![(0, 2, ResetReason::Retry), (0, 3, ResetReason::Refit)]
    );
}

#[cfg(feature = "context")] // the re-fit and the window warning belong to the context manager
#[tokio::test(start_paused = true)]
async fn m5_a_refit_is_per_slot_every_redo_is_counted_and_a_new_slot_warns_about_its_window() {
    use llm_discovery_agent_core::ResetReason;
    let overflow = || MockFailure::ContextOverflow {
        limit: Some(8192),
        requested: Some(9000),
    };
    let (_, a) = shared(
        MockChatModel::new("a")
            .fail(overflow())
            .fail(MockFailure::Status(500))
            .fail(MockFailure::Status(500))
            .fail(MockFailure::Status(500)),
    );
    let (b, bm) = shared(MockChatModel::new("b").fail(overflow()).reply(said("ok")));
    let agent = AgentBuilder::new(pool_of(vec![a, bm])).build().unwrap();
    let history: Vec<_> = (0..80)
        .flat_map(|n| {
            [
                llm_discovery_agent_core::Message::human(format!("q{n} {}", "word ".repeat(50))),
                llm_discovery_agent_core::Message::ai(format!("a{n} {}", "word ".repeat(50))),
            ]
        })
        .collect();
    let events = common::drain(agent.run(
        history,
        llm_discovery_agent_core::TurnInput::text("and now?"),
        llm_discovery_agent_core::RunContext::default(),
    ))
    .await;
    invariants::check(&events);
    assert!(
        outcome(&events).stop.is_completed(),
        "{:?}",
        outcome(&events).stop
    );
    assert_eq!(b.requests().len(), 2, "b was re-fitted once on its own");
    let steps: Vec<(u32, u32, ResetReason)> = events
        .iter()
        .filter_map(|e| match e {
            AgentEvent::StepReset {
                index,
                attempt,
                reason,
                ..
            } => Some((*index, *attempt, *reason)),
            _ => None,
        })
        .collect();
    assert_eq!(
        steps,
        vec![
            // one count for the step: the re-fit, the two retries of a, the move to b, b's own re-fit
            (0, 2, ResetReason::Refit),
            (0, 3, ResetReason::Retry),
            (0, 4, ResetReason::Retry),
            (0, 5, ResetReason::Fallback),
            (0, 6, ResetReason::Refit),
        ]
    );
    let assumed = events
        .iter()
        .filter(|e| matches!(e, AgentEvent::Warning(Warning::WindowAssumed { .. })))
        .count();
    assert_eq!(assumed, 2, "once for each slot");
}

#[tokio::test(start_paused = true)]
async fn m6_max_model_calls_bounds_the_switches() {
    let (_, a) = shared(three_failures(MockChatModel::new("a")));
    let (_, b) = shared(three_failures(MockChatModel::new("b")));
    let (c, cm) = shared(MockChatModel::new("c").reply(said("never")));
    let config = AgentConfig::default()
        .with_budget(llm_discovery_agent_core::Budget::default().with_max_model_calls(2));
    let agent = AgentBuilder::new(pool_of(vec![a, b, cm]))
        .config(config)
        .build()
        .unwrap();
    let events = ask(&agent, "go").await;
    assert!(
        matches!(
            outcome(&events).stop,
            StopReason::Budget {
                kind: BudgetKind::ModelCalls,
                ..
            }
        ),
        "{:?}",
        outcome(&events).stop
    );
    assert!(c.requests().is_empty(), "the third slot was never tried");
}

fn reset_log(events: &[AgentEvent]) -> Vec<(u32, llm_discovery_agent_core::ResetReason)> {
    events
        .iter()
        .filter_map(|e| match e {
            AgentEvent::StepReset {
                attempt, reason, ..
            } => Some((*attempt, *reason)),
            _ => None,
        })
        .collect()
}

#[tokio::test(start_paused = true)]
async fn m7_every_redo_emits_step_reset_with_the_reason_and_the_run_number() {
    use llm_discovery_agent_core::ResetReason;
    // a stream retry with nothing shown yet is a redo too
    let (_, a) = shared(
        MockChatModel::new("a")
            .fail(MockFailure::Status(500))
            .reply(said("ok")),
    );
    let agent = AgentBuilder::new(pool_of(vec![a])).build().unwrap();
    let events = ask(&agent, "go").await;
    assert_eq!(reset_log(&events), vec![(2, ResetReason::Retry)]);

    // A to B to C: each move is a fallback with nothing shown, and the run number goes 2 then 3
    let one_failure = |id: &str| {
        let (_, m) = shared(three_failures(MockChatModel::new(id)));
        m
    };
    let (_, c) = shared(MockChatModel::new("c").reply(said("ok")));
    let agent = AgentBuilder::new(pool_of(vec![one_failure("a"), one_failure("b"), c]))
        .config(
            AgentConfig::default().with_retry(
                llm_discovery_agent_core::RetryPolicy::default()
                    .with_max_attempts(std::num::NonZeroU32::new(1).unwrap()),
            ),
        )
        .build()
        .unwrap();
    let events = ask(&agent, "go").await;
    assert!(outcome(&events).stop.is_completed());
    assert_eq!(
        reset_log(&events),
        vec![(2, ResetReason::Fallback), (3, ResetReason::Fallback)]
    );
}

#[tokio::test(start_paused = true)]
async fn m8_a_cut_off_notice_survives_a_fallback_redo() {
    let (_, a) = shared(
        MockChatModel::new("a")
            .reply_with_finish(
                "part",
                vec![call("a", "t")],
                llm_discovery_agent_core::FinishReason::Length,
            )
            .fail(MockFailure::Status(500))
            .fail(MockFailure::Status(500))
            .fail(MockFailure::Status(500)),
    );
    let (b, bm) = shared(MockChatModel::new("b").reply(said("ok")));
    let agent = AgentBuilder::new(pool_of(vec![a, bm])).build().unwrap();
    let events = ask(&agent, "go").await;
    assert!(
        outcome(&events).stop.is_completed(),
        "{:?}",
        outcome(&events).stop
    );
    let notice: String = AgentConfig::default()
        .notices
        .reply_cut_off
        .chars()
        .take(12)
        .collect();
    let seen = format!("{:?}", b.requests()[0].messages);
    assert!(
        seen.contains(&notice),
        "the redo on b carries the notice: {seen}"
    );
}

#[tokio::test(start_paused = true)]
async fn m9_a_turn_waiting_for_another_turns_refresh_ends_at_its_own_deadline() {
    let calls = Arc::new(AtomicUsize::new(0));
    let failing = || {
        let mut model = MockChatModel::new("primary");
        for _ in 0..6 {
            model = model.fail(MockFailure::Status(500));
        }
        model
    };
    let (_, p) = shared(failing());
    let pool = ModelPool::builder()
        .model(p, None)
        .record_source(Slow {
            calls: Arc::clone(&calls),
            delay: Some(Duration::from_secs(30)),
        })
        .refresh(
            RefreshPolicy::default()
                .with_scope(RefreshScope::Any)
                .with_timeout(Duration::from_secs(60)),
        )
        .build()
        .unwrap();
    let slow = AgentBuilder::new(pool.clone()).build().unwrap();
    let config = AgentConfig::default().with_budget(
        llm_discovery_agent_core::Budget::default().with_deadline(Duration::from_secs(3)),
    );
    let short = AgentBuilder::new(pool).config(config).build().unwrap();
    let started = Instant::now();
    let (_, b) = tokio::join!(ask(&slow, "one"), async {
        // let the first turn reach the refresh and take the gate
        tokio::time::sleep(Duration::from_secs(1)).await;
        let events = ask(&short, "two").await;
        (events, Instant::now())
    });
    let (events, ended) = b;
    assert!(
        matches!(
            outcome(&events).stop,
            StopReason::Budget {
                kind: BudgetKind::Deadline,
                ..
            }
        ),
        "{:?}",
        outcome(&events).stop
    );
    assert!(
        ended.duration_since(started) < Duration::from_secs(10),
        "ended at its own deadline, not after the other turn's refresh"
    );
    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "the source was called once"
    );
}
