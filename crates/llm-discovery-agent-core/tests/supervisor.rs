//! Supervisor tests (step 4.1, T8): admission, slots, the watchdog, the drop guard, shutdown and detaching.
//!
//! The watchdog tests use a hook that sleeps in `before_model` and ignores the cancel, so the turn cannot stop by
//! itself: the supervisor has to abort it. The panic that escapes layer 1 is injected by a unit test in
//! `src/supervisor.rs`, because no public seam can raise one.

#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use llm_discovery_agent_core::mock::MockChatModel;
use llm_discovery_agent_core::{
    AdmissionError, Agent, AgentError, AgentEvent, BoxFuture, CancelReason, Checkpoint, FnTool,
    HistoryStore, Hook, HookAction, LoadReport, MemoryStore, Message, NewRecord, Record,
    RunContext, RunOutcome, Session, SessionId, SessionState, StopReason, StoreError, StoreLock,
    Supervisor, SupervisorConfig, SupervisorStats, ToolError, ToolOutput, ToolResult, ToolSpec,
    TurnContext, TurnHandle, TurnInput,
};

use common::session_scenarios::{agent_of, records};
use common::{asks, builder, call, said};

fn id(name: &str) -> SessionId {
    SessionId::new(name).unwrap()
}

fn memory() -> Arc<dyn HistoryStore> {
    Arc::new(MemoryStore::new())
}

async fn open(store: &Arc<dyn HistoryStore>, name: &str) -> Session {
    Session::open_or_create(Arc::clone(store), id(name))
        .await
        .unwrap()
        .session
}

fn start(
    sup: &Supervisor,
    agent: &Agent<()>,
    session: &Session,
    text: &str,
) -> Result<TurnHandle, AdmissionError> {
    sup.start(agent, session, TurnInput::text(text), RunContext::default())
}

fn start_background(
    sup: &Supervisor,
    agent: &Agent<()>,
    session: &Session,
    text: &str,
) -> Result<TurnHandle, AdmissionError> {
    sup.start_background(agent, session, TurnInput::text(text), RunContext::default())
}

/// Reads events until the first step has started, so the turn is in its model call.
async fn until_step(handle: &mut TurnHandle) {
    while let Some(event) = handle.next_event().await {
        if matches!(event, AgentEvent::StepStarted { .. }) {
            break;
        }
    }
    settle().await;
}

/// Lets every ready task run.
async fn settle() {
    for _ in 0..20 {
        tokio::task::yield_now().await;
    }
}

fn cancelled_with(outcome: &RunOutcome) -> Option<&CancelReason> {
    match &outcome.stop {
        StopReason::Cancelled { reason, .. } => Some(reason),
        _ => None,
    }
}

/// A hook that sleeps at the first checkpoint of a step and does not look at the cancel token. (The model-call
/// hooks are raced against the cancel token by the loop, so this seam is the one that can ignore it.)
struct Slow(Duration);

impl Hook<()> for Slow {
    fn checkpoint<'a>(
        &'a self,
        at: Checkpoint,
        _cx: &'a TurnContext<()>,
    ) -> BoxFuture<'a, HookAction> {
        let delay = self.0;
        Box::pin(async move {
            if at == Checkpoint::BeforeStep {
                tokio::time::sleep(delay).await;
            }
            HookAction::Continue
        })
    }
}

fn slow_agent(model: MockChatModel, delay: Duration) -> Agent<()> {
    let (_, builder) = builder(model);
    builder.hook(Slow(delay)).build().unwrap()
}

/// A store that fails the test when two appends to it overlap.
struct Probe {
    inner: MemoryStore,
    in_flight: AtomicUsize,
    overlapped: AtomicBool,
    fail_appends: AtomicBool,
}

impl Probe {
    fn new() -> Self {
        Self {
            inner: MemoryStore::new(),
            in_flight: AtomicUsize::new(0),
            overlapped: AtomicBool::new(false),
            fail_appends: AtomicBool::new(false),
        }
    }
}

impl HistoryStore for Probe {
    fn load<'a>(
        &'a self,
        id: &'a SessionId,
    ) -> BoxFuture<'a, Result<(SessionState, LoadReport), StoreError>> {
        self.inner.load(id)
    }

    fn append<'a>(
        &'a self,
        id: &'a SessionId,
        record: NewRecord,
    ) -> BoxFuture<'a, Result<Record, StoreError>> {
        Box::pin(async move {
            if self.fail_appends.load(Ordering::SeqCst) {
                return Err(StoreError::backend("the disk is full"));
            }
            if self.in_flight.fetch_add(1, Ordering::SeqCst) > 0 {
                self.overlapped.store(true, Ordering::SeqCst);
            }
            for _ in 0..3 {
                tokio::task::yield_now().await;
            }
            let stored = self.inner.append(id, record).await;
            self.in_flight.fetch_sub(1, Ordering::SeqCst);
            stored
        })
    }

    fn lock<'a>(&'a self, id: &'a SessionId) -> BoxFuture<'a, Result<StoreLock, StoreError>> {
        self.inner.lock(id)
    }
}

// ------------------------------------------------------------------------------------------ 4.1-A1

#[tokio::test]
async fn a_second_start_on_a_busy_session_is_session_busy() {
    let (_, agent) = agent_of(MockChatModel::new("m").hang());
    let session = Session::transient();
    let sup = Supervisor::new(SupervisorConfig::new());
    let mut first = start(&sup, &agent, &session, "a").unwrap();
    until_step(&mut first).await;
    let second = start(&sup, &agent, &session, "b");
    assert_eq!(second.unwrap_err(), AdmissionError::SessionBusy);
    // the refusal did not disturb the first turn, and nothing was counted for the second
    assert_eq!(sup.stats().interactive, 1);
    first.cancel(CancelReason::User);
    let outcome = first.outcome().await.unwrap();
    assert_eq!(cancelled_with(&outcome), Some(&CancelReason::User));
    assert_eq!(sup.stats(), SupervisorStats::default());
    // the session is free again
    let (_, again) = agent_of(MockChatModel::new("m").reply(said("ok")));
    assert!(start(&sup, &again, &session, "c").is_ok());
}

#[tokio::test]
async fn max_interactive_reached_is_no_slot_and_a_finished_turn_frees_it() {
    let (_, agent) = agent_of(MockChatModel::new("m").hang());
    let sup = Supervisor::new(SupervisorConfig::new().with_max_interactive(NonZeroUsize::new(1)));
    let (a, b) = (Session::transient(), Session::transient());
    let mut first = start(&sup, &agent, &a, "a").unwrap();
    until_step(&mut first).await;
    let refused = start(&sup.clone(), &agent, &b, "b");
    assert_eq!(refused.unwrap_err(), AdmissionError::NoSlot);
    // the refused turn did not take session b
    assert!(b.history().await.unwrap().is_empty());
    first.cancel(CancelReason::User);
    first.outcome().await.unwrap();
    let (_, quick) = agent_of(MockChatModel::new("m").reply(said("ok")));
    let second = start(&sup, &quick, &b, "b").unwrap();
    assert!(second.outcome().await.is_ok());
}

#[tokio::test]
async fn after_stop_all_or_drain_a_start_is_closed() {
    let (_, agent) = agent_of(MockChatModel::new("m").reply(said("ok")));
    let session = Session::transient();

    let stopped = Supervisor::new(SupervisorConfig::new());
    stopped.stop_all(CancelReason::Shutdown);
    assert_eq!(
        start(&stopped, &agent, &session, "a").unwrap_err(),
        AdmissionError::Closed
    );
    assert_eq!(
        start_background(&stopped, &agent, &session, "a").unwrap_err(),
        AdmissionError::Closed
    );

    let drained = Supervisor::new(SupervisorConfig::new());
    assert_eq!(
        drained.drain(Duration::from_secs(1)).await,
        Default::default()
    );
    assert_eq!(
        start(&drained, &agent, &session, "a").unwrap_err(),
        AdmissionError::Closed
    );
}

#[test]
fn admission_errors_are_retryable_only_when_waiting_helps() {
    assert!(AgentError::from(AdmissionError::SessionBusy).is_retryable());
    assert!(AgentError::from(AdmissionError::NoSlot).is_retryable());
    assert!(!AgentError::from(AdmissionError::Closed).is_retryable());
}

// ------------------------------------------------------------------------------------------ 4.1-A2

/// The text of the last human message in a request.
fn asked(model: &MockChatModel, call: usize) -> String {
    let request = &model.requests()[call];
    let human = request
        .messages
        .iter()
        .rev()
        .find_map(|m| match m {
            Message::Human(h) => Some(h),
            _ => None,
        })
        .unwrap();
    serde_json::to_string(&human.content).unwrap()
}

#[tokio::test]
async fn background_turns_take_one_slot_in_first_in_first_out_order() {
    let (model, agent) = agent_of(
        MockChatModel::new("m")
            .hang()
            .reply(said("two"))
            .reply(said("three")),
    );
    let sup = Supervisor::new(SupervisorConfig::new());
    let sessions = [
        Session::transient(),
        Session::transient(),
        Session::transient(),
    ];
    let mut first = start_background(&sup, &agent, &sessions[0], "one").unwrap();
    until_step(&mut first).await;
    let second = start_background(&sup, &agent, &sessions[1], "two").unwrap();
    let third = start_background(&sup, &agent, &sessions[2], "three").unwrap();
    settle().await;
    let stats = sup.stats();
    assert_eq!(
        (stats.background, stats.queued, stats.interactive),
        (1, 2, 0)
    );
    assert_eq!(model.requests().len(), 1, "the queued turns have not run");

    first.cancel(CancelReason::User);
    first.outcome().await.unwrap();
    assert!(second.outcome().await.unwrap().reply.is_some());
    assert!(third.outcome().await.unwrap().reply.is_some());
    assert_eq!(model.requests().len(), 3);
    assert!(asked(&model, 1).contains("two"));
    assert!(asked(&model, 2).contains("three"));
    assert_eq!(sup.stats(), SupervisorStats::default());
}

#[tokio::test]
async fn the_reserve_keeps_the_last_slot_from_background_turns() {
    let (_, agent) = agent_of(MockChatModel::new("m").hang().reply(said("two")));
    let config = SupervisorConfig::new()
        .with_background_slots(NonZeroUsize::new(2).unwrap())
        .with_background_reserve(1);
    let sup = Supervisor::new(config);
    let (a, b) = (Session::transient(), Session::transient());
    let mut first = start_background(&sup, &agent, &a, "one").unwrap();
    until_step(&mut first).await;
    let second = start_background(&sup, &agent, &b, "two").unwrap();
    settle().await;
    // two slots exist, but one is the reserve: the second background turn waits
    let stats = sup.stats();
    assert_eq!((stats.background, stats.queued), (1, 1));
    first.cancel(CancelReason::User);
    first.outcome().await.unwrap();
    assert!(second.outcome().await.is_ok());
}

#[tokio::test]
async fn without_a_reserve_two_slots_run_two_background_turns_at_once() {
    let (_, agent) = agent_of(MockChatModel::new("m").hang().hang());
    let config = SupervisorConfig::new().with_background_slots(NonZeroUsize::new(2).unwrap());
    let sup = Supervisor::new(config);
    let (a, b) = (Session::transient(), Session::transient());
    let first = start_background(&sup, &agent, &a, "one").unwrap();
    let second = start_background(&sup, &agent, &b, "two").unwrap();
    settle().await;
    assert_eq!((sup.stats().background, sup.stats().queued), (2, 0));
    sup.stop_all(CancelReason::Shutdown);
    first.outcome().await.unwrap();
    second.outcome().await.unwrap();
}

#[tokio::test]
async fn an_interactive_turn_does_not_wait_behind_a_background_one() {
    let (_, agent) = agent_of(MockChatModel::new("m").hang().reply(said("now")));
    let sup = Supervisor::new(SupervisorConfig::new());
    let (a, b) = (Session::transient(), Session::transient());
    let mut background = start_background(&sup, &agent, &a, "slow").unwrap();
    until_step(&mut background).await;
    let interactive = start(&sup, &agent, &b, "now").unwrap();
    assert!(interactive.outcome().await.unwrap().reply.is_some());
    background.cancel(CancelReason::User);
    background.outcome().await.unwrap();
}

#[tokio::test]
async fn a_queued_background_turn_that_is_cancelled_never_runs_and_writes_nothing() {
    let store = memory();
    let (model, agent) = agent_of(MockChatModel::new("m").hang());
    let sup = Supervisor::new(SupervisorConfig::new());
    let (a, b) = (Session::transient(), open(&store, "queued").await);
    let mut first = start_background(&sup, &agent, &a, "one").unwrap();
    until_step(&mut first).await;
    let second = start_background(&sup, &agent, &b, "two").unwrap();
    settle().await;
    assert_eq!(sup.stats().queued, 1);
    second.cancel(CancelReason::User);
    let outcome = second.outcome().await.unwrap();
    assert_eq!(cancelled_with(&outcome), Some(&CancelReason::User));
    assert_eq!(sup.stats().queued, 0);
    assert_eq!(model.requests().len(), 1);
    assert!(records(&store, b.id()).await.is_empty());
    // its session is free again
    let (_, quick) = agent_of(MockChatModel::new("m").reply(said("ok")));
    assert!(start(&sup, &quick, &b, "later").is_ok());
    first.cancel(CancelReason::User);
    first.outcome().await.unwrap();
}

// ------------------------------------------------------------------------------------------ 4.1-A3

#[tokio::test(start_paused = true)]
async fn the_watchdog_cancels_a_cooperative_turn_at_the_timeout() {
    let store = memory();
    let session = open(&store, "coop").await;
    let (_, agent) = agent_of(MockChatModel::new("m").hang());
    let config = SupervisorConfig::new().with_turn_timeout(Some(Duration::from_secs(10)));
    let sup = Supervisor::new(config);
    let handle = start(&sup, &agent, &session, "go").unwrap();
    let outcome = handle.outcome().await.unwrap();
    assert_eq!(cancelled_with(&outcome), Some(&CancelReason::Timeout));
    // the loop itself closed the turn: no recovery marker
    let ends: Vec<_> = records(&store, session.id())
        .await
        .into_iter()
        .filter(|r| matches!(r, Record::TurnEnd { .. }))
        .collect();
    assert_eq!(ends.len(), 1);
    assert!(matches!(
        &ends[0],
        Record::TurnEnd {
            stop: StopReason::Cancelled {
                reason: CancelReason::Timeout,
                ..
            },
            recovered: false,
            ..
        }
    ));
}

/// T8 re-run with a real tool (step 2.2b): the tool ignores the cancel, and the dispatcher drops it after
/// `tool_cancel_grace` (2 s), which is inside the watchdog's grace (5 s). The loop closes the turn itself.
#[tokio::test(start_paused = true)]
async fn the_watchdog_cancel_drops_a_real_tool_that_ignores_it_and_the_loop_closes_the_turn() {
    let store = memory();
    let session = open(&store, "tool").await;
    let stuck = FnTool::<()>::new(
        ToolSpec::new(
            "stuck",
            "never returns",
            serde_json::json!({"type": "object"}),
        ),
        |_: serde_json::Value, _cx| async {
            std::future::pending::<()>().await;
            Ok(ToolOutput::text("unreachable"))
        },
    );
    let (_, b) = builder(MockChatModel::new("m").reply(asks(vec![call("c1", "stuck")])));
    let agent = b.tool(stuck).build().unwrap();
    let config = SupervisorConfig::new()
        .with_turn_timeout(Some(Duration::from_secs(10)))
        .with_grace(Duration::from_secs(5));
    let sup = Supervisor::new(config);
    let handle = start(&sup, &agent, &session, "go").unwrap();
    let outcome = handle.outcome().await.unwrap();
    assert_eq!(cancelled_with(&outcome), Some(&CancelReason::Timeout));
    assert!(matches!(
        &outcome.steps[0].tools[0].result,
        ToolResult::Error {
            error: ToolError::Cancelled,
            ..
        }
    ));
    let ends: Vec<_> = records(&store, session.id())
        .await
        .into_iter()
        .filter(|r| matches!(r, Record::TurnEnd { .. }))
        .collect();
    assert_eq!(ends.len(), 1, "{ends:?}");
    assert!(matches!(
        &ends[0],
        Record::TurnEnd {
            recovered: false,
            ..
        }
    ));
    assert_eq!(sup.stats(), SupervisorStats::default());
}

#[tokio::test(start_paused = true)]
async fn the_watchdog_aborts_a_turn_that_ignores_the_cancel_and_closes_the_store_once() {
    let probe = Arc::new(Probe::new());
    let store: Arc<dyn HistoryStore> = probe.clone();
    let session = open(&store, "w").await;
    let agent = slow_agent(
        MockChatModel::new("m").reply(said("never")),
        Duration::from_secs(3600),
    );
    let config = SupervisorConfig::new()
        .with_turn_timeout(Some(Duration::from_secs(10)))
        .with_grace(Duration::from_secs(5));
    let sup = Supervisor::new(config);
    let mut handle = start(&sup, &agent, &session, "go").unwrap();
    let turn = handle.turn_id().clone();

    // past the timeout, inside the grace period: cancelled, but the hook ignores it, so the turn still runs
    tokio::time::sleep(Duration::from_secs(12)).await;
    assert_eq!(sup.stats().interactive, 1);
    assert_eq!(
        start(&sup, &agent, &session, "again").unwrap_err(),
        AdmissionError::SessionBusy,
        "the aborted-to-be turn still holds the session"
    );
    // past the grace period: aborted
    tokio::time::sleep(Duration::from_secs(4)).await;
    assert_eq!(sup.stats(), SupervisorStats::default());

    let mut last = None;
    while let Some(event) = handle.next_event().await {
        last = Some(event);
    }
    let Some(AgentEvent::Finished(finished)) = last else {
        panic!("the last event is the terminal one: {last:?}");
    };
    assert_eq!(cancelled_with(&finished), Some(&CancelReason::Watchdog));
    let outcome = handle.outcome().await.unwrap();
    assert_eq!(cancelled_with(&outcome), Some(&CancelReason::Watchdog));
    assert_eq!(outcome.turn_id, turn);

    let ends: Vec<_> = records(&store, session.id())
        .await
        .into_iter()
        .filter(|r| matches!(r, Record::TurnEnd { .. }))
        .collect();
    assert_eq!(ends.len(), 1, "written exactly once: {ends:?}");
    let Record::TurnEnd {
        turn: ended,
        stop,
        usage,
        recovered,
        ..
    } = &ends[0]
    else {
        unreachable!()
    };
    assert_eq!(ended, &turn);
    assert!(matches!(
        stop,
        StopReason::Cancelled {
            reason: CancelReason::Watchdog,
            ..
        }
    ));
    assert!(!usage.complete, "an aborted step is not counted");
    assert!(!recovered, "a watchdog end is not a recovery");
    assert!(
        !probe.overlapped.load(Ordering::SeqCst),
        "two appends were in flight at once"
    );

    // the lock is released: a new open succeeds
    drop(session);
    assert!(Session::open(store, id("w")).await.is_ok());
}

// ------------------------------------------------------------------------------------------ 4.1-A4

#[tokio::test]
async fn a_run_that_lost_admission_does_not_release_the_other_runs_lock() {
    let store = memory();
    let session = open(&store, "d110").await;
    let (_, agent) = agent_of(MockChatModel::new("m").hang());
    let sup = Supervisor::new(SupervisorConfig::new());
    let mut first = start(&sup, &agent, &session, "a").unwrap();
    until_step(&mut first).await;

    // a plain run_in loses admission: its only event is Failed(SessionBusy), and dropping it releases nothing
    let mut loser = agent.chat(&session, "b");
    assert!(matches!(
        loser.next().await,
        Some(AgentEvent::Failed(AgentError::Admission(
            AdmissionError::SessionBusy
        )))
    ));
    drop(loser);

    // the first run still holds the session, and still writes
    assert_eq!(
        start(&sup, &agent, &session, "c").unwrap_err(),
        AdmissionError::SessionBusy
    );
    assert_eq!(
        records(&store, session.id()).await.len(),
        1,
        "the first run's human record"
    );
    first.cancel(CancelReason::User);
    let outcome = first.outcome().await.unwrap();
    assert_eq!(cancelled_with(&outcome), Some(&CancelReason::User));
    let all = records(&store, session.id()).await;
    assert!(matches!(
        all.last(),
        Some(Record::TurnEnd {
            stop: StopReason::Cancelled {
                reason: CancelReason::User,
                ..
            },
            ..
        })
    ));
}

// ------------------------------------------------------------------------------------------ 4.1-A5

#[tokio::test(start_paused = true)]
async fn drain_lets_running_turns_finish_then_cancels_the_rest_at_the_deadline() {
    let fast = slow_agent(
        MockChatModel::new("a").reply(said("done")),
        Duration::from_secs(2),
    );
    let (_, stuck) = agent_of(MockChatModel::new("b").hang());
    let sup = Supervisor::new(SupervisorConfig::new());
    let (a, b) = (Session::transient(), Session::transient());
    let finishing = start(&sup, &fast, &a, "a").unwrap();
    let hanging = start(&sup, &stuck, &b, "b").unwrap();

    let report = sup.drain(Duration::from_secs(10)).await;
    assert_eq!((report.finished, report.aborted), (1, 1));
    let done = finishing.outcome().await.unwrap();
    assert!(matches!(done.stop, StopReason::Completed));
    let cut = hanging.outcome().await.unwrap();
    assert_eq!(cancelled_with(&cut), Some(&CancelReason::Shutdown));
    assert_eq!(
        start(&sup, &fast, &a, "again").unwrap_err(),
        AdmissionError::Closed
    );
}

#[tokio::test(start_paused = true)]
async fn drain_counts_every_turn_that_finished_by_itself() {
    let one = slow_agent(
        MockChatModel::new("a").reply(said("1")),
        Duration::from_secs(1),
    );
    let two = slow_agent(
        MockChatModel::new("b").reply(said("2")),
        Duration::from_secs(3),
    );
    let sup = Supervisor::new(SupervisorConfig::new());
    let (a, b) = (Session::transient(), Session::transient());
    let first = start(&sup, &one, &a, "a").unwrap();
    let second = start(&sup, &two, &b, "b").unwrap();
    let report = sup.drain(Duration::from_secs(60)).await;
    assert_eq!((report.finished, report.aborted), (2, 0));
    assert!(first.outcome().await.is_ok() && second.outcome().await.is_ok());
}

#[tokio::test]
async fn stop_all_cancels_every_turn_with_the_reason() {
    let (_, agent) = agent_of(MockChatModel::new("m").hang().hang());
    let sup = Supervisor::new(SupervisorConfig::new());
    let (a, b) = (Session::transient(), Session::transient());
    let mut first = start(&sup, &agent, &a, "a").unwrap();
    let second = start(&sup, &agent, &b, "b").unwrap();
    until_step(&mut first).await;
    sup.stop_all(CancelReason::Revoked);
    for handle in [first, second] {
        let outcome = handle.outcome().await.unwrap();
        assert_eq!(cancelled_with(&outcome), Some(&CancelReason::Revoked));
    }
    assert_eq!(sup.stats(), SupervisorStats::default());
    assert_eq!(
        start(&sup, &agent, &a, "c").unwrap_err(),
        AdmissionError::Closed
    );
}

// ------------------------------------------------------------------------------------------ 4.1-A6

#[tokio::test]
async fn a_consumer_whose_channel_fills_is_detached_and_the_turn_completes() {
    let (_, agent) = agent_of(MockChatModel::new("m").reply(said("a reply long enough to stream")));
    let sup = Supervisor::new(SupervisorConfig::new().with_event_buffer(2));
    let session = Session::transient();
    let mut handle = start(&sup, &agent, &session, "go").unwrap();
    // nobody reads: wait for the turn to end on its own
    while sup.stats().interactive > 0 {
        tokio::task::yield_now().await;
    }
    assert_eq!(sup.stats().detached, 1);
    let mut seen = 0;
    while handle.next_event().await.is_some() {
        seen += 1;
    }
    assert_eq!(seen, 2, "only the buffered events arrive");
    let outcome = handle.outcome().await.unwrap();
    assert!(matches!(outcome.stop, StopReason::Completed));
}

#[tokio::test]
async fn a_dropped_handle_does_not_cancel_the_turn() {
    let store = memory();
    let session = open(&store, "dropped").await;
    let (_, agent) = agent_of(MockChatModel::new("m").reply(said("kept")));
    let sup = Supervisor::new(SupervisorConfig::new());
    drop(start(&sup, &agent, &session, "go").unwrap());
    while sup.stats().interactive > 0 {
        tokio::task::yield_now().await;
    }
    let all = records(&store, session.id()).await;
    assert!(matches!(
        all.last(),
        Some(Record::TurnEnd {
            stop: StopReason::Completed,
            ..
        })
    ));
}

// ------------------------------------------------------------------------------------------ 4.1-A9

#[tokio::test]
async fn the_turn_handle_gives_the_id_the_events_and_the_outcome() {
    let (_, agent) = agent_of(MockChatModel::new("m").reply(said("hello")));
    let sup = Supervisor::new(SupervisorConfig::new());
    let session = Session::transient();
    let mut handle = start(&sup, &agent, &session, "hi").unwrap();
    let id = handle.turn_id().clone();
    let Some(AgentEvent::TurnStarted { turn_id, .. }) = handle.next_event().await else {
        panic!("the first event is TurnStarted");
    };
    assert_eq!(turn_id, id);
    let mut last = None;
    while let Some(event) = handle.next_event().await {
        last = Some(event);
    }
    assert!(matches!(last, Some(AgentEvent::Finished(_))));
    assert!(handle.next_event().await.is_none());
    let outcome = handle.outcome().await.unwrap();
    assert_eq!(outcome.turn_id, id);
}

#[tokio::test]
async fn outcome_drops_the_events_still_queued() {
    let (_, agent) = agent_of(MockChatModel::new("m").reply(said("hello")));
    // a buffer of one: if the handle kept its receiver, the second event would find the channel full and detach
    // the consumer; a dropped receiver is a closed channel, which is not counted
    let sup = Supervisor::new(SupervisorConfig::new().with_event_buffer(1));
    let session = Session::transient();
    let handle = start(&sup, &agent, &session, "hi").unwrap();
    let outcome = handle.outcome().await.unwrap();
    assert!(matches!(outcome.stop, StopReason::Completed));
    assert_eq!(sup.stats().detached, 0, "outcome() dropped the receiver");
}

// ------------------------------------------------------------------------------------------ 4.1 review fixes

/// A store whose append number `block_at` never returns. An append counts as in flight while its future is alive,
/// so an aborted (dropped) append is no longer in flight, and two live appends at once trip `overlapped`.
struct Blocking {
    inner: MemoryStore,
    appends: AtomicUsize,
    block_at: usize,
    in_flight: Arc<AtomicUsize>,
    overlapped: Arc<AtomicBool>,
}

struct InFlight(Arc<AtomicUsize>);

impl Drop for InFlight {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

impl HistoryStore for Blocking {
    fn load<'a>(
        &'a self,
        id: &'a SessionId,
    ) -> BoxFuture<'a, Result<(SessionState, LoadReport), StoreError>> {
        self.inner.load(id)
    }

    fn append<'a>(
        &'a self,
        id: &'a SessionId,
        record: NewRecord,
    ) -> BoxFuture<'a, Result<Record, StoreError>> {
        Box::pin(async move {
            let n = self.appends.fetch_add(1, Ordering::SeqCst);
            if self.in_flight.fetch_add(1, Ordering::SeqCst) > 0 {
                self.overlapped.store(true, Ordering::SeqCst);
            }
            let _live = InFlight(Arc::clone(&self.in_flight));
            if n == self.block_at {
                std::future::pending::<()>().await;
            }
            self.inner.append(id, record).await
        })
    }

    fn lock<'a>(&'a self, id: &'a SessionId) -> BoxFuture<'a, Result<StoreLock, StoreError>> {
        self.inner.lock(id)
    }
}

#[tokio::test(start_paused = true)]
async fn an_abort_in_the_middle_of_an_append_still_closes_the_store_once_without_overlap() {
    let in_flight = Arc::new(AtomicUsize::new(0));
    let overlapped = Arc::new(AtomicBool::new(false));
    // appends: 0 the human message, 1 the step's reply, 2 the tool result, which never returns
    let blocking = Arc::new(Blocking {
        inner: MemoryStore::new(),
        appends: AtomicUsize::new(0),
        block_at: 2,
        in_flight: Arc::clone(&in_flight),
        overlapped: Arc::clone(&overlapped),
    });
    let store: Arc<dyn HistoryStore> = blocking.clone();
    let session = open(&store, "blocked").await;
    let (_, b) = builder(
        MockChatModel::new("m")
            .reply(asks(vec![call("c1", "t")]))
            .reply(said("never")),
    );
    let agent = b.build().unwrap();
    let config = SupervisorConfig::new()
        .with_turn_timeout(Some(Duration::from_secs(10)))
        .with_grace(Duration::from_secs(5));
    let sup = Supervisor::new(config);
    let handle = start(&sup, &agent, &session, "go").unwrap();
    let outcome = handle.outcome().await.unwrap();
    assert_eq!(cancelled_with(&outcome), Some(&CancelReason::Watchdog));
    let ends: Vec<_> = records(&store, session.id())
        .await
        .into_iter()
        .filter(|r| matches!(r, Record::TurnEnd { .. }))
        .collect();
    assert_eq!(ends.len(), 1, "written exactly once: {ends:?}");
    let Record::TurnEnd {
        usage, recovered, ..
    } = &ends[0]
    else {
        unreachable!()
    };
    assert!(!recovered && !usage.complete);
    // what the supervisor counted from the events is what it wrote and reported
    assert_eq!(usage.tool_calls, 1, "{usage:?}");
    assert_eq!(outcome.usage, *usage);
    assert!(
        !overlapped.load(Ordering::SeqCst),
        "the closing append started while the aborted one was alive"
    );
    assert_eq!(in_flight.load(Ordering::SeqCst), 0);
    assert_eq!(sup.stats(), SupervisorStats::default());
}

#[tokio::test(start_paused = true)]
async fn a_background_turn_the_watchdog_aborts_gives_its_slot_to_the_next_one() {
    let slow = slow_agent(
        MockChatModel::new("m").reply(said("never")),
        Duration::from_secs(3600),
    );
    let (_, quick) = agent_of(MockChatModel::new("q").reply(said("ok")));
    let config = SupervisorConfig::new()
        .with_turn_timeout(Some(Duration::from_secs(10)))
        .with_grace(Duration::from_secs(5));
    let sup = Supervisor::new(config);
    let (a, b) = (Session::transient(), Session::transient());
    let first = start_background(&sup, &slow, &a, "a").unwrap();
    let second = start_background(&sup, &quick, &b, "b").unwrap();
    assert_eq!(sup.stats().queued, 1);
    let aborted = first.outcome().await.unwrap();
    assert_eq!(cancelled_with(&aborted), Some(&CancelReason::Watchdog));
    let ran = second.outcome().await.unwrap();
    assert!(ran.stop.is_completed());
    assert_eq!(sup.stats(), SupervisorStats::default());
}

/// On a multi-thread runtime a restart right after the outcome of a cancelled queued turn must not be refused:
/// the busy mark is released before the outcome is delivered.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_restart_right_after_a_queued_cancel_is_not_session_busy() {
    let (_, hang) = agent_of(MockChatModel::new("h").hang());
    let sup = Supervisor::new(SupervisorConfig::new());
    let holder = Session::transient();
    let mut first = start_background(&sup, &hang, &holder, "hold").unwrap();
    until_step(&mut first).await;
    for round in 0..200 {
        let queued = Session::transient();
        let waiting = start_background(&sup, &hang, &queued, "wait").unwrap();
        waiting.cancel(CancelReason::User);
        let outcome = waiting.outcome().await.unwrap();
        assert_eq!(cancelled_with(&outcome), Some(&CancelReason::User));
        let (_, quick) = agent_of(MockChatModel::new("q").reply(said("ok")));
        let again = start(&sup, &quick, &queued, "later");
        assert!(again.is_ok(), "round {round}: {:?}", again.err());
        again.unwrap().outcome().await.unwrap();
    }
    first.cancel(CancelReason::User);
    first.outcome().await.unwrap();
}

/// Cancels queued turns while their grants are in flight, on several threads. The background count never goes
/// over the cap, and every count is back to zero at the end.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cancelling_queued_turns_while_grants_are_in_flight_keeps_the_slot_counts_exact() {
    // one hanging reply for each turn that may reach the model
    let model = (0..40).fold(MockChatModel::new("h"), |model, _| model.hang());
    let (_, hang) = agent_of(model);
    let config = SupervisorConfig::new().with_background_slots(NonZeroUsize::new(2).unwrap());
    let sup = Supervisor::new(config);
    let mut handles = Vec::new();
    for _ in 0..40 {
        handles.push(start_background(&sup, &hang, &Session::transient(), "go").unwrap());
        assert!(sup.stats().background <= 2);
    }
    let mut tasks = Vec::new();
    for (n, handle) in handles.into_iter().enumerate() {
        let sup = sup.clone();
        tasks.push(tokio::spawn(async move {
            if n % 3 != 0 {
                tokio::task::yield_now().await;
            }
            handle.cancel(CancelReason::User);
            assert!(sup.stats().background <= 2);
            handle.outcome().await.unwrap()
        }));
    }
    for task in tasks {
        let outcome = task.await.unwrap();
        assert_eq!(
            cancelled_with(&outcome),
            Some(&CancelReason::User),
            "{:?}",
            outcome.stop
        );
    }
    assert_eq!(sup.stats(), SupervisorStats::default());
}

#[tokio::test]
async fn a_store_failure_ends_the_handle_with_the_error_and_frees_the_session() {
    let probe = Arc::new(Probe::new());
    let store: Arc<dyn HistoryStore> = probe.clone();
    let session = open(&store, "failing").await;
    let (_, agent) = agent_of(
        MockChatModel::new("m")
            .reply(said("lost"))
            .reply(said("kept")),
    );
    let sup = Supervisor::new(SupervisorConfig::new());
    probe.fail_appends.store(true, Ordering::SeqCst);
    let mut handle = start(&sup, &agent, &session, "hi").unwrap();
    let mut last = None;
    while let Some(event) = handle.next_event().await {
        last = Some(event);
    }
    assert!(matches!(
        last,
        Some(AgentEvent::Failed(AgentError::Store(_)))
    ));
    assert!(matches!(handle.outcome().await, Err(AgentError::Store(_))));
    assert_eq!(sup.stats(), SupervisorStats::default());

    // the failed turn did not leave the session busy, and the next one reloads (D46)
    probe.fail_appends.store(false, Ordering::SeqCst);
    let handle = start(&sup, &agent, &session, "again").unwrap();
    let outcome = handle.outcome().await.unwrap();
    assert!(matches!(outcome.stop, StopReason::Completed));
}
