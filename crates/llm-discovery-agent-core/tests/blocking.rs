//! Blocking API integration tests (T10, step 4.3).
//!
//! The tests share one process and the private runtime, and two of them read `alive_runs()`, so each one holds
//! `serial()` for its whole body.

#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use llm_discovery_agent_core::blocking::{self, Agent, RunIter};
use llm_discovery_agent_core::mock::MockChatModel;
use llm_discovery_agent_core::{
    AdmissionError, AgentConfig, AgentError, AgentEvent, ApprovalDecision, ApproverFn, BoxFuture,
    Budget, BudgetKind, CancelReason, Checkpoint, Decision, DenyReason, FnTool, HistoryStore, Hook,
    HookAction, MemoryStore, Message, RunContext, SessionId, StopReason, StoreError,
    StoreErrorKind, ToolOutput, ToolSpec, ToolTraits, TurnContext, TurnInput,
};

use common::{asks, call, said};

static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(PoisonError::into_inner)
}

fn agent_of(model: MockChatModel) -> Agent {
    let (_, builder) = common::builder(model);
    Agent::new(builder.build().unwrap())
}

fn session_id(text: &str) -> SessionId {
    SessionId::new(text).unwrap()
}

fn collect(run: RunIter) -> Vec<AgentEvent> {
    run.collect()
}

/// An async run of the same script, on a throwaway runtime.
fn async_events(
    model: MockChatModel,
    start: impl FnOnce(&llm_discovery_agent_core::Agent) -> llm_discovery_agent_core::AgentRun,
) -> Vec<AgentEvent> {
    let (_, builder) = common::builder(model);
    let agent = builder.build().unwrap();
    let runtime = tokio::runtime::Runtime::new().unwrap();
    runtime.block_on(common::drain(start(&agent)))
}

fn same_outcome(a: &[AgentEvent], b: &[AgentEvent]) {
    assert_eq!(common::labels(a), common::labels(b));
    let (a, b) = (common::outcome(a), common::outcome(b));
    assert_eq!(a.stop, b.stop);
    assert_eq!(a.reply, b.reply);
    assert_eq!(a.usage, b.usage);
    assert_eq!(a.steps.len(), b.steps.len());
}

fn script() -> MockChatModel {
    MockChatModel::new("m").reply(said("hello there"))
}

// ------------------------------------------------------------------------------------------ 4.3-A1

#[test]
fn every_entry_point_gives_the_async_events_and_outcome() {
    let _g = serial();

    let blocking = collect(agent_of(script()).ask("hi"));
    let plain = async_events(script(), |a| a.ask("hi"));
    same_outcome(&blocking, &plain);

    let history = vec![Message::human("earlier"), Message::ai("reply")];
    let blocking = collect(agent_of(script()).run(
        history.clone(),
        TurnInput::text("again"),
        RunContext::default(),
    ));
    let plain = async_events(script(), |a| {
        a.run(
            history.clone(),
            TurnInput::text("again"),
            RunContext::default(),
        )
    });
    same_outcome(&blocking, &plain);

    let session = blocking::Session::transient();
    let blocking =
        collect(agent_of(script()).run_in(&session, TurnInput::text("in"), RunContext::default()));
    let plain = async_events(script(), |a| {
        a.run_in(
            &llm_discovery_agent_core::Session::transient(),
            TurnInput::text("in"),
            RunContext::default(),
        )
    });
    same_outcome(&blocking, &plain);

    let session = blocking::Session::transient();
    let blocking = collect(agent_of(script()).chat(&session, "chat"));
    let plain = async_events(script(), |a| {
        a.chat(&llm_discovery_agent_core::Session::transient(), "chat")
    });
    same_outcome(&blocking, &plain);
    assert_eq!(session.history().len(), 2, "the turn was persisted");
}

// ------------------------------------------------------------------------------------------ 4.3-A2

#[test]
fn the_iterator_yields_events_and_knows_its_turn() {
    let _g = serial();
    let mut run = agent_of(script()).ask("hi");
    let turn = run.turn_id().clone();
    let first = run.next().unwrap();
    assert!(matches!(&first, AgentEvent::TurnStarted { turn_id, .. } if *turn_id == turn));
    let rest: Vec<AgentEvent> = run.collect();
    assert!(matches!(rest.last(), Some(AgentEvent::Finished(_))));
    assert!(format!("{:?}", agent_of(script()).ask("x")).contains("RunIter"));
}

#[test]
fn cancel_ends_with_cancelled_user() {
    let _g = serial();
    let mut run = agent_of(MockChatModel::new("m").hang()).ask("hi");
    assert!(matches!(run.next(), Some(AgentEvent::TurnStarted { .. })));
    run.cancel(CancelReason::User);
    let outcome = run.outcome().unwrap();
    assert!(matches!(
        outcome.stop,
        StopReason::Cancelled {
            reason: CancelReason::User,
            ..
        }
    ));
}

#[test]
fn a_stop_handle_cancels_from_another_thread() {
    let _g = serial();
    let run = agent_of(MockChatModel::new("m").hang()).ask("hi");
    let handle = run.stop_handle();
    let stopper = thread::spawn(move || {
        thread::sleep(Duration::from_millis(100));
        handle.cancel(CancelReason::User);
    });
    let outcome = run.outcome().unwrap();
    stopper.join().unwrap();
    assert!(matches!(outcome.stop, StopReason::Cancelled { .. }));
}

#[test]
fn outcome_drains_and_outcome_with_calls_back_for_every_event() {
    let _g = serial();
    let outcome = agent_of(script()).ask("hi").outcome().unwrap();
    assert_eq!(outcome.reply_text(), Some("hello there"));

    let mut seen = 0;
    let outcome = agent_of(script())
        .ask("hi")
        .outcome_with(|_| seen += 1)
        .unwrap();
    assert!(outcome.stop.is_completed());
    let all = collect(agent_of(script()).ask("hi"));
    assert_eq!(seen, all.len());
}

#[test]
fn a_failed_event_is_the_err_of_outcome() {
    let _g = serial();
    let agent = agent_of(MockChatModel::new("m").hang());
    let session = blocking::Session::transient();
    let mut first = agent.chat(&session, "a");
    assert!(matches!(first.next(), Some(AgentEvent::TurnStarted { .. })));
    let err = agent.chat(&session, "b").outcome().unwrap_err();
    assert!(matches!(
        err,
        AgentError::Admission(AdmissionError::SessionBusy)
    ));
    drop(first);
}

// ------------------------------------------------------------------------------------------ 4.3-A3

#[test]
fn session_open_create_seed_transient_history_and_reset() {
    let _g = serial();
    let store: Arc<dyn HistoryStore> = Arc::new(MemoryStore::new());

    // a missing session is an error for open, and created by open_or_create
    let missing = blocking::Session::open(Arc::clone(&store), session_id("a")).unwrap_err();
    assert_eq!(missing.kind(), StoreErrorKind::Io);
    let blocking::Opened {
        session, report, ..
    } = blocking::Session::open_or_create(Arc::clone(&store), session_id("a")).unwrap();
    assert!(report.is_clean());
    assert_eq!(session.id().as_str(), "a");
    assert!(session.history().is_empty());
    drop(session);

    // seed imports a history into a new session
    let seeded = blocking::Session::seed(
        Arc::clone(&store),
        session_id("b"),
        vec![Message::human("q"), Message::ai("a")],
    )
    .unwrap();
    assert_eq!(seeded.history().len(), 2);
    assert!(!seeded.state().records.is_empty());
    let reset_at = seeded.reset().unwrap();
    assert!(reset_at.0 > 0);
    assert!(seeded.history().is_empty());
    drop(seeded);

    // an existing session opens, and into_session keeps it
    let opened = blocking::Session::open(Arc::clone(&store), session_id("b")).unwrap();
    let session = opened.into_session();
    assert_eq!(session.id().as_str(), "b");

    // transient, as_async and From are interchangeable
    let transient = blocking::Session::transient();
    assert!(transient.history().is_empty());
    let async_session = transient.as_async().clone();
    assert_eq!(async_session.id(), transient.id());
    let again = blocking::Session::from(async_session);
    assert_eq!(again.id(), transient.id());
    assert!(format!("{again:?}").contains("Session"));
}

#[test]
fn a_second_open_of_the_same_id_is_locked_at_once() {
    let _g = serial();
    let store: Arc<dyn HistoryStore> = Arc::new(MemoryStore::new());
    let first = blocking::Session::open_or_create(Arc::clone(&store), session_id("s")).unwrap();
    let started = Instant::now();
    let second = blocking::Session::open_or_create(Arc::clone(&store), session_id("s"));
    assert!(matches!(second, Err(StoreError::Locked { .. })));
    assert!(started.elapsed() < Duration::from_secs(5));
    drop(first);
    assert!(blocking::Session::open_or_create(store, session_id("s")).is_ok());
}

#[test]
fn a_second_run_in_on_a_busy_session_is_session_busy() {
    let _g = serial();
    let agent = agent_of(MockChatModel::new("m").hang());
    let session = blocking::Session::transient();
    let mut first = agent.chat(&session, "a");
    assert!(matches!(first.next(), Some(AgentEvent::TurnStarted { .. })));
    let events = collect(agent.chat(&session, "b"));
    assert_eq!(events.len(), 1);
    assert!(matches!(
        &events[0],
        AgentEvent::Failed(AgentError::Admission(AdmissionError::SessionBusy))
    ));
    drop(first);
}

// ------------------------------------------------------------------------------------------ 4.3-A4

#[test]
fn it_works_from_a_plain_thread_a_spawn_blocking_thread_and_an_async_worker() {
    let _g = serial();

    // 1. a plain thread
    let plain = thread::spawn(|| agent_of(script()).ask("1").outcome().unwrap());
    assert!(plain.join().unwrap().stop.is_completed());

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();

    // 2. inside spawn_blocking
    let outcome = runtime
        .block_on(async {
            tokio::task::spawn_blocking(|| agent_of(script()).ask("2").outcome().unwrap()).await
        })
        .unwrap();
    assert!(outcome.stop.is_completed());

    // 3. directly on an async worker
    let outcome = runtime.block_on(async {
        tokio::spawn(async { agent_of(script()).ask("3").outcome().unwrap() })
            .await
            .unwrap()
    });
    assert!(outcome.stop.is_completed());

    // a session call on an async worker too
    let len = runtime.block_on(async {
        tokio::spawn(async { blocking::Session::transient().history().len() })
            .await
            .unwrap()
    });
    assert_eq!(len, 0);
}

// ------------------------------------------------------------------------------------------ 4.3-A5

fn wait_for_zero_alive() -> bool {
    let until = Instant::now() + Duration::from_secs(5);
    while Instant::now() < until {
        if blocking::alive_runs() == 0 {
            return true;
        }
        thread::sleep(Duration::from_millis(10));
    }
    false
}

#[test]
fn dropping_the_iterator_while_the_model_hangs_ends_the_run() {
    let _g = serial();
    assert!(wait_for_zero_alive());
    let mut run = agent_of(MockChatModel::new("m").hang()).ask("hi");
    assert!(matches!(run.next(), Some(AgentEvent::TurnStarted { .. })));
    assert_eq!(blocking::alive_runs(), 1);
    drop(run);
    assert!(wait_for_zero_alive(), "the forwarder is still alive");

    // dropping an iterator that was never read ends the run too
    let run = agent_of(MockChatModel::new("m").hang()).ask("hi");
    drop(run);
    assert!(wait_for_zero_alive());

    // a finished run leaves nothing behind
    let _ = agent_of(script()).ask("hi").outcome().unwrap();
    assert!(wait_for_zero_alive());
}

// ------------------------------------------------------------------------------------------ 4.3-A6

/// Records the name of the thread that runs it and how many hooks run at once.
struct Probe {
    names: Mutex<Vec<String>>,
    now: AtomicUsize,
    most: AtomicUsize,
}

struct Observe(Arc<Probe>);

impl Hook for Observe {
    fn checkpoint<'a>(
        &'a self,
        at: Checkpoint,
        _cx: &'a TurnContext<()>,
    ) -> BoxFuture<'a, HookAction> {
        if at == Checkpoint::BeforeStep {
            let name = thread::current().name().unwrap_or("").to_owned();
            self.0
                .names
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(name);
            let now = self.0.now.fetch_add(1, Ordering::SeqCst) + 1;
            self.0.most.fetch_max(now, Ordering::SeqCst);
            // a blocking sleep holds the worker, so the overlap shows how many workers there are
            thread::sleep(Duration::from_millis(250));
            self.0.now.fetch_sub(1, Ordering::SeqCst);
        }
        Box::pin(std::future::ready(HookAction::Continue))
    }
}

#[test]
fn the_runtime_has_two_named_workers_and_time() {
    let _g = serial();
    let probe = Arc::new(Probe {
        names: Mutex::new(Vec::new()),
        now: AtomicUsize::new(0),
        most: AtomicUsize::new(0),
    });
    let runs: Vec<RunIter> = (0..4)
        .map(|_| {
            let (_, builder) = common::builder(script());
            let agent = Agent::new(builder.hook(Observe(Arc::clone(&probe))).build().unwrap());
            agent.ask("hi")
        })
        .collect();
    for run in runs {
        assert!(run.outcome().unwrap().stop.is_completed());
    }
    {
        let names = probe.names.lock().unwrap_or_else(PoisonError::into_inner);
        assert_eq!(names.len(), 4);
        assert!(
            names.iter().all(|n| n == "llm-discovery-agent-blocking"),
            "{names:?}"
        );
    }
    assert_eq!(probe.most.load(Ordering::SeqCst), 2, "exactly two workers");

    // time is enabled: a deadline budget fires
    let config = AgentConfig::default()
        .with_budget(Budget::default().with_deadline(Duration::from_millis(150)));
    let (_, builder) = common::builder(MockChatModel::new("m").hang());
    let agent = Agent::new(builder.config(config).build().unwrap());
    let outcome = agent.ask("hi").outcome().unwrap();
    assert!(matches!(
        outcome.stop,
        StopReason::Budget {
            kind: BudgetKind::Deadline,
            ..
        }
    ));
}

// ------------------------------------------------------------------------------------------ 4.3-A7

#[test]
fn a_sync_approver_and_a_sync_tool_answer_through_the_blocking_agent() {
    let _g = serial();
    let asked = Arc::new(AtomicUsize::new(0));
    let ran = Arc::new(AtomicUsize::new(0));
    let seen = Arc::clone(&asked);
    let did = Arc::clone(&ran);
    let tool = FnTool::<()>::blocking(
        ToolSpec::new(
            "danger",
            "does a thing",
            serde_json::json!({"type": "object"}),
        ),
        move |_: serde_json::Value, _app: &()| {
            did.fetch_add(1, Ordering::SeqCst);
            Ok(ToolOutput::text("done"))
        },
    )
    .with_traits(ToolTraits::new().with_requires_approval(true));
    let model = MockChatModel::new("m")
        .reply(asks(vec![call("c1", "danger")]))
        .reply(said("all done"));
    let (_, builder) = common::builder(model);
    let agent = Agent::new(
        builder
            .tool(tool)
            .approver(ApproverFn::<()>::blocking(move |request, _app| {
                seen.fetch_add(1, Ordering::SeqCst);
                assert_eq!(request.call.name, "danger");
                ApprovalDecision::Approve
            }))
            .build()
            .unwrap(),
    );
    let outcome = agent.ask("go").outcome().unwrap();
    assert_eq!(outcome.reply_text(), Some("all done"));
    assert_eq!(asked.load(Ordering::SeqCst), 1);
    assert_eq!(ran.load(Ordering::SeqCst), 1);
}

// ------------------------------------------------------------------------------------------ 4.3-A8

static_assertions::assert_not_impl_any!(RunIter: futures_core::Stream);
static_assertions::assert_impl_all!(RunIter: Send, Iterator);
static_assertions::assert_impl_all!(Agent: Send, Sync, Clone);
static_assertions::assert_impl_all!(blocking::Session: Send, Sync, Clone);

#[test]
fn the_blocking_surface_names_compile() {
    let _: Option<blocking::Agent> = None;
    let _: Option<blocking::RunIter> = None;
    let _: Option<blocking::Session> = None;
    let _: Option<blocking::Opened> = None;
}

/// A sync tool that needs approval and counts its runs.
fn danger(ran: &Arc<AtomicUsize>) -> FnTool<()> {
    let ran = Arc::clone(ran);
    FnTool::<()>::blocking(
        ToolSpec::new("danger", "x", serde_json::json!({"type": "object"})),
        move |_: serde_json::Value, _app: &()| {
            ran.fetch_add(1, Ordering::SeqCst);
            Ok(ToolOutput::text("done"))
        },
    )
    .with_traits(ToolTraits::new().with_requires_approval(true))
}

/// A turn that asks for `danger` once and then answers, with `approver` deciding.
fn danger_turn(approver: ApproverFn<()>, ran: &Arc<AtomicUsize>) -> Vec<AgentEvent> {
    let model = MockChatModel::new("m")
        .reply(asks(vec![call("c1", "danger")]))
        .reply(said("finished"));
    let (_, builder) = common::builder(model);
    let agent = Agent::new(
        builder
            .tool(danger(ran))
            .approver(approver)
            .build()
            .unwrap(),
    );
    collect(agent.ask("go"))
}

fn decision_of(events: &[AgentEvent]) -> Decision {
    events
        .iter()
        .find_map(|event| match event {
            AgentEvent::ToolFinished(exchange) => Some(exchange.decision.clone()),
            _ => None,
        })
        .expect("the tool call finished")
}

#[test]
fn a_call_that_needs_approval_runs_when_the_blocking_approver_approves_it() {
    let _g = serial();
    let ran = Arc::new(AtomicUsize::new(0));
    let events = danger_turn(
        ApproverFn::<()>::blocking(|request, _app| {
            assert_eq!(request.call.name, "danger");
            ApprovalDecision::Approve
        }),
        &ran,
    );
    assert_eq!(decision_of(&events), Decision::Approved);
    assert_eq!(ran.load(Ordering::SeqCst), 1);
    assert!(common::outcome(&events).stop.is_completed());
}

#[test]
fn a_call_the_blocking_approver_denies_never_runs() {
    let _g = serial();
    let ran = Arc::new(AtomicUsize::new(0));
    let events = danger_turn(
        ApproverFn::<()>::blocking(|_request, _app| ApprovalDecision::deny("not today")),
        &ran,
    );
    assert!(matches!(decision_of(&events), Decision::Denied { .. }));
    assert_eq!(ran.load(Ordering::SeqCst), 0, "the tool must not run");
    assert!(common::outcome(&events).stop.is_completed());
}

#[test]
fn a_blocking_approver_that_panics_fails_closed() {
    let _g = serial();
    let ran = Arc::new(AtomicUsize::new(0));
    let events = danger_turn(
        ApproverFn::<()>::blocking(|_request, _app| panic!("approver bug")),
        &ran,
    );
    assert_eq!(
        decision_of(&events),
        Decision::denied(DenyReason::ApproverFailed)
    );
    assert_eq!(ran.load(Ordering::SeqCst), 0, "a panic must not approve");
    assert!(common::outcome(&events).stop.is_completed());
}

// ------------------------------------------------------------------------------------------ 4.3 review fixes

#[test]
fn outcome_with_calls_back_with_the_failed_event_and_returns_it() {
    let _g = serial();
    let agent = agent_of(MockChatModel::new("m").hang());
    let session = blocking::Session::transient();
    let mut first = agent.chat(&session, "a");
    assert!(matches!(first.next(), Some(AgentEvent::TurnStarted { .. })));
    let mut seen = Vec::new();
    let result = agent
        .chat(&session, "b")
        .outcome_with(|event| seen.push(common::label(event)));
    assert!(matches!(
        result,
        Err(AgentError::Admission(AdmissionError::SessionBusy))
    ));
    assert_eq!(seen, ["failed"], "f saw the Failed event");
    drop(first);
}

#[test]
fn opening_a_session_that_is_open_elsewhere_is_locked() {
    let _g = serial();
    let store: Arc<dyn HistoryStore> = Arc::new(MemoryStore::new());
    // `open` needs a session that exists, so it has a record
    let held = blocking::Session::seed(
        Arc::clone(&store),
        session_id("l"),
        vec![Message::human("q")],
    )
    .unwrap();
    let second = blocking::Session::open(Arc::clone(&store), session_id("l"));
    assert!(
        matches!(second, Err(StoreError::Locked { .. })),
        "{second:?}"
    );
    drop(held);
    assert!(blocking::Session::open(store, session_id("l")).is_ok());
}

/// M1: when `drop` returns the session is free, so a `chat` right after it is never `SessionBusy`.
#[test]
fn a_chat_right_after_dropping_a_run_is_not_session_busy() {
    let _g = serial();
    let rounds = 200;
    let model = (0..=rounds).fold(MockChatModel::new("m"), |model, _| model.hang());
    let agent = agent_of(model);
    let session = blocking::Session::transient();
    let mut run = agent.chat(&session, "first");
    assert!(matches!(run.next(), Some(AgentEvent::TurnStarted { .. })));
    for round in 0..rounds {
        drop(run);
        run = agent.chat(&session, "again");
        match run.next() {
            Some(AgentEvent::TurnStarted { .. }) => {}
            other => panic!("round {round}: the session was still busy: {other:?}"),
        }
    }
    drop(run);
}

const REFUSED_TEXT: &str = "blocking call from inside the agent runtime";

/// M2: an async tool of a blocking agent runs on a private worker. Calls into the blocking API from there are
/// refused at once, where two of them used to be able to hang both workers.
#[test]
fn a_tool_future_that_calls_the_blocking_api_fails_fast_instead_of_hanging() {
    let _g = serial();
    let seen = Arc::new(Mutex::new(Vec::<String>::new()));
    let record = Arc::clone(&seen);
    let tool = FnTool::<()>::new(
        ToolSpec::new("nested", "x", serde_json::json!({"type": "object"})),
        move |_: serde_json::Value, _cx| {
            let record = Arc::clone(&record);
            async move {
                let store: Arc<dyn HistoryStore> = Arc::new(MemoryStore::new());
                let opened = blocking::Session::open_or_create(store, session_id("inner"));
                let run = agent_of(script()).ask("x").outcome();
                let history = blocking::Session::transient().history();
                let mut record = record.lock().unwrap_or_else(PoisonError::into_inner);
                record.push(format!("open: {:?}", opened.as_ref().err()));
                record.push(format!("run: {:?}", run.as_ref().err()));
                record.push(format!("history: {}", history.len()));
                Ok(ToolOutput::text("ok"))
            }
        },
    );
    let model = MockChatModel::new("m")
        .reply(asks(vec![call("c1", "nested"), call("c2", "nested")]))
        .reply(said("finished"));
    let (_, builder) = common::builder(model);
    let agent = Agent::new(builder.tool(tool).build().unwrap());

    let (tx, rx) = std::sync::mpsc::channel();
    thread::spawn(move || {
        let _ = tx.send(agent.ask("go").outcome());
    });
    let outcome = rx
        .recv_timeout(Duration::from_secs(20))
        .expect("the nested blocking calls must not hang the runtime")
        .unwrap();
    assert!(outcome.stop.is_completed());

    let seen = seen.lock().unwrap_or_else(PoisonError::into_inner);
    assert_eq!(seen.len(), 6, "both calls ran: {seen:?}");
    for line in seen.iter().filter(|l| !l.starts_with("history")) {
        assert!(line.contains(REFUSED_TEXT), "{line}");
    }
    assert!(seen.iter().any(|l| l == "history: 0"));
}

/// NEW-3: a reset refused while a turn runs has a fixed, matchable message.
#[test]
fn a_reset_while_a_turn_runs_gives_the_documented_busy_message() {
    let _g = serial();
    let agent = agent_of(MockChatModel::new("m").hang());
    let session = blocking::Session::transient();
    let mut run = agent.chat(&session, "a");
    assert!(matches!(run.next(), Some(AgentEvent::TurnStarted { .. })));
    let refused = session.reset().unwrap_err();
    assert_eq!(refused.kind(), StoreErrorKind::Backend);
    assert_eq!(refused.to_string(), blocking::RESET_BUSY);
    drop(run);
    assert!(
        session.reset().is_ok(),
        "free again once the run is dropped"
    );
}

/// A sync closure runs on a `spawn_blocking` thread, not a worker, so it may use the blocking API.
#[test]
fn a_sync_tool_may_call_the_blocking_api() {
    let _g = serial();
    let opened_ok = Arc::new(AtomicUsize::new(0));
    let flag = Arc::clone(&opened_ok);
    let tool = FnTool::<()>::blocking(
        ToolSpec::new("nested", "x", serde_json::json!({"type": "object"})),
        move |_: serde_json::Value, _app: &()| {
            let store: Arc<dyn HistoryStore> = Arc::new(MemoryStore::new());
            if blocking::Session::open_or_create(store, session_id("inner")).is_ok() {
                flag.fetch_add(1, Ordering::SeqCst);
            }
            Ok(ToolOutput::text("ok"))
        },
    );
    let model = MockChatModel::new("m")
        .reply(asks(vec![call("c1", "nested")]))
        .reply(said("finished"));
    let (_, builder) = common::builder(model);
    let agent = Agent::new(builder.tool(tool).build().unwrap());
    assert!(agent.ask("go").outcome().unwrap().stop.is_completed());
    assert_eq!(opened_ok.load(Ordering::SeqCst), 1);
}
