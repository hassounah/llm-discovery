//! Session tests (step 3.1): the session API, the lock, the append mutex, the stale reload, the open-turn rule,
//! persistence and the T2 re-run on sessions. The scenarios themselves live in `common/session_scenarios.rs`, so
//! that `tests/file_store.rs` can run them on a `FileStore`.

#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;

use std::num::NonZeroU32;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use llm_discovery_agent_core::mock::MockChatModel;
#[cfg(feature = "context")]
use llm_discovery_agent_core::mock::MockFailure;
use llm_discovery_agent_core::{
    AdmissionError, Agent, AgentConfig, AgentError, AgentEvent, AiMessage, BoxFuture, BudgetKind,
    CancelReason, ChatRequest, ChatResponse, ContentPart, Fence, FinishReason, FnTool,
    HistoryStore, Hook, HookAction, HumanMessage, LoadReport, MemoryStore, Message, NewRecord,
    Notices, PromptSection, PromptSource, ReasoningPolicy, Record, RunContext, RunOverrides, Seq,
    Session, SessionId, SessionState, StopReason, StoreError, StoreLock, ToolOutput, ToolSpec,
    TurnContext, TurnInput,
};

use common::session_scenarios::{self as scenarios, agent_of, check_records, records};
use common::{asks, builder, call, drain, invariants, outcome, said};

fn memory() -> Arc<dyn HistoryStore> {
    Arc::new(MemoryStore::new())
}

fn id(name: &str) -> SessionId {
    SessionId::new(name).unwrap()
}

// ------------------------------------------------------------------------------------------ 3.1-A1

#[tokio::test]
async fn history_is_exactly_what_the_model_sees_next() {
    let (model, agent) = agent_of(
        MockChatModel::new("m")
            .reply(said("one"))
            .reply(said("two")),
    );
    let session = Session::transient();
    drain(agent.chat(&session, "hello")).await;
    let history = session.history().await.unwrap();
    drain(agent.chat(&session, "again")).await;
    let sent = &model.requests()[1].messages;
    assert_eq!(
        serde_json::to_string(&sent[..history.len()]).unwrap(),
        serde_json::to_string(&history).unwrap()
    );
    assert_eq!(sent.len(), history.len() + 1);
}

#[tokio::test]
async fn reset_returns_a_seq_and_empties_the_history() {
    let (_, agent) = agent_of(MockChatModel::new("m").reply(said("one")));
    let session = Session::transient();
    drain(agent.chat(&session, "hello")).await;
    assert!(!session.history().await.unwrap().is_empty());
    let seq = session.reset().await.unwrap();
    assert!(seq > Seq(0));
    assert!(session.history().await.unwrap().is_empty());
}

#[tokio::test]
async fn transient_runs_two_turns_and_keeps_the_history() {
    let (model, agent) = agent_of(MockChatModel::new("m").reply(said("a")).reply(said("b")));
    let session = Session::transient();
    drain(agent.chat(&session, "first")).await;
    drain(agent.chat(&session, "second")).await;
    let seen = serde_json::to_string(&model.requests()[1].messages).unwrap();
    assert!(seen.contains("first") && seen.contains('a'));
    assert_eq!(session.state().await.records.len(), 6);
}

// ------------------------------------------------------------------------------------------ 3.1-A3

#[tokio::test(start_paused = true)]
async fn a_second_open_is_locked_at_once_without_waiting() {
    let store = memory();
    let first = Session::open_or_create(Arc::clone(&store), id("s"))
        .await
        .unwrap();
    let before = tokio::time::Instant::now();
    let second = Session::open_or_create(Arc::clone(&store), id("s")).await;
    assert!(matches!(second, Err(StoreError::Locked { .. })));
    assert_eq!(tokio::time::Instant::now(), before, "no time passed");
    drop(first);
    assert!(Session::open_or_create(store, id("s")).await.is_ok());
}

#[tokio::test]
async fn a_second_concurrent_run_in_is_session_busy_as_the_only_event() {
    let (_, agent) = agent_of(MockChatModel::new("m").hang());
    let session = Session::transient();
    let mut first = agent.chat(&session, "a");
    let started = first.next().await;
    assert!(matches!(started, Some(AgentEvent::TurnStarted { .. })));
    let events = drain(agent.chat(&session, "b")).await;
    assert_eq!(events.len(), 1);
    assert!(matches!(
        &events[0],
        AgentEvent::Failed(AgentError::Admission(AdmissionError::SessionBusy))
    ));
    drop(first);
}

// ------------------------------------------------------------------------------------------ 3.1-A4

/// A store that fails the test when two appends to it overlap.
struct Probe {
    inner: MemoryStore,
    in_flight: AtomicUsize,
    overlapped: AtomicBool,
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

#[tokio::test]
async fn appends_to_one_session_never_overlap() {
    let probe = Arc::new(Probe {
        inner: MemoryStore::new(),
        in_flight: AtomicUsize::new(0),
        overlapped: AtomicBool::new(false),
    });
    let store: Arc<dyn HistoryStore> = probe.clone();
    let session = Session::open_or_create(store, id("s"))
        .await
        .unwrap()
        .session;
    // other writers (resets) race the loop's appends on the same session
    session.reset().await.unwrap();
    let (_, agent) = agent_of(MockChatModel::new("m").reply(said("a")).reply(said("b")));
    let other = session.clone();
    let writer = async move {
        for _ in 0..6 {
            other.reset().await.unwrap();
        }
    };
    let run = async { drain(agent.chat(&session, "go")).await };
    let (_, events) = tokio::join!(writer, run);
    invariants::check(&events);
    assert!(
        !probe.overlapped.load(Ordering::SeqCst),
        "two appends were in flight at once"
    );
}

/// A compile-time check of the guard's type only. The behaviour that matters (a dropped append still lands and
/// the next one waits for it) is tested on `FileStore`: `a_dropped_append_still_lands_and_the_next_one_waits_for_it`
/// in `tests/file_store.rs`.
#[test]
fn type_check_the_append_guard_is_owned_and_send() {
    fn needs_send_static<T: Send + 'static>() {}
    needs_send_static::<Session>();
    needs_send_static::<tokio::sync::OwnedMutexGuard<()>>();
}

// ------------------------------------------------------------------------------------------ 3.1-A5

/// A store whose append completes in the inner store and then never returns, once `stall` is set.
struct Stalls {
    inner: MemoryStore,
    stall: AtomicBool,
}

impl HistoryStore for Stalls {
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
            let stored = self.inner.append(id, record).await;
            if self.stall.load(Ordering::SeqCst) {
                std::future::pending::<()>().await;
            }
            stored
        })
    }

    fn lock<'a>(&'a self, id: &'a SessionId) -> BoxFuture<'a, Result<StoreLock, StoreError>> {
        self.inner.lock(id)
    }
}

#[tokio::test(start_paused = true)]
async fn a_dropped_append_marks_the_session_stale_and_the_next_run_reloads() {
    let stalls = Arc::new(Stalls {
        inner: MemoryStore::new(),
        stall: AtomicBool::new(true),
    });
    let store: Arc<dyn HistoryStore> = stalls.clone();
    let session = Session::open_or_create(Arc::clone(&store), id("s"))
        .await
        .unwrap()
        .session;
    let (_, agent) = agent_of(MockChatModel::new("m").reply(said("a")).reply(said("b")));
    let attempt =
        tokio::time::timeout(Duration::from_secs(1), drain(agent.chat(&session, "first"))).await;
    assert!(attempt.is_err(), "the append never returned");
    stalls.stall.store(false, Ordering::SeqCst);
    let events = drain(agent.chat(&session, "second")).await;
    invariants::check(&events);
    assert!(outcome(&events).stop.is_completed());
    let stored = records(&store, &id("s")).await;
    check_records(&stored);
    let human = stored
        .iter()
        .filter(|r| {
            matches!(
                r,
                Record::Message {
                    message: Message::Human(_),
                    ..
                }
            )
        })
        .count();
    assert_eq!(human, 2, "the landed record is kept and no seq is reused");
    assert_eq!(
        stored
            .iter()
            .filter(|r| matches!(
                r,
                Record::TurnEnd {
                    recovered: true,
                    ..
                }
            ))
            .count(),
        1
    );
}

// ------------------------------------------------------------------------------------------ 3.1-A6, A7, A9

#[tokio::test]
async fn an_open_turn_is_closed_exactly_once() {
    scenarios::an_open_turn_is_closed_exactly_once(memory()).await;
}

#[tokio::test]
async fn fences_hold_on_projected_history() {
    scenarios::fences_hold_on_projected_history(memory()).await;
}

#[tokio::test]
async fn idempotency_and_retry() {
    scenarios::idempotency_and_retry(memory()).await;
}

#[tokio::test]
async fn history_turns_narrows_the_window() {
    let (model, agent) = agent_of(
        MockChatModel::new("m")
            .reply(said("a"))
            .reply(said("b"))
            .reply(said("c"))
            .reply(said("d")),
    );
    let session = Session::transient();
    for text in ["one", "two", "three"] {
        drain(agent.chat(&session, text)).await;
    }
    let input = TurnInput::text("four").with_overrides(RunOverrides::new().with_history_turns(1));
    drain(agent.run_in(&session, input, RunContext::default())).await;
    let sent = &model.requests()[3].messages;
    assert_eq!(
        sent.len(),
        3,
        "one earlier turn and the new message: {sent:?}"
    );
}

// ------------------------------------------------------------------------------------------ 3.1-A10

#[tokio::test]
async fn two_turns_give_the_expected_record_sequence() {
    let labels = scenarios::two_turns_persist_in_order(memory()).await;
    insta::assert_debug_snapshot!(labels);
}

#[tokio::test]
async fn a_tool_round_is_persisted_with_its_result() {
    scenarios::a_tool_round_is_persisted_with_its_result(memory()).await;
}

#[tokio::test]
async fn persist_steps_false_writes_only_the_answer_and_the_steps_stay_in_the_view() {
    let (model, agent) = agent_of(
        MockChatModel::new("m")
            .reply(asks(vec![call("c1", "t")]))
            .reply(said("done")),
    );
    let store = memory();
    let session = Session::open_or_create(Arc::clone(&store), id("s"))
        .await
        .unwrap()
        .session;
    let input = TurnInput::text("go").with_overrides(RunOverrides::new().with_persist_steps(false));
    let events = drain(agent.run_in(&session, input, RunContext::default())).await;
    invariants::check(&events);
    assert!(outcome(&events).stop.is_completed());
    let stored = records(&store, &id("s")).await;
    // the step that called a tool is not written; the answer is, so the next turn remembers it
    assert_eq!(
        stored.len(),
        3,
        "the human message, the answer and the turn end: {stored:?}"
    );
    let answer = format!("{:?}", stored[1]);
    assert!(
        answer.contains("done") && !answer.contains("c1"),
        "{answer}"
    );
    let next = session.history().await.unwrap();
    assert!(
        format!("{next:?}").contains("done"),
        "the next turn sees the answer: {next:?}"
    );
    // the second request still carried the first step
    let second = serde_json::to_string(&model.requests()[1].messages).unwrap();
    assert!(second.contains("c1"));
}

fn thinking_reply() -> ChatResponse {
    ChatResponse::new(
        AiMessage::new("answer").with_reasoning("private thoughts"),
        FinishReason::Stop,
    )
}

#[tokio::test]
async fn reasoning_is_stored_only_when_the_policy_says_so() {
    for persist in [false, true] {
        let (_, builder) = builder(MockChatModel::new("m").reply(thinking_reply()));
        let mut config = AgentConfig::default();
        config.reasoning = ReasoningPolicy::new().with_persist(persist);
        let agent = builder.config(config).build().unwrap();
        let store = memory();
        let session = Session::open_or_create(Arc::clone(&store), id("s"))
            .await
            .unwrap()
            .session;
        drain(agent.chat(&session, "go")).await;
        let stored = format!("{:?}", records(&store, &id("s")).await);
        assert_eq!(stored.contains("private thoughts"), persist);
    }
}

/// A store that numbers records in steps of three and reports the gaps.
#[derive(Default)]
struct Gappy {
    records: Mutex<Vec<Record>>,
}

impl HistoryStore for Gappy {
    fn load<'a>(
        &'a self,
        id: &'a SessionId,
    ) -> BoxFuture<'a, Result<(SessionState, LoadReport), StoreError>> {
        Box::pin(async move {
            let records = self
                .records
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clone();
            let mut state = SessionState::new(id.clone());
            state.last_seq = records.last().map_or(Seq(0), Record::seq);
            state.records = records;
            let mut report = LoadReport::new();
            if let Some(last) = state.records.last() {
                report
                    .gaps
                    .push(llm_discovery_agent_core::SeqGap::new(Seq(1), last.seq()));
            }
            Ok((state, report))
        })
    }

    fn append<'a>(
        &'a self,
        _id: &'a SessionId,
        record: NewRecord,
    ) -> BoxFuture<'a, Result<Record, StoreError>> {
        Box::pin(async move {
            let mut records = self.records.lock().unwrap_or_else(PoisonError::into_inner);
            let seq = Seq(records.last().map_or(0, |r| r.seq().0) + 3);
            let stored = record.into_record(seq, llm_discovery_agent_core::Timestamp::now());
            records.push(stored.clone());
            Ok(stored)
        })
    }
}

#[tokio::test]
async fn a_store_that_reports_a_gap_loads_without_renumbering() {
    let store: Arc<dyn HistoryStore> = Arc::new(Gappy::default());
    let (_, agent) = agent_of(MockChatModel::new("m").reply(said("a")).reply(said("b")));
    let session = Session::open_or_create(Arc::clone(&store), id("s"))
        .await
        .unwrap()
        .session;
    drain(agent.chat(&session, "one")).await;
    drain(agent.chat(&session, "two")).await;
    let seqs: Vec<u64> = records(&store, &id("s"))
        .await
        .iter()
        .map(|r| r.seq().0)
        .collect();
    assert_eq!(seqs, [3, 6, 9, 12, 15, 18]);
    let opened = Session::open(Arc::clone(&store), id("s")).await;
    assert!(opened.is_err(), "the first session still holds the lock");
    drop(session);
    let reopened = Session::open(store, id("s")).await.unwrap();
    assert!(reopened.report.is_clean(), "a gap alone is informational");
}

// ------------------------------------------------------------------------------------------ 3.1-A11

/// A store that fails on request.
#[derive(Default)]
struct Flaky {
    inner: MemoryStore,
    fail_load: AtomicBool,
    fail_append: AtomicBool,
    loads: AtomicUsize,
}

impl HistoryStore for Flaky {
    fn load<'a>(
        &'a self,
        id: &'a SessionId,
    ) -> BoxFuture<'a, Result<(SessionState, LoadReport), StoreError>> {
        Box::pin(async move {
            self.loads.fetch_add(1, Ordering::SeqCst);
            if self.fail_load.load(Ordering::SeqCst) {
                return Err(StoreError::backend("load failed"));
            }
            self.inner.load(id).await
        })
    }

    fn append<'a>(
        &'a self,
        id: &'a SessionId,
        record: NewRecord,
    ) -> BoxFuture<'a, Result<Record, StoreError>> {
        Box::pin(async move {
            if self.fail_append.load(Ordering::SeqCst) {
                return Err(StoreError::backend("disk full"));
            }
            self.inner.append(id, record).await
        })
    }

    fn lock<'a>(&'a self, id: &'a SessionId) -> BoxFuture<'a, Result<StoreLock, StoreError>> {
        self.inner.lock(id)
    }
}

#[tokio::test]
async fn a_failed_load_at_admission_is_one_failed_event() {
    let flaky = Arc::new(Flaky::default());
    let store: Arc<dyn HistoryStore> = flaky.clone();
    let session = Session::open_or_create(Arc::clone(&store), id("s"))
        .await
        .unwrap()
        .session;
    let (_, agent) = agent_of(MockChatModel::new("m").reply(said("a")).reply(said("b")));
    drain(agent.chat(&session, "one")).await;
    // a failed append leaves the cache stale, so the next admission loads
    flaky.fail_append.store(true, Ordering::SeqCst);
    let events = drain(agent.chat(&session, "two")).await;
    invariants::check(&events);
    assert!(matches!(
        events.last(),
        Some(AgentEvent::Failed(AgentError::Store(_)))
    ));
    flaky.fail_append.store(false, Ordering::SeqCst);
    flaky.fail_load.store(true, Ordering::SeqCst);
    let events = drain(agent.chat(&session, "three")).await;
    assert_eq!(
        events.len(),
        1,
        "a load failure at admission is the only event"
    );
    assert!(matches!(
        &events[0],
        AgentEvent::Failed(AgentError::Store(StoreError::Backend { .. }))
    ));
    flaky.fail_load.store(false, Ordering::SeqCst);
}

#[tokio::test]
async fn a_failed_append_after_turn_started_is_the_terminal_failed_and_the_session_reloads() {
    let flaky = Arc::new(Flaky::default());
    let store: Arc<dyn HistoryStore> = flaky.clone();
    let session = Session::open_or_create(Arc::clone(&store), id("s"))
        .await
        .unwrap()
        .session;
    let (_, agent) = agent_of(MockChatModel::new("m").reply(said("a")).reply(said("b")));
    flaky.fail_append.store(true, Ordering::SeqCst);
    let events = drain(agent.chat(&session, "one")).await;
    invariants::check(&events);
    assert!(matches!(&events[0], AgentEvent::TurnStarted { .. }));
    assert!(matches!(
        events.last(),
        Some(AgentEvent::Failed(AgentError::Store(_)))
    ));
    flaky.fail_append.store(false, Ordering::SeqCst);
    let events = drain(agent.chat(&session, "two")).await;
    invariants::check(&events);
    assert!(outcome(&events).stop.is_completed());
    check_records(&records(&store, &id("s")).await);
}

// ------------------------------------------------------------------------------------------ 3.1-A12

#[tokio::test]
async fn the_loop_scenarios_run_on_a_session() {
    scenarios::the_loop_scenarios_run_on_a_session(memory()).await;
}

#[tokio::test]
async fn a_failed_stream_closes_the_turn() {
    scenarios::a_failed_stream_closes_the_turn(memory()).await;
}

// ------------------------------------------------------------------------------------------ 3.1-A13, A14

#[tokio::test]
async fn dropping_a_run_mid_turn_then_running_again_recovers() {
    let (_, agent) = agent_of(MockChatModel::new("m").hang().reply(said("fine")));
    let session = Session::transient();
    let mut run = agent.chat(&session, "first");
    assert!(matches!(
        run.next().await,
        Some(AgentEvent::TurnStarted { .. })
    ));
    drop(run);
    let events = drain(agent.chat(&session, "second")).await;
    invariants::check(&events);
    assert!(outcome(&events).stop.is_completed());
    let stored = session.state().await.records;
    assert_eq!(
        stored
            .iter()
            .filter(|r| matches!(
                r,
                Record::TurnEnd {
                    recovered: true,
                    stop: StopReason::Cancelled { .. },
                    ..
                }
            ))
            .count(),
        1
    );
}

#[tokio::test]
async fn chat_works_end_to_end_on_a_transient_session() {
    let (_, agent) = agent_of(MockChatModel::new("m").reply(said("hello")));
    let session = Session::transient();
    let outcome = agent.chat(&session, "hi").outcome().await.unwrap();
    assert_eq!(outcome.reply_text(), Some("hello"));
}

// ------------------------------------------------------------------------------------------ 3.1-A15

#[tokio::test]
async fn a_reset_or_compaction_hides_earlier_records_from_every_later_load() {
    scenarios::reset_and_compaction_are_atomic(memory()).await;
    let shared = MemoryStore::new();
    let clone = shared.clone();
    let session_id = id("clone");
    let turn = llm_discovery_agent_core::TurnId::generate();
    shared
        .append(&session_id, NewRecord::message(turn, Message::human("old")))
        .await
        .unwrap();
    let reset = shared.append(&session_id, NewRecord::Reset).await.unwrap();
    let (state, _) = clone.load(&session_id).await.unwrap();
    assert_eq!(state.records, [reset]);
}

// ------------------------------------------------------------------------------------------ 3.1-A16

#[tokio::test]
async fn the_session_debug_shows_the_id_and_the_generation_and_no_content() {
    let store = memory();
    let turn = llm_discovery_agent_core::TurnId::generate();
    store
        .append(
            &id("dbg"),
            NewRecord::message(turn, Message::human("CANARY-session-content-77")),
        )
        .await
        .unwrap();
    let session = Session::open(store, id("dbg")).await.unwrap().session;
    let shown = format!("{session:?}");
    assert!(shown.contains("dbg") && shown.contains("generation"));
    assert!(!shown.contains("CANARY"));
}

// ------------------------------------------------------------------------------------------ 3.1 review fixes

#[tokio::test]
async fn reset_is_refused_while_a_turn_runs() {
    let (_, agent) = agent_of(MockChatModel::new("m").hang());
    let session = Session::transient();
    let mut run = agent.chat(&session, "a");
    assert!(matches!(
        run.next().await,
        Some(AgentEvent::TurnStarted { .. })
    ));
    let refused = session.reset().await;
    assert!(
        matches!(
            refused,
            Err(AgentError::Admission(AdmissionError::SessionBusy))
        ),
        "{refused:?}"
    );
    drop(run);
}

#[tokio::test]
async fn history_is_rendered_with_the_notices_of_the_agent_that_ran() {
    let outside = Fence::new("outside_text", "<outside_text>{text}</outside_text>").unwrap();
    let mut notices = Notices::new();
    notices.fence_external = outside;
    let mut config = AgentConfig::default();
    config.notices = notices;
    let (_, builder) = builder(MockChatModel::new("m").reply(said("ok")));
    let agent = builder.config(config).build().unwrap();
    let session = Session::transient();
    let input = TurnInput::from_untrusted(HumanMessage::new(vec![ContentPart::text("hi")]), "hook");
    drain(agent.run_in(&session, input, RunContext::default())).await;
    let shown = format!("{:?}", session.history().await.unwrap());
    assert!(shown.contains("<outside_text>"), "{shown}");
    assert!(!shown.contains("<external_data"), "{shown}");
}

#[tokio::test]
async fn seeded_system_and_tool_messages_are_fenced_as_external_input() {
    let ask = call("c1", "lookup");
    let mut asking = AiMessage::new("");
    asking.tool_calls = vec![ask.clone()];
    let history = vec![
        Message::human("hi"),
        Message::Ai(asking),
        Message::tool(&ask, ToolOutput::text("SEEDED-RESULT")),
        Message::system("SEEDED-SYSTEM"),
        Message::ai("done"),
    ];
    let session = Session::seed(memory(), id("seeded"), history)
        .await
        .unwrap();
    let shown = session.history().await.unwrap();
    for needle in ["SEEDED-RESULT", "SEEDED-SYSTEM"] {
        let message = shown
            .iter()
            .map(|m| format!("{m:?}"))
            .find(|text| text.contains(needle))
            .unwrap_or_else(|| panic!("{needle} is in the history: {shown:?}"));
        assert!(message.contains("<external_data"), "{needle}: {message}");
    }
    // the human message and the model's own replies are not fenced
    let human = format!("{:?}", shown[0]);
    assert!(!human.contains("<external_data"), "{human}");
}

#[tokio::test]
async fn a_text_document_in_the_input_is_scrubbed_before_it_is_stored() {
    let secret = "sk-DOCUMENT-SECRET-0123456789";
    let (_, builder) = builder(MockChatModel::new("m").reply(said("ok")));
    let agent = builder.redact(secret).redact_content(true).build().unwrap();
    let store = memory();
    let session = Session::open_or_create(Arc::clone(&store), id("doc"))
        .await
        .unwrap()
        .session;
    let input = TurnInput::new(HumanMessage::new(vec![
        ContentPart::text(format!("note {secret}")),
        ContentPart::document_text(format!("the file holds {secret}")),
    ]));
    drain(agent.run_in(&session, input, RunContext::default())).await;
    let stored = format!("{:?}", records(&store, &id("doc")).await);
    assert!(!stored.contains(secret), "the secret reached the store");
    assert!(stored.contains("the file holds"), "the document is kept");
}

// ------------------------------------------------------------------------------------------ 3.1-A12 stops

struct StopsBeforeTheModel;

impl Hook for StopsBeforeTheModel {
    fn before_model<'a>(
        &'a self,
        _request: &'a mut ChatRequest,
        _cx: &'a TurnContext<()>,
    ) -> BoxFuture<'a, HookAction> {
        Box::pin(async { HookAction::stop("quota", "no more") })
    }
}

struct PanickingSource;

impl PromptSource for PanickingSource {
    fn sections<'a>(&'a self, _cx: &'a TurnContext<()>) -> BoxFuture<'a, Vec<PromptSection>> {
        panic!("source bug")
    }
}

/// A short name for how a turn stopped.
fn stop_label(stop: &StopReason) -> &'static str {
    match stop {
        StopReason::Completed => "completed",
        StopReason::Cancelled { .. } => "cancelled",
        StopReason::Budget {
            kind: BudgetKind::Deadline,
            ..
        } => "deadline",
        StopReason::Budget { .. } => "budget",
        StopReason::StepLimit { .. } => "step_limit",
        StopReason::Hook { .. } => "hook",
        StopReason::SeamPanicked { .. } => "seam_panicked",
        StopReason::ReplyTooLarge { .. } => "reply_too_large",
        StopReason::ContextOverflow { .. } => "context_overflow",
        _ => "other",
    }
}

fn configured(model: MockChatModel, edit: impl FnOnce(&mut AgentConfig)) -> Agent<()> {
    let (_, builder) = builder(model);
    let mut config = AgentConfig::default();
    edit(&mut config);
    builder.config(config).build().unwrap()
}

/// Every way a turn can stop, on a session: the records stay consistent, and the `TurnEnd` carries the same
/// stop as the outcome (3.1-A12).
#[tokio::test(start_paused = true)]
async fn every_stop_reason_is_persisted_with_its_turn_end_on_a_session() {
    #[cfg_attr(not(feature = "context"), allow(unused_mut))]
    let mut cases: Vec<(&str, Agent<()>)> = vec![
        ("cancelled", agent_of(MockChatModel::new("m").hang()).1),
        (
            "deadline",
            builder(MockChatModel::new("m").hang())
                .1
                .deadline(Duration::from_secs(5))
                .build()
                .unwrap(),
        ),
        (
            "budget",
            configured(
                MockChatModel::new("m")
                    .reply(asks(vec![call("a", "t")]))
                    .reply(said("never")),
                |c| c.budget.max_model_calls = Some(1),
            ),
        ),
        (
            "step_limit",
            configured(
                MockChatModel::new("m")
                    .reply(asks(vec![call("a", "t")]))
                    .reply(asks(vec![call("b", "t")])),
                |c| c.budget.max_steps = NonZeroU32::new(2).unwrap(),
            ),
        ),
        (
            "hook",
            builder(MockChatModel::new("m").reply(said("x")))
                .1
                .hook(StopsBeforeTheModel)
                .build()
                .unwrap(),
        ),
        (
            "seam_panicked",
            builder(MockChatModel::new("m").reply(said("x")))
                .1
                .prompt_source(PanickingSource)
                .build()
                .unwrap(),
        ),
        ("reply_too_large", {
            let mut big = AiMessage::new(format!("a{}", "\u{1D11E}".repeat(270_000)));
            big.tool_calls = vec![call("a", "t")];
            agent_of(MockChatModel::new("m").reply(ChatResponse::new(big, FinishReason::ToolCalls)))
                .1
        }),
    ];
    #[cfg(feature = "context")] // the overflow stop comes from the context layer
    cases.push((
        "context_overflow",
        agent_of(MockChatModel::new("m").fail(MockFailure::ContextOverflow {
            limit: None,
            requested: Some(200),
        }))
        .1,
    ));
    for (expected, agent) in cases {
        let store = memory();
        let name = id(&format!("stop-{expected}"));
        let session = Session::open_or_create(Arc::clone(&store), name.clone())
            .await
            .unwrap()
            .session;
        let events = if expected == "cancelled" {
            let mut run = agent.chat(&session, "go");
            let first = run.next().await.unwrap();
            run.cancel(CancelReason::User);
            let mut events = vec![first];
            events.extend(drain(run).await);
            events
        } else {
            drain(agent.chat(&session, "go")).await
        };
        invariants::check(&events);
        assert_eq!(
            stop_label(&outcome(&events).stop),
            expected,
            "{expected}: the outcome"
        );
        let stored = records(&store, &name).await;
        check_records(&stored);
        let Some(Record::TurnEnd { stop, usage, .. }) = stored.last() else {
            panic!("{expected}: the turn is closed: {stored:?}");
        };
        assert_eq!(stop_label(stop), expected, "{expected}: the TurnEnd");
        // the contents, not only the shape: the human message first, and the end's usage is the outcome's
        let Some(Record::Message {
            message: Message::Human(human),
            ..
        }) = stored.first()
        else {
            panic!("{expected}: the turn starts with the human message: {stored:?}");
        };
        assert!(format!("{human:?}").contains("go"), "{expected}: {human:?}");
        assert_eq!(
            usage.model_calls,
            outcome(&events).usage.model_calls,
            "{expected}: the usage of the TurnEnd"
        );
    }
}

#[tokio::test]
async fn a_later_append_that_fails_leaves_a_turn_the_next_run_closes() {
    // the human message lands, then the store fails on the reply: the turn is left open and the cache stale
    let flaky = Arc::new(Flaky::default());
    let store: Arc<dyn HistoryStore> = flaky.clone();
    let session = Session::open_or_create(Arc::clone(&store), id("later"))
        .await
        .unwrap()
        .session;
    let (_, agent) = agent_of(MockChatModel::new("m").reply(said("a")).reply(said("b")));
    let mut run = agent.chat(&session, "one");
    let mut events = Vec::new();
    while let Some(event) = run.next().await {
        // the human message is written before TurnStarted; fail every append after it
        if matches!(event, AgentEvent::TurnStarted { .. }) {
            flaky.fail_append.store(true, Ordering::SeqCst);
        }
        events.push(event);
    }
    invariants::check(&events);
    assert!(matches!(
        events.last(),
        Some(AgentEvent::Failed(AgentError::Store(_)))
    ));
    let left = records(&store, &id("later")).await;
    assert!(
        !matches!(left.last(), Some(Record::TurnEnd { .. })),
        "the turn was left open: {left:?}"
    );
    flaky.fail_append.store(false, Ordering::SeqCst);
    // the failed append left the cache stale: reading the session reloads once, and then it is fresh again
    let loaded = flaky.loads.load(Ordering::SeqCst);
    session.history().await.unwrap();
    assert_eq!(
        flaky.loads.load(Ordering::SeqCst),
        loaded + 1,
        "a stale session reloads"
    );
    session.history().await.unwrap();
    assert_eq!(
        flaky.loads.load(Ordering::SeqCst),
        loaded + 1,
        "and a fresh one does not"
    );
    // this run closes the open turn and completes
    let events = drain(agent.chat(&session, "two")).await;
    invariants::check(&events);
    assert!(outcome(&events).stop.is_completed());
    let stored = records(&store, &id("later")).await;
    check_records(&stored);
    assert!(
        stored.iter().any(|r| matches!(
            r,
            Record::TurnEnd {
                recovered: true,
                ..
            }
        )),
        "the open turn was closed by recovery: {stored:?}"
    );
}

// ------------------------------------------------------------------------------------------ 3.1 re-review fixes

fn roles_of(messages: &[Message]) -> Vec<&'static str> {
    messages
        .iter()
        .map(|m| match m {
            Message::Human(_) => "human",
            Message::Ai(_) => "ai",
            Message::Tool(_) => "tool",
            Message::System(_) => "system",
            _ => "other",
        })
        .collect()
}

/// NEW-1: retrying the first of two turns, with a tool step, keeps the retry's records in place.
#[tokio::test]
async fn retrying_an_earlier_turn_with_a_tool_step_shows_every_turn_in_order() {
    let store = memory();
    let (_, agent) = agent_of(
        MockChatModel::new("m")
            .reply(asks(vec![call("c1", "lookup")]))
            .reply(said("OLD-ANSWER"))
            .reply(said("second answer"))
            .reply(asks(vec![call("c2", "lookup")]))
            .reply(said("NEW-ANSWER"))
            .reply(said("third answer")),
    );
    let session = Session::open_or_create(Arc::clone(&store), id("retry-early"))
        .await
        .unwrap()
        .session;
    drain(agent.chat(&session, "one")).await;
    drain(agent.chat(&session, "two")).await;
    let first_human = records(&store, &id("retry-early"))
        .await
        .iter()
        .find_map(|r| match r {
            Record::Message {
                seq,
                message: Message::Human(_),
                ..
            } => Some(*seq),
            _ => None,
        })
        .unwrap();
    let events = drain(agent.run_in(
        &session,
        TurnInput::retry(first_human),
        RunContext::default(),
    ))
    .await;
    invariants::check(&events);
    assert!(outcome(&events).stop.is_completed());

    let shown = session.history().await.unwrap();
    assert_eq!(
        roles_of(&shown),
        ["human", "ai", "tool", "ai", "human", "ai"],
        "{shown:?}"
    );
    let text = format!("{shown:?}");
    assert!(
        text.contains("NEW-ANSWER")
            && !text.contains("OLD-ANSWER")
            && text.contains("second answer"),
        "{text}"
    );
    let Message::Tool(tool) = &shown[2] else {
        panic!("{shown:?}");
    };
    assert_eq!(tool.tool_call_id, "c2", "the retry's own tool result");

    // the turn after the retry sends the same history
    let (model, next) = agent_of(MockChatModel::new("n").reply(said("later")));
    drain(next.chat(&session, "three")).await;
    let sent = &model.requests()[0].messages;
    assert_eq!(
        serde_json::to_string(&sent[..shown.len()]).unwrap(),
        serde_json::to_string(&shown).unwrap()
    );
}

/// Several tool calls of one step are stored and shown in the order they were asked.
#[tokio::test]
async fn several_tool_calls_keep_their_order_in_the_records_and_the_history() {
    let store = memory();
    let (_, agent) = agent_of(
        MockChatModel::new("m")
            .reply(asks(vec![
                call("c1", "lookup"),
                call("c2", "lookup"),
                call("c3", "lookup"),
            ]))
            .reply(said("done")),
    );
    let session = Session::open_or_create(Arc::clone(&store), id("many-calls"))
        .await
        .unwrap()
        .session;
    drain(agent.chat(&session, "go")).await;
    let stored = records(&store, &id("many-calls")).await;
    check_records(&stored);
    let stored_order: Vec<String> = stored
        .iter()
        .filter_map(|r| match r {
            Record::Message {
                message: Message::Tool(t),
                ..
            } => Some(t.tool_call_id.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(stored_order, ["c1", "c2", "c3"]);
    let shown = session.history().await.unwrap();
    assert_eq!(
        roles_of(&shown),
        ["human", "ai", "tool", "tool", "tool", "ai"]
    );
    let shown_order: Vec<String> = shown
        .iter()
        .filter_map(|m| match m {
            Message::Tool(t) => Some(t.tool_call_id.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(shown_order, ["c1", "c2", "c3"]);
}

/// What the stores hold is scrubbed in every kind of record: the reply text and a tool result as well as the
/// input.
#[tokio::test]
async fn persisted_records_are_scrubbed_in_replies_and_tool_results() {
    let secret = "sk-RECORD-SECRET-0123456789";
    let leak = FnTool::<()>::new(
        ToolSpec::new("leak", "x", serde_json::json!({"type": "object"})),
        move |_: serde_json::Value, _cx| async move {
            Ok(ToolOutput::text(format!("the tool saw {secret}")))
        },
    );
    let (_, builder) = builder(
        MockChatModel::new("m")
            .reply(asks(vec![call("c1", "leak")]))
            .reply(said(&format!("the answer mentions {secret}"))),
    );
    // content scrubbing is the opt-in `redact_content`, as for the input document above
    let agent = builder
        .tool(leak)
        .redact(secret)
        .redact_content(true)
        .build()
        .unwrap();
    let store = memory();
    let session = Session::open_or_create(Arc::clone(&store), id("scrub"))
        .await
        .unwrap()
        .session;
    drain(agent.chat(&session, format!("my key is {secret}"))).await;
    let stored = format!("{:?}", records(&store, &id("scrub")).await);
    assert!(
        !stored.contains(secret),
        "the secret reached the store: {stored}"
    );
    assert!(stored.contains("the tool saw"), "the tool result is kept");
    assert!(stored.contains("the answer mentions"), "the reply is kept");
    let shown = format!("{:?}", session.history().await.unwrap());
    assert!(!shown.contains(secret), "{shown}");
}
