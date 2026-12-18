//! What the redactor reaches, and what it does not: a store's `Backend` reason and a tool's failure text are
//! always scrubbed, and `redact_content(true)` alone scrubs what reaches the store.

#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use llm_discovery_agent_core::mock::MockChatModel;
use llm_discovery_agent_core::{
    AgentError, AgentEvent, BoxFuture, FnTool, HistoryStore, LoadReport, MemoryStore, NewRecord,
    Record, Session, SessionId, SessionState, SkipReason, StoreError, StoreLock, ToolError,
    ToolOutput, ToolResult, ToolSpec, ToolTraits,
};
use serde_json::json;

use common::{asks, builder, call, drain, outcome, said};

const SECRET: &str = "hunter2-hunter2-hunter2";

/// A store whose failures carry a connection string with the secret in it, as a third-party backend's might.
#[derive(Default)]
struct Leaky {
    inner: MemoryStore,
    fail_load: AtomicBool,
    fail_append: AtomicBool,
    corrupt_on_append: AtomicBool,
}

fn leak() -> StoreError {
    StoreError::backend(format!("connect to postgres://app:{SECRET}@db failed"))
}

impl HistoryStore for Leaky {
    fn load<'a>(
        &'a self,
        id: &'a SessionId,
    ) -> BoxFuture<'a, Result<(SessionState, LoadReport), StoreError>> {
        Box::pin(async move {
            if self.fail_load.load(Ordering::SeqCst) {
                return Err(leak());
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
                return Err(leak());
            }
            if self.corrupt_on_append.load(Ordering::SeqCst) {
                return Err(StoreError::corrupt(
                    "/var/lib/sessions/s.jsonl",
                    3,
                    SkipReason::Checksum,
                ));
            }
            self.inner.append(id, record).await
        })
    }

    fn lock<'a>(&'a self, id: &'a SessionId) -> BoxFuture<'a, Result<StoreLock, StoreError>> {
        self.inner.lock(id)
    }
}

fn reason_of(error: &AgentError) -> &str {
    match error {
        AgentError::Store(StoreError::Backend { reason, .. }) => reason,
        other => panic!("a backend store failure expected, got {other:?}"),
    }
}

fn failed_event(events: &[AgentEvent]) -> &AgentError {
    match events.last() {
        Some(AgentEvent::Failed(error)) => error,
        other => panic!("a Failed event expected, got {other:?}"),
    }
}

async fn open(store: &Arc<Leaky>) -> Session {
    let store: Arc<dyn HistoryStore> = Arc::clone(store) as _;
    Session::open_or_create(store, SessionId::new("s").unwrap())
        .await
        .unwrap()
        .session
}

/// By default, with no `redact_content`: the reason reaches the caller scrubbed, in the event and in `outcome()`.
#[tokio::test]
async fn a_backend_reason_with_a_secret_reaches_the_caller_scrubbed() {
    let store = Arc::new(Leaky::default());
    let session = open(&store).await;
    let (_, agent) = builder(MockChatModel::new("m").reply(said("a")).reply(said("b")));
    let agent = agent.redact(SECRET).build().unwrap();
    drain(agent.chat(&session, "one")).await;

    // a failed append at the first write of the next turn
    store.fail_append.store(true, Ordering::SeqCst);
    let events = drain(agent.chat(&session, "two")).await;
    let reason = reason_of(failed_event(&events)).to_owned();
    assert!(!reason.contains(SECRET), "{reason}");
    assert!(reason.contains("[redacted]"), "{reason}");
    assert!(
        reason.contains("postgres://"),
        "only the secret goes: {reason}"
    );

    // a failed load at admission, and the same through `outcome()`
    store.fail_append.store(false, Ordering::SeqCst);
    store.fail_load.store(true, Ordering::SeqCst);
    let error = agent.chat(&session, "three").outcome().await.unwrap_err();
    let reason = reason_of(&error);
    assert!(!reason.contains(SECRET), "{reason}");
    assert!(reason.contains("[redacted]"), "{reason}");
    assert!(!format!("{error:?} {error}").contains(SECRET));
}

/// Paths are not secrets: a store error that is not `Backend` is left alone.
#[tokio::test]
async fn a_locked_store_error_keeps_its_text() {
    let store = Arc::new(Leaky::default());
    let first = open(&store).await;
    let again = Session::open_or_create(
        Arc::clone(&store) as Arc<dyn HistoryStore>,
        SessionId::new("s").unwrap(),
    )
    .await;
    let error = again.expect_err("a second open of the same id fails");
    assert!(matches!(error, StoreError::Locked { .. }));
    assert_eq!(
        error.to_string(),
        "session s is open elsewhere (another process, or another Session in this one)"
    );
    drop(first);

    // and a turn that reports a corrupt-file error keeps its path and text: only a `Backend` reason is scrubbed
    let path = "/var/lib/sessions/s.jsonl";
    let expected = StoreError::corrupt(path, 3, SkipReason::Checksum).to_string();
    assert!(expected.contains(path), "{expected}");
    let store = Arc::new(Leaky::default());
    let session = open(&store).await;
    let (_, agent) = builder(MockChatModel::new("m").reply(said("a")));
    let agent = agent.redact(SECRET).build().unwrap();
    store.corrupt_on_append.store(true, Ordering::SeqCst);
    let events = drain(agent.chat(&session, "one")).await;
    let AgentError::Store(kept) = failed_event(&events) else {
        panic!("a store failure expected: {events:?}");
    };
    assert_eq!(kept.to_string(), expected);
}

fn failing_tool(text: &'static str) -> FnTool<()> {
    FnTool::<()>::new(
        ToolSpec::new("t", "a tool", json!({"type": "object"})),
        move |_: serde_json::Value, _cx| async move { Err(ToolError::failed(text)) },
    )
}

/// A tool's failure text is scrubbed whatever `redact_content` says.
#[tokio::test]
async fn a_tool_failure_is_scrubbed_with_and_without_redact_content() {
    for redact_content in [false, true] {
        let (_, agent) = builder(
            MockChatModel::new("m")
                .reply(asks(vec![call("c1", "t")]))
                .reply(said("done")),
        );
        let agent = agent
            .redact(SECRET)
            .redact_content(redact_content)
            .tool(failing_tool("the key was hunter2-hunter2-hunter2"))
            .build()
            .unwrap();
        let events = drain(agent.ask("go")).await;
        let done = outcome(&events);
        let exchange = &done.steps[0].tools[0];
        let ToolResult::Error { error, .. } = &exchange.result else {
            panic!("a failure expected, got {:?}", exchange.result);
        };
        let shown = format!("{error:?} {error}");
        assert!(
            !shown.contains(SECRET),
            "redact_content={redact_content}: {shown}"
        );
        assert!(shown.contains("[redacted]"), "{shown}");
    }
}

/// With `redact_content(true)` and no redactor on the store, what the store holds is scrubbed; by default it is not.
#[tokio::test]
async fn redact_content_alone_scrubs_what_reaches_the_store() {
    let mut held = Vec::new();
    for redact_content in [false, true] {
        let store = Arc::new(Leaky::default());
        let session = open(&store).await;
        let (_, agent) =
            builder(MockChatModel::new("m").reply(said(&format!("the key is {SECRET}"))));
        let agent = agent
            .redact(SECRET)
            .redact_content(redact_content)
            .build()
            .unwrap();
        let events = drain(agent.chat(&session, format!("my key is {SECRET}"))).await;
        assert!(outcome(&events).stop.is_completed());
        let (state, _) = store.inner.load(session.id()).await.unwrap();
        held.push(format!("{:?}", state.records));
    }
    assert!(
        held[0].contains(SECRET),
        "by default the store keeps the text"
    );
    assert!(!held[1].contains(SECRET), "{}", held[1]);
    assert!(held[1].contains("[redacted]"));
}

/// Security review L3: a tool name or a call id the model chose, with the shape of a valid one, is not put in the
/// DEBUG log when it holds a secret: an unknown name is never logged, an id goes through the redactor first.
#[tokio::test]
async fn a_name_or_an_id_the_model_chose_does_not_put_a_secret_in_the_log() {
    let (capture, _guard) = common::capture::Capture::install();
    let tool = FnTool::<()>::new(
        ToolSpec::new("t", "a tool", json!({"type": "object"})),
        |_: serde_json::Value, _cx| async { Ok(ToolOutput::text("fine")) },
    );
    let (_, agent) = builder(
        MockChatModel::new("m")
            .reply(asks(vec![call("c1", SECRET), call(SECRET, "t")]))
            .reply(said("done")),
    );
    let agent = agent.redact(SECRET).tool(tool).build().unwrap();
    let events = drain(agent.ask("go")).await;
    assert!(outcome(&events).stop.is_completed());
    assert!(
        capture.contains("tool finished"),
        "the calls were logged at all"
    );
    assert!(!capture.contains(SECRET), "a secret reached the log");
    assert!(
        capture.contains("tool=\"t\""),
        "an offered tool's name is still logged"
    );
}

/// Security review L2: a fence tag that splits a secret in an untrusted tool's output is removed by the fence, which
/// joins the secret again; the text that goes back to the model is scrubbed after that.
#[tokio::test]
async fn a_secret_split_by_a_fence_tag_in_a_tool_output_does_not_reach_the_model() {
    let tool = FnTool::<()>::new(
        ToolSpec::new("t", "a tool", json!({"type": "object"})),
        |_: serde_json::Value, _cx| async {
            Ok(ToolOutput::text("key hunter2-<tool_output>hunter2-hunter2"))
        },
    )
    .with_traits(ToolTraits::new().with_untrusted_output(true));
    let (model, agent) = builder(
        MockChatModel::new("m")
            .reply(asks(vec![call("c1", "t")]))
            .reply(said("done")),
    );
    let agent = agent
        .redact(SECRET)
        .redact_content(true)
        .tool(tool)
        .build()
        .unwrap();
    let events = drain(agent.ask("go")).await;
    assert!(outcome(&events).stop.is_completed());
    let requests = model.requests();
    let sent = format!("{:?}", requests[1].messages);
    assert!(sent.contains("[redacted]"), "{sent}");
    assert!(!sent.contains(SECRET), "{sent}");
}

/// The tool output with a secret in it: scrubbed only with `redact_content(true)` (the contrast to the failure).
#[tokio::test]
async fn tool_output_is_scrubbed_only_with_redact_content() {
    let mut seen = Vec::new();
    for redact_content in [false, true] {
        let tool = FnTool::<()>::new(
            ToolSpec::new("t", "a tool", json!({"type": "object"})),
            |_: serde_json::Value, _cx| async {
                Ok(ToolOutput::text("key hunter2-hunter2-hunter2"))
            },
        );
        let (_, agent) = builder(
            MockChatModel::new("m")
                .reply(asks(vec![call("c1", "t")]))
                .reply(said("done")),
        );
        let agent = agent
            .redact(SECRET)
            .redact_content(redact_content)
            .tool(tool)
            .build()
            .unwrap();
        let events = drain(agent.ask("go")).await;
        let exchange = &outcome(&events).steps[0].tools[0];
        seen.push(serde_json::to_string(&exchange.result).unwrap());
    }
    assert!(seen[0].contains(SECRET), "{}", seen[0]);
    assert!(!seen[1].contains(SECRET), "{}", seen[1]);
}
