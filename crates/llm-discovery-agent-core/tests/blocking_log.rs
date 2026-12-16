//! 4.3 review: the blocking API's warnings. A load that is not clean through `blocking::Opened::into_session`
//! logs once, and a `history()` that cannot run logs a content-free fallback warning (D99, D103, D105).
//!
//! One test, in its own binary, with a global subscriber: the fallback is logged on a private worker thread,
//! which a thread-local capture would not see, and `tracing` decides once per callsite whether it is enabled.

#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;

use std::sync::Arc;

use llm_discovery_agent_core::blocking::{Agent, Session};
use llm_discovery_agent_core::mock::MockChatModel;
use llm_discovery_agent_core::{
    BoxFuture, FnTool, HistoryStore, LoadReport, MemoryStore, NewRecord, Record, SessionId,
    SessionState, StoreError, ToolOutput, ToolSpec,
};

use common::capture::Capture;
use common::{asks, call, said};

/// A store whose load always reports a torn tail.
struct Damaged(MemoryStore);

impl HistoryStore for Damaged {
    fn load<'a>(
        &'a self,
        id: &'a SessionId,
    ) -> BoxFuture<'a, Result<(SessionState, LoadReport), StoreError>> {
        Box::pin(async move {
            let (state, mut report) = self.0.load(id).await?;
            report.torn_tail = true;
            Ok((state, report))
        })
    }

    fn append<'a>(
        &'a self,
        id: &'a SessionId,
        record: NewRecord,
    ) -> BoxFuture<'a, Result<Record, StoreError>> {
        self.0.append(id, record)
    }
}

#[test]
fn a_dirty_load_warns_once_and_a_history_that_cannot_run_warns_without_content() {
    let capture = Capture::default();
    tracing::subscriber::set_global_default(capture.clone()).unwrap();

    // a load that is not clean, through the blocking `into_session`
    let store: Arc<dyn HistoryStore> = Arc::new(Damaged(MemoryStore::new()));
    let opened = Session::open_or_create(store, SessionId::new("dirty").unwrap()).unwrap();
    assert!(opened.report.torn_tail && !opened.report.is_clean());
    assert!(capture.warns("store load was not clean").is_empty());
    let _session = opened.into_session();
    assert_eq!(capture.warns("store load was not clean").len(), 1);

    // a `history()` asked from inside the private runtime is refused, and says so once
    let model = MockChatModel::new("m")
        .reply(asks(vec![call("c1", "nested")]))
        .reply(said("done"));
    let (_, builder) = common::builder(model);
    let tool = FnTool::<()>::new(
        ToolSpec::new("nested", "x", serde_json::json!({"type": "object"})),
        |_: serde_json::Value, _cx| async move {
            let history = Session::transient().history();
            assert!(history.is_empty());
            Ok(ToolOutput::text("CANARY-nested-5521"))
        },
    );
    let agent = Agent::new(builder.tool(tool).build().unwrap());
    assert!(agent.ask("go").outcome().unwrap().stop.is_completed());
    let warns = capture.warns("a blocking session call could not run");
    assert_eq!(warns.len(), 1, "{warns:?}");
    assert!(warns[0].text.contains("history"));
    assert!(!capture.contains("CANARY"), "no content in the logs");
}
