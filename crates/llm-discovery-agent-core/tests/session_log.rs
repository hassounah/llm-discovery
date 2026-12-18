//! 3.1-A2: `Opened::into_session` logs exactly one warning for a report that is not clean, and none for a clean
//! one; the warning carries counts and flags, never record content (D103, D105).
//!
//! One test, in its own binary: `tracing` decides once per callsite whether it is enabled, so a second test
//! that logged first without a subscriber could silence the callsites.

#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;

use std::sync::Arc;

use llm_discovery_agent_core::{
    HistoryStore, LoadReport, MemoryStore, Message, NewRecord, Opened, Session, SessionId, TurnId,
};

use common::capture::Capture;

#[tokio::test]
async fn into_session_warns_once_for_a_dirty_report_and_never_for_a_clean_one() {
    let (capture, _guard) = Capture::install();
    let store: Arc<dyn HistoryStore> = Arc::new(MemoryStore::new());
    let id = SessionId::new("log").unwrap();

    let clean = Session::open_or_create(Arc::clone(&store), id.clone())
        .await
        .unwrap();
    assert!(clean.report.is_clean());
    let session = clean.into_session();
    assert!(capture.warns("store load was not clean").is_empty());
    drop(session);

    // an open turn makes the next load report `closed_open_turn`, which is ordinary and is not logged
    store
        .append(
            &id,
            NewRecord::message(
                TurnId::generate(),
                Message::human("CANARY-session-log-4410"),
            ),
        )
        .await
        .unwrap();
    let dirty = Session::open(Arc::clone(&store), id.clone()).await.unwrap();
    assert!(dirty.report.closed_open_turn);
    let _session = dirty.into_session();
    assert!(
        capture.warns("store load was not clean").is_empty(),
        "an open last turn alone is not damage"
    );
    assert!(!capture.contains("CANARY"), "no record content in the logs");

    // damage is logged once
    let mut report = LoadReport::new();
    assert!(report.is_clean());
    report.torn_tail = true;
    assert!(!report.is_clean());
    let _ = Opened::new(Session::transient(), report).into_session();
    assert_eq!(capture.warns("store load was not clean").len(), 1);
}
