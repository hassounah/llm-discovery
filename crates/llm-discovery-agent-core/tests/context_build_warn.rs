//! 3.3b-A4 (D88): `build()` logs a `warn` once per slot whose window would be assumed, and nothing for a slot
//! with a window.
//!
//! One test, in its own binary: `tracing` decides once per callsite whether it is enabled, so a second test
//! that logged first without a subscriber could silence the callsite.

#![cfg(feature = "context")]
#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;

use std::sync::Arc;

use llm_discovery_agent_core::mock::MockChatModel;
use llm_discovery_agent_core::{AgentBuilder, ChatModel, ModelPool, SlotOptions};

use common::capture::Capture;

#[test]
fn build_warns_once_per_assumed_slot() {
    let (capture, _guard) = Capture::install();
    let model = |id: &str| -> Arc<dyn ChatModel> { Arc::new(MockChatModel::new(id)) };
    let pool = ModelPool::builder()
        .model(model("guessed-a"), None)
        .model(model("guessed-b"), None)
        .model_with(
            model("known"),
            None,
            SlotOptions::default().with_window(8192),
        )
        .build()
        .unwrap();
    AgentBuilder::<()>::new(pool).build().unwrap();
    let warns = capture.warns("window assumed");
    assert_eq!(warns.len(), 2, "{warns:?}");
    assert!(warns.iter().any(|w| w.text.contains("guessed-a")));
    assert!(warns.iter().any(|w| w.text.contains("guessed-b")));
    assert!(warns.iter().all(|w| !w.text.contains("known")));
}
