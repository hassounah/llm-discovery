//! T11 base cases: a canary placed in the human text, the reasoning, a model error body and a hook's panic
//! payload never reaches the captured logs (D105, SM7, SH3), and the build-time warnings are logged.
//!
//! One test, in its own binary: `tracing` decides once per callsite whether it is enabled, so a second test
//! that logged first without a subscriber could silence the callsites.

#![allow(clippy::unwrap_used, clippy::expect_used)]
// Only the re-count part of the scenario needs the `context` feature (D89); the canary checks run without it.

mod common;

use llm_discovery_agent_core::mock::{MockChatModel, MockFailure};
use llm_discovery_agent_core::{
    Agent, AgentConfig, AgentEvent, ApprovalConfig, ApprovalDecision, ApproverFn, BoxFuture,
    ChatRequest, FnTool, Hook, HookAction, StopReason, ToolCall, ToolError, ToolOutput, ToolSpec,
    ToolTraits, TurnContext,
};

use common::capture::Capture;
use common::{asks, builder, call, drain, invariants, outcome, said};

const CANARY: &str = "CANARY-payload-5521-ZZ";

struct PanicWithCanary;

impl Hook for PanicWithCanary {
    fn before_model<'a>(
        &'a self,
        _request: &'a mut ChatRequest,
        _cx: &'a TurnContext<()>,
    ) -> BoxFuture<'a, HookAction> {
        panic!("{CANARY}");
    }
}

#[cfg(feature = "context")]
struct Grow;

#[cfg(feature = "context")]
impl Hook for Grow {
    fn before_model<'a>(
        &'a self,
        request: &'a mut ChatRequest,
        _cx: &'a TurnContext<()>,
    ) -> BoxFuture<'a, HookAction> {
        request
            .messages
            .push(llm_discovery_agent_core::Message::human(
                "word ".repeat(40_000),
            ));
        Box::pin(std::future::ready(HookAction::Continue))
    }
}

#[tokio::test(start_paused = true)]
async fn the_canary_never_reaches_the_logs_and_the_warnings_are_logged() {
    let (capture, _guard) = Capture::install();

    // the human text, the reasoning and a call's arguments
    let (_, b) = builder(
        MockChatModel::new("m")
            .reply(said(&format!("<think>thinking {CANARY}</think>visible")))
            .reply(asks(vec![call("a", "t")])),
    );
    let agent = b.build().unwrap();
    let events = drain(agent.ask(format!("question {CANARY}"))).await;
    invariants::check(&events);

    // a model error body
    let (_, b) = builder(MockChatModel::new("m").fail_with_body(400, format!("rejected {CANARY}")));
    let events = drain(b.build().unwrap().ask("go")).await;
    assert!(matches!(
        &outcome(&events).stop,
        StopReason::ModelFailed { .. }
    ));

    // a hook's panic payload
    let (_, b) = builder(MockChatModel::new("m").reply(said("x")));
    let events = drain(b.hook(PanicWithCanary).build().unwrap().ask("go")).await;
    assert!(matches!(&outcome(&events).stop, StopReason::Hook { code, .. } if code == "panic"));

    // a retried transient failure
    let (_, b) = builder(
        MockChatModel::new("m")
            .fail(MockFailure::Status(500))
            .reply(said("ok")),
    );
    drain(b.build().unwrap().ask("go")).await;

    // T11 tool cases (SH2): a canary in a call's arguments, a tool's output, a ToolError message and an
    // approval reason, with `redact_content` and the canary registered as a secret
    let approver = ApproverFn::new(|_request, _cx| async { ApprovalDecision::deny(CANARY) });
    let loud = FnTool::<()>::new(
        ToolSpec::new("loud", "d", serde_json::json!({"type": "object"})),
        |_: serde_json::Value, _cx| async { Ok(ToolOutput::text(format!("out {CANARY}"))) },
    );
    let failing = FnTool::<()>::new(
        ToolSpec::new("failing", "d", serde_json::json!({"type": "object"})),
        |_: serde_json::Value, _cx| async { Err(ToolError::failed(&format!("bad {CANARY}"))) },
    );
    let marked = FnTool::<()>::new(
        ToolSpec::new("marked", "d", serde_json::json!({"type": "object"})),
        |_: serde_json::Value, _cx| async { Ok(ToolOutput::text("ran")) },
    )
    .with_traits(ToolTraits::new().with_requires_approval(true));
    let with_canary = |id: &str, name: &str| {
        ToolCall::new(
            id,
            name,
            serde_json::json!({ "q": CANARY, CANARY: [CANARY] }),
        )
    };
    let (tool_model, b) = builder(
        MockChatModel::new("m")
            .reply(asks(vec![
                with_canary("a", "loud"),
                with_canary("b", "failing"),
                with_canary("c", "marked"),
            ]))
            .reply(said("done")),
    );
    let agent = b
        .tool(loud)
        .tool(failing)
        .tool(marked)
        .approver(approver)
        .redact(CANARY)
        .redact_content(true)
        .build()
        .unwrap();
    let events = drain(agent.ask("go")).await;
    invariants::check(&events);
    for event in &events {
        if matches!(
            event,
            AgentEvent::ToolStarted { .. }
                | AgentEvent::ToolFinished(_)
                | AgentEvent::ApprovalRequested(_)
        ) {
            assert!(
                !format!("{event:?}").contains(CANARY),
                "an event leaked the canary: {event:?}"
            );
        }
    }
    assert!(
        events
            .iter()
            .any(|e| matches!(e, AgentEvent::ApprovalRequested(_))),
        "the approval was asked"
    );
    // what the model sees on the next request: the tool results, the error text and the deny reason
    let requests = tool_model.requests();
    assert_eq!(requests.len(), 2, "one tool round, then the answer");
    // the model's own call arguments are echoed back in its history; only what the tools and the approver
    // produced is checked
    let follow_up: String = requests[1]
        .messages
        .iter()
        .filter(|m| matches!(m, llm_discovery_agent_core::Message::Tool(_)))
        .map(|m| format!("{m:?}"))
        .collect();
    assert!(
        !follow_up.contains(CANARY),
        "the follow-up request leaked the canary: {follow_up}"
    );
    assert!(follow_up.contains("out "), "the output reached the model");
    // the fixed texts of a cancelled and a timed-out call carry no content
    for error in [
        ToolError::Cancelled,
        ToolError::timeout(std::time::Duration::from_secs(1)),
    ] {
        assert!(!error.to_string().contains(CANARY));
    }

    // trust_tool_hints(false) is logged at build
    let (_, b) = builder(MockChatModel::new("m"));
    let config =
        AgentConfig::default().with_approval(ApprovalConfig::new().with_trust_tool_hints(false));
    let _ = b.config(config).build().unwrap();
    assert!(!capture.warns("hints").is_empty());

    assert!(!capture.all().is_empty(), "the capture saw the turn logs");
    for entry in capture.all() {
        assert!(!entry.text.contains(CANARY), "leaked: {entry:?}");
    }
    assert!(
        !capture.warns("hook").is_empty(),
        "the panic is logged by seam, without the payload"
    );

    // the re-count names the phase
    #[cfg(feature = "context")]
    {
        let (model, b) = builder(MockChatModel::new("m").reply(said("x")));
        let events = drain(b.hook(Grow).build().unwrap().ask("go")).await;
        assert!(matches!(
            &outcome(&events).stop,
            StopReason::ContextOverflow { .. }
        ));
        assert!(model.requests().is_empty());
        assert!(!capture.warns("after_hook").is_empty());
    }

    // a None timeout is logged by field name
    let (_, b) = builder(MockChatModel::new("m"));
    let mut config = AgentConfig::default();
    config.tool_timeout = None;
    let _ = b.config(config).build().unwrap();
    assert!(!capture.warns("tool_timeout").is_empty());

    // the too-short secret: no log, no Display, no Debug carries it
    let (_, b) = builder(MockChatModel::new("m"));
    let error = b.redact("abcdefg").build().unwrap_err();
    assert!(!format!("{error} {error:?}").contains("abcdefg"));
    for entry in capture.all() {
        assert!(!entry.text.contains("abcdefg"), "leaked: {entry:?}");
    }

    // the Debug of the agent and the builder does not carry a registered secret
    let secret = "registered-secret-8842";
    let (_, b) = builder(MockChatModel::new("m"));
    let b = b.redact(secret);
    assert!(!format!("{b:?}").contains(secret));
    let agent: Agent<()> = b.build().unwrap();
    assert!(!format!("{agent:?}").contains(secret));
}
