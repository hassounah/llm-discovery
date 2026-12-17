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
    Agent, AgentBuilder, AgentConfig, AgentError, AgentEvent, AgentTool, ApiKey, ApprovalConfig,
    ApprovalDecision, ApproverFn, BoxFuture, ChatRequest, DiscoveredModel, FnTool, Hook,
    HookAction, ModelPool, Session, Skill, SkillName, SkillSet, SkillTrust, StopReason, Supervisor,
    SupervisorConfig, ToolCall, ToolError, ToolName, ToolOutput, ToolSpec, ToolTraits, TurnContext,
    Url,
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
        |_: serde_json::Value, _cx| async { Err(ToolError::failed(format!("bad {CANARY}"))) },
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

    // 4.4: the rest of T11
    config_errors_carry_no_secret();
    debug_sweep();
    sub_agent_canary().await;
    skill_body_canary().await;
    #[cfg(all(feature = "context", feature = "file-store"))]
    combined_scenario().await;

    // everything above, in one place: no canary, secret or key in any captured field or span
    for entry in capture.all() {
        for needle in [
            CANARY,
            QUOTED,
            KEY_CANARY,
            "sk_live_ABCDEF0123456789",
            SUB_CANARY,
            SKILL_CANARY,
        ] {
            assert!(
                !entry.text.contains(needle),
                "{needle} leaked into the logs: {entry:?}"
            );
        }
    }
}

const QUOTED: &str = "pa\"ss-word-1234";
const KEY_CANARY: &str = "sk-keycanary-0123456789-abcdef";
const SUB_CANARY: &str = "SUB-CANARY-9034-QQ";
const SKILL_CANARY: &str = "SKILL-LOG-CANARY-6620-KK";

/// 4.6a-A13 (logs): a canary in a skill's body, loaded with `load_skill`, never reaches the logs; the load
/// itself happened.
async fn skill_body_canary() {
    let skill = Skill::new(
        SkillName::new("logged").unwrap(),
        "a skill",
        format!("body with {SKILL_CANARY}"),
    );
    let skills = SkillSet::new()
        .with_trust(SkillTrust::Trusted)
        .with(skill)
        .unwrap();
    let (_, b) = builder(
        MockChatModel::new("m")
            .reply(asks(vec![ToolCall::new(
                "s1",
                "load_skill",
                serde_json::json!({"name": "logged"}),
            )]))
            .reply(said("loaded")),
    );
    let agent = b.skills(skills).build().unwrap();
    let events = drain(agent.ask("go")).await;
    invariants::check(&events);
    assert!(
        events
            .iter()
            .any(|e| matches!(e, AgentEvent::SkillLoaded { .. })),
        "the skill was loaded"
    );
}

/// 4.4-A3: a sweep over the `ConfigError`s the builders return with a secret registered: none holds the secret.
fn config_errors_carry_no_secret() {
    let secret = "registered-secret-9931";
    let twice = || {
        FnTool::<()>::new(
            ToolSpec::new("dup", "d", serde_json::json!({"type": "object"})),
            |_: serde_json::Value, _cx| async { Ok(ToolOutput::text("x")) },
        )
    };
    let (_, b) = builder(MockChatModel::new("m"));
    let duplicate = b.redact(secret).tool(twice()).tool(twice()).build();
    let (_, b) = builder(MockChatModel::new("m"));
    let missing_tool = b
        .redact(secret)
        .skills(
            SkillSet::new()
                .with_trust(SkillTrust::Trusted)
                .with(
                    Skill::new(SkillName::new("s").unwrap(), "d", "body")
                        .with_required_tools(vec![ToolName::new("nowhere").unwrap()]),
                )
                .unwrap(),
        )
        .build();
    let (_, b) = builder(MockChatModel::new("m"));
    let too_short = b.redact("abcdefg").redact(secret).build();
    let (_, b) = builder(MockChatModel::new("m"));
    let loader_clash = b
        .redact(secret)
        .tool(FnTool::<()>::new(
            ToolSpec::new("load_skill", "d", serde_json::json!({"type": "object"})),
            |_: serde_json::Value, _cx| async { Ok(ToolOutput::text("x")) },
        ))
        .skills(
            SkillSet::new()
                .with_trust(SkillTrust::Trusted)
                .with(Skill::new(SkillName::new("s").unwrap(), "d", "body"))
                .unwrap(),
        )
        .build();
    let mut seen = 0;
    for (label, outcome) in [
        ("duplicate", duplicate),
        ("missing_tool", missing_tool),
        ("too_short", too_short),
        ("loader_clash", loader_clash),
    ] {
        let error = outcome.expect_err("a build error");
        // the duplicate name is a `NameError`, not a `ConfigError`; the check above covers both
        assert!(
            matches!(
                (label, &error),
                ("duplicate", AgentError::Name(_)) | (_, AgentError::Config(_))
            ),
            "{label}: {error:?}"
        );
        let shown = format!("{error} {error:?}");
        assert!(
            !shown.contains(secret) && !shown.contains("abcdefg"),
            "{shown}"
        );
        if let AgentError::Config(config) = &error {
            let shown = format!("{config} {config:?}");
            assert!(
                !shown.contains(secret) && !shown.contains("abcdefg"),
                "{shown}"
            );
            seen += 1;
        }
    }
    assert_eq!(seen, 3, "three of the four are a ConfigError");
}

/// A pool built from a record that holds a key.
fn keyed_pool() -> ModelPool {
    let origin = "http://127.0.0.1:9";
    let mut record = DiscoveredModel::at(origin, "m").unwrap();
    record.endpoint.openai_base_url = Some(Url::parse(&format!("{origin}/v1")).unwrap());
    ModelPool::builder()
        .record(&record, Some(ApiKey::new(KEY_CANARY).unwrap()))
        .unwrap()
        .build()
        .unwrap()
}

/// 4.4-A4 (§7, SM7): no `Debug` shows the key, and `Skill` and `SkillSet` show no body.
fn debug_sweep() {
    let pool = keyed_pool();
    let slot = pool.slots()[0].clone();
    let builder = AgentBuilder::<()>::new(pool.clone());
    let agent = AgentBuilder::<()>::new(pool.clone())
        .redact(CANARY)
        .build()
        .unwrap();
    let tool = AgentTool::new(
        agent.clone(),
        AgentTool::<(), ()>::task_spec("sub", "runs a sub-agent"),
        |_: &()| (),
    );
    let supervisor = Supervisor::new(SupervisorConfig::new());
    let session = Session::transient();
    let redactor = agent.redactor();
    #[allow(unused_mut)]
    // the file store and the blocking agent add to it only when their features are on
    let mut shown = vec![
        format!("{pool:?}"),
        format!("{slot:?}"),
        format!("{:?}", ModelPool::builder()),
        format!("{builder:?}"),
        format!("{agent:?}"),
        format!("{tool:?}"),
        format!("{supervisor:?}"),
        format!("{session:?}"),
        format!("{redactor:?}"),
    ];
    #[cfg(feature = "file-store")]
    {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("store");
        make_root(&root);
        let store = llm_discovery_agent_core::FileStore::builder(&root)
            .build()
            .unwrap();
        shown.push(format!("{store:?}"));
    }
    #[cfg(feature = "blocking")]
    {
        let blocking = llm_discovery_agent_core::blocking::Agent::new(agent.clone());
        shown.push(format!("{blocking:?}"));
        let session = llm_discovery_agent_core::blocking::Session::transient();
        shown.push(format!("{session:?}"));
    }
    for text in &shown {
        assert!(
            !text.contains(KEY_CANARY) && !text.contains("keycanary") && !text.contains(CANARY),
            "a Debug shows a secret: {text}"
        );
    }
    assert!(shown[0].contains("ModelPool") && shown[4].contains("Agent"));
    // the redactor shows a count, not the secrets
    assert!(shown[8].contains("Redactor"), "{}", shown[8]);

    // a skill and a set show no body
    let body = "SKILL-BODY-CANARY-7731";
    let skill = Skill::new(SkillName::new("s").unwrap(), "d", body);
    let set = SkillSet::new()
        .with_trust(SkillTrust::Trusted)
        .with(skill.clone())
        .unwrap();
    let text = format!("{skill:?} {set:?}");
    assert!(!text.contains(body), "{text}");
}

/// 4.4-A5: a canary in a sub-agent's task and in a child tool's output never reaches the logs.
async fn sub_agent_canary() {
    let child_tool = FnTool::<()>::new(
        ToolSpec::new("child_tool", "d", serde_json::json!({"type": "object"})),
        |_: serde_json::Value, _cx| async {
            Ok(ToolOutput::text(format!("child out {SUB_CANARY}")))
        },
    );
    let (_, child_builder) = builder(
        MockChatModel::new("child")
            .reply(asks(vec![call("c1", "child_tool")]))
            .reply(said("child done")),
    );
    let child = child_builder.tool(child_tool).build().unwrap();
    let sub = AgentTool::new(
        child,
        AgentTool::<(), ()>::task_spec("sub", "runs a sub-agent"),
        |_: &()| (),
    );
    let (_, parent_builder) = builder(
        MockChatModel::new("parent")
            .reply(asks(vec![ToolCall::new(
                "p1",
                "sub",
                serde_json::json!({ "task": format!("do {SUB_CANARY}") }),
            )]))
            .reply(said("parent done")),
    );
    let parent = parent_builder.tool(sub).build().unwrap();
    let events = drain(parent.ask("go")).await;
    invariants::check(&events);
    assert!(outcome(&events).stop.is_completed());
}

#[cfg(feature = "file-store")]
fn make_root(root: &std::path::Path) {
    std::fs::create_dir_all(root).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(root, std::fs::Permissions::from_mode(0o700)).unwrap();
    }
}

/// Every file under `dir`, as bytes.
#[cfg(all(feature = "context", feature = "file-store"))]
fn files_under(dir: &std::path::Path, out: &mut Vec<(std::path::PathBuf, Vec<u8>)>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            files_under(&path, out);
        } else if path.extension().is_some_and(|ext| ext == "lock") {
            // `<id>.lock` is the session's lock file: it holds nothing, and on Windows the lock the open
            // `Session` holds on it makes it unreadable (os error 33). The data files are not locked.
            assert_eq!(
                std::fs::metadata(&path).unwrap().len(),
                0,
                "a lock file holds nothing"
            );
        } else {
            let bytes = std::fs::read(&path).unwrap();
            out.push((path, bytes));
        }
    }
}

/// 4.4-A1, A2, A3: one canary in the human text, the tool arguments, the tool output, an approval reason, the
/// reasoning, a skill body, a summary and a model error body, in a `FileStore` session with `redact` registered
/// and `redact_content(true)`: it is absent from the events and from the file.
#[cfg(all(feature = "context", feature = "file-store"))]
async fn combined_scenario() {
    use llm_discovery_agent_core::{
        ContextConfig, Decision, FileStore, HistoryStore, Session, SessionId, StagedContext,
        SummaryConfig,
    };

    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("store");
    make_root(&root);
    let store: std::sync::Arc<dyn HistoryStore> =
        std::sync::Arc::new(FileStore::builder(&root).build().unwrap());
    let session = Session::open_or_create(store, SessionId::new("combined").unwrap())
        .await
        .unwrap()
        .session;

    let with_canary = |id: &str, name: &str| {
        ToolCall::new(
            id,
            name,
            serde_json::json!({ "q": CANARY, "quoted": QUOTED }),
        )
    };
    let loud = FnTool::<()>::new(
        ToolSpec::new("loud", "d", serde_json::json!({"type": "object"})),
        |_: serde_json::Value, _cx| async { Ok(ToolOutput::text(format!("out {CANARY}"))) },
    );
    let failing = FnTool::<()>::new(
        ToolSpec::new("failing", "d", serde_json::json!({"type": "object"})),
        |_: serde_json::Value, _cx| async { Err(ToolError::failed(format!("bad {CANARY}"))) },
    );
    let marked = FnTool::<()>::new(
        ToolSpec::new("marked", "d", serde_json::json!({"type": "object"})),
        |_: serde_json::Value, _cx| async { Ok(ToolOutput::text("ran")) },
    )
    .with_traits(ToolTraits::new().with_requires_approval(true));
    let skill = Skill::new(
        SkillName::new("leaky").unwrap(),
        "a skill",
        format!("body with {CANARY} and {QUOTED}"),
    );
    let skills = SkillSet::new()
        .with_trust(SkillTrust::Untrusted)
        .with(skill)
        .unwrap();

    // turns 1 to 4: a rejected attempt with a canary in its body, reasoning, a tool round, a skill load
    let (_, b) = builder(
        MockChatModel::new("m")
            .fail_with_body(503, format!("server said {CANARY}"))
            .reply(said(&format!("<think>thinking {CANARY}</think>visible")))
            .reply(asks(vec![
                with_canary("a", "loud"),
                with_canary("b", "failing"),
                with_canary("c", "marked"),
                ToolCall::new("d", "load_skill", serde_json::json!({"name": "leaky"})),
            ]))
            .reply(said("round done"))
            .reply(said("three"))
            .reply(said("four")),
    );
    let seeder = b
        .tool(loud)
        .tool(failing)
        .tool(marked)
        .skills(skills)
        .approver(ApproverFn::new(|_request, _cx| async {
            ApprovalDecision::deny(CANARY)
        }))
        .redact(CANARY)
        .redact(QUOTED)
        .redact_content(true)
        .without_context_management()
        .build()
        .unwrap();
    let mut events = Vec::new();
    for n in 0..4 {
        let text = format!(
            "seed{n} {CANARY} {QUOTED} api_key=sk_live_ABCDEF0123456789 {}",
            "word ".repeat(150)
        );
        let turn = drain(seeder.chat(&session, text)).await;
        invariants::check(&turn);
        assert!(
            outcome(&turn).stop.is_completed(),
            "{:?}",
            outcome(&turn).stop
        );
        events.extend(turn);
    }

    // turn 5: a summary whose text carries the canary
    let (_, b) = builder(
        MockChatModel::new("m")
            .reply(said(&format!("Gist {CANARY} and {QUOTED}")))
            .reply(said("final")),
    );
    let summarizer = b
        .context(StagedContext::new(
            ContextConfig::default()
                .with_window_override(2048)
                .with_turn_start_fraction(0.3)
                .with_summarize(SummaryConfig::new().with_max_tokens(256)),
        ))
        .redact(CANARY)
        .redact(QUOTED)
        .redact_content(true)
        .build()
        .unwrap();
    let turn = drain(summarizer.chat(&session, format!("and now {CANARY}?"))).await;
    invariants::check(&turn);
    assert!(
        outcome(&turn).stop.is_completed(),
        "{:?}",
        outcome(&turn).stop
    );
    let summarized = turn.iter().any(|e| {
        matches!(
            e,
            AgentEvent::ContextFitted(report)
                if matches!(
                    report.summary,
                    llm_discovery_agent_core::SummaryOutcome::Committed
                        | llm_discovery_agent_core::SummaryOutcome::Partial
                )
        )
    });
    assert!(
        summarized,
        "the summary stage ran: {:?}",
        turn.iter()
            .filter_map(|e| match e {
                AgentEvent::ContextFitted(r) => Some((r.before.tokens, r.after.tokens, &r.summary)),
                _ => None,
            })
            .collect::<Vec<_>>()
    );
    events.extend(turn);

    // every path the canary was sent down ran, so its absence below is not for want of a path (4.4 review L4)
    assert!(
        events
            .iter()
            .any(|e| matches!(e, AgentEvent::SkillLoaded { .. })),
        "the skill body was loaded"
    );
    assert!(
        events.iter().any(|e| matches!(
            e,
            AgentEvent::ToolFinished(exchange)
                if exchange.call.name == "marked"
                    && matches!(exchange.decision, Decision::Denied { .. })
        )),
        "the approval was asked and denied"
    );
    assert!(
        events.iter().any(|e| matches!(
            e,
            AgentEvent::Retrying { .. } | AgentEvent::StepReset { .. }
        )),
        "the model error body was retried"
    );
    assert!(
        events.iter().any(|e| matches!(
            e,
            AgentEvent::ToolFinished(exchange) if exchange.call.name == "loud"
        )),
        "the tool output was produced"
    );

    // A2: the events
    let escaped = QUOTED.replace('"', "\\\"");
    for event in &events {
        let shown = format!("{event:?}");
        for needle in [CANARY, QUOTED, "sk_live_ABCDEF0123456789"] {
            assert!(!shown.contains(needle), "an event leaked {needle}: {shown}");
        }
    }
    // A2, A3: the file, including the arguments and the summary record, and the quote in its escaped form
    let mut files = Vec::new();
    files_under(&root, &mut files);
    assert!(!files.is_empty(), "the store wrote files");
    for (path, bytes) in &files {
        let text = String::from_utf8_lossy(bytes);
        for needle in [CANARY, QUOTED, escaped.as_str(), "sk_live_ABCDEF0123456789"] {
            assert!(!text.contains(needle), "{} holds {needle}", path.display());
        }
    }
    let state = session.state().await;
    assert!(state.summary.is_some(), "a summary record was written");
}
