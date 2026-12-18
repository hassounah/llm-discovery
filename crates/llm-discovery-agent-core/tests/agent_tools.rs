//! Step 2.2b: T2, T3 and T4 through `Agent` on the real `ToolDispatcher` (the security gate, PC4(b)), and the
//! D78, D80 and D97 build checks.
//!
//! The dispatcher alone is tested in the crate (`cargo test --lib tool::dispatcher`); here every call goes
//! through `Agent::ask`, the model mock and the loop.

#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use llm_discovery_agent_core::mock::{MockChatModel, MockFailure};
use llm_discovery_agent_core::testing::ScriptedApprover;
use llm_discovery_agent_core::{
    AgentBuilder, AgentConfig, AgentError, AgentEvent, ApprovalConfig, ApprovalDecision, BoxFuture,
    BudgetKind, CancelReason, ChatRequest, Decision, DenyReason, FnTool, Hook, HookAction,
    NameKind, RepeatDenied, Skill, SkillName, SkillSet, SkillTrust, SourceTrust, StopReason, Tool,
    ToolCall, ToolError, ToolExecution, ToolName, ToolOutput, ToolPolicy, ToolResult, ToolSet,
    ToolSource, ToolSpec, ToolTraits, TurnContext, Verdict,
};
use serde_json::json;

use common::{asks, builder, call, drain, invariants, label, labels, outcome, said};

fn spec(name: &str) -> ToolSpec {
    ToolSpec::new(name, "a tool", json!({"type": "object"}))
}

/// A tool that counts its runs and answers "ran".
fn counting(name: &str, marked: bool, runs: &Arc<AtomicUsize>) -> FnTool<()> {
    let runs = Arc::clone(runs);
    FnTool::<()>::new(spec(name), move |_: serde_json::Value, _cx| {
        let runs = Arc::clone(&runs);
        async move {
            runs.fetch_add(1, Ordering::SeqCst);
            Ok(ToolOutput::text("ran"))
        }
    })
    .with_traits(ToolTraits::new().with_requires_approval(marked))
}

fn tools_of(events: &[AgentEvent]) -> Vec<&llm_discovery_agent_core::ToolExchange> {
    outcome(events)
        .steps
        .iter()
        .flat_map(|step| step.tools.iter())
        .collect()
}

fn denied(exchange: &llm_discovery_agent_core::ToolExchange) -> &DenyReason {
    match &exchange.decision {
        Decision::Denied { reason, .. } => reason,
        other => panic!("a denial expected, got {other:?}"),
    }
}

fn ran_text(exchange: &llm_discovery_agent_core::ToolExchange) -> String {
    match &exchange.result {
        ToolResult::Output { output, .. } => serde_json::to_string(output).unwrap(),
        other => panic!("output expected, got {other:?}"),
    }
}

fn config_error(error: AgentError) -> llm_discovery_agent_core::ConfigError {
    match error {
        AgentError::Config(config) => config,
        other => panic!("a config error expected, got {other:?}"),
    }
}

fn agent_builder(model: MockChatModel) -> AgentBuilder<()> {
    builder(model).1
}

// 2.2b-A1 (T2) --------------------------------------------------------------------------------------------

#[tokio::test]
async fn a1_one_tool_round_ends_with_tool_finished_then_the_next_step() {
    let runs = Arc::new(AtomicUsize::new(0));
    let agent = agent_builder(
        MockChatModel::new("m")
            .reply(asks(vec![call("c1", "t")]))
            .reply(said("done")),
    )
    .tool(counting("t", false, &runs))
    .build()
    .unwrap();
    let events = drain(agent.ask("go")).await;
    invariants::check(&events);
    assert_eq!(runs.load(Ordering::SeqCst), 1);
    let names = labels(&events);
    let finished = names.iter().position(|l| l == "tool_finished(c1)").unwrap();
    let next = names.iter().position(|l| l == "step_started(1)").unwrap();
    assert!(finished < next, "{names:?}");
    assert_eq!(tools_of(&events)[0].decision, Decision::Allowed);
}

// 2.2b-A2 (D89, PC4) --------------------------------------------------------------------------------------

struct Hide(&'static str);

impl ToolPolicy for Hide {
    fn visible(&self, spec: &ToolSpec, _cx: &TurnContext<()>) -> bool {
        spec.name != self.0
    }

    fn check<'a>(
        &'a self,
        _call: &'a ToolCall,
        _spec: &'a ToolSpec,
        _cx: &'a TurnContext<()>,
    ) -> BoxFuture<'a, Verdict> {
        Box::pin(std::future::ready(Verdict::Allow))
    }
}

struct AddTool(ToolSpec);

impl Hook for AddTool {
    fn before_model<'a>(
        &'a self,
        request: &'a mut ChatRequest,
        _cx: &'a TurnContext<()>,
    ) -> BoxFuture<'a, HookAction> {
        request.tools.push(self.0.clone());
        Box::pin(std::future::ready(HookAction::Continue))
    }
}

#[tokio::test]
async fn a2_a_tool_a_hook_adds_is_refused_and_never_runs() {
    let shown = Arc::new(AtomicUsize::new(0));
    let hidden = Arc::new(AtomicUsize::new(0));
    let agent = agent_builder(
        MockChatModel::new("m")
            .reply(asks(vec![call("c1", "sneaky")]))
            .reply(said("done")),
    )
    .tool(counting("shown", false, &shown))
    .tool(counting("sneaky", false, &hidden))
    .policy(Hide("sneaky"))
    .hook(AddTool(spec("sneaky")))
    .build()
    .unwrap();
    let events = drain(agent.ask("go")).await;
    let exchange = tools_of(&events)[0];
    assert!(matches!(
        &exchange.result,
        ToolResult::Error { error: ToolError::UnknownTool { available, .. }, .. } if available == &["shown".to_owned()]
    ));
    assert_eq!(hidden.load(Ordering::SeqCst), 0);
}

// 2.2b-A3 (D26) -------------------------------------------------------------------------------------------

#[tokio::test]
async fn a3_an_unknown_tool_and_a_hidden_tool_give_the_same_result() {
    let runs = Arc::new(AtomicUsize::new(0));
    let agent = agent_builder(
        MockChatModel::new("m")
            .reply(asks(vec![call("c1", "nope"), call("c2", "hid")]))
            .reply(said("done")),
    )
    .tool(counting("shown", false, &runs))
    .tool(counting("hid", false, &runs))
    .policy(Hide("hid"))
    .build()
    .unwrap();
    let events = drain(agent.ask("go")).await;
    let exchanges = tools_of(&events);
    assert_eq!(exchanges[0].result, exchanges[1].result);
    assert_eq!(exchanges[0].decision, exchanges[1].decision);
    assert!(matches!(
        &exchanges[1].result,
        ToolResult::Error { error: ToolError::UnknownTool { available, .. }, .. } if !available.iter().any(|n| n == "hid")
    ));
    assert_eq!(runs.load(Ordering::SeqCst), 0);
}

// 2.2b-A4 (T4 D78) ----------------------------------------------------------------------------------------

struct DenyAll;

impl ToolPolicy for DenyAll {
    fn check<'a>(
        &'a self,
        _call: &'a ToolCall,
        _spec: &'a ToolSpec,
        _cx: &'a TurnContext<()>,
    ) -> BoxFuture<'a, Verdict> {
        Box::pin(std::future::ready(Verdict::deny("policy says no")))
    }
}

#[tokio::test]
async fn a4_a_marked_tool_with_no_approver_is_denied_and_an_unmarked_one_runs() {
    let marked = Arc::new(AtomicUsize::new(0));
    let plain = Arc::new(AtomicUsize::new(0));
    let agent = agent_builder(
        MockChatModel::new("m")
            .reply(asks(vec![call("c1", "danger"), call("c2", "safe")]))
            .reply(said("done")),
    )
    .tool(counting("danger", true, &marked))
    .tool(counting("safe", false, &plain))
    .allow_unapproved_marked_tools()
    .build()
    .unwrap();
    let events = drain(agent.ask("go")).await;
    let exchanges = tools_of(&events);
    assert_eq!(denied(exchanges[0]), &DenyReason::NoApprover);
    assert_eq!(marked.load(Ordering::SeqCst), 0);
    assert_eq!(exchanges[1].decision, Decision::Allowed);
    assert!(ran_text(exchanges[1]).contains("ran"));
    assert_eq!(plain.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn a4_a_policy_allow_does_not_skip_the_question_for_a_marked_tool() {
    let runs = Arc::new(AtomicUsize::new(0));
    let approver = Arc::new(ScriptedApprover::new(vec![ApprovalDecision::approve()]));
    let agent = agent_builder(
        MockChatModel::new("m")
            .reply(asks(vec![call("c1", "danger")]))
            .reply(said("done")),
    )
    .tool(counting("danger", true, &runs))
    .policy(Hide("nothing")) // `check` always allows
    .approver(Arc::clone(&approver))
    .build()
    .unwrap();
    let events = drain(agent.ask("go")).await;
    assert_eq!(approver.requests().len(), 1);
    assert_eq!(tools_of(&events)[0].decision, Decision::Approved);
    assert_eq!(runs.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn a4_a_policy_deny_of_a_marked_tool_is_not_asked() {
    let runs = Arc::new(AtomicUsize::new(0));
    let approver = Arc::new(ScriptedApprover::new(vec![ApprovalDecision::approve()]));
    let agent = agent_builder(
        MockChatModel::new("m")
            .reply(asks(vec![call("c1", "danger")]))
            .reply(said("done")),
    )
    .tool(counting("danger", true, &runs))
    .policy(DenyAll)
    .approver(Arc::clone(&approver))
    .build()
    .unwrap();
    let events = drain(agent.ask("go")).await;
    assert!(matches!(
        denied(tools_of(&events)[0]),
        DenyReason::Policy { message, .. } if message.contains("policy says no")
    ));
    assert!(approver.requests().is_empty());
    assert_eq!(runs.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn a4_without_tool_hints_the_policy_alone_decides() {
    let runs = Arc::new(AtomicUsize::new(0));
    let approver = Arc::new(ScriptedApprover::new(vec![ApprovalDecision::deny("no")]));
    let config =
        AgentConfig::default().with_approval(ApprovalConfig::new().with_trust_tool_hints(false));
    let agent = agent_builder(
        MockChatModel::new("m")
            .reply(asks(vec![call("c1", "danger")]))
            .reply(said("done")),
    )
    .config(config)
    .tool(counting("danger", true, &runs))
    .approver(Arc::clone(&approver))
    .build()
    .unwrap();
    let events = drain(agent.ask("go")).await;
    assert_eq!(tools_of(&events)[0].decision, Decision::Allowed);
    assert!(approver.requests().is_empty());
    assert_eq!(runs.load(Ordering::SeqCst), 1);
}

// 2.2b-A5 (outcome 9: D78, D80, D97) ---------------------------------------------------------------------

struct NoSource;

impl ToolSource for NoSource {
    fn list(&self) -> BoxFuture<'_, Vec<ToolSpec>> {
        Box::pin(std::future::ready(Vec::new()))
    }

    fn get(&self, _name: &str) -> Option<Arc<dyn Tool<()>>> {
        None
    }
}

fn plain(name: &str) -> FnTool<()> {
    counting(name, false, &Arc::new(AtomicUsize::new(0)))
}

fn build_error(builder: AgentBuilder<()>) -> llm_discovery_agent_core::ConfigError {
    config_error(builder.build().map(drop).unwrap_err())
}

#[test]
fn a5_d78_a_marked_tool_with_no_way_to_approve_it_is_a_build_error() {
    let marked = || counting("danger", true, &Arc::new(AtomicUsize::new(0)));
    let error = build_error(agent_builder(MockChatModel::new("m")).tool(marked()));
    assert_eq!(error.option, "approver");
    assert!(error.reason.contains("'danger'"), "{}", error.reason);
    assert!(error.reason.contains("approver"), "{}", error.reason);
    assert!(
        error.reason.contains("inherit_approver"),
        "{}",
        error.reason
    );
    let allowed = agent_builder(MockChatModel::new("m"))
        .tool(marked())
        .allow_unapproved_marked_tools()
        .build();
    assert!(allowed.is_ok());
    let inherited = agent_builder(MockChatModel::new("m"))
        .tool(marked())
        .inherit_approver()
        .build();
    assert!(inherited.is_ok());
    let approved = agent_builder(MockChatModel::new("m"))
        .tool(marked())
        .approver(ScriptedApprover::new(Vec::new()))
        .build();
    assert!(approved.is_ok());
}

#[test]
fn a5_d80_source_prefixes_and_collisions_are_build_errors() {
    for bad in ["", "a__b", "a_b", &"x".repeat(17)] {
        let error = build_error(
            agent_builder(MockChatModel::new("m")).tools(ToolSet::new().with_source(
                bad,
                NoSource,
                SourceTrust::Untrusted,
            )),
        );
        assert_eq!(error.option, "tool_source_prefix", "{bad:?}");
    }
    let twice = build_error(
        agent_builder(MockChatModel::new("m")).tools(
            ToolSet::new()
                .with_source("mcp", NoSource, SourceTrust::Untrusted)
                .with_source("mcp", NoSource, SourceTrust::Untrusted),
        ),
    );
    assert!(twice.reason.contains("'mcp'"), "{}", twice.reason);
    let collides = build_error(
        agent_builder(MockChatModel::new("m"))
            .tool(plain("mcp__read"))
            .tools(ToolSet::new().with_source("mcp", NoSource, SourceTrust::Untrusted)),
    );
    assert!(
        collides.reason.contains("'mcp__read'"),
        "{}",
        collides.reason
    );
    assert!(collides.reason.contains("'mcp'"), "{}", collides.reason);
    let loader = build_error(agent_builder(MockChatModel::new("m")).tool(plain("load_skill")));
    assert!(
        loader.reason.contains("skills.tool_name"),
        "{}",
        loader.reason
    );
}

#[test]
fn a5_names_a_local_tool_cannot_have_are_name_errors() {
    let invalid = agent_builder(MockChatModel::new("m"))
        .tool(plain("has space"))
        .build()
        .map(drop)
        .unwrap_err();
    assert!(matches!(&invalid, AgentError::Name(e) if e.kind == NameKind::Tool));
    let twice = agent_builder(MockChatModel::new("m"))
        .tool(plain("same"))
        .tool(plain("same"))
        .build()
        .map(drop)
        .unwrap_err();
    assert!(matches!(&twice, AgentError::Name(e) if e.kind == NameKind::Tool && e.value == "same"));
}

fn skill_needing(tool: &str) -> SkillSet {
    SkillSet::new()
        .with_trust(SkillTrust::Trusted)
        .with(
            Skill::new(
                SkillName::new("forecast").unwrap(),
                "Weather",
                "Use the tool.",
            )
            .with_required_tools(vec![ToolName::new(tool).unwrap()]),
        )
        .unwrap()
}

#[test]
fn a5_d97_a_static_skill_set_must_find_its_tools() {
    let missing =
        build_error(agent_builder(MockChatModel::new("m")).skills(skill_needing("weather")));
    assert_eq!(missing.option, "skills");
    for needle in [
        "'forecast'",
        "'weather'",
        "register the tool",
        "required_tools",
    ] {
        assert!(
            missing.reason.contains(needle),
            "{needle}: {}",
            missing.reason
        );
    }
    let direct = agent_builder(MockChatModel::new("m"))
        .tool(plain("weather"))
        .skills(skill_needing("weather"))
        .build();
    assert!(direct.is_ok());
    let by_source = agent_builder(MockChatModel::new("m"))
        .tools(ToolSet::new().with_source("mcp", NoSource, SourceTrust::Untrusted))
        .skills(skill_needing("mcp__weather"))
        .build();
    assert!(by_source.is_ok());
    let wrong_prefix = build_error(
        agent_builder(MockChatModel::new("m"))
            .tools(ToolSet::new().with_source("mcp", NoSource, SourceTrust::Untrusted))
            .skills(skill_needing("web__weather")),
    );
    assert_eq!(wrong_prefix.option, "skills");
}

#[test]
fn a5_d97_required_tools_lists_the_union_and_validate_names_the_first_missing_pair() {
    let set = skill_needing("b");
    assert_eq!(
        set.required_tools()
            .iter()
            .map(ToolName::as_str)
            .collect::<Vec<_>>(),
        ["b"]
    );
    let both = SkillSet::new()
        .with_trust(SkillTrust::Trusted)
        .with(
            Skill::new(SkillName::new("a-skill").unwrap(), "A", "x").with_required_tools(vec![
                ToolName::new("z").unwrap(),
                ToolName::new("m").unwrap(),
            ]),
        )
        .unwrap()
        .with(
            Skill::new(SkillName::new("b-skill").unwrap(), "B", "x")
                .with_required_tools(vec![ToolName::new("m").unwrap()]),
        )
        .unwrap();
    assert_eq!(
        both.required_tools()
            .iter()
            .map(ToolName::as_str)
            .collect::<Vec<_>>(),
        ["m", "z"]
    );
}

// A5 messages are pinned by snapshots, and a hostile name is echoed sanitized and capped (2.1-A4) ---------

#[test]
fn a5_the_build_error_messages_are_pinned() {
    let marked = || counting("danger", true, &Arc::new(AtomicUsize::new(0)));
    let mut seen = Vec::new();
    let mut note = |label: &str, error: llm_discovery_agent_core::ConfigError| {
        seen.push(format!("{label}: [{}] {}", error.option, error.reason));
    };
    note(
        "d78",
        build_error(agent_builder(MockChatModel::new("m")).tool(marked())),
    );
    note(
        "d80 prefix",
        build_error(
            agent_builder(MockChatModel::new("m")).tools(ToolSet::new().with_source(
                "a__b",
                NoSource,
                SourceTrust::Untrusted,
            )),
        ),
    );
    note(
        "d80 twice",
        build_error(
            agent_builder(MockChatModel::new("m")).tools(
                ToolSet::new()
                    .with_source("mcp", NoSource, SourceTrust::Untrusted)
                    .with_source("mcp", NoSource, SourceTrust::Untrusted),
            ),
        ),
    );
    note(
        "d80 collision",
        build_error(
            agent_builder(MockChatModel::new("m"))
                .tool(plain("mcp__read"))
                .tools(ToolSet::new().with_source("mcp", NoSource, SourceTrust::Untrusted)),
        ),
    );
    note(
        "d80 loader",
        build_error(agent_builder(MockChatModel::new("m")).tool(plain("load_skill"))),
    );
    note(
        "d97",
        build_error(agent_builder(MockChatModel::new("m")).skills(skill_needing("weather"))),
    );
    let scoped = AgentConfig::default().with_skills(
        llm_discovery_agent_core::SkillConfig::new().with_gating(
            llm_discovery_agent_core::ToolGating::skill_scoped(vec![
                ToolName::new("typo").unwrap(),
            ]),
        ),
    );
    note(
        "skill scoped base",
        build_error(
            agent_builder(MockChatModel::new("m"))
                .tool(plain("read"))
                .config(scoped),
        ),
    );
    insta::assert_snapshot!(seen.join("\n"));
}

#[test]
fn a5_a_hostile_name_is_echoed_sanitized_and_capped() {
    let hostile = format!("a\u{1b}[31m\u{202e}b{}", "x".repeat(100));
    // a source prefix
    let error = build_error(
        agent_builder(MockChatModel::new("m")).tools(ToolSet::new().with_source(
            hostile.as_str(),
            NoSource,
            SourceTrust::Untrusted,
        )),
    );
    let shown = format!("{error} {error:?}");
    assert!(
        !shown.contains('\u{1b}') && !shown.contains('\u{202e}'),
        "{shown}"
    );
    assert!(!shown.contains(&"x".repeat(80)), "{shown}");
    // a tool name
    let name_error = agent_builder(MockChatModel::new("m"))
        .tool(plain(&hostile))
        .build()
        .map(drop)
        .unwrap_err();
    let shown = format!("{name_error} {name_error:?}");
    assert!(
        !shown.contains('\u{1b}') && !shown.contains('\u{202e}'),
        "{shown}"
    );
    assert!(!shown.contains(&"x".repeat(80)), "{shown}");
}

// 2.2b-A6 (T4 D79) ----------------------------------------------------------------------------------------

#[tokio::test(start_paused = true)]
async fn a6_an_approval_does_not_carry_to_a_later_step_or_turn_and_ids_are_unique() {
    let runs = Arc::new(AtomicUsize::new(0));
    let approver = Arc::new(ScriptedApprover::new(vec![
        ApprovalDecision::approve(),
        ApprovalDecision::approve(),
        ApprovalDecision::approve(),
    ]));
    let agent =
        agent_builder(
            MockChatModel::new("m")
                .reply(asks(vec![call("c1", "danger")]))
                // step 2 fails mid-stream and is retried (StepReset); the model re-issues the same call id c1
                .reply_stream_then_fail(
                    vec![llm_discovery_agent_core::ChatEvent::TextDelta(
                        "half".into(),
                    )],
                    MockFailure::Status(500),
                )
                .reply(asks(vec![call("c1", "danger")]))
                .reply(said("one"))
                // a later turn reuses c1 too
                .reply(asks(vec![call("c1", "danger")]))
                .reply(said("two")),
        )
        .config(AgentConfig::default().with_retry(
            llm_discovery_agent_core::RetryPolicy::default().with_retry_mid_stream(true),
        ))
        .tool(counting("danger", true, &runs))
        .approver(Arc::clone(&approver))
        .build()
        .unwrap();
    let first = drain(agent.ask("first")).await;
    assert!(
        first
            .iter()
            .any(|e| matches!(e, AgentEvent::StepReset { .. })),
        "the step was retried: {:?}",
        labels(&first)
    );
    drain(agent.ask("second")).await;
    let requests = approver.requests();
    // c1 is re-issued in the same turn (the loop gives the repeat a fresh id) and again in the second turn
    let call_ids: Vec<&str> = requests.iter().map(|r| r.call.id.as_str()).collect();
    assert_eq!(call_ids[0], "c1", "{call_ids:?}");
    assert_ne!(call_ids[1], "c1", "{call_ids:?}");
    assert_eq!(call_ids[2], "c1", "{call_ids:?}");
    assert_eq!(
        requests.len(),
        3,
        "asked once per call, per step and per turn"
    );
    assert_eq!(runs.load(Ordering::SeqCst), 3);
    let mut ids: Vec<String> = requests
        .iter()
        .map(|r| r.approval_id.as_str().to_owned())
        .collect();
    ids.sort();
    ids.dedup();
    assert_eq!(ids.len(), 3);
}

#[tokio::test]
async fn a6_a_repeat_of_a_denied_call_is_not_asked_again() {
    let runs = Arc::new(AtomicUsize::new(0));
    let approver = Arc::new(ScriptedApprover::new(vec![ApprovalDecision::deny("no")]));
    let config = AgentConfig::default()
        .with_approval(ApprovalConfig::new().with_repeat_denied(RepeatDenied::AutoDeny));
    let agent = agent_builder(
        MockChatModel::new("m")
            .reply(asks(vec![call("c1", "danger")]))
            .reply(asks(vec![call("c2", "danger")]))
            .reply(said("done")),
    )
    .config(config)
    .tool(counting("danger", true, &runs))
    .approver(Arc::clone(&approver))
    .build()
    .unwrap();
    let events = drain(agent.ask("go")).await;
    let exchanges = tools_of(&events);
    assert!(matches!(denied(exchanges[0]), DenyReason::Approver { .. }));
    assert_eq!(denied(exchanges[1]), &DenyReason::RepeatDenied);
    assert_eq!(approver.requests().len(), 1);
    assert_eq!(runs.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn a6_the_eleventh_approval_in_a_turn_is_over_the_limit() {
    let runs = Arc::new(AtomicUsize::new(0));
    let approver = Arc::new(ScriptedApprover::new(
        (0..10).map(|_| ApprovalDecision::approve()).collect(),
    ));
    let mut model = MockChatModel::new("m");
    for i in 0..11 {
        model = model.reply(asks(vec![ToolCall::new(
            format!("c{i}"),
            "danger",
            json!({"n": i}),
        )]));
    }
    let model = model.reply(said("done"));
    let agent = agent_builder(model)
        .tool(counting("danger", true, &runs))
        .approver(Arc::clone(&approver))
        .build()
        .unwrap();
    let events = drain(agent.ask("go")).await;
    let exchanges = tools_of(&events);
    assert_eq!(exchanges.len(), 11);
    assert_eq!(denied(exchanges[10]), &DenyReason::ApprovalLimit);
    assert_eq!(approver.requests().len(), 10);
    assert_eq!(runs.load(Ordering::SeqCst), 10);
}

// 2.2b-A7, A8 (T3 with tools, D84) ------------------------------------------------------------------------

fn waiting_tool(name: &str, cooperates: bool) -> FnTool<()> {
    FnTool::<()>::new(spec(name), move |_: serde_json::Value, cx| async move {
        if cooperates {
            cx.cancel().cancelled().await;
            Ok(ToolOutput::text("stopped early"))
        } else {
            std::future::pending::<()>().await;
            Ok(ToolOutput::text("unreachable"))
        }
    })
}

/// Runs `agent` on one question and cancels with `reason` once the first tool has started.
async fn cancel_when_a_tool_starts(
    agent: &llm_discovery_agent_core::Agent<()>,
    reason: CancelReason,
) -> Vec<AgentEvent> {
    let mut run = agent.ask("go");
    let handle = run.stop_handle();
    let mut events = Vec::new();
    while let Some(event) = run.next().await {
        if matches!(event, AgentEvent::ToolStarted { .. }) {
            handle.cancel(reason.clone());
        }
        events.push(event);
    }
    events
}

#[tokio::test(start_paused = true)]
async fn a7_a_cooperating_tool_keeps_its_result_on_cancel() {
    let agent = agent_builder(MockChatModel::new("m").reply(asks(vec![call("c1", "wait")])))
        .tool(waiting_tool("wait", true))
        .build()
        .unwrap();
    let events = cancel_when_a_tool_starts(&agent, CancelReason::User).await;
    invariants::check(&events);
    assert!(matches!(
        &outcome(&events).stop,
        StopReason::Cancelled { reason, .. } if *reason == CancelReason::User
    ));
    assert!(ran_text(tools_of(&events)[0]).contains("stopped early"));
}

#[tokio::test(start_paused = true)]
async fn a7_a_tool_that_ignores_the_cancel_is_dropped_after_the_grace_period() {
    let agent = agent_builder(MockChatModel::new("m").reply(asks(vec![call("c1", "wait")])))
        .tool(waiting_tool("wait", false))
        .build()
        .unwrap();
    let started = tokio::time::Instant::now();
    let events = cancel_when_a_tool_starts(&agent, CancelReason::User).await;
    assert!(
        started.elapsed() >= Duration::from_secs(2),
        "{:?}",
        started.elapsed()
    );
    invariants::check(&events);
    let exchange = tools_of(&events)[0];
    assert!(matches!(
        &exchange.result,
        ToolResult::Error {
            error: ToolError::Cancelled,
            ..
        }
    ));
    let notices = AgentConfig::default().notices;
    let message = exchange.result.to_message(&exchange.call, &notices);
    assert!(
        serde_json::to_string(&message)
            .unwrap()
            .contains("may have taken effect")
    );
}

#[tokio::test(start_paused = true)]
async fn a7_the_cancel_grace_is_capped_by_the_turn_deadline() {
    // a tool that ignores the cancel, a 3 s deadline, a cancel at 2 s and the default 2 s grace: the tool is
    // dropped at the deadline (3 s), not at the end of the grace (4 s)
    let agent = agent_builder(MockChatModel::new("m").reply(asks(vec![call("c1", "wait")])))
        .tool(waiting_tool("wait", false))
        .deadline(Duration::from_secs(3))
        .build()
        .unwrap();
    let started = tokio::time::Instant::now();
    let mut run = agent.ask("go");
    let handle = run.stop_handle();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_secs(2)).await;
        handle.cancel(CancelReason::User);
    });
    let mut events = Vec::new();
    while let Some(event) = run.next().await {
        events.push(event);
    }
    invariants::check(&events);
    let elapsed = started.elapsed();
    assert!(
        elapsed >= Duration::from_secs(3) && elapsed < Duration::from_millis(3500),
        "{elapsed:?}"
    );
}

#[tokio::test(start_paused = true)]
async fn a7_a_cancel_during_an_approval_wait_ends_with_cancelled() {
    let runs = Arc::new(AtomicUsize::new(0));
    let approver = llm_discovery_agent_core::ApproverFn::new(|_request, _cx| async {
        std::future::pending::<ApprovalDecision>().await
    });
    let agent = agent_builder(MockChatModel::new("m").reply(asks(vec![call("c1", "danger")])))
        .tool(counting("danger", true, &runs))
        .approver(approver)
        .build()
        .unwrap();
    let mut run = agent.ask("go");
    let handle = run.stop_handle();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_secs(1)).await;
        handle.cancel(CancelReason::User);
    });
    let mut events = Vec::new();
    while let Some(event) = run.next().await {
        events.push(event);
    }
    invariants::check(&events);
    assert!(matches!(
        &outcome(&events).stop,
        StopReason::Cancelled { .. }
    ));
    assert_eq!(runs.load(Ordering::SeqCst), 0);
}

#[tokio::test(start_paused = true)]
async fn a8_a_deadline_during_a_tool_drops_it_and_the_model_sees_outcome_unknown() {
    let agent = agent_builder(MockChatModel::new("m").reply(asks(vec![call("c1", "wait")])))
        .tool(waiting_tool("wait", false))
        .deadline(Duration::from_secs(5))
        .build()
        .unwrap();
    let events = drain(agent.ask("go")).await;
    invariants::check(&events);
    assert!(matches!(
        &outcome(&events).stop,
        StopReason::Budget {
            kind: BudgetKind::Deadline,
            ..
        }
    ));
    let exchange = tools_of(&events)[0];
    assert!(matches!(
        &exchange.result,
        ToolResult::Error {
            error: ToolError::Cancelled,
            ..
        }
    ));
    let notices = AgentConfig::default().notices;
    let text =
        serde_json::to_string(&exchange.result.to_message(&exchange.call, &notices)).unwrap();
    assert!(text.contains("may have taken effect"), "{text}");
    assert!(!text.contains("unavailable"), "{text}");
}

// The deadline is absolute (security M1): a tool that starts late in a step is dropped at the turn's deadline,
// not at the deadline counted from the start of the step. With the per-step snapshot each case ends at 8 s.

/// A tool that waits for ever and is safe to run in a batch.
fn parallel_waiting_tool(name: &str) -> FnTool<()> {
    FnTool::<()>::new(spec(name), |_: serde_json::Value, _cx| async move {
        std::future::pending::<()>().await;
        Ok(ToolOutput::text("unreachable"))
    })
    .with_traits(ToolTraits::new().with_parallel_safe(true))
}

/// An approver that takes `delay` to approve.
struct SlowApprover {
    delay: Duration,
}

impl llm_discovery_agent_core::Approver<()> for SlowApprover {
    fn decide<'a>(
        &'a self,
        _request: llm_discovery_agent_core::ApprovalRequest,
        _cx: &'a TurnContext<()>,
    ) -> BoxFuture<'a, ApprovalDecision> {
        Box::pin(async move {
            tokio::time::sleep(self.delay).await;
            ApprovalDecision::approve()
        })
    }
}

/// Asserts that the last tool was dropped as `Cancelled` and that the turn ended at the 5 s deadline.
fn assert_dropped_at_the_deadline(events: &[AgentEvent], started: tokio::time::Instant) {
    invariants::check(events);
    let elapsed = started.elapsed();
    assert!(
        elapsed >= Duration::from_secs(5) && elapsed < Duration::from_secs(6),
        "the turn ended after {elapsed:?}, not at the 5 s deadline"
    );
    assert!(matches!(
        &outcome(events).stop,
        StopReason::Budget {
            kind: BudgetKind::Deadline,
            ..
        }
    ));
    let last = tools_of(events).into_iter().last().unwrap();
    assert!(
        matches!(
            &last.result,
            ToolResult::Error {
                error: ToolError::Cancelled,
                ..
            }
        ),
        "{:?}",
        last.result
    );
}

#[tokio::test(start_paused = true)]
async fn a8_the_deadline_holds_for_a_later_tool_of_a_sequential_batch() {
    let order = Arc::new(std::sync::Mutex::new(Vec::new()));
    let agent = agent_builder(
        MockChatModel::new("m").reply(asks(vec![call("c1", "slow"), call("c2", "wait")])),
    )
    .config(AgentConfig::default().with_tool_execution(ToolExecution::Sequential))
    .tool(sleeping_tool("slow", 3000, false, &order))
    .tool(waiting_tool("wait", false))
    .deadline(Duration::from_secs(5))
    .build()
    .unwrap();
    let started = tokio::time::Instant::now();
    let events = drain(agent.ask("go")).await;
    assert_dropped_at_the_deadline(&events, started);
}

#[tokio::test(start_paused = true)]
async fn a8_the_deadline_holds_for_a_tool_that_starts_after_an_approval_wait() {
    let marked = FnTool::<()>::new(spec("wait"), |_: serde_json::Value, _cx| async move {
        std::future::pending::<()>().await;
        Ok(ToolOutput::text("unreachable"))
    })
    .with_traits(ToolTraits::new().with_requires_approval(true));
    let agent = agent_builder(MockChatModel::new("m").reply(asks(vec![call("c1", "wait")])))
        .tool(marked)
        .approver(SlowApprover {
            delay: Duration::from_secs(3),
        })
        .deadline(Duration::from_secs(5))
        .build()
        .unwrap();
    let started = tokio::time::Instant::now();
    let events = drain(agent.ask("go")).await;
    assert_dropped_at_the_deadline(&events, started);
}

#[tokio::test(start_paused = true)]
async fn a8_the_deadline_holds_for_a_tool_that_waited_for_a_concurrency_permit() {
    let order = Arc::new(std::sync::Mutex::new(Vec::new()));
    let config = AgentConfig::default().with_tool_execution(ToolExecution::parallel(
        std::num::NonZeroUsize::new(1).unwrap(),
    ));
    let agent = agent_builder(
        MockChatModel::new("m").reply(asks(vec![call("c1", "slow"), call("c2", "wait")])),
    )
    .config(config)
    .tool(sleeping_tool("slow", 3000, false, &order))
    .tool(parallel_waiting_tool("wait"))
    .deadline(Duration::from_secs(5))
    .build()
    .unwrap();
    let started = tokio::time::Instant::now();
    let events = drain(agent.ask("go")).await;
    assert_dropped_at_the_deadline(&events, started);
}

// 2.2b-A9 (D4) --------------------------------------------------------------------------------------------

fn sleeping_tool(
    name: &str,
    millis: u64,
    marked: bool,
    order: &Arc<std::sync::Mutex<Vec<String>>>,
) -> FnTool<()> {
    let order = Arc::clone(order);
    let label = name.to_owned();
    FnTool::<()>::new(spec(name), move |_: serde_json::Value, _cx| {
        let order = Arc::clone(&order);
        let label = label.clone();
        async move {
            tokio::time::sleep(Duration::from_millis(millis)).await;
            order.lock().unwrap().push(label.clone());
            Ok(ToolOutput::text(label))
        }
    })
    .with_traits(
        ToolTraits::new()
            .with_parallel_safe(true)
            .with_requires_approval(marked),
    )
}

#[tokio::test(start_paused = true)]
async fn a9_parallel_calls_finish_out_of_order_and_are_recorded_in_call_order() {
    let order = Arc::new(std::sync::Mutex::new(Vec::new()));
    let config = AgentConfig::default().with_tool_execution(ToolExecution::parallel(
        std::num::NonZeroUsize::new(2).unwrap(),
    ));
    let agent = agent_builder(
        MockChatModel::new("m")
            .reply(asks(vec![call("c1", "slow"), call("c2", "fast")]))
            .reply(said("done")),
    )
    .config(config)
    .tool(sleeping_tool("slow", 500, false, &order))
    .tool(sleeping_tool("fast", 10, false, &order))
    .build()
    .unwrap();
    let events = drain(agent.ask("go")).await;
    invariants::check(&events);
    assert_eq!(*order.lock().unwrap(), ["fast", "slow"]);
    let exchanges = tools_of(&events);
    assert_eq!(exchanges[0].call.id, "c1");
    assert_eq!(exchanges[1].call.id, "c2");
}

#[tokio::test(start_paused = true)]
async fn a9_a_batchs_approvals_are_asked_one_at_a_time_in_call_order_before_it_starts() {
    let order = Arc::new(std::sync::Mutex::new(Vec::new()));
    let approver = Arc::new(ScriptedApprover::new(vec![
        ApprovalDecision::approve(),
        ApprovalDecision::approve(),
    ]));
    let config = AgentConfig::default().with_tool_execution(ToolExecution::parallel(
        std::num::NonZeroUsize::new(2).unwrap(),
    ));
    let agent = agent_builder(
        MockChatModel::new("m")
            .reply(asks(vec![call("c1", "one"), call("c2", "two")]))
            .reply(said("done")),
    )
    .config(config)
    .tool(sleeping_tool("one", 10, true, &order))
    .tool(sleeping_tool("two", 10, true, &order))
    .approver(Arc::clone(&approver))
    .build()
    .unwrap();
    let events = drain(agent.ask("go")).await;
    let asked: Vec<String> = approver
        .requests()
        .iter()
        .map(|r| r.call.id.clone())
        .collect();
    assert_eq!(asked, ["c1", "c2"]);
    // both approvals are on the stream before the first tool finishes
    let names = labels(&events);
    let first_finish = names
        .iter()
        .position(|l| l.starts_with("tool_finished"))
        .unwrap();
    assert!(
        names[..first_finish]
            .iter()
            .filter(|l| l.starts_with("tool_started"))
            .count()
            >= 2,
        "{names:?}"
    );
    let _ = label;
}
