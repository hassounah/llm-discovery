//! R01-R04 (0008, TRD 7.10): an agent that registers no toolkit behaves exactly as on 0.1.3.
//!
//! The snapshots in `tests/snapshots/no_toolkits__*` were recorded at `d855b8d`, before any behaviour change of
//! feature 0008, and are never re-recorded, except for the one documented R03 change (SkillScoped appends an
//! unlocked tool instead of inserting it). The recorded session file of R04 is also the 0.1.3 fixture of S01.

#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;

mod rows {
    use std::collections::BTreeSet;
    use std::fs;
    use std::path::Path;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use llm_discovery_agent_core::mock::MockChatModel;
    use llm_discovery_agent_core::session::file::FileStore;
    use llm_discovery_agent_core::testing::ScriptedApprover;
    use llm_discovery_agent_core::{
        AgentConfig, ApprovalDecision, ChatRequest, ContentPart, FnTool, HistoryStore, Message,
        Session, SessionId, Skill, SkillConfig, SkillName, SkillSet, SkillTrust, ToolCall,
        ToolGating, ToolName, ToolOutput, ToolSpec, ToolTraits,
    };
    #[cfg(feature = "context")]
    use llm_discovery_agent_core::{ContextConfig, StagedContext};
    use serde_json::{Value, json};

    use crate::common::{asks, builder, drain, invariants, outcome, said};

    fn spec(tool: &str) -> ToolSpec {
        ToolSpec::new(tool, "a tool", json!({"type": "object"}))
    }

    fn counting(tool: &str, marked: bool, runs: &Arc<AtomicUsize>) -> FnTool<()> {
        let runs = Arc::clone(runs);
        FnTool::<()>::new(spec(tool), move |_: Value, _cx| {
            let runs = Arc::clone(&runs);
            async move {
                runs.fetch_add(1, Ordering::SeqCst);
                Ok(ToolOutput::text("ran"))
            }
        })
        .with_traits(ToolTraits::new().with_requires_approval(marked))
    }

    fn use_tool(id: &str, tool: &str) -> ToolCall {
        ToolCall::new(id, tool, json!({}))
    }

    fn load(id: &str, skill: &str) -> ToolCall {
        ToolCall::new(id, "load_skill", json!({ "name": skill }))
    }

    fn skills(list: Vec<Skill>) -> SkillSet {
        list.into_iter().fold(
            SkillSet::new().with_trust(SkillTrust::Trusted),
            |set, skill| set.with(skill).unwrap(),
        )
    }

    fn skill(name: &str, body: &str) -> Skill {
        Skill::new(
            SkillName::new(name).unwrap(),
            format!("The {name} skill"),
            body,
        )
    }

    fn system_of(request: &ChatRequest) -> String {
        request
            .messages
            .iter()
            .filter_map(|message| match message {
                Message::System(system) => Some(
                    system
                        .content
                        .iter()
                        .filter_map(|part| match part {
                            ContentPart::Text { text, .. } => Some(text.as_str()),
                            _ => None,
                        })
                        .collect::<Vec<_>>()
                        .join(""),
                ),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// What one request offered: the tool names in order, and the system message.
    fn offered(requests: &[ChatRequest]) -> Value {
        Value::Array(
            requests
                .iter()
                .map(|request| {
                    json!({
                        "tools": request.tools.iter().map(|t| t.name.clone()).collect::<Vec<_>>(),
                        "system": system_of(request),
                    })
                })
                .collect(),
        )
    }

    fn scoped(base: &[&str]) -> AgentConfig {
        AgentConfig::default().with_skills(SkillConfig::new().with_gating(
            ToolGating::skill_scoped(base.iter().map(|t| ToolName::new(*t).unwrap()).collect()),
        ))
    }

    // R01: tools and skills, no toolkit, Open gating, a 3-step scripted turn.
    #[tokio::test]
    async fn r01_no_toolkit_offers_what_0_1_3_offered() {
        let runs = Arc::new(AtomicUsize::new(0));
        let (model, b) = builder(
            MockChatModel::new("m")
                .reply(asks(vec![use_tool("c1", "alpha")]))
                .reply(asks(vec![load("c2", "review"), use_tool("c3", "beta")]))
                .reply(said("done")),
        );
        let agent = b
            .tool(counting("alpha", false, &runs))
            .tool(counting("beta", false, &runs))
            .skills(skills(vec![
                skill("review", "Check the diff."),
                skill("deploy", "Ship it."),
            ]))
            .build()
            .unwrap();
        let events = drain(agent.ask("go")).await;
        invariants::check(&events);
        assert!(outcome(&events).stop.is_completed());
        assert_eq!(runs.load(Ordering::SeqCst), 2);
        let requests = model.requests();
        assert_eq!(requests.len(), 3);
        insta::assert_json_snapshot!(offered(&requests));
    }

    // R02: Open, and a skill fall-back adds `load_skill` in the middle of the turn (needs the fit of `context`).
    #[cfg(feature = "context")]
    #[tokio::test]
    async fn r02_open_with_a_skill_fall_back_adds_the_loader_in_the_same_order() {
        let huge = "rules ".repeat(700);
        let runs = Arc::new(AtomicUsize::new(0));
        let (model, b) = builder(
            MockChatModel::new("m")
                .reply(asks(vec![use_tool("c1", "alpha")]))
                .reply(asks(vec![load("l1", "rules")]))
                .reply(said("done")),
        );
        let agent = b
            .context(StagedContext::new(
                ContextConfig::default().with_window_override(2_048),
            ))
            .tool(counting("alpha", false, &runs))
            .tool(counting("beta", false, &runs))
            .skills(skills(vec![skill("rules", &huge).with_always_loaded(true)]))
            .build()
            .unwrap();
        let events = drain(agent.ask("go")).await;
        invariants::check(&events);
        assert!(outcome(&events).stop.is_completed());
        let requests = model.requests();
        assert_eq!(requests.len(), 3);
        insta::assert_json_snapshot!(offered(&requests));
    }

    // R03: SkillScoped. An unlocked tool is appended after the base tools (0.1.3 inserted it); this snapshot is
    // the 0.1.3 order, and A2 re-records it once, deliberately.
    #[tokio::test]
    async fn r03_skill_scoped_unlock_appends_after_base_tools() {
        let runs = Arc::new(AtomicUsize::new(0));
        let (model, b) = builder(
            MockChatModel::new("m")
                .reply(asks(vec![load("l1", "s")]))
                .reply(asks(vec![use_tool("c1", "gated")]))
                .reply(said("done")),
        );
        let agent = b
            .config(scoped(&["alpha", "omega"]))
            .tool(counting("alpha", false, &runs))
            .tool(counting("gated", false, &runs))
            .tool(counting("omega", false, &runs))
            .skills(skills(vec![
                skill("s", "S-BODY").with_required_tools(vec![ToolName::new("gated").unwrap()]),
            ]))
            .build()
            .unwrap();
        let events = drain(agent.ask("go")).await;
        invariants::check(&events);
        assert!(outcome(&events).stop.is_completed());
        assert_eq!(runs.load(Ordering::SeqCst), 1);
        let requests = model.requests();
        assert_eq!(requests.len(), 3);
        insta::assert_json_snapshot!(offered(&requests));
    }

    fn keys(value: &Value) -> BTreeSet<String> {
        value.as_object().unwrap().keys().cloned().collect()
    }

    /// The key set of every line of every generation file, minus the `crc32` field, and of its `rec`.
    fn file_shape(root: &Path, session: &str) -> Value {
        let mut files: Vec<_> = fs::read_dir(root)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| {
                path.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with(session) && n.ends_with(".jsonl"))
            })
            .collect();
        files.sort();
        let mut shape = Vec::new();
        for file in files {
            for line in fs::read_to_string(&file).unwrap().lines() {
                let value: Value = serde_json::from_str(line).unwrap();
                let mut line_keys = keys(&value);
                line_keys.remove("crc32");
                let rec_keys = value.get("rec").map(keys);
                let kind = value
                    .get("rec")
                    .and_then(|rec| rec.get("type"))
                    .and_then(Value::as_str)
                    .unwrap_or("header")
                    .to_owned();
                shape.push(json!({"kind": kind, "keys": line_keys, "rec_keys": rec_keys}));
            }
        }
        Value::Array(shape)
    }

    // R04: the session file of a no-toolkit turn with an approved, unscoped call.
    #[tokio::test]
    async fn r04_the_session_file_of_a_no_toolkit_turn_has_no_new_keys() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("sessions");
        let store: Arc<dyn HistoryStore> = Arc::new(FileStore::builder(&root).build().unwrap());
        let id = SessionId::new("r04").unwrap();
        let session = Session::open_or_create(store, id).await.unwrap().session;

        let runs = Arc::new(AtomicUsize::new(0));
        let approver = Arc::new(ScriptedApprover::new(vec![ApprovalDecision::approve()]));
        let (_, b) = builder(
            MockChatModel::new("m")
                .reply(asks(vec![use_tool("c1", "danger")]))
                .reply(said("done")),
        );
        let agent = b
            .tool(counting("danger", true, &runs))
            .approver(Arc::clone(&approver))
            .build()
            .unwrap();
        let events = drain(agent.chat(&session, "go")).await;
        invariants::check(&events);
        let done = outcome(&events);
        assert!(done.stop.is_completed());
        assert_eq!(runs.load(Ordering::SeqCst), 1);

        // the exchange carries no `scope`, and the outcome no `toolkits`
        let exchange = serde_json::to_value(&done.steps[0].tools[0]).unwrap();
        assert!(exchange.get("scope").is_none(), "{exchange}");
        let outcome_json = serde_json::to_value(done).unwrap();
        assert!(outcome_json.get("toolkits").is_none(), "{outcome_json}");

        let shape = file_shape(&root, "r04");
        for line in shape.as_array().unwrap() {
            let all = format!("{line}");
            assert!(!all.contains("toolkits"), "{all}");
            assert!(!all.contains("scope"), "{all}");
            assert!(!all.contains("grants"), "{all}");
        }
        insta::assert_json_snapshot!(shape);
    }
}
