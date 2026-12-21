//! The fs toolkit's integration rows (0008, TRD 7). Lane B owns this file: B3, B5, B4 and C1b add rows.
//!
//! The rows run the tools the way a model does: an agent over a scripted model loads the `fs` toolkit, calls a
//! tool, and the answer is read back from the next request. Until B4 the policy is a test double that serves the
//! toolkit and allows every call; the sandbox still decides what a path may do.

#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;

mod rows {
    use std::fs;
    use std::path::Path;
    use std::sync::Arc;

    use llm_discovery_agent_core::fs_sandbox::{Access, Sandbox};
    use llm_discovery_agent_core::fs_tools::{FsAccess, FsLimits};
    use llm_discovery_agent_core::mock::MockChatModel;
    use llm_discovery_agent_core::{
        Agent, AgentConfig, AgentEvent, BoxFuture, ChatRequest, Message, ToolCall, ToolOutput,
        ToolPolicy, ToolProgress, ToolSpec, ToolkitConfig, ToolkitName, TurnContext, Verdict,
    };
    use serde_json::{Value, json};
    use tempfile::TempDir;

    use crate::common::{asks, builder, drain, said};

    /// A policy that serves the fs toolkit and allows every call.
    struct Open;

    impl ToolPolicy<()> for Open {
        fn check<'a>(
            &'a self,
            _call: &'a ToolCall,
            _spec: &'a ToolSpec,
            _cx: &'a TurnContext<()>,
        ) -> BoxFuture<'a, Verdict> {
            Box::pin(std::future::ready(Verdict::Allow))
        }

        fn serves_toolkit(&self, name: &ToolkitName) -> bool {
            name.as_str() == "fs"
        }
    }

    /// A temp tree with a sandbox anchored in it, and an agent that can use the tools.
    struct World {
        _tmp: TempDir,
        root: std::path::PathBuf,
        access: FsAccess,
    }

    impl World {
        fn new() -> Self {
            Self::with(Access::ReadWrite, FsLimits::new())
        }

        fn with(access: Access, limits: FsLimits) -> Self {
            let tmp = tempfile::tempdir().unwrap();
            let root = fs::canonicalize(tmp.path()).unwrap().join("root");
            fs::create_dir(&root).unwrap();
            let sandbox = Sandbox::for_dir(&root, access).unwrap();
            Self {
                _tmp: tmp,
                root,
                access: FsAccess::new(sandbox).with_limits(limits),
            }
        }

        fn put(&self, rel: &str, content: impl AsRef<[u8]>) {
            let path = self.root.join(rel);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, content).unwrap();
        }

        fn read(&self, rel: &str) -> Vec<u8> {
            fs::read(self.root.join(rel)).unwrap()
        }

        fn root(&self) -> &Path {
            &self.root
        }

        /// The agent and the model, scripted: load the toolkit, then the calls, then a final word.
        fn agent(&self, calls: Vec<ToolCall>) -> (Agent<()>, Arc<MockChatModel>) {
            let model = MockChatModel::new("m")
                .reply(asks(vec![ToolCall::new(
                    "load",
                    "load_toolkit",
                    json!({"name": "fs"}),
                )]))
                .reply(asks(calls))
                .reply(said("done"));
            let (model, b) = builder(model);
            let agent = b
                .toolkit(self.access.toolkit::<()>())
                .policy(Open)
                .config(
                    AgentConfig::new()
                        .with_toolkits(ToolkitConfig::new().with_schema_budget(1_000_000)),
                )
                .build()
                .unwrap();
            (agent, model)
        }

        /// Runs one call and returns the model-facing answer, with the fence taken off.
        async fn call(&self, tool: &str, arguments: Value) -> String {
            self.calls(vec![(tool, arguments)]).await.remove(0)
        }

        /// Runs several calls in one step and returns the answers in order.
        async fn calls(&self, calls: Vec<(&str, Value)>) -> Vec<String> {
            self.calls_and_events(calls).await.0
        }

        /// Like [`calls`](Self::calls), with the events of the run.
        async fn calls_and_events(
            &self,
            calls: Vec<(&str, Value)>,
        ) -> (Vec<String>, Vec<AgentEvent>) {
            let calls: Vec<ToolCall> = calls
                .into_iter()
                .enumerate()
                .map(|(i, (tool, arguments))| ToolCall::new(format!("c{i}"), tool, arguments))
                .collect();
            let count = calls.len();
            let (agent, model) = self.agent(calls);
            let events = drain(agent.ask("go")).await;
            let requests = model.requests();
            let answers = (0..count)
                .map(|i| unfence(&answer_to(&requests[2], &format!("c{i}"))))
                .collect();
            (answers, events)
        }
    }

    fn answer_to(request: &ChatRequest, id: &str) -> String {
        request
            .messages
            .iter()
            .find_map(|message| match message {
                Message::Tool(tool) if tool.tool_call_id == id => Some(match &tool.result {
                    ToolOutput::Text { text, .. } => text.clone(),
                    other => format!("{other:?}"),
                }),
                _ => None,
            })
            .unwrap_or_else(|| panic!("no answer to {id}"))
    }

    /// The body of a fenced tool answer: what follows the `source:` line, up to the closing fence line. An answer
    /// that is not fenced (an error text) is returned as it is.
    fn unfence(text: &str) -> String {
        let Some(at) = text.find("source: ") else {
            return text.to_owned();
        };
        let rest = &text[at..];
        let body = rest.split_once('\n').map_or("", |(_, body)| body);
        let end = body
            .rfind("\n<")
            .or_else(|| body.rfind('\n'))
            .unwrap_or(body.len());
        body[..end].trim_end().to_owned()
    }

    // F01 ------------------------------------------------------------------------------------------------

    #[tokio::test]
    async fn f01_list_files_shows_dirs_files_and_hides_secrets() {
        let world = World::new();
        world.put("src/main.rs", vec![b'x'; 4200]);
        world.put("README.md", "hi");
        world.put(".env", "SECRET=1");
        let answer = world.call("list_files", json!({})).await;
        assert_eq!(
            answer, "README.md (2 B)\nsrc/\nsrc/main.rs (4.1 KB)",
            "{answer}"
        );
    }

    // F02 (text half) -------------------------------------------------------------------------------------

    #[tokio::test]
    async fn f02_list_files_limit_and_bad_values() {
        let world = World::new();
        for i in 0..30 {
            world.put(&format!("f{i:02}"), "x");
        }
        let answer = world.call("list_files", json!({"limit": 10})).await;
        assert_eq!(answer.lines().count(), 11, "{answer}");
        assert!(
            answer.contains("[truncated: the limit of 10 entries was reached"),
            "{answer}"
        );
        // a `glob` argument is not a parameter of list_files
        let answer = world.call("list_files", json!({"glob": "*.rs"})).await;
        assert!(answer.contains("arguments do not match"), "{answer}");
        let answer = world.call("list_files", json!({"limit": 0})).await;
        assert!(
            answer.contains("limit must be between 1 and 500"),
            "{answer}"
        );
    }

    // F03 / F04 -------------------------------------------------------------------------------------------

    #[tokio::test]
    async fn f03_paths_carry_the_input_path_and_pass_back_unchanged() {
        let world = World::new();
        world.put("sub/a.txt", "hello\n");
        let abs = world.root().to_str().unwrap().to_owned();
        let listed = world.call("list_files", json!({"path": abs})).await;
        let file_line = listed.lines().find(|l| l.contains("a.txt")).unwrap();
        let path = file_line.split(" (").next().unwrap().to_owned();
        assert_eq!(path, format!("{abs}/sub/a.txt"));
        let read = world.call("read_file", json!({"path": path})).await;
        assert!(read.ends_with("hello"), "{read}");
    }

    #[tokio::test]
    async fn f04_a_tilde_name_prints_with_a_dot_slash_and_reads_back() {
        let world = World::new();
        world.put("~$doc.docx", "word\n");
        let listed = world.call("list_files", json!({})).await;
        assert!(listed.starts_with("./~$doc.docx"), "{listed}");
        let read = world
            .call("read_file", json!({"path": "./~$doc.docx"}))
            .await;
        assert!(read.ends_with("word"), "{read}");
    }

    // F05 -------------------------------------------------------------------------------------------------

    #[tokio::test]
    async fn f05_search_text_finds_lines_with_a_glob_and_counts_files() {
        let world = World::new();
        world.put("src/a/b.rs", "let needle = 1;\n");
        world.put("src/c.txt", "needle\n");
        let answer = world
            .call("search_text", json!({"pattern": "needle", "glob": "*.rs"}))
            .await;
        assert_eq!(
            answer,
            "src/a/b.rs:1: let needle = 1;\n[searched 1 files; 0 skipped as binary or too large]"
        );
        let answer = world
            .call(
                "search_text",
                json!({"pattern": "needle", "max_results": 1}),
            )
            .await;
        assert!(answer.contains("arguments do not match"), "{answer}");
    }

    // F07 -------------------------------------------------------------------------------------------------

    #[tokio::test]
    async fn f07_read_file_pages_with_offset_and_limit() {
        let world = World::new();
        let text: String = (1..=50).map(|i| format!("line {i}\n")).collect();
        world.put("f.txt", text);
        let answer = world
            .call(
                "read_file",
                json!({"path": "f.txt", "offset": 10, "limit": 3}),
            )
            .await;
        assert_eq!(
            answer,
            "[f.txt: lines 10-12 of 50]\nline 10\nline 11\nline 12"
        );
    }

    // F08 -------------------------------------------------------------------------------------------------

    #[tokio::test]
    async fn f08_write_file_creates_then_replaces() {
        let world = World::new();
        let answer = world
            .call(
                "write_file",
                json!({"path": "a/b.txt", "content": "one", "create_dirs": true}),
            )
            .await;
        assert!(answer.starts_with("created a/b.txt (3 bytes)."), "{answer}");
        let answer = world
            .call("write_file", json!({"path": "a/b.txt", "content": "three"}))
            .await;
        assert!(
            answer.starts_with("replaced a/b.txt (3 -> 5 bytes)."),
            "{answer}"
        );
        assert_eq!(world.read("a/b.txt"), b"three");
    }

    // F09 -------------------------------------------------------------------------------------------------

    #[tokio::test]
    async fn f09_edit_file_replaces_one_match_and_refuses_two() {
        let world = World::new();
        world.put("f.txt", "alpha\nbeta\nbeta\n");
        let answers = world
            .calls(vec![
                (
                    "edit_file",
                    json!({"path": "f.txt", "old": "alpha", "new": "ALPHA"}),
                ),
                (
                    "edit_file",
                    json!({"path": "f.txt", "old": "beta", "new": "B"}),
                ),
            ])
            .await;
        // calls run in order in one step; the first edit lands, the second is ambiguous
        assert!(
            answers[0].starts_with("edited f.txt: 1 replacement(s)"),
            "{answers:?}"
        );
        assert!(answers[1].contains("appears 2 times"), "{answers:?}");
        assert_eq!(world.read("f.txt"), b"ALPHA\nbeta\nbeta\n");
    }

    // H89 -------------------------------------------------------------------------------------------------

    /// A file with two links reads as any other: the content comes back, the person watching gets a progress note,
    /// and the model's text has no note (D207).
    #[cfg(unix)]
    #[tokio::test]
    async fn h89_a_hard_linked_file_reads_with_a_progress_note_and_no_model_note() {
        let world = World::new();
        world.put("a", "hello\n");
        fs::hard_link(world.root().join("a"), world.root().join("b")).unwrap();
        let (answers, events) = world
            .calls_and_events(vec![("read_file", json!({"path": "a"}))])
            .await;
        assert_eq!(answers[0], "[a: lines 1-1 of 1]\nhello");
        let note = events.iter().find_map(|event| match event {
            AgentEvent::ToolUpdate {
                update: ToolProgress::Note { text, .. },
                ..
            } => Some(text.clone()),
            _ => None,
        });
        assert!(
            note.is_some_and(|text| text.contains("2 hard links")),
            "{events:?}"
        );
    }

    // F14 -------------------------------------------------------------------------------------------------

    /// An argument the schema does not have, and a canary value in it, give one fixed text for every tool.
    #[tokio::test]
    async fn f14_unknown_fields_get_a_fixed_text_that_never_echoes_the_value() {
        let world = World::new();
        let canary = "CANARY_VALUE_4410";
        let calls: Vec<(&str, Value)> = vec![
            ("list_files", json!({"extra": canary})),
            ("search_text", json!({"pattern": "x", "extra": canary})),
            ("read_file", json!({"path": "f", "extra": canary})),
            (
                "write_file",
                json!({"path": "f", "content": "x", "extra": canary}),
            ),
            (
                "edit_file",
                json!({"path": "f", "old": "a", "new": "b", "extra": canary}),
            ),
        ];
        for answer in world.calls(calls).await {
            assert!(answer.contains("arguments do not match"), "{answer}");
            assert!(!answer.contains(canary), "{answer}");
        }
    }

    // F11 / F12 -------------------------------------------------------------------------------------------

    #[tokio::test]
    async fn f12_parallel_reads_all_answer() {
        let world = World::with(Access::Read, FsLimits::new().with_max_concurrent(2));
        for i in 0..8 {
            world.put(&format!("f{i}"), format!("content {i}\n"));
        }
        let calls: Vec<(&str, Value)> = (0..8)
            .map(|i| ("read_file", json!({"path": format!("f{i}")})))
            .collect();
        let answers = world.calls(calls).await;
        for (i, answer) in answers.iter().enumerate() {
            assert_eq!(answer, &format!("[f{i}: lines 1-1 of 1]\ncontent {i}"));
        }
    }
}
