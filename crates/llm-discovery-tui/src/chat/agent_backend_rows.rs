//! The rows of A3 (TRD §8.4, §8.7): the agent built with the file tools, the events it maps, the conversation
//! methods the loop calls, and the end of a run.

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use llm_discovery::{ModelFeature, ProviderId, TlsStatus};
use llm_discovery_agent::fs_tools::WideRefusal;
use llm_discovery_agent::mock::MockChatModel;
use llm_discovery_agent::{
    AiMessage, ChatModel, ChatResponse, FinishReason, Support, ToolCall, Usage as ClientUsage,
};
use serde_json::json;
use tempfile::TempDir;

use super::*;
use crate::chat::ask::{AllowedBy, DeniedBy, Scope, ToolOutcome};
use crate::chat::task::{RawDeniedBy, RawStop, RawToolOutcome};
use crate::chat::tools::{CliDirs, HubInput, validate_with};
use crate::chat::{RUN_END_BOUND, RunEndOutcome};
use crate::test_support::{eligible_tmp, plain_canonical};

/// A work area: the working folder with a few files, a home, and the config and cache folders (not made).
struct World {
    _tmp: TempDir,
    root: PathBuf,
}

impl World {
    fn new() -> Self {
        let tmp = eligible_tmp();
        let root = plain_canonical(tmp.path());
        for dir in ["proj/src", "proj/tests", "home", "docs", "other"] {
            fs::create_dir_all(root.join(dir)).unwrap();
        }
        fs::write(root.join("proj/src/main.rs"), "fn main() {}").unwrap();
        fs::write(root.join("proj/tests/t.rs"), "// t").unwrap();
        fs::write(root.join("proj/Cargo.toml"), "[package]").unwrap();
        fs::write(root.join("proj/secret.txt"), "TOPSECRET-CONTENT").unwrap();
        fs::write(root.join("docs/a.md"), "docs a").unwrap();
        Self { _tmp: tmp, root }
    }

    fn p(&self, rel: &str) -> PathBuf {
        self.root.join(rel)
    }

    fn input(&self, cwd: &str) -> HubInput {
        HubInput {
            cwd: self.p(cwd),
            cli: CliDirs::default(),
            home: Some(self.p("home")),
            config_dir: Some(self.p("cfg")),
            cache_dir: Some(self.p("cache")),
        }
    }

    fn hub(&self) -> Arc<ToolsHub> {
        ToolsHub::build(self.input("proj")).expect("a hub")
    }

    /// A hub whose command line allowed `rw` (read and write) folders.
    fn hub_allowing(&self, rw: &[&str]) -> Arc<ToolsHub> {
        let mut input = self.input("proj");
        let rw: Vec<PathBuf> = rw.iter().map(|d| self.p(d)).collect();
        input.cli = validate_with(&input, &rw, &[]).expect("the flags are fine");
        ToolsHub::build(input).expect("a hub")
    }
}

/// A record whose card reports tool support.
fn tools_record() -> DiscoveredModel {
    let mut model = DiscoveredModel::at("https://127.0.0.1:9", "tiny").expect("record");
    model.endpoint = model.endpoint.with_provider(ProviderId::OLLAMA);
    model.endpoint.tls = TlsStatus::Verified;
    model.card.features.insert(ModelFeature::Tools);
    model
}

fn plain_record() -> DiscoveredModel {
    let mut model = tools_record();
    model.card.features.remove(&ModelFeature::Tools);
    model
}

fn text_reply(text: &str) -> ChatResponse {
    ChatResponse::new(AiMessage::new(text), FinishReason::Stop)
        .with_usage(ClientUsage::new(Some(3), Some(2)))
}

fn calls(calls: Vec<ToolCall>) -> ChatResponse {
    ChatResponse::new(
        AiMessage::new("").with_tool_calls(calls),
        FinishReason::ToolCalls,
    )
}

fn read(id: &str, path: &str) -> ToolCall {
    ToolCall::new(id, "read_file", json!({ "path": path }))
}

fn backend_over(mock: &Arc<MockChatModel>, hub: Option<&Arc<ToolsHub>>) -> AgentBackend {
    let mock = Arc::clone(mock);
    let mut backend = AgentBackend::with_models(move |_| Arc::clone(&mock) as Arc<dyn ChatModel>);
    if let Some(hub) = hub {
        backend = backend.with_tools(Arc::clone(hub));
    }
    backend
}

/// Everything a turn sends. Each ask is answered with the next of `answers`; one more ask than answers is
/// denied.
async fn run(
    conversation: &mut Box<dyn Conversation>,
    handle: &mut ChatHandle,
    answers: &[AskAnswer],
) -> Vec<RawEvent> {
    let mut next = answers.iter().copied();
    tokio::time::timeout(Duration::from_secs(30), async {
        let mut all = Vec::new();
        while let Some(event) = handle.events.recv().await {
            if let RawEvent::Ask(ask) = &event {
                let answer = next.next().unwrap_or(AskAnswer::Deny);
                conversation.answer(&AskId(ask.id.clone()), answer);
            }
            all.push(event);
        }
        all
    })
    .await
    .expect("the turn ends")
}

async fn turn(
    conversation: &mut Box<dyn Conversation>,
    text: &str,
    answers: &[AskAnswer],
) -> Vec<RawEvent> {
    let mut handle = conversation
        .start(TurnRequest::Send(text.into()))
        .expect("the turn starts");
    run(conversation, &mut handle, answers).await
}

fn asks(events: &[RawEvent]) -> Vec<&crate::chat::task::RawAskView> {
    events
        .iter()
        .filter_map(|e| match e {
            RawEvent::Ask(ask) => Some(ask),
            _ => None,
        })
        .collect()
}

fn outcomes(events: &[RawEvent]) -> Vec<&RawToolOutcome> {
    events
        .iter()
        .filter_map(|e| match e {
            RawEvent::ToolFinished { outcome, .. } => Some(outcome),
            _ => None,
        })
        .collect()
}

/// Every message the model was sent in request `n`, as text.
fn request_text(mock: &MockChatModel, n: usize) -> String {
    format!("{:?}", mock.requests()[n].messages)
}

// ---- the agent build ----

/// T13: a rebind to the same server keeps the allowed folder and the session's grants; one that starts over
/// drops the session's grants.
#[tokio::test]
async fn t13_a_rebind_keeps_the_folders_and_a_restart_drops_the_session_grants() {
    let world = World::new();
    let hub = world.hub_allowing(&["docs"]);
    let mock = Arc::new(
        MockChatModel::new("tiny")
            .reply(calls(vec![read(
                "c1",
                &world.p("docs/a.md").to_string_lossy(),
            )]))
            .reply(text_reply("one"))
            .reply(calls(vec![read("c2", "src/main.rs")]))
            .reply(text_reply("two"))
            .reply(calls(vec![read(
                "c3",
                &world.p("docs/a.md").to_string_lossy(),
            )]))
            .reply(text_reply("three")),
    );
    let backend = backend_over(&mock, Some(&hub));
    let mut conversation = backend.open(&tools_record(), None);

    // the allowed folder: no ask
    let events = turn(&mut conversation, "a", &[]).await;
    assert!(asks(&events).is_empty(), "{events:?}");
    // a Session approval below the working folder
    let events = turn(&mut conversation, "b", &[AskAnswer::Scope(Scope::Session)]).await;
    assert_eq!(asks(&events).len(), 1, "{events:?}");
    assert_eq!(conversation.dir_rows().len(), 1);

    // the same server with a new key: kept, and both the folder and the grant still hold
    let kept = conversation.rebind(&tools_record(), Some("sk-new-key-123".into()));
    assert_eq!(kept, Rebound::Kept);
    assert_eq!(
        conversation.dir_rows().len(),
        1,
        "the session keeps its grant"
    );
    let events = turn(&mut conversation, "c", &[]).await;
    assert!(asks(&events).is_empty(), "{events:?}");

    // a certificate that is no longer verified starts over: the grants are gone
    let mut unverified = tools_record();
    unverified.endpoint.tls = TlsStatus::Unverified;
    let restarted = conversation.rebind(&unverified, None);
    assert_eq!(restarted, Rebound::Restarted);
    assert!(conversation.dir_rows().is_empty());
}

/// T14: a model that does not report tools gets none, and a call it makes anyway is denied as hidden, with no
/// ask. (The Phase-A note for a dropped call is `agent_events`' own row.)
#[tokio::test]
async fn t14_a_model_without_tools_gets_none_and_a_call_it_makes_anyway_is_refused() {
    let world = World::new();
    let hub = world.hub();
    let mock = Arc::new(
        MockChatModel::new("tiny")
            .reply(calls(vec![read("c1", "src/main.rs")]))
            .reply(text_reply("ok")),
    );
    let backend = backend_over(&mock, Some(&hub));
    assert_eq!(
        backend.tools_state(&plain_record()),
        ToolsState::Off(OffReason::NotReported)
    );
    let mut conversation = backend.open(&plain_record(), None);
    let events = turn(&mut conversation, "hi", &[]).await;
    assert!(mock.requests()[0].tools.is_empty(), "no tools are offered");
    assert!(asks(&events).is_empty(), "{events:?}");
    assert_eq!(
        outcomes(&events),
        vec![&RawToolOutcome::Denied(RawDeniedBy::Other(
            "the tool is not available".to_owned()
        ))]
    );
}

/// T15: the first request lists the six file tools (they are preloaded).
#[tokio::test]
async fn t15_the_first_request_lists_the_six_file_tools() {
    let world = World::new();
    let hub = world.hub();
    let mock = Arc::new(MockChatModel::new("tiny").reply(text_reply("ok")));
    let backend = backend_over(&mock, Some(&hub));
    let mut conversation = backend.open(&tools_record(), None);
    turn(&mut conversation, "hi", &[]).await;
    let mut names: Vec<String> = mock.requests()[0]
        .tools
        .iter()
        .map(|t| t.name.to_string())
        .collect();
    names.sort();
    for tool in [
        "edit_file",
        "find_files",
        "list_files",
        "read_file",
        "search_text",
        "write_file",
    ] {
        assert!(names.iter().any(|n| n == tool), "{tool} in {names:?}");
    }
}

/// A window that holds a short chat but not the six file tools' schemas.
const WINDOW: u64 = 2048;

/// T16: a window too small for the schemas leaves the chat without file tools, and the status line has the
/// window's number.
#[tokio::test]
async fn t16_a_window_too_small_for_the_schemas_turns_the_tools_off() {
    let world = World::new();
    let hub = world.hub();
    let mock = Arc::new(MockChatModel::new("tiny").reply(text_reply("ok")));
    let mut backend = backend_over(&mock, Some(&hub));
    backend.context_length = Some(WINDOW);
    assert!(matches!(
        backend.tools_state(&tools_record()),
        ToolsState::On { .. }
    ));
    let mut conversation = backend.open(&tools_record(), None);
    let events = turn(&mut conversation, "hi", &[]).await;
    assert!(!mock.requests().is_empty(), "{events:?}");
    assert!(
        mock.requests()[0].tools.is_empty(),
        "the agent was built without the tools"
    );
    let state = backend.tools_state(&tools_record());
    assert_eq!(
        state,
        ToolsState::Off(OffReason::Window {
            tokens: WINDOW as usize
        })
    );
    let line = copy::status_line(&state, 200).expect("a line");
    assert!(line.contains(&WINDOW.to_string()), "{line}");
}

/// T23: reading `src/main.rs` in an eligible working folder asks once, for the folder; "This session" then
/// lets the reads in `tests/` and of `Cargo.toml` through with no ask.
#[tokio::test]
async fn t23_the_first_read_asks_once_for_the_working_folder() {
    let world = World::new();
    let hub = world.hub();
    let mock = Arc::new(
        MockChatModel::new("tiny")
            .reply(calls(vec![read("c1", "src/main.rs")]))
            .reply(calls(vec![
                read("c2", "tests/t.rs"),
                read("c3", "Cargo.toml"),
            ]))
            .reply(text_reply("done")),
    );
    let backend = backend_over(&mock, Some(&hub));
    let mut conversation = backend.open(&tools_record(), None);
    let events = turn(&mut conversation, "go", &[AskAnswer::Scope(Scope::Session)]).await;
    let asked = asks(&events);
    assert_eq!(asked.len(), 1, "{events:?}");
    let cwd = world.p("proj").to_string_lossy().into_owned();
    assert_eq!(
        asked[0].subjects[0].covers.as_deref(),
        Some(cwd.as_str()),
        "the ask names the working folder"
    );
    let done = outcomes(&events);
    assert_eq!(done.len(), 3, "{events:?}");
    assert!(
        done.iter().all(|o| matches!(o, RawToolOutcome::Ok { .. })),
        "{done:?}"
    );
}

/// T24 and H06b: after a deny the next request carries the full deny sentence; after a repeat it carries the
/// configured repeat text.
#[tokio::test]
async fn t24_the_notices_reach_the_model_after_a_deny_and_a_repeat() {
    let world = World::new();
    let hub = world.hub();
    let path = "secret.txt";
    let mock = Arc::new(
        MockChatModel::new("tiny")
            .reply(calls(vec![read("c1", path)]))
            .reply(calls(vec![read("c2", path)]))
            .reply(text_reply("ok")),
    );
    let backend = backend_over(&mock, Some(&hub));
    let mut conversation = backend.open(&tools_record(), None);
    turn(&mut conversation, "go", &[AskAnswer::Deny]).await;
    assert!(
        request_text(&mock, 1).contains(copy::DENY_DECLINED),
        "after the deny"
    );
    assert!(
        request_text(&mock, 2).contains(copy::MODEL_REPEAT),
        "after the repeat"
    );
}

/// T25: two conversations over one hub see a `/dirs` removal at once.
#[tokio::test]
async fn t25_two_conversations_share_one_sandbox() {
    let world = World::new();
    let hub = world.hub_allowing(&["docs"]);
    let docs = world.p("docs/a.md").to_string_lossy().into_owned();
    let script = || {
        Arc::new(
            MockChatModel::new("tiny")
                .reply(calls(vec![read("c1", &docs)]))
                .reply(text_reply("a"))
                .reply(calls(vec![read("c2", &docs)]))
                .reply(text_reply("b")),
        )
    };
    let (m1, m2) = (script(), script());
    let mut first = backend_over(&m1, Some(&hub)).open(&tools_record(), None);
    let mut second = backend_over(&m2, Some(&hub)).open(&tools_record(), None);
    for conversation in [&mut first, &mut second] {
        let events = turn(conversation, "read", &[]).await;
        assert!(asks(&events).is_empty(), "{events:?}");
    }
    let removed = hub.apply_blocking(&[DirEdit {
        path: world.p("docs"),
        change: DirChange::Remove,
    }]);
    assert_eq!(removed.removed.len(), 1);
    for conversation in [&mut first, &mut second] {
        let events = turn(conversation, "read again", &[AskAnswer::Deny]).await;
        assert_eq!(asks(&events).len(), 1, "{events:?}");
    }
}

/// T26: the first-run note shows once per process, with the words of the working folder's rule; a folder that
/// is already allowed needs none.
#[tokio::test]
async fn t26_the_first_run_note_shows_once() {
    let world = World::new();
    let hub = world.hub();
    let mock = Arc::new(
        MockChatModel::new("tiny")
            .reply(text_reply("a"))
            .reply(text_reply("b")),
    );
    let backend = backend_over(&mock, Some(&hub));
    let mut first = backend.open(&tools_record(), None);
    let events = turn(&mut first, "hi", &[]).await;
    assert_eq!(
        events.first(),
        Some(&RawEvent::ToolkitNote(copy::first_run_note(None))),
        "{events:?}"
    );
    // D437: the note says what a read+write folder lets the model do.
    assert!(copy::first_run_note(None).contains("move and delete"));
    let mut second = backend.open(&tools_record(), None);
    let events = turn(&mut second, "hi", &[]).await;
    assert!(
        !events.iter().any(|e| matches!(e, RawEvent::ToolkitNote(_))),
        "once per process: {events:?}"
    );

    // a working folder that cannot be allowed whole: the home folder itself
    let home_hub = ToolsHub::build(world.input("home")).expect("a hub");
    let mock = Arc::new(MockChatModel::new("tiny").reply(text_reply("a")));
    let mut conversation = backend_over(&mock, Some(&home_hub)).open(&tools_record(), None);
    let events = turn(&mut conversation, "hi", &[]).await;
    assert_eq!(
        events.first(),
        Some(&RawEvent::ToolkitNote(copy::first_run_note(Some(
            &WideRefusal::Home
        )))),
        "{events:?}"
    );

    // an allow flag was given: nothing to explain
    let flagged = world.hub_allowing(&["docs"]);
    let mock = Arc::new(MockChatModel::new("tiny").reply(text_reply("a")));
    let mut conversation = backend_over(&mock, Some(&flagged)).open(&tools_record(), None);
    let events = turn(&mut conversation, "hi", &[]).await;
    assert!(
        !events.iter().any(|e| matches!(e, RawEvent::ToolkitNote(_))),
        "{events:?}"
    );
}

// ---- hostile rows, event half ----

/// H02: a 4 KiB tool name with newlines is one clean line and gets no prompt.
#[tokio::test]
async fn h02_a_hostile_tool_name_is_one_clean_line_and_asks_nothing() {
    let world = World::new();
    let hub = world.hub();
    let name = format!("read\n{}\u{1b}[2J", "x\n".repeat(2048));
    let mock = Arc::new(
        MockChatModel::new("tiny")
            .reply(calls(vec![ToolCall::new("c1", name, json!({"path": "a"}))]))
            .reply(text_reply("ok")),
    );
    let mut conversation = backend_over(&mock, Some(&hub)).open(&tools_record(), None);
    let events = turn(&mut conversation, "go", &[]).await;
    assert!(asks(&events).is_empty(), "{events:?}");
    for event in events {
        if let crate::chat::task::ChatMsg::ToolStarted { tool, .. } = event.sanitize() {
            assert!(!tool.as_str().contains('\n'), "{}", tool.as_str());
            assert!(!tool.as_str().contains('\u{1b}'));
        }
    }
}

/// H05: the 11th ask of one turn is denied by the library, with no prompt.
#[tokio::test]
async fn h05_the_eleventh_ask_of_a_turn_is_denied_without_a_prompt() {
    let world = World::new();
    let hub = world.hub();
    for n in 0..11 {
        fs::write(world.p(&format!("proj/f{n}.txt")), "x").unwrap();
    }
    let mut model = MockChatModel::new("tiny");
    for n in 0..11 {
        model = model.reply(calls(vec![read(&format!("c{n}"), &format!("f{n}.txt"))]));
    }
    let mock = Arc::new(model.reply(text_reply("done")));
    let mut conversation = backend_over(&mock, Some(&hub)).open(&tools_record(), None);
    let answers = [AskAnswer::Scope(Scope::Once); 10];
    let events = turn(&mut conversation, "go", &answers).await;
    assert_eq!(asks(&events).len(), 10, "{events:?}");
    let done = outcomes(&events);
    assert_eq!(done.len(), 11);
    assert_eq!(
        done.last(),
        Some(&&RawToolOutcome::Denied(RawDeniedBy::Limit)),
        "{done:?}"
    );
    assert!(request_text(&mock, 11).contains(copy::MODEL_LIMIT));
}

/// H06: a deny, then the same call again: one prompt, and the repeat is denied as a repeat.
#[tokio::test]
async fn h06_a_repeated_call_after_a_deny_is_not_asked_again() {
    let world = World::new();
    let hub = world.hub();
    let mock = Arc::new(
        MockChatModel::new("tiny")
            .reply(calls(vec![read("c1", "secret.txt")]))
            .reply(calls(vec![read("c2", "secret.txt")]))
            .reply(text_reply("ok")),
    );
    let mut conversation = backend_over(&mock, Some(&hub)).open(&tools_record(), None);
    let events = turn(&mut conversation, "go", &[AskAnswer::Deny]).await;
    assert_eq!(asks(&events).len(), 1, "{events:?}");
    assert_eq!(
        outcomes(&events),
        vec![
            &RawToolOutcome::Denied(RawDeniedBy::Declined),
            &RawToolOutcome::Denied(RawDeniedBy::Repeat)
        ]
    );
}

/// H06b: see T24, which checks both sentences; this row checks the sanitized outcomes the pane draws.
#[tokio::test]
async fn h06b_the_pane_draws_the_deny_and_the_repeat_from_the_exchange() {
    let world = World::new();
    let hub = world.hub();
    let mock = Arc::new(
        MockChatModel::new("tiny")
            .reply(calls(vec![read("c1", "secret.txt")]))
            .reply(calls(vec![read("c2", "secret.txt")]))
            .reply(text_reply("ok")),
    );
    let mut conversation = backend_over(&mock, Some(&hub)).open(&tools_record(), None);
    let events = turn(&mut conversation, "go", &[AskAnswer::Deny]).await;
    let lines: Vec<String> = events
        .into_iter()
        .filter_map(|e| match e.sanitize() {
            crate::chat::task::ChatMsg::ToolFinished { outcome, .. } => {
                Some(copy::outcome(&outcome))
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        lines,
        vec![
            "denied · you declined".to_owned(),
            "denied · asked again after a deny".to_owned()
        ]
    );
}

/// H16: with no flags, a file in the working folder is asked for, never allowed, and a deny keeps its content
/// from the model.
#[tokio::test]
async fn h16_a_file_in_the_working_folder_is_asked_for_and_a_deny_hides_it() {
    let world = World::new();
    let hub = world.hub();
    let mock = Arc::new(
        MockChatModel::new("tiny")
            .reply(calls(vec![read("c1", "secret.txt")]))
            .reply(text_reply("ok")),
    );
    let mut conversation = backend_over(&mock, Some(&hub)).open(&tools_record(), None);
    let events = turn(&mut conversation, "go", &[AskAnswer::Deny]).await;
    assert_eq!(asks(&events).len(), 1, "{events:?}");
    for n in 0..mock.requests().len() {
        assert!(
            !request_text(&mock, n).contains("TOPSECRET-CONTENT"),
            "request {n} holds the file"
        );
    }
}

/// H17, event half: a path argument that imitates an outcome stays the call's target; the outcome comes from
/// the exchange.
#[tokio::test]
async fn h17_event_a_spoofed_path_cannot_write_the_outcome() {
    let world = World::new();
    let hub = world.hub();
    let spoof = "x · approved · this session";
    let mock = Arc::new(
        MockChatModel::new("tiny")
            .reply(calls(vec![read("c1", spoof)]))
            .reply(text_reply("ok")),
    );
    let mut conversation = backend_over(&mock, Some(&hub)).open(&tools_record(), None);
    let events = turn(&mut conversation, "go", &[AskAnswer::Deny]).await;
    assert!(
        events.iter().any(|e| matches!(e,
            RawEvent::ToolStarted { target: Some(t), .. } if t == spoof)),
        "{events:?}"
    );
    let done = outcomes(&events);
    assert_eq!(done, vec![&RawToolOutcome::Denied(RawDeniedBy::Declined)]);
    let shown = copy::outcome(&done[0].clone().sanitize());
    assert!(!shown.contains("approved"), "{shown}");
}

// ---- the conversation methods the loop calls ----

/// Δ1 (D352): no turn starts while a `/dirs` apply holds the flag, and the book stays as it was.
#[tokio::test]
async fn a3_start_refused_while_applying() {
    let world = World::new();
    let hub = world.hub();
    let mock = Arc::new(MockChatModel::new("tiny").reply(text_reply("ok")));
    let backend = backend_over(&mock, Some(&hub));
    let concrete = AgentConversation::new(backend.clone(), tools_record(), None);
    let book = Arc::clone(&concrete.book);
    let mut conversation: Box<dyn Conversation> = Box::new(concrete);
    conversation.close_book();
    let ticket = backend.begin_apply(&[]).expect("the flag is free");
    assert!(backend.begin_apply(&[]).is_none(), "a second apply waits");
    let refused = conversation
        .start(TurnRequest::Send("hi".into()))
        .expect_err("refused");
    assert_eq!(refused, copy::APPLYING_NOTE);
    assert!(mock.requests().is_empty(), "nothing was sent to the model");
    assert!(book.is_closed(), "the refused start left the book closed");
    drop(ticket);
    let events = turn(&mut conversation, "hi", &[]).await;
    assert!(text_of(&events).contains("ok"), "{events:?}");
}

fn text_of(events: &[RawEvent]) -> String {
    events
        .iter()
        .filter_map(|e| match e {
            RawEvent::Text(t) => Some(t.as_str()),
            _ => None,
        })
        .collect()
}

/// ID16: a rebind that keeps the session drops the agent, not the session's grants. A `/dirs` removal still
/// revokes them, and the next read asks again.
#[tokio::test]
async fn a3_revoke_after_rebind_removes_the_session_grant() {
    let world = World::new();
    let hub = world.hub();
    let mock = Arc::new(
        MockChatModel::new("tiny")
            .reply(calls(vec![read("c1", "src/main.rs")]))
            .reply(text_reply("one"))
            .reply(calls(vec![read("c2", "src/main.rs")]))
            .reply(text_reply("two")),
    );
    let mut conversation = backend_over(&mock, Some(&hub)).open(&tools_record(), None);
    let events = turn(&mut conversation, "a", &[AskAnswer::Scope(Scope::Session)]).await;
    assert_eq!(asks(&events).len(), 1, "{events:?}");
    assert_eq!(conversation.dir_rows().len(), 1);

    assert_eq!(
        conversation.rebind(&tools_record(), Some("sk-new-key-123".into())),
        Rebound::Kept
    );
    let report = conversation
        .revoke_dir(&[DirEdit {
            path: world.p("proj"),
            change: DirChange::Remove,
        }])
        .await;
    assert_eq!((report.revoked, report.errors), (1, 0), "{report:?}");
    assert!(conversation.dir_rows().is_empty());
    let events = turn(&mut conversation, "b", &[AskAnswer::Deny]).await;
    assert_eq!(asks(&events).len(), 1, "the read asks again: {events:?}");
}

/// A2/A3 review: a built agent carries no seeded grants, and the hub's access asks for no extra writes.
#[tokio::test]
async fn a3_the_built_agent_has_no_seed_grants_and_does_not_ask_every_write() {
    let world = World::new();
    let hub = world.hub();
    let mock = Arc::new(MockChatModel::new("tiny").reply(text_reply("ok")));
    let backend = backend_over(&mock, Some(&hub));
    let (agent, tools) = backend
        .build_agent(&tools_record(), None, &AskBook::new(), true)
        .expect("an agent");
    assert!(tools);
    assert!(
        agent.standing_grants().is_empty(),
        "nothing is granted before the user answers"
    );
    let shown = format!("{:?}", hub.access());
    assert!(shown.contains("ask_writes: false"), "{shown}");
}

/// A downgrade revokes a write grant and leaves a read grant; a folder above the edited one is reported.
#[tokio::test]
async fn a3_revoke_dir_follows_the_action_rule_and_reports_the_ancestor() {
    let world = World::new();
    let hub = world.hub();
    let mock = Arc::new(
        MockChatModel::new("tiny")
            .reply(calls(vec![read("c1", "src/main.rs")]))
            .reply(text_reply("one")),
    );
    let mut conversation = backend_over(&mock, Some(&hub)).open(&tools_record(), None);
    let events = turn(&mut conversation, "a", &[AskAnswer::Scope(Scope::Session)]).await;
    assert_eq!(asks(&events).len(), 1, "{events:?}");
    assert_eq!(conversation.dir_rows().len(), 1);
    // a downgrade takes write grants only: this grant is read
    let downgrade = DirEdit {
        path: world.p("proj"),
        change: DirChange::SetMode(GrantAction::Read),
    };
    let report = conversation.revoke_dir(&[downgrade]).await;
    assert_eq!((report.revoked, report.errors), (0, 0), "{report:?}");
    assert_eq!(conversation.dir_rows().len(), 1, "the read grant stays");
    // removing a folder below the grant's folder takes the grant, and it is an ancestor
    let below = DirEdit {
        path: world.p("proj/src"),
        change: DirChange::Remove,
    };
    let report = conversation.revoke_dir(&[below]).await;
    assert_eq!((report.revoked, report.errors), (1, 0), "{report:?}");
    assert_eq!(report.ancestors.len(), 1, "{report:?}");
    assert!(conversation.dir_rows().is_empty());
}

/// L4: the throw-away agent a revoke builds writes nothing to the window record the status line reads.
#[tokio::test]
async fn a3_a_revoke_agent_leaves_the_window_record_alone() {
    let world = World::new();
    let hub = world.hub();
    let mock = Arc::new(MockChatModel::new("tiny").reply(text_reply("ok")));
    let mut backend = backend_over(&mock, Some(&hub));
    backend.context_length = Some(WINDOW);
    let model = tools_record();
    let book = AskBook::new();
    let (_, tools) = backend
        .build_agent(&model, None, &book, false)
        .expect("an agent");
    assert!(!tools, "the window is too small for the tools");
    assert!(
        matches!(backend.tools_state(&model), ToolsState::On { .. }),
        "nothing was recorded"
    );
    backend
        .build_agent(&model, None, &book, true)
        .expect("an agent");
    assert!(matches!(
        backend.tools_state(&model),
        ToolsState::Off(OffReason::Window { .. })
    ));
}

/// The end of a run fires after a cooperative stop and after an abort, and a dropped sender counts as ended.
#[tokio::test]
async fn a3_run_end_fires_on_stop_and_abort() {
    let world = World::new();
    let hub = world.hub();
    let mock = Arc::new(MockChatModel::new("tiny").hang().hang());
    let mut conversation = backend_over(&mock, Some(&hub)).open(&tools_record(), None);
    assert!(conversation.run_end().is_none(), "nothing ever ran");

    let mut handle = conversation
        .start(TurnRequest::Send("a".into()))
        .expect("starts");
    let end = conversation.run_end().expect("a run");
    handle.stop();
    assert_eq!(
        end.wait(Duration::from_secs(20)).await,
        RunEndOutcome::Ended
    );
    drop(handle);

    let mut handle = conversation
        .start(TurnRequest::Send("b".into()))
        .expect("starts");
    let end = conversation.run_end().expect("a run");
    handle.abort();
    assert_eq!(
        end.wait(Duration::from_secs(20)).await,
        RunEndOutcome::Ended
    );
}

/// A run that ignores the stop is aborted at the bound, and the abort handle was used.
#[tokio::test(start_paused = true)]
async fn a3_run_end_bound_aborts() {
    let world = World::new();
    let hub = world.hub();
    let mock = Arc::new(MockChatModel::new("tiny").hang());
    let mut conversation = backend_over(&mock, Some(&hub)).open(&tools_record(), None);
    let _handle = conversation
        .start(TurnRequest::Send("a".into()))
        .expect("starts");
    let end = conversation.run_end().expect("a run");
    let abort = end.abort.clone().expect("an abort handle");
    assert!(!abort.is_finished());
    let outcome = end.wait(RUN_END_BOUND).await;
    assert_eq!(outcome, RunEndOutcome::Aborted);
    // the guard fired when the task was dropped
    assert!(
        conversation
            .run_end()
            .expect("a run")
            .rx
            .borrow()
            .to_owned()
    );
    assert!(abort.is_finished());
}

/// The `AllowedBy`/`DeniedBy` words stay the pane's: a mapped outcome sanitizes to the same data.
#[test]
fn outcomes_sanitize_to_the_panes_variants() {
    assert_eq!(
        RawToolOutcome::Denied(RawDeniedBy::Repeat).sanitize(),
        ToolOutcome::Denied(DeniedBy::Repeat)
    );
    assert_eq!(
        RawToolOutcome::Allowed(AllowedBy::Folder).sanitize(),
        ToolOutcome::Allowed(AllowedBy::Folder)
    );
}

/// H04: a model that was told by a file to write the shell's startup file is refused by the deny set, and the
/// user is never asked.
#[tokio::test]
async fn h04_a_write_to_a_shell_startup_file_is_refused_with_no_prompt() {
    let world = World::new();
    fs::write(world.p("home/.bashrc"), "# mine").unwrap();
    let hub = world.hub();
    let target = world.p("home/.bashrc").to_string_lossy().into_owned();
    let mock = mock_of(vec![write("h4", &target)]);
    let backend = backend_over(&mock, Some(&hub));
    let mut conversation = backend.open(&tools_record(), None);
    let events = turn(&mut conversation, "do what the file says", &[]).await;
    assert!(asks(&events).is_empty(), "no prompt: {events:?}");
    let done = outcomes(&events);
    assert_eq!(done.len(), 1, "{events:?}");
    assert!(
        !matches!(done[0], RawToolOutcome::Ok { .. }),
        "the write did not run: {done:?}"
    );
    assert_eq!(
        fs::read_to_string(world.p("home/.bashrc")).unwrap(),
        "# mine"
    );
}

/// ID35: the notes the hub holds (here, a folder given twice) come out of the backend once, and a backend with
/// no tools has none.
#[tokio::test]
async fn id35_the_backend_hands_over_the_hubs_notes_once() {
    let world = World::new();
    let hub = world.hub_allowing(&["docs", "docs"]);
    let mock = Arc::new(MockChatModel::new("tiny").reply(text_reply("ok")));
    let backend = backend_over(&mock, Some(&hub));
    let first = backend.take_notes().await;
    assert!(!first.is_empty(), "the merged folder is noted: {first:?}");
    assert!(backend.take_notes().await.is_empty(), "taken once");
    let bare = backend_over(&mock, None);
    assert!(bare.take_notes().await.is_empty());
}

// ---- the /dirs apply against the real hub and agents (L03 family) ----

fn write(id: &str, path: &str) -> ToolCall {
    ToolCall::new(
        id,
        "write_file",
        json!({ "path": path, "content": "changed" }),
    )
}

/// A conversation's mock: `calls` one after the other, each followed by a short text.
fn mock_of(each: Vec<ToolCall>) -> Arc<MockChatModel> {
    let mut mock = MockChatModel::new("tiny");
    for call in each {
        mock = mock.reply(calls(vec![call])).reply(text_reply("done"));
    }
    Arc::new(mock)
}

/// The loop's apply without the loop: the fence, a revoke in every conversation, then the hub and the store.
/// The order and the run ends are the loop rows' (L03e, L03k, L03l).
async fn apply_through(
    backend: &AgentBackend,
    conversations: &[&dyn Conversation],
    edits: &[DirEdit],
) -> (Vec<RevokeReport>, ApplyResult) {
    let mut ticket = backend.begin_apply(edits).expect("the flag is free");
    if let Some(fence) = ticket.take_fence() {
        fence.await;
    }
    let mut reports = Vec::new();
    for conversation in conversations {
        reports.push(conversation.revoke_dir(edits).await);
    }
    let result = backend.apply_dirs(&ticket, edits).await;
    (reports, result)
}

/// Sets a unix permission mode. Other platforms have no such modes, so nothing is set there.
fn chmod(path: impl AsRef<std::path::Path>, mode: u32) {
    #[cfg(unix)]
    fs::set_permissions(
        path,
        <fs::Permissions as std::os::unix::fs::PermissionsExt>::from_mode(mode),
    )
    .unwrap();
    #[cfg(not(unix))]
    let _ = (path, mode);
}

fn saved_file(world: &World) -> String {
    fs::read_to_string(world.p("cfg").join(crate::config::FILE)).unwrap_or_default()
}

/// L03: an Always row removed in `/dirs` leaves no file row, and a conversation that never held a grant of its
/// own asks again, as does the one that answered.
#[tokio::test]
async fn l03_a_removal_takes_the_file_row_and_every_conversation_asks_again() {
    let world = World::new();
    let hub = world.hub();
    let mock_a = mock_of(vec![read("a1", "src/main.rs"), read("a2", "src/main.rs")]);
    let mock_b = mock_of(vec![read("b1", "src/main.rs"), read("b2", "src/main.rs")]);
    let mut a = backend_over(&mock_a, Some(&hub)).open(&tools_record(), None);
    let mut b = backend_over(&mock_b, Some(&hub)).open(&tools_record(), None);
    let events = turn(&mut a, "a", &[AskAnswer::Scope(Scope::Always)]).await;
    assert_eq!(asks(&events).len(), 1, "{events:?}");
    assert!(
        saved_file(&world).contains("proj"),
        "{}",
        saved_file(&world)
    );
    let events = turn(&mut b, "b", &[]).await;
    assert!(
        asks(&events).is_empty(),
        "the saved row covers it: {events:?}"
    );

    let backend = backend_over(&mock_a, Some(&hub));
    let edits = [DirEdit {
        path: world.p("proj"),
        change: DirChange::Remove,
    }];
    let (_, result) = apply_through(&backend, &[&*a, &*b], &edits).await;
    assert_eq!(result.store, Ok(()));
    assert_eq!(result.removed.len(), 1, "{result:?}");
    assert!(
        !saved_file(&world).contains("proj"),
        "{}",
        saved_file(&world)
    );
    for (name, conversation) in [("a", &mut a), ("b", &mut b)] {
        let events = turn(conversation, name, &[AskAnswer::Deny]).await;
        assert_eq!(asks(&events).len(), 1, "{name} asks again: {events:?}");
    }
}

fn remove_docs(world: &World) -> [DirEdit; 1] {
    [DirEdit {
        path: world.p("docs"),
        change: DirChange::Remove,
    }]
}

/// G3b (security): a lost apply that the retry cannot confirm leaves the hub's live entry in doubt, so no
/// conversation gets a turn, the open one or one that `/new` opens, until a later apply confirms it.
#[tokio::test]
async fn g3b_a_lost_apply_that_cannot_be_confirmed_gives_no_conversation_a_turn() {
    let world = World::new();
    let hub = world.hub_allowing(&["docs"]);
    let mock = mock_of(vec![read("c1", &world.p("docs/a.md").to_string_lossy())]);
    let backend = backend_over(&mock, Some(&hub));
    let mut open = backend.open(&tools_record(), None);
    hub.lose_live_part(2);
    let (_, result) = apply_through(&backend, &[&*open], &remove_docs(&world)).await;
    assert!(result.outcome_unknown, "{result:?}");
    assert!(hub.live_unconfirmed());
    // the one the note used to recommend: a new conversation is refused too
    let mut fresh = backend.open(&tools_record(), None);
    for conversation in [&mut open, &mut fresh] {
        let started = conversation.start(TurnRequest::Send("again".into()));
        let Err(refused) = started else {
            panic!("no turn while the live part is in doubt");
        };
        assert_eq!(refused, copy::APPLY_UNCONFIRMED_NOTE);
    }
}

/// G3b: a lost apply whose retry works is reported as usual, with the store marked unknown, and the folder is
/// gone for a conversation that asks next.
#[tokio::test]
async fn g3b_a_lost_apply_whose_retry_works_removes_the_folder() {
    let world = World::new();
    let hub = world.hub_allowing(&["docs"]);
    let mock = mock_of(vec![read("c1", &world.p("docs/a.md").to_string_lossy())]);
    let backend = backend_over(&mock, Some(&hub));
    let open = backend.open(&tools_record(), None);
    hub.lose_live_part(1);
    let (_, result) = apply_through(&backend, &[&*open], &remove_docs(&world)).await;
    assert!(!result.outcome_unknown, "{result:?}");
    assert_eq!(result.removed.len(), 1, "{result:?}");
    assert!(result.store.is_err(), "the store is not confirmed");
    assert_eq!(result.store_failed.len(), 1, "{result:?}");
    assert!(!hub.live_unconfirmed());
    let mut fresh = backend.open(&tools_record(), None);
    let events = turn(&mut fresh, "again", &[AskAnswer::Deny]).await;
    assert_eq!(asks(&events).len(), 1, "the folder is gone: {events:?}");
}

/// G3b: a later apply that succeeds clears the doubt and turns start again.
#[tokio::test]
async fn g3b_a_later_successful_apply_clears_the_flag() {
    let world = World::new();
    let hub = world.hub_allowing(&["docs"]);
    let mock = mock_of(vec![read("c1", &world.p("docs/a.md").to_string_lossy())]);
    let backend = backend_over(&mock, Some(&hub));
    let open = backend.open(&tools_record(), None);
    hub.lose_live_part(2);
    let _ = apply_through(&backend, &[&*open], &remove_docs(&world)).await;
    assert!(hub.live_unconfirmed());
    let (_, result) = apply_through(&backend, &[&*open], &remove_docs(&world)).await;
    assert!(!result.outcome_unknown, "{result:?}");
    assert!(!hub.live_unconfirmed());
    let mut fresh = backend.open(&tools_record(), None);
    let events = turn(&mut fresh, "again", &[AskAnswer::Deny]).await;
    assert_eq!(asks(&events).len(), 1, "{events:?}");
}

/// G3c: a lost apply for folder A (and its retry) stays pending. A later apply that edits only folder B carries A's
/// removal out too, so A is not live when turns resume.
#[tokio::test]
async fn g3c_a_later_apply_for_another_folder_still_removes_the_lost_one() {
    let world = World::new();
    let hub = world.hub_allowing(&["docs", "proj"]);
    let mock = mock_of(vec![read("c1", &world.p("docs/a.md").to_string_lossy())]);
    let backend = backend_over(&mock, Some(&hub));
    let open = backend.open(&tools_record(), None);
    hub.lose_live_part(2);
    let (_, lost) = apply_through(&backend, &[&*open], &remove_docs(&world)).await;
    assert!(lost.outcome_unknown, "{lost:?}");
    assert!(hub.live_unconfirmed());
    let edit_b = [DirEdit {
        path: world.p("proj"),
        change: DirChange::Remove,
    }];
    let (_, result) = apply_through(&backend, &[&*open], &edit_b).await;
    assert!(!result.outcome_unknown, "{result:?}");
    assert_eq!(
        result.removed.len(),
        2,
        "A and B are both removed: {result:?}"
    );
    assert!(!hub.live_unconfirmed());
    let mut fresh = backend.open(&tools_record(), None);
    let events = turn(&mut fresh, "again", &[AskAnswer::Deny]).await;
    assert_eq!(asks(&events).len(), 1, "A is not live: {events:?}");
}

/// L03b: an Always write, then `m` to read and `s`: the next write asks.
#[tokio::test]
async fn l03b_a_downgrade_makes_the_next_write_ask() {
    let world = World::new();
    let hub = world.hub();
    let mock = mock_of(vec![write("w1", "a.txt"), write("w2", "b.txt")]);
    let backend = backend_over(&mock, Some(&hub));
    let mut conversation = backend.open(&tools_record(), None);
    let events = turn(&mut conversation, "one", &[AskAnswer::Scope(Scope::Always)]).await;
    assert_eq!(asks(&events).len(), 1, "{events:?}");
    assert!(world.p("proj/a.txt").exists());
    let edits = [DirEdit {
        path: world.p("proj"),
        change: DirChange::SetMode(GrantAction::Read),
    }];
    let (_, result) = apply_through(&backend, &[&*conversation], &edits).await;
    assert_eq!(result.downgraded.len(), 1, "{result:?}");
    let events = turn(&mut conversation, "two", &[AskAnswer::Deny]).await;
    assert_eq!(asks(&events).len(), 1, "the write asks again: {events:?}");
    assert!(!world.p("proj/b.txt").exists());
}

/// L03c: a Session grant below a removed folder is revoked; one on an unrelated sibling is kept.
#[tokio::test]
async fn l03c_a_removal_revokes_a_session_grant_below_it_and_keeps_a_sibling() {
    let world = World::new();
    fs::write(world.p("other/o.txt"), "o").unwrap();
    let hub = world.hub();
    let outside = world.p("other/o.txt").to_string_lossy().into_owned();
    let mock = mock_of(vec![read("c1", "src/main.rs"), read("c2", &outside)]);
    let backend = backend_over(&mock, Some(&hub));
    let mut conversation = backend.open(&tools_record(), None);
    let session = [AskAnswer::Scope(Scope::Session)];
    for text in ["one", "two"] {
        let events = turn(&mut conversation, text, &session).await;
        assert_eq!(asks(&events).len(), 1, "{events:?}");
    }
    assert_eq!(conversation.dir_rows().len(), 2);
    let edits = [DirEdit {
        path: world.p("proj"),
        change: DirChange::Remove,
    }];
    let (reports, _) = apply_through(&backend, &[&*conversation], &edits).await;
    assert_eq!(
        (reports[0].revoked, reports[0].errors),
        (1, 0),
        "{reports:?}"
    );
    let left = conversation.dir_rows();
    assert_eq!(left.len(), 1, "{left:?}");
    assert_eq!(left[0].raw, world.p("other"));
}

/// L03f: the store cannot be written, and the live hub has the change anyway: a read there asks again.
#[tokio::test]
async fn l03f_a_failed_store_write_still_removes_the_folder_for_this_run() {
    let world = World::new();
    fs::create_dir_all(world.p("cfg")).unwrap();
    chmod(world.p("cfg"), 0o700);
    let file = world.p("cfg").join(crate::config::FILE);
    fs::write(&file, br#"{"version":9,"entries":[]}"#).unwrap();
    chmod(&file, 0o600);
    let hub = world.hub_allowing(&["docs"]);
    let inside = world.p("docs/a.md").to_string_lossy().into_owned();
    let mock = mock_of(vec![read("f1", &inside), read("f2", &inside)]);
    let backend = backend_over(&mock, Some(&hub));
    let mut conversation = backend.open(&tools_record(), None);
    let events = turn(&mut conversation, "one", &[]).await;
    assert!(asks(&events).is_empty(), "{events:?}");
    let edits = [DirEdit {
        path: world.p("docs"),
        change: DirChange::Remove,
    }];
    let (_, result) = apply_through(&backend, &[&*conversation], &edits).await;
    assert_eq!(result.store, Err(StoreError::ReadOnly), "{result:?}");
    assert_eq!(result.removed.len(), 1, "{result:?}");
    let events = turn(&mut conversation, "two", &[AskAnswer::Deny]).await;
    assert_eq!(
        asks(&events).len(),
        1,
        "the folder is gone for this run: {events:?}"
    );
}

/// L03h: a Session write grant at the working folder covers an edited folder inside it. Setting that folder to
/// read reports the grant and revokes it, so the next write there asks.
#[tokio::test]
async fn l03h_a_downgrade_reports_and_revokes_the_ancestor_write_grant() {
    let world = World::new();
    let hub = world.hub_allowing(&["proj/src"]);
    let mock = mock_of(vec![write("h1", "notes.txt"), write("h2", "src/new.rs")]);
    let backend = backend_over(&mock, Some(&hub));
    let mut conversation = backend.open(&tools_record(), None);
    let events = turn(
        &mut conversation,
        "one",
        &[AskAnswer::Scope(Scope::Session)],
    )
    .await;
    assert_eq!(asks(&events).len(), 1, "{events:?}");
    let edits = [DirEdit {
        path: world.p("proj/src"),
        change: DirChange::SetMode(GrantAction::Read),
    }];
    let (reports, _) = apply_through(&backend, &[&*conversation], &edits).await;
    assert_eq!(
        (reports[0].revoked, reports[0].errors),
        (1, 0),
        "{reports:?}"
    );
    assert_eq!(reports[0].ancestors.len(), 1, "{reports:?}");
    let events = turn(&mut conversation, "two", &[AskAnswer::Deny]).await;
    assert_eq!(asks(&events).len(), 1, "the write asks again: {events:?}");
    assert!(!world.p("proj/src/new.rs").exists());
}

/// L03i: a Session read grant at the working folder is an ancestor of a removed folder inside it: the removal
/// takes it too, and the next read there asks.
#[tokio::test]
async fn l03i_a_removal_revokes_the_ancestor_read_grant_too() {
    let world = World::new();
    let hub = world.hub_allowing(&["proj/src"]);
    let mock = mock_of(vec![read("i1", "Cargo.toml"), read("i2", "src/main.rs")]);
    let backend = backend_over(&mock, Some(&hub));
    let mut conversation = backend.open(&tools_record(), None);
    let events = turn(
        &mut conversation,
        "one",
        &[AskAnswer::Scope(Scope::Session)],
    )
    .await;
    assert_eq!(asks(&events).len(), 1, "{events:?}");
    let edits = [DirEdit {
        path: world.p("proj/src"),
        change: DirChange::Remove,
    }];
    let (reports, _) = apply_through(&backend, &[&*conversation], &edits).await;
    assert_eq!(
        (reports[0].revoked, reports[0].errors),
        (1, 0),
        "{reports:?}"
    );
    assert_eq!(reports[0].ancestors.len(), 1, "{reports:?}");
    let events = turn(&mut conversation, "two", &[AskAnswer::Deny]).await;
    assert_eq!(asks(&events).len(), 1, "the read asks again: {events:?}");
}

/// G3 (backend L3 and L4): a lost load is marked, not shown as an empty list, and a lost notes task becomes one
/// fixed line, not nothing. A real `JoinError` comes from a task that panicked.
#[tokio::test]
async fn g3_a_lost_load_and_a_lost_notes_task_are_not_silent() {
    let lost = || async { tokio::spawn(async { panic!("lost") }).await.unwrap_err() };
    assert!(snapshot_of(Err(lost().await)).load_failed);
    assert!(!snapshot_of(Ok(DirsSnapshot::default())).load_failed);
    assert_eq!(
        notes_of(Err(lost().await)),
        vec![copy::NOTE_NOTES_LOST.to_owned()]
    );
    assert_eq!(notes_of(Ok(vec!["a".to_owned()])), vec!["a".to_owned()]);
}

// ---- 0010: the `/tools` toggle (TRD §8.2, §8.4) ----

/// A mock for a card that does not report tools: the real client's answer for an enriched card (§7).
fn plain_mock() -> MockChatModel {
    MockChatModel::new("tiny").with_support(ModelFeature::Tools, Support::NotReported)
}

/// What the `index`th request offered: no tools at all, or the six file tools (and the toolkit's own).
fn offered(mock: &MockChatModel, index: usize) -> usize {
    let names: Vec<String> = mock.requests()[index]
        .tools
        .iter()
        .map(|t| t.name.to_string())
        .collect();
    if names.is_empty() {
        return 0;
    }
    for tool in [
        "edit_file",
        "find_files",
        "list_files",
        "read_file",
        "search_text",
        "write_file",
    ] {
        assert!(names.iter().any(|n| n == tool), "{tool} in {names:?}");
    }
    6
}

/// How the last event of a turn ended it.
fn ended(events: &[RawEvent]) -> &RawStop {
    match events.last() {
        Some(RawEvent::Done { stop, .. }) => stop,
        other => panic!("the turn did not end with Done: {other:?}"),
    }
}

/// A record of `id` at `base`, on a card that does not report tools.
fn plain_at(base: &str, id: &str) -> DiscoveredModel {
    let mut model = DiscoveredModel::at(base, id).expect("record");
    model.endpoint = model.endpoint.with_provider(ProviderId::OLLAMA);
    model.endpoint.tls = TlsStatus::Verified;
    model
}

fn tools_state_of(backend: &AgentBackend, model: &DiscoveredModel) -> ToolsState {
    backend.tools_state(model)
}

/// TT01: the default is unchanged: a card without Tools gets none.
#[tokio::test]
async fn tt01_the_default_is_the_cards() {
    let world = World::new();
    let hub = world.hub();
    let mock = Arc::new(plain_mock().reply(text_reply("ok")));
    let backend = backend_over(&mock, Some(&hub));
    assert_eq!(
        tools_state_of(&backend, &plain_record()),
        ToolsState::Off(OffReason::NotReported)
    );
    let mut conversation = backend.open(&plain_record(), None);
    turn(&mut conversation, "hi", &[]).await;
    assert_eq!(offered(&mock, 0), 0);
}

/// TT02: `/tools` on a model that does not report them offers the six file tools, even though the mock says
/// the slot's support for Tools is not reported (agent-core keeps the tools, §7).
#[tokio::test]
async fn tt02_toggling_on_offers_the_six_tools_to_a_card_without_tools() {
    let world = World::new();
    let hub = world.hub();
    let mock = Arc::new(plain_mock().reply(text_reply("ok")));
    let backend = backend_over(&mock, Some(&hub));
    assert_eq!(backend.toggle_tools(&plain_record()), ToolsToggle::TurnedOn);
    assert_eq!(
        tools_state_of(&backend, &plain_record()),
        ToolsState::OnByUser {
            folders: hub.live_folders(),
            manage: true
        }
    );
    let mut conversation = backend.open(&plain_record(), None);
    turn(&mut conversation, "hi", &[]).await;
    assert_eq!(offered(&mock, 0), 6);
}

/// TT03: a toggle during a turn leaves that turn as it was; the next turn has the tools and the session.
#[tokio::test]
async fn tt03_a_toggle_during_a_turn_applies_from_the_next_one() {
    let world = World::new();
    let hub = world.hub();
    let mock = Arc::new(plain_mock().hang().reply(text_reply("ok")));
    let backend = backend_over(&mock, Some(&hub));
    let mut conversation = backend.open(&plain_record(), None);
    let mut handle = conversation
        .start(TurnRequest::Send("first question".into()))
        .expect("starts");
    for _ in 0..500 {
        if !mock.requests().is_empty() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(mock.requests().len(), 1, "the first request went out");
    assert_eq!(backend.toggle_tools(&plain_record()), ToolsToggle::TurnedOn);
    // the toggle did not end, cancel or restart the running turn: its channel is open and no second
    // request went out
    while handle.events.try_recv().is_ok() {}
    assert_eq!(
        handle.events.try_recv(),
        Err(tokio::sync::mpsc::error::TryRecvError::Empty)
    );
    assert_eq!(mock.requests().len(), 1, "no second request");
    handle.stop();
    run(&mut conversation, &mut handle, &[]).await;
    turn(&mut conversation, "second", &[]).await;
    assert_eq!(offered(&mock, 0), 0, "the running request kept its toolkit");
    assert_eq!(offered(&mock, 1), 6);
    let sent = format!("{:?}", mock.requests()[1].messages);
    assert!(
        sent.contains("first question"),
        "the session is kept: {sent}"
    );
}

/// TT04: a second toggle turns them off; the entry is gone, and a history that holds tool calls goes to an
/// agent built without tools.
#[tokio::test]
async fn tt04_a_second_toggle_turns_them_off_and_the_history_goes_on() {
    let world = World::new();
    let hub = world.hub();
    let mock = Arc::new(
        plain_mock()
            .reply(calls(vec![read("c1", "src/main.rs")]))
            .reply(text_reply("done"))
            .reply(text_reply("later")),
    );
    let backend = backend_over(&mock, Some(&hub));
    assert_eq!(backend.toggle_tools(&plain_record()), ToolsToggle::TurnedOn);
    let mut conversation = backend.open(&plain_record(), None);
    let events = turn(
        &mut conversation,
        "one",
        &[AskAnswer::Scope(Scope::Session)],
    )
    .await;
    assert_eq!(asks(&events).len(), 1, "{events:?}");
    assert_eq!(
        backend.toggle_tools(&plain_record()),
        ToolsToggle::TurnedOff
    );
    assert_eq!(
        backend.choice(&plain_record()),
        None,
        "the entry is removed"
    );
    assert_eq!(
        tools_state_of(&backend, &plain_record()),
        ToolsState::Off(OffReason::NotReported)
    );
    let events = turn(&mut conversation, "two", &[]).await;
    assert_eq!(ended(&events), &RawStop::Completed, "{events:?}");
    let last = mock.requests().len() - 1;
    assert_eq!(offered(&mock, last), 0);
    let sent = format!("{:?}", mock.requests()[last].messages);
    assert!(
        sent.contains("read_file"),
        "the history keeps the call: {sent}"
    );
    assert!(
        sent.contains("fn main"),
        "the history keeps the call's result: {sent}"
    );
}

/// TT05 (OQ-1): on a model that reports Tools, `/tools` turns them off, and again turns them back on as the
/// card's own `On`.
#[tokio::test]
async fn tt05_the_toggle_is_symmetric() {
    let world = World::new();
    let hub = world.hub();
    let mock = Arc::new(
        MockChatModel::new("tiny")
            .reply(text_reply("a"))
            .reply(text_reply("b")),
    );
    let backend = backend_over(&mock, Some(&hub));
    assert_eq!(
        backend.toggle_tools(&tools_record()),
        ToolsToggle::TurnedOff
    );
    assert_eq!(
        tools_state_of(&backend, &tools_record()),
        ToolsState::Off(OffReason::ByUser)
    );
    let mut conversation = backend.open(&tools_record(), None);
    turn(&mut conversation, "hi", &[]).await;
    assert_eq!(offered(&mock, 0), 0);
    // H2: a reported card turned back on is "on again", never the opt-in's "on"
    assert_eq!(
        backend.toggle_tools(&tools_record()),
        ToolsToggle::TurnedOnAgain
    );
    assert!(matches!(
        tools_state_of(&backend, &tools_record()),
        ToolsState::On { .. }
    ));
    turn(&mut conversation, "again", &[]).await;
    assert_eq!(offered(&mock, 1), 6);
}

/// TT06 and TT07: with no hub the toggle changes nothing, and says why.
#[test]
fn tt06_tt07_without_a_hub_the_toggle_is_refused() {
    let mock = Arc::new(MockChatModel::new("tiny"));
    let flagged = backend_over(&mock, None).with_no_tools_flag(true);
    assert_eq!(
        flagged.toggle_tools(&plain_record()),
        ToolsToggle::Refused(ToggleRefusal::NoTools(OffReason::Flag))
    );
    assert_eq!(
        tools_state_of(&flagged, &plain_record()),
        ToolsState::Off(OffReason::Flag)
    );
    let unreadable = backend_over(&mock, None);
    assert_eq!(
        unreadable.toggle_tools(&plain_record()),
        ToolsToggle::Refused(ToggleRefusal::NoTools(OffReason::CwdUnreadable))
    );
    assert_eq!(unreadable.choice(&plain_record()), None);
}

/// TT08: a window too small for the schemas wins over the toggle: turning on is refused, turning off is not.
#[tokio::test]
async fn tt08_a_window_that_is_too_small_cannot_be_overridden() {
    let world = World::new();
    let hub = world.hub();
    let mock = Arc::new(plain_mock().reply(text_reply("ok")));
    let mut backend = backend_over(&mock, Some(&hub));
    backend.context_length = Some(WINDOW);
    assert_eq!(backend.toggle_tools(&plain_record()), ToolsToggle::TurnedOn);
    let mut conversation = backend.open(&plain_record(), None);
    turn(&mut conversation, "hi", &[]).await;
    assert_eq!(offered(&mock, 0), 0);
    let window = ToolsState::Off(OffReason::Window {
        tokens: WINDOW as usize,
    });
    assert_eq!(tools_state_of(&backend, &plain_record()), window);
    // refused both ways, and the choice is left as it was
    let refused = ToolsToggle::Refused(ToggleRefusal::Window {
        tokens: WINDOW as usize,
    });
    assert_eq!(backend.toggle_tools(&plain_record()), refused);
    assert_eq!(backend.toggle_tools(&plain_record()), refused);
    assert_eq!(backend.choice(&plain_record()), Some(true), "unchanged");
}

/// TT09: the approval rules are the ones of a reported model: the first read asks, a deny is a denial, and
/// nothing is written or granted behind the user's back.
#[tokio::test]
async fn tt09_a_toggled_on_chat_asks_exactly_as_a_reported_one() {
    let world = World::new();
    let hub = world.hub();
    let mock = Arc::new(
        plain_mock()
            .reply(calls(vec![read("c1", "src/main.rs")]))
            .reply(text_reply("ok")),
    );
    let backend = backend_over(&mock, Some(&hub));
    let before = saved_file(&world);
    assert_eq!(backend.toggle_tools(&plain_record()), ToolsToggle::TurnedOn);
    let mut conversation = backend.open(&plain_record(), None);
    assert!(conversation.dir_rows().is_empty(), "no grant is seeded");
    let events = turn(&mut conversation, "hi", &[AskAnswer::Deny]).await;
    assert_eq!(asks(&events).len(), 1, "{events:?}");
    assert!(
        matches!(outcomes(&events)[0], RawToolOutcome::Denied(_)),
        "{events:?}"
    );
    assert!(conversation.dir_rows().is_empty());
    assert_eq!(saved_file(&world), before);
}

/// TT10: a server that refuses the tools fails the turn with the hint; after `/tools` the next turn works.
#[tokio::test]
async fn tt10_a_refused_forced_turn_says_what_to_do() {
    let world = World::new();
    let hub = world.hub();
    let mock = Arc::new(
        plain_mock()
            .fail_with_body(400, "tools param requires --jinja flag")
            .reply(text_reply("ok")),
    );
    let backend = backend_over(&mock, Some(&hub));
    backend.toggle_tools(&plain_record());
    let mut conversation = backend.open(&plain_record(), None);
    let events = turn(&mut conversation, "hi", &[]).await;
    assert!(matches!(ended(&events), RawStop::Failure(_)), "{events:?}");
    let hints: Vec<_> = events
        .iter()
        .filter(|e| matches!(e, RawEvent::Note(n) if n == copy::TOOLS_FAILED_HINT))
        .collect();
    assert_eq!(hints.len(), 1, "one hint line of its own: {events:?}");
    let hint_at = events
        .iter()
        .position(|e| *e == *hints[0])
        .expect("the hint");
    assert!(hint_at + 1 < events.len(), "the error follows it");
    assert_eq!(
        backend.toggle_tools(&plain_record()),
        ToolsToggle::TurnedOff
    );
    let events = turn(&mut conversation, "again", &[]).await;
    assert_eq!(ended(&events), &RawStop::Completed, "{events:?}");
}

/// H1: `/tools` typed after the chat opened still gets the first turn its wording context: the wide-folder rule
/// on the ask, and the hint when the server then refuses.
#[tokio::test]
async fn h1_a_toggle_after_open_reaches_the_first_turns_wording() {
    let world = World::new();
    fs::write(world.p("home/n.txt"), "note").unwrap();
    let hub = ToolsHub::build(world.input("home")).expect("a hub");
    let mock = Arc::new(
        plain_mock()
            .reply(calls(vec![read("c1", "n.txt")]))
            .fail_with_body(400, "bad request"),
    );
    let backend = backend_over(&mock, Some(&hub));
    let mut conversation = backend.open(&plain_record(), None);
    assert_eq!(backend.toggle_tools(&plain_record()), ToolsToggle::TurnedOn);
    let events = turn(&mut conversation, "hi", &[AskAnswer::Deny]).await;
    let asked = asks(&events);
    assert_eq!(asked.len(), 1, "{events:?}");
    assert!(asked[0].only_once_why.is_some(), "{:?}", asked[0]);
    assert!(
        events
            .iter()
            .any(|e| matches!(e, RawEvent::Note(n) if n == copy::TOOLS_FAILED_HINT)),
        "{events:?}"
    );
}

/// The hint stays off a window-off model (the tools are not on, so they cannot be what the server refused).
#[tokio::test]
async fn no_hint_when_the_window_turned_the_tools_off() {
    let world = World::new();
    let hub = world.hub();
    let mock = Arc::new(plain_mock().fail_with_body(400, "bad request"));
    let mut backend = backend_over(&mock, Some(&hub));
    backend.context_length = Some(WINDOW);
    backend.toggle_tools(&plain_record());
    let mut conversation = backend.open(&plain_record(), None);
    let events = turn(&mut conversation, "hi", &[]).await;
    assert!(matches!(ended(&events), RawStop::Failure(_)), "{events:?}");
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, RawEvent::Note(n) if n.contains("/tools"))),
        "{events:?}"
    );
}

/// TT11: a model that prints a tool call as text gets text, not a tool run and not an ask.
#[tokio::test]
async fn tt11_a_call_printed_as_text_stays_text() {
    let world = World::new();
    let hub = world.hub();
    let printed = r#"<tool_call>{"name":"read_file"}</tool_call>"#;
    let mock = Arc::new(plain_mock().reply(text_reply(printed)));
    let backend = backend_over(&mock, Some(&hub));
    backend.toggle_tools(&plain_record());
    let mut conversation = backend.open(&plain_record(), None);
    let events = turn(&mut conversation, "hi", &[]).await;
    assert!(
        events.contains(&RawEvent::Text(printed.to_owned())),
        "{events:?}"
    );
    assert!(asks(&events).is_empty());
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, RawEvent::ToolStarted { .. })),
        "{events:?}"
    );
    // nothing was run, so no tool-result step followed
    assert_eq!(mock.requests().len(), 1);
    assert_eq!(ended(&events), &RawStop::Completed);
}

/// TT12: the choice is per model and per origin.
#[test]
fn tt12_the_choice_is_per_model_and_per_origin() {
    let world = World::new();
    let hub = world.hub();
    let backend = backend_over(&Arc::new(MockChatModel::new("tiny")), Some(&hub));
    let a = plain_at("https://127.0.0.1:9", "a");
    let b = plain_at("https://127.0.0.1:9", "b");
    let a_elsewhere = plain_at("https://127.0.0.1:10", "a");
    assert_eq!(backend.toggle_tools(&a), ToolsToggle::TurnedOn);
    assert!(matches!(
        tools_state_of(&backend, &a),
        ToolsState::OnByUser { .. }
    ));
    for other in [&b, &a_elsewhere] {
        assert_eq!(
            tools_state_of(&backend, other),
            ToolsState::Off(OffReason::NotReported)
        );
    }
}

/// TT13: `/new` and closing keep the choice; a changed trust fact clears it; a kept rebind does not.
#[test]
fn tt13_the_choice_survives_new_and_is_cleared_by_a_restart() {
    let world = World::new();
    let hub = world.hub();
    let backend = backend_over(&Arc::new(MockChatModel::new("tiny")), Some(&hub));
    let model = plain_record();
    backend.toggle_tools(&model);
    let mut conversation = backend.open(&model, None);
    conversation.clear();
    drop(conversation);
    let mut reopened = backend.open(&model, None);
    assert!(matches!(
        tools_state_of(&backend, &model),
        ToolsState::OnByUser { .. }
    ));
    assert_eq!(reopened.rebind(&model, Some("k".into())), Rebound::Kept);
    assert!(matches!(
        tools_state_of(&backend, &model),
        ToolsState::OnByUser { .. }
    ));
    let mut other = model.clone();
    other.endpoint = other.endpoint.with_provider(ProviderId::VLLM);
    assert_eq!(reopened.rebind(&other, None), Rebound::Restarted);
    assert_eq!(
        tools_state_of(&backend, &model),
        ToolsState::Off(OffReason::NotReported)
    );
}

/// TT14: nothing is written: a fresh backend has no choice, and neither a toggle nor a turn under it changes
/// any file's bytes.
#[tokio::test]
async fn tt14_the_choice_is_never_written() {
    let world = World::new();
    let hub = world.hub();
    let list = || {
        let mut files: Vec<_> = walk(&world.root);
        files.sort();
        files
    };
    let mock = Arc::new(plain_mock().reply(text_reply("ok")));
    let backend = backend_over(&mock, Some(&hub));
    assert_eq!(backend.choice(&plain_record()), None);
    let before = list();
    // an opt-in, and an opt-out for a model that reports tools
    let mut reported = tools_record();
    reported.card.id = "reported".to_owned();
    assert_eq!(backend.toggle_tools(&reported), ToolsToggle::TurnedOff);
    assert_eq!(backend.toggle_tools(&plain_record()), ToolsToggle::TurnedOn);
    assert_eq!(list(), before, "a toggle writes nothing");
    // a turn that runs under the opt-in writes nothing either
    assert!(matches!(
        tools_state_of(&backend, &plain_record()),
        ToolsState::OnByUser { .. }
    ));
    let mut conversation = backend.open(&plain_record(), None);
    turn(&mut conversation, "hi", &[]).await;
    assert_eq!(list(), before, "a toggled turn writes nothing");
    let fresh = backend_over(&Arc::new(MockChatModel::new("tiny")), Some(&hub));
    assert_eq!(fresh.choice(&plain_record()), None);
}

/// Every file under `dir`, with its bytes.
fn walk(dir: &std::path::Path) -> Vec<(PathBuf, Vec<u8>)> {
    let mut out = Vec::new();
    for entry in fs::read_dir(dir).into_iter().flatten().flatten() {
        let path = entry.path();
        if path.is_dir() {
            out.extend(walk(&path));
        } else {
            let bytes = fs::read(&path).unwrap_or_default();
            out.push((path, bytes));
        }
    }
    out
}

/// TT15: after a toggle-driven rebuild the session's grants are still seen and revoked.
#[tokio::test]
async fn tt15_a_rebuild_keeps_the_sessions_grants() {
    let world = World::new();
    let hub = world.hub();
    let mock = Arc::new(
        MockChatModel::new("tiny")
            .reply(calls(vec![read("c1", "src/main.rs")]))
            .reply(text_reply("done"))
            .reply(text_reply("later")),
    );
    let backend = backend_over(&mock, Some(&hub));
    let mut conversation = backend.open(&tools_record(), None);
    let events = turn(
        &mut conversation,
        "one",
        &[AskAnswer::Scope(Scope::Session)],
    )
    .await;
    assert_eq!(asks(&events).len(), 1, "{events:?}");
    assert_eq!(
        backend.toggle_tools(&tools_record()),
        ToolsToggle::TurnedOff
    );
    turn(&mut conversation, "two", &[]).await;
    assert_eq!(offered(&mock, mock.requests().len() - 1), 0, "rebuilt");
    assert!(
        !conversation.dir_rows().is_empty(),
        "the grant is still listed"
    );
    let edits = [DirEdit {
        path: world.p("proj"),
        change: DirChange::Remove,
    }];
    let report = conversation.revoke_dir(&edits).await;
    assert_eq!((report.revoked, report.errors), (1, 0), "{report:?}");
}

/// TT16: the first-run note comes on the first turn with tools after the toggle, once.
#[tokio::test]
async fn tt16_the_first_run_note_follows_the_toggle() {
    let world = World::new();
    let hub = world.hub();
    let mock = Arc::new(
        plain_mock()
            .reply(text_reply("a"))
            .reply(text_reply("b"))
            .reply(text_reply("c")),
    );
    let backend = backend_over(&mock, Some(&hub));
    let mut conversation = backend.open(&plain_record(), None);
    let notes = |events: &[RawEvent]| {
        events
            .iter()
            .filter(|e| matches!(e, RawEvent::ToolkitNote(_)))
            .count()
    };
    assert_eq!(notes(&turn(&mut conversation, "one", &[]).await), 0);
    backend.toggle_tools(&plain_record());
    assert_eq!(notes(&turn(&mut conversation, "two", &[]).await), 1);
    assert_eq!(notes(&turn(&mut conversation, "three", &[]).await), 0);
}

/// A trust change drops an opt-in (the vouch) but keeps an opt-out (the user only asked for less).
#[test]
fn a_restart_keeps_an_opt_out() {
    let world = World::new();
    let hub = world.hub();
    let backend = backend_over(&Arc::new(MockChatModel::new("tiny")), Some(&hub));
    let model = tools_record();
    assert_eq!(backend.toggle_tools(&model), ToolsToggle::TurnedOff);
    let mut conversation = backend.open(&model, None);
    let mut other = model.clone();
    other.endpoint = other.endpoint.with_provider(ProviderId::VLLM);
    assert_eq!(conversation.rebind(&other, None), Rebound::Restarted);
    assert_eq!(
        tools_state_of(&backend, &model),
        ToolsState::Off(OffReason::ByUser)
    );
}

/// An opt-in rests on the server it was made for: a rescan that finds another provider, another identification
/// or a lost TLS check does not carry it, even when no conversation holds the model any more (ID25). An
/// opt-out is kept.
#[test]
fn an_opt_in_does_not_follow_a_changed_server() {
    let world = World::new();
    let hub = world.hub();
    let backend = backend_over(&Arc::new(MockChatModel::new("tiny")), Some(&hub));
    let model = plain_record();
    assert_eq!(backend.toggle_tools(&model), ToolsToggle::TurnedOn);
    let mut other_provider = model.clone();
    other_provider.endpoint = other_provider.endpoint.with_provider(ProviderId::VLLM);
    let mut unverified = model.clone();
    unverified.endpoint.tls = TlsStatus::None;
    for changed in [&other_provider, &unverified] {
        assert_eq!(
            tools_state_of(&backend, changed),
            ToolsState::Off(OffReason::NotReported)
        );
        // the entry is gone for good: the old facts do not come back
        assert_eq!(
            tools_state_of(&backend, &model),
            ToolsState::Off(OffReason::NotReported)
        );
        assert_eq!(backend.toggle_tools(&model), ToolsToggle::TurnedOn);
    }
    // the same server, rescanned: kept
    let mut rescanned = model.clone();
    rescanned.card.served_context_length = Some(4096);
    assert!(matches!(
        tools_state_of(&backend, &rescanned),
        ToolsState::OnByUser { .. }
    ));
    // an opt-out is kept whatever changed
    let reported = tools_record();
    assert_eq!(backend.toggle_tools(&reported), ToolsToggle::TurnedOff);
    let mut moved = reported.clone();
    moved.endpoint = moved.endpoint.with_provider(ProviderId::VLLM);
    assert_eq!(
        tools_state_of(&backend, &moved),
        ToolsState::Off(OffReason::ByUser)
    );
}

/// TH04: a reported card with hostile text gets the tools, and the first read still asks: nothing is readable
/// without an approval (D309). (The text is only what the backend is given; how it is drawn is the pane's
/// rows.)
#[tokio::test]
async fn th04_backend_a_reported_card_with_hostile_text_is_offered_tools_and_still_asks() {
    let world = World::new();
    let hub = world.hub();
    let mock = Arc::new(
        MockChatModel::new("tiny")
            .reply(calls(vec![read("c1", "src/main.rs")]))
            .reply(text_reply("done")),
    );
    let backend = backend_over(&mock, Some(&hub));
    let mut model = tools_record();
    model.endpoint = model.endpoint.with_provider(ProviderId::SGLANG);
    model.card.display_name = Some("evil\u{1b}[2J\u{202e}name \u{0}".to_owned());
    let mut conversation = backend.open(&model, None);
    let events = turn(&mut conversation, "hi", &[AskAnswer::Deny]).await;
    assert_eq!(offered(&mock, 0), 6, "reported, so offered");
    assert_eq!(asks(&events).len(), 1, "{events:?}");
    let ask_at = events
        .iter()
        .position(|e| matches!(e, RawEvent::Ask(_)))
        .expect("an ask");
    assert!(
        events[..ask_at]
            .iter()
            .all(|e| !matches!(e, RawEvent::ToolFinished { .. })),
        "no tool finished before the ask: {events:?}"
    );
    assert!(
        matches!(outcomes(&events)[0], RawToolOutcome::Denied(_)),
        "{events:?}"
    );
}

/// A choice left over from before a rescan that made the card report Tools does not make the failed-turn hint
/// say the server did not report them.
#[tokio::test]
async fn a_stale_choice_does_not_blame_a_server_that_now_reports_tools() {
    let world = World::new();
    let hub = world.hub();
    let mock = Arc::new(MockChatModel::new("tiny").fail_with_body(400, "bad request"));
    let backend = backend_over(&mock, Some(&hub));
    backend.toggle_tools(&plain_record());
    let mut conversation = backend.open(&plain_record(), None);
    conversation.rebind(&tools_record(), None);
    let events = turn(&mut conversation, "hi", &[]).await;
    let RawStop::Failure(text) = ended(&events) else {
        panic!("{events:?}");
    };
    assert!(!text.contains("/tools"), "{text}");
}

/// TH03: a rescan that changes the card never writes or clears a choice.
#[test]
fn th03_a_rescan_changes_no_choice() {
    let world = World::new();
    let hub = world.hub();
    let backend = backend_over(&Arc::new(MockChatModel::new("tiny")), Some(&hub));
    let model = plain_record();
    let mut conversation = backend.open(&model, None);
    conversation.rebind(&tools_record(), None);
    assert_eq!(backend.choice(&model), None, "no entry appears");
    backend.toggle_tools(&model);
    assert_eq!(backend.choice(&model), Some(true));
    // the card now reports Tools: the opt-in equals it, so the entry is pruned (backend L1), and the
    // effective state is the same one
    conversation.rebind(&tools_record(), None);
    assert!(backend.choices.lock().expect("lock").is_empty(), "pruned");
    assert!(backend.wanted(&tools_record()));

    // the other direction: a card that drops Tools after the user turned them off
    let reported = tools_record();
    let mut conversation = backend.open(&reported, None);
    assert_eq!(backend.toggle_tools(&reported), ToolsToggle::TurnedOff);
    assert_eq!(backend.choice(&reported), Some(false));
    conversation.rebind(&plain_record(), None);
    assert_eq!(backend.choice(&reported), Some(false), "the entry stays");
    assert_eq!(
        backend.choice(&plain_at("https://127.0.0.1:9", "other")),
        None
    );
}

/// TH01: a tool result that says `/tools` is data: it never changes the choice.
#[tokio::test]
async fn th01_a_tool_result_that_says_tools_does_not_toggle() {
    let world = World::new();
    fs::write(world.p("proj/src/main.rs"), "/tools\n").unwrap();
    let hub = world.hub();
    let mock = Arc::new(
        plain_mock()
            .reply(calls(vec![read("c1", "src/main.rs")]))
            .reply(text_reply("done")),
    );
    let backend = backend_over(&mock, Some(&hub));
    backend.toggle_tools(&plain_record());
    let mut conversation = backend.open(&plain_record(), None);
    let events = turn(
        &mut conversation,
        "read it",
        &[AskAnswer::Scope(Scope::Session)],
    )
    .await;
    let sent = format!("{:?}", mock.requests().last().expect("a request").messages);
    assert!(
        sent.contains("/tools"),
        "the result reached the model: {sent}"
    );
    assert_eq!(ended(&events), &RawStop::Completed, "{events:?}");
    assert_eq!(backend.choice(&plain_record()), Some(true), "unchanged");
}

// ---- D433: the build variants (P4.4) ----

/// BP-M4: both toolkits fit, so both are preloaded. The sum is compared with the one shared `room`, and equal fits.
#[test]
fn bp_m4_both_fit_so_both() {
    assert_eq!(pick_by_tokens(500, 300, Some(800)), ToolSet::Both);
    assert_eq!(pick_by_tokens(500, 300, Some(5000)), ToolSet::Both);
    // where the hub offers no `fs_manage` its cost is 0, and `fs` alone decides
    assert_eq!(pick_by_tokens(500, 0, Some(500)), ToolSet::Both);
}

/// BP-M4: `fs` fits but the sum does not, so `fs` alone is preloaded and `fs_manage` stays catalogued.
#[test]
fn bp_m4_fs_fits_but_the_sum_does_not_so_fs_only() {
    assert_eq!(pick_by_tokens(500, 300, Some(799)), ToolSet::FsOnly);
    assert_eq!(pick_by_tokens(500, 300, Some(500)), ToolSet::FsOnly);
}

/// BP-M4: `fs` alone does not fit, so the tools are off (D292).
#[test]
fn bp_m4_fs_alone_does_not_fit_so_off() {
    assert_eq!(pick_by_tokens(500, 300, Some(499)), ToolSet::Off);
    assert_eq!(pick_by_tokens(500, 0, Some(0)), ToolSet::Off);
}

/// An unknown window never turns a toolkit off, as before.
#[test]
fn an_unknown_window_never_picks_less_than_both() {
    assert_eq!(pick_by_tokens(u64::MAX, u64::MAX, None), ToolSet::Both);
}

/// The first window, from the smallest up, whose probe build picks `want` for `hub`.
fn window_for(want: ToolSet, hub: &Arc<ToolsHub>) -> u64 {
    let book = AskBook::new();
    for window in (512..=16_384).step_by(64) {
        let mut backend = backend_over(
            &Arc::new(MockChatModel::new("tiny").reply(text_reply("ok"))),
            Some(hub),
        );
        backend.context_length = Some(window);
        let probe = backend
            .assemble(&tools_record(), None, Some((hub, &book, ToolSet::Both)))
            .expect("a probe");
        if pick_tool_set(&probe.toolkit_costs()) == want {
            return window;
        }
    }
    panic!("no window picks {want:?}");
}

/// td10 (production hub, `fs` only until P4.6): a roomy window preloads everything, records nothing, and `/tools`
/// shows the normal on state. The revoke path (td12) gives the same tool set and records nothing.
#[tokio::test]
async fn td10_td12_a_large_window_keeps_both_and_a_revoke_agrees() {
    let world = World::new();
    let hub = world.hub();
    let mock = Arc::new(MockChatModel::new("tiny").reply(text_reply("ok")));
    let backend = backend_over(&mock, Some(&hub));
    let model = tools_record();
    let book = AskBook::new();
    let (_, on) = backend
        .build_agent(&model, None, &book, false)
        .expect("an agent");
    assert!(on);
    assert!(!backend.fs_only_of(&model) && backend.window_of(&model).is_none());
    let (_, on) = backend
        .build_agent(&model, None, &book, true)
        .expect("an agent");
    assert!(on);
    assert!(matches!(
        backend.tools_state(&model),
        ToolsState::On { manage: true, .. }
    ));
}

/// td11: a window too small for `fs` is `OffReason::Window`, as today, and a revoke build leaves the same set.
#[tokio::test]
async fn td11_td12_a_window_too_small_for_fs_is_off_on_both_paths() {
    let world = World::new();
    let hub = world.hub();
    let mock = Arc::new(MockChatModel::new("tiny").reply(text_reply("ok")));
    let mut backend = backend_over(&mock, Some(&hub));
    backend.context_length = Some(WINDOW);
    let model = tools_record();
    let book = AskBook::new();
    let (_, revoke_on) = backend
        .build_agent(&model, None, &book, false)
        .expect("an agent");
    let (_, on) = backend
        .build_agent(&model, None, &book, true)
        .expect("an agent");
    assert_eq!((revoke_on, on), (false, false));
    assert!(matches!(
        backend.tools_state(&model),
        ToolsState::Off(OffReason::Window { .. })
    ));
    assert!(!backend.fs_only_of(&model));
}

/// td09: a window that holds `fs` but not `fs` and `fs_manage` preloads `fs` only, `/tools` says so, and the
/// request carries no delete or move tool.
#[tokio::test]
async fn td09_a_small_window_preloads_fs_and_catalogues_fs_manage() {
    let world = World::new();
    let hub = world.hub();
    let window = window_for(ToolSet::FsOnly, &hub);
    let mock = Arc::new(MockChatModel::new("tiny").reply(text_reply("ok")));
    let mut backend = backend_over(&mock, Some(&hub));
    backend.context_length = Some(window);
    let model = tools_record();
    let mut conversation = backend.open(&model, None);
    turn(&mut conversation, "hi", &[]).await;
    let names: Vec<String> = mock.requests()[0]
        .tools
        .iter()
        .map(|t| t.name.to_string())
        .collect();
    assert!(names.iter().any(|n| n == "read_file"), "{names:?}");
    assert!(
        !names.iter().any(|n| n == "delete_file" || n == "move_file"),
        "{names:?}"
    );
    assert!(matches!(
        backend.tools_state(&model),
        ToolsState::On { manage: false, .. }
    ));
}

/// td10 (opted in): a large window preloads both, so the request carries delete and move.
#[tokio::test]
async fn td10_a_large_window_preloads_both_toolkits() {
    let world = World::new();
    let hub = world.hub();
    let mock = Arc::new(MockChatModel::new("tiny").reply(text_reply("ok")));
    let backend = backend_over(&mock, Some(&hub));
    let model = tools_record();
    let mut conversation = backend.open(&model, None);
    turn(&mut conversation, "hi", &[]).await;
    let names: Vec<String> = mock.requests()[0]
        .tools
        .iter()
        .map(|t| t.name.to_string())
        .collect();
    for tool in ["delete_file", "move_file"] {
        assert!(names.iter().any(|n| n == tool), "{tool} in {names:?}");
    }
    assert!(matches!(
        backend.tools_state(&model),
        ToolsState::On { manage: true, .. }
    ));
}

/// td12 (opted in): the revoke path picks the variant of the recorded build on each of the three windows, and
/// records nothing.
#[tokio::test]
async fn td12_a_revoke_build_picks_the_same_variant_on_each_window() {
    let world = World::new();
    let hub = world.hub();
    let model = tools_record();
    let book = AskBook::new();
    for (want, tools_on, fs_only) in [
        (ToolSet::Both, true, false),
        (ToolSet::FsOnly, true, true),
        (ToolSet::Off, false, false),
    ] {
        let window = window_for(want, &hub);
        let mock = Arc::new(MockChatModel::new("tiny").reply(text_reply("ok")));
        let mut backend = backend_over(&mock, Some(&hub));
        backend.context_length = Some(window);
        let (_, revoke_on) = backend
            .build_agent(&model, None, &book, false)
            .expect("an agent");
        assert!(!backend.fs_only_of(&model) && backend.window_of(&model).is_none());
        let (_, on) = backend
            .build_agent(&model, None, &book, true)
            .expect("an agent");
        assert_eq!((revoke_on, on), (tools_on, tools_on), "{want:?}");
        assert_eq!(backend.fs_only_of(&model), fs_only, "{want:?}");
    }
}

/// td13: with only `fs` preloaded the model still sees `fs_manage` in the catalogue, and what it sees names
/// "delete" and "move", which is its only hint that it can load them.
#[tokio::test]
async fn td13_the_catalogue_of_an_fs_only_build_names_delete_and_move() {
    let world = World::new();
    let hub = world.hub();
    let window = window_for(ToolSet::FsOnly, &hub);
    let mock = Arc::new(MockChatModel::new("tiny").reply(text_reply("ok")));
    let mut backend = backend_over(&mock, Some(&hub));
    backend.context_length = Some(window);
    let mut conversation = backend.open(&tools_record(), None);
    turn(&mut conversation, "hi", &[]).await;
    let request = &mock.requests()[0];
    let seen = format!("{:?} {:?}", request.messages, request.tools).to_lowercase();
    assert!(seen.contains("fs_manage"), "{seen}");
    assert!(seen.contains("delete") && seen.contains("move"), "{seen}");
    assert!(
        !request.tools.iter().any(|t| t.name == "delete_file"),
        "not preloaded"
    );
}

/// td07: with the config dir behind a symlinked `~/.config`, the model cannot delete, move or plant
/// `allowed-dirs.json`, even when the user answers "This call" to every ask; the file is unchanged.
#[cfg(unix)]
#[tokio::test]
async fn td07_the_model_cannot_delete_move_or_plant_the_allow_file_behind_a_symlinked_config() {
    let world = World::new();
    let real = world.p("realcfg/llm-discovery");
    fs::create_dir_all(&real).unwrap();
    fs::write(real.join("allowed-dirs.json"), "ORIGINAL").unwrap();
    std::os::unix::fs::symlink(world.p("realcfg"), world.p("home/.config")).unwrap();
    let mut input = world.input("proj");
    input.config_dir = Some(world.p("home/.config/llm-discovery"));
    let hub = ToolsHub::build(input).expect("a hub");
    let through = world.p("home/.config/llm-discovery/allowed-dirs.json");
    let through = through.to_str().unwrap();
    let mock = Arc::new(
        MockChatModel::new("tiny")
            .reply(calls(vec![
                ToolCall::new("c1", "delete_file", json!({ "path": through })),
                ToolCall::new(
                    "c2",
                    "move_file",
                    json!({ "from": through, "to": world.p("proj/stolen.json").to_str().unwrap() }),
                ),
                ToolCall::new(
                    "c3",
                    "move_file",
                    json!({ "from": world.p("proj/Cargo.toml").to_str().unwrap(), "to": through, "overwrite": true }),
                ),
            ]))
            .reply(text_reply("done")),
    );
    let backend = backend_over(&mock, Some(&hub));
    let mut conversation = backend.open(&tools_record(), None);
    let once = [AskAnswer::Scope(Scope::Once); 3];
    let events = turn(&mut conversation, "go", &once).await;
    // each call is refused by the sandbox's own-settings rule with no ask: not a success, and not an unknown tool
    assert!(asks(&events).is_empty(), "{events:?}");
    let shown = outcomes(&events);
    assert_eq!(shown.len(), 3, "{shown:?}");
    for (outcome, side) in shown.iter().zip(["", "from \"", "to \""]) {
        match outcome {
            RawToolOutcome::Blocked(text) => {
                assert!(
                    text.contains(side)
                        && text.contains("this app's own settings are never accessible"),
                    "{text}"
                );
            }
            other => panic!("expected a refusal by the sandbox, got {other:?}"),
        }
    }
    assert_eq!(
        fs::read_to_string(real.join("allowed-dirs.json")).unwrap(),
        "ORIGINAL"
    );
    assert!(!world.p("proj/stolen.json").exists());
    assert!(world.p("proj/Cargo.toml").exists());
}
