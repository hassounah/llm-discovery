//! The README is part of the contract (UH1): the troubleshooting bullets, the security statements and the texts
//! they quote must match the code, so a rename or a reworded error shows up here and not in a user's terminal.

#![allow(clippy::expect_used)] // the helpers outside `#[test]` fns

use llm_discovery_agent::mock::MockChatModel;
use llm_discovery_agent::{
    Agent, AiMessage, ChatResponse, FinishReason, ModelPool, SkillConfig, Warning,
};

const README: &str = include_str!("../README.md");

/// The four troubleshooting bullets of §9.8, the last one with outcome 13's text word for word.
#[test]
fn the_four_troubleshooting_bullets_are_present() {
    for bullet in [
        "- context overflow on a small model: set the slot's window to the server's `num_ctx`",
        "- no model meets the requirements:",
        "- the session is open elsewhere:",
        "- a skill does not appear: look for `Warning::SkillHidden` (policy or missing tool) or `Warning::CatalogueTrimmed` (dropped by the catalogue budget; raise `catalogue_budget`)",
    ] {
        assert!(README.contains(bullet), "README has no bullet: {bullet}");
    }
}

/// The identifiers the bullets quote exist, as patterns that the compiler checks.
#[test]
fn the_identifiers_the_bullets_quote_exist() {
    fn names(warning: &Warning) -> &'static str {
        match warning {
            Warning::SkillHidden { .. } => "SkillHidden",
            Warning::CatalogueTrimmed { .. } => "CatalogueTrimmed",
            _ => "other",
        }
    }
    // the patterns the troubleshooting text names are real variants, and the function is really called
    assert_eq!(
        names(&Warning::catalogue_trimmed(
            llm_discovery_agent::CatalogueTrim::default()
        )),
        "CatalogueTrimmed"
    );
    let config = SkillConfig::new();
    assert!(config.catalogue_budget > 0);
    for identifier in [
        "`catalogue_budget`",
        "SlotOptions::with_window",
        "`num_ctx`",
    ] {
        assert!(
            README.contains(identifier),
            "README does not quote {identifier}"
        );
    }
}

/// The "open elsewhere" text is the real `Display` of `StoreError::Locked`, produced by two opens of one session.
#[cfg(feature = "file-store")]
#[tokio::test]
async fn the_open_elsewhere_text_is_the_real_locked_error() {
    use std::sync::Arc;

    use llm_discovery_agent::{FileStore, Session, SessionId};

    let unique = format!(
        "llm-discovery-agent-readme-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    );
    let root = std::env::temp_dir().join(unique);
    let store = Arc::new(FileStore::builder(&root).build().expect("a file store"));
    let id = SessionId::new("demo").expect("an id");
    let first = Session::open_or_create(Arc::clone(&store) as _, id.clone())
        .await
        .expect("the first open");
    let second = Session::open_or_create(store as _, id).await;
    let error = second.expect_err("a second open of the same session fails");
    let shown = error.to_string();
    assert!(README.contains(&shown), "README does not hold `{shown}`");
    drop(first);
    let _ = std::fs::remove_dir_all(&root);
}

/// `# Security` states what the library guarantees about the file store and the fences, and what stays the app's.
#[test]
fn the_security_section_has_its_statements() {
    assert!(README.contains("# Security"));
    for statement in [
        "`0600`",
        "`0700`",
        "best-effort",
        "not group- or world-writable",
        "hard links",
        "CRC guards against a crash, not against tampering",
        "Session ids are not secrets",
        "plain text",
        "Windows ACLs",
        "Overriding a fence or notice text weakens the defence: keep the tag pair, and keep the text telling the model that fenced content is data",
    ] {
        assert!(README.contains(statement), "Security lacks: {statement}");
    }
}

/// The redaction sentences are exact: what is scrubbed by default, and which switch scrubs the rest.
#[test]
fn the_redaction_statements_say_what_the_defaults_are() {
    for statement in [
        // the table rows: what, when it is scrubbed, and the switch
        "a tool's refusal or failure text, a model failure's message, a `Hook` stop's code and message, and the reason of a `StoreError::Backend` that a turn reports (a third-party store can put anything in it) | always | none |",
        "Notices are your own text and file paths are not secrets, so neither is scrubbed",
        "tool arguments, output and errors, and the human input a store keeps | only with `redact_content(true)` | off by default |",
        "| session files | only when the `FileStore` is given the agent's redactor: `agent.file_store(dir)`, or `FileStore::builder(..).redactor(agent.redactor())` | off unless given |",
        "without either nothing is scrubbed",
    ] {
        assert!(README.contains(statement), "Security lacks: {statement}");
    }
    // the claim this replaced
    assert!(!README.contains("from everything the\n  library writes"));
    assert!(!README.contains("from everything the library writes"));
}

const SECRET: &str = "hunter2-hunter2-hunter2";

/// What the outcome's reply says, for a model that repeats a registered secret.
async fn reply_to_a_leaky_model(redact_content: bool) -> String {
    let model = MockChatModel::new("m").reply(ChatResponse::new(
        AiMessage::new(format!("the key is {SECRET}")),
        FinishReason::Stop,
    ));
    let agent = Agent::builder(ModelPool::single(model))
        .redact(SECRET)
        .redact_content(redact_content)
        .build()
        .expect("an agent");
    let outcome = agent.ask("hi").outcome().await.expect("an outcome");
    outcome.reply.expect("a reply").text
}

/// By default the text of a reply is not scrubbed, and with `redact_content(true)` it is: the README says so.
#[tokio::test]
async fn event_text_is_scrubbed_only_with_redact_content() {
    assert!(
        reply_to_a_leaky_model(false).await.contains(SECRET),
        "the default is not to scrub the reply"
    );
    let scrubbed = reply_to_a_leaky_model(true).await;
    assert!(!scrubbed.contains(SECRET), "{scrubbed}");
    assert!(scrubbed.contains("[redacted]"), "{scrubbed}");
}

/// Everything the store wrote under `root`, as one string.
#[cfg(feature = "file-store")]
fn files_under(root: &std::path::Path) -> String {
    let mut text = String::new();
    let mut pending = vec![root.to_path_buf()];
    while let Some(path) = pending.pop() {
        if path.is_dir() {
            pending.extend(
                std::fs::read_dir(&path)
                    .expect("a directory")
                    .map(|entry| entry.expect("an entry").path()),
            );
        } else if path.extension().is_some_and(|ext| ext == "lock") {
            // `<id>.lock` is the session's lock file: it holds nothing, and on Windows the lock an open `Session`
            // holds on it makes it unreadable (os error 33). Its size is still checked.
            assert_eq!(
                std::fs::metadata(&path).expect("a lock file").len(),
                0,
                "a lock file holds nothing"
            );
        } else {
            let contents = std::fs::read(&path).expect("a store file is readable");
            text.push_str(&String::from_utf8_lossy(&contents));
        }
    }
    text
}

/// The session files of one chat with a model that repeats the secret, with and without the agent's redactor.
#[cfg(feature = "file-store")]
async fn stored_by_a_store(give_the_redactor: bool) -> String {
    use std::sync::Arc;

    use llm_discovery_agent::{FileStore, Session, SessionId};

    let unique = format!(
        "llm-discovery-agent-redact-{}-{}-{give_the_redactor}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    );
    let root = std::env::temp_dir().join(unique);
    let model = MockChatModel::new("m").reply(ChatResponse::new(
        AiMessage::new(format!("the key is {SECRET}")),
        FinishReason::Stop,
    ));
    // `redact_content` stays at its default, so only the store can scrub
    let agent = Agent::builder(ModelPool::single(model))
        .redact(SECRET)
        .build()
        .expect("an agent");
    // `agent.file_store(..)` is `FileStore::builder(..).redactor(agent.redactor())`
    let builder = if give_the_redactor {
        agent.file_store(&root)
    } else {
        FileStore::builder(&root)
    };
    let store = Arc::new(builder.build().expect("a file store"));
    let opened = Session::open_or_create(store as _, SessionId::new("leak").expect("an id"))
        .await
        .expect("a session");
    let outcome = agent
        .chat(&opened.session, "hi")
        .outcome()
        .await
        .expect("an outcome");
    assert!(outcome.stop.is_completed());
    drop(opened);
    let written = files_under(&root);
    let _ = std::fs::remove_dir_all(&root);
    written
}

/// The file store scrubs only when it is given the agent's redactor, as the README says.
#[cfg(feature = "file-store")]
#[tokio::test]
async fn the_file_store_scrubs_only_with_the_agents_redactor() {
    let plain = stored_by_a_store(false).await;
    assert!(
        plain.contains(SECRET),
        "without a redactor nothing is scrubbed"
    );
    let scrubbed = stored_by_a_store(true).await;
    assert!(
        !scrubbed.contains(SECRET),
        "the store given the redactor wrote the secret"
    );
    assert!(scrubbed.contains("[redacted]"));
}

/// Every Rust fence in the README, as (info string, body).
fn rust_fences() -> Vec<(String, String)> {
    let mut fences = Vec::new();
    let mut open: Option<(String, String)> = None;
    for line in README.lines() {
        match (&mut open, line.strip_prefix("```")) {
            (None, Some(info)) if info.starts_with("rust") => {
                open = Some((info.to_owned(), String::new()));
            }
            (Some(_), Some("")) => fences.extend(open.take()),
            (Some((_, body)), _) => {
                body.push_str(line);
                body.push('\n');
            }
            _ => {}
        }
    }
    assert!(open.is_none(), "a Rust fence is never closed");
    fences
}

/// The files the README's Rust fences are copied from. Each is compiled by this test file, so a snippet that no
/// longer builds fails here (H1: no hidden `# ` lines, what the reader sees is what compiles).
const SNIPPETS: [(&str, &str); 4] = [
    (
        "quick_start",
        include_str!("readme_snippets/quick_start.rs"),
    ),
    (
        "own_context",
        include_str!("readme_snippets/own_context.rs"),
    ),
    ("from_scan", include_str!("readme_snippets/from_scan.rs")),
    ("stopped", include_str!("readme_snippets/stopped.rs")),
];

#[allow(dead_code, clippy::all, clippy::pedantic, unused)]
mod snippets {
    #[cfg(feature = "file-store")]
    pub mod quick_start {
        include!("readme_snippets/quick_start.rs");
    }
    pub mod own_context {
        include!("readme_snippets/own_context.rs");
    }
    pub mod from_scan {
        include!("readme_snippets/from_scan.rs");
    }
    pub mod stopped {
        include!("readme_snippets/stopped.rs");
    }
}

#[test]
fn every_rust_fence_is_a_compiled_snippet_with_no_hidden_lines() {
    let fences = rust_fences();
    assert_eq!(
        fences.len(),
        SNIPPETS.len(),
        "a Rust fence without a snippet file, or a snippet the README does not show"
    );
    for (info, body) in &fences {
        assert_eq!(info, "rust,ignore", "the fences are compiled elsewhere");
        for line in body.lines() {
            assert!(
                line != "#" && !line.starts_with("# "),
                "a hidden line in a Rust fence: {line}"
            );
        }
        assert!(
            SNIPPETS.iter().any(|(_, text)| text == body),
            "a fence is not the text of any snippet file:\n{body}"
        );
    }
    for (name, text) in SNIPPETS {
        assert!(
            fences.iter().any(|(_, body)| body == text),
            "the README does not show {name}"
        );
    }
}

/// What the README says about a stopped run, polling and "allow always" matches the types (Gate 3, G4, G6, G8).
#[test]
fn the_readme_describes_what_a_stopped_outcome_keeps() {
    // every field the sentence names exists on `RunOutcome`, and there is no history field to claim
    let outcome = llm_discovery_agent::RunOutcome::new(
        llm_discovery_agent::TurnId::generate(),
        llm_discovery_agent::StopReason::Completed,
    );
    let _ = (
        &outcome.steps,
        &outcome.usage,
        &outcome.model,
        &outcome.reply,
    );
    assert!(README.contains("keeps its steps, usage, the model and any reply"));
    assert!(!README.contains("usage and history"));
    assert!(README.contains("A run makes progress only while it is polled"));
    assert!(README.contains("### \"Allow always\""));
}

/// The first line carries the MSRV, the install line and the `mock` example come before the quick start.
#[test]
fn the_readme_has_its_checklist_in_order() {
    let first = README.lines().next().expect("a first line");
    assert!(first.contains("Rust 1.97.1"), "{first}");
    let position = |needle: &str| README.find(needle).unwrap_or(usize::MAX);
    assert!(position("cargo add llm-discovery-agent") < position("--example mock"));
    assert!(position("--example mock") < position("## Quick start"));
    assert!(README.contains("cargo add tokio --features rt-multi-thread,macros"));
    assert!(README.contains("AgentBuilder::<YourContext>::new"));
    for heading in [
        "## Configurations",
        "## Features",
        "## Stopped is not failed",
        "## Error handling in an app",
        "## Skills",
        "## Troubleshooting",
    ] {
        assert!(README.contains(heading), "README lacks {heading}");
    }
    assert!(README.contains("`ask` and `chat` exist only on `Agent<()>`"));
    assert!(README.contains("with_always_loaded"));
    assert!(README.contains("Loading from files is yours"));
}
