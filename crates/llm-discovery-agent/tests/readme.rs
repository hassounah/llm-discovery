//! The README is part of the contract (UH1): the troubleshooting bullets, the security statements and the texts
//! they quote must match the code, so a rename or a reworded error shows up here and not in a user's terminal.

use llm_discovery_agent::{SkillConfig, Warning};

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
    let _ = names;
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
