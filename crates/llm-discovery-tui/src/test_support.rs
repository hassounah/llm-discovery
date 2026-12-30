//! Helpers shared by the tests of several modules.

#[cfg(feature = "chat")]
use std::fs;

use crossterm::event::KeyCode;
#[cfg(feature = "chat")]
use tempfile::TempDir;

use crate::app::{App, Effect, Focus};
use crate::chat::ask::{
    AskId, AskKind, AskSeverity, AskView, GrantAction, Scope, SubjectRole, SubjectView,
};
use crate::chat::task::{ChatEnvelope, ChatMsg, SafeText};
use crate::test_results::{code, found};

/// An app on screen 100x30 with the first model's chat open, a message sent and an approval prompt open for
/// the call `c1`. Nothing was drawn, so the prompt's quiet period has not started: a loop test draws, and
/// calls `note_frame_shown`, itself.
///
/// # Panics
///
/// When the chat does not open or the message is not sent. This is test-only code.
#[allow(dead_code)] // used by the loop's rows
pub fn app_with_ask() -> App {
    let mut app = found(100, 30);
    app.focus = Focus::Results;
    app.on_key(&code(KeyCode::Down));
    app.on_key(&code(KeyCode::Down));
    assert_eq!(app.on_key(&code(KeyCode::Enter)), Effect::OpenChat);
    for c in "hi".chars() {
        app.on_key(&code(KeyCode::Char(c)));
    }
    assert_eq!(app.on_key(&code(KeyCode::Enter)), Effect::SendChat);
    let line = |s: &str| SafeText::line(s);
    let started = ChatMsg::ToolStarted {
        call_id: line("c1"),
        tool: line("write_file"),
        target: Some(line("notes.md")),
    };
    for msg in [started, ChatMsg::Ask(ask_view())] {
        let envelope = ChatEnvelope {
            generation: app.chat_generation(),
            msg,
        };
        app.on_chat_msg(envelope);
    }
    app
}

/// A plain Normal write ask for the call `c1`, with all four scopes.
#[must_use]
pub fn ask_view() -> AskView {
    let line = |s: &str| SafeText::line(s);
    AskView {
        id: AskId("a1".to_owned()),
        call_id: line("c1"),
        tool: line("write_file"),
        summary: line("write a file"),
        subjects: vec![SubjectView {
            role: SubjectRole::Path,
            label: line("/p/notes.md"),
            action: GrantAction::Write,
            covers: None,
            untrusted: None,
            truncated: false,
            changed: false,
        }],
        scopes: vec![Scope::Once, Scope::Turn, Scope::Session, Scope::Always],
        severity: Some(AskSeverity::Normal),
        arguments: SafeText::multiline("path: notes.md"),
        over_cap: false,
        only_once_why: None,
        tainted: false,
        kind: AskKind::Files,
        what: None,
        case: None,
        overwrite: false,
        create_dirs: false,
    }
}

/// The canonical path of `path` in the form the hub's rows and a tool call use: on Windows `D:\x`, not the
/// verbatim `\\?\D:\x` that `std::fs::canonicalize` returns (a verbatim path as a tool argument is refused as a
/// device path). A UNC share keeps its `\\server\share` form.
///
/// # Panics
///
/// When the path cannot be canonicalized. This is test-only code.
#[cfg(feature = "chat")]
pub fn plain_canonical(path: &std::path::Path) -> std::path::PathBuf {
    let real = fs::canonicalize(path).expect("the folder can be canonicalized");
    match real.to_str() {
        Some(text) if cfg!(windows) => match text.strip_prefix(r"\\?\UNC\") {
            Some(rest) => std::path::PathBuf::from(format!(r"\\{rest}")),
            None => std::path::PathBuf::from(text.strip_prefix(r"\\?\").unwrap_or(text)),
        },
        _ => real,
    }
}

/// A temp folder where a wider-than-Once grant is possible: beside the test binary's build output, not
/// under `/tmp`, which is on the never-always list (Δ9). A row that needs one asserts
/// `wide_grant_eligible` first.
///
/// # Panics
///
/// When the test binary's own path or the folder cannot be made. This is test-only code.
#[cfg(feature = "chat")]
pub fn eligible_tmp() -> TempDir {
    let exe =
        std::env::current_exe().expect("the test binary's own path is needed for a temp folder");
    let base = exe
        .parent()
        .and_then(|deps| deps.parent())
        .expect("the test binary is expected under target/<profile>/deps")
        .join("tui-test-tmp");
    fs::create_dir_all(&base).expect("could not make the test temp base folder");
    tempfile::tempdir_in(base).expect("could not make a temp folder next to the build output")
}
