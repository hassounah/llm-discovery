//! The chat pane inside the app: opening, sending, stale messages, the help round trip and the
//! screens (snapshots at the sizes the plan names, with colour off).

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

use std::time::Duration;

use crate::app::{App, CachedInfo, Effect, Focus, InputMode, SelectionKey};
use crate::chat::DISABLED_MESSAGE;
use crate::chat::key_choice;
use crate::chat::state::ChatState;
use crate::chat::task::{ChatEnvelope, ChatMsg, SafeText, Stop, Usage};
use crate::style::Styles;
use crate::test_render::{render, render_with_styles};
use crate::test_results::{code, colour, found, plain};

fn ctrl(c: char) -> KeyEvent {
    KeyEvent::new(KeyCode::Char(c), KeyModifiers::CONTROL)
}

fn alt(c: char) -> KeyEvent {
    KeyEvent::new(KeyCode::Char(c), KeyModifiers::ALT)
}

/// An app with the first model's chat open.
fn opened(w: u16, h: u16) -> App {
    let mut app = found(w, h);
    app.focus = Focus::Results;
    app.on_key(&code(KeyCode::Down));
    app.on_key(&code(KeyCode::Down));
    assert_eq!(app.on_key(&code(KeyCode::Enter)), Effect::OpenChat);
    app
}

fn type_text(app: &mut App, text: &str) {
    for c in text.chars() {
        app.on_key(&code(KeyCode::Char(c)));
    }
}

fn msg(app: &App, msg: ChatMsg) -> ChatEnvelope {
    ChatEnvelope {
        generation: app.chat_generation(),
        msg,
    }
}

fn text(s: &str) -> ChatMsg {
    ChatMsg::Text(SafeText::multiline(s))
}

fn stop() -> ChatMsg {
    ChatMsg::Done {
        stop: Stop::Completed,
        usage: Some(Usage {
            input: 12,
            output: 34,
        }),
    }
}

/// Sends `question` and returns the app with a reply under way.
fn asked(w: u16, h: u16, question: &str) -> App {
    let mut app = opened(w, h);
    type_text(&mut app, question);
    assert_eq!(app.on_key(&code(KeyCode::Enter)), Effect::SendChat);
    app
}

#[test]
fn enter_on_a_model_opens_its_chat_and_ctrl_d_closes_it() {
    let mut app = opened(100, 30);
    assert!(matches!(app.mode, InputMode::Chat));
    assert!(app.chat_visible());
    assert_eq!(app.on_key(&ctrl('d')), Effect::CloseChat);
    assert!(matches!(app.mode, InputMode::Normal));
    assert!(!app.chat_visible());
}

#[test]
fn enter_on_a_group_header_opens_no_chat() {
    let mut app = found(100, 30);
    app.focus = Focus::Results;
    app.on_key(&code(KeyCode::Down));
    app.on_key(&code(KeyCode::Enter));
    assert!(!matches!(app.mode, InputMode::Chat));
    assert!(!app.chat_visible());
}

#[test]
fn sending_keeps_the_question_in_the_history() {
    let app = asked(100, 30, "hello there");
    let turns = app.chat_history();
    assert_eq!(turns.len(), 1);
    assert!(format!("{turns:?}").contains("hello there"));
}

#[test]
fn a_message_from_an_older_generation_is_dropped() {
    let mut app = asked(100, 30, "hi");
    let stale = ChatEnvelope {
        generation: app.chat_generation() + 7,
        msg: text("from another turn"),
    };
    app.on_chat_msg(stale);
    app.chat_tick(std::time::Instant::now() + std::time::Duration::from_secs(1));
    let screen = render(&app, &plain(), 100, 30);
    assert!(!screen.contains("from another turn"), "{screen}");
    let ok = msg(&app, text("current answer"));
    app.on_chat_msg(ok);
    app.chat_tick(std::time::Instant::now() + std::time::Duration::from_secs(1));
    assert!(render(&app, &plain(), 100, 30).contains("current answer"));
}

#[test]
fn esc_stops_a_running_reply_and_retry_resends() {
    let mut app = asked(100, 30, "hi");
    let ok = msg(&app, text("partial"));
    app.on_chat_msg(ok);
    assert_eq!(app.on_key(&code(KeyCode::Esc)), Effect::CancelChat);
    assert!(matches!(app.mode, InputMode::Chat), "Esc never closes");
    let done = msg(&app, stop());
    app.on_chat_msg(done);
    assert_eq!(app.on_key(&alt('a')), Effect::RetryChat);
}

#[test]
fn the_help_modal_returns_to_the_chat_with_the_draft_untouched() {
    let mut app = opened(100, 30);
    type_text(&mut app, "draft");
    app.on_key(&alt('h'));
    assert!(matches!(app.mode, InputMode::Modal(_)));
    assert!(app.chat_visible(), "the chat stays under the help");
    let help = render(&app, &plain(), 100, 30);
    assert!(help.contains("Alt-S"), "{help}");
    app.on_key(&code(KeyCode::Esc));
    assert!(matches!(app.mode, InputMode::Chat));
    assert!(render(&app, &plain(), 100, 30).contains("draft"));
}

#[test]
fn a_started_chat_survives_closing_and_reopening() {
    let mut app = asked(100, 30, "remember me");
    let reply = msg(&app, text("ok"));
    app.on_chat_msg(reply);
    let done = msg(&app, stop());
    app.on_chat_msg(done);
    app.on_key(&ctrl('d'));
    assert!(matches!(app.mode, InputMode::Normal));
    assert_eq!(app.on_key(&code(KeyCode::Enter)), Effect::OpenChat);
    assert!(format!("{:?}", app.chat_history()).contains("remember me"));
}

#[test]
fn ctrl_c_quits_from_the_chat() {
    let mut app = asked(100, 30, "hi");
    assert_eq!(app.on_key(&ctrl('c')), Effect::Quit);
}

fn snap(name: &str, app: &App, w: u16, h: u16) {
    insta::assert_snapshot!(name.to_owned(), render(app, &plain(), w, h));
}

#[test]
fn chat_screens_at_every_size() {
    for (w, h) in [(100, 30), (80, 24), (99, 30)] {
        let empty = opened(w, h);
        snap(&format!("chat_empty_{w}x{h}"), &empty, w, h);

        let mut streaming = asked(w, h, "What is the capital of Norway?");
        let t = msg(&streaming, text("The capital of Norway is Oslo."));
        streaming.on_chat_msg(t);
        streaming.chat_tick(std::time::Instant::now() + std::time::Duration::from_secs(1));
        snap(&format!("chat_streaming_{w}x{h}"), &streaming, w, h);

        let mut thought = asked(w, h, "why?");
        let r = msg(
            &thought,
            ChatMsg::Reasoning(SafeText::multiline("Weigh both.")),
        );
        thought.on_chat_msg(r);
        let a = msg(&thought, text("Because."));
        thought.on_chat_msg(a);
        let d = msg(&thought, stop());
        thought.on_chat_msg(d);
        thought.chat_tick(std::time::Instant::now() + std::time::Duration::from_secs(1));
        snap(&format!("chat_reasoning_hidden_{w}x{h}"), &thought, w, h);
        assert_eq!(thought.on_key(&alt('s')), Effect::ToggleReasoning);
        snap(&format!("chat_reasoning_shown_{w}x{h}"), &thought, w, h);

        let mut failed = asked(w, h, "hi");
        let e = msg(
            &failed,
            ChatMsg::Error(SafeText::line("401: the server wants a key")),
        );
        failed.on_chat_msg(e);
        snap(&format!("chat_error_{w}x{h}"), &failed, w, h);

        let mut confirm = opened(w, h);
        confirm.on_key(&alt('x'));
        snap(&format!("chat_confirm_new_{w}x{h}"), &confirm, w, h);

        let mut help = opened(w, h);
        help.on_key(&alt('h'));
        snap(&format!("help_modal_chat_{w}x{h}"), &help, w, h);
    }
}

#[test]
fn hostile_server_text_is_drawn_as_inert_characters() {
    let mut app = asked(100, 30, "hi");
    let t = msg(&app, text("\u{1b}[2Jclear\u{202e}rtl\u{7}bell\u{200b}zero"));
    app.on_chat_msg(t);
    let tool = msg(
        &app,
        ChatMsg::ToolCall {
            name: SafeText::line("get\u{1b}[31m_weather"),
            arguments: SafeText::multiline("{\"city\":\"\u{1b}]0;title\u{7}Oslo\"}"),
        },
    );
    app.on_chat_msg(tool);
    app.chat_tick(std::time::Instant::now() + std::time::Duration::from_secs(1));
    let screen = render(&app, &plain(), 100, 30);
    for bad in ['\u{1b}', '\u{202e}', '\u{7}', '\u{200b}'] {
        assert!(!screen.contains(bad), "{bad:?} in {screen}");
    }
    snap("chat_hostile_output_100x30", &app, 100, 30);
}

#[test]
fn a_selected_model_shows_the_chat_key_in_the_footer_and_a_header_does_not() {
    let mut app = found(100, 30);
    app.focus = Focus::Results;
    app.on_key(&code(KeyCode::Down));
    assert!(!render(&app, &plain(), 100, 30).contains("Enter chat"));
    app.on_key(&code(KeyCode::Down));
    let screen = render(&app, &plain(), 100, 30);
    assert!(screen.contains("Enter chat"), "{screen}");
    snap("footer_model_selected_100x30", &app, 100, 30);
    let narrow = render(&app, &plain(), 80, 24);
    assert!(
        narrow.contains("Enter chat") && narrow.contains("q quit"),
        "{narrow}"
    );
}

#[test]
fn a_cached_row_refuses_a_chat_with_a_toast() {
    let mut app = found(100, 30);
    let key = *app.endpoints.keys().next().expect("endpoint");
    app.endpoints.get_mut(&key).expect("view").cached = Some(CachedInfo {
        last_seen_unix: 0,
        rechecked: true,
    });
    app.focus = Focus::Results;
    app.on_key(&code(KeyCode::Down));
    app.on_key(&code(KeyCode::Down));
    assert!(matches!(app.selection, Some(SelectionKey::Model(..))));
    assert_eq!(app.on_key(&code(KeyCode::Enter)), Effect::None);
    assert!(!matches!(app.mode, InputMode::Chat));
    assert!(!app.chat_visible());
    assert_eq!(app.status.as_deref(), Some(crate::view::CHAT_CACHED));
}

#[test]
fn a_scan_restart_keeps_the_open_chat() {
    let mut app = asked(100, 30, "stay");
    let t = msg(&app, text("here"));
    app.on_chat_msg(t);
    app.scan_started(2);
    assert!(matches!(app.mode, InputMode::Chat));
    assert!(app.chat_visible());
    assert!(format!("{:?}", app.chat_history()).contains("stay"));
}

// ---- The rest of the T17 screens, the colour variants, and the modal and NO_COLOR behaviour ----

const SIZES: [(u16, u16); 3] = [(100, 30), (80, 24), (99, 30)];

/// Moves the app's clock `secs` ahead of where it was, so a spinner frame is the same on every run.
fn later(app: &mut App, secs: u64) {
    let at = app.now + Duration::from_secs(secs);
    app.chat_tick(at);
}

fn snap_color(name: &str, app: &App, w: u16, h: u16) {
    insta::assert_snapshot!(name.to_owned(), render_with_styles(app, &colour(), w, h));
}

fn finished(app: &mut App, stop: Stop) {
    let done = msg(app, ChatMsg::Done { stop, usage: None });
    app.on_chat_msg(done);
    later(app, 1);
}

fn long_text(lines: usize) -> String {
    (0..lines)
        .map(|i| format!("line {i} of a long answer"))
        .collect::<Vec<_>>()
        .join("\n")
}

fn hostile(w: u16, h: u16) -> App {
    let mut app = asked(w, h, "hi");
    let t = msg(&app, text("\u{1b}[2Jclear\u{202e}rtl\u{7}bell\u{200b}zero"));
    app.on_chat_msg(t);
    let tool = msg(
        &app,
        ChatMsg::ToolCall {
            name: SafeText::line("get\u{1b}[31m_weather"),
            arguments: SafeText::multiline("{\"city\":\"\u{1b}]0;title\u{7}Oslo\"}"),
        },
    );
    app.on_chat_msg(tool);
    later(&mut app, 1);
    app
}

#[test]
fn the_remaining_chat_screens_at_every_size() {
    for (w, h) in SIZES {
        let mut loading = asked(w, h, "hello");
        later(&mut loading, 16);
        assert!(render(&loading, &plain(), w, h).contains("loading model"));
        snap(&format!("chat_loading_model_{w}x{h}"), &loading, w, h);
        snap_color(&format!("chat_loading_model_color_{w}x{h}"), &loading, w, h);

        let mut streaming = asked(w, h, "What is the capital of Norway?");
        let t = msg(&streaming, text("The capital of Norway is Oslo."));
        streaming.on_chat_msg(t);
        later(&mut streaming, 1);
        snap_color(&format!("chat_streaming_color_{w}x{h}"), &streaming, w, h);

        let mut thought = asked(w, h, "why?");
        let r = msg(
            &thought,
            ChatMsg::Reasoning(SafeText::multiline("Weigh both.")),
        );
        thought.on_chat_msg(r);
        let a = msg(&thought, text("Because."));
        thought.on_chat_msg(a);
        finished(&mut thought, Stop::Completed);
        snap_color(
            &format!("chat_reasoning_hidden_color_{w}x{h}"),
            &thought,
            w,
            h,
        );

        let mut tool = asked(w, h, "weather in Oslo?");
        let call = msg(
            &tool,
            ChatMsg::ToolCall {
                name: SafeText::line("get_weather"),
                arguments: SafeText::multiline("{\"city\": \"Oslo\"}"),
            },
        );
        tool.on_chat_msg(call);
        finished(&mut tool, Stop::Completed);
        assert!(render(&tool, &plain(), w, h).contains("get_weather"));
        snap(&format!("chat_tool_requested_{w}x{h}"), &tool, w, h);

        let mut cut = asked(w, h, "tell me everything");
        let t = msg(&cut, text("It begins with"));
        cut.on_chat_msg(t);
        finished(
            &mut cut,
            Stop::Note(SafeText::line("truncated (max tokens)")),
        );
        snap(&format!("chat_truncated_length_{w}x{h}"), &cut, w, h);

        let mut auth = opened(w, h);
        auth.set_chat_notice(Some(
            "this server needs a key: set OLLAMA_API_KEY (or LLM_DISCOVERY_API_KEY) and press `s` to rescan",
        ));
        snap(&format!("chat_auth_required_{w}x{h}"), &auth, w, h);

        let mut rejected = opened(w, h);
        rejected.set_chat_notice(Some(
            "the key OLLAMA_API_KEY was tried during the scan and refused",
        ));
        snap(&format!("chat_rejected_{w}x{h}"), &rejected, w, h);

        let mut tls = opened(w, h);
        tls.set_chat_notice(Some(key_choice::NOTICE_UNVERIFIED_TLS));
        snap(&format!("chat_tls_unverified_notice_{w}x{h}"), &tls, w, h);

        let mut status = asked(w, h, "hi");
        let e = msg(
            &status,
            ChatMsg::Error(SafeText::line("the server answered HTTP 500")),
        );
        status.on_chat_msg(e);
        snap(&format!("chat_error_status_{w}x{h}"), &status, w, h);

        let mut stalled = asked(w, h, "hi");
        let e = msg(
            &stalled,
            ChatMsg::Error(SafeText::line(
                "no reply after 600 s; the model may still be loading. Alt-A retries",
            )),
        );
        stalled.on_chat_msg(e);
        snap(&format!("chat_stalled_first_byte_{w}x{h}"), &stalled, w, h);

        let mut below = asked(w, h, "long please");
        let t = msg(&below, text(&long_text(80)));
        below.on_chat_msg(t);
        later(&mut below, 1);
        below.on_key(&code(KeyCode::PageUp));
        let more = msg(&below, text("\nfresh text below the reading position"));
        below.on_chat_msg(more);
        later(&mut below, 2);
        let screen = render(&below, &plain(), w, h);
        assert!(screen.contains("new text below"), "{screen}");
        snap(&format!("chat_new_text_below_{w}x{h}"), &below, w, h);

        let mut disabled = asked(w, h, "hi");
        disabled.chat_start_failed(DISABLED_MESSAGE);
        snap(&format!("chat_disabled_{w}x{h}"), &disabled, w, h);

        let hostile = hostile(w, h);
        snap(&format!("chat_hostile_output_{w}x{h}"), &hostile, w, h);
        snap_color(
            &format!("chat_hostile_output_color_{w}x{h}"),
            &hostile,
            w,
            h,
        );
    }
}

#[test]
fn the_narrow_footer_is_a_snapshot() {
    let app = opened(80, 24);
    snap("chat_footer_narrow_80x24", &app, 80, 24);
    let mut tiny = opened(80, 24);
    tiny.on_key(&alt('x'));
    snap("chat_footer_confirm_80x24", &tiny, 80, 24);
}

#[test]
fn the_spinner_holds_still_without_colour_and_moves_with_it() {
    let mut app = asked(100, 30, "hi");
    let frame = |app: &App, styles: &Styles| {
        render(app, styles, 100, 30)
            .lines()
            .find(|l| l.contains("generating"))
            .map(str::to_owned)
            .expect("a status row")
    };
    let first_plain = frame(&app, &plain());
    let first_color = frame(&app, &colour());
    // 100 ms is one frame.
    later(&mut app, 0);
    let t = app.now + Duration::from_millis(100);
    app.chat_tick(t);
    assert_eq!(first_plain, frame(&app, &plain()), "NO_COLOR: no animation");
    assert_ne!(
        first_color,
        frame(&app, &colour()),
        "colour: the frame moves"
    );
}

#[test]
fn chat_events_are_applied_while_the_help_modal_is_open_and_follow_survives() {
    let mut app = asked(100, 30, "hi");
    let t = msg(&app, text(&long_text(80)));
    app.on_chat_msg(t);
    later(&mut app, 1);
    app.on_key(&code(KeyCode::PageUp));
    let before = app.chat.as_ref().map(ChatState::follow);
    assert_eq!(before, Some(false));
    app.on_key(&alt('h'));
    assert!(matches!(app.mode, InputMode::Modal(_)));
    let more = msg(&app, text("\nwhile help was open"));
    app.on_chat_msg(more);
    later(&mut app, 1);
    app.on_key(&code(KeyCode::Esc));
    assert!(matches!(app.mode, InputMode::Chat));
    assert_eq!(
        app.chat.as_ref().map(ChatState::follow),
        before,
        "still reading, not following"
    );
    assert!(
        app.chat.as_ref().is_some_and(ChatState::new_below),
        "the new text is counted"
    );
    app.on_key(&code(KeyCode::End));
    let screen = render(&app, &plain(), 100, 30);
    assert!(screen.contains("while help was open"), "{screen}");
}

#[test]
fn ctrl_c_quits_from_the_help_modal_over_a_chat() {
    let mut app = opened(100, 30);
    app.on_key(&alt('h'));
    assert!(matches!(app.mode, InputMode::Modal(_)));
    assert_eq!(app.on_key(&ctrl('c')), Effect::Quit);
}

#[test]
fn no_snapshot_mentions_a_function_key() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/snapshots");
    let mut checked = 0;
    for entry in std::fs::read_dir(dir).expect("snapshot dir") {
        let path = entry.expect("entry").path();
        if path.extension().is_none_or(|e| e != "snap") {
            continue;
        }
        let name = path
            .file_name()
            .expect("name")
            .to_string_lossy()
            .into_owned();
        if !name.contains("__test_chat__") {
            continue;
        }
        let body = std::fs::read_to_string(&path).expect("snapshot");
        for word in body.split(|c: char| !c.is_ascii_alphanumeric()) {
            assert!(
                !matches!(word, "F1" | "F2" | "F5"),
                "{name} mentions {word}"
            );
        }
        checked += 1;
    }
    assert!(checked >= 50, "only {checked} chat snapshots were found");
}
