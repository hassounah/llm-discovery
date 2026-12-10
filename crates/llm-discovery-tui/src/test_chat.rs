//! The chat pane inside the app: opening, sending, stale messages, the help round trip and the
//! screens (snapshots at the sizes the plan names, with colour off).

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

use crate::app::{App, CachedInfo, Effect, Focus, InputMode, SelectionKey};
use crate::chat::task::{ChatEnvelope, ChatMsg, Finish, SafeText, Usage};
use crate::test_render::render;
use crate::test_results::{code, found, plain};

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
        finish: Finish::Stop,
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
