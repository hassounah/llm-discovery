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
fn sending_keeps_the_question_to_retry() {
    let app = asked(100, 30, "hello there");
    assert_eq!(app.chat_last_user(), Some("hello there"));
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
    assert_eq!(app.chat_last_user(), Some("remember me"));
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
    let note = msg(
        &app,
        ChatMsg::Note(SafeText::line(
            "get\u{1b}[31m_weather\u{1b}]0;title\u{7}Oslo",
        )),
    );
    app.on_chat_msg(note);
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
    assert_eq!(app.chat_last_user(), Some("stay"));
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
    let note = msg(
        &app,
        ChatMsg::Note(SafeText::line(
            "get\u{1b}[31m_weather\u{1b}]0;title\u{7}Oslo",
        )),
    );
    app.on_chat_msg(note);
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
                "no reply after 600 s; the model may still be loading. Alt-A or /retry retries",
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

/// The approval prompt, the tool lines, arming and paste (B2).
mod rows {
    use std::time::{Duration, Instant};

    use crossterm::event::KeyEventKind;

    use super::*;
    use crate::chat::ask::{
        AllowedBy, AskAnswer, AskId, AskSeverity, AskView, DeniedBy, GrantAction, Scope,
        SubjectView, ToolOutcome,
    };
    use crate::chat::copy;
    use crate::chat::state::{Entry, Outcome};
    use crate::keymap::Action;

    const ALL: [Scope; 4] = [Scope::Once, Scope::Turn, Scope::Session, Scope::Always];

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    fn safe(s: &str) -> SafeText {
        SafeText::line(s)
    }

    fn view(id: &str, call: &str, scopes: &[Scope]) -> AskView {
        AskView {
            id: AskId(id.to_owned()),
            call_id: safe(call),
            tool: safe("write_file"),
            summary: safe("write a file"),
            subjects: vec![SubjectView {
                label: safe("/p/notes.md"),
                action: GrantAction::Write,
                covers: None,
                untrusted: None,
                truncated: false,
                changed: false,
            }],
            scopes: scopes.to_vec(),
            severity: Some(AskSeverity::Normal),
            arguments: SafeText::multiline("path: notes.md"),
            over_cap: false,
        }
    }

    fn started(call: &str) -> ChatMsg {
        ChatMsg::ToolStarted {
            call_id: safe(call),
            tool: safe("write_file"),
            target: Some(safe("notes.md")),
        }
    }

    fn finished(call: &str, outcome: ToolOutcome) -> ChatMsg {
        ChatMsg::ToolFinished {
            call_id: safe(call),
            outcome,
        }
    }

    /// An app in the chat with a reply running and a prompt open for call `c1`.
    fn with_ask(scopes: &[Scope]) -> App {
        let mut app = asked(100, 30, "hi");
        let started = msg(&app, started("c1"));
        app.on_chat_msg(started);
        let ask = msg(&app, ChatMsg::Ask(view("a1", "c1", scopes)));
        app.on_chat_msg(ask);
        app
    }

    fn chat(app: &App) -> &ChatState {
        app.chat.as_ref().expect("a chat is open")
    }

    fn press(app: &mut App, c: char) -> Effect {
        app.on_key(&code(KeyCode::Char(c)))
    }

    fn at(app: &mut App, t0: Instant, after: u64) {
        app.chat_tick(t0 + ms(after));
    }

    fn answer(app: &mut App) -> Option<(AskId, AskAnswer)> {
        app.take_ask_answer()
    }

    /// A state-level chat with a reply running.
    fn streaming() -> (ChatState, Instant) {
        let now = Instant::now();
        let mut chat = ChatState::new();
        for c in "hi".chars() {
            chat.apply(Action::Insert(c), now);
        }
        assert!(matches!(
            chat.apply(Action::ChatSend, now),
            Outcome::Start { .. }
        ));
        (chat, now)
    }

    fn feed(chat: &mut ChatState, msg: ChatMsg, now: Instant) {
        let generation = chat.generation();
        chat.on_msg(ChatEnvelope { generation, msg }, now);
    }

    fn tool_lines(chat: &ChatState) -> Vec<&crate::chat::state::ToolLine> {
        chat.entries()
            .iter()
            .filter_map(|e| match e {
                Entry::Tool(line) => Some(line),
                _ => None,
            })
            .collect()
    }

    /// One key at `now` on a state: the event first, then the action, as `App::on_key` does.
    fn key(chat: &mut ChatState, c: char, now: Instant) -> Outcome {
        chat.note_key_event(now);
        chat.apply(Action::Insert(c), now)
    }

    #[test]
    fn s01_tool_line_outcomes_for_every_outcome() {
        let outcomes = [
            (
                ToolOutcome::Allowed(AllowedBy::Folder),
                "allowed · allowed folder",
            ),
            (
                ToolOutcome::Allowed(AllowedBy::Grant(Scope::Session)),
                "allowed · this session (earlier approval)",
            ),
            (
                ToolOutcome::Approved(Scope::Turn),
                "approved · rest of this turn",
            ),
            (
                ToolOutcome::Denied(DeniedBy::Declined),
                "denied · you declined",
            ),
            (
                ToolOutcome::Denied(DeniedBy::Limit),
                "denied · too many asks this turn",
            ),
            (
                ToolOutcome::Denied(DeniedBy::Repeat),
                "denied · asked again after a deny",
            ),
            (
                ToolOutcome::Denied(DeniedBy::Other(safe("nope"))),
                "denied · nope",
            ),
            (
                ToolOutcome::Blocked(safe("protected")),
                "blocked · protected",
            ),
            (ToolOutcome::Error(safe("boom")), "error · boom"),
            (ToolOutcome::Ok { bytes: 3277 }, "ok · 3.2 KiB"),
            (ToolOutcome::Stopped, "stopped · you stopped the reply"),
        ];
        let (mut chat, now) = streaming();
        for (i, (outcome, label)) in outcomes.iter().enumerate() {
            let call = format!("c{i}");
            feed(&mut chat, started(&call), now);
            feed(&mut chat, finished(&call, outcome.clone()), now);
            assert_eq!(copy::outcome(outcome), *label);
        }
        let lines = tool_lines(&chat);
        assert_eq!(lines.len(), outcomes.len());
        for (line, (outcome, _)) in lines.iter().zip(&outcomes) {
            assert_eq!(line.outcome.as_ref(), Some(outcome));
        }
    }

    #[test]
    fn s02_an_ask_opens_the_prompt_and_keeps_the_draft() {
        let mut app = asked(100, 30, "hi");
        type_text(&mut app, "next idea");
        let c = msg(&app, started("c1"));
        app.on_chat_msg(c);
        let ask = msg(&app, ChatMsg::Ask(view("a1", "c1", &ALL)));
        app.on_chat_msg(ask);
        assert!(chat(&app).ask_open());
        assert_eq!(chat(&app).input().text(), "next idea");
        assert!(tool_lines_waiting(&app));
        let done = msg(&app, finished("c1", ToolOutcome::Approved(Scope::Once)));
        app.on_chat_msg(done);
        assert!(!chat(&app).ask_open());
        assert_eq!(chat(&app).input().text(), "next idea");
    }

    fn tool_lines_waiting(app: &App) -> bool {
        tool_lines(chat(app)).iter().any(|l| l.waiting)
    }

    #[test]
    fn s03_arming_runs_on_a_quiet_second_through_app_on_key() {
        // 0.9 s after the open: ignored. 1 s after that key: answers.
        let mut app = with_ask(&ALL);
        let t0 = app.now;
        at(&mut app, t0, 900);
        assert_eq!(press(&mut app, 'o'), Effect::None);
        at(&mut app, t0, 1900);
        assert_eq!(press(&mut app, 'o'), Effect::AnswerAsk);
        assert_eq!(
            answer(&mut app),
            Some((AskId("a1".into()), AskAnswer::Scope(Scope::Once)))
        );

        // Idle 5 s with no prompt, then a prompt opens: `o` at 0.1 s is ignored (SD-L6).
        let mut app = asked(100, 30, "hi");
        let t0 = app.now;
        at(&mut app, t0, 5000);
        let c = msg(&app, started("c1"));
        app.on_chat_msg(c);
        let ask = msg(&app, ChatMsg::Ask(view("a1", "c1", &ALL)));
        app.on_chat_msg(ask);
        at(&mut app, t0, 5100);
        assert_eq!(press(&mut app, 'o'), Effect::None);
        assert!(chat(&app).ask_open());

        // A replacement prompt starts its own period.
        let mut app = with_ask(&ALL);
        let t0 = app.now;
        at(&mut app, t0, 3000);
        let c = msg(&app, started("c2"));
        app.on_chat_msg(c);
        let ask = msg(&app, ChatMsg::Ask(view("a2", "c2", &ALL)));
        app.on_chat_msg(ask);
        at(&mut app, t0, 3100);
        assert_eq!(press(&mut app, 'o'), Effect::None);

        // The re-arm after a modal: help opens at 2 s, closes at 2.5 s, `o` at 3 s is too early.
        let mut app = with_ask(&ALL);
        let t0 = app.now;
        at(&mut app, t0, 2000);
        app.on_key(&alt('h'));
        at(&mut app, t0, 2500);
        app.on_key(&code(KeyCode::Esc));
        assert!(matches!(app.mode, InputMode::Chat));
        at(&mut app, t0, 3000);
        assert_eq!(press(&mut app, 'o'), Effect::None);
        at(&mut app, t0, 4100);
        assert_eq!(press(&mut app, 'o'), Effect::AnswerAsk);

        // A release after 1 s answers nothing, and the next press within 1 s is ignored.
        let mut app = with_ask(&ALL);
        let t0 = app.now;
        at(&mut app, t0, 1500);
        let release = KeyEvent::new_with_kind(
            KeyCode::Char('o'),
            KeyModifiers::NONE,
            KeyEventKind::Release,
        );
        assert_eq!(app.on_key(&release), Effect::None);
        let repeat =
            KeyEvent::new_with_kind(KeyCode::Char('o'), KeyModifiers::NONE, KeyEventKind::Repeat);
        assert_eq!(app.on_key(&repeat), Effect::None);
        at(&mut app, t0, 2000);
        assert_eq!(press(&mut app, 'o'), Effect::None);
        at(&mut app, t0, 3100);
        assert_eq!(press(&mut app, 'o'), Effect::AnswerAsk);

        // `n` as a release does nothing.
        let mut app = with_ask(&ALL);
        let n = KeyEvent::new_with_kind(
            KeyCode::Char('n'),
            KeyModifiers::NONE,
            KeyEventKind::Release,
        );
        assert_eq!(app.on_key(&n), Effect::None);
        assert!(chat(&app).ask_open());

        // An unbound chord and a resize each restart the period.
        let mut app = with_ask(&ALL);
        let t0 = app.now;
        at(&mut app, t0, 900);
        app.on_key(&code(KeyCode::F(5)));
        at(&mut app, t0, 1500);
        assert_eq!(press(&mut app, 'o'), Effect::None);
        at(&mut app, t0, 3000);
        app.resize(100, 30);
        at(&mut app, t0, 3500);
        assert_eq!(press(&mut app, 'o'), Effect::None);
        at(&mut app, t0, 4600);
        assert_eq!(press(&mut app, 'o'), Effect::AnswerAsk);
    }

    #[test]
    fn s04_a_scope_that_is_not_offered_does_nothing() {
        let mut app = with_ask(&[Scope::Once]);
        let t0 = app.now;
        at(&mut app, t0, 1500);
        for (i, c) in ['t', 's', 'a'].into_iter().enumerate() {
            at(&mut app, t0, 3000 * (i as u64 + 1));
            assert_eq!(press(&mut app, c), Effect::None, "{c}");
        }
        assert!(!chat(&app).ask().expect("open").confirming());
        assert_eq!(answer(&mut app), None);
        at(&mut app, t0, 90_000);
        assert_eq!(press(&mut app, 'o'), Effect::AnswerAsk);
    }

    #[test]
    fn s05_always_goes_through_a_confirm_with_its_own_quiet_period() {
        let mut app = with_ask(&ALL);
        let t0 = app.now;
        at(&mut app, t0, 1500);
        assert_eq!(press(&mut app, 'a'), Effect::None);
        assert!(chat(&app).ask().expect("open").confirming());
        // `l` goes back to the prompt.
        at(&mut app, t0, 1600);
        assert_eq!(press(&mut app, 'l'), Effect::None);
        assert!(!chat(&app).ask().expect("open").confirming());
        // `a` again after its quiet period, then `y` inside the confirm's own: ignored, confirm stays.
        at(&mut app, t0, 3000);
        press(&mut app, 'a');
        at(&mut app, t0, 3500);
        assert_eq!(press(&mut app, 'y'), Effect::None);
        assert!(chat(&app).ask().expect("open").confirming());
        // Esc and Enter in the confirm cancel it, and never deny.
        for (i, cancel) in [KeyCode::Esc, KeyCode::Enter].into_iter().enumerate() {
            let base = 6000 + 3000 * (i as u64);
            if i > 0 {
                at(&mut app, t0, base);
                press(&mut app, 'a');
                assert!(chat(&app).ask().expect("open").confirming());
            }
            at(&mut app, t0, base + 100);
            assert_eq!(app.on_key(&code(cancel)), Effect::None);
            assert!(chat(&app).ask_open());
            assert!(!chat(&app).ask().expect("open").confirming());
            assert_eq!(answer(&mut app), None);
        }
        // `a`, then `y` after its quiet period: Always.
        at(&mut app, t0, 20_000);
        press(&mut app, 'a');
        at(&mut app, t0, 21_100);
        assert_eq!(press(&mut app, 'y'), Effect::AnswerAsk);
        assert_eq!(
            answer(&mut app),
            Some((AskId("a1".into()), AskAnswer::Scope(Scope::Always)))
        );
        read_only_store_confirm_still_answers_always();
    }

    /// S05's read-only half: the confirm opens and still answers Always (its words are B3's).
    fn read_only_store_confirm_still_answers_always() {
        let mut app = with_ask(&ALL);
        app.chat
            .as_mut()
            .expect("chat")
            .set_store_read_only(Some("a newer version wrote it"));
        let t0 = app.now;
        at(&mut app, t0, 1500);
        press(&mut app, 'a');
        assert!(chat(&app).ask().expect("open").confirming());
        assert_eq!(
            chat(&app).store_read_only(),
            Some("a newer version wrote it")
        );
        at(&mut app, t0, 2600);
        assert_eq!(press(&mut app, 'y'), Effect::AnswerAsk);
    }

    #[test]
    fn s06_esc_denies_only_and_x_denies_and_stops_in_every_state() {
        // Esc during arming denies this call only.
        let mut app = with_ask(&ALL);
        assert_eq!(app.on_key(&code(KeyCode::Esc)), Effect::AnswerAsk);
        assert_eq!(
            answer(&mut app),
            Some((AskId("a1".into()), AskAnswer::Deny))
        );
        assert!(chat(&app).streaming(), "the turn goes on");
        // `n` after arming, the same.
        let mut app = with_ask(&ALL);
        let t0 = app.now;
        at(&mut app, t0, 2000);
        assert_eq!(press(&mut app, 'n'), Effect::AnswerAsk);
        assert_eq!(
            answer(&mut app),
            Some((AskId("a1".into()), AskAnswer::Deny))
        );
        // `x` during arming, armed, and inside the confirm: exactly one effect.
        for wait in [0_u64, 2000] {
            let mut app = with_ask(&ALL);
            let t0 = app.now;
            at(&mut app, t0, wait);
            assert_eq!(press(&mut app, 'x'), Effect::AnswerAsk);
            assert_eq!(
                answer(&mut app),
                Some((AskId("a1".into()), AskAnswer::DenyAndStop))
            );
            assert_eq!(answer(&mut app), None, "one answer");
            assert!(!chat(&app).streaming());
        }
        let mut app = with_ask(&ALL);
        let t0 = app.now;
        at(&mut app, t0, 2000);
        press(&mut app, 'a');
        assert!(chat(&app).ask().expect("open").confirming());
        assert_eq!(press(&mut app, 'x'), Effect::AnswerAsk);
        assert_eq!(
            answer(&mut app),
            Some((AskId("a1".into()), AskAnswer::DenyAndStop))
        );
    }

    #[test]
    fn s08_an_old_generation_ask_is_dropped_and_new_finalises() {
        let mut app = asked(100, 30, "hi");
        let stale = ChatEnvelope {
            generation: app.chat_generation() + 3,
            msg: ChatMsg::Ask(view("a1", "c1", &ALL)),
        };
        app.on_chat_msg(stale);
        assert!(!chat(&app).ask_open());

        let mut app = with_ask(&ALL);
        app.on_key(&alt('x'));
        assert_eq!(press(&mut app, 'y'), Effect::ClearChat);
        assert!(!chat(&app).ask_open());
        assert!(chat(&app).entries().is_empty());
    }

    #[test]
    fn s09_a_step_reset_keeps_the_tool_lines() {
        let (mut chat, now) = streaming();
        feed(&mut chat, ChatMsg::StepStarted, now);
        feed(&mut chat, started("c1"), now);
        feed(
            &mut chat,
            finished("c1", ToolOutcome::Ok { bytes: 10 }),
            now,
        );
        feed(&mut chat, text("partial answer"), now);
        feed(
            &mut chat,
            ChatMsg::StepReset {
                note: safe("trying again"),
            },
            now,
        );
        assert_eq!(tool_lines(&chat).len(), 1);
        assert!(
            !chat
                .entries()
                .iter()
                .any(|e| matches!(e, Entry::Assistant(_)))
        );
    }

    #[test]
    fn s15_a_finished_event_for_a_trimmed_entry_is_a_no_op() {
        let (mut chat, now) = streaming();
        feed(&mut chat, started("c1"), now);
        let big = "x".repeat(crate::chat::state::TRANSCRIPT_CAP + 10);
        feed(&mut chat, text(&big), now);
        chat.tick(now);
        assert!(chat.trimmed());
        assert!(tool_lines(&chat).is_empty());
        let before = chat.entries().len();
        feed(&mut chat, finished("c1", ToolOutcome::Ok { bytes: 1 }), now);
        assert_eq!(chat.entries().len(), before);
    }

    #[test]
    fn s16_a_reset_after_a_tool_step_keeps_the_earlier_tool_lines() {
        let (mut chat, now) = streaming();
        feed(&mut chat, ChatMsg::StepStarted, now);
        feed(&mut chat, started("c1"), now);
        feed(&mut chat, finished("c1", ToolOutcome::Ok { bytes: 5 }), now);
        feed(&mut chat, ChatMsg::StepStarted, now);
        feed(&mut chat, started("c2"), now);
        feed(&mut chat, text("second step"), now);
        feed(
            &mut chat,
            ChatMsg::StepReset {
                note: safe("again"),
            },
            now,
        );
        let ids: Vec<&str> = tool_lines(&chat)
            .iter()
            .map(|l| l.call_id.as_str())
            .collect();
        assert_eq!(ids, ["c1", "c2"]);
    }

    #[test]
    fn s17_an_unknown_call_id_changes_nothing() {
        let (mut chat, now) = streaming();
        let before = chat.entries().to_vec();
        feed(&mut chat, finished("nope", ToolOutcome::Stopped), now);
        feed(
            &mut chat,
            ChatMsg::ToolProgress {
                call_id: safe("nope"),
                text: safe("x"),
            },
            now,
        );
        assert_eq!(chat.entries(), before.as_slice());
    }

    #[test]
    fn s18_stop_close_clear_and_retry_finalise_the_open_ask() {
        let open = || {
            let (mut chat, now) = streaming();
            feed(&mut chat, started("c1"), now);
            feed(&mut chat, ChatMsg::Ask(view("a1", "c1", &ALL)), now);
            assert!(chat.ask_open());
            (chat, now)
        };
        let stopped = |chat: &ChatState| {
            assert!(!chat.ask_open());
            let lines = tool_lines(chat);
            assert!(
                lines
                    .iter()
                    .all(|l| l.outcome == Some(ToolOutcome::Stopped) && !l.waiting)
            );
        };
        let (mut chat, now) = open();
        assert_eq!(key(&mut chat, 'x', now), Outcome::Answer);
        stopped(&chat);
        let (mut chat, now) = open();
        assert!(matches!(
            chat.apply(Action::ChatClose, now),
            Outcome::Close { cancel: true }
        ));
        stopped(&chat);
        let (mut chat, now) = open();
        chat.apply(Action::ChatNew, now);
        assert!(matches!(
            chat.apply(Action::Insert('y'), now),
            Outcome::Cleared { cancel: true }
        ));
        assert!(!chat.ask_open());
        assert!(chat.entries().is_empty());
        let (mut chat, now) = open();
        assert!(matches!(
            chat.apply(Action::ChatRetry, now),
            Outcome::Start { .. }
        ));
        assert!(!chat.ask_open());
        assert!(tool_lines(&chat).is_empty(), "retry drops the old step");
    }

    #[test]
    fn s21_scrolling_restarts_the_period_and_never_answers() {
        let mut app = with_ask(&ALL);
        let t0 = app.now;
        at(&mut app, t0, 2000);
        assert_eq!(app.on_key(&code(KeyCode::PageUp)), Effect::None);
        assert!(!chat(&app).follow());
        at(&mut app, t0, 2500);
        assert_eq!(press(&mut app, 'o'), Effect::None, "restarted by PgUp");
        at(&mut app, t0, 4000);
        assert_eq!(app.on_key(&code(KeyCode::End)), Effect::None);
        assert!(chat(&app).follow());
        assert_eq!(app.on_key(&code(KeyCode::PageDown)), Effect::None);
        assert!(chat(&app).ask_open());
        assert_eq!(answer(&mut app), None);
    }

    #[test]
    fn s22_paste_goes_to_the_text_inputs_and_is_dropped_while_an_ask_is_pending() {
        let mut app = found(100, 30);
        app.focus = Focus::Targets;
        press(&mut app, 'e');
        assert_eq!(app.on_paste("alpha beta"), Effect::None);
        match &app.mode {
            InputMode::EditTargets(input) => assert!(input.text().ends_with("alpha beta")),
            other => panic!("not editing the targets: {other:?}"),
        }
        let mut app = found(100, 30);
        press(&mut app, '/');
        app.on_paste("gpu");
        match &app.mode {
            InputMode::Filter(input) => assert_eq!(input.text(), "gpu"),
            other => panic!("not filtering: {other:?}"),
        }
        // Chat mode, the help modal and the viewer, all over an open prompt.
        for modal in [None, Some('h'), Some('v')] {
            let mut app = with_ask(&ALL);
            let t0 = app.now;
            at(&mut app, t0, 2000);
            match modal {
                Some('h') => {
                    app.on_key(&alt('h'));
                }
                Some(_) => {
                    press(&mut app, 'v');
                }
                None => {}
            }
            at(&mut app, t0, 4000);
            assert_eq!(app.on_paste("oay\ns"), Effect::None);
            assert!(chat(&app).ask_open());
            assert_eq!(chat(&app).input().text(), "");
            assert_eq!(answer(&mut app), None);
        }
    }

    #[test]
    fn s23_a_pasted_newline_never_submits() {
        let mut app = opened(100, 30);
        assert_eq!(app.on_paste("a\nb"), Effect::None);
        assert_eq!(chat(&app).input().text(), "a b");
        assert_eq!(app.chat_last_user(), None);
        assert_eq!(app.on_paste("c\r\nd\te"), Effect::None);
        assert_eq!(chat(&app).input().text(), "a bc  d e");
    }

    #[test]
    fn s25_a_deny_flashes_the_stop_hint_for_three_seconds() {
        let (mut chat, now) = streaming();
        feed(&mut chat, started("c1"), now);
        feed(&mut chat, ChatMsg::Ask(view("a1", "c1", &ALL)), now);
        assert_eq!(key(&mut chat, 'n', now), Outcome::Answer);
        assert_eq!(chat.flash(now), Some(copy::FLASH_DENIED_STOP));
        assert!(!copy::FLASH_DENIED_STOP.contains("Esc"));
        assert_eq!(chat.flash(now + ms(2900)), Some(copy::FLASH_DENIED_STOP));
        assert_eq!(chat.flash(now + ms(3000)), None);
        assert!(chat.tick(now + ms(3000)), "the expiry redraws");
    }

    #[test]
    fn h07_type_ahead_that_runs_past_the_prompt_approves_nothing() {
        let mut app = asked(100, 30, "hi");
        let t0 = app.now;
        let typed = "yes so always yes so always\r";
        for (i, c) in typed.chars().enumerate() {
            let ms_at = 80 * (i as u64);
            at(&mut app, t0, ms_at);
            if i == 3 {
                let c1 = msg(&app, started("c1"));
                app.on_chat_msg(c1);
                let ask = msg(&app, ChatMsg::Ask(view("a1", "c1", &ALL)));
                app.on_chat_msg(ask);
            }
            let effect = if c == '\r' {
                app.on_key(&code(KeyCode::Enter))
            } else {
                press(&mut app, c)
            };
            assert_eq!(effect, Effect::None, "key {i} {c:?}");
        }
        assert!(chat(&app).ask_open());
        assert_eq!(answer(&mut app), None);
        assert_eq!(chat(&app).input().text(), "yes", "the draft is untouched");
    }

    #[test]
    fn h07b_a_paste_while_the_prompt_is_open_approves_nothing() {
        let mut app = with_ask(&ALL);
        let t0 = app.now;
        at(&mut app, t0, 3000);
        for pasted in ["oay", "s", "o"] {
            assert_eq!(app.on_paste(pasted), Effect::None);
        }
        assert_eq!(answer(&mut app), None);
        at(&mut app, t0, 3500);
        assert_eq!(press(&mut app, 'o'), Effect::None, "the paste restarted it");
        assert!(chat(&app).ask_open());
    }

    #[test]
    fn h07c_typing_the_word_always_approves_nothing() {
        let mut app = with_ask(&ALL);
        let t0 = app.now;
        at(&mut app, t0, 2000);
        let mut t = 2000;
        for c in ['a', 'l', 'w', 'a', 'y'] {
            press(&mut app, c);
            t += 80;
            at(&mut app, t0, t);
        }
        assert_eq!(answer(&mut app), None);
        assert!(chat(&app).ask_open());
        assert!(!chat(&app).ask().expect("open").confirming());
    }

    #[test]
    fn h09_state_an_answer_for_a_cancelled_ask_leaves_the_new_ask_alone() {
        let (mut chat, now) = streaming();
        feed(&mut chat, started("c1"), now);
        feed(&mut chat, ChatMsg::Ask(view("a1", "c1", &ALL)), now);
        // The first ask is cancelled before its answer is taken.
        let later = now + ms(2000);
        assert_eq!(key(&mut chat, 'n', later), Outcome::Answer);
        chat.finalise_open();
        assert_eq!(chat.take_ask_answer(), None, "a stale answer is dropped");
        // A new ask opens and gets its own answer.
        feed(&mut chat, started("c2"), later);
        feed(&mut chat, ChatMsg::Ask(view("a2", "c2", &ALL)), later);
        let armed = later + ms(2000);
        assert_eq!(key(&mut chat, 'o', armed), Outcome::Answer);
        assert_eq!(
            chat.take_ask_answer(),
            Some((AskId("a2".into()), AskAnswer::Scope(Scope::Once)))
        );
    }
}
