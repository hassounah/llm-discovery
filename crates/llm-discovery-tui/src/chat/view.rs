//! Drawing the chat pane (§8, D58, D59). It reads the state and never changes it, apart from the
//! scroll cells the state keeps for exactly that purpose. Every string that came from a server is a
//! [`SafeText`] already; the labels here are constants.

use ratatui::Frame;
use ratatui::layout::{Constraint, Layout, Position, Rect};
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Clear, Paragraph};

use super::copy;
use super::state::{ChatState, Entry, Status, ToolLine};
use super::task::SafeText;
use crate::app::{App, InputMode};
use crate::groups;
use crate::style::Styles;
use crate::ui::approval;
use crate::ui::modals::wrap_rows;

/// The role label of what the user sent.
pub const LABEL_USER: &str = "You: ";
/// The role label of what the model said.
pub const LABEL_AI: &str = "AI: ";
/// The role label of shown reasoning.
pub const LABEL_THINKING: &str = "[thinking] ";
/// Stands where hidden reasoning was (D59).
pub const THINKING_HIDDEN: &str = "[thinking… Alt-S to show]";
/// The marker in the pane's bottom border while text arrives below the part being read.
pub const NEW_BELOW: &str = "new text below · End to jump";
/// The label of the input box.
pub const INPUT_TITLE: &str = "Message";
/// The input prompt.
pub const PROMPT: &str = "> ";
/// The spinner label while a reply runs.
pub const GENERATING: &str = "generating…";
/// The spinner label when no first byte has come for a while.
pub const LOADING: &str = "loading model…";
/// Shown when the oldest text was dropped to stay under the cap.
pub const TRIMMED: &str = "(earlier text is not shown here; the model may still see it)";
/// The title when no model is set. Not reachable through the app; kept so the view cannot panic.
pub const NO_MODEL: &str = "chat";
/// The empty-transcript hint.
pub const EMPTY_HINT: &str = "Type a message and press Enter. Alt-H shows the keys.";

/// The footer with every key, at full width.
pub const FOOTER_FULL: &str = "Enter send · Esc stop · Alt-S reasoning · Alt-A retry · Alt-X new · Alt-H help · Alt-W folders · Ctrl-D close · Ctrl-C quit";
/// The same, with the separators shrunk to two spaces.
pub const FOOTER_COMPACT: &str = "Enter send  Esc stop  Alt-S reasoning  Alt-A retry  Alt-X new  Alt-H help  Ctrl-D close  Ctrl-C quit";
/// The keys that stay below that width; the help modal holds the rest.
pub const FOOTER_NARROW: &str = "Esc stop · Alt-H help · Ctrl-D close · Ctrl-C quit";

/// The footer line that fits `width` columns.
#[must_use]
pub fn footer_text(width: usize) -> &'static str {
    [FOOTER_FULL, FOOTER_COMPACT]
        .into_iter()
        .find(|t| t.chars().count() <= width)
        .unwrap_or(FOOTER_NARROW)
}

/// The rows of the transcript, wrapped to `width`, with a blank row between entries.
#[must_use]
pub fn transcript_rows(chat: &ChatState, width: usize, styles: &Styles) -> Vec<Line<'static>> {
    let mut rows: Vec<Line<'static>> = Vec::new();
    for (i, entry) in chat.entries().iter().enumerate() {
        if i > 0 {
            rows.push(Line::raw(""));
        }
        match entry {
            Entry::User(t) => rows.extend(labelled(
                LABEL_USER,
                t,
                width,
                styles.title(true),
                Style::default(),
            )),
            Entry::Assistant(t) => rows.extend(labelled(
                LABEL_AI,
                t,
                width,
                styles.title(true),
                Style::default(),
            )),
            Entry::Reasoning(t) if chat.show_reasoning() => rows.extend(labelled(
                LABEL_THINKING,
                t,
                width,
                styles.dim(),
                styles.dim(),
            )),
            Entry::Reasoning(_) => rows.push(Line::styled(THINKING_HIDDEN, styles.dim())),
            Entry::Note(t) => rows.extend(wrap_rows(t.as_str(), width, styles.dim())),
            Entry::Error(t) => rows.extend(wrap_rows(t.as_str(), width, styles.error())),
            Entry::Tool(line) => {
                let style = if line.waiting && line.outcome.is_none() {
                    styles.warn()
                } else {
                    styles.dim()
                };
                rows.extend(wrap_rows(&tool_line_text(line), width, style));
            }
        }
    }
    if chat.trimmed() {
        rows.insert(0, Line::styled(TRIMMED, styles.dim()));
    }
    rows
}

/// The text of a tool line (H17): `tool: <name> "<path>" · <outcome>`. A path the model chose is drawn
/// in quotes, with its own quotes and backslashes escaped, so it cannot end early and pose as the
/// outcome segment. The outcome segment comes from the library's exchange only. The subject label the
/// library gave for an ask is drawn the same way, since it began as a model path too.
fn tool_line_text(line: &ToolLine) -> String {
    let quoted = |t: &SafeText| {
        format!(
            "\"{}\"",
            t.as_str().replace('\\', "\\\\").replace('"', "\\\"")
        )
    };
    let mut text = format!("tool: {}", line.tool.as_str());
    if let Some(shown) = line.label.as_ref().or(line.target.as_ref()) {
        text.push(' ');
        text.push_str(&quoted(shown));
    }
    if let Some(outcome) = &line.outcome {
        text.push_str(" · ");
        text.push_str(&copy::outcome(outcome));
    } else if line.waiting {
        text.push_str(" · ");
        text.push_str(copy::WAITING_FOR_YOU);
    } else if line.progress {
        text.push('…');
    }
    text
}

/// `text` under `label`: each paragraph wrapped to `width`, and the label drawn in `label_style` on
/// the first row.
fn labelled(
    label: &str,
    text: &SafeText,
    width: usize,
    label_style: Style,
    body_style: Style,
) -> Vec<Line<'static>> {
    let body = text.as_str().replace('\t', "    ");
    let mut rows: Vec<Line<'static>> = Vec::new();
    for (i, paragraph) in body.split('\n').enumerate() {
        let source = if i == 0 {
            format!("{label}{paragraph}")
        } else {
            paragraph.to_owned()
        };
        rows.extend(wrap_rows(&source, width, body_style));
    }
    if let Some(first) = rows.first_mut() {
        let whole = first.to_string();
        if let Some(rest) = whole.strip_prefix(label) {
            *first = Line::from(vec![
                Span::styled(label.to_owned(), label_style),
                Span::styled(rest.to_owned(), body_style),
            ]);
        }
    }
    rows
}

/// The pane title: `model · provider · origin`.
fn title(app: &App) -> String {
    let Some(model) = &app.chat_model else {
        return NO_MODEL.to_owned();
    };
    let endpoint = &model.endpoint;
    let provider = endpoint
        .provider_name
        .as_deref()
        .or_else(|| {
            endpoint
                .provider
                .as_ref()
                .map(llm_discovery::ProviderId::as_str)
        })
        .unwrap_or("unknown provider");
    let text = format!(
        "{} · {} · {}",
        model.id(),
        provider,
        groups::origin(endpoint)
    );
    SafeText::line(&text).as_str().to_owned()
}

/// The right-hand part of the title: the spinner label while a reply runs, then the usage.
fn status_text(chat: &ChatState, app: &App, styles: &Styles) -> Option<String> {
    let label = match chat.status(app.now) {
        Status::Idle => {
            return chat
                .usage()
                .map(|u| format!("in {} · out {}", u.input, u.output));
        }
        Status::Generating => GENERATING,
        Status::Loading => LOADING,
    };
    // The spinner frame moves only when colour is on: with NO_COLOR the screen holds still.
    let frame = if styles.animated() {
        ['|', '/', '-', '\\'][chat.spinner_phase(app.now) % 4]
    } else {
        '*'
    };
    Some(format!("{frame} {label}"))
}

/// Draws the pane into `area`.
pub fn draw(frame: &mut Frame, area: Rect, app: &App, styles: &Styles) {
    let Some(chat) = &app.chat else {
        return;
    };
    let mut block = Block::bordered().title(Line::styled(title(app), styles.title(true)));
    if let Some(status) = status_text(chat, app, styles) {
        block = block.title(Line::styled(status, styles.warn()).right_aligned());
    }
    let new_below = chat.new_below() && !chat.follow();
    if new_below {
        block = block.title_bottom(Line::styled(NEW_BELOW, styles.warn()));
    }
    // The file tools' state, dim, on the right of the bottom border: it takes no row, and it gives way to the
    // "new text below" marker (PU-H2).
    let taken = if new_below {
        NEW_BELOW.chars().count() + 2
    } else {
        0
    };
    let room = usize::from(area.width).saturating_sub(2 + taken);
    let line = if chat.tools_off_after_reply() {
        Some(copy::status_line_after_reply(room))
    } else {
        copy::status_line(chat.tools_state(), room)
    };
    if let Some(line) = line {
        block = block.title_bottom(Line::styled(line, styles.dim()).right_aligned());
    }
    let inner = block.inner(area);
    frame.render_widget(Clear, area);
    frame.render_widget(block, area);
    if inner.width == 0 || inner.height == 0 {
        return;
    }
    let width = usize::from(inner.width);
    let notice_rows = chat
        .notice()
        .map(|n| wrap_rows(n.as_str(), width, styles.warn()))
        .unwrap_or_default();
    let notice_height = u16::try_from(notice_rows.len())
        .unwrap_or(u16::MAX)
        .min(inner.height.saturating_sub(4));
    // An open prompt replaces the input box; the draft is kept. The transcript gives up rows first.
    let prompt = chat.ask().map(|p| {
        let opts = approval::Opts {
            confirm: p.confirming(),
            ready: chat.ask_ready(app.now),
            armed: p.armed(app.now),
            read_only: chat.store_read_only(),
            tainted: chat.read_text_this_turn(),
        };
        let built = approval::build(
            &p.view,
            &opts,
            inner.width.saturating_sub(2),
            inner.height,
            inner.height.saturating_sub(notice_height),
        );
        chat.set_pane(
            inner.width.saturating_sub(2),
            inner.height,
            inner.height.saturating_sub(notice_height),
        );
        // the first draw starts the quiet period, once the frame is on the terminal (ID23)
        chat.note_prompt_rendered();
        (p, opts, built)
    });
    let bottom = prompt
        .as_ref()
        .map_or(3.min(inner.height), |(_, _, built)| built.height);
    let [notice_area, transcript_area, input_area] = Layout::vertical([
        Constraint::Length(notice_height),
        Constraint::Min(0),
        Constraint::Length(bottom),
    ])
    .areas(inner);
    frame.render_widget(
        Paragraph::new(
            notice_rows
                .into_iter()
                .take(usize::from(notice_height))
                .collect::<Vec<_>>(),
        ),
        notice_area,
    );
    draw_transcript(frame, transcript_area, chat, styles);
    if let Some((p, opts, built)) = &prompt {
        let at_prompt = matches!(app.mode, InputMode::Chat);
        approval::draw(frame, input_area, &p.view, built, opts, at_prompt, styles);
    } else {
        draw_input(frame, input_area, app, chat, styles);
    }
}

fn draw_transcript(frame: &mut Frame, area: Rect, chat: &ChatState, styles: &Styles) {
    if area.height == 0 || area.width == 0 {
        return;
    }
    let height = usize::from(area.height);
    let mut rows = transcript_rows(chat, usize::from(area.width), styles);
    if rows.is_empty() {
        rows.push(Line::styled(EMPTY_HINT, styles.dim()));
    }
    let first = chat.window(rows.len(), height);
    let visible: Vec<Line> = rows.into_iter().skip(first).take(height).collect();
    frame.render_widget(Paragraph::new(visible), area);
}

fn draw_input(frame: &mut Frame, area: Rect, app: &App, chat: &ChatState, styles: &Styles) {
    let block = Block::bordered().title(Line::styled(INPUT_TITLE, styles.dim()));
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.width == 0 || inner.height == 0 {
        return;
    }
    let room = usize::from(inner.width)
        .saturating_sub(PROMPT.chars().count())
        .max(1);
    let cursor = chat.input().cursor();
    // Scroll the line sideways so the cursor stays in view.
    let start = (cursor + 1).saturating_sub(room);
    let shown: String = chat.input().text().chars().skip(start).take(room).collect();
    frame.render_widget(
        Paragraph::new(Line::from(vec![
            Span::styled(PROMPT, styles.dim()),
            Span::raw(shown),
        ])),
        inner,
    );
    if matches!(app.mode, InputMode::Chat) {
        let x =
            inner.x + u16::try_from(PROMPT.chars().count() + cursor - start).unwrap_or(u16::MAX);
        frame.set_cursor_position(Position::new(
            x.min(inner.right().saturating_sub(1)),
            inner.y,
        ));
    }
}

/// The footer of the chat: a flash or the question first, otherwise every key.
pub fn draw_footer(frame: &mut Frame, area: Rect, app: &App, styles: &Styles) {
    let Some(chat) = &app.chat else {
        return;
    };
    let line = if chat.confirming_new() {
        Line::styled(super::state::CONFIRM_NEW, styles.warn())
    } else if let Some(flash) = chat.flash(app.now) {
        Line::styled(flash.to_owned(), styles.warn())
    } else if let Some(prompt) = chat.ask() {
        // While a prompt is open the footer lists its keys, never the chat's (PU-H6, PU-H7).
        // A question the prompt shows cut says nothing of `y`: it is answered in the viewer (ID12).
        let text = if prompt.confirming() && !chat.confirm_cut() {
            copy::ALWAYS_CONFIRM_KEYS.to_owned()
        } else if chat.ask_gated() {
            // the approve keys do nothing now: the footer must not list them (UX H1)
            copy::FOOTER_ASK_GATED.to_owned()
        } else {
            // a dropped write note leaves the disclosure to the footer
            copy::footer_ask(usize::from(area.width), chat.ask_note_dropped())
        };
        Line::styled(text, styles.dim())
    } else {
        Line::styled(footer_text(usize::from(area.width)), styles.dim())
    };
    frame.render_widget(Paragraph::new(line), area);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::task::{ChatEnvelope, ChatMsg};
    use crate::keymap::Action;
    use crate::style::ColorMode;
    use std::time::Instant;

    fn plain() -> Styles {
        Styles::new(ColorMode::Plain)
    }

    fn texts(rows: &[Line<'_>]) -> Vec<String> {
        rows.iter().map(ToString::to_string).collect()
    }

    fn chat_with(entries: &[(&str, ChatMsg)]) -> ChatState {
        let now = Instant::now();
        let mut chat = ChatState::new();
        for c in "hello".chars() {
            chat.apply(Action::Insert(c), now);
        }
        chat.apply(Action::ChatSend, now);
        for (_, msg) in entries {
            let generation = chat.generation();
            chat.on_msg(
                ChatEnvelope {
                    generation,
                    msg: msg.clone(),
                },
                now,
            );
        }
        chat.tick(now);
        chat
    }

    #[test]
    fn the_footer_picks_the_longest_form_that_fits() {
        assert_eq!(footer_text(200), FOOTER_FULL);
        assert_eq!(footer_text(FOOTER_FULL.chars().count()), FOOTER_FULL);
        assert_eq!(footer_text(FOOTER_FULL.chars().count() - 1), FOOTER_COMPACT);
        assert_eq!(footer_text(FOOTER_COMPACT.chars().count()), FOOTER_COMPACT);
        assert_eq!(footer_text(99), FOOTER_NARROW);
        assert_eq!(footer_text(80), FOOTER_NARROW);
        assert_eq!(footer_text(0), FOOTER_NARROW);
    }

    #[test]
    fn the_footer_lists_every_key_and_no_function_key() {
        for key in [
            "Enter", "Esc", "Alt-S", "Alt-A", "Alt-X", "Alt-H", "Ctrl-D", "Ctrl-C",
        ] {
            assert!(FOOTER_FULL.contains(key), "{key}");
            assert!(FOOTER_COMPACT.contains(key), "{key}");
        }
        for text in [FOOTER_FULL, FOOTER_COMPACT, FOOTER_NARROW] {
            assert!(!text.contains("F1") && !text.contains("F2") && !text.contains("F5"));
        }
        assert!(FOOTER_NARROW.contains("Esc") && FOOTER_NARROW.contains("Alt-H"));
    }

    #[test]
    fn roles_have_text_labels() {
        let chat = chat_with(&[("", ChatMsg::Text(SafeText::multiline("Hi there")))]);
        let rows = texts(&transcript_rows(&chat, 60, &plain()));
        assert_eq!(rows, ["You: hello", "", "AI: Hi there"]);
    }

    #[test]
    fn long_text_wraps_and_keeps_paragraphs() {
        let chat = chat_with(&[(
            "",
            ChatMsg::Text(SafeText::multiline("one two three four five six\n\nnext")),
        )]);
        let rows = texts(&transcript_rows(&chat, 14, &plain()));
        assert_eq!(
            rows,
            [
                "You: hello",
                "",
                "AI: one two",
                "three four",
                "five six",
                "",
                "next"
            ]
        );
    }

    #[test]
    fn hidden_reasoning_leaves_one_marker_and_shown_reasoning_is_labelled() {
        let mut chat = chat_with(&[
            (
                "",
                ChatMsg::Reasoning(SafeText::multiline("hmm\nlet me see")),
            ),
            ("", ChatMsg::Text(SafeText::multiline("answer"))),
        ]);
        let hidden = texts(&transcript_rows(&chat, 60, &plain()));
        assert_eq!(
            hidden,
            [
                "You: hello",
                "",
                "[thinking… Alt-S to show]",
                "",
                "AI: answer"
            ]
        );
        chat.apply(Action::ChatReasoning, Instant::now());
        let shown = texts(&transcript_rows(&chat, 60, &plain()));
        assert_eq!(
            shown,
            [
                "You: hello",
                "",
                "[thinking] hmm",
                "let me see",
                "",
                "AI: answer"
            ]
        );
    }

    #[test]
    fn the_input_line_title_and_notice_helpers_are_safe_with_no_model() {
        let app = App::new(100, 30);
        assert_eq!(title(&app), "chat");
    }
}
