//! The help and warnings modals.

use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Clear, Paragraph};

use crate::app::{App, Modal};
use crate::chat::ask::ToolsState;
use crate::chat::copy;
use crate::keymap::{self, Mode};
use crate::style::Styles;
use crate::ui::{approval, dirs};
use crate::view;

/// The rectangle of a modal: centred, at most 80x24, never larger than `area`.
#[must_use]
pub fn modal_area(area: Rect) -> Rect {
    let width = area.width.min(80);
    let height = area.height.min(24);
    Rect::new(
        area.x + (area.width - width) / 2,
        area.y + (area.height - height) / 2,
        width,
        height,
    )
}

/// The lines of the help modal for the mode it was opened from, generated from the keymap table. From
/// Normal these are exactly the Normal rows and the global ones. From Chat they are the chat rows, the
/// typed fallback and the notes about the pane.
#[must_use]
pub fn help_lines(origin: Mode) -> Vec<String> {
    let mut lines: Vec<String> = keymap::help_rows(origin)
        .map(|b| format!("{:<30} {}", b.keys, b.help))
        .collect();
    if origin == Mode::Chat {
        lines.push(view::CHAT_HELP_TYPED.to_owned());
        lines.push(view::CHAT_HELP_ONE_LINE.to_owned());
        lines.push(view::CHAT_HELP_PROMPT.to_owned());
        lines.push(view::CHAT_HELP_TOOLS.to_owned());
        lines.push(view::CHAT_HELP_CONTEXT.to_owned());
    }
    lines
}

/// `text` wrapped at spaces into rows of at most `width` characters (a word longer than a row is
/// cut), each with `style`. Wrapping happens here, not in the widget, so the number of rows is
/// known and the scroll range can be exact.
pub(crate) fn wrap_rows(text: &str, width: usize, style: Style) -> Vec<Line<'static>> {
    let width = width.max(1);
    let mut rows: Vec<String> = Vec::new();
    let mut row = String::new();
    let mut row_len = 0;
    for (i, word) in text.split(' ').enumerate() {
        let word_len = display_width(word);
        if i > 0 && row_len + 1 + word_len <= width {
            row.push(' ');
            row.push_str(word);
            row_len += 1 + word_len;
            continue;
        }
        if i > 0 {
            rows.push(std::mem::take(&mut row));
        }
        // A word of its own row, cut when it is longer than the row.
        let mut pieces = split_by_width(word, width);
        let last = pieces.pop().unwrap_or_default();
        rows.extend(pieces);
        row_len = display_width(&last);
        row = last;
    }
    rows.push(row);
    rows.into_iter().map(|r| Line::styled(r, style)).collect()
}

/// The columns `text` takes on screen: a fullwidth or CJK character takes two, a combining mark none. Rows are
/// counted and cut by this, never by characters, so wide text cannot run past its row unseen (ID23).
#[must_use]
pub(crate) fn display_width(text: &str) -> usize {
    Span::raw(text).width()
}

/// `word` cut into pieces of at most `width` columns, each holding whole characters. A character wider than
/// the row still gets a row of its own.
fn split_by_width(word: &str, width: usize) -> Vec<String> {
    let mut pieces = Vec::new();
    let mut piece = String::new();
    // Whole grapheme clusters, and the whole candidate measured, never a sum of single characters: a joiner or a
    // variation selector changes the width of what came before it.
    for grapheme in Span::raw(word).styled_graphemes(Style::default()) {
        let before = piece.len();
        piece.push_str(grapheme.symbol);
        if display_width(&piece) > width && before > 0 {
            let cluster = piece.split_off(before);
            pieces.push(std::mem::replace(&mut piece, cluster));
        }
    }
    pieces.push(piece);
    pieces
}

/// The title and every row of `modal`, wrapped to `width`.
fn modal_rows(
    modal: Modal,
    app: &App,
    styles: &Styles,
    width: usize,
) -> (&'static str, Vec<Line<'static>>) {
    let plain = Style::default();
    match modal {
        Modal::Help => {
            let origin = if app.chat_behind_modal {
                Mode::Chat
            } else {
                Mode::Normal
            };
            let cache = app.cache_path.as_deref().unwrap_or(view::HELP_NO_CACHE);
            let mut lines: Vec<Line> = help_lines(origin)
                .iter()
                .flat_map(|l| wrap_rows(l, width, plain))
                .collect();
            if origin == Mode::Chat {
                return (view::HELP_TITLE, lines);
            }
            lines.push(Line::raw(""));
            lines.extend(wrap_rows(view::HELP_SCOPE, width, styles.dim()));
            lines.extend(wrap_rows(
                &format!("{}{}", view::HELP_CACHE, view::render_safe(cache)),
                width,
                styles.dim(),
            ));
            (view::HELP_TITLE, lines)
        }
        // The viewer is drawn by `draw_viewer`, and the /dirs list by `ui::dirs`.
        Modal::Dirs | Modal::AskDetails => ("", Vec::new()),
        Modal::Warnings if app.warnings.is_empty() && app.warnings_dropped == 0 => (
            view::WARNINGS_TITLE,
            wrap_rows(view::NO_WARNINGS, width, styles.dim()),
        ),
        Modal::Warnings => {
            let mut lines: Vec<Line> = app
                .warnings
                .iter()
                .flat_map(|w| wrap_rows(&view::warning_text(w), width, plain))
                .collect();
            if app.warnings_dropped > 0 {
                let dropped = format!("{} {}", app.warnings_dropped, view::WARNINGS_DROPPED);
                lines.extend(wrap_rows(&dropped, width, styles.warn()));
            }
            (view::WARNINGS_TITLE, lines)
        }
    }
}

/// Draws `modal` over the screen, from the row the app has scrolled to. The largest scroll that
/// still fills the window is stored in `app.modal_limit` for the scroll keys.
pub fn draw(frame: &mut Frame, area: Rect, modal: Modal, app: &App, styles: &Styles) {
    if modal == Modal::AskDetails {
        draw_viewer(frame, area, app, styles);
        return;
    }
    let rect = modal_area(area);
    let inner_width = usize::from(rect.width.saturating_sub(2));
    let inner_height = usize::from(rect.height.saturating_sub(2));
    let mut keep_in_view = None;
    let mut dirs_footer = None;
    let (name, lines) = if modal == Modal::Dirs {
        // The folders: the selected row stays in view; its own footer is part of the lines.
        let why = match app.chat.as_ref().map(|c| *c.tools_state()) {
            Some(ToolsState::Off(reason)) => Some(copy::off_why(&reason)),
            _ => None,
        };
        let rendered = dirs::lines(&app.dirs.view(why.as_deref()), styles, inner_width);
        keep_in_view = rendered.selected_at;
        dirs_footer = rendered.footer;
        (copy::DIRS_TITLE, rendered.lines)
    } else {
        modal_rows(modal, app, styles, inner_width)
    };
    let limit = lines.len().saturating_sub(inner_height);
    app.modal_limit.set(limit);
    let first = match keep_in_view {
        Some(at) => at.saturating_sub(inner_height / 2).min(limit),
        None => app.modal_scroll.min(limit),
    };
    let visible: Vec<Line> = lines.into_iter().skip(first).take(inner_height).collect();
    // A modal over an approval prompt says so, so the user knows it is still waiting.
    let title = if app.chat.as_ref().is_some_and(|c| c.ask_open()) {
        format!("{name} · {}", copy::MODAL_OVER_ASK)
    } else {
        name.to_owned()
    };
    let block = Block::bordered().title(Line::styled(title, styles.title(true)));
    // the folders' keys sit in the border, so they stay on screen while the rows scroll (G3, UX)
    let block = if modal == Modal::Dirs {
        match dirs_footer {
            Some(footer) => block.title_bottom(footer),
            None => block,
        }
    } else {
        block.title_bottom(view::MODAL_FOOTER)
    };
    frame.render_widget(Clear, rect);
    frame.render_widget(Paragraph::new(visible).block(block), rect);
}

/// The details viewer of the open approval prompt: every subject and every argument row, scrollable, with
/// "line N of M" in the border. It reads the prompt each frame, so it never shows a closed ask.
fn draw_viewer(frame: &mut Frame, area: Rect, app: &App, styles: &Styles) {
    let rect = modal_area(area);
    let inner_width = usize::from(rect.width.saturating_sub(2));
    let inner_height = usize::from(rect.height.saturating_sub(2));
    let chat = app.chat.as_ref();
    let prompt = chat.and_then(|c| c.ask());
    let mut confirm_len = 0;
    let (name, lines) = match (chat, prompt) {
        (Some(chat), Some(prompt)) => {
            // The Always question, when it is open, is shown whole here and answered here (ID12).
            let opts = approval::Opts {
                confirm: prompt.confirming(),
                ready: chat.ask_ready(app.now),
                armed: prompt.armed(app.now),
                read_only: chat.store_read_only(),
                tainted: chat.read_text_this_turn(),
            };
            confirm_len = approval::viewer_confirm_len(&prompt.view, &opts, inner_width);
            (
                format!("{} · {}", copy::VIEWER_TITLE, prompt.view.tool.as_str()),
                approval::viewer_lines(&prompt.view, inner_width, styles, Some(&opts)),
            )
        }
        _ => (copy::VIEWER_TITLE.to_owned(), Vec::new()),
    };
    let total = lines.len();
    let limit = total.saturating_sub(inner_height);
    app.modal_limit.set(limit);
    let first = app.modal_scroll.min(limit);
    // The state accepts the Always question in the viewer only once its last row has been on screen (S28b).
    if let Some(chat) = chat {
        // the whole question is on screen in THIS frame: its first row and its last row (a view scrolled
        // into it or past it shows only a part, and scrolling back does not remember an earlier frame)
        chat.note_viewer_drawn(
            confirm_len > 0 && first == 0 && inner_height >= confirm_len,
            confirm_len > inner_height,
        );
    }
    let visible: Vec<Line> = lines.into_iter().skip(first).take(inner_height).collect();
    // a note from a refused `y` replaces the footer while it lasts
    // the footer is built from the prompt: the scopes it offers, or the Always confirm's own keys (UX H2)
    let built = match prompt {
        Some(p) if p.confirming() => copy::VIEWER_CONFIRM_FOOTER.to_owned(),
        Some(p) => {
            copy::viewer_footer(&p.view.offered(), usize::from(rect.width.saturating_sub(2)))
        }
        None => copy::VIEWER_FOOTER.to_owned(),
    };
    let footer = chat
        .and_then(|c| c.flash(app.now))
        .map_or(built, str::to_owned);
    let block = Block::bordered()
        .title(Line::styled(name, styles.title(true)))
        .title(Line::styled(copy::line_of(first + 1, total.max(1)), styles.dim()).right_aligned())
        .title_bottom(footer);
    frame.render_widget(Clear, rect);
    frame.render_widget(Paragraph::new(visible).block(block), rect);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(text: &str, width: usize) -> Vec<String> {
        wrap_rows(text, width, Style::default())
            .iter()
            .map(ToString::to_string)
            .collect()
    }

    #[test]
    fn wrapping_breaks_at_spaces_and_cuts_only_long_words() {
        assert_eq!(rows("", 10), [""]);
        assert_eq!(rows("short", 10), ["short"]);
        assert_eq!(rows("aaa bbb ccc", 7), ["aaa bbb", "ccc"]);
        assert_eq!(rows("ab  cd", 10), ["ab  cd"], "inner spacing is kept");
        assert_eq!(rows("abcdefghij kl", 4), ["abcd", "efgh", "ij", "kl"]);
        assert_eq!(rows("abcd efgh", 4), ["abcd", "efgh"]);
        assert_eq!(rows("x", 0), ["x"], "a zero width still makes progress");
        assert!(rows("a b c d e f g h", 5).iter().all(|r| r.len() <= 5));
    }

    #[test]
    fn the_modal_fits_inside_any_area() {
        for (w, h) in [(80, 24), (200, 60), (30, 10), (1, 1)] {
            let area = Rect::new(0, 0, w, h);
            let m = modal_area(area);
            assert!(
                m.right() <= area.right() && m.bottom() <= area.bottom(),
                "{w}x{h}"
            );
        }
    }

    #[test]
    fn help_lists_every_normal_binding_and_ctrl_c() {
        let help = help_lines(Mode::Normal).join("\n");
        for row in keymap::BINDINGS
            .iter()
            .filter(|b| matches!(b.mode, Mode::Normal | Mode::Any))
        {
            assert!(help.contains(row.keys), "{}", row.keys);
        }
        assert!(
            !help.contains("Alt-S"),
            "the chat keys are not in Normal help"
        );
    }

    #[test]
    fn chat_help_lists_every_chat_binding_the_fallback_and_the_notes() {
        let help = help_lines(Mode::Chat).join("\n");
        for row in keymap::BINDINGS
            .iter()
            .filter(|b| matches!(b.mode, Mode::Chat | Mode::Any))
        {
            assert!(help.contains(row.keys), "{}", row.keys);
        }
        for text in [
            "/reasoning",
            "/retry",
            "/new",
            "/help",
            "/dirs",
            view::CHAT_HELP_TOOLS,
            view::CHAT_HELP_ONE_LINE,
            view::CHAT_HELP_PROMPT,
            "Ollama",
        ] {
            assert!(help.contains(text), "{text}");
        }
        assert!(!help.contains("Tab / Shift-Tab"), "no Normal-mode rows");
    }
}
