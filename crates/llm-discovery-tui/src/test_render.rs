//! Renders an [`App`] into text for snapshot tests.
//!
//! [`render`] gives the characters only. [`render_with_styles`] also annotates every run of cells
//! that is not drawn in the default style, as `{style|text}`, so a test can prove that state is
//! not conveyed by colour alone.

use ratatui::Terminal;
use ratatui::backend::TestBackend;
use ratatui::buffer::Buffer;
use ratatui::style::{Color, Modifier, Style};

use crate::app::App;
use crate::style::Styles;
use crate::ui;

fn draw(app: &App, styles: &Styles, width: u16, height: u16) -> Buffer {
    let mut terminal = Terminal::new(TestBackend::new(width, height)).expect("test terminal");
    terminal
        .draw(|frame| ui::draw(frame, app, styles))
        .expect("draw");
    terminal.backend().buffer().clone()
}

/// The screen as text, trailing spaces trimmed.
pub fn render(app: &App, styles: &Styles, width: u16, height: u16) -> String {
    let buf = draw(app, styles, width, height);
    let mut out = Vec::new();
    for y in 0..height {
        let line: String = (0..width)
            .map(|x| buf[(x, y)].symbol().to_owned())
            .collect();
        out.push(line.trim_end().to_owned());
    }
    out.join("\n")
}

fn describe(style: Style) -> String {
    let mut parts = Vec::new();
    if let Some(fg) = style.fg.filter(|c| *c != Color::Reset) {
        parts.push(format!("{fg}"));
    }
    for (flag, name) in [
        (Modifier::BOLD, "bold"),
        (Modifier::REVERSED, "reverse"),
        (Modifier::DIM, "dim"),
        (Modifier::UNDERLINED, "underline"),
    ] {
        if style.add_modifier.contains(flag) {
            parts.push(name.to_owned());
        }
    }
    parts.join("+")
}

/// The screen with style annotations: `{bold+reverse|text}` around styled runs.
pub fn render_with_styles(app: &App, styles: &Styles, width: u16, height: u16) -> String {
    let buf = draw(app, styles, width, height);
    let mut lines = Vec::new();
    for y in 0..height {
        let mut line = String::new();
        let mut run: Option<(String, String)> = None;
        for x in 0..width {
            let cell = &buf[(x, y)];
            let label = describe(cell.style());
            match &mut run {
                Some((l, text)) if *l == label => text.push_str(cell.symbol()),
                _ => {
                    flush(&mut line, run.take());
                    run = Some((label, cell.symbol().to_owned()));
                }
            }
        }
        flush(&mut line, run.take());
        lines.push(line.trim_end().to_owned());
    }
    lines.join("\n")
}

fn flush(line: &mut String, run: Option<(String, String)>) {
    match run {
        Some((label, text)) if label.is_empty() => line.push_str(&text),
        Some((label, text)) => {
            // Annotate the visible text only; trailing blanks stay outside the braces.
            let trimmed = text.trim_end();
            if trimmed.is_empty() {
                line.push_str(&text);
            } else {
                line.push_str(&format!("{{{label}|{trimmed}}}"));
                line.push_str(&text[trimmed.len()..]);
            }
        }
        None => {}
    }
}

#[cfg(test)]
mod tests {
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

    use super::*;
    use crate::style::ColorMode;

    fn key(c: char) -> KeyEvent {
        KeyEvent::new(KeyCode::Char(c), KeyModifiers::NONE)
    }

    fn plain() -> Styles {
        Styles::new(ColorMode::Plain)
    }

    #[test]
    fn wide_layout_shows_the_left_panel_and_results() {
        let app = App::new(100, 30);
        let text = render(&app, &plain(), 100, 30);
        for needle in [
            "Providers",
            "Targets",
            "Mode",
            "Results",
            "Press s to scan",
            "q quit",
        ] {
            assert!(text.contains(needle), "{needle}\n{text}");
        }
        assert!(text.contains("(local)"), "{text}");
    }

    #[test]
    fn narrow_layout_hides_the_left_panel_until_the_overlay_opens() {
        let mut app = App::new(90, 30);
        let closed = render(&app, &plain(), 90, 30);
        assert!(!closed.contains("Providers"), "{closed}");
        app.on_key(&key('p'));
        let open = render(&app, &plain(), 90, 30);
        assert!(open.contains("Providers"), "{open}");
    }

    #[test]
    fn too_small_shows_only_the_notice() {
        let app = App::new(79, 24);
        let text = render(&app, &plain(), 79, 24);
        assert!(text.contains("terminal too small (need 80x24)"), "{text}");
        assert!(!text.contains("Results"), "{text}");
    }

    #[test]
    fn focus_is_marked_without_colour() {
        let app = App::new(100, 30);
        let text = render(&app, &plain(), 100, 30);
        assert!(text.contains("[*] Results"), "{text}");
        assert!(!text.contains("[*] Providers"), "{text}");
    }

    #[test]
    fn the_help_modal_lists_the_keys() {
        let mut app = App::new(100, 30);
        app.on_key(&key('?'));
        let text = render(&app, &plain(), 100, 30);
        for needle in ["Help", "Start scan", "Ctrl-C", "Esc to close"] {
            assert!(text.contains(needle), "{needle}\n{text}");
        }
    }

    #[test]
    fn warnings_modal_says_when_there_are_none() {
        let mut app = App::new(100, 30);
        app.on_key(&key('w'));
        assert!(render(&app, &plain(), 100, 30).contains("No warnings."));
    }

    #[test]
    fn style_annotations_show_emphasis_even_with_colours_off() {
        let app = App::new(100, 30);
        let plain_text = render_with_styles(&app, &plain(), 100, 30);
        assert!(plain_text.contains("{bold|llm-discovery}"), "{plain_text}");
        assert!(plain_text.contains("{bold|[*] Results}"), "{plain_text}");
        assert!(!plain_text.contains("Cyan"), "{plain_text}");
        let colour = render_with_styles(&app, &Styles::new(ColorMode::Color), 100, 30);
        assert!(colour.contains("{Cyan+bold|[*] Results}"), "{colour}");
    }

    #[test]
    fn server_text_cannot_inject_escapes_or_line_breaks() {
        let mut app = App::new(100, 30);
        app.scan_failed("boom\u{1b}[2J\u{2028}x");
        let text = render(&app, &plain(), 100, 30);
        assert!(text.contains("scan failed: boom[2Jx"), "{text}");
        assert!(!text.contains('\u{1b}') && !text.contains('\u{2028}'));
    }

    #[test]
    fn editing_shows_the_prompt_and_the_text() {
        let mut app = App::new(100, 30);
        app.on_key(&key('e'));
        for c in "gpu1".chars() {
            app.on_key(&key(c));
        }
        let text = render(&app, &plain(), 100, 30);
        assert!(
            text.contains("Targets (Enter to commit, Esc to cancel): gpu1"),
            "{text}"
        );
    }
}
