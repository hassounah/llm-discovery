//! The help and warnings modals.

use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::text::Line;
use ratatui::widgets::{Block, Clear, Paragraph, Wrap};

use crate::app::{App, Modal};
use crate::keymap::{self, Mode};
use crate::style::Styles;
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

/// The lines of the help modal, generated from the keymap table.
#[must_use]
pub fn help_lines() -> Vec<String> {
    keymap::help_rows(Mode::Normal)
        .map(|b| format!("{:<30} {}", b.keys, b.help))
        .collect()
}

/// Draws `modal` over the screen.
pub fn draw(frame: &mut Frame, area: Rect, modal: Modal, app: &App, styles: &Styles) {
    let rect = modal_area(area);
    let (name, lines): (&str, Vec<Line>) = match modal {
        Modal::Help => {
            let cache = app.cache_path.as_deref().unwrap_or(view::HELP_NO_CACHE);
            let mut lines: Vec<Line> = help_lines().into_iter().map(Line::from).collect();
            lines.push(Line::raw(""));
            lines.push(Line::styled(view::HELP_SCOPE, styles.dim()));
            lines.push(Line::styled(
                format!("{}{}", view::HELP_CACHE, view::render_safe(cache)),
                styles.dim(),
            ));
            (view::HELP_TITLE, lines)
        }
        Modal::Warnings if app.warnings.is_empty() => (
            view::WARNINGS_TITLE,
            vec![Line::styled(view::NO_WARNINGS, styles.dim())],
        ),
        Modal::Warnings => (
            view::WARNINGS_TITLE,
            app.warnings
                .iter()
                .map(|w| Line::raw(view::warning_text(w)))
                .chain((app.warnings_dropped > 0).then(|| {
                    Line::styled(
                        format!("{} {}", app.warnings_dropped, view::WARNINGS_DROPPED),
                        styles.warn(),
                    )
                }))
                .collect(),
        ),
    };
    let block = Block::bordered()
        .title(Line::styled(name, styles.title(true)))
        .title_bottom(view::MODAL_FOOTER);
    frame.render_widget(Clear, rect);
    frame.render_widget(
        Paragraph::new(lines)
            .block(block)
            .wrap(Wrap { trim: false }),
        rect,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let help = help_lines().join("\n");
        for row in keymap::BINDINGS
            .iter()
            .filter(|b| matches!(b.mode, Mode::Normal | Mode::Any))
        {
            assert!(help.contains(row.keys), "{}", row.keys);
        }
    }
}
