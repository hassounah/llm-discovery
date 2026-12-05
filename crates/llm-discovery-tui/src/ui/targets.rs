//! The Targets panel: the committed text, or `(local)` when none was given.

use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::widgets::{Block, Paragraph, Wrap};

use crate::app::{App, Focus};
use crate::style::Styles;
use crate::view;

/// Draws the panel. The text wraps; it is never cut off.
pub fn draw(frame: &mut Frame, area: Rect, app: &App, styles: &Styles) {
    let text = if app.targets_text.is_empty() {
        view::TARGETS_LOCAL.to_owned()
    } else {
        view::render_safe(&app.targets_text).into_owned()
    };
    let block = Block::bordered().title(super::title(
        view::TARGETS,
        app.focus == Focus::Targets,
        styles,
    ));
    frame.render_widget(
        Paragraph::new(text).wrap(Wrap { trim: false }).block(block),
        area,
    );
}
