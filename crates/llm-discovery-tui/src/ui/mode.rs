//! The Mode panel: the preset and one checkbox per capability.

use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::text::Line;
use ratatui::widgets::{Block, Paragraph};

use crate::app::{App, CAPABILITY_ROWS, Focus};
use crate::style::Styles;
use crate::view;

/// The height the panel needs: the preset line, every capability, and the border.
pub const HEIGHT: u16 = 8;

/// Draws the panel.
pub fn draw(frame: &mut Frame, area: Rect, app: &App, styles: &Styles) {
    let focused = app.focus == Focus::Mode;
    let block = Block::bordered().title(super::title(view::MODE, focused, styles));
    let mut lines = vec![Line::raw(format!(
        "Preset: {}",
        view::preset_label(app.preset)
    ))];
    for (i, c) in CAPABILITY_ROWS.iter().enumerate() {
        let at_cursor = focused && i == app.mode_cursor;
        let marker = if at_cursor { view::SELECT_MARK } else { " " };
        let text = format!(
            "{marker} {}",
            view::checkbox(app.capabilities.contains(*c), view::capability_label(*c))
        );
        lines.push(if at_cursor {
            Line::styled(text, styles.selected())
        } else {
            Line::raw(text)
        });
    }
    frame.render_widget(Paragraph::new(lines).block(block), area);
}
