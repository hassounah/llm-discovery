//! The Providers checklist: scrollable, with `>` on the cursor row.

use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::text::Line;
use ratatui::widgets::{Block, Paragraph};

use crate::app::{App, Focus};
use crate::style::Styles;
use crate::view;

/// Draws the list inside a titled border. Only the rows that fit are drawn, scrolled so the cursor
/// stays visible.
pub fn draw(frame: &mut Frame, area: Rect, app: &App, styles: &Styles) {
    let focused = app.focus == Focus::Providers;
    let block = Block::bordered().title(super::title(view::PROVIDERS, focused, styles));
    let rows = usize::from(area.height.saturating_sub(2)).max(1);
    let offset = (app.provider_cursor + 1).saturating_sub(rows);
    let lines: Vec<Line> = app
        .providers
        .iter()
        .enumerate()
        .skip(offset)
        .take(rows)
        .map(|(i, row)| {
            let at_cursor = focused && i == app.provider_cursor;
            let marker = if at_cursor { view::SELECT_MARK } else { " " };
            let text = format!(
                "{marker} {}",
                view::checkbox(row.enabled, &view::render_safe(&row.name))
            );
            if at_cursor {
                Line::styled(text, styles.selected())
            } else {
                Line::raw(text)
            }
        })
        .collect();
    frame.render_widget(Paragraph::new(lines).block(block), area);
}
