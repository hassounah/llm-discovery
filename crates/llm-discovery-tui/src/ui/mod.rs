//! Drawing. Reads the state, never changes it.

pub mod modals;

use ratatui::Frame;
use ratatui::layout::{Alignment, Position, Rect};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Clear, Paragraph, Wrap};

use crate::app::{App, Focus, InputMode, ScanState};
use crate::layout::{self, LayoutKind};
use crate::style::Styles;
use crate::view;

/// Draws the whole screen.
pub fn draw(frame: &mut Frame, app: &App, styles: &Styles) {
    let area = frame.area();
    let Some(areas) = layout::areas(area, app.layout, app.overlay_open) else {
        draw_too_small(frame, area, styles);
        return;
    };
    frame.render_widget(Paragraph::new(header(app, styles)), areas.header);
    draw_results(frame, areas.results, app, styles);
    // The Narrow overlay is drawn over the results.
    if let Some(left) = areas.left {
        if app.layout == LayoutKind::Narrow {
            frame.render_widget(Clear, left);
        }
        draw_left(frame, left, app, styles);
    }
    draw_footer(frame, areas.footer, app, styles);
    if let InputMode::Modal(modal) = &app.mode {
        modals::draw(frame, area, *modal, app, styles);
    }
}

fn draw_too_small(frame: &mut Frame, area: Rect, styles: &Styles) {
    frame.render_widget(
        Paragraph::new(Line::styled(view::TOO_SMALL, styles.warn()))
            .alignment(Alignment::Center)
            .wrap(Wrap { trim: true }),
        area,
    );
}

fn header(app: &App, styles: &Styles) -> Line<'static> {
    let status = match &app.scan {
        ScanState::Idle => view::SCAN_IDLE.to_owned(),
        ScanState::Running {
            cancelling: true, ..
        } => view::SCAN_CANCELLED.to_owned(),
        ScanState::Running { .. } => view::SCAN_RUNNING.to_owned(),
        ScanState::Done(s) if s.cancelled => view::SCAN_CANCELLED.to_owned(),
        ScanState::Done(_) => view::SCAN_DONE.to_owned(),
        ScanState::Failed(m) => view::scan_failed(m),
    };
    Line::from(vec![
        Span::styled("llm-discovery", styles.title(true)),
        Span::raw("  "),
        Span::styled(status, styles.dim()),
    ])
}

/// A pane title with the `[*]` focus marker (never colour alone).
fn title(name: &str, focused: bool, styles: &Styles) -> Line<'static> {
    let text = if focused {
        format!("{} {name}", view::FOCUS_MARK)
    } else {
        name.to_owned()
    };
    Line::styled(text, styles.title(focused))
}

fn draw_left(frame: &mut Frame, area: Rect, app: &App, styles: &Styles) {
    let block =
        |name: &str, focus: Focus| Block::bordered().title(title(name, app.focus == focus, styles));
    let targets_height = 3.min(area.height);
    let mode_height = 3.min(area.height.saturating_sub(targets_height));
    let providers_height = area
        .height
        .saturating_sub(targets_height)
        .saturating_sub(mode_height);
    let providers = Rect::new(area.x, area.y, area.width, providers_height);
    let targets = Rect::new(
        area.x,
        area.y + providers_height,
        area.width,
        targets_height,
    );
    let mode = Rect::new(
        area.x,
        area.y + providers_height + targets_height,
        area.width,
        mode_height,
    );
    frame.render_widget(block(view::PROVIDERS, Focus::Providers), providers);
    let targets_text = if app.targets_text.is_empty() {
        "(local)".to_owned()
    } else {
        view::render_safe(&app.targets_text).into_owned()
    };
    frame.render_widget(
        Paragraph::new(targets_text).block(block(view::TARGETS, Focus::Targets)),
        targets,
    );
    frame.render_widget(
        Paragraph::new(format!("{:?}", app.preset)).block(block(view::MODE, Focus::Mode)),
        mode,
    );
}

fn draw_results(frame: &mut Frame, area: Rect, app: &App, styles: &Styles) {
    let block = Block::bordered().title(title(view::RESULTS, app.focus == Focus::Results, styles));
    let lines: Vec<Line> = match &app.scan {
        ScanState::Idle => vec![Line::styled(view::IDLE_HINT, styles.dim())],
        ScanState::Running { progress, .. } => progress
            .values()
            .map(|p| {
                Line::raw(view::progress_text(
                    &format!("{:?}", p.stage),
                    p.done,
                    p.total,
                ))
            })
            .collect(),
        ScanState::Done(_) => vec![Line::raw(view::SCAN_DONE)],
        ScanState::Failed(m) => vec![Line::styled(view::scan_failed(m), styles.error())],
    };
    frame.render_widget(Paragraph::new(lines).block(block), area);
}

fn draw_footer(frame: &mut Frame, area: Rect, app: &App, styles: &Styles) {
    let (line, cursor) = match &app.mode {
        InputMode::EditTargets(input) => (
            format!("{}{}", view::EDIT_TARGETS_PROMPT, input.text()),
            Some((view::EDIT_TARGETS_PROMPT.chars().count(), input.cursor())),
        ),
        InputMode::Filter(input) => (
            format!("{}{}", view::FILTER_PROMPT, input.text()),
            Some((view::FILTER_PROMPT.chars().count(), input.cursor())),
        ),
        _ => (
            app.status
                .as_deref()
                .unwrap_or(view::FOOTER_HINT)
                .to_owned(),
            None,
        ),
    };
    let style = if app.status.is_some() && cursor.is_none() {
        styles.warn()
    } else {
        styles.dim()
    };
    frame.render_widget(
        Paragraph::new(Line::styled(view::render_safe(&line).into_owned(), style)),
        area,
    );
    if let Some((prompt, at)) = cursor {
        let x = area
            .x
            .saturating_add(u16::try_from(prompt + at).unwrap_or(u16::MAX));
        frame.set_cursor_position(Position::new(x.min(area.right().saturating_sub(1)), area.y));
    }
}
