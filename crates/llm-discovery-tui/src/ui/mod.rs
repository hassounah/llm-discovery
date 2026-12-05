//! Drawing. Reads the state, never changes it.

pub mod header;
pub mod modals;
pub mod mode;
pub mod providers;
pub mod targets;

use ratatui::Frame;
use ratatui::layout::{Alignment, Position, Rect};
use ratatui::text::Line;
use ratatui::widgets::{Block, Clear, Paragraph, Wrap};

use crate::app::{App, Focus, InputMode, ScanState};
use crate::layout::{self, LayoutKind};
use crate::style::Styles;
use crate::view;

/// The height of the Targets panel: one wrapped line of text between the borders.
const TARGETS_HEIGHT: u16 = 4;

/// Draws the whole screen.
pub fn draw(frame: &mut Frame, app: &App, styles: &Styles) {
    let area = frame.area();
    let Some(areas) = layout::areas(area, app.layout, app.overlay_open) else {
        draw_too_small(frame, area, styles);
        return;
    };
    frame.render_widget(Paragraph::new(header::line(app, styles)), areas.header);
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

/// A pane title with the `[*]` focus marker (never colour alone).
pub(crate) fn title(name: &str, focused: bool, styles: &Styles) -> Line<'static> {
    let text = if focused {
        format!("{} {name}", view::FOCUS_MARK)
    } else {
        name.to_owned()
    };
    Line::styled(text, styles.title(focused))
}

/// Stacks Providers (the rest of the height), Targets and Mode.
fn draw_left(frame: &mut Frame, area: Rect, app: &App, styles: &Styles) {
    let mode_height = mode::HEIGHT.min(area.height);
    let targets_height = TARGETS_HEIGHT.min(area.height - mode_height);
    let providers_height = area.height - mode_height - targets_height;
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
    providers::draw(frame, providers, app, styles);
    targets::draw(frame, targets, app, styles);
    mode::draw(frame, mode, app, styles);
}

/// What the results pane says before and after a scan, as lines.
fn results_lines(app: &App, styles: &Styles) -> Vec<Line<'static>> {
    match &app.scan {
        ScanState::Idle => idle_lines(app, styles),
        ScanState::Running { progress, .. } => progress
            .values()
            .map(|p| {
                Line::raw(view::progress_text(
                    view::capability_label(p.stage),
                    p.done,
                    p.total,
                ))
            })
            .collect(),
        ScanState::Done(_) => vec![Line::raw(view::SCAN_DONE)],
        ScanState::Failed(m) => vec![Line::styled(view::scan_failed(m), styles.error())],
    }
}

/// The idle screen: inline errors first, then the scope preview, then the credentials warning.
fn idle_lines(app: &App, styles: &Styles) -> Vec<Line<'static>> {
    let mut lines = Vec::new();
    if let Some(error) = &app.targets_error {
        lines.push(Line::styled(error.clone(), styles.error()));
    }
    if let Some(error) = app.capability_error() {
        lines.push(Line::styled(
            view::render_safe(&error).into_owned(),
            styles.error(),
        ));
    }
    lines.push(match &app.scope {
        Some(scope) => Line::raw(scope.clone()),
        None => Line::styled(view::IDLE_HINT, styles.dim()),
    });
    if app.scope_warning {
        lines.push(Line::styled(view::TOKEN_SCOPE_WARNING, styles.warn()));
    }
    lines
}

fn draw_results(frame: &mut Frame, area: Rect, app: &App, styles: &Styles) {
    let block = Block::bordered().title(title(view::RESULTS, app.focus == Focus::Results, styles));
    frame.render_widget(
        Paragraph::new(results_lines(app, styles))
            .wrap(Wrap { trim: false })
            .block(block),
        area,
    );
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
