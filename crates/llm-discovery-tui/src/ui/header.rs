//! The one-line header: name, scan status and banners.

use ratatui::text::{Line, Span};

use crate::app::{App, ScanState};
use crate::style::Styles;
use crate::view;

/// The header line. Banners are plain text, so they survive `NO_COLOR` and screen capture.
#[must_use]
pub fn line(app: &App, styles: &Styles) -> Line<'static> {
    let status = match &app.scan {
        ScanState::Idle => view::SCAN_IDLE.to_owned(),
        ScanState::Running {
            cancelling: true, ..
        } => view::SCAN_CANCELLED.to_owned(),
        ScanState::Running { .. } => view::SCAN_RUNNING.to_owned(),
        ScanState::Done(s) if s.cancelled => view::SCAN_CANCELLED.to_owned(),
        ScanState::Done(_) => view::SCAN_DONE.to_owned(),
        ScanState::Failed(_) => view::SCAN_FAILED.to_owned(),
    };
    let mut spans = vec![
        Span::styled("llm-discovery", styles.title(true)),
        Span::raw("  "),
        Span::styled(status, styles.dim()),
    ];
    if app.banners.insecure {
        spans.push(Span::raw("  "));
        spans.push(Span::styled(view::BANNER_INSECURE, styles.warn()));
    }
    if let Some(token) = &app.banners.token {
        spans.push(Span::raw("  "));
        spans.push(Span::styled(token.clone(), styles.warn()));
    }
    Line::from(spans)
}
