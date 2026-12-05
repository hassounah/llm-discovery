//! Screen layouts (TRD 3.7.2): Wide (100 columns or more), Narrow (80 to 99) and TooSmall (below
//! 80x24).

use ratatui::layout::{Constraint, Layout, Rect};

/// The minimum usable width.
pub const MIN_WIDTH: u16 = 80;
/// The minimum usable height.
pub const MIN_HEIGHT: u16 = 24;
/// The width from which the left panel is always visible.
pub const WIDE_WIDTH: u16 = 100;
/// The width of the left panel.
pub const LEFT_WIDTH: u16 = 30;

/// Which arrangement fits the terminal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayoutKind {
    /// Left panel and results side by side.
    Wide,
    /// Results only; the left panel is an overlay.
    Narrow,
    /// Smaller than 80x24.
    TooSmall,
}

impl LayoutKind {
    /// The layout for a terminal of `width` x `height`.
    #[must_use]
    pub fn for_size(width: u16, height: u16) -> Self {
        if width < MIN_WIDTH || height < MIN_HEIGHT {
            Self::TooSmall
        } else if width >= WIDE_WIDTH {
            Self::Wide
        } else {
            Self::Narrow
        }
    }
}

/// The rectangles of a screen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Areas {
    /// The one-line header with banners.
    pub header: Rect,
    /// The left panel (Wide), or the overlay when it is open (Narrow).
    pub left: Option<Rect>,
    /// The results pane.
    pub results: Rect,
    /// The one-line footer: toast and key hints.
    pub footer: Rect,
}

/// Splits `area` for `kind`. `overlay_open` matters for Narrow only. TooSmall has no areas.
#[must_use]
pub fn areas(area: Rect, kind: LayoutKind, overlay_open: bool) -> Option<Areas> {
    if kind == LayoutKind::TooSmall {
        return None;
    }
    let [header, body, footer] = Layout::vertical([
        Constraint::Length(1),
        Constraint::Min(1),
        Constraint::Length(1),
    ])
    .areas(area);
    Some(match kind {
        LayoutKind::Wide => {
            let [left, results] =
                Layout::horizontal([Constraint::Length(LEFT_WIDTH), Constraint::Min(1)])
                    .areas(body);
            Areas {
                header,
                left: Some(left),
                results,
                footer,
            }
        }
        _ => {
            let left = overlay_open
                .then(|| Rect::new(body.x, body.y, LEFT_WIDTH.min(body.width), body.height));
            Areas {
                header,
                left,
                results: body,
                footer,
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kinds_at_the_boundaries() {
        use LayoutKind::{Narrow, TooSmall, Wide};
        let cases = [
            (79, 24, TooSmall),
            (80, 23, TooSmall),
            (80, 24, Narrow),
            (99, 24, Narrow),
            (100, 24, Wide),
            (200, 60, Wide),
            (0, 0, TooSmall),
            (120, 10, TooSmall),
        ];
        for (w, h, want) in cases {
            assert_eq!(LayoutKind::for_size(w, h), want, "{w}x{h}");
        }
    }

    #[test]
    fn wide_has_a_30_column_left_panel() {
        let a = areas(Rect::new(0, 0, 100, 30), LayoutKind::Wide, false).expect("areas");
        assert_eq!(a.left.map(|r| r.width), Some(30));
        assert_eq!(a.results.width, 70);
        assert_eq!((a.header.height, a.footer.height), (1, 1));
        assert_eq!(a.results.height, 28);
    }

    #[test]
    fn narrow_overlays_the_left_panel_only_when_open() {
        let area = Rect::new(0, 0, 80, 24);
        let closed = areas(area, LayoutKind::Narrow, false).expect("areas");
        assert!(closed.left.is_none());
        assert_eq!(closed.results.width, 80);
        let open = areas(area, LayoutKind::Narrow, true).expect("areas");
        assert_eq!(open.left.map(|r| r.width), Some(30));
        assert_eq!(open.results.width, 80, "the overlay is drawn on top");
    }

    #[test]
    fn too_small_has_no_areas() {
        assert!(areas(Rect::new(0, 0, 60, 20), LayoutKind::TooSmall, false).is_none());
    }
}
