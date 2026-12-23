//! The approval prompt and its details viewer (0009). B3 draws them; step 0 only freezes the seam.

use ratatui::Frame;
use ratatui::layout::Rect;

use crate::chat::ask::AskView;

/// Draws the prompt into `area`. STUB(0009): B3 draws it.
#[allow(dead_code)] // STUB(0009): used in B3
pub fn draw(_frame: &mut Frame, _area: Rect, _ask: &AskView) {}

/// Whether the arguments of `view` fit in the prompt at `inner_width`, borders included, within
/// `budget` rows once wrapped. Pure, and used by both the render and the state. STUB(0009): returns
/// `false`, so the approve keys stay gated (fail closed) until B3 counts the wrapped rows.
#[must_use]
#[allow(dead_code)] // STUB(0009): used in B2
pub fn args_fit(_view: &AskView, _inner_width: u16, _budget: u16) -> bool {
    false
}
