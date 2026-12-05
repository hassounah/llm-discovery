//! Every user-facing string, as a constant or a small formatter (UX M-4), plus the render-time
//! sanitizer.

use std::borrow::Cow;

use llm_discovery::sanitize_display;

/// The title of the left panel's Providers list.
pub const PROVIDERS: &str = "Providers";
/// The title of the targets field.
pub const TARGETS: &str = "Targets";
/// The title of the mode (preset) field.
pub const MODE: &str = "Mode";
/// The title of the results pane.
pub const RESULTS: &str = "Results";
/// The marker on the focused pane's title.
pub const FOCUS_MARK: &str = "[*]";
/// The marker on the selected row. Used by the results pane in plan step 4.3.
#[allow(dead_code)]
pub const SELECT_MARK: &str = ">";
/// Shown when the terminal is smaller than 80x24.
pub const TOO_SMALL: &str = "terminal too small (need 80x24)";
/// The idle hint in the results pane.
pub const IDLE_HINT: &str = "Press s to scan";
/// The footer key hints.
pub const FOOTER_HINT: &str = "s scan  x cancel  e targets  / filter  w warnings  ? help  q quit";
/// The title of the help modal.
pub const HELP_TITLE: &str = "Help";
/// The title of the warnings modal.
pub const WARNINGS_TITLE: &str = "Warnings";
/// Shown in the warnings modal when there are none.
pub const NO_WARNINGS: &str = "No warnings.";
/// The footer of a modal.
pub const MODAL_FOOTER: &str = "Esc to close";
/// The prompt of the targets edit mode.
pub const EDIT_TARGETS_PROMPT: &str = "Targets (Enter to commit, Esc to cancel): ";
/// The prompt of the filter edit mode.
pub const FILTER_PROMPT: &str = "Filter (Enter to apply, Esc to cancel): ";
/// Status of an idle scan.
pub const SCAN_IDLE: &str = "idle";
/// Status of a running scan.
pub const SCAN_RUNNING: &str = "scanning";
/// Status of a finished scan.
pub const SCAN_DONE: &str = "done";
/// Status of a cancelled scan.
pub const SCAN_CANCELLED: &str = "cancelled";

/// The status of a failed scan.
#[must_use]
pub fn scan_failed(message: &str) -> String {
    format!("scan failed: {message}")
}

/// An inline error for targets that do not parse.
#[must_use]
pub fn bad_targets(message: &str) -> String {
    format!("invalid targets: {message}")
}

/// `done/total` for a stage's progress.
#[must_use]
pub fn progress_text(stage: &str, done: u64, total: Option<u64>) -> String {
    match total {
        Some(total) => format!("{stage} {done}/{total}"),
        None => format!("{stage} {done}"),
    }
}

/// Makes a string safe to draw: `sanitize_display` strips Cc and Cf (including C1 controls and
/// ANSI escapes), and this also removes U+2028 and U+2029, which terminals may treat as line
/// breaks.
#[must_use]
pub fn render_safe(s: &str) -> Cow<'_, str> {
    let clean = sanitize_display(s);
    if clean.contains(['\u{2028}', '\u{2029}']) {
        Cow::Owned(clean.replace(['\u{2028}', '\u{2029}'], ""))
    } else {
        clean
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn controls_escapes_and_separators_are_stripped() {
        for (input, want) in [
            ("plain", "plain"),
            ("a\u{1b}[31mred\u{1b}[0m", "a[31mred[0m"),
            ("a\u{9b}31mb", "a31mb"),
            ("line\u{2028}break\u{2029}here", "linebreakhere"),
            ("zero\u{200b}width", "zerowidth"),
            ("nul\u{0}byte", "nulbyte"),
        ] {
            assert_eq!(render_safe(input), want, "{input:?}");
        }
    }

    #[test]
    fn formatters() {
        assert_eq!(progress_text("sweep", 3, Some(10)), "sweep 3/10");
        assert_eq!(progress_text("sweep", 3, None), "sweep 3");
        assert_eq!(scan_failed("x"), "scan failed: x");
        assert_eq!(bad_targets("y"), "invalid targets: y");
    }
}
