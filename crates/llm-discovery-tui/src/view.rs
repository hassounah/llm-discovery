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
/// The marker on the selected row.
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

/// Banner when certificate checks are off.
pub const BANNER_INSECURE: &str = "[INSECURE TLS]";
/// The scope warning shown instead of auto-starting when credentials are configured.
pub const TOKEN_SCOPE_WARNING: &str =
    "credentials will be offered to servers in this scope that ask for them";
/// Shown in the targets panel when no targets were given.
pub const TARGETS_LOCAL: &str = "(local)";
/// Shown when no provider is selected.
pub const NO_PROVIDER: &str = "select at least one provider";
/// How the scope preview ends when the targets are the local networks.
pub const AND_LOOPBACK: &str = "and loopback 127.0.0.1, ::1";
/// The title of the warnings modal when warnings were dropped.
pub const WARNINGS_DROPPED: &str = "more warnings were not kept";

/// The label of a capability in the mode panel.
#[must_use]
pub fn capability_label(c: llm_discovery::Capability) -> &'static str {
    use llm_discovery::Capability;
    match c {
        Capability::Hints => "Hints",
        Capability::HostAlive => "HostAlive",
        Capability::PortSweep => "PortSweep",
        Capability::Identify => "Identify",
        Capability::Enrich => "Enrich",
        _ => "Other",
    }
}

/// The label of a preset.
#[must_use]
pub fn preset_label(p: crate::keymap::Preset) -> &'static str {
    use crate::keymap::Preset;
    match p {
        Preset::Quick => "Quick",
        Preset::Standard => "Standard",
        Preset::All => "All",
        Preset::Custom => "Custom",
    }
}

/// `[x] name` or `[ ] name`: state is a word-like mark, never colour alone.
#[must_use]
pub fn checkbox(checked: bool, name: &str) -> String {
    format!("[{}] {name}", if checked { 'x' } else { ' ' })
}

/// One warning as a sanitized line: its JSON, which starts with its kind.
#[must_use]
pub fn warning_text(w: &llm_discovery::ScanWarning) -> String {
    let json = serde_json::to_string(w).unwrap_or_else(|_| "warning".to_owned());
    render_safe(&json).into_owned()
}

/// `done/total` for a stage's progress.
#[must_use]
pub fn progress_text(stage: &str, done: u64, total: Option<u64>) -> String {
    match total {
        Some(total) => format!("{stage} {done}/{total}"),
        None => format!("{stage} {done}"),
    }
}

/// The number of hosts a range covers, without the network and broadcast addresses for IPv4
/// ranges larger than a point-to-point link. `None` when it is too large to be useful.
fn range_hosts(max_prefix: u8, prefix: u8) -> Option<u128> {
    let bits = u32::from(max_prefix.saturating_sub(prefix));
    if bits >= 64 {
        return None;
    }
    let total = 1u128 << bits;
    Some(if max_prefix == 32 && bits >= 2 {
        total - 2
    } else {
        total
    })
}

/// The idle line that says what pressing `s` would scan, from [`Targets::preview`]. `local` is
/// true when no targets were given, so the scope is this machine's networks plus loopback.
///
/// [`Targets::preview`]: llm_discovery::Targets::preview
#[must_use]
pub fn scope_line(preview: &llm_discovery::TargetsPreview, local: bool) -> String {
    let mut parts: Vec<String> = preview
        .local_ranges
        .iter()
        .map(
            |net| match range_hosts(net.max_prefix_len(), net.prefix_len()) {
                Some(n) => format!("{net} ({n} hosts)"),
                None => net.to_string(),
            },
        )
        .collect();
    if preview.literal_hosts > 0 {
        let n = preview.literal_hosts;
        parts.push(format!("{n} host{}", if n == 1 { "" } else { "s" }));
    }
    for name in &preview.unresolved_hostnames {
        parts.push(render_safe(name).into_owned());
    }
    if local {
        parts.push(AND_LOOPBACK.to_owned());
    }
    match parts.as_slice() {
        [] => "Nothing in scope to scan".to_owned(),
        [one] => format!(
            "Press s to scan {}",
            one.strip_prefix("and ").unwrap_or(one)
        ),
        [init @ .., last] if last.starts_with("and ") => {
            format!("Press s to scan {} {last}", init.join(", "))
        }
        [init @ .., last] => format!("Press s to scan {} and {last}", init.join(", ")),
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
        assert_eq!(checkbox(true, "a"), "[x] a");
        assert_eq!(checkbox(false, "a"), "[ ] a");
    }

    #[test]
    fn range_host_counts() {
        for (max, prefix, want) in [
            (32, 24, Some(254)),
            (32, 30, Some(2)),
            (32, 31, Some(2)),
            (32, 32, Some(1)),
            (32, 16, Some(65_534)),
            (128, 64, None),
            (128, 120, Some(256)),
        ] {
            assert_eq!(range_hosts(max, prefix), want, "/{prefix} of {max}");
        }
    }

    #[test]
    fn warnings_are_rendered_as_sanitized_json_starting_with_their_kind() {
        let w: llm_discovery::ScanWarning = serde_json::from_value(
            serde_json::json!({"kind": "icmp_unavailable", "reason": "no\u{1b}[31m raw socket"}),
        )
        .expect("warning");
        let text = warning_text(&w);
        assert!(text.contains("icmp_unavailable"), "{text}");
        assert!(!text.contains('\u{1b}'), "{text:?}");
    }
}
