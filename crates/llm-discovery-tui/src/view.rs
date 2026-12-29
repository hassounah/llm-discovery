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
/// The footer key hints while a model is selected: the same, with the key that opens its chat.
pub const FOOTER_HINT_MODEL: &str =
    "Enter chat  s scan  x cancel  e targets  / filter  w warnings  ? help  q quit";
/// The title of the help modal.
pub const HELP_TITLE: &str = "Help";
/// The title of the warnings modal.
pub const WARNINGS_TITLE: &str = "Warnings";
/// Shown in the warnings modal when there are none.
pub const NO_WARNINGS: &str = "No warnings.";
/// The footer of a modal.
pub const MODAL_FOOTER: &str = "↑/↓ PgUp/PgDn Home/End scroll, Esc to close";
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

/// Status of a failed scan.
pub const SCAN_FAILED: &str = "failed";
/// Enter on a model of a cached, unconfirmed endpoint.
pub const CHAT_CACHED: &str = "this endpoint came from the cache and this scan has not confirmed it: press s to rescan, then open the chat";
/// Enter on a model that is no longer in the results.
pub const CHAT_NO_MODEL: &str = "that model is no longer in the results";
/// The chat help's line about the typed fallback (D58).
pub const CHAT_HELP_TYPED: &str = "If Alt does not reach the TUI, type /reasoning, /retry, /new, /dirs or /help as the whole line.";
/// The chat help's line about the `/tools` toggle (D367).
pub const CHAT_HELP_TOOLS: &str =
    "Type /tools alone to turn file tools on or off for this model until you quit.";
/// The chat help's line about input and tools (D58, D59).
pub const CHAT_HELP_ONE_LINE: &str = "Input is one line. The model's file tools work only in the folders you allow, and a prompt asks before it reads or writes anywhere new. /dirs lists and changes them. In a read+write folder the model can change, move and delete files without asking.";
/// The chat help's line about the approval prompt's keys, and the case rule.
pub const CHAT_HELP_PROMPT: &str = "At an approval prompt: o or Enter this call only, t this turn, s this session, a always (asks again), v details, n or Esc deny, x deny and stop. A key counts after one second without typing; capitals work the same.";
/// The chat help's line about context (D59).
pub const CHAT_HELP_CONTEXT: &str =
    "Ollama truncates silently at its context size, so a long chat can forget its start.";
/// The foldable-group marker of an expanded endpoint.
pub const GROUP_OPEN: &str = "[-]";
/// The foldable-group marker of a collapsed endpoint.
pub const GROUP_CLOSED: &str = "[+]";
/// A cached endpoint that the scan with Hints on did not find again.
pub const NOT_FOUND: &str = "(not found this scan)";
/// The scope rules line of the help modal.
pub const HELP_SCOPE: &str = "Scope: private, loopback and link-local addresses only unless --allow-public; keys go only to servers that ask; global/provider keys only within this scope";
/// The prefix of the cache line in the help modal.
pub const HELP_CACHE: &str = "Hint cache: ";
/// The help modal's cache line when no cache is used.
pub const HELP_NO_CACHE: &str = "none";

/// `N model` or `N models`.
#[must_use]
pub fn models_count(n: usize) -> String {
    format!("{n} model{}", if n == 1 { "" } else { "s" })
}

/// The auth part of an endpoint header.
#[must_use]
pub fn auth_label(a: llm_discovery::AuthStatus) -> &'static str {
    use llm_discovery::AuthStatus;
    match a {
        AuthStatus::NotRequired => "auth not required",
        AuthStatus::Required => "auth required",
        AuthStatus::Authenticated => "authenticated",
        AuthStatus::Rejected => "auth rejected",
        _ => "auth unknown",
    }
}

/// The TLS part of an endpoint header.
#[must_use]
pub fn tls_label(t: &llm_discovery::TlsStatus) -> &'static str {
    use llm_discovery::TlsStatus;
    match t {
        TlsStatus::None => "plain http",
        TlsStatus::Verified => "tls verified",
        TlsStatus::Unverified => "tls unverified",
        TlsStatus::Failed { .. } => "tls failed",
        _ => "tls unknown",
    }
}

/// The load state of a model, `None` when the server does not say.
#[must_use]
pub fn load_label(l: llm_discovery::LoadState) -> Option<&'static str> {
    use llm_discovery::LoadState;
    match l {
        LoadState::Loaded => Some("loaded"),
        LoadState::NotLoaded => Some("not loaded"),
        LoadState::Loading => Some("loading"),
        LoadState::Sleeping => Some("sleeping"),
        _ => None,
    }
}

/// The label of a cached endpoint row (TRD 3.7.1). The row itself is not a request, so it says no
/// credentials were sent for it. If the sweep finds the same endpoint open, the sweep's result
/// replaces the cached row and follows the normal credential rules. With Hints off the scan does
/// not re-check it, and the row says how to.
#[must_use]
pub fn cached_label(last_seen: &str, rechecked: bool) -> String {
    let base = format!("cached, unconfirmed · last seen {last_seen} · no credentials sent");
    if rechecked {
        format!("({base})")
    } else {
        format!("({base} · not re-checked, press 3 to include Hints)")
    }
}

/// The line above the results of a finished scan.
#[must_use]
pub fn done_line(endpoints: usize, models: usize) -> String {
    format!(
        "{SCAN_DONE}: {endpoints} endpoint{}, {}",
        if endpoints == 1 { "" } else { "s" },
        models_count(models)
    )
}

/// The counts an empty scan reports.
#[derive(Debug, Clone, Copy)]
pub struct EmptyCounts {
    /// Hosts covered.
    pub hosts: u64,
    /// Hosts found alive, when HostAlive ran.
    pub reachable: Option<u64>,
    /// (host, port) pairs checked.
    pub ports: u64,
    /// Ports that timed out, when the sweep reported it.
    pub timed_out: Option<u64>,
}

/// The empty state: counts, the stages that were off, then what to try.
#[must_use]
pub fn empty_state(counts: &EmptyCounts, stages_off: &[&str], cancelled: bool) -> String {
    let mut text = if cancelled {
        "Scan cancelled before anything was found.".to_owned()
    } else {
        "No LLM servers found.".to_owned()
    };
    text.push_str(&format!(" {} hosts", counts.hosts));
    if let Some(n) = counts.reachable {
        text.push_str(&format!(", {n} reachable"));
    }
    text.push_str(&format!(", {} ports checked", counts.ports));
    if let Some(n) = counts.timed_out {
        text.push_str(&format!(", {n} ports timed out"));
    }
    text.push('.');
    if !stages_off.is_empty() {
        text.push_str(&format!(" Stages off: {}.", stages_off.join(", ")));
    }
    text.push(' ');
    text.push_str(crate::advice::EMPTY_TRY);
    text
}

/// The line for an open port that was not identified.
#[must_use]
pub fn open_port_line(addr: &str, rtt_ms: u32) -> String {
    format!(
        "{addr}  {} ({rtt_ms} ms)",
        crate::advice::PORT_OPEN_UNIDENTIFIED
    )
}

/// A size in bytes as `N.N GB`, `N.N MB` and so on.
#[must_use]
pub fn bytes_label(n: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KB", "MB", "GB", "TB"];
    let mut unit = 0usize;
    let mut scale = 1u64;
    while n / scale >= 1024 && unit < UNITS.len() - 1 {
        scale *= 1024;
        unit += 1;
    }
    let name = UNITS.get(unit).copied().unwrap_or("B");
    if unit == 0 {
        return format!("{n} {name}");
    }
    let tenth = (n % scale) * 10 / scale;
    format!("{}.{tenth} {name}", n / scale)
}

/// Shortens `s` to at most `max` characters by replacing the middle with `…`, so both the start
/// and the end of an id stay readable.
#[must_use]
pub fn middle_ellipsis(s: &str, max: usize) -> String {
    let chars: Vec<char> = s.chars().collect();
    if chars.len() <= max {
        return s.to_owned();
    }
    if max <= 1 {
        return "…".chars().take(max).collect();
    }
    let keep = max - 1;
    let head = keep.div_ceil(2);
    let tail = keep - head;
    let start: String = chars.iter().take(head).collect();
    let end: String = chars.iter().skip(chars.len() - tail).collect();
    format!("{start}…{end}")
}

/// Wraps `text` to lines of at most `width` characters, at spaces where possible and inside a
/// word when it is longer than a line (a URL is never cut off, only continued).
#[must_use]
pub fn wrap(text: &str, width: usize) -> Vec<String> {
    let width = width.max(1);
    let mut lines: Vec<String> = Vec::new();
    let mut current: Vec<char> = Vec::new();
    for word in text.split(' ') {
        let mut chars: Vec<char> = word.chars().collect();
        if !current.is_empty() && current.len() + 1 + chars.len() <= width {
            current.push(' ');
            current.append(&mut chars);
            continue;
        }
        if !current.is_empty() {
            lines.push(std::mem::take(&mut current).into_iter().collect());
        }
        while chars.len() > width {
            let rest = chars.split_off(width);
            lines.push(chars.into_iter().collect());
            chars = rest;
        }
        current = chars;
    }
    if !current.is_empty() || lines.is_empty() {
        lines.push(current.into_iter().collect());
    }
    lines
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
/// The copy key with nothing selected.
pub const COPY_NOTHING: &str = "select a model or an endpoint to copy";
/// The copy key on a cached endpoint, which this run did not confirm (plan 4.4).
pub const COPY_CACHED: &str = "confirm with a scan first";
/// The selection could not be turned into JSON.
pub const COPY_FAILED: &str = "cannot copy: the selection could not be written as JSON";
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

/// One warning as a sanitized line: `warning[<kind>]: <readable text>`.
#[must_use]
pub fn warning_text(w: &llm_discovery::ScanWarning) -> String {
    render_safe(&format!("warning[{}]: {w}", w.kind())).into_owned()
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
        assert_eq!(bad_targets("y"), "invalid targets: y");
        assert_eq!(checkbox(true, "a"), "[x] a");
        assert_eq!(checkbox(false, "a"), "[ ] a");
    }

    #[test]
    fn middle_ellipsis_keeps_both_ends() {
        assert_eq!(middle_ellipsis("short", 10), "short");
        assert_eq!(middle_ellipsis("abcdefghij", 10), "abcdefghij");
        assert_eq!(middle_ellipsis("abcdefghijk", 10), "abcde…hijk");
        assert_eq!(middle_ellipsis("abcdefghijk", 1), "…");
        assert_eq!(middle_ellipsis("abc", 0), "");
        for max in 1..20 {
            let out = middle_ellipsis("a-very-long-model-id:70b-instruct-q4_K_M", max);
            assert!(out.chars().count() <= max, "{max}: {out}");
        }
    }

    #[test]
    fn wrap_breaks_at_spaces_and_inside_long_words_without_losing_text() {
        assert_eq!(wrap("aa bb cc", 5), ["aa bb", "cc"]);
        assert_eq!(wrap("", 5), [""]);
        let url = "http://192.168.100.200:11434/v1/chat/completions";
        let lines = wrap(url, 20);
        assert!(lines.iter().all(|l| l.chars().count() <= 20), "{lines:?}");
        assert_eq!(lines.concat(), url);
        let lines = wrap("see http://192.168.100.200:11434/v1 now", 12);
        assert_eq!(
            lines.join(" ").replace(' ', ""),
            "seehttp://192.168.100.200:11434/v1now"
        );
    }

    #[test]
    fn small_formatters() {
        assert_eq!(bytes_label(512), "512 B");
        assert_eq!(
            bytes_label(2 * 1024 * 1024 * 1024 + 512 * 1024 * 1024),
            "2.5 GB"
        );
        assert_eq!(
            cached_label("3 days ago", true),
            "(cached, unconfirmed · last seen 3 days ago · no credentials sent)"
        );
        assert_eq!(
            cached_label("3 days ago", false),
            "(cached, unconfirmed · last seen 3 days ago · no credentials sent · not re-checked, press 3 to include Hints)"
        );
        assert_eq!(NOT_FOUND, "(not found this scan)");
        assert_eq!(models_count(1), "1 model");
        assert_eq!(models_count(2), "2 models");
        let c = EmptyCounts {
            hosts: 254,
            reachable: Some(3),
            ports: 11,
            timed_out: Some(4),
        };
        let text = empty_state(&c, &["Hints", "Enrich"], false);
        assert!(
            text.starts_with(
                "No LLM servers found. 254 hosts, 3 reachable, 11 ports checked, 4 ports timed out. Stages off: Hints, Enrich. Try: add a target"
            ),
            "{text}"
        );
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
    fn warnings_are_rendered_as_sanitized_text_starting_with_their_kind() {
        let w: llm_discovery::ScanWarning = serde_json::from_value(
            serde_json::json!({"kind": "icmp_unavailable", "reason": "no\u{1b}[31m raw socket"}),
        )
        .expect("warning");
        let text = warning_text(&w);
        assert!(
            text.starts_with("warning[icmp_unavailable]: ICMP is unavailable"),
            "{text}"
        );
        assert!(
            !text.contains('{') && !text.contains('"'),
            "not JSON: {text}"
        );
        assert!(!text.contains('\u{1b}'), "{text:?}");
    }

    #[test]
    fn a_credential_warning_says_cleartext() {
        let w: llm_discovery::ScanWarning = serde_json::from_value(serde_json::json!({
            "kind": "credential_presented", "url": "http://10.0.0.5:8000/", "tier": "global",
            "plaintext": true, "outcome": "authenticated"
        }))
        .expect("warning");
        assert!(
            warning_text(&w).contains("cleartext"),
            "{}",
            warning_text(&w)
        );
    }
}
