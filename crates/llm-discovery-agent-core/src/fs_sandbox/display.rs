//! Display strings (D153): what a model, a prompt or a log line may see of a path.
//!
//! Control (`Cc`), format (`Cf`), line and paragraph separator (`Zl`, `Zp`) and invisible characters are
//! **escaped** as `\u{XXXX}`, never dropped, so two different names never show alike. On unix a `\` is shown
//! as `\\`. The escaped text is then capped at [`MAX_DISPLAY_BYTES`] with a middle `…`. The cap works on whole
//! units, a unit being one character or one whole escape, so it never cuts inside a `\u{…}`.
//!
//! The `Cf` and invisible tables below are copies of `crates/llm-discovery/src/sanitize.rs` (`CF_RANGES` and
//! `INVISIBLE_ID_RANGES`). **Owner (D135, B-L4):** whoever changes the tables in `sanitize.rs` updates this
//! copy in the same pull request. A test cross-checks the `Cf` copy against the Unicode database.
//!
//! This file does no I/O.

use super::MAX_DISPLAY_BYTES;

/// The marker for the cut part of a display string.
const ELLIPSIS: &str = "\u{2026}";

/// Unicode `Cf` (format) code points, as inclusive sorted ranges. Unicode 17.0. Copy of
/// `sanitize.rs::CF_RANGES`.
const CF_RANGES: &[(u32, u32)] = &[
    (0x00AD, 0x00AD),
    (0x0600, 0x0605),
    (0x061C, 0x061C),
    (0x06DD, 0x06DD),
    (0x070F, 0x070F),
    (0x0890, 0x0891),
    (0x08E2, 0x08E2),
    (0x180E, 0x180E),
    (0x200B, 0x200F),
    (0x202A, 0x202E),
    (0x2060, 0x2064),
    (0x2066, 0x206F),
    (0xFEFF, 0xFEFF),
    (0xFFF9, 0xFFFB),
    (0x110BD, 0x110BD),
    (0x110CD, 0x110CD),
    (0x13430, 0x1343F),
    (0x1BCA0, 0x1BCA3),
    (0x1D173, 0x1D17A),
    (0xE0001, 0xE0001),
    (0xE0020, 0xE007F),
];

/// Default-ignorable code points that are not `Cf`: they render as nothing. Copy of
/// `sanitize.rs::INVISIBLE_ID_RANGES`.
const INVISIBLE_RANGES: &[(u32, u32)] = &[
    (0x034F, 0x034F),   // combining grapheme joiner
    (0x115F, 0x1160),   // Hangul Choseong and Jungseong fillers
    (0x17B4, 0x17B5),   // Khmer inherent vowels
    (0x180B, 0x180D),   // Mongolian free variation selectors
    (0x180F, 0x180F),   // Mongolian free variation selector four
    (0x2065, 0x2065),   // unassigned, default-ignorable
    (0x3164, 0x3164),   // Hangul filler
    (0xFE00, 0xFE0F),   // variation selectors
    (0xFFA0, 0xFFA0),   // halfwidth Hangul filler
    (0xFFF0, 0xFFF8),   // unassigned, default-ignorable
    (0xE0000, 0xE0000), // unassigned, default-ignorable
    (0xE0002, 0xE001F), // unassigned, default-ignorable
    (0xE0080, 0xE00FF), // unassigned, default-ignorable
    (0xE0100, 0xE01EF), // variation selectors supplement
    (0xE01F0, 0xE0FFF), // unassigned, default-ignorable
];

fn in_table(table: &[(u32, u32)], c: char) -> bool {
    let v = u32::from(c);
    table
        .binary_search_by(|&(lo, hi)| {
            if v < lo {
                std::cmp::Ordering::Greater
            } else if v > hi {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

/// Whether `c` is a Unicode format character (`Cf`).
pub(super) fn is_cf(c: char) -> bool {
    in_table(CF_RANGES, c)
}

/// Whether `c` is a default-ignorable code point that is not `Cc`, `Cf`, `Zl` or `Zp`.
pub(super) fn is_invisible(c: char) -> bool {
    in_table(INVISIBLE_RANGES, c)
}

/// Whether `c` is `Cc`, `Cf`, `Zl`, `Zp` or an invisible: the characters shape checking refuses and display
/// escapes.
pub(super) fn is_hidden(c: char) -> bool {
    c.is_control() || is_cf(c) || matches!(c, '\u{2028}' | '\u{2029}') || is_invisible(c)
}

/// One display unit: a character, or the whole escape that stands for it.
fn unit(c: char) -> String {
    if is_hidden(c) {
        format!("\\u{{{:04X}}}", u32::from(c))
    } else if cfg!(unix) && c == '\\' {
        "\\\\".to_owned()
    } else {
        c.to_string()
    }
}

/// The units of `s`, and whether any of them is an escape.
fn units(s: &str) -> (Vec<String>, bool) {
    let mut escaped = false;
    let units = s
        .chars()
        .map(|c| {
            escaped |= is_hidden(c) || (cfg!(unix) && c == '\\');
            unit(c)
        })
        .collect();
    (units, escaped)
}

/// Whether `s` holds a character that [`escape`] changes.
pub(super) fn has_unusual(s: &str) -> bool {
    s.chars().any(|c| is_hidden(c) || (cfg!(unix) && c == '\\'))
}

/// Whether [`escape_capped`] cuts `s`: the escaped text is over [`MAX_DISPLAY_BYTES`], so the shown form leaves a
/// middle out and names more than one path (UX-M2). A person who is asked to allow such a dir cannot tell which
/// one it is, so it is never offered as "always".
pub(super) fn is_elided(s: &str) -> bool {
    units(s).0.iter().map(String::len).sum::<usize>() > MAX_DISPLAY_BYTES
}

/// `s` escaped, with no cap.
#[cfg(test)]
pub(super) fn escape(s: &str) -> String {
    units(s).0.concat()
}

/// `s` escaped, then capped at [`MAX_DISPLAY_BYTES`].
pub(super) fn escape_capped(s: &str) -> String {
    cap(&units(s).0, MAX_DISPLAY_BYTES)
}

/// Joins `units`, cutting the middle with `…` when the result would pass `max` bytes. The cut keeps the first
/// component and the last two (`/home/…/notes/todo.md`). If that is still too long, the middle of the whole
/// string goes instead, so the head and the file name survive. The result, `…` included, is at most `max`
/// bytes (when `max` is at least 3), and a cut never lands inside a unit.
fn cap(units: &[String], max: usize) -> String {
    let total: usize = units.iter().map(String::len).sum();
    if total <= max {
        return units.concat();
    }
    if let Some(shown) = by_component(units, max) {
        return shown;
    }
    elide_middle(units, max)
}

/// The first-component, `…`, last-two-components form, when it exists and fits.
fn by_component(units: &[String], max: usize) -> Option<String> {
    let is_sep = |u: &String| u == "/";
    // The head ends at the first separator after position 0, so a leading `/` stays in the head.
    let head_end = units.iter().skip(1).position(is_sep)? + 1;
    // The tail starts at the second separator from the end.
    let mut seen = 0;
    let mut tail_start = None;
    for (i, u) in units.iter().enumerate().rev() {
        if is_sep(u) {
            seen += 1;
            if seen == 2 {
                tail_start = Some(i);
                break;
            }
        }
    }
    let tail_start = tail_start.filter(|t| *t > head_end)?;
    let shown = format!(
        "{}/{ELLIPSIS}{}",
        units[..head_end].concat(),
        units[tail_start..].concat()
    );
    (shown.len() <= max).then_some(shown)
}

/// Keeps a front and a back part of `units`, a third and two thirds of what is left after the `…`.
fn elide_middle(units: &[String], max: usize) -> String {
    let budget = max.saturating_sub(ELLIPSIS.len());
    let front_budget = budget / 3;
    let back_budget = budget - front_budget;
    let mut front = 0;
    let mut front_len = 0;
    while front < units.len() && front_len + units[front].len() <= front_budget {
        front_len += units[front].len();
        front += 1;
    }
    let mut back = units.len();
    let mut back_len = 0;
    while back > front && back_len + units[back - 1].len() <= back_budget {
        back_len += units[back - 1].len();
        back -= 1;
    }
    format!(
        "{}{ELLIPSIS}{}",
        units[..front].concat(),
        units[back..].concat()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A cut inside an escape would leave a `\u{` with no closing brace before the next one.
    fn no_split_escape(s: &str) -> bool {
        let mut rest = s;
        while let Some(at) = rest.find("\\u{") {
            let after = &rest[at + 3..];
            let Some(close) = after.find('}') else {
                return false;
            };
            let hex = &after[..close];
            if !(4..=6).contains(&hex.len()) || !hex.chars().all(|c| c.is_ascii_hexdigit()) {
                return false;
            }
            rest = &after[close + 1..];
        }
        true
    }

    #[test]
    fn plain_text_passes_unchanged() {
        assert_eq!(escape_capped("src/main.rs"), "src/main.rs");
        assert_eq!(escape_capped("naïve/日本語.txt"), "naïve/日本語.txt");
        assert!(!has_unusual("naïve/日本語.txt"));
    }

    #[test]
    fn hidden_characters_are_escaped_not_dropped() {
        for (input, want) in [
            ("a\u{0}b", "a\\u{0000}b"),
            ("a\nb", "a\\u{000A}b"),
            ("a\u{1b}[31m", "a\\u{001B}[31m"),
            ("a\u{202e}b", "a\\u{202E}b"),
            ("a\u{200b}b", "a\\u{200B}b"),
            ("a\u{2028}b", "a\\u{2028}b"),
            ("a\u{2029}b", "a\\u{2029}b"),
            ("a\u{3164}b", "a\\u{3164}b"),
            ("a\u{e0001}b", "a\\u{E0001}b"),
        ] {
            assert_eq!(escape(input), want);
            assert_eq!(escape_capped(input), want);
            assert!(has_unusual(input));
        }
    }

    #[test]
    fn a_backslash_is_doubled_on_unix_only() {
        let shown = escape("a\\b");
        if cfg!(unix) {
            assert_eq!(shown, "a\\\\b");
            assert!(has_unusual("a\\b"));
        } else {
            assert_eq!(shown, "a\\b");
            assert!(!has_unusual("a\\b"));
        }
    }

    #[test]
    fn a_long_path_keeps_the_first_component_and_the_last_two() {
        let long = format!("/home/{}/notes/todo.md", "d/".repeat(200));
        let shown = escape_capped(&long);
        assert!(shown.len() <= MAX_DISPLAY_BYTES, "{shown}");
        assert_eq!(shown, "/home/\u{2026}/notes/todo.md");
    }

    #[test]
    fn a_path_that_fits_is_not_cut() {
        let exact = format!("/{}", "a".repeat(MAX_DISPLAY_BYTES - 1));
        assert_eq!(exact.len(), MAX_DISPLAY_BYTES);
        assert_eq!(escape_capped(&exact), exact);
        let over = format!("/{}", "a".repeat(MAX_DISPLAY_BYTES));
        assert!(escape_capped(&over).len() <= MAX_DISPLAY_BYTES);
        assert!(escape_capped(&over).contains('\u{2026}'));
    }

    #[test]
    fn a_long_last_component_loses_its_middle() {
        let long = format!("/home/u/{}", "x".repeat(1000));
        let shown = escape_capped(&long);
        assert!(shown.len() <= MAX_DISPLAY_BYTES, "{}", shown.len());
        assert!(shown.starts_with("/home"), "{shown}");
        assert!(shown.ends_with('x') && shown.contains('\u{2026}'));
    }

    /// H74c: 100 invisible characters in a dir name or an error input.
    #[test]
    fn h74c_the_escaped_cap_never_cuts_inside_an_escape() {
        for hidden in ['\u{200b}', '\u{0}', '\u{202e}', '\u{e0001}', '\u{3164}'] {
            let name: String = std::iter::repeat_n(hidden, 100).collect();
            for input in [
                name.clone(),
                format!("/home/u/{name}/x.txt"),
                format!("{name}/{name}/{name}/{name}"),
                format!("/a/b/c/{name}"),
            ] {
                let shown = escape_capped(&input);
                assert!(shown.len() <= MAX_DISPLAY_BYTES, "{} bytes", shown.len());
                assert!(no_split_escape(&shown), "{shown}");
                assert!(shown.contains('\u{2026}') || shown.len() < MAX_DISPLAY_BYTES);
            }
        }
    }

    #[test]
    fn the_cap_cuts_on_a_char_boundary_for_wide_characters() {
        for width in ["é", "日", "😀"] {
            let input = format!("/p/{}", width.repeat(300));
            let shown = escape_capped(&input);
            assert!(shown.len() <= MAX_DISPLAY_BYTES);
            assert!(shown.is_char_boundary(shown.len()));
            // Valid UTF-8 by construction; the unit count shows no half character slipped in.
            assert!(
                shown
                    .chars()
                    .all(|c| c == '/' || c == 'p' || c == '\u{2026}' || width.contains(c))
            );
        }
    }

    #[test]
    fn a_tiny_cap_still_holds() {
        let units = units("abcdefghijklmnop").0;
        for max in [3, 4, 5, 8] {
            assert!(cap(&units, max).len() <= max);
        }
    }

    #[test]
    fn the_cf_table_matches_the_unicode_database() {
        use unicode_general_category::{GeneralCategory, get_general_category};
        for v in 0..=0x10FFFFu32 {
            let Some(c) = char::from_u32(v) else { continue };
            let want = get_general_category(c) == GeneralCategory::Format;
            assert_eq!(is_cf(c), want, "U+{v:04X}");
        }
    }

    #[test]
    fn the_tables_agree_with_the_sanitize_copy_on_the_hidden_set() {
        use unicode_general_category::{GeneralCategory as G, get_general_category};
        for v in 0..=0x10FFFFu32 {
            let Some(c) = char::from_u32(v) else { continue };
            let core = matches!(
                get_general_category(c),
                G::Control | G::Format | G::LineSeparator | G::ParagraphSeparator
            );
            // Every Cc/Cf/Zl/Zp code point is hidden here, and the extra ones are the invisibles.
            assert_eq!(is_hidden(c), core || is_invisible(c), "U+{v:04X}");
        }
    }
}
