//! Sanitizing of untrusted, server-supplied strings (TRD 3.6.9).
//!
//! Model ids, names, versions and warning text come from network peers. Control (`Cc`) and format
//! (`Cf`) characters are the ones that can hide or reorder text in a terminal or a log: ANSI escape
//! sequences, bidi overrides, zero-width characters. Identifiers that contain any of them are
//! dropped; other strings have them stripped and are capped.
//!
//! `Cc` is exactly `char::is_control`. `Cf` is a checked-in range table, so the library carries no
//! Unicode dependency; a dev-dependency cross-check keeps the table complete.

use std::borrow::Cow;

/// The longest model id kept, in bytes.
pub(crate) const MAX_ID_BYTES: usize = 512;
/// The cap for display names, versions and provider names, in bytes.
pub(crate) const MAX_STRING_BYTES: usize = 1024;
/// The cap for warning and TLS-failure text, in bytes.
pub(crate) const MAX_WARNING_BYTES: usize = 256;

/// The marker appended where a string was cut.
const ELLIPSIS: char = '\u{2026}';

/// Unicode `Cf` (format) code points, as inclusive ranges, sorted. Unicode 17.0 (the version of the
/// `unicode-general-category` dev-dependency that cross-checks it).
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

/// Whether `c` is a Unicode format character (`Cf`).
pub(crate) fn is_cf(c: char) -> bool {
    let v = u32::from(c);
    CF_RANGES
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

/// Whether `c` is stripped from displayed strings: `Cc` or `Cf`.
pub(crate) fn is_hidden(c: char) -> bool {
    c.is_control() || is_cf(c)
}

/// Strips `Cc` and `Cf`, then caps at `cap` bytes on a UTF-8 boundary, marking the cut with `…`.
/// The result, marker included, is at most `cap` bytes. Borrows when nothing changes.
pub(crate) fn sanitize_capped(s: &str, cap: usize) -> Cow<'_, str> {
    let needs_strip = s.chars().any(is_hidden);
    if !needs_strip && s.len() <= cap {
        return Cow::Borrowed(s);
    }
    let stripped: Cow<'_, str> = if needs_strip {
        Cow::Owned(s.chars().filter(|c| !is_hidden(*c)).collect())
    } else {
        Cow::Borrowed(s)
    };
    if stripped.len() <= cap {
        return stripped;
    }
    let room = cap.saturating_sub(ELLIPSIS.len_utf8());
    let mut end = room.min(stripped.len());
    while end > 0 && !stripped.is_char_boundary(end) {
        end -= 1;
    }
    let mut out = String::with_capacity(end + ELLIPSIS.len_utf8());
    out.push_str(stripped.get(..end).unwrap_or_default());
    out.push(ELLIPSIS);
    Cow::Owned(out)
}

/// Strips control (`Cc`) and format (`Cf`) characters, then caps the result at 1024 bytes.
///
/// The cap is applied on a UTF-8 boundary and marked with `…`. This is the sanitizer the library
/// applies to server-supplied strings, exposed for callers that render them.
#[must_use]
pub fn sanitize_display(s: &str) -> Cow<'_, str> {
    sanitize_capped(s, MAX_STRING_BYTES)
}

/// Sanitizes warning and TLS-failure text: stripped, capped at 256 bytes.
pub(crate) fn sanitize_warning(s: &str) -> Cow<'_, str> {
    sanitize_capped(s, MAX_WARNING_BYTES)
}

/// Validates a model id. Ids that are empty, longer than 512 bytes or contain any `Cc` or `Cf`
/// character are rejected (`None`): they are dropped, never repaired, because a repaired id could
/// collide with a different real one.
pub(crate) fn valid_id(s: &str) -> Option<&str> {
    if s.is_empty() || s.len() > MAX_ID_BYTES || s.chars().any(is_hidden) {
        None
    } else {
        Some(s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_table_is_sorted_and_disjoint() {
        for w in CF_RANGES.windows(2) {
            assert!(w[0].1 < w[1].0, "{w:?}");
        }
        for (lo, hi) in CF_RANGES {
            assert!(lo <= hi);
        }
    }

    /// Every named class from the acceptance list, as (label, input).
    const HIDDEN: &[(&str, &str)] = &[
        ("C0 NUL", "\u{0}"),
        ("C0 BEL", "\u{7}"),
        ("C0 LF", "\n"),
        ("C0 CR", "\r"),
        ("C0 TAB", "\t"),
        ("DEL", "\u{7f}"),
        ("C1 start", "\u{80}"),
        ("C1 NEL", "\u{85}"),
        ("C1 end", "\u{9f}"),
        ("ANSI ESC", "\u{1b}"),
        ("bidi LRE", "\u{202a}"),
        ("bidi RLE", "\u{202b}"),
        ("bidi PDF", "\u{202c}"),
        ("bidi LRO", "\u{202d}"),
        ("bidi RLO", "\u{202e}"),
        ("bidi LRI", "\u{2066}"),
        ("bidi RLI", "\u{2067}"),
        ("bidi FSI", "\u{2068}"),
        ("bidi PDI", "\u{2069}"),
        ("zero-width space", "\u{200b}"),
        ("ZWNJ", "\u{200c}"),
        ("ZWJ", "\u{200d}"),
        ("BOM", "\u{feff}"),
        ("soft hyphen", "\u{ad}"),
        ("tag character", "\u{e0041}"),
    ];

    #[test]
    fn every_hidden_class_is_stripped_from_display_strings() {
        for (label, h) in HIDDEN {
            let input = format!("a{h}b");
            assert_eq!(sanitize_display(&input), "ab", "{label}");
            assert!(is_hidden(h.chars().next().unwrap()), "{label}");
        }
    }

    #[test]
    fn ids_with_any_hidden_character_are_dropped() {
        for (label, h) in HIDDEN {
            assert_eq!(valid_id(&format!("llama{h}3")), None, "{label}");
        }
        assert_eq!(
            valid_id("llama3:8b-instruct-q4_K_M"),
            Some("llama3:8b-instruct-q4_K_M")
        );
        assert_eq!(valid_id("org/model-v1.5"), Some("org/model-v1.5"));
        assert_eq!(
            valid_id("caf\u{e9} \u{4e2d}\u{6587}"),
            Some("caf\u{e9} \u{4e2d}\u{6587}")
        );
    }

    #[test]
    fn ids_that_are_empty_or_too_long_are_dropped() {
        assert_eq!(valid_id(""), None);
        assert!(valid_id(&"a".repeat(512)).is_some());
        assert!(valid_id(&"a".repeat(513)).is_none());
        // The limit is in bytes: 257 two-byte characters are 514 bytes.
        assert!(valid_id(&"\u{e9}".repeat(257)).is_none());
        assert!(valid_id(&"\u{e9}".repeat(256)).is_some());
    }

    #[test]
    fn clean_short_strings_are_borrowed() {
        let s = "plain text";
        assert!(matches!(sanitize_display(s), Cow::Borrowed(_)));
        assert!(matches!(sanitize_warning(s), Cow::Borrowed(_)));
    }

    #[test]
    fn long_strings_are_cut_on_a_char_boundary_with_a_marker_within_the_cap() {
        let long = "x".repeat(5000);
        let out = sanitize_display(&long);
        assert_eq!(out.len(), 1024);
        assert!(out.ends_with('\u{2026}'));
        assert_eq!(&out[..1021], &"x".repeat(1021));

        // 3-byte characters: the cut must not split one.
        let wide = "\u{4e2d}".repeat(2000);
        let out = sanitize_display(&wide);
        assert!(out.len() <= 1024);
        assert!(out.ends_with('\u{2026}'));
        assert_eq!(out.chars().filter(|c| *c == '\u{4e2d}').count(), 340);

        let warn = "y".repeat(300);
        let out = sanitize_warning(&warn);
        assert_eq!(out.len(), 256);
        assert!(out.ends_with('\u{2026}'));

        // Exactly at the cap: unchanged.
        let exact = "z".repeat(1024);
        assert_eq!(sanitize_display(&exact), exact.as_str());
        let over = "z".repeat(1025);
        assert_eq!(sanitize_display(&over).len(), 1024);
    }

    #[test]
    fn stripping_happens_before_the_cap() {
        // 1024 visible bytes surrounded by hidden ones are not cut.
        let s = format!("\u{202e}{}\u{200b}", "q".repeat(1024));
        assert_eq!(sanitize_display(&s), "q".repeat(1024).as_str());
    }

    #[test]
    fn an_ansi_sequence_loses_its_escape_so_it_cannot_act() {
        let out = sanitize_display("\u{1b}[2J\u{1b}[31mred");
        assert!(!out.contains('\u{1b}'));
        assert_eq!(out, "[2J[31mred");
    }

    #[test]
    fn tiny_caps_never_panic_or_exceed() {
        for cap in 0..8 {
            let out = sanitize_capped("\u{4e2d}\u{4e2d}\u{4e2d}", cap);
            assert!(out.len() <= cap || cap < 3, "cap {cap}: {out:?}");
        }
    }

    /// The checked-in table must equal the Unicode `Cf` category of the cross-check crate.
    #[test]
    fn the_cf_table_matches_the_unicode_database() {
        use unicode_general_category::{GeneralCategory, get_general_category};
        for v in 0..=0x10FFFFu32 {
            let Some(c) = char::from_u32(v) else { continue };
            let want = get_general_category(c) == GeneralCategory::Format;
            assert_eq!(is_cf(c), want, "U+{v:04X}");
        }
    }
}
