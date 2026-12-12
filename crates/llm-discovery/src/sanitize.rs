//! Sanitizing of untrusted, server-supplied strings (TRD 3.6.9).
//!
//! Model ids, names, versions and warning text come from network peers. Control (`Cc`) and format
//! (`Cf`) characters are the ones that can hide or reorder text in a terminal or a log: ANSI escape
//! sequences, bidi overrides, zero-width characters. The line and paragraph separators U+2028 and
//! U+2029 (`Zl`, `Zp`) are stripped too: the library's strings reach logs, stderr and NDJSON as well
//! as the TUI, and these split lines in many consumers. Identifiers that contain any of them are
//! dropped; other strings have them stripped and are capped.
//!
//! Identifiers are held to a stricter rule: they are also dropped when they contain a character that
//! renders as nothing (the Hangul fillers and the other default-ignorable code points that are not
//! `Cf`), because two ids that look identical but differ would otherwise both be shown.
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

/// Default-ignorable code points (Unicode `DerivedCoreProperties`) that are **not** `Cf`, as
/// inclusive sorted ranges: they render as nothing, so an id containing one can look identical to a
/// different id. This includes the Hangul fillers U+115F, U+1160, U+3164 and U+FFA0, the combining
/// grapheme joiner, the variation selectors, and the unassigned default-ignorable blocks.
const INVISIBLE_ID_RANGES: &[(u32, u32)] = &[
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
pub(crate) fn is_cf(c: char) -> bool {
    in_table(CF_RANGES, c)
}

/// Whether `c` is the line separator U+2028 (`Zl`) or the paragraph separator U+2029 (`Zp`).
fn is_line_separator(c: char) -> bool {
    matches!(c, '\u{2028}' | '\u{2029}')
}

/// Whether `c` is stripped from displayed strings: `Cc`, `Cf`, `Zl` or `Zp`.
pub(crate) fn is_hidden(c: char) -> bool {
    c.is_control() || is_cf(c) || is_line_separator(c)
}

/// Whether `c` renders as nothing without being `Cc`, `Cf`, `Zl` or `Zp`. Used for ids only.
fn is_invisible_in_id(c: char) -> bool {
    in_table(INVISIBLE_ID_RANGES, c)
}

/// Strips `Cc`, `Cf`, `Zl` and `Zp`, then caps at `cap` bytes on a UTF-8 boundary, marking the cut with `…`.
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

/// Strips `Cc`, `Cf`, `Zl` and `Zp` like [`sanitize_display`], but keeps `\n` and `\t` and applies no cap.
///
/// For multi-line server text, such as an error body, that the caller folds or truncates itself.
#[must_use]
pub fn sanitize_multiline(s: &str) -> Cow<'_, str> {
    let hidden = |c: char| is_hidden(c) && c != '\n' && c != '\t';
    if s.chars().any(hidden) {
        Cow::Owned(s.chars().filter(|c| !hidden(*c)).collect())
    } else {
        Cow::Borrowed(s)
    }
}

/// Validates a model id. Ids that are empty, longer than 512 bytes, or contain a `Cc`, `Cf`, `Zl` or
/// `Zp` character, a Hangul filler or any other default-ignorable code point are rejected (`None`):
/// they are dropped, never repaired, because a repaired id could collide with a different real one.
pub(crate) fn valid_id(s: &str) -> Option<&str> {
    if s.is_empty()
        || s.len() > MAX_ID_BYTES
        || s.chars().any(|c| is_hidden(c) || is_invisible_in_id(c))
    {
        None
    } else {
        Some(s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_tables_are_sorted_and_disjoint() {
        for table in [CF_RANGES, INVISIBLE_ID_RANGES] {
            for w in table.windows(2) {
                assert!(w[0].1 < w[1].0, "{w:?}");
            }
            for (lo, hi) in table {
                assert!(lo <= hi);
            }
        }
    }

    #[test]
    fn the_invisible_id_table_never_overlaps_cc_cf_zl_or_zp() {
        for (lo, hi) in INVISIBLE_ID_RANGES {
            for v in *lo..=*hi {
                let c = char::from_u32(v).expect("scalar value");
                assert!(!is_hidden(c), "U+{v:04X} is already stripped");
            }
        }
    }

    /// Zl and Zp split lines in logs, stderr and NDJSON consumers.
    #[test]
    fn line_and_paragraph_separators_are_stripped_and_make_ids_invalid() {
        for c in ['\u{2028}', '\u{2029}'] {
            assert_eq!(
                sanitize_display(&format!("a{c}b")),
                "ab",
                "U+{:04X}",
                c as u32
            );
            assert_eq!(valid_id(&format!("a{c}b")), None, "U+{:04X}", c as u32);
        }
        // The neighbours are untouched: U+2027 (hyphenation point) and U+202F (narrow no-break space,
        // `Zs`) are visible or ordinary spaces.
        assert_eq!(
            sanitize_display("a\u{2027}b\u{202f}c"),
            "a\u{2027}b\u{202f}c"
        );
    }

    /// One case per class of invisible character in ids, from the review.
    #[test]
    fn invisible_characters_make_an_id_invalid_but_are_kept_in_display_strings() {
        let classes: &[(&str, char)] = &[
            ("Hangul Choseong filler", '\u{115f}'),
            ("Hangul Jungseong filler", '\u{1160}'),
            ("Hangul filler", '\u{3164}'),
            ("halfwidth Hangul filler", '\u{ffa0}'),
            ("combining grapheme joiner", '\u{34f}'),
            ("Khmer inherent vowel", '\u{17b4}'),
            ("Mongolian free variation selector", '\u{180b}'),
            ("Mongolian free variation selector four", '\u{180f}'),
            ("unassigned default-ignorable U+2065", '\u{2065}'),
            ("variation selector 16", '\u{fe0f}'),
            ("variation selector 1", '\u{fe00}'),
            ("unassigned default-ignorable U+FFF0", '\u{fff0}'),
            ("unassigned default-ignorable U+FFF8", '\u{fff8}'),
            ("unassigned tag-block code point", '\u{e0002}'),
            ("unassigned tag-block U+E0080", '\u{e0080}'),
            ("variation selector supplement", '\u{e0100}'),
            ("unassigned default-ignorable U+E01F0", '\u{e01f0}'),
        ];
        for (label, c) in classes {
            let id = format!("llama{c}3");
            assert_eq!(valid_id(&id), None, "{label}");
            // Display strings keep them: they are not Cc, Cf, Zl or Zp.
            assert_eq!(sanitize_display(&id), id.as_str(), "{label}");
        }
        // Ordinary ids with non-ASCII letters stay valid, including the Hangul syllables around the
        // fillers and the combining marks that are not default-ignorable.
        for ok in [
            "\u{d55c}\u{ad6d}\u{c5b4}",
            "e\u{301}",
            "\u{1100}\u{1161}",
            "model\u{fe1f}",
            "model\u{ff9f}",
        ] {
            assert_eq!(valid_id(ok), Some(ok), "{ok:?}");
        }
    }

    /// The stripped set is exactly Cc, Cf, Zl and Zp, checked against the Unicode database.
    #[test]
    fn hidden_is_cc_cf_zl_and_zp_over_every_code_point() {
        use unicode_general_category::{GeneralCategory as G, get_general_category};
        for v in 0..=0x10FFFFu32 {
            let Some(c) = char::from_u32(v) else { continue };
            let want = matches!(
                get_general_category(c),
                G::Control | G::Format | G::LineSeparator | G::ParagraphSeparator
            );
            assert_eq!(is_hidden(c), want, "U+{v:04X}");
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

    #[test]
    fn multiline_keeps_newline_and_tab_and_borrows_when_clean() {
        let clean = "a\n\tb";
        assert!(matches!(sanitize_multiline(clean), Cow::Borrowed(_)));
        assert_eq!(
            sanitize_multiline("a\u{1b}[31m\nb\u{200b}\t\u{2028}c\r"),
            "a[31m\nb\tc"
        );
    }

    #[test]
    fn multiline_has_no_cap() {
        let long = "x\n".repeat(5000);
        assert_eq!(sanitize_multiline(&long).len(), long.len());
    }
}
