//! Text helpers of the fs tools (TRD 4.5, 4.6): output paths, the 200-byte line cut, the literal and regex line
//! matchers, the binary sniff, the lossy decode, and the output cap. Pure functions: no I/O.

use std::borrow::Cow;

use regex::{Regex, RegexBuilder};
use regex_syntax::{ParserBuilder, ast, hir};

/// Quotes a value in a message: sanitized and capped at 64 bytes (the one `echo` of the crate).
#[allow(unused_imports)]
pub(super) use crate::error::echo;

/// The longest match line `search_text` prints, in bytes (D197).
pub(super) const LINE_CUT: usize = 200;
/// How much of the start of a file is looked at for a NUL (D197).
pub(super) const SNIFF_BYTES: usize = 8 << 10;
/// The most bytes one regex call looks at (S-H5, D249).
pub(super) const REGEX_WINDOW: usize = 64 << 10;
/// How much consecutive windows share, so a match that crosses an edge is found.
pub(super) const REGEX_OVERLAP: usize = 4 << 10;
/// The compiled-program limit of a regex (S-H5, D249): the TRD's ceiling of 1 MiB. At 256 KiB a Unicode `\w{1,n}`
/// fits only to n = 5; at 1 MiB it fits to n = 20, and the ASCII form `(?-u:\w){1,n}` to n = 7,708 (F72's table).
pub(super) const REGEX_SIZE_LIMIT: usize = 1 << 20;
/// The lazy-DFA cache of one regex.
const REGEX_DFA_LIMIT: usize = 1 << 21;
/// The nesting depth of a regex.
const REGEX_NEST_LIMIT: u32 = 32;

// ------------------------------------------------------------------------------------------------- paths

/// The model's `path` as the output prints it (D198): `.` and empty parts dropped, `/` separators, a leading `/`
/// kept. `None`, `""` and `"."` give `""`.
pub(super) fn normalize_base(path: Option<&str>) -> String {
    let Some(path) = path else {
        return String::new();
    };
    let unified: Cow<'_, str> = if cfg!(windows) {
        Cow::Owned(path.replace('\\', "/"))
    } else {
        Cow::Borrowed(path)
    };
    let parts: Vec<&str> = unified
        .split('/')
        .filter(|part| !part.is_empty() && *part != ".")
        .collect();
    let body = parts.join("/");
    if unified.starts_with('/') {
        format!("/{body}")
    } else {
        body
    }
}

/// A path the tool prints: the base from [`normalize_base`] joined with the relative path. A child whose name starts
/// with `~` at the top of an anchor-relative listing prints as `./~name`, because `~name` is refused as `Tilde`
/// (D204).
pub(super) fn join_path(base: &str, rel: &str) -> String {
    if base.is_empty() {
        if rel.starts_with('~') {
            format!("./{rel}")
        } else {
            rel.to_owned()
        }
    } else if base == "/" {
        format!("/{rel}")
    } else {
        format!("{base}/{rel}")
    }
}

// ------------------------------------------------------------------------------------------------- lines

/// The longest prefix of `line` that is at most `max` bytes and ends on a char boundary. The cut is made on the
/// **original** line, never on a lowercased copy (S-L7), so it is always a prefix of what the file holds.
pub(super) fn cut_at(line: &str, max: usize) -> &str {
    if line.len() <= max {
        return line;
    }
    let mut end = max;
    while !line.is_char_boundary(end) {
        end -= 1;
    }
    &line[..end]
}

/// [`cut_at`] at [`LINE_CUT`] bytes.
pub(super) fn cut_line(line: &str) -> &str {
    cut_at(line, LINE_CUT)
}

/// Whether `head` (the first bytes of a file) looks binary: a NUL in the first [`SNIFF_BYTES`] (D197).
pub(super) fn looks_binary(head: &[u8]) -> bool {
    head[..head.len().min(SNIFF_BYTES)].contains(&0)
}

/// `bytes` as text, with U+FFFD for what is not UTF-8.
pub(super) fn decode_lossy(bytes: &[u8]) -> Cow<'_, str> {
    String::from_utf8_lossy(bytes)
}

/// The lines of `buf`, split on `\n`, each without its `\r\n` or `\n`. A last line with no terminator is a line;
/// an empty buffer has none.
pub(super) fn lines(buf: &[u8]) -> impl Iterator<Item = &[u8]> {
    let body = buf.strip_suffix(b"\n").unwrap_or(buf);
    // `split` of an empty slice yields one empty line, which an empty buffer does not have.
    body.split(|byte| *byte == b'\n')
        .map(|line| line.strip_suffix(b"\r").unwrap_or(line))
        .skip(usize::from(buf.is_empty()))
}

// ------------------------------------------------------------------------------------------------- matching

/// Finds a `\p{...}` or `\P{...}` class, at the top level of the pattern or inside a bracket.
struct UnicodeClassFinder {
    found: bool,
}

impl ast::Visitor for UnicodeClassFinder {
    type Output = bool;
    type Err = std::convert::Infallible;

    fn finish(self) -> Result<bool, Self::Err> {
        Ok(self.found)
    }

    fn visit_pre(&mut self, node: &ast::Ast) -> Result<(), Self::Err> {
        self.found |= matches!(node, ast::Ast::ClassUnicode(_));
        Ok(())
    }

    fn visit_class_set_item_pre(&mut self, item: &ast::ClassSetItem) -> Result<(), Self::Err> {
        self.found |= matches!(item, ast::ClassSetItem::Unicode(_));
        Ok(())
    }
}

/// Whether the pattern has a Unicode class (`\p{...}`, `\pL`, `[\p{...}]`). A pattern that does not parse has none
/// (the caller has already refused it).
fn has_unicode_class(pattern: &str) -> bool {
    let Ok(tree) = ast::parse::ParserBuilder::new()
        .nest_limit(REGEX_NEST_LIMIT)
        .octal(false)
        .ignore_whitespace(false)
        .build()
        .parse(pattern)
    else {
        return false;
    };
    ast::visit(&tree, UnicodeClassFinder { found: false }).unwrap_or(false)
}

/// What one line search found.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) struct Scan {
    /// The line matches.
    pub(super) matched: bool,
    /// The caller's stop check said stop between windows: the answer is not complete.
    pub(super) stopped: bool,
    /// The line was longer than a window and was searched in parts (D249).
    pub(super) in_parts: bool,
}

/// A line matcher: plain text (the default) or a regex (D195, D238).
#[derive(Debug)]
pub(super) enum LineMatcher {
    /// Every char literal. With `fold`, the line and the needle are lowercased with Unicode `to_lowercase`.
    Literal { needle: String, fold: bool },
    /// A compiled regex, searched in windows.
    Regex(Regex),
}

impl LineMatcher {
    /// A plain-text matcher.
    pub(super) fn literal(pattern: &str, case_insensitive: bool) -> Self {
        LineMatcher::Literal {
            needle: if case_insensitive {
                pattern.to_lowercase()
            } else {
                pattern.to_owned()
            },
            fold: case_insensitive,
        }
    }

    /// A regex matcher, compiled once per call with the limits of §4.6.
    ///
    /// # Errors
    ///
    /// The [`RegexRefusal`] class of a pattern that does not parse, translate or fit.
    pub(super) fn regex(pattern: &str, case_insensitive: bool) -> Result<Self, RegexRefusal> {
        // Parsed and translated first, so a failure can be classified without quoting the pattern.
        if let Err(error) = ParserBuilder::new()
            .nest_limit(REGEX_NEST_LIMIT)
            .case_insensitive(case_insensitive)
            .unicode(true)
            .multi_line(false)
            .dot_matches_new_line(false)
            .crlf(false)
            .ignore_whitespace(false)
            .octal(false)
            .build()
            .parse(pattern)
        {
            return Err(RegexRefusal::of_syntax(&error));
        }
        // Whether a `\p{...}` class is refused must not depend on which regex features another crate of the build
        // turns on (feature unification), so the syntax tree is checked for it.
        if has_unicode_class(pattern) {
            return Err(RegexRefusal::UnicodeClass);
        }
        RegexBuilder::new(pattern)
            .size_limit(REGEX_SIZE_LIMIT)
            .dfa_size_limit(REGEX_DFA_LIMIT)
            .nest_limit(REGEX_NEST_LIMIT)
            .case_insensitive(case_insensitive)
            .unicode(true)
            .multi_line(false)
            .dot_matches_new_line(false)
            .crlf(false)
            .ignore_whitespace(false)
            .octal(false)
            .build()
            .map(LineMatcher::Regex)
            .map_err(|error| match error {
                regex::Error::CompiledTooBig(_) => RegexRefusal::TooBig,
                _ => RegexRefusal::Other,
            })
    }

    /// Whether `line` (no terminator) matches. A regex over a line longer than [`REGEX_WINDOW`] is searched in
    /// windows that overlap by [`REGEX_OVERLAP`], and `stop` is asked before each one (cancel, the time budget).
    /// A match that spans an edge and is longer than the overlap may be missed. Anchors and word boundaries
    /// (`^`, `$`, `\b`, `\B`) see the real line: a window searches from its start inside the text before it, and
    /// a match that ends at a window's right edge is accepted only by the window that reaches the line's end or
    /// goes past it. `in_parts` in the answer says the line was searched in parts.
    pub(super) fn find(&self, line: &str, stop: &mut dyn FnMut() -> bool) -> Scan {
        match self {
            LineMatcher::Literal { needle, fold } => Scan {
                matched: if *fold {
                    line.to_lowercase().contains(needle.as_str())
                } else {
                    line.contains(needle.as_str())
                },
                ..Scan::default()
            },
            LineMatcher::Regex(regex) => {
                if line.len() <= REGEX_WINDOW {
                    return Scan {
                        matched: regex.is_match(line),
                        ..Scan::default()
                    };
                }
                let mut scan = Scan {
                    in_parts: true,
                    ..Scan::default()
                };
                let mut start = 0;
                loop {
                    if stop() {
                        scan.stopped = true;
                        return scan;
                    }
                    let mut end = (start + REGEX_WINDOW).min(line.len());
                    while !line.is_char_boundary(end) {
                        end -= 1;
                    }
                    // The haystack starts at the line's start and the search at `start`, so `^` and `\b` at the
                    // left edge see the real text before it. A match that ends exactly at a window's right edge
                    // is not trusted (`$` and `\b` would see the edge, not the line): the next window finds it.
                    if regex
                        .find_at(&line[..end], start)
                        .is_some_and(|found| end == line.len() || found.end() < end)
                    {
                        scan.matched = true;
                        return scan;
                    }
                    if end == line.len() {
                        return scan;
                    }
                    start = end - REGEX_OVERLAP;
                    while !line.is_char_boundary(start) {
                        start += 1;
                    }
                }
            }
        }
    }
}

/// Why a regex was refused. Each class has one fixed text that holds neither the pattern nor the parser's own
/// message (D239).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum RegexRefusal {
    /// Lookaround or a backreference.
    LookAround,
    /// Nested past 32 levels.
    Nested,
    /// A malformed repetition.
    Repetition,
    /// A bracket or parenthesis that is not closed.
    Bracket,
    /// A bad escape.
    Escape,
    /// A Unicode class that is not available.
    UnicodeClass,
    /// Too big once compiled.
    TooBig,
    /// Anything else.
    Other,
}

impl RegexRefusal {
    /// The classes, in the order of the table of §4.6.
    #[cfg(test)]
    pub(super) const ALL: [RegexRefusal; 8] = [
        RegexRefusal::LookAround,
        RegexRefusal::Nested,
        RegexRefusal::Repetition,
        RegexRefusal::Bracket,
        RegexRefusal::Escape,
        RegexRefusal::UnicodeClass,
        RegexRefusal::TooBig,
        RegexRefusal::Other,
    ];

    /// The class of a parser error.
    fn of_syntax(error: &regex_syntax::Error) -> Self {
        match error {
            regex_syntax::Error::Parse(error) => match error.kind() {
                ast::ErrorKind::UnsupportedLookAround
                | ast::ErrorKind::UnsupportedBackreference => RegexRefusal::LookAround,
                ast::ErrorKind::NestLimitExceeded(_) => RegexRefusal::Nested,
                ast::ErrorKind::RepetitionCountInvalid
                | ast::ErrorKind::RepetitionCountDecimalEmpty
                | ast::ErrorKind::RepetitionCountUnclosed
                | ast::ErrorKind::RepetitionMissing
                | ast::ErrorKind::DecimalEmpty
                | ast::ErrorKind::DecimalInvalid => RegexRefusal::Repetition,
                ast::ErrorKind::GroupUnclosed
                | ast::ErrorKind::GroupUnopened
                | ast::ErrorKind::ClassUnclosed
                | ast::ErrorKind::ClassRangeInvalid
                | ast::ErrorKind::ClassEscapeInvalid => RegexRefusal::Bracket,
                ast::ErrorKind::EscapeUnrecognized
                | ast::ErrorKind::EscapeHexEmpty
                | ast::ErrorKind::EscapeHexInvalid
                | ast::ErrorKind::EscapeHexInvalidDigit
                | ast::ErrorKind::EscapeUnexpectedEof => RegexRefusal::Escape,
                ast::ErrorKind::UnicodeClassInvalid => RegexRefusal::UnicodeClass,
                _ => RegexRefusal::Other,
            },
            regex_syntax::Error::Translate(error) => match error.kind() {
                hir::ErrorKind::UnicodePropertyNotFound
                | hir::ErrorKind::UnicodePropertyValueNotFound => RegexRefusal::UnicodeClass,
                _ => RegexRefusal::Other,
            },
            _ => RegexRefusal::Other,
        }
    }

    /// The fixed text.
    pub(super) fn text(self) -> &'static str {
        match self {
            RegexRefusal::LookAround => {
                "invalid regex: lookaround and backreferences are not supported; use plain text (regex: false) or simpler syntax"
            }
            RegexRefusal::Nested => {
                "invalid regex: it is nested too deeply (at most 32 levels); use simpler syntax"
            }
            RegexRefusal::Repetition => {
                "invalid regex: a repetition such as {2,5}, *, + or ? is malformed"
            }
            RegexRefusal::Bracket => {
                "invalid regex: a bracket or parenthesis is not closed or is malformed; to search for these characters as text, set regex: false"
            }
            RegexRefusal::Escape => {
                "invalid regex: an escape such as \\x is not valid; to search for a backslash as text, set regex: false"
            }
            RegexRefusal::UnicodeClass => {
                "invalid regex: Unicode classes such as \\p{...} are not supported; use \\w, \\d, \\s or [a-z] style classes"
            }
            RegexRefusal::TooBig => {
                "invalid regex: the pattern is too large once compiled; use fewer or smaller repetitions, or an ASCII class such as [A-Za-z0-9_] or (?-u:\\w) instead of \\w"
            }
            RegexRefusal::Other => {
                "invalid regex: the syntax is not supported; use plain text (regex: false) or simpler syntax"
            }
        }
    }

    /// The name of the class, for the snapshot of the fixed texts.
    #[cfg(test)]
    pub(super) fn name(self) -> &'static str {
        match self {
            RegexRefusal::LookAround => "look_around",
            RegexRefusal::Nested => "nested",
            RegexRefusal::Repetition => "repetition",
            RegexRefusal::Bracket => "bracket",
            RegexRefusal::Escape => "escape",
            RegexRefusal::UnicodeClass => "unicode_class",
            RegexRefusal::TooBig => "too_big",
            RegexRefusal::Other => "other",
        }
    }
}

// ------------------------------------------------------------------------------------------------- output cap

/// Output text that stops at a line boundary before `cap` bytes (the library's cap is 12,000; the tools use
/// `output_bytes`, 11,000, to leave room for the fence). `reserve` bytes are kept free for the lines that follow
/// the body: the truncation note and the summary.
#[derive(Debug)]
pub(super) struct Capped {
    text: String,
    cap: usize,
    reserve: usize,
    lines: usize,
}

impl Capped {
    /// An empty buffer of at most `cap` bytes, with `reserve` of them kept for [`push_tail`](Self::push_tail).
    pub(super) fn new(cap: usize, reserve: usize) -> Self {
        Self {
            text: String::new(),
            cap,
            reserve,
            lines: 0,
        }
    }

    /// Adds `line` and a newline when they fit with the reserve; otherwise adds nothing and says so. A caller that
    /// gets `false` stops, notes the truncation and adds the tail.
    pub(super) fn push_line(&mut self, line: &str) -> bool {
        if self.text.len() + line.len() + 1 + self.reserve > self.cap {
            return false;
        }
        self.text.push_str(line);
        self.text.push('\n');
        self.lines += 1;
        true
    }

    /// Adds a line of the tail (the note and the summary), which uses the reserve.
    pub(super) fn push_tail(&mut self, line: &str) {
        self.text.push_str(line);
        self.text.push('\n');
    }

    /// The lines added with [`push_line`](Self::push_line).
    #[cfg(test)]
    pub(super) fn lines(&self) -> usize {
        self.lines
    }

    /// The text, without the last newline.
    pub(super) fn finish(mut self) -> String {
        if self.text.ends_with('\n') {
            self.text.pop();
        }
        self.text
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    mod rows {
        use super::*;

        fn never() -> impl FnMut() -> bool {
            || false
        }

        #[test]
        fn f06_a_match_line_is_cut_on_a_char_boundary_of_the_original() {
            // A multibyte line: 3-byte chars cut at 198, 2-byte chars at 200, 4-byte chars at 200.
            for (unit, want) in [("日", 198), ("é", 200), ("😀", 200), ("a", 200)] {
                let line = unit.repeat(300);
                let cut = cut_line(&line);
                assert_eq!(cut.len(), want, "{unit}");
                assert!(line.starts_with(cut), "{unit}");
            }
            // Short lines are whole.
            assert_eq!(cut_line("short"), "short");
            assert_eq!(cut_at("é", 1), "");
            // Case folding changes the byte length (`İ` is 2 bytes and lowercases to 3), so the cut is taken on
            // the original line and not on the lowercased copy: it is a prefix of what the file holds.
            let line = "\u{130}".repeat(150);
            assert_eq!(line.len(), 300);
            assert!(line.to_lowercase().len() > line.len());
            let matcher = LineMatcher::literal("i", true);
            assert!(matcher.find(&line, &mut never()).matched);
            let cut = cut_line(&line);
            assert!(cut.len() <= LINE_CUT && line.starts_with(cut));
            assert_eq!(cut.len(), 200);
            assert!(std::str::from_utf8(cut.as_bytes()).is_ok());
        }

        #[test]
        fn n05a_the_fixed_texts_of_the_text_helpers_are_one_per_class() {
            // The regex classes (B3 appends the tool texts to the same snapshot): all different, none quotes a
            // pattern.
            let mut texts: Vec<&str> = RegexRefusal::ALL.iter().map(|c| c.text()).collect();
            texts.sort_unstable();
            texts.dedup();
            assert_eq!(texts.len(), RegexRefusal::ALL.len());
            for class in RegexRefusal::ALL {
                assert!(
                    class.text().starts_with("invalid regex: "),
                    "{}",
                    class.name()
                );
            }
        }
    }

    #[test]
    fn base_paths_are_normalised_and_joined() {
        assert_eq!(normalize_base(None), "");
        assert_eq!(normalize_base(Some("")), "");
        assert_eq!(normalize_base(Some(".")), "");
        assert_eq!(normalize_base(Some("./src//a/./b")), "src/a/b");
        assert_eq!(normalize_base(Some("/srv/proj/")), "/srv/proj");
        assert_eq!(normalize_base(Some("/")), "/");
        assert_eq!(join_path("", "src/main.rs"), "src/main.rs");
        assert_eq!(
            join_path("/srv/proj", "src/main.rs"),
            "/srv/proj/src/main.rs"
        );
        assert_eq!(join_path("/", "etc"), "/etc");
        // A top-level child that starts with `~` must not read as an expansion (D204).
        assert_eq!(join_path("", "~$doc.docx"), "./~$doc.docx");
        assert_eq!(join_path("sub", "~x"), "sub/~x");
    }

    #[test]
    fn lines_are_split_and_stripped() {
        let collect = |bytes: &'static [u8]| -> Vec<&'static [u8]> { lines(bytes).collect() };
        assert!(collect(b"").is_empty());
        assert_eq!(collect(b"a"), [b"a".as_slice()]);
        assert_eq!(collect(b"a\n"), [b"a".as_slice()]);
        assert_eq!(collect(b"a\r\nb\n\nc"), [b"a".as_slice(), b"b", b"", b"c"]);
        assert_eq!(collect(b"\n"), [b"".as_slice()]);
    }

    #[test]
    fn binary_files_have_a_nul_in_the_first_8_kib() {
        assert!(!looks_binary(b"plain text"));
        assert!(looks_binary(b"a\0b"));
        let mut late = vec![b'a'; SNIFF_BYTES];
        late.push(0);
        assert!(
            !looks_binary(&late),
            "a NUL after the sniffed head is not seen"
        );
        assert_eq!(decode_lossy(b"ok\xffend"), "ok\u{fffd}end");
    }

    #[test]
    fn literal_matching_is_plain_text() {
        let dots = LineMatcher::literal("foo.bar(", false);
        assert!(dots.find("call foo.bar(1)", &mut || false).matched);
        assert!(!dots.find("call fooxbar(1)", &mut || false).matched);
        let folded = LineMatcher::literal("StRiNg", true);
        assert!(folded.find("a STRING here", &mut || false).matched);
        assert!(
            !LineMatcher::literal("StRiNg", false)
                .find("a STRING here", &mut || false)
                .matched
        );
    }

    #[test]
    fn regex_matching_and_windows() {
        let matcher = LineMatcher::regex("fo+|ba[rz]", false).unwrap();
        assert!(matcher.find("xxfoooxx", &mut || false).matched);
        assert!(matcher.find("baz", &mut || false).matched);
        assert!(!matcher.find("qux", &mut || false).matched);
        assert!(!matcher.find("baz", &mut || false).in_parts);
        let ci = LineMatcher::regex("hello", true).unwrap();
        assert!(ci.find("HeLLo", &mut || false).matched);
        // A line over one window is searched in parts; a match at the far end and one across an edge are found.
        let mut line = "a".repeat(REGEX_WINDOW * 2 + 100);
        line.push_str("needle");
        let far = LineMatcher::regex("needle", false).unwrap();
        let scan = far.find(&line, &mut || false);
        assert!(scan.matched && scan.in_parts);
        let edge_at = REGEX_WINDOW - 3;
        let mut across = "a".repeat(edge_at);
        across.push_str("needle");
        across.push_str(&"a".repeat(REGEX_WINDOW));
        assert!(far.find(&across, &mut || false).matched);
        // A stop between windows ends the search, and says so.
        let mut calls = 0;
        let scan = far.find(&line, &mut || {
            calls += 1;
            calls > 1
        });
        assert!(scan.stopped && !scan.matched);
        // A multibyte line over a window is cut on char boundaries (no panic).
        let wide = "日".repeat(REGEX_WINDOW);
        assert!(!far.find(&wide, &mut || false).matched);
    }

    #[test]
    fn anchors_and_word_boundaries_see_the_real_line_at_a_window_edge() {
        let second_start = REGEX_WINDOW - REGEX_OVERLAP;
        let find = |pattern: &str, line: &str| {
            LineMatcher::regex(pattern, false)
                .unwrap()
                .find(line, &mut || false)
                .matched
        };
        // `^b` must not match where the second window begins, though a `b` is there.
        let mut line = "a".repeat(second_start);
        line.push('b');
        line.push_str(&"a".repeat(REGEX_WINDOW));
        assert!(!find("^b", &line));
        assert!(find("^a", &line));
        // `\bneedle` must not match when a word character sits just before the second window.
        let mut word = "x".repeat(second_start);
        word.push_str("needle ");
        word.push_str(&"a".repeat(REGEX_WINDOW));
        assert!(!find("\\bneedle", &word));
        assert!(find("\\Bneedle", &word));
        // `needle$` must not match at the first window's right edge when the line goes on.
        let mut tail = "a".repeat(REGEX_WINDOW - 6);
        tail.push_str("needle");
        tail.push_str(&"a".repeat(REGEX_WINDOW));
        assert!(!find("needle$", &tail));
        assert!(!find("needle\\b", &tail));
        // And it matches at the true end of a line.
        let mut end = "a".repeat(REGEX_WINDOW * 2);
        end.push_str("needle");
        assert!(find("needle$", &end));
        // A line that ends on the first window's edge is one window.
        let mut exact = "a".repeat(REGEX_WINDOW - 6);
        exact.push_str("needle");
        assert!(find("needle$", &exact));
    }

    /// The largest `n` for which `pattern(n)` compiles under `limit` bytes of program.
    fn boundary(pattern: impl Fn(usize) -> String, limit: usize) -> usize {
        let fits = |n: usize| {
            RegexBuilder::new(&pattern(n))
                .size_limit(limit)
                .nest_limit(REGEX_NEST_LIMIT)
                .build()
                .is_ok()
        };
        let (mut lo, mut hi) = (0, 1 << 16);
        while lo + 1 < hi {
            let mid = (lo + hi) / 2;
            if fits(mid) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo
    }

    #[test]
    #[ignore = "measurement: the F72 table is in the failure text of the last assert"]
    fn measure_the_regex_size_boundaries() {
        let mut table = String::new();
        for (name, limit) in [
            ("256 KiB", 256 << 10),
            ("512 KiB", 512 << 10),
            ("1 MiB", 1 << 20),
        ] {
            table.push_str(&format!(
                "{name}: \\w{{n}} {}, \\w{{1,n}} {}, [\\s\\S]{{n}} {}, (?-u:\\w){{1,n}} {}, [a-z]{{1,n}} {}, \\d{{1,n}} {}\n",
                boundary(|n| format!("\\w{{{n}}}"), limit),
                boundary(|n| format!("\\w{{1,{n}}}"), limit),
                boundary(|n| format!("[\\s\\S]{{{n}}}"), limit),
                boundary(|n| format!("(?-u:\\w){{1,{n}}}"), limit),
                boundary(|n| format!("[a-z]{{1,{n}}}"), limit),
                boundary(|n| format!("\\d{{1,{n}}}"), limit),
            ));
        }
        // read the table by making the row fail on purpose: `-- --ignored` and look at the message
        assert!(table.lines().count() != 3, "{table}");
    }

    #[test]
    fn regex_failures_are_classified_and_never_quote_the_pattern() {
        let nested = format!("{}a{}", "(".repeat(40), ")".repeat(40));
        let cases: Vec<(String, RegexRefusal)> = vec![
            ("(?=a)b".into(), RegexRefusal::LookAround),
            ("(a)\\1".into(), RegexRefusal::LookAround),
            (nested, RegexRefusal::Nested),
            ("a{2,".into(), RegexRefusal::Repetition),
            ("*a".into(), RegexRefusal::Repetition),
            ("(ab".into(), RegexRefusal::Bracket),
            ("ab)".into(), RegexRefusal::Bracket),
            ("[a-".into(), RegexRefusal::Bracket),
            ("\\y".into(), RegexRefusal::Escape),
            ("\\p{Greek}".into(), RegexRefusal::UnicodeClass),
            ("\\pL".into(), RegexRefusal::UnicodeClass),
            ("\\P{Greek}x".into(), RegexRefusal::UnicodeClass),
            ("[a\\p{Greek}]".into(), RegexRefusal::UnicodeClass),
            ("(?:[a-z]{1000}){1000}".into(), RegexRefusal::TooBig),
        ];
        for (pattern, want) in cases {
            let got = LineMatcher::regex(&pattern, false).expect_err(&pattern);
            assert_eq!(got, want, "{pattern}");
            assert!(!got.text().contains(pattern.as_str()), "{pattern}");
        }
        // Ordinary patterns compile at the 1 MiB limit. (A Unicode `\w{1,50}` does not; F72 pins the table.)
        for ok in [
            "foo|bar",
            "^\\s*fn\\s+\\w+",
            "[0-9]{4}-[0-9]{2}",
            "[A-Za-z_]{1,50}",
            "(?-u:\\w)+",
            "\\w+@\\d",
        ] {
            assert!(LineMatcher::regex(ok, false).is_ok(), "{ok}");
        }
    }

    #[test]
    fn the_output_stops_at_a_line_boundary_and_keeps_room_for_the_tail() {
        let mut out = Capped::new(40, 15);
        assert!(out.push_line("0123456789"));
        assert!(out.push_line("abcdefghij"));
        // 22 bytes used; another 11 would leave 7 for a 15 byte reserve.
        assert!(!out.push_line("0123456789"));
        assert_eq!(out.lines(), 2);
        out.push_tail("[truncated]");
        let text = out.finish();
        assert_eq!(text, "0123456789\nabcdefghij\n[truncated]");
        assert!(text.len() <= 40);
    }
}
