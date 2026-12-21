//! The glob shared by `find_files` and `search_text` (TRD 4.7, D196, D229, D256, D263).
//!
//! Syntax: `*` within one component, `**` as a whole component for any number of components, `?`, and the
//! one-char classes `[abc]`, `[a-z0-9]`, `[!abc]`. Nothing else: no braces and no escape. Matching is
//! linear in the length of the path, with no backtracking: a bit-parallel NFA (Shift-And with a self-loop for
//! `*`) runs over each component, and a second one runs over the pattern's components with a self-loop for `**`.
//!
//! A glob without `/` matches the name at any depth (it is compiled as `**/<glob>`); a glob with `/` matches the
//! whole path relative to the tool's `path`. A glob is matched against paths that the walker made, never against
//! input, so it cannot widen the walk (G04).

use std::borrow::Cow;

use crate::fs_sandbox::{fold_name, has_hidden_char, names_fold};

/// The longest glob, in bytes.
const MAX_GLOB_BYTES: usize = 256;
/// The most `/` separated parts.
const MAX_SEGMENTS: usize = 32;
/// The most tokens in one part: the state is a `u64` with one bit for the start and one for each token.
const MAX_TOKENS: usize = 63;
/// The longest class, brackets included.
const MAX_CLASS_BYTES: usize = 32;
/// The most ranges (and single chars) in one class.
const MAX_RANGES: usize = 16;

/// Why a glob is refused. Each class has one fixed text that never echoes the glob (UX-M2, D263).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum GlobError {
    /// `{` or `}`.
    Braces,
    /// `\`.
    Backslash,
    /// `..`, a leading `/`, or a drive.
    NotRelative,
    /// Over 256 bytes, over 32 parts, or over 63 tokens in one part.
    TooLong,
    /// An unclosed `[`, a class over 32 bytes or 16 ranges, or a reversed range.
    BadClass,
    /// A control or format character, an empty or `.` part, or anything else.
    Unsupported,
}

impl GlobError {
    /// The classes, in the order the checks report them.
    pub(super) const ALL: [GlobError; 6] = [
        GlobError::Braces,
        GlobError::Backslash,
        GlobError::NotRelative,
        GlobError::TooLong,
        GlobError::BadClass,
        GlobError::Unsupported,
    ];

    /// The fixed, model-safe text of the class.
    pub(super) fn text(self) -> &'static str {
        match self {
            GlobError::Braces => {
                "the glob is not valid: braces such as {a,b} are not supported; call the tool once per alternative, for example \"*.rs\" then \"*.toml\""
            }
            GlobError::Backslash => {
                "the glob is not valid: \"\\\" is not supported; use \"/\" between folders, and [*] or [?] for a literal * or ?"
            }
            GlobError::NotRelative => {
                "the glob is not valid: it must be relative to path, without \"..\" or a leading \"/\"; put the folder in path instead"
            }
            GlobError::TooLong => {
                "the glob is not valid: it is too long or has too many parts; use a shorter glob or a narrower path"
            }
            GlobError::BadClass => {
                "the glob is not valid: a [...] class is not closed or is malformed; use [*] for a literal *"
            }
            GlobError::Unsupported => {
                "the glob is not valid: use *, **, ? and [abc] with \"/\" between folders"
            }
        }
    }

    /// The name of the class, for the snapshot of the fixed texts.
    pub(super) fn name(self) -> &'static str {
        match self {
            GlobError::Braces => "braces",
            GlobError::Backslash => "backslash",
            GlobError::NotRelative => "not_relative",
            GlobError::TooLong => "too_long",
            GlobError::BadClass => "bad_class",
            GlobError::Unsupported => "unsupported",
        }
    }
}

impl std::fmt::Display for GlobError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.text())
    }
}

/// One matching unit of a part.
#[derive(Debug, Clone)]
enum Token {
    Lit(char),
    Any,
    Star,
    Class {
        negated: bool,
        ranges: Vec<(char, char)>,
    },
}

impl Token {
    /// Whether the token accepts `c`. A star accepts through its own self-loop, so it says no here.
    fn accepts(&self, c: char) -> bool {
        match self {
            Token::Lit(lit) => *lit == c,
            Token::Any => true,
            Token::Star => false,
            Token::Class { negated, ranges } => {
                ranges.iter().any(|(lo, hi)| (*lo..=*hi).contains(&c)) != *negated
            }
        }
    }
}

/// A part with tokens, compiled to masks.
#[derive(Debug, Clone)]
struct Tokens {
    tokens: Vec<Token>,
    /// For each ASCII char, the tokens that accept it (bit `i` for token `i`).
    ascii: Box<[u64; 128]>,
    /// The bits of the star tokens.
    star: u64,
    /// The bit of the accepting state: one past the last token.
    accept: u64,
}

impl Tokens {
    fn new(tokens: Vec<Token>) -> Self {
        let mut ascii = Box::new([0u64; 128]);
        let mut star = 0u64;
        for (i, token) in tokens.iter().enumerate() {
            if matches!(token, Token::Star) {
                star |= 1 << i;
            }
            for (code, slot) in ascii.iter_mut().enumerate() {
                let accepted = u8::try_from(code)
                    .map(char::from)
                    .is_ok_and(|c| token.accepts(c));
                if accepted {
                    *slot |= 1 << i;
                }
            }
        }
        let accept = 1u64 << tokens.len();
        Self {
            tokens,
            ascii,
            star,
            accept,
        }
    }

    /// The tokens that accept a char that is not ASCII.
    fn wide_mask(&self, c: char) -> u64 {
        self.tokens
            .iter()
            .enumerate()
            .filter(|(_, token)| token.accepts(c))
            .fold(0, |mask, (i, _)| mask | (1 << i))
    }

    /// Whether the whole component `name` matches. O(chars) for ASCII; a char that is not ASCII costs one scan
    /// of at most 63 tokens.
    fn matches(&self, name: &str) -> bool {
        let close = |state: u64| state | ((state & self.star) << 1);
        let mut state = close(1);
        for c in name.chars() {
            let mask = match usize::try_from(u32::from(c)) {
                Ok(code) if code < 128 => self.ascii[code],
                _ => self.wide_mask(c),
            };
            state = close(((state & mask) << 1) | (state & self.star));
            if state == 0 {
                return false;
            }
        }
        state & self.accept != 0
    }

    /// The text of the part when it is all literal chars.
    fn literal(&self) -> Option<String> {
        self.tokens
            .iter()
            .map(|token| match token {
                Token::Lit(c) => Some(*c),
                _ => None,
            })
            .collect()
    }
}

/// One `/` separated part of the glob.
#[derive(Debug, Clone)]
enum Segment {
    /// `**`: any number of components, none included.
    Globstar,
    Tokens(Tokens),
}

/// A parsed glob.
#[derive(Debug, Clone)]
pub(super) struct Glob {
    segments: Vec<Segment>,
    /// Whether paths and the glob are folded before they are compared.
    fold: bool,
    /// The leading parts that are plain text (folded when `fold`), for pruning the walk (F53).
    prefix: Vec<String>,
}

impl Glob {
    /// Parses `text` with the fold of this platform: folded on macOS and Windows, exact on Linux.
    pub(super) fn parse(text: &str) -> Result<Glob, GlobError> {
        Self::parse_with(text, names_fold())
    }

    /// Parses `text`, folding case when `fold` is set.
    pub(super) fn parse_with(text: &str, fold: bool) -> Result<Glob, GlobError> {
        // The checks run in the order of the table of §4.7, and the first that applies is the one reported.
        if text.contains(['{', '}']) {
            return Err(GlobError::Braces);
        }
        if text.contains('\\') {
            return Err(GlobError::Backslash);
        }
        let parts: Vec<&str> = text.split('/').collect();
        if text.starts_with('/')
            || parts.contains(&"..")
            || parts.first().is_some_and(|p| is_drive(p))
        {
            return Err(GlobError::NotRelative);
        }
        if text.len() > MAX_GLOB_BYTES || parts.len() > MAX_SEGMENTS {
            return Err(GlobError::TooLong);
        }
        let mut segments = Vec::with_capacity(parts.len() + 1);
        // A glob without `/` is a name rule: it matches at any depth.
        if parts.len() == 1 {
            segments.push(Segment::Globstar);
        }
        for part in &parts {
            segments.push(parse_part(part, fold)?);
        }
        if text.is_empty()
            || has_hidden_char(text)
            || parts.iter().any(|part| part.is_empty() || *part == ".")
        {
            return Err(GlobError::Unsupported);
        }
        let named = parts.len() == 1;
        let prefix = segments
            .iter()
            .skip(usize::from(named))
            .map_while(|segment| match segment {
                Segment::Tokens(tokens) => tokens.literal(),
                Segment::Globstar => None,
            })
            .collect();
        Ok(Glob {
            segments,
            fold,
            prefix: if named { Vec::new() } else { prefix },
        })
    }

    /// Whether the path `rel`, relative to the tool's `path` with `/` separators, matches.
    pub(super) fn is_match(&self, rel: &str) -> bool {
        let rel: Cow<'_, str> = if self.fold {
            Cow::Owned(fold_name(rel))
        } else {
            Cow::Borrowed(rel)
        };
        let count = self.segments.len();
        let mut state = self.close(1);
        for component in rel.split('/') {
            let mut next = 0u64;
            for (j, segment) in self.segments.iter().enumerate() {
                if state >> j & 1 == 0 {
                    continue;
                }
                match segment {
                    Segment::Globstar => next |= 1 << j,
                    Segment::Tokens(tokens) => {
                        if tokens.matches(component) {
                            next |= 1 << (j + 1);
                        }
                    }
                }
            }
            state = self.close(next);
            if state == 0 {
                return false;
            }
        }
        state >> count & 1 == 1
    }

    /// Adds the states reached by letting a `**` match no component.
    fn close(&self, mut state: u64) -> u64 {
        for (j, segment) in self.segments.iter().enumerate() {
            if matches!(segment, Segment::Globstar) && state >> j & 1 == 1 {
                state |= 1 << (j + 1);
            }
        }
        state
    }

    /// The leading parts that are plain text: `vendor` for `vendor/**/x` (F53). Empty for a glob without `/`.
    pub(super) fn literal_prefix(&self) -> &[String] {
        &self.prefix
    }

    /// Whether a folder at `dir_rel` (relative to the tool's `path`) can hold a match. `false` only when a leading
    /// plain part says it cannot, so pruning never changes the result.
    pub(super) fn may_match_under(&self, dir_rel: &str) -> bool {
        if self.prefix.is_empty() {
            return true;
        }
        let dir: Cow<'_, str> = if self.fold {
            Cow::Owned(fold_name(dir_rel))
        } else {
            Cow::Borrowed(dir_rel)
        };
        dir.split('/')
            .zip(&self.prefix)
            .all(|(component, want)| component == want.as_str())
    }
}

/// Whether `part` starts with a drive: one ASCII letter and a colon.
fn is_drive(part: &str) -> bool {
    let mut chars = part.chars();
    matches!((chars.next(), chars.next()), (Some(letter), Some(':')) if letter.is_ascii_alphabetic())
}

/// Parses one part.
fn parse_part(part: &str, fold: bool) -> Result<Segment, GlobError> {
    if part == "**" {
        return Ok(Segment::Globstar);
    }
    let mut tokens: Vec<Token> = Vec::new();
    let mut rest = part;
    while let Some(c) = rest.chars().next() {
        match c {
            '*' => {
                // `**` inside a part is one star.
                if !matches!(tokens.last(), Some(Token::Star)) {
                    tokens.push(Token::Star);
                }
                rest = &rest[1..];
            }
            '?' => {
                tokens.push(Token::Any);
                rest = &rest[1..];
            }
            '[' => {
                let (class, used) = parse_class(&rest[1..])?;
                tokens.push(class);
                rest = &rest[1 + used..];
            }
            other => {
                tokens.push(Token::Lit(other));
                rest = &rest[other.len_utf8()..];
            }
        }
        if tokens.len() > MAX_TOKENS {
            return Err(GlobError::TooLong);
        }
    }
    if fold {
        tokens = fold_tokens(tokens);
        if tokens.len() > MAX_TOKENS {
            return Err(GlobError::TooLong);
        }
    }
    Ok(Segment::Tokens(Tokens::new(tokens)))
}

/// The class that starts right after a `[`, and the bytes it used after that `[`, the closing `]` included.
fn parse_class(after_bracket: &str) -> Result<(Token, usize), GlobError> {
    let negated = after_bracket.starts_with('!');
    let skipped = usize::from(negated);
    let body: Vec<(usize, char)> = after_bracket[skipped..].char_indices().collect();
    let mut ranges: Vec<(char, char)> = Vec::new();
    let mut at = 0;
    loop {
        let Some(&(offset, c)) = body.get(at) else {
            return Err(GlobError::BadClass);
        };
        // A `]` right after `[` or `[!` is a member.
        if c == ']' && at > 0 {
            let used = skipped + offset + 1;
            // The bracket before the class counts toward its size.
            if used + 1 > MAX_CLASS_BYTES {
                return Err(GlobError::BadClass);
            }
            return Ok((Token::Class { negated, ranges }, used));
        }
        let is_range = body.get(at + 1).is_some_and(|(_, dash)| *dash == '-')
            && body.get(at + 2).is_some_and(|(_, end)| *end != ']');
        if is_range {
            let end = body[at + 2].1;
            if end < c {
                return Err(GlobError::BadClass);
            }
            ranges.push((c, end));
            at += 3;
        } else {
            ranges.push((c, c));
            at += 1;
        }
        if ranges.len() > MAX_RANGES || offset + 1 > MAX_CLASS_BYTES {
            return Err(GlobError::BadClass);
        }
    }
}

/// The tokens with their chars folded: a literal that folds to several chars becomes several literals, and a
/// range end that folds to one char is that char (a class range folds both ends).
fn fold_tokens(tokens: Vec<Token>) -> Vec<Token> {
    let one = |c: char| {
        let folded = fold_name(&c.to_string());
        let mut chars = folded.chars();
        match (chars.next(), chars.next()) {
            (Some(only), None) => only,
            _ => c,
        }
    };
    // A run of literals is folded as one string, the way a path is (`is_match`), so a decomposed `e` + accent in
    // the glob composes and meets the composed name.
    let mut out = Vec::with_capacity(tokens.len());
    let mut run = String::new();
    let flush = |run: &mut String, out: &mut Vec<Token>| {
        if !run.is_empty() {
            out.extend(fold_name(run).chars().map(Token::Lit));
            run.clear();
        }
    };
    for token in tokens {
        match token {
            Token::Lit(c) => run.push(c),
            Token::Class { negated, ranges } => {
                flush(&mut run, &mut out);
                out.push(Token::Class {
                    negated,
                    ranges: ranges
                        .into_iter()
                        .map(|(lo, hi)| {
                            let (lo, hi) = (one(lo), one(hi));
                            (lo.min(hi), lo.max(hi))
                        })
                        .collect(),
                });
            }
            other => {
                flush(&mut run, &mut out);
                out.push(other);
            }
        }
    }
    flush(&mut run, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::*;

    mod rows {
        use super::*;

        fn glob(text: &str) -> Glob {
            Glob::parse_with(text, false).unwrap_or_else(|e| panic!("{text}: {e:?}"))
        }

        fn refused(text: &str) -> GlobError {
            Glob::parse_with(text, false).expect_err(text)
        }

        #[test]
        fn g01_the_glob_table() {
            // (glob, path, matches)
            let table: &[(&str, &str, bool)] = &[
                ("*.rs", "main.rs", true),
                ("*.rs", "src/a/b.rs", true),
                ("*.rs", "src/a/b.rsx", false),
                ("*.rs", "rs", false),
                ("src/**/mod.rs", "src/mod.rs", true),
                ("src/**/mod.rs", "src/a/b/mod.rs", true),
                ("src/**/mod.rs", "lib/mod.rs", false),
                ("src/**/mod.rs", "src/a/mod.rsx", false),
                ("docs/*.md", "docs/a.md", true),
                ("docs/*.md", "docs/a/b.md", false),
                ("**", "a", true),
                ("**", "a/b/c", true),
                ("a?c", "abc", true),
                ("a?c", "ac", false),
                ("a?c", "x/abc", true),
                ("**/x/**", "x", true),
                ("**/x/**", "a/x/b/c", true),
                ("**/x/**", "a/y/b", false),
                ("[abc].txt", "b.txt", true),
                ("[abc].txt", "d.txt", false),
                ("file[0-9].log", "file7.log", true),
                ("file[0-9].log", "filex.log", false),
                ("[!.]*", "main.rs", true),
                ("[!.]*", ".env", false),
                ("[!.]*", "a/.env", false),
                ("[]x]", "]", true),
                ("[]x]", "x", true),
                ("[]x]", "y", false),
                ("[*]", "*", true),
                ("[*]", "a", false),
                ("[?]x", "?x", true),
                ("[[]x", "[x", true),
                ("a*b*c", "aXXbYYc", true),
                ("a*b*c", "aXXbYY", false),
                ("a**b", "axxb", true),
                ("[a-]x", "-x", true),
                ("é?", "éa", true),
                ("?", "é", true),
                ("[!a]", "é", true),
            ];
            for (pattern, path, want) in table {
                assert_eq!(glob(pattern).is_match(path), *want, "{pattern} vs {path}");
            }
        }

        #[test]
        fn g02_refused_globs_get_a_fixed_text() {
            // 16 two-byte chars: within the 16 ranges, but 34 bytes.
            let long_class = format!("[{}]", "é".repeat(16));
            assert!(long_class.len() > MAX_CLASS_BYTES);
            let many_ranges = format!("[{}]", "ab".repeat(9));
            let too_many_segments = vec!["a"; MAX_SEGMENTS + 1].join("/");
            let too_many_tokens = "a".repeat(MAX_TOKENS + 1);
            let cases: Vec<(String, GlobError)> = vec![
                ("../x".into(), GlobError::NotRelative),
                ("a/../x".into(), GlobError::NotRelative),
                ("**/../../x".into(), GlobError::NotRelative),
                ("/x".into(), GlobError::NotRelative),
                ("C:x".into(), GlobError::NotRelative),
                ("a\\b".into(), GlobError::Backslash),
                ("*.{rs,toml}".into(), GlobError::Braces),
                ("a".repeat(257), GlobError::TooLong),
                (too_many_segments, GlobError::TooLong),
                (too_many_tokens, GlobError::TooLong),
                ("[abc".into(), GlobError::BadClass),
                (long_class, GlobError::BadClass),
                (many_ranges, GlobError::BadClass),
                ("[a/b]".into(), GlobError::BadClass),
                ("[z-a]".into(), GlobError::BadClass),
                ("[]".into(), GlobError::BadClass),
                ("a\u{0}b".into(), GlobError::Unsupported),
                ("a\u{200b}b".into(), GlobError::Unsupported),
                ("a//b".into(), GlobError::Unsupported),
                ("./a".into(), GlobError::Unsupported),
                ("a/".into(), GlobError::Unsupported),
                (String::new(), GlobError::Unsupported),
            ];
            for (text, want) in cases {
                let got = refused(&text);
                assert_eq!(got, want, "{text:?}");
                // The text is fixed: it does not hold the glob.
                assert!(
                    !got.text().contains(text.as_str()) || text.len() < 3,
                    "{text:?}"
                );
            }
            // The edges that are still fine.
            assert!(Glob::parse_with(&"a".repeat(MAX_TOKENS), false).is_ok());
            assert!(Glob::parse_with(&vec!["a"; MAX_SEGMENTS].join("/"), false).is_ok());
            assert!(Glob::parse_with(&format!("[{}]", "é".repeat(15)), false).is_ok());
            assert!(Glob::parse_with(&format!("[{}]", "a".repeat(MAX_RANGES)), false).is_ok());
            // 255 bytes in 32 parts of 7 chars.
            assert!(Glob::parse_with(&vec!["abcdefg"; MAX_SEGMENTS].join("/"), false).is_ok());
        }

        #[test]
        fn g03_case_folds_where_the_sandbox_folds() {
            let exact = Glob::parse_with("*.RS", false).unwrap();
            let folded = Glob::parse_with("*.RS", true).unwrap();
            assert!(!exact.is_match("a.rs"));
            assert!(exact.is_match("a.RS"));
            assert!(folded.is_match("a.rs"));
            assert!(folded.is_match("A.Rs"));
            // A class range folds both ends.
            let class = Glob::parse_with("[A-C]x", true).unwrap();
            assert!(class.is_match("bx") && class.is_match("Bx") && !class.is_match("dx"));
            // Unicode: a literal that folds to several chars.
            let dotted = Glob::parse_with("\u{130}x", true).unwrap();
            assert!(dotted.is_match("\u{130}x"));
            // The platform default is the sandbox's own.
            assert_eq!(
                Glob::parse("*.RS").unwrap().is_match("a.rs"),
                cfg!(any(target_vendor = "apple", windows))
            );
        }

        #[test]
        fn g04_a_glob_never_widens_the_walk() {
            assert_eq!(refused("**/../../x"), GlobError::NotRelative);
            // And a match is only ever asked about the walker's own relative paths: `..` in a path matches
            // nothing that a literal glob does not already say.
            assert!(!glob("x").is_match("a/y"));
        }

        #[test]
        fn g05_matching_is_linear() {
            // 62 tokens of `*a` pairs plus a `b` that never comes: exponential for a backtracker.
            let pattern = format!("{}b", "*a".repeat(31));
            let glob = Glob::parse_with(&pattern, false).unwrap();
            let path = "a".repeat(4000);
            // A backtracker would not finish this; the timing is in `perf_g05_*`.
            assert!(!glob.is_match(&path));
            assert!(glob.is_match(&format!("{path}b")));
            // And 32 `**` parts over a deep path.
            let deep = Glob::parse_with(&format!("{}x", "**/".repeat(31)), false).unwrap();
            let long_path = vec!["d"; 2000].join("/");
            assert!(!deep.is_match(&long_path));
            assert!(deep.is_match(&format!("{long_path}/x")));
        }

        /// G05 (TRD 7.6): 20,000 rounds of a 63-token pattern over a 4,000-byte path in under a second.
        #[test]
        #[ignore = "perf: run in release, alone"]
        fn perf_g05_linear_time_over_20000_rounds() {
            let glob = Glob::parse_with(&format!("{}b", "*a".repeat(31)), false).unwrap();
            let path = "a".repeat(4000);
            let started = Instant::now();
            for _ in 0..20_000 {
                assert!(!glob.is_match(&path));
            }
            let took = started.elapsed();
            println!("perf_g05 20,000 rounds: {took:?}");
            assert!(took < Duration::from_secs(1), "{took:?}");
        }

        /// Time follows the path length and not the pattern: best of five, so a busy moment does not decide it.
        #[test]
        #[ignore = "perf: run in release, alone"]
        fn perf_g05b_time_follows_the_path_not_the_pattern() {
            let best = |pairs: usize, len: usize| {
                let glob = Glob::parse_with(&format!("{}b", "*a".repeat(pairs)), false).unwrap();
                let path = "a".repeat(len);
                (0..5)
                    .map(|_| {
                        let started = Instant::now();
                        for _ in 0..200 {
                            assert!(!glob.is_match(&path));
                        }
                        started.elapsed()
                    })
                    .min()
                    .unwrap_or_default()
            };
            let (short, long) = (best(31, 1000), best(31, 4000));
            println!("perf_g05b path 1000: {short:?}, path 4000: {long:?}");
            assert!(
                long < short.max(Duration::from_micros(50)) * 6,
                "{short:?} {long:?}"
            );
            let (few, many) = (best(4, 4000), best(31, 4000));
            println!("perf_g05b 4 pairs: {few:?}, 31 pairs: {many:?}");
            assert!(
                many < few.max(Duration::from_micros(50)) * 4,
                "{few:?} {many:?}"
            );
        }

        #[test]
        fn a_decomposed_literal_meets_the_composed_name_when_names_fold() {
            // `e` + combining acute in the glob, the one-char `é` in the path: the same NFC fold of both.
            let glob = Glob::parse_with("caf\u{65}\u{301}*", true).unwrap();
            assert!(glob.is_match("caf\u{e9}.txt"));
            assert!(glob.is_match("CAF\u{c9}.txt"));
            assert!(!glob.is_match("cafe.txt"));
            let exact = Glob::parse_with("caf\u{65}\u{301}*", false).unwrap();
            assert!(!exact.is_match("caf\u{e9}.txt"));
        }

        #[test]
        fn f82_glob_error_classes() {
            let long = "a".repeat(257);
            let cases = [
                ("*.{rs,toml}", GlobError::Braces),
                ("a\\*", GlobError::Backslash),
                ("../x", GlobError::NotRelative),
                ("/x", GlobError::NotRelative),
                ("C:x", GlobError::NotRelative),
                (long.as_str(), GlobError::TooLong),
                ("[abc", GlobError::BadClass),
                ("a\u{7}b", GlobError::Unsupported),
            ];
            let mut texts = Vec::new();
            for (text, class) in cases {
                let error = Glob::parse_with(text, false).unwrap_err();
                assert_eq!(error, class, "{text:?}");
                // One fixed text per class, and none echoes the glob.
                for piece in ["*.{rs,toml}", "a\\*", "C:x", "a\u{7}b"] {
                    assert!(!error.text().contains(piece), "{text:?}");
                }
                texts.push(error.text());
            }
            let mut unique = texts.clone();
            unique.sort_unstable();
            unique.dedup();
            assert_eq!(unique.len(), GlobError::ALL.len());
            assert_eq!(
                GlobError::ALL.map(|c| c.text()).len(),
                6,
                "six classes (D263)"
            );
        }

        #[test]
        fn g07_the_literal_prefix_prunes_without_changing_results() {
            let glob = Glob::parse_with("vendor/**/x", false).unwrap();
            assert_eq!(glob.literal_prefix(), ["vendor"]);
            assert!(glob.may_match_under("vendor"));
            assert!(glob.may_match_under("vendor/a/b"));
            assert!(!glob.may_match_under("node_modules"));
            assert!(!glob.may_match_under("src/vendor"));
            // No `/`: the name rule has no prefix, and nothing is pruned.
            let name = Glob::parse_with("*.rs", false).unwrap();
            assert!(name.literal_prefix().is_empty() && name.may_match_under("anything/at/all"));
            let mixed = Glob::parse_with("src/lib/*/x", false).unwrap();
            assert_eq!(mixed.literal_prefix(), ["src", "lib"]);
            assert!(mixed.may_match_under("src") && mixed.may_match_under("src/lib/deep"));
            assert!(!mixed.may_match_under("src/bin"));
        }
    }
}
