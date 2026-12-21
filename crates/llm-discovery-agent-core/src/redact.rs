//! The shared redactor (TRD 4.21, D104): literal secrets plus built-in key patterns, written as hand-made
//! prefix scanners (no regex dependency).

use std::borrow::Cow;
use std::fmt;

use crate::error::ConfigError;

/// What a scrubbed span becomes.
pub(crate) const MASK: &str = "[redacted]";
/// The most a stream holds back for a built-in pattern, in bytes; past it the held text is masked (H3).
pub(crate) const HOLD_CAP: usize = 4096;
/// The shortest partial literal that a failed stream drops instead of showing, in bytes.
const MIN_TAIL_BYTES: usize = 4;
/// The shortest literal secret, in bytes (D104).
const MIN_SECRET_BYTES: usize = 8;
/// The fewest key characters after `sk-`.
const SK_MIN_KEY_CHARS: usize = 20;
/// Key names scrubbed in `name=value` pairs.
const KEY_NAMES: [&str; 6] = ["token", "password", "passwd", "secret", "api_key", "apikey"];

/// Literals (8 bytes or more) plus built-in key patterns; shared by the agent and the file store (D104).
///
/// `Debug` shows only counts, never a secret.
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::Redactor;
///
/// let redactor = Redactor::new().with_secret("hunter2-hunter2")?;
/// assert_eq!(redactor.scrub("pw=hunter2-hunter2 ok"), "pw=[redacted] ok");
/// assert_eq!(redactor.scrub("Authorization: Bearer abc.def"), "Authorization: [redacted]");
/// # Ok::<(), llm_discovery_agent_core::ConfigError>(())
/// ```
#[derive(Clone)]
pub struct Redactor {
    literals: Vec<String>,
    patterns: bool,
}

impl Redactor {
    /// A redactor with the built-in patterns and no literals.
    #[must_use]
    pub fn new() -> Self {
        Self {
            literals: Vec::new(),
            patterns: true,
        }
    }

    /// A redactor with no built-in patterns.
    #[must_use]
    pub fn without_patterns() -> Self {
        Self {
            literals: Vec::new(),
            patterns: false,
        }
    }

    /// Registers a literal secret. Fewer than 8 bytes is a [`ConfigError`] that never contains the secret.
    ///
    /// The JSON-escaped form of a secret that contains `"`, `\` or a control character is scrubbed too.
    pub fn with_secret(mut self, secret: impl Into<String>) -> Result<Self, ConfigError> {
        let secret = secret.into();
        if secret.len() < MIN_SECRET_BYTES {
            return Err(ConfigError::new(
                "redact",
                format!(
                    "a secret must be at least {MIN_SECRET_BYTES} bytes (this one is {} bytes); use a longer value or leave it out",
                    secret.len()
                ),
            ));
        }
        let mut forms: Vec<String> = Vec::new();
        if let Ok(json) = serde_json::to_string(&secret) {
            forms.push(json.trim_matches('"').to_owned());
        }
        // other JSON writers escape `/` and every non-ASCII character, in either hex case
        for upper in [false, true] {
            forms.push(json_escape(&secret, upper));
        }
        self.literals.push(secret);
        for form in forms {
            if !self.literals.contains(&form) {
                self.literals.push(form);
            }
        }
        Ok(self)
    }

    /// Replaces every registered literal and, unless turned off, every built-in pattern with `[redacted]`.
    #[must_use]
    pub fn scrub<'a>(&self, text: &'a str) -> Cow<'a, str> {
        let mut current = Cow::Borrowed(text);
        for literal in &self.literals {
            if current.contains(literal.as_str()) {
                current = Cow::Owned(current.replace(literal.as_str(), MASK));
            }
        }
        if self.patterns {
            for matcher in [match_bearer, match_sk_key, match_key_value] {
                if let Cow::Owned(scrubbed) = scan(&current, matcher) {
                    current = Cow::Owned(scrubbed);
                }
            }
        }
        current
    }

    /// For streamed text: the byte index in `pending` before which no later text can change what
    /// [`Redactor::scrub`] makes of it. Text from the index on must wait for more input (or the end).
    ///
    /// Held back: the longest suffix that is a prefix of a registered literal, and, with the built-in
    /// patterns on, only text that can still become a match: an unfinished `Bearer` token, an `sk-` key that
    /// has not ended, a word that may turn into `name=` and a `name=value` whose value has not ended. Anything
    /// else (base64, hex, URLs, CJK text) is released at once. The caller caps the held length at [`HOLD_CAP`].
    pub(crate) fn hold_from(&self, pending: &str) -> usize {
        let mut hold = pending.len();
        for literal in &self.literals {
            let ends: Vec<usize> = literal
                .char_indices()
                .map(|(at, _)| at)
                .filter(|at| *at > 0)
                .collect();
            for end in ends.into_iter().rev() {
                if pending.ends_with(&literal[..end]) {
                    hold = hold.min(pending.len() - end);
                    break;
                }
            }
        }
        if self.patterns {
            hold = hold.min(pattern_hold(pending));
        }
        // The hold point must not fall inside a literal: move it back to the start of any occurrence it
        // cuts, until no occurrence is cut (a literal may contain a break character).
        loop {
            let moved = self
                .literals
                .iter()
                .flat_map(|literal| {
                    pending
                        .match_indices(literal.as_str())
                        .filter(|(at, _)| *at < hold && at + literal.len() > hold)
                        .map(|(at, _)| at)
                })
                .min();
            match moved {
                Some(at) => hold = at,
                None => break,
            }
        }
        hold
    }

    /// The length in bytes of the longest registered literal; 0 when there is none.
    pub(crate) fn longest_literal(&self) -> usize {
        self.literals.iter().map(String::len).max().unwrap_or(0)
    }

    /// Where a stream that is skipping the rest of an over-long word resumes (2.2-R1). `combined` is the
    /// literal-only `context` (the last bytes of the text that was masked) followed by new text. The skip ends at
    /// the first break in the new text, unless a registered literal that started before that break runs past it:
    /// then it ends at the next break after the literal. `None` means still skipping: no break yet, or a literal
    /// that began before the break may still be completing at the end of `combined`.
    pub(crate) fn skip_end(&self, combined: &str, context: usize) -> Option<usize> {
        let mut from = context;
        loop {
            let brk = from + combined.get(from..)?.find(is_break)?;
            let mut moved: Option<usize> = None;
            for literal in &self.literals {
                for (start, _) in combined.match_indices(literal.as_str()) {
                    let end = start + literal.len();
                    if start < brk && end > brk {
                        moved = moved.max(Some(end));
                    }
                }
                let partial = combined
                    .char_indices()
                    .map(|(at, _)| at)
                    .filter(|at| *at < brk)
                    .any(|at| {
                        let rest = &combined[at..];
                        rest.len() < literal.len() && literal.starts_with(rest)
                    });
                if partial {
                    return None;
                }
            }
            match moved {
                Some(end) => from = end,
                None => return Some(brk),
            }
        }
    }

    /// Drops the start of a registered secret from the end of a text that was cut at a cap (it ends in `…`): the
    /// cap runs before or after the scrub, so the cut half no longer matches the secret (D55, D85).
    pub(crate) fn trim_cut_secret(&self, text: &mut String) {
        if let Some(body) = text.strip_suffix('…') {
            let tail = self.literal_tail(body);
            if tail > 0 {
                let kept = body.len() - tail;
                *text = format!("{}…", &body[..kept]);
            }
        }
    }

    /// The length of the longest suffix of `pending` that is a prefix of a registered literal and has 4 bytes
    /// or more; 0 when there is none. A stream that dies drops such a tail instead of showing a partial secret.
    pub(crate) fn literal_tail(&self, pending: &str) -> usize {
        self.literals
            .iter()
            .filter_map(|literal| {
                literal
                    .char_indices()
                    .map(|(at, _)| at)
                    .filter(|at| *at >= MIN_TAIL_BYTES)
                    .rev()
                    .find(|end| pending.ends_with(&literal[..*end]))
            })
            .max()
            .unwrap_or(0)
    }

    /// A redactor that scrubs everything `self` and `other` scrub: both sets of literals, and the built-in
    /// patterns when either has them. A sub-agent's turn uses it with its parent's redactor.
    #[must_use]
    pub(crate) fn merged(&self, other: &Redactor) -> Redactor {
        let mut literals = self.literals.clone();
        for literal in &other.literals {
            if !literals.contains(literal) {
                literals.push(literal.clone());
            }
        }
        Redactor {
            literals,
            patterns: self.patterns || other.patterns,
        }
    }

    /// Whether the redactor changes nothing: no literals and no patterns.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.literals.is_empty() && !self.patterns
    }
}

impl Default for Redactor {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for Redactor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Redactor")
            .field("literals", &self.literals.len())
            .field("patterns", &self.patterns)
            .finish()
    }
}

/// The form of `text` inside a JSON string written with `\/` and `\uXXXX` escapes (a non-BMP character as a
/// surrogate pair), with the hex digits in the given case.
fn json_escape(text: &str, upper: bool) -> String {
    use std::fmt::Write as _;

    let mut out = String::with_capacity(text.len());
    let mut units = [0_u16; 2];
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '/' => out.push_str("\\/"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_ascii() && !c.is_ascii_control() => out.push(c),
            c => {
                for unit in c.encode_utf16(&mut units) {
                    let _ = if upper {
                        write!(out, "\\u{unit:04X}")
                    } else {
                        write!(out, "\\u{unit:04x}")
                    };
                }
            }
        }
    }
    out
}

/// Whether `c` ends a value of the key scanner and a word of a stream.
pub(crate) fn is_break(c: char) -> bool {
    c.is_whitespace() || matches!(c, '&' | '"' | '\'' | ',' | ';')
}

fn is_token_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '~' | '+' | '/' | '=' | '-')
}

fn ends_with_ignore_case(text: &str, suffix: &str) -> bool {
    text.len() >= suffix.len()
        && text.as_bytes()[text.len() - suffix.len()..].eq_ignore_ascii_case(suffix.as_bytes())
}

/// The start of the earliest text in `text` that a later delta could still turn into a built-in match, or
/// `text.len()` when there is none.
fn pattern_hold(text: &str) -> usize {
    [bearer_hold(text), sk_hold(text), key_value_hold(text)]
        .into_iter()
        .flatten()
        .min()
        .unwrap_or(text.len())
}

/// A `Bearer` that may still gain its blanks or token: the word, a prefix of it at the end, blanks at the end,
/// or a token that reaches the end. The word needs a non-word character (or the start) before it.
fn bearer_hold(text: &str) -> Option<usize> {
    const WORD: &str = "bearer";
    let mut prev_word = false;
    for (i, c) in text.char_indices() {
        let word = is_word(c);
        if !prev_word && matches!(c, 'b' | 'B') {
            let rest = &text[i..];
            if rest.len() < WORD.len() {
                if WORD.as_bytes()[..rest.len()].eq_ignore_ascii_case(rest.as_bytes()) {
                    return Some(i);
                }
            } else if starts_with_ignore_case(rest, WORD) {
                let after = &rest[WORD.len()..];
                let token = after.trim_start_matches([' ', '\t']);
                let blanks = after.len() - token.len();
                if after.is_empty() || (blanks > 0 && token.is_empty()) {
                    return Some(i);
                }
                if blanks > 0 && token.chars().all(is_token_char) {
                    return Some(i);
                }
            }
        }
        prev_word = word;
    }
    None
}

/// An `sk-` that is at the end, or whose key characters reach the end (the key may still grow).
fn sk_hold(text: &str) -> Option<usize> {
    let mut from = 0;
    while let Some(at) = text[from..].find("sk-") {
        let i = from + at;
        if !prev_char(text, i).is_some_and(|c| c.is_ascii_alphanumeric()) {
            let key = &text[i + 3..];
            if key
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
            {
                return Some(i);
            }
        }
        from = i + 1;
    }
    for len in [2, 1] {
        if text.len() >= len && text.is_char_boundary(text.len() - len) {
            let i = text.len() - len;
            if "sk-".starts_with(&text[i..])
                && !prev_char(text, i).is_some_and(|c| c.is_ascii_alphanumeric())
            {
                return Some(i);
            }
        }
    }
    None
}

/// A run of word characters that reaches the end (it may still become `<word>token=`), or one that ends in a
/// key name, is followed by `=` and whose value has not met a break yet.
fn key_value_hold(text: &str) -> Option<usize> {
    let mut i = 0;
    let mut prev_word = false;
    while let Some(c) = text[i..].chars().next() {
        if is_word(c) && !prev_word {
            let rest = &text[i..];
            let end = i + rest.find(|c: char| !is_word(c)).unwrap_or(rest.len());
            if end == text.len() {
                return Some(i);
            }
            if text[end..].starts_with('=')
                && KEY_NAMES
                    .iter()
                    .any(|name| ends_with_ignore_case(&text[i..end], name))
                && !text[end + 1..].contains(is_break)
            {
                return Some(i);
            }
            i = end;
            prev_word = true;
            continue;
        }
        prev_word = is_word(c);
        i += c.len_utf8();
    }
    None
}

/// Replaces each span the matcher finds. `matcher(text, i)` returns the end of a match that starts at `i`.
fn scan(text: &str, matcher: fn(&str, usize) -> Option<usize>) -> Cow<'_, str> {
    let mut out: Option<String> = None;
    let mut copied = 0;
    let mut i = 0;
    while i < text.len() {
        if let Some(end) = matcher(text, i).filter(|end| *end > i) {
            let buffer = out.get_or_insert_with(|| String::with_capacity(text.len()));
            buffer.push_str(&text[copied..i]);
            buffer.push_str(MASK);
            copied = end;
            i = end;
        } else {
            i += text[i..].chars().next().map_or(1, char::len_utf8);
        }
    }
    match out {
        Some(mut buffer) => {
            buffer.push_str(&text[copied..]);
            Cow::Owned(buffer)
        }
        None => Cow::Borrowed(text),
    }
}

fn prev_char(text: &str, i: usize) -> Option<char> {
    text[..i].chars().next_back()
}

fn is_word(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

fn starts_with_ignore_case(text: &str, prefix: &str) -> bool {
    text.get(..prefix.len())
        .is_some_and(|head| head.eq_ignore_ascii_case(prefix))
}

/// `Bearer <token>`: the word, blanks, then one or more token characters.
fn match_bearer(text: &str, i: usize) -> Option<usize> {
    if prev_char(text, i).is_some_and(is_word) || !starts_with_ignore_case(&text[i..], "bearer") {
        return None;
    }
    let after = &text[i + "bearer".len()..];
    let blanks = after.len() - after.trim_start_matches([' ', '\t']).len();
    if blanks == 0 {
        return None;
    }
    let token = &after[blanks..];
    let len = token
        .find(|c: char| {
            !(c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '~' | '+' | '/' | '=' | '-'))
        })
        .unwrap_or(token.len());
    (len > 0).then_some(i + "bearer".len() + blanks + len)
}

/// `sk-` and 20 or more key characters, not preceded by an alphanumeric character.
fn match_sk_key(text: &str, i: usize) -> Option<usize> {
    if prev_char(text, i).is_some_and(|c| c.is_ascii_alphanumeric())
        || !text[i..].starts_with("sk-")
    {
        return None;
    }
    let key = &text[i + 3..];
    let len = key
        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '-'))
        .unwrap_or(key.len());
    (len >= SK_MIN_KEY_CHARS).then_some(i + 3 + len)
}

/// `<word>token=value` and the other key names, with the key name consumed.
fn match_key_value(text: &str, i: usize) -> Option<usize> {
    if prev_char(text, i).is_some_and(is_word) {
        return None;
    }
    let rest = &text[i..];
    let word_len = rest.find(|c: char| !is_word(c)).unwrap_or(rest.len());
    if word_len == 0 || !rest[word_len..].starts_with('=') {
        return None;
    }
    let word = rest[..word_len].to_ascii_lowercase();
    if !KEY_NAMES.iter().any(|name| word.ends_with(name)) {
        return None;
    }
    let value = &rest[word_len + 1..];
    let value_len = value
        .find(|c: char| c.is_whitespace() || matches!(c, '&' | '"' | '\'' | ',' | ';'))
        .unwrap_or(value.len());
    (value_len > 0).then_some(i + word_len + 1 + value_len)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn literal_of_eight_bytes_is_scrubbed() {
        let r = Redactor::without_patterns()
            .with_secret("12345678")
            .unwrap();
        assert_eq!(
            r.scrub("a 12345678 b 12345678"),
            "a [redacted] b [redacted]"
        );
        assert!(matches!(r.scrub("nothing here"), Cow::Borrowed(_)));
    }

    #[test]
    fn seven_byte_literal_is_a_config_error_without_the_value() {
        let error = Redactor::new().with_secret("abcdefg").unwrap_err();
        assert_eq!(error.option, "redact");
        let shown = format!("{error} {error:?}");
        assert!(!shown.contains("abcdefg"));
        assert!(shown.contains('7') && shown.contains('8'));
    }

    #[test]
    fn bearer_token_is_scrubbed_with_the_key_name() {
        let r = Redactor::new();
        assert_eq!(
            r.scrub("Authorization: Bearer abc.DEF-1_2/3+4=="),
            "Authorization: [redacted]"
        );
        assert_eq!(r.scrub("bearer\ttok"), "[redacted]");
        assert_eq!(r.scrub("Bearer"), "Bearer");
        assert_eq!(r.scrub("Bearer "), "Bearer ");
        assert_eq!(r.scrub("xBearer abc"), "xBearer abc");
    }

    #[test]
    fn sk_keys_need_twenty_chars_and_a_clean_prefix() {
        let r = Redactor::new();
        let key = format!("sk-{}", "a1B2".repeat(5));
        assert_eq!(r.scrub(&format!("key {key} end")), "key [redacted] end");
        assert_eq!(r.scrub("sk-short"), "sk-short");
        assert_eq!(r.scrub(&format!("x{key}")), format!("x{key}"));
        let exactly = format!("sk-{}", "a".repeat(20));
        assert_eq!(r.scrub(&exactly), "[redacted]");
        let nineteen = format!("sk-{}", "a".repeat(19));
        assert_eq!(r.scrub(&nineteen), nineteen);
    }

    #[test]
    fn key_value_pairs_are_scrubbed_with_the_name() {
        let r = Redactor::new();
        for name in [
            "token",
            "password",
            "passwd",
            "secret",
            "api_key",
            "apikey",
            "access_token",
            "DB_PASSWORD",
        ] {
            assert_eq!(
                r.scrub(&format!("a {name}=s3cr3t&b=1")),
                "a [redacted]&b=1",
                "{name}"
            );
        }
        assert_eq!(r.scrub("token="), "token=");
        assert_eq!(r.scrub("mytokens=abc"), "mytokens=abc");
        assert_eq!(r.scrub("password: x"), "password: x");
        assert_eq!(r.scrub("a.token=zz"), "a.[redacted]");
        assert_eq!(r.scrub(r#"{"x":"password=abc"}"#), r#"{"x":"[redacted]"}"#);
    }

    #[test]
    fn without_patterns_turns_the_scanners_off() {
        let r = Redactor::without_patterns();
        assert_eq!(r.scrub("Bearer abc password=x"), "Bearer abc password=x");
        assert!(r.is_empty());
        assert!(!Redactor::new().is_empty());
    }

    #[test]
    fn slash_and_non_ascii_secrets_are_scrubbed_in_their_json_escaped_forms() {
        let secret = "caf\u{e9}/token-\u{1f600}-end";
        let r = Redactor::without_patterns().with_secret(secret).unwrap();
        let bs = '\\';
        for escaped in [
            format!("caf{bs}u00e9{bs}/token-{bs}ud83d{bs}ude00-end"),
            format!("caf{bs}u00E9{bs}/token-{bs}uD83D{bs}uDE00-end"),
        ] {
            assert_eq!(r.scrub(&format!("x {escaped} y")), "x [redacted] y");
        }
        assert_eq!(r.scrub(&format!("x {secret} y")), "x [redacted] y");
        assert_eq!(r.scrub("plain"), "plain");
    }

    #[test]
    fn bearer_and_key_prefixes_are_held_whatever_precedes_them() {
        let r = Redactor::new();
        for text in [
            "a:Bearer ",
            "(Bearer",
            "k=Bearer\t",
            "x-bear",
            "[B",
            "a sk",
            "a sk-abc",
        ] {
            assert!(r.hold_from(text) < text.len(), "{text:?}");
        }
        for text in ["plain words ", "xBearer ", "http://a.b/c ", "Bearer \nz "] {
            assert_eq!(r.hold_from(text), text.len(), "{text:?}");
        }
    }

    #[test]
    fn a_secret_with_a_quote_is_scrubbed_raw_and_escaped() {
        let secret = "pa\"ss\\word-123";
        let r = Redactor::without_patterns().with_secret(secret).unwrap();
        assert_eq!(r.scrub(&format!("raw {secret} end")), "raw [redacted] end");
        let escaped = serde_json::to_string(secret).unwrap();
        let in_json = format!("{{\"k\":{escaped}}}");
        assert_eq!(r.scrub(&in_json), "{\"k\":\"[redacted]\"}");
    }

    #[test]
    fn debug_shows_counts_only() {
        let r = Redactor::new().with_secret("super-secret-value").unwrap();
        let shown = format!("{r:?}");
        assert!(!shown.contains("super-secret-value"));
        assert!(shown.contains("literals"));
    }

    #[test]
    fn non_ascii_text_is_preserved() {
        let r = Redactor::new();
        assert_eq!(
            r.scrub("h\u{e9}llo \u{4e16}\u{754c} token=abc \u{1f600}"),
            "h\u{e9}llo \u{4e16}\u{754c} [redacted] \u{1f600}"
        );
    }
}
