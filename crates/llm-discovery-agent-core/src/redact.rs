//! The shared redactor (TRD 4.21, D104): literal secrets plus built-in key patterns, written as hand-made
//! prefix scanners (no regex dependency).

use std::borrow::Cow;
use std::fmt;

use crate::error::ConfigError;

/// What a scrubbed span becomes.
const MASK: &str = "[redacted]";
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
        let escaped = serde_json::to_string(&secret)
            .ok()
            .map(|json| json.trim_matches('"').to_owned())
            .filter(|escaped| *escaped != secret);
        self.literals.push(secret);
        if let Some(escaped) = escaped {
            self.literals.push(escaped);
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
    /// patterns on, the last word (a key, `sk-` key or `name=value` may still grow) with a `Bearer` before it.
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
            let is_break = |c: char| c.is_whitespace() || matches!(c, '&' | '"' | '\'' | ',' | ';');
            let word_start = pending
                .char_indices()
                .rev()
                .find(|(_, c)| is_break(*c))
                .map_or(0, |(at, c)| at + c.len_utf8());
            let mut start = word_start;
            let before = pending[..word_start].trim_end_matches([' ', '\t']);
            if before.len() < word_start {
                let previous = before.rsplit(is_break).next().unwrap_or_default();
                if previous.eq_ignore_ascii_case("bearer") {
                    start = before.len() - previous.len();
                }
            }
            hold = hold.min(start);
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
