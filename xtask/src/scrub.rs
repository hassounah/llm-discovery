//! The fixture scrubber (TRD 7.5, Sec H4). Recorded bodies and headers pass through here before
//! anything is written, and a self-check afterwards fails closed.
//!
//! Rules, applied to JSON string values, JSON keys (secret patterns, paths and e-mail only) and text
//! bodies, and the host, IP and e-mail rules also to recorded headers:
//!
//! 1. every literal occurrence of the recording token (plain, base64, URL-encoded), and of the
//!    recorded origin's host;
//! 2. JSON keys matching the TRD 7.5 regex get `"<redacted>"`;
//! 3. value patterns: `sk-...`, `hf_...`, JWT, `Bearer ...`, `Basic ...`, URL userinfo and the
//!    query parameters `key|token|api_key`;
//! 4. `litellm_params` becomes a synthetic object;
//! 5. Ollama `modelfile`, `template`, `system`, `license`, `parameters` are cut to 200 characters;
//! 6. absolute paths are normalised;
//! 7. IPv4, IPv6, MAC, e-mail and host names are replaced;
//! 8. bodies are capped at 64 KiB.
//!
//! Deviations from the plain TRD wording, each chosen so recorded fixtures stay usable:
//!
//! - A key that matches the secret regex keeps a numeric value when the key ends in `tokens` or
//!   `token_count` (for example TGI's `max_total_tokens`, which the Enrich rules read).
//! - Host names equal to `llama.cpp` (the `Server` header value) or ending in a file extension such
//!   as `.gguf` are kept.
//! - `Bearer` and `Basic` values made only of letters are prose, not credentials, and are kept.

use std::collections::BTreeMap;
use std::net::Ipv6Addr;

use regex::{Captures, Regex};
use serde_json::{Map, Value};

/// The largest recorded body, in bytes.
pub const MAX_BODY_BYTES: usize = 64 * 1024;
/// The replacement for a secret value.
pub const REDACTED: &str = "<redacted>";
/// The synthetic `api_base` for a LiteLLM entry that pointed at a public API.
pub const OPENAI_PLACEHOLDER: &str = "https://api.openai.com/v1";
/// The synthetic `api_base` for a LiteLLM entry that pointed at a local server.
pub const LOCAL_PLACEHOLDER: &str = "http://10.0.0.1:8000";
/// The shortest token the scrubber accepts: shorter ones would match innocent substrings.
pub const MIN_TOKEN_LEN: usize = 8;

const TRUNCATE_CHARS: usize = 200;
const TRUNCATED_KEYS: [&str; 5] = ["modelfile", "template", "system", "license", "parameters"];
const KEEP_HOSTLIKE: [&str; 1] = ["llama.cpp"];
const FILE_EXTENSIONS: [&str; 14] = [
    "gguf",
    "ggml",
    "bin",
    "json",
    "safetensors",
    "md",
    "txt",
    "py",
    "cpp",
    "yaml",
    "yml",
    "onnx",
    "pt",
    "jinja",
];

const R_TOKEN: &str = "token";
const R_ORIGIN: &str = "origin-host";
const R_KEY: &str = "secret-key";
const R_TEXT_KEY: &str = "secret-key-in-text";
const R_SK: &str = "sk-key";
const R_HF: &str = "hf-token";
const R_JWT: &str = "jwt";
const R_BEARER: &str = "bearer";
const R_BASIC: &str = "basic";
const R_USERINFO: &str = "url-userinfo";
const R_QUERY: &str = "query-secret";
const R_LITELLM: &str = "litellm_params";
const R_TRUNCATE: &str = "truncate-field";
const R_PATH: &str = "path";
const R_IPV4: &str = "ipv4";
const R_IPV6: &str = "ipv6";
const R_MAC: &str = "mac";
const R_EMAIL: &str = "email";
const R_HOST: &str = "hostname";
const R_CAP: &str = "body-cap";

/// A scrubber failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScrubError {
    /// The recording token is too short to scrub safely.
    TokenTooShort,
    /// An internal pattern failed to compile (a bug).
    Pattern(String),
    /// The self-check found something the scrub did not remove. The strings are rule names only,
    /// never the leaked value.
    Leak(Vec<&'static str>),
}

impl std::fmt::Display for ScrubError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TokenTooShort => write!(
                f,
                "the recording token must be at least {MIN_TOKEN_LEN} characters"
            ),
            Self::Pattern(e) => write!(f, "internal scrub pattern error: {e}"),
            Self::Leak(rules) => write!(
                f,
                "post-scrub self-check failed ({}); nothing was written",
                rules.join(", ")
            ),
        }
    }
}

impl std::error::Error for ScrubError {}

impl From<regex::Error> for ScrubError {
    fn from(e: regex::Error) -> Self {
        Self::Pattern(e.to_string())
    }
}

/// How many times each rule fired. Holds counts only, never matched text.
#[derive(Debug, Default, Clone)]
pub struct Report {
    hits: BTreeMap<&'static str, usize>,
}

impl Report {
    fn add(&mut self, rule: &'static str, n: usize) {
        if n > 0 {
            *self.hits.entry(rule).or_insert(0) += n;
        }
    }

    /// The count per rule.
    #[must_use]
    pub fn hits(&self) -> &BTreeMap<&'static str, usize> {
        &self.hits
    }

    /// The total number of redactions.
    #[must_use]
    pub fn total(&self) -> usize {
        self.hits.values().sum()
    }

    /// One `rule: count` line per fired rule.
    #[must_use]
    pub fn render(&self) -> String {
        self.hits
            .iter()
            .map(|(rule, n)| format!("  {rule}: {n}"))
            .collect::<Vec<_>>()
            .join("\n")
    }
}

struct Patterns {
    secret_key: Regex,
    text_secret: Regex,
    sk: Regex,
    hf: Regex,
    jwt: Regex,
    bearer: Regex,
    basic: Regex,
    userinfo: Regex,
    query: Regex,
    unix_path: Regex,
    drive_bs: Regex,
    drive_fs: Regex,
    unc: Regex,
    mac: Regex,
    email: Regex,
    ipv4: Regex,
    ipv6: Regex,
    host: Regex,
}

impl Patterns {
    fn new() -> Result<Self, regex::Error> {
        Ok(Self {
            secret_key: Regex::new(
                r"(?i)(api_?key|secret|token|password|passwd|authorization|credential|bearer|private|aws_|vertex)",
            )?,
            text_secret: Regex::new(
                r#"(?i)\b(api_?key|secret|token|password|passwd|authorization|credential|bearer|private|aws_[a-z0-9_]*|vertex[a-z0-9_]*)(["']?\s*[:=]\s*["']?)([^\s"',;<>&]+)"#,
            )?,
            sk: Regex::new(r"\bsk-[A-Za-z0-9_-]{8,}")?,
            hf: Regex::new(r"\bhf_[A-Za-z0-9]{8,}")?,
            jwt: Regex::new(r"\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]*")?,
            bearer: Regex::new(r"(?i)\bBearer\s+([A-Za-z0-9._~+/=-]{8,})")?,
            basic: Regex::new(r"(?i)\bBasic\s+([A-Za-z0-9+/=]{8,})")?,
            userinfo: Regex::new(
                r#"(?i)\b([a-z][a-z0-9+.-]*://)[^/\s:@"'<>]+(?::[^/\s@"'<>]*)?@"#,
            )?,
            query: Regex::new(
                r#"(?i)([?&](?:key|token|api_key|apikey|access_token)=)[^&\s"'#<>]+"#,
            )?,
            unix_path: Regex::new(r#"(?:/home|/Users|/root|/mnt)/[^\s"'<>]*"#)?,
            drive_bs: Regex::new(r#"(^|[^A-Za-z0-9])[A-Za-z]:\\[^\s"'<>]*"#)?,
            drive_fs: Regex::new(r#"(^|[^A-Za-z0-9])[A-Za-z]:/[A-Za-z0-9_.-][^\s"'<>]*"#)?,
            unc: Regex::new(r#"\\\\[^\s"'<>\\]+\\[^\s"'<>]*"#)?,
            mac: Regex::new(r"(?i)\b[0-9a-f]{2}(?:[:-][0-9a-f]{2}){5}\b")?,
            email: Regex::new(
                r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}",
            )?,
            ipv4: Regex::new(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")?,
            ipv6: Regex::new(r"[0-9A-Fa-f:.]*:[0-9A-Fa-f:.]*")?,
            host: Regex::new(r"(?i)\b(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+[a-z]{2,}\b")?,
        })
    }
}

/// Scrubs recorded responses and verifies the result.
pub struct Scrubber {
    patterns: Patterns,
    /// Exact forms the scrub removes: plain, URL-encoded and base64 variants of the token.
    token_forms: Vec<String>,
    /// Extra forms only the self-check looks for (hex).
    token_check_only: Vec<String>,
    /// The lowercased plain token, for the case-insensitive self-check.
    token_lower: Option<String>,
    /// The recorded origin's host and `host:port`.
    origin_literals: Vec<String>,
}

impl std::fmt::Debug for Scrubber {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Scrubber")
            .field("token", &self.token_lower.as_ref().map(|_| REDACTED))
            .finish_non_exhaustive()
    }
}

impl Scrubber {
    /// Builds a scrubber for one recording.
    ///
    /// `token` is the credential used for the recording, if any. `origin_hosts` are the recorded
    /// origin's host and `host:port`, replaced wherever they occur.
    ///
    /// # Errors
    ///
    /// Returns [`ScrubError::TokenTooShort`] for a token under [`MIN_TOKEN_LEN`] characters.
    pub fn new(token: Option<&str>, origin_hosts: &[&str]) -> Result<Self, ScrubError> {
        let patterns = Patterns::new()?;
        let (token_forms, token_check_only, token_lower) = match token {
            Some(t) if t.len() < MIN_TOKEN_LEN => return Err(ScrubError::TokenTooShort),
            Some(t) => (
                token_variants(t),
                vec![hex(t.as_bytes(), false), hex(t.as_bytes(), true)],
                Some(t.to_ascii_lowercase()),
            ),
            None => (Vec::new(), Vec::new(), None),
        };
        let mut origin_literals: Vec<String> = origin_hosts
            .iter()
            .filter(|h| !h.is_empty())
            .map(|h| (*h).to_owned())
            .collect();
        origin_literals.sort_by_key(|s| std::cmp::Reverse(s.len()));
        Ok(Self {
            patterns,
            token_forms,
            token_check_only,
            token_lower,
            origin_literals,
        })
    }

    /// Scrubs a response body: JSON when it parses (whatever the content type says), text
    /// otherwise. The result is capped at [`MAX_BODY_BYTES`].
    pub fn scrub_body(&self, body: &str, report: &mut Report) -> String {
        let scrubbed = match serde_json::from_str::<Value>(body) {
            Ok(value) => {
                let walked = self.walk(value, report);
                serde_json::to_string(&walked).unwrap_or_else(|_| REDACTED.to_owned())
            }
            Err(_) => {
                let text = self.scrub_text(body, true, report);
                self.scrub_text_keys(text, report)
            }
        };
        cap(scrubbed, report)
    }

    /// Scrubs one recorded header value.
    pub fn scrub_header(&self, value: &str, report: &mut Report) -> String {
        let text = self.scrub_text(value, true, report);
        self.scrub_text_keys(text, report)
    }

    /// Scrubs a request body or path that the recorder itself built.
    pub fn scrub_request(&self, text: &str, report: &mut Report) -> String {
        self.scrub_text(text, true, report)
    }

    /// Checks serialized output for anything the scrub should have removed. Returns the rule names
    /// that still match, never the matched text.
    ///
    /// This is stricter than the scrub in two places: the token is also looked for
    /// case-insensitively and hex-encoded.
    ///
    /// # Errors
    ///
    /// Returns [`ScrubError::Leak`] when anything remains.
    pub fn self_check(&self, serialized: &str) -> Result<(), ScrubError> {
        let mut leaks: Vec<&'static str> = Vec::new();
        let lower = serialized.to_ascii_lowercase();
        let token_left = self.token_forms.iter().any(|f| serialized.contains(f))
            || self.token_check_only.iter().any(|f| lower.contains(f))
            || self.token_lower.as_ref().is_some_and(|t| lower.contains(t));
        if token_left {
            leaks.push(R_TOKEN);
        }
        // The two synthetic LiteLLM placeholders are allowed to contain an IP and a host name.
        let text = serialized
            .replace(LOCAL_PLACEHOLDER, "")
            .replace(OPENAI_PLACEHOLDER, "");
        let p = &self.patterns;
        let checks: [(&'static str, bool); 12] = [
            (R_SK, p.sk.is_match(&text)),
            (R_HF, p.hf.is_match(&text)),
            (R_JWT, p.jwt.is_match(&text)),
            (R_BEARER, any_secretish(&p.bearer, &text)),
            (R_BASIC, any_secretish(&p.basic, &text)),
            (R_USERINFO, p.userinfo.is_match(&text)),
            (R_QUERY, p.query.is_match(&text)),
            (R_PATH, p.unix_path.is_match(&text)),
            (R_MAC, p.mac.is_match(&text)),
            (R_EMAIL, p.email.is_match(&text)),
            (
                R_IPV4,
                p.ipv4.find_iter(&text).any(|m| valid_ipv4(m.as_str())),
            ),
            (R_IPV6, has_ipv6(&p.ipv6, &text)),
        ];
        leaks.extend(checks.iter().filter(|(_, hit)| *hit).map(|(rule, _)| *rule));
        if leaks.is_empty() {
            Ok(())
        } else {
            Err(ScrubError::Leak(leaks))
        }
    }

    /// Walks parsed JSON, scrubbing strings and keys.
    fn walk(&self, value: Value, report: &mut Report) -> Value {
        match value {
            Value::String(s) => Value::String(self.scrub_text(&s, true, report)),
            Value::Array(items) => {
                Value::Array(items.into_iter().map(|v| self.walk(v, report)).collect())
            }
            Value::Object(map) => {
                let mut out = Map::new();
                for (k, v) in map {
                    let new_key = self.scrub_text(&k, false, report);
                    let new_val = self.walk_member(&k, v, report);
                    out.insert(new_key, new_val);
                }
                Value::Object(out)
            }
            other => other,
        }
    }

    fn walk_member(&self, key: &str, value: Value, report: &mut Report) -> Value {
        if self.patterns.secret_key.is_match(key) {
            let keep_count = value.is_number() && number_key_is_count(key);
            if keep_count || matches!(value, Value::Null | Value::Bool(_)) {
                return value;
            }
            report.add(R_KEY, 1);
            return Value::String(REDACTED.to_owned());
        }
        if key == "litellm_params" {
            report.add(R_LITELLM, 1);
            return litellm_placeholder(&value);
        }
        if TRUNCATED_KEYS.contains(&key) {
            let text = match &value {
                Value::String(s) => s.clone(),
                other => other.to_string(),
            };
            let scrubbed = self.scrub_text(&text, true, report);
            if scrubbed.chars().count() > TRUNCATE_CHARS {
                report.add(R_TRUNCATE, 1);
            }
            return Value::String(scrubbed.chars().take(TRUNCATE_CHARS).collect());
        }
        self.walk(value, report)
    }

    /// The `key: value` and `key=value` forms inside text bodies and headers.
    fn scrub_text_keys(&self, text: String, report: &mut Report) -> String {
        let mut count = 0usize;
        let out = self
            .patterns
            .text_secret
            .replace_all(&text, |caps: &Captures<'_>| {
                if caps[3].starts_with('<') {
                    return caps[0].to_owned();
                }
                count += 1;
                format!("{}{}{REDACTED}", &caps[1], &caps[2])
            })
            .into_owned();
        report.add(R_TEXT_KEY, count);
        out
    }

    /// Applies every string-level rule. `hosts` is false for JSON keys, which keep dotted names
    /// such as `general.architecture` and `llama.context_length`.
    fn scrub_text(&self, input: &str, hosts: bool, report: &mut Report) -> String {
        let p = &self.patterns;
        let mut text = input.to_owned();
        for form in &self.token_forms {
            let n = text.matches(form.as_str()).count();
            if n > 0 {
                report.add(R_TOKEN, n);
                text = text.replace(form.as_str(), REDACTED);
            }
        }
        if hosts {
            for literal in &self.origin_literals {
                let n = text.matches(literal.as_str()).count();
                if n > 0 {
                    report.add(R_ORIGIN, n);
                    text = text.replace(literal.as_str(), "<host>");
                }
            }
        }
        text = replace(&p.userinfo, text, "${1}<redacted>@", R_USERINFO, report);
        text = replace_secretish(&p.bearer, text, "Bearer <redacted>", R_BEARER, report);
        text = replace_secretish(&p.basic, text, "Basic <redacted>", R_BASIC, report);
        text = replace(&p.jwt, text, REDACTED, R_JWT, report);
        text = replace(&p.sk, text, REDACTED, R_SK, report);
        text = replace(&p.hf, text, REDACTED, R_HF, report);
        text = replace(&p.query, text, "${1}<redacted>", R_QUERY, report);
        text = replace(&p.unix_path, text, "<path>", R_PATH, report);
        text = replace(&p.drive_bs, text, "${1}<path>", R_PATH, report);
        text = replace(&p.drive_fs, text, "${1}<path>", R_PATH, report);
        text = replace(&p.unc, text, "<path>", R_PATH, report);
        text = replace(&p.mac, text, "<mac>", R_MAC, report);
        text = replace(&p.email, text, "<email>", R_EMAIL, report);
        if hosts {
            text = self.replace_ipv4(text, report);
            text = self.replace_ipv6(&text, report);
            text = self.replace_hosts(text, report);
        }
        text
    }

    fn replace_ipv4(&self, text: String, report: &mut Report) -> String {
        let mut count = 0usize;
        let out = self
            .patterns
            .ipv4
            .replace_all(&text, |caps: &Captures<'_>| {
                if valid_ipv4(&caps[0]) {
                    count += 1;
                    "<ip>".to_owned()
                } else {
                    caps[0].to_owned()
                }
            })
            .into_owned();
        report.add(R_IPV4, count);
        out
    }

    fn replace_ipv6(&self, text: &str, report: &mut Report) -> String {
        let mut out = String::with_capacity(text.len());
        let mut last = 0usize;
        let mut count = 0usize;
        for m in self.patterns.ipv6.find_iter(text) {
            let Some((start, end)) = ipv6_span(text, m.start(), m.end()) else {
                continue;
            };
            out.push_str(&text[last..start]);
            out.push_str("<ipv6>");
            last = end;
            count += 1;
        }
        out.push_str(&text[last..]);
        report.add(R_IPV6, count);
        out
    }

    fn replace_hosts(&self, text: String, report: &mut Report) -> String {
        let mut count = 0usize;
        let out = self
            .patterns
            .host
            .replace_all(&text, |caps: &Captures<'_>| {
                let found = &caps[0];
                let lower = found.to_ascii_lowercase();
                let extension = lower.rsplit('.').next().unwrap_or_default();
                if KEEP_HOSTLIKE.contains(&lower.as_str()) || FILE_EXTENSIONS.contains(&extension) {
                    found.to_owned()
                } else {
                    count += 1;
                    "<host>".to_owned()
                }
            })
            .into_owned();
        report.add(R_HOST, count);
        out
    }
}

fn replace(re: &Regex, text: String, rep: &str, rule: &'static str, report: &mut Report) -> String {
    let n = re.find_iter(&text).count();
    if n == 0 {
        return text;
    }
    report.add(rule, n);
    re.replace_all(&text, rep).into_owned()
}

/// Like [`replace`], but keeps matches whose secret part is only letters (prose).
fn replace_secretish(
    re: &Regex,
    text: String,
    rep: &str,
    rule: &'static str,
    report: &mut Report,
) -> String {
    let mut count = 0usize;
    let out = re
        .replace_all(&text, |caps: &Captures<'_>| {
            if secretish(&caps[1]) {
                count += 1;
                rep.to_owned()
            } else {
                caps[0].to_owned()
            }
        })
        .into_owned();
    report.add(rule, count);
    out
}

fn secretish(candidate: &str) -> bool {
    !candidate.chars().all(|c| c.is_ascii_alphabetic())
}

fn any_secretish(re: &Regex, text: &str) -> bool {
    re.captures_iter(text).any(|c| secretish(&c[1]))
}

fn valid_ipv4(text: &str) -> bool {
    text.split('.')
        .all(|octet| octet.parse::<u16>().is_ok_and(|n| n <= 255))
}

/// The span of an IPv6 address inside a candidate match, or `None`. The address must not touch an
/// alphanumeric character, so `std::vector` is not read as `d::`.
fn ipv6_span(text: &str, start: usize, end: usize) -> Option<(usize, usize)> {
    let candidate = &text[start..end];
    if candidate.matches(':').count() < 2 {
        return None;
    }
    let trimmed = candidate.trim_end_matches([':', '.']);
    // Allow a trailing `::` that belongs to the address, as in `fe80::`.
    for slice in [candidate, trimmed] {
        let slice_end = start + slice.len();
        if slice.parse::<Ipv6Addr>().is_ok() && !touches_word(text, start, slice_end) {
            return Some((start, slice_end));
        }
    }
    None
}

fn touches_word(text: &str, start: usize, end: usize) -> bool {
    let before = text[..start].chars().next_back();
    let after = text[end..].chars().next();
    before.is_some_and(char::is_alphanumeric) || after.is_some_and(char::is_alphanumeric)
}

fn has_ipv6(re: &Regex, text: &str) -> bool {
    re.find_iter(text)
        .any(|m| ipv6_span(text, m.start(), m.end()).is_some())
}

fn number_key_is_count(key: &str) -> bool {
    let lower = key.to_ascii_lowercase();
    lower.ends_with("tokens") || lower.ends_with("token_count")
}

fn litellm_placeholder(original: &Value) -> Value {
    let public = original
        .get("api_base")
        .and_then(Value::as_str)
        .is_some_and(|b| b.starts_with("https://"));
    let api_base = if public {
        OPENAI_PLACEHOLDER
    } else {
        LOCAL_PLACEHOLDER
    };
    let mut map = Map::new();
    map.insert("api_base".to_owned(), Value::String(api_base.to_owned()));
    Value::Object(map)
}

fn cap(mut text: String, report: &mut Report) -> String {
    if text.len() > MAX_BODY_BYTES {
        let mut end = MAX_BODY_BYTES;
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        text.truncate(end);
        report.add(R_CAP, 1);
    }
    text
}

fn hex(bytes: &[u8], upper: bool) -> String {
    bytes
        .iter()
        .map(|b| {
            if upper {
                format!("{b:02X}")
            } else {
                format!("{b:02x}")
            }
        })
        .collect()
}

fn percent_encode(text: &str) -> String {
    let mut out = String::new();
    for b in text.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b'~') {
            out.push(char::from(b));
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// Base64 encoding, written out so the recorder needs no extra crate.
fn base64(bytes: &[u8], url_safe: bool, pad: bool) -> String {
    let alphabet: &[u8; 64] = if url_safe {
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
    } else {
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
    };
    let mut out = String::new();
    for chunk in bytes.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = u32::from(chunk.get(1).copied().unwrap_or(0));
        let b2 = u32::from(chunk.get(2).copied().unwrap_or(0));
        let n = (b0 << 16) | (b1 << 8) | b2;
        let idx = |shift: u32| char::from(alphabet[((n >> shift) & 63) as usize]);
        out.push(idx(18));
        out.push(idx(12));
        if chunk.len() > 1 {
            out.push(idx(6));
        } else if pad {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(idx(0));
        } else if pad {
            out.push('=');
        }
    }
    out
}

/// Every form of `token` the scrub removes, longest first: plain, URL-encoded, base64 (standard and
/// URL-safe, padded and not), and the part of the base64 text that stays the same wherever the
/// token sits in a longer string (as in `Basic base64(user:token)`).
#[must_use]
pub fn token_variants(token: &str) -> Vec<String> {
    let mut forms = vec![token.to_owned(), percent_encode(token)];
    for url_safe in [false, true] {
        forms.push(base64(token.as_bytes(), url_safe, true));
        forms.push(base64(token.as_bytes(), url_safe, false));
        for offset in 0..3usize {
            let mut data = vec![0u8; offset];
            data.extend_from_slice(token.as_bytes());
            let encoded = base64(&data, url_safe, false);
            // Characters that mix in the zero padding bits, and the last two, which depend on the
            // bytes that follow, are not stable.
            let skip = if offset == 0 { 0 } else { offset * 8 / 6 + 1 };
            let stable_end = encoded.len().saturating_sub(2);
            if stable_end > skip + 7 {
                forms.push(encoded[skip..stable_end].to_owned());
            }
        }
    }
    forms.sort();
    forms.dedup();
    forms.retain(|f| f.len() >= MIN_TOKEN_LEN.min(token.len()));
    forms.sort_by_key(|f| std::cmp::Reverse(f.len()));
    forms
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOKEN: &str = "canary-token-9f8e7d6c";

    fn scrubber() -> Scrubber {
        Scrubber::new(Some(TOKEN), &["gpu-box.lan:11434", "gpu-box.lan"]).unwrap()
    }

    #[test]
    fn base64_matches_known_vectors() {
        assert_eq!(base64(b"foobar", false, true), "Zm9vYmFy");
        assert_eq!(base64(b"fooba", false, true), "Zm9vYmE=");
        assert_eq!(base64(b"foob", false, false), "Zm9vYg");
        assert_eq!(base64(&[0xfb, 0xff], true, false), "-_8");
    }

    #[test]
    fn token_variants_cover_every_alignment_inside_basic_auth() {
        let forms = token_variants(TOKEN);
        for prefix in ["", "u:", "us:", "usr:", "someone:"] {
            let encoded = base64(format!("{prefix}{TOKEN}").as_bytes(), false, true);
            assert!(
                forms.iter().any(|f| encoded.contains(f.as_str())),
                "{prefix}: {encoded}"
            );
        }
    }

    #[test]
    fn short_tokens_are_rejected() {
        assert_eq!(
            Scrubber::new(Some("short"), &[]).unwrap_err(),
            ScrubError::TokenTooShort
        );
    }

    #[test]
    fn debug_never_prints_the_token() {
        let text = format!("{:?}", scrubber());
        assert!(!text.contains(TOKEN), "{text}");
    }

    #[test]
    fn numeric_token_counts_survive_but_string_secrets_do_not() {
        let mut report = Report::default();
        let out = scrubber().scrub_body(
            r#"{"max_total_tokens":4096,"max_input_tokens":1,"token":"abc","api_key":12345,"enabled_token":true}"#,
            &mut report,
        );
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["max_total_tokens"], 4096);
        assert_eq!(value["max_input_tokens"], 1);
        assert_eq!(value["token"], REDACTED);
        assert_eq!(value["api_key"], REDACTED);
        assert_eq!(value["enabled_token"], true);
    }

    #[test]
    fn dotted_keys_survive_but_dotted_values_become_hosts() {
        let mut report = Report::default();
        let out = scrubber().scrub_body(
            r#"{"general.architecture":"llama","url":"http://box.example.org/x","file":"m.gguf"}"#,
            &mut report,
        );
        assert!(out.contains("general.architecture"), "{out}");
        assert!(out.contains("<host>"), "{out}");
        assert!(out.contains("m.gguf"), "{out}");
        assert!(!out.contains("example.org"), "{out}");
    }

    #[test]
    fn ipv6_needs_a_real_address_and_clean_edges() {
        let s = scrubber();
        let mut report = Report::default();
        let out = s.scrub_header("from fe80::1 at 12:30:45 via std::vector", &mut report);
        assert_eq!(out, "from <ipv6> at 12:30:45 via std::vector");
    }

    #[test]
    fn prose_after_bearer_and_basic_is_kept() {
        let s = scrubber();
        let mut report = Report::default();
        let out = s.scrub_header(
            "Basic authentication, Bearer realm=\"x\", Bearer abcd1234efgh",
            &mut report,
        );
        assert!(out.contains("Basic authentication"), "{out}");
        assert!(out.contains("Bearer realm"), "{out}");
        assert!(out.contains("Bearer <redacted>"), "{out}");
        assert!(!out.contains("abcd1234efgh"), "{out}");
    }

    #[test]
    fn body_cap_cuts_on_a_char_boundary() {
        let s = scrubber();
        let mut report = Report::default();
        let big = "é".repeat(MAX_BODY_BYTES);
        let out = s.scrub_body(&big, &mut report);
        assert!(out.len() <= MAX_BODY_BYTES);
        assert_eq!(report.hits().get(R_CAP), Some(&1));
    }

    #[test]
    fn self_check_passes_on_scrubbed_text_and_fails_on_leaks() {
        let s = scrubber();
        assert!(s.self_check(r#"{"a":"<redacted>"}"#).is_ok());
        for leaked in [
            TOKEN.to_owned(),
            TOKEN.to_ascii_uppercase(),
            hex(TOKEN.as_bytes(), false),
            "x sk-ABCDEFGH12345678 y".to_owned(),
            "mail me@example.org".to_owned(),
            "ip 192.168.1.20".to_owned(),
        ] {
            let err = s.self_check(&leaked).unwrap_err();
            assert!(matches!(err, ScrubError::Leak(_)), "{leaked}");
        }
        // The synthetic LiteLLM placeholders are allowed through.
        assert!(s.self_check(LOCAL_PLACEHOLDER).is_ok());
        assert!(s.self_check(OPENAI_PLACEHOLDER).is_ok());
    }
}
