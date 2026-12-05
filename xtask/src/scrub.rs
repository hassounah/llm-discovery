//! The fixture scrubber (TRD 7.5, Sec H4). Recorded bodies and headers pass through here before
//! anything is written, and a self-check afterwards fails closed.
//!
//! Rules, applied to JSON string values, JSON keys (secret patterns, paths and e-mail only), NDJSON
//! lines and text bodies, and the host, IP and e-mail rules also to recorded headers:
//!
//! 1. every occurrence of the recording token (plain, URL-encoded in every case and depth,
//!    JSON-escaped, hex, base64; matched case-insensitively), and of the recorded origin's host;
//! 2. JSON keys matching the TRD 7.5 regex get `"<redacted>"`; keys named `host`, `hostname`,
//!    `node`, `machine` or `fqdn` get `"<host>"`;
//! 3. value patterns: `sk-...`, `hf_...`, JWT, `Bearer ...`, `Basic ...`, URL userinfo, the query
//!    parameters `key|token|api_key`, and `name: value` / `name=value` text whose name contains a
//!    secret word (also inside JSON string values);
//! 4. `litellm_params` becomes a synthetic object;
//! 5. Ollama `modelfile`, `template`, `system`, `license`, `parameters` are cut to 200 characters;
//! 6. absolute paths (unix, drive, UNC, `~/`) are replaced unless they are known API paths;
//! 7. IPv4, IPv6, MAC, e-mail and host names are replaced;
//! 8. bodies are capped at 64 KiB.
//!
//! The self-check re-runs every rule on the scrubbed output and fails on any hit, so a rule and its
//! check can never disagree. It also looks for the token with separators inserted.
//!
//! Deviations from the plain TRD wording, each chosen so recorded fixtures stay usable:
//!
//! - A key that matches the secret regex keeps a numeric value when the key ends in `tokens` or
//!   `token_count` (for example TGI's `max_total_tokens`, which the Enrich rules read).
//! - Host names equal to `llama.cpp` (the `Server` header value) or ending in a file extension such
//!   as `.gguf` are kept (`.py`, `.pt` and `.md` are real top-level domains and are not exempt).
//! - The word after `Bearer` or `Basic` is kept when it is one of a few prose words
//!   ([`PROSE_WORDS`]); the self-check uses the same list.
//! - Paths whose first segment is a known API segment ([`API_SEGMENTS`]) are kept.

use std::collections::{BTreeMap, BTreeSet};
use std::net::Ipv6Addr;

use regex::{Captures, Regex};
use serde_json::{Map, Value};

use crate::manifest::Manifest;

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
/// Words that may follow `Bearer` or `Basic` in prose or a challenge and are not credentials.
pub const PROSE_WORDS: [&str; 7] = [
    "authentication",
    "authorization",
    "scheme",
    "token",
    "tokens",
    "realm",
    "auth",
];
/// First path segments of API paths that are kept when a body mentions them.
pub const API_SEGMENTS: &[&str] = &[
    ".well-known",
    "api",
    "chat",
    "completion",
    "completions",
    "detokenize",
    "docs",
    "embeddings",
    "generate",
    "get_model_info",
    "get_server_info",
    "health",
    "healthz",
    "info",
    "livez",
    "metrics",
    "model",
    "model_info",
    "models",
    "openapi.json",
    "props",
    "readyz",
    "server_info",
    "slots",
    "status",
    "swagger",
    "tokenize",
    "v0",
    "v1",
    "v1beta",
    "v2",
    "version",
];

const TRUNCATE_CHARS: usize = 200;
const TRUNCATED_KEYS: [&str; 5] = ["modelfile", "template", "system", "license", "parameters"];
const KEEP_HOSTLIKE: [&str; 1] = ["llama.cpp"];
/// Top-level media types (RFC 6838): `vnd.*` after one of these is a subtype, not a host.
const MEDIA_TOP_LEVEL: [&str; 9] = [
    "application",
    "audio",
    "font",
    "image",
    "message",
    "model",
    "multipart",
    "text",
    "video",
];
const FILE_EXTENSIONS: [&str; 11] = [
    "gguf",
    "ggml",
    "bin",
    "json",
    "safetensors",
    "txt",
    "cpp",
    "yaml",
    "yml",
    "onnx",
    "jinja",
];

const R_TOKEN: &str = "token";
const R_SEPARATED: &str = "token-separated";
const R_ORIGIN: &str = "origin-host";
const R_KEY: &str = "secret-key";
const R_HOST_KEY: &str = "host-key";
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

/// Rules that describe a change to structure, not a leak, so they do not count in the self-check.
const NOT_LEAKS: [&str; 3] = [R_CAP, R_TRUNCATE, R_LITELLM];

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

    /// The rules that fired and are leaks when seen in already-scrubbed output.
    fn leaks(&self) -> Vec<&'static str> {
        self.hits
            .keys()
            .copied()
            .filter(|rule| !NOT_LEAKS.contains(rule))
            .collect()
    }
}

struct Patterns {
    secret_key: Regex,
    host_key: Regex,
    text_secret: Regex,
    sk: Regex,
    hf: Regex,
    jwt: Regex,
    bearer: Regex,
    basic: Regex,
    userinfo: Regex,
    query: Regex,
    home_path: Regex,
    tilde_path: Regex,
    abs_path: Regex,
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
                r"(?i)(api[_-]?key|secret|token|password|passwd|authorization|credential|bearer|private|aws_|vertex)",
            )?,
            host_key: Regex::new(r"(?i)(?:^|[_.-])(?:host|hostname|node|machine|fqdn)$")?,
            text_secret: Regex::new(
                r#"(?i)([A-Za-z0-9_.-]*(?:api[_-]?key|secret|token|password|passwd|authorization|credential|bearer|private|aws_|vertex)[A-Za-z0-9_.-]*)(["']?\s*[:=]\s*)("[^"]*"|'[^']*'|["'][^\r\n]*|(?:(?:bearer|basic)\s+)?[^\s"',;<>&]+)"#,
            )?,
            sk: Regex::new(r"\bsk-[A-Za-z0-9_-]{8,}")?,
            hf: Regex::new(r"\bhf_[A-Za-z0-9]{8,}")?,
            jwt: Regex::new(r"\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]*")?,
            bearer: Regex::new(r"(?i)\bBearer\s+([A-Za-z0-9._~+/=-]{8,})")?,
            basic: Regex::new(r"(?i)\bBasic\s+([A-Za-z0-9+/=]{8,})")?,
            userinfo: Regex::new(
                r#"(?i)\b([a-z][a-z0-9+.-]*://)[^/\s:@"'<>]+(?::[^/\s@"'<>]*)?@"#,
            )?,
            query: Regex::new(r#"(?i)([?&](?:key|token|api[_-]?key|access_token)=)[^&\s"'#<>]+"#)?,
            home_path: Regex::new(r#"(?:/home|/Users|/root|/mnt)/[^"'<>\r\n]*"#)?,
            tilde_path: Regex::new(r#"(?m)(^|[\s"'(=,\[{:])~/[^\s"'<>]*"#)?,
            abs_path: Regex::new(r#"(?m)(^|[\s"'(=,\[{:])(/[A-Za-z0-9._~-]+(?:/[^\s"'<>]*)?)"#)?,
            drive_bs: Regex::new(r#"(?m)(^|[^A-Za-z0-9])[A-Za-z]:\\[^"'<>\r\n]*"#)?,
            drive_fs: Regex::new(r#"(?m)(^|[^A-Za-z0-9])[A-Za-z]:/[A-Za-z0-9_.-][^"'<>\r\n]*"#)?,
            unc: Regex::new(r#"\\\\[^\s"'<>\\]+\\[^"'<>\r\n]*"#)?,
            mac: Regex::new(
                r"(?i)\b(?:[0-9a-f]{2}(?:[:-][0-9a-f]{2}){5}|[0-9a-f]{4}(?:\.[0-9a-f]{4}){2})\b",
            )?,
            email: Regex::new(
                r"[\p{L}\p{N}._%+-]+@[\p{L}\p{N}-]+(?:\.[\p{L}\p{N}-]+)*\.\p{L}{2,}",
            )?,
            ipv4: Regex::new(r"(?:\d{1,3}\.){3}\d{1,3}")?,
            ipv6: Regex::new(r"[0-9A-Fa-f:.]*:[0-9A-Fa-f:.]*(?:%[A-Za-z0-9_.-]+)?")?,
            host: Regex::new(r"(?i)\b(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+[a-z]{2,}\b")?,
        })
    }
}

/// Scrubs recorded responses and verifies the result.
pub struct Scrubber {
    patterns: Patterns,
    /// Every form of the token, matched case-insensitively.
    token_re: Option<Regex>,
    /// The token's letters and digits only, lowercase, for the separator-stripped check.
    token_alnum: Option<String>,
    /// The recorded origin's host and `host:port`, matched case-insensitively.
    origin_re: Option<Regex>,
}

impl std::fmt::Debug for Scrubber {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Scrubber")
            .field("token", &self.token_re.as_ref().map(|_| REDACTED))
            .finish_non_exhaustive()
    }
}

fn alternation(forms: &[String]) -> Result<Option<Regex>, regex::Error> {
    if forms.is_empty() {
        return Ok(None);
    }
    let parts: Vec<String> = forms.iter().map(|f| regex::escape(f)).collect();
    Regex::new(&format!("(?i){}", parts.join("|"))).map(Some)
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
        let (token_re, token_alnum) = match token {
            Some(t) if t.chars().count() < MIN_TOKEN_LEN => return Err(ScrubError::TokenTooShort),
            Some(t) => {
                let alnum = alnum_lower(t);
                (
                    alternation(&token_variants(t))?,
                    (alnum.len() >= MIN_TOKEN_LEN).then_some(alnum),
                )
            }
            None => (None, None),
        };
        let mut origins: Vec<String> = origin_hosts
            .iter()
            .filter(|h| !h.is_empty())
            .map(|h| (*h).to_owned())
            .collect();
        origins.sort_by_key(|s| std::cmp::Reverse(s.len()));
        Ok(Self {
            patterns,
            token_re,
            token_alnum,
            origin_re: alternation(&origins)?,
        })
    }

    /// Scrubs a response body: JSON when it parses (whatever the content type says), NDJSON when
    /// every line parses, text otherwise. The result is capped at [`MAX_BODY_BYTES`].
    pub fn scrub_body(&self, body: &str, report: &mut Report) -> String {
        let scrubbed = if let Ok(value) = serde_json::from_str::<Value>(body) {
            self.render_json(self.walk(value, report))
        } else if let Some(values) = parse_ndjson(body) {
            values
                .into_iter()
                .map(|v| self.render_json(self.walk(v, report)))
                .collect::<Vec<_>>()
                .join("\n")
        } else {
            self.scrub_value_text(body, report)
        };
        cap(scrubbed, report)
    }

    /// Every rule for a string value. The `name: value` rule runs first: a dotted name such as
    /// `db.password` must not be rewritten to `<host>` before it is read as a name.
    fn scrub_value_text(&self, input: &str, report: &mut Report) -> String {
        let text = self.scrub_text_keys(input.to_owned(), report);
        self.scrub_text(&text, true, report)
    }

    fn render_json(&self, value: Value) -> String {
        serde_json::to_string(&value).unwrap_or_else(|_| REDACTED.to_owned())
    }

    /// Scrubs one recorded header value.
    pub fn scrub_header(&self, value: &str, report: &mut Report) -> String {
        self.scrub_value_text(value, report)
    }

    /// Scrubs a request body or path that the recorder itself built.
    pub fn scrub_request(&self, text: &str, report: &mut Report) -> String {
        self.scrub_value_text(text, report)
    }

    /// Checks serialized output for the token (every form, and with separators inserted) and for
    /// every shape rule, without the host and IP rules, which need field context (see
    /// [`Self::self_check_manifest`]). Returns rule names only, never matched text.
    ///
    /// # Errors
    ///
    /// Returns [`ScrubError::Leak`] when anything remains.
    pub fn self_check(&self, serialized: &str) -> Result<(), ScrubError> {
        let mut leaks: Vec<&'static str> = Vec::new();
        if self
            .token_re
            .as_ref()
            .is_some_and(|re| re.is_match(serialized))
        {
            leaks.push(R_TOKEN);
        }
        if self
            .token_alnum
            .as_ref()
            .is_some_and(|t| alnum_lower(serialized).contains(t.as_str()))
        {
            leaks.push(R_SEPARATED);
        }
        if self
            .origin_re
            .as_ref()
            .is_some_and(|re| re.is_match(serialized))
        {
            leaks.push(R_ORIGIN);
        }
        if let Ok(value) = serde_json::from_str::<Value>(serialized)
            && self.has_unredacted_secret_key(&value)
        {
            leaks.push(R_KEY);
        }
        // The two synthetic LiteLLM placeholders are allowed to contain an IP and a host name.
        let text = serialized
            .replace(LOCAL_PLACEHOLDER, "")
            .replace(OPENAI_PLACEHOLDER, "");
        let mut report = Report::default();
        let text = self.scrub_text_keys(text, &mut report);
        let _ = self.scrub_text(&text, false, &mut report);
        leaks.extend(report.leaks());
        finish_check(leaks)
    }

    /// The full fail-closed check for a manifest: [`Self::self_check`] on its serialized form, and
    /// every rule, host and IP rules included, re-run on each recorded field as the scrub applies
    /// it. Any hit is a leak.
    ///
    /// # Errors
    ///
    /// Returns [`ScrubError::Leak`] when anything remains.
    pub fn self_check_manifest(
        &self,
        manifest: &Manifest,
        serialized: &str,
    ) -> Result<(), ScrubError> {
        let mut leaks: BTreeSet<&'static str> = BTreeSet::new();
        if let Err(ScrubError::Leak(rules)) = self.self_check(serialized) {
            leaks.extend(rules);
        }
        let mut report = Report::default();
        for entry in &manifest.entries {
            let _ = self.scrub_request(&entry.path, &mut report);
            if let Some(body) = &entry.req_body {
                let _ = self.scrub_request(body, &mut report);
            }
            for value in [
                &entry.headers.server,
                &entry.headers.content_type,
                &entry.headers.www_authenticate,
            ]
            .into_iter()
            .flatten()
            {
                let _ = self.scrub_header(value, &mut report);
            }
            let _ = self.scrub_body(&entry.body, &mut report);
        }
        leaks.extend(report.leaks());
        finish_check(leaks.into_iter().collect())
    }

    /// True when a JSON key matching the secret regex holds anything but the placeholder (or a
    /// number, boolean or null the scrub keeps).
    fn has_unredacted_secret_key(&self, value: &Value) -> bool {
        match value {
            Value::Array(items) => items.iter().any(|v| self.has_unredacted_secret_key(v)),
            Value::Object(map) => map.iter().any(|(k, v)| {
                if self.patterns.secret_key.is_match(k) {
                    let kept = v.as_str() == Some(REDACTED)
                        || matches!(v, Value::Null | Value::Bool(_))
                        || (v.is_number() && number_key_is_count(k));
                    !kept
                } else {
                    self.has_unredacted_secret_key(v)
                }
            }),
            _ => false,
        }
    }

    /// Walks parsed JSON, scrubbing strings and keys.
    fn walk(&self, value: Value, report: &mut Report) -> Value {
        match value {
            Value::String(s) => Value::String(self.scrub_value_text(&s, report)),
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
            let already = value.as_str() == Some(REDACTED);
            if keep_count || already || matches!(value, Value::Null | Value::Bool(_)) {
                return value;
            }
            report.add(R_KEY, 1);
            return Value::String(REDACTED.to_owned());
        }
        if self.patterns.host_key.is_match(key)
            && let Value::String(s) = &value
        {
            if s != "<host>" {
                report.add(R_HOST_KEY, 1);
                return Value::String("<host>".to_owned());
            }
            return value;
        }
        if key == "litellm_params" {
            report.add(R_LITELLM, 1);
            return litellm_placeholder(&value);
        }
        if TRUNCATED_KEYS.contains(&key) {
            // Walk first so nested secret keys are redacted, then serialise and cut.
            let text = match self.walk(value, report) {
                Value::String(s) => s,
                other => other.to_string(),
            };
            let scrubbed = self.scrub_value_text(&text, report);
            if scrubbed.chars().count() > TRUNCATE_CHARS {
                report.add(R_TRUNCATE, 1);
            }
            return Value::String(scrubbed.chars().take(TRUNCATE_CHARS).collect());
        }
        self.walk(value, report)
    }

    /// The `name: value` and `name=value` forms, where the name contains a secret word. The whole
    /// value is replaced, quoted values (with spaces) included.
    fn scrub_text_keys(&self, text: String, report: &mut Report) -> String {
        let mut count = 0usize;
        let out = self
            .patterns
            .text_secret
            .replace_all(&text, |caps: &Captures<'_>| {
                let inner = caps[3].trim_matches(['"', '\'']);
                let digits = inner.trim_end_matches(['}', ']', ')']);
                let is_count = !digits.is_empty()
                    && digits.bytes().all(|b| b.is_ascii_digit())
                    && number_key_is_count(&caps[1]);
                if inner.starts_with('<') || is_count {
                    return caps[0].to_owned();
                }
                count += 1;
                format!("{}{}{REDACTED}", &caps[1], &caps[2])
            })
            .into_owned();
        report.add(R_TEXT_KEY, count);
        out
    }

    /// Applies every string-level rule. The recorded origin and IP addresses go from keys too;
    /// `hosts` (the generic host-name rule) is false for JSON keys, which keep dotted names such
    /// as `general.architecture` and `llama.context_length`.
    fn scrub_text(&self, input: &str, hosts: bool, report: &mut Report) -> String {
        let p = &self.patterns;
        let mut text = input.to_owned();
        if let Some(re) = &self.token_re {
            text = replace(re, text, REDACTED, R_TOKEN, report);
        }
        if let Some(re) = &self.origin_re {
            text = replace(re, text, "<host>", R_ORIGIN, report);
        }
        text = replace(&p.userinfo, text, "${1}<redacted>@", R_USERINFO, report);
        text = replace_if(
            &p.bearer,
            text,
            "Bearer <redacted>",
            R_BEARER,
            report,
            |c| !is_prose(c),
        );
        text = replace_if(&p.basic, text, "Basic <redacted>", R_BASIC, report, |c| {
            !is_prose(c)
        });
        text = replace(&p.jwt, text, REDACTED, R_JWT, report);
        text = replace(&p.sk, text, REDACTED, R_SK, report);
        text = replace(&p.hf, text, REDACTED, R_HF, report);
        text = replace(&p.query, text, "${1}<redacted>", R_QUERY, report);
        text = replace(&p.home_path, text, "<path>", R_PATH, report);
        text = replace(&p.tilde_path, text, "${1}<path>", R_PATH, report);
        text = replace(&p.drive_bs, text, "${1}<path>", R_PATH, report);
        text = replace(&p.drive_fs, text, "${1}<path>", R_PATH, report);
        text = replace(&p.unc, text, "<path>", R_PATH, report);
        text = self.replace_abs_paths(text, report);
        text = replace(&p.mac, text, "<mac>", R_MAC, report);
        text = replace(&p.email, text, "<email>", R_EMAIL, report);
        text = self.replace_ipv4(&text, report);
        text = self.replace_ipv6(&text, report);
        if hosts {
            text = self.replace_hosts(text, report);
        }
        text
    }

    fn replace_abs_paths(&self, text: String, report: &mut Report) -> String {
        let mut count = 0usize;
        let out = self
            .patterns
            .abs_path
            .replace_all(&text, |caps: &Captures<'_>| {
                let first = caps[2][1..]
                    .split('/')
                    .next()
                    .unwrap_or_default()
                    .to_ascii_lowercase();
                if API_SEGMENTS.contains(&first.as_str()) {
                    caps[0].to_owned()
                } else {
                    count += 1;
                    format!("{}<path>", &caps[1])
                }
            })
            .into_owned();
        report.add(R_PATH, count);
        out
    }

    /// An IPv4 address is replaced unless it is part of a longer dotted number. Letters and
    /// underscores next to it do not protect it (`host_192.168.1.5`).
    fn replace_ipv4(&self, text: &str, report: &mut Report) -> String {
        let mut out = String::with_capacity(text.len());
        let mut last = 0usize;
        let mut count = 0usize;
        for m in self.patterns.ipv4.find_iter(text) {
            if !valid_ipv4(m.as_str()) || !ipv4_edges_ok(text, m.start(), m.end()) {
                continue;
            }
            out.push_str(&text[last..m.start()]);
            out.push_str("<ip>");
            last = m.end();
            count += 1;
        }
        out.push_str(&text[last..]);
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
            if start < last {
                continue;
            }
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
                // A vendor media type (`application/vnd.api+json`) is not a host name.
                // Only after a real top-level media type: `//vnd.corp/` is a host.
                let before = text[..caps.get(0).map_or(0, |m| m.start())].to_ascii_lowercase();
                let media_type = lower.starts_with("vnd.")
                    && MEDIA_TOP_LEVEL
                        .iter()
                        .any(|top| before.ends_with(&format!("{top}/")));
                if KEEP_HOSTLIKE.contains(&lower.as_str())
                    || FILE_EXTENSIONS.contains(&extension)
                    || media_type
                {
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

fn finish_check(leaks: Vec<&'static str>) -> Result<(), ScrubError> {
    if leaks.is_empty() {
        Ok(())
    } else {
        Err(ScrubError::Leak(leaks))
    }
}

fn parse_ndjson(body: &str) -> Option<Vec<Value>> {
    let lines: Vec<&str> = body.lines().filter(|l| !l.trim().is_empty()).collect();
    if lines.len() < 2 {
        return None;
    }
    lines
        .iter()
        .map(|l| serde_json::from_str::<Value>(l).ok())
        .collect()
}

fn alnum_lower(text: &str) -> String {
    text.chars()
        .filter(char::is_ascii_alphanumeric)
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

fn replace(re: &Regex, text: String, rep: &str, rule: &'static str, report: &mut Report) -> String {
    let n = re.find_iter(&text).count();
    if n == 0 {
        return text;
    }
    report.add(rule, n);
    re.replace_all(&text, rep).into_owned()
}

/// Like [`replace`], but only for matches whose first capture group satisfies `wanted`.
fn replace_if(
    re: &Regex,
    text: String,
    rep: &str,
    rule: &'static str,
    report: &mut Report,
    wanted: impl Fn(&str) -> bool,
) -> String {
    let mut count = 0usize;
    let out = re
        .replace_all(&text, |caps: &Captures<'_>| {
            if wanted(&caps[1]) {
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

fn is_prose(candidate: &str) -> bool {
    PROSE_WORDS.contains(&candidate.to_ascii_lowercase().as_str())
}

fn valid_ipv4(text: &str) -> bool {
    text.split('.')
        .all(|octet| octet.parse::<u16>().is_ok_and(|n| n <= 255))
}

/// True when the match is not part of a longer dotted or digit run.
fn ipv4_edges_ok(text: &str, start: usize, end: usize) -> bool {
    let before = text[..start].chars().rev().take(2).collect::<Vec<_>>();
    let after = text[end..].chars().take(2).collect::<Vec<_>>();
    let digit = |c: Option<&char>| c.is_some_and(char::is_ascii_digit);
    let dotted_digit = |dot: Option<&char>, next: Option<&char>| dot == Some(&'.') && digit(next);
    !digit(before.first())
        && !dotted_digit(before.first(), before.get(1))
        && !digit(after.first())
        && !dotted_digit(after.first(), after.get(1))
}

/// The span of an IPv6 address inside a candidate match, or `None`.
///
/// A leading single colon is a delimiter (`addr:fe80::1`), a `%zone` suffix belongs to the address,
/// and trailing `:` or `.` are punctuation. A candidate glued to a preceding letter or digit is a
/// code path such as `std::vector`, not an address.
fn ipv6_span(text: &str, start: usize, end: usize) -> Option<(usize, usize)> {
    let candidate = &text[start..end];
    let (core, zone_len) = match candidate.find('%') {
        Some(i) => (&candidate[..i], candidate.len() - i),
        None => (candidate, 0),
    };
    let lead_options: &[usize] = if core.starts_with(':') && !core.starts_with("::") {
        &[0, 1]
    } else {
        &[0]
    };
    for &lead in lead_options {
        let body = &core[lead..];
        let trimmed = body.trim_end_matches([':', '.']);
        for (slice, with_zone) in [(body, true), (trimmed, false)] {
            if slice.matches(':').count() < 2 || slice.parse::<Ipv6Addr>().is_err() {
                continue;
            }
            let from = start + lead;
            let to = from + slice.len() + if with_zone { zone_len } else { 0 };
            let before = text[..from].chars().next_back();
            let after = text[to..].chars().next();
            let glued_before = lead == 0 && before.is_some_and(char::is_alphanumeric);
            if !glued_before && !after.is_some_and(char::is_alphanumeric) {
                return Some((from, to));
            }
        }
    }
    None
}

/// Words that make a key a credential whatever else it says.
const SECRET_MARKERS: [&str; 10] = [
    "key",
    "secret",
    "password",
    "passwd",
    "auth",
    "credential",
    "bearer",
    "private",
    "aws",
    "vertex",
];

/// True for keys whose number is a count, not a credential: `max_total_tokens`, `token_count`,
/// throughput (`tokens_per_second`) and tokenizer ids (`tokenizer.eos_token_id`). A secret marker
/// anywhere in the key (`tokenizer_api_key`, `tokens_per_secret`) keeps it redacted.
fn number_key_is_count(key: &str) -> bool {
    let lower = key.to_ascii_lowercase();
    if lower.ends_with("tokens") || lower.ends_with("token_count") {
        return true;
    }
    let tokenizer_id = lower.starts_with("tokenizer")
        && (lower.ends_with("token_id") || lower.ends_with("token_ids"));
    let throughput = lower.starts_with("tokens_per_");
    (tokenizer_id || throughput) && !SECRET_MARKERS.iter().any(|m| lower.contains(m))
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

/// Percent-encodes every byte that is not unreserved, or every byte when `all` is set.
fn percent_encode(text: &str, all: bool, upper: bool) -> String {
    let mut out = String::new();
    for b in text.bytes() {
        let plain = b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b'~');
        if plain && !all {
            out.push(char::from(b));
        } else if upper {
            out.push_str(&format!("%{b:02X}"));
        } else {
            out.push_str(&format!("%{b:02x}"));
        }
    }
    out
}

/// Percent-encodes one path segment (model ids may contain `/`).
#[must_use]
pub fn encode_segment(text: &str) -> String {
    percent_encode(text, false, true)
}

/// Every non-alphanumeric character as a `\uXXXX` JSON escape.
fn json_unicode_escape(text: &str, upper: bool) -> String {
    let mut out = String::new();
    for c in text.chars() {
        if c.is_ascii_alphanumeric() {
            out.push(c);
        } else {
            let mut units = [0u16; 2];
            for unit in c.encode_utf16(&mut units) {
                if upper {
                    out.push_str(&format!("\\u{unit:04X}"));
                } else {
                    out.push_str(&format!("\\u{unit:04x}"));
                }
            }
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

/// Every form of `token` the scrub removes, longest first, all matched case-insensitively:
///
/// - plain, and URL-encoded in four ways (reserved bytes only or every byte, upper or lower hex),
///   with `+` for spaces, and double-encoded;
/// - JSON-escaped (`\"`, `\\`) and with every non-alphanumeric as `\uXXXX`;
/// - hex;
/// - base64 (standard and URL-safe, padded and not), and the part of the base64 text that stays the
///   same wherever the token sits in a longer string (as in `Basic base64(user:token)`).
#[must_use]
pub fn token_variants(token: &str) -> Vec<String> {
    let mut forms = vec![token.to_owned()];
    for all in [false, true] {
        for upper in [false, true] {
            forms.push(percent_encode(token, all, upper));
        }
    }
    forms.push(percent_encode(token, false, true).replace("%20", "+"));
    forms.push(token.replace(' ', "+"));
    forms.push(percent_encode(
        &percent_encode(token, false, true),
        false,
        true,
    ));
    if let Ok(quoted) = serde_json::to_string(token) {
        forms.push(quoted.trim_matches('"').to_owned());
    }
    forms.push(json_unicode_escape(token, false));
    forms.push(json_unicode_escape(token, true));
    forms.push(hex(token.as_bytes(), false));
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
    forms.retain(|f| f.len() >= MIN_TOKEN_LEN.min(token.len()));
    forms.sort();
    forms.dedup();
    forms.sort_by_key(|f| std::cmp::Reverse(f.len()));
    forms
}

/// Replaces every alphanumeric character after the first two with `*`, so a reviewer sees the shape
/// of a removed value but not the value.
fn mask(original: &str) -> String {
    let masked: String = original
        .chars()
        .enumerate()
        .map(|(i, c)| {
            if i >= 2 && c.is_alphanumeric() {
                '*'
            } else {
                c
            }
        })
        .collect();
    if masked.chars().count() > 80 {
        let cut: String = masked.chars().take(80).collect();
        format!("{cut}...")
    } else {
        masked
    }
}

fn leaves(value: &Value, pointer: &str, out: &mut BTreeMap<String, String>) {
    match value {
        Value::Object(map) => {
            for (k, v) in map {
                leaves(v, &format!("{pointer}/{k}"), out);
            }
        }
        Value::Array(items) => {
            for (i, v) in items.iter().enumerate() {
                leaves(v, &format!("{pointer}/{i}"), out);
            }
        }
        Value::String(s) => {
            out.insert(pointer.to_owned(), s.clone());
        }
        other => {
            out.insert(pointer.to_owned(), other.to_string());
        }
    }
}

/// A review diff of what the scrub changed: `-` lines show the original with every alphanumeric
/// after the first two characters masked, `+` lines show the scrubbed text. JSON bodies are compared
/// field by field, anything else line by line.
#[must_use]
pub fn redaction_diff(before: &str, after: &str) -> Vec<String> {
    let mut out = Vec::new();
    if let (Ok(b), Ok(a)) = (
        serde_json::from_str::<Value>(before),
        serde_json::from_str::<Value>(after),
    ) {
        let (mut bl, mut al) = (BTreeMap::new(), BTreeMap::new());
        leaves(&b, "", &mut bl);
        leaves(&a, "", &mut al);
        let keys: BTreeSet<&String> = bl.keys().chain(al.keys()).collect();
        for key in keys {
            let (old, new) = (bl.get(key), al.get(key));
            if old != new {
                if let Some(old) = old {
                    out.push(format!("- {key}: {}", mask(old)));
                }
                if let Some(new) = new {
                    out.push(format!("+ {key}: {}", mask_if_unscrubbed(new)));
                }
            }
        }
        return out;
    }
    let (bl, al): (Vec<&str>, Vec<&str>) = (before.lines().collect(), after.lines().collect());
    if bl.len() == al.len() {
        for (i, (old, new)) in bl.iter().zip(&al).enumerate() {
            if old != new {
                out.push(format!("- line {}: {}", i + 1, mask(old)));
                out.push(format!("+ line {}: {}", i + 1, mask_if_unscrubbed(new)));
            }
        }
    } else if before != after {
        out.push(format!("- ({} lines, masked)", bl.len()));
        out.push(format!("+ ({} lines)", al.len()));
    }
    out
}

/// Scrubbed text is shown as is; this exists so a future change that shows unscrubbed text cannot
/// do so by accident.
fn mask_if_unscrubbed(text: &str) -> String {
    if text.chars().count() > 80 {
        let cut: String = text.chars().take(80).collect();
        format!("{cut}...")
    } else {
        text.to_owned()
    }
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
    fn percent_encoding_covers_case_and_depth() {
        assert_eq!(percent_encode("a/b c", false, true), "a%2Fb%20c");
        assert_eq!(percent_encode("a/b c", false, false), "a%2fb%20c");
        assert_eq!(percent_encode("ab", true, true), "%61%62");
    }

    #[test]
    fn token_variants_cover_every_alignment_inside_basic_auth() {
        let forms = token_variants(TOKEN);
        for prefix in ["", "u:", "us:", "usr:", "someone:"] {
            for url_safe in [false, true] {
                let encoded = base64(format!("{prefix}{TOKEN}").as_bytes(), url_safe, true);
                assert!(
                    forms.iter().any(|f| encoded.contains(f.as_str())),
                    "{prefix}: {encoded}"
                );
            }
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
        let out = s.scrub_header("addr:fe80::1%eth0 host_192.168.1.5", &mut report);
        assert_eq!(out, "addr:<ipv6> host_<ip>");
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
    fn scrubbed_output_is_a_fixpoint() {
        let s = scrubber();
        let mut report = Report::default();
        let body = r#"{"a":"Bearer abcd1234efgh","host":"x","k":"/home/bob/m","u":"http://u:p@h.example.org/?key=zz","ip":"10.1.2.3","n":"gpu-box.lan"}"#;
        let once = s.scrub_body(body, &mut report);
        let mut second = Report::default();
        let twice = s.scrub_body(&once, &mut second);
        assert_eq!(once, twice);
        assert!(second.leaks().is_empty(), "{:?}", second.hits());
    }

    #[test]
    fn diff_masks_the_original_and_shows_the_scrubbed_value() {
        let diff = redaction_diff(
            r#"{"note":"sk-ABCDEFGH12345","keep":"same"}"#,
            r#"{"note":"<redacted>","keep":"same"}"#,
        );
        assert_eq!(
            diff,
            vec![
                "- /note: sk-*************".to_owned(),
                "+ /note: <redacted>".to_owned()
            ]
        );
        let text = redaction_diff("a\nsk-ABCDEFGH12345\nb", "a\n<redacted>\nb");
        assert_eq!(text[0], "- line 2: sk-*************");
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
            "c a n a r y . t o k e n . 9 f 8 e 7 d 6 c".to_owned(),
        ] {
            let err = s.self_check(&leaked).unwrap_err();
            assert!(matches!(err, ScrubError::Leak(_)), "{leaked}");
        }
        // The synthetic LiteLLM placeholders are allowed through.
        assert!(s.self_check(LOCAL_PLACEHOLDER).is_ok());
        assert!(s.self_check(OPENAI_PLACEHOLDER).is_ok());
    }
}
