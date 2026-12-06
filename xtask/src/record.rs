//! `cargo xtask record`: records a real server's responses into a scrubbed fixture manifest
//! (TRD 7.5). Plain http only, no redirects, no proxy; the token (if any) goes only to the recorded
//! origin. Nothing is written unless the scrubber's self-check passes.

use std::fmt;
use std::fs;
use std::io::Write;
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use regex::Regex;
use reqwest::redirect::Policy;
use serde_json::{Value, json};

use crate::docs;
use crate::manifest::{Entry, Headers, Manifest};
use crate::scrub::{Report, Scrubber, encode_segment, redaction_diff};

/// The most bytes read from one response before scrubbing.
const MAX_READ_BYTES: usize = 1024 * 1024;
/// The most models whose per-model requests are recorded.
const MAX_PER_MODEL: usize = 3;

/// Paths the TRD documents (3.4) that no built-in rule requests today. The recorder still records
/// them, so the evidence is there when a rule or an alias needs it (for example the unverified
/// LocalAI `/v1/models/capabilities`, TRD open item). Everything else comes from the built-in
/// definitions through [`docs::probe_paths`]. A test fails when a built-in starts using one of
/// these, so the list cannot go stale.
pub const EVIDENCE_PATHS: &[&str] = &[
    "/api/v1/model",
    "/healthz",
    "/v1/health",
    "/v1/model/list",
    "/v1/models/capabilities",
];

/// Every GET path the recorder fetches: the paths the built-in definitions request, `/`, and the
/// [`EVIDENCE_PATHS`], sorted and unique.
///
/// # Errors
///
/// Returns a message when a built-in definition cannot be read.
pub fn probe_paths() -> Result<Vec<String>, String> {
    let mut paths: std::collections::BTreeSet<String> = docs::probe_paths()?.into_iter().collect();
    paths.extend(EVIDENCE_PATHS.iter().map(|p| (*p).to_owned()));
    Ok(paths.into_iter().collect())
}

/// One request made per listed model, for at most three models.
struct PerModel {
    /// The list path whose response names the models.
    list_path: &'static str,
    /// JSON pointer to the array of models in that response.
    pointer: &'static str,
    /// The field of each item holding the model id.
    field: &'static str,
    /// `GET` or `POST`.
    method: &'static str,
    /// The request path, with `{model}` replaced by the percent-encoded id.
    path: &'static str,
    /// For `POST`, the JSON body has this field set to the model id.
    body_field: Option<&'static str>,
}

/// The per-model requests of TRD 3.4: Ollama `POST /api/show`, LM Studio `GET /api/v0/models/{m}`
/// and Xinference `GET /v1/models/{uid}`.
const PER_MODEL: &[PerModel] = &[
    PerModel {
        list_path: "/api/tags",
        pointer: "/models",
        field: "name",
        method: "POST",
        path: "/api/show",
        body_field: Some("model"),
    },
    PerModel {
        list_path: "/api/v0/models",
        pointer: "/data",
        field: "id",
        method: "GET",
        path: "/api/v0/models/{model}",
        body_field: None,
    },
    PerModel {
        list_path: "/v1/models",
        pointer: "/data",
        field: "id",
        method: "GET",
        path: "/v1/models/{model}",
        body_field: None,
    },
];

/// What to record.
#[derive(Clone)]
pub struct Options {
    /// The server, `http://HOST:PORT`.
    pub url: String,
    /// The provider id the fixture must identify as.
    pub provider: String,
    /// The fixture label, a directory name.
    pub label: String,
    /// The credential to send, if the server needs one.
    pub token: Option<String>,
    /// The `expected_confidence` to write.
    pub confidence: String,
    /// The fixtures directory, `crates/llm-discovery/tests/fixtures`.
    pub fixtures_root: PathBuf,
    /// Send the token to an origin that is not loopback or private (`--allow-remote-token`).
    pub allow_remote_token: bool,
}

impl fmt::Debug for Options {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Options")
            .field("url", &self.url)
            .field("provider", &self.provider)
            .field("label", &self.label)
            .field("token", &self.token.as_ref().map(|_| "<redacted>"))
            .field("confidence", &self.confidence)
            .field("fixtures_root", &self.fixtures_root)
            .field("allow_remote_token", &self.allow_remote_token)
            .finish()
    }
}

/// The result of a recording that was written.
#[derive(Debug)]
pub struct Outcome {
    /// Where the manifest went.
    pub manifest_path: PathBuf,
    /// How many entries it holds.
    pub entries: usize,
    /// What the scrubber changed, as counts.
    pub report: Report,
    /// A review aid: every placeholder with a little context. Contains no redacted value.
    pub preview: String,
    /// What the scrub changed, field by field: originals masked, scrubbed text in clear.
    pub diff: Vec<String>,
}

struct Origin {
    base: String,
    host: String,
    authority: String,
}

fn parse_origin(url: &str) -> Result<Origin, String> {
    let rest = url
        .strip_prefix("http://")
        .ok_or("the recorder is plain http only: the URL must start with http://")?;
    let (authority, path) = rest.split_once('/').map_or((rest, ""), |(a, p)| (a, p));
    if authority.is_empty() || authority.contains(['@', '?', '#', ' ', '\\']) || !path.is_empty() {
        return Err("the URL must be http://HOST[:PORT] with no userinfo, path or query".into());
    }
    let host = if let Some(stripped) = authority.strip_prefix('[') {
        stripped.split(']').next().unwrap_or_default()
    } else {
        authority.split(':').next().unwrap_or_default()
    };
    if host.is_empty() {
        return Err("the URL has no host".into());
    }
    Ok(Origin {
        base: format!("http://{authority}"),
        host: host.to_owned(),
        authority: authority.to_owned(),
    })
}

/// Device names Windows refuses as a file or directory name, with or without an extension.
fn is_windows_reserved(value: &str) -> bool {
    let stem = value.split('.').next().unwrap_or_default();
    matches!(stem, "con" | "prn" | "aux" | "nul")
        || ["com", "lpt"].iter().any(|prefix| {
            stem.strip_prefix(prefix)
                .is_some_and(|n| n.len() == 1 && n.as_bytes()[0].is_ascii_digit() && n != "0")
        })
}

/// The values `--confidence` accepts: the `Confidence` variants a fixture can expect.
const CONFIDENCES: [&str; 4] = ["Confirmed", "Probable", "PortGuess", "Unidentified"];

fn valid_name(value: &str, allow_dot: bool) -> bool {
    !value.is_empty()
        && value.len() <= 64
        && !value.starts_with('.')
        && !is_windows_reserved(value)
        && value.bytes().all(|b| {
            b.is_ascii_lowercase()
                || b.is_ascii_digit()
                || b == b'-'
                || b == b'_'
                || (allow_dot && b == b'.')
        })
}

/// Validates the options before any request is made.
fn validate(opts: &Options) -> Result<Origin, String> {
    if !valid_name(&opts.provider, false) {
        return Err("--provider must be lowercase letters, digits, `-` or `_`".into());
    }
    if !valid_name(&opts.label, true) {
        return Err("--label must be lowercase letters, digits, `-`, `_` or `.`".into());
    }
    if !CONFIDENCES.contains(&opts.confidence.as_str()) {
        return Err(format!(
            "--confidence must be one of {}",
            CONFIDENCES.join(", ")
        ));
    }
    let origin = parse_origin(&opts.url)?;
    if opts.token.is_some() && !opts.allow_remote_token && !is_private_host(&origin.host) {
        return Err(
            "refusing to send the token to an origin that is not loopback or private; pass \
             --allow-remote-token to override"
                .into(),
        );
    }
    Ok(origin)
}

/// True for `localhost`, loopback, RFC 1918 and IPv6 unique-local or link-local addresses. A host
/// name other than `localhost` cannot be checked and is not private.
#[must_use]
pub fn is_private_host(host: &str) -> bool {
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    match host.parse::<IpAddr>() {
        Ok(IpAddr::V4(ip)) => ip.is_loopback() || ip.is_private(),
        Ok(IpAddr::V6(ip)) => {
            let first = ip.segments()[0];
            ip.is_loopback() || first & 0xfe00 == 0xfc00 || first & 0xffc0 == 0xfe80
        }
        Err(_) => false,
    }
}

/// A response, reduced to what the manifest keeps.
struct Raw {
    status: u16,
    headers: Headers,
    body: String,
}

async fn fetch(
    client: &reqwest::Client,
    origin: &Origin,
    method: &str,
    path: &str,
    body: Option<&str>,
    token: Option<&str>,
) -> Result<Raw, String> {
    let url = format!("{}{path}", origin.base);
    let mut request = match method {
        "POST" => client
            .post(&url)
            .header("content-type", "application/json")
            .body(body.unwrap_or_default().to_owned()),
        _ => client.get(&url),
    };
    if let Some(token) = token {
        request = request.bearer_auth(token);
    }
    let mut response = request
        .send()
        .await
        .map_err(|e| format!("{method} {path}: {}", describe(&e)))?;
    let header = |name: &str| {
        response
            .headers()
            .get_all(name)
            .iter()
            .map(|v| String::from_utf8_lossy(v.as_bytes()).into_owned())
            .reduce(|a, b| format!("{a}, {b}"))
    };
    let headers = Headers {
        server: header("server"),
        content_type: header("content-type"),
        www_authenticate: header("www-authenticate"),
    };
    let status = response.status().as_u16();
    let mut bytes = Vec::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|e| format!("{method} {path}: {}", describe(&e)))?
    {
        bytes.extend_from_slice(&chunk);
        if bytes.len() >= MAX_READ_BYTES {
            bytes.truncate(MAX_READ_BYTES);
            break;
        }
    }
    Ok(Raw {
        status,
        headers,
        body: String::from_utf8_lossy(&bytes).into_owned(),
    })
}

/// An error description that cannot carry the URL or any header.
fn describe(error: &reqwest::Error) -> &'static str {
    if error.is_timeout() {
        "timed out"
    } else if error.is_connect() {
        "connection failed"
    } else if error.is_redirect() {
        "redirect refused"
    } else {
        "request failed"
    }
}

fn model_names(list_body: &str, pointer: &str, field: &str) -> Vec<String> {
    let Ok(value) = serde_json::from_str::<Value>(list_body) else {
        return Vec::new();
    };
    value
        .pointer(pointer)
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|m| m.get(field).and_then(Value::as_str))
        .take(MAX_PER_MODEL)
        .map(str::to_owned)
        .collect()
}

/// `YYYY-MM-DDTHH:MM:SSZ` for a Unix time, without a date crate.
#[must_use]
pub fn rfc3339(secs: u64) -> String {
    let days = i64::try_from(secs / 86_400).unwrap_or(0);
    let rem = secs % 86_400;
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        rem / 3_600,
        rem % 3_600 / 60,
        rem % 60
    )
}

fn now_rfc3339() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    rfc3339(secs)
}

/// A TLS config with no trust roots and the ring provider. Never used (the recorder refuses https
/// URLs); it exists so the client builds whether or not the rustls feature is unified on.
fn tls_config() -> Result<rustls::ClientConfig, String> {
    #[allow(deprecated)]
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let builder = rustls::ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|_| "could not build the TLS config".to_owned())?;
    Ok(builder
        .with_root_certificates(rustls::RootCertStore::empty())
        .with_no_client_auth())
}

fn build_client() -> Result<reqwest::Client, String> {
    reqwest::Client::builder()
        .tls_backend_preconfigured(tls_config()?)
        .redirect(Policy::none())
        .no_proxy()
        .connect_timeout(Duration::from_secs(5))
        .timeout(Duration::from_secs(15))
        .user_agent("llm-discovery-xtask-recorder")
        .build()
        .map_err(|_| "could not build the http client".to_owned())
}

/// Collects the masked diff of one field under a `METHOD path field` label.
fn note(diff: &mut Vec<String>, label: &str, before: &str, after: &str) {
    for line in redaction_diff(before, after) {
        diff.push(format!("{label} {line}"));
    }
}

fn scrub_entry(
    scrubber: &Scrubber,
    (method, path, req_body): (&str, &str, Option<&str>),
    raw: Raw,
    report: &mut Report,
    diff: &mut Vec<String>,
) -> Entry {
    let label = format!("{method} {path}");
    let mut header = |name: &str, value: Option<String>| {
        value.map(|v| {
            let out = scrubber.scrub_header(&v, report);
            note(diff, &format!("{label} [{name}]"), &v, &out);
            out
        })
    };
    let headers = Headers {
        server: header("server", raw.headers.server),
        content_type: header("content-type", raw.headers.content_type),
        www_authenticate: header("www-authenticate", raw.headers.www_authenticate),
    };
    let body = scrubber.scrub_body(&raw.body, report);
    note(diff, &format!("{label} [body]"), &raw.body, &body);
    Entry {
        method: method.to_owned(),
        path: scrubber.scrub_request(path, report),
        req_body: req_body.map(|b| scrubber.scrub_request(b, report)),
        status: raw.status,
        headers,
        body,
    }
}

/// The requests to make for each model named by a list response.
fn per_model_requests(list_path: &str, list_body: &str) -> Vec<(&'static PerModel, String)> {
    let mut out = Vec::new();
    for spec in PER_MODEL.iter().filter(|s| s.list_path == list_path) {
        for name in model_names(list_body, spec.pointer, spec.field) {
            out.push((spec, name));
        }
    }
    out
}

/// Records, scrubs, self-checks and writes the manifest.
///
/// # Errors
///
/// Returns a message (never containing a response body or the token) when the options are invalid,
/// the target directory exists, the server cannot be reached, or the self-check finds a leak. In
/// every error case nothing is written.
pub async fn record(opts: &Options) -> Result<Outcome, String> {
    let origin = validate(opts)?;
    let dir = opts.fixtures_root.join(&opts.provider).join(&opts.label);
    let manifest_path = dir.join("manifest.json");
    if dir.exists() {
        let stale = manifest_path.with_extension("json.tmp");
        if stale.exists() && !manifest_path.exists() {
            return Err(format!(
                "{} holds {}, left by an interrupted recording; check it and delete the directory, \
                 or choose a new --label",
                dir.display(),
                stale.display()
            ));
        }
        return Err(format!(
            "{} already exists; choose a new --label",
            dir.display()
        ));
    }
    let scrubber = Scrubber::new(
        opts.token.as_deref(),
        &[origin.authority.as_str(), origin.host.as_str()],
    )
    .map_err(|e| e.to_string())?;
    let client = build_client()?;
    let token = opts.token.as_deref();
    let mut report = Report::default();
    let mut entries = Vec::new();
    let mut diff = Vec::new();
    let mut per_model_inputs: Vec<(&PerModel, String)> = Vec::new();
    let mut skipped = Vec::new();

    for path in &probe_paths()? {
        match fetch(&client, &origin, "GET", path, None, token).await {
            Ok(raw) => {
                per_model_inputs.extend(per_model_requests(path, &raw.body));
                let request = ("GET", path.as_str(), None);
                entries.push(scrub_entry(&scrubber, request, raw, &mut report, &mut diff));
            }
            Err(e) => skipped.push(e),
        }
    }
    for (spec, name) in per_model_inputs {
        let path = spec.path.replace("{model}", &encode_segment(&name));
        let body = spec
            .body_field
            .map(|field| json!({ field: name }).to_string());
        match fetch(&client, &origin, spec.method, &path, body.as_deref(), token).await {
            Ok(raw) => {
                let request = (spec.method, path.as_str(), body.as_deref());
                entries.push(scrub_entry(&scrubber, request, raw, &mut report, &mut diff));
            }
            Err(e) => skipped.push(e),
        }
    }
    if entries.is_empty() {
        return Err(format!(
            "no request succeeded ({})",
            skipped.first().map_or("none made", String::as_str)
        ));
    }

    let manifest = Manifest {
        expected_provider: opts.provider.clone(),
        expected_confidence: opts.confidence.clone(),
        synthetic: false,
        recorded_at: now_rfc3339(),
        entries,
    };
    let text = serde_json::to_string_pretty(&manifest)
        .map_err(|_| "could not serialize the manifest".to_owned())?;
    scrubber
        .self_check_manifest(&manifest, &text)
        .map_err(|e| e.to_string())?;
    write_manifest(&dir, &manifest_path, &text)?;
    Ok(Outcome {
        manifest_path,
        entries: manifest.entries.len(),
        preview: preview(&manifest),
        diff,
        report,
    })
}

fn write_manifest(dir: &Path, path: &Path, text: &str) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    let tmp = path.with_extension("json.tmp");
    // `create_new` refuses a leftover or planted temp file instead of writing through it, and the
    // data is on disk before the rename publishes it.
    let opened = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp);
    if let Err(e) = &opened
        && e.kind() == std::io::ErrorKind::AlreadyExists
    {
        // Not ours to delete: it may come from an interrupted run, or be planted. Say so and stop.
        return Err(format!(
            "{} already exists, left by an interrupted recording; check it and delete it, then run again",
            tmp.display()
        ));
    }
    let result = opened
        .and_then(|mut file| {
            file.write_all(format!("{text}\n").as_bytes())?;
            file.sync_all()
        })
        .and_then(|()| fs::rename(&tmp, path));
    if let Err(e) = result {
        // Leave nothing behind.
        let _ = fs::remove_file(&tmp);
        let _ = fs::remove_dir(dir);
        return Err(format!("cannot write {}: {e}", path.display()));
    }
    Ok(())
}

/// Every placeholder in the manifest with 30 characters of context either side. Only scrubbed
/// text appears here.
fn preview(manifest: &Manifest) -> String {
    let Ok(marker) = Regex::new(r"<(?:redacted|host|ip|ipv6|mac|email|path)>") else {
        return String::new();
    };
    let mut out = String::new();
    for entry in &manifest.entries {
        let fields = [
            ("body", entry.body.as_str()),
            (
                "server",
                entry.headers.server.as_deref().unwrap_or_default(),
            ),
            (
                "www-authenticate",
                entry
                    .headers
                    .www_authenticate
                    .as_deref()
                    .unwrap_or_default(),
            ),
        ];
        for (name, text) in fields {
            for m in marker.find_iter(text).take(5) {
                let start = floor_boundary(text, m.start().saturating_sub(30));
                let end = ceil_boundary(text, (m.end() + 30).min(text.len()));
                out.push_str(&format!(
                    "{} {} {name}: ...{}...\n",
                    entry.method,
                    entry.path,
                    &text[start..end]
                ));
            }
        }
    }
    out
}

fn floor_boundary(text: &str, mut idx: usize) -> usize {
    while !text.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn ceil_boundary(text: &str, mut idx: usize) -> usize {
    while !text.is_char_boundary(idx) {
        idx += 1;
    }
    idx
}

/// Parses `record` arguments and runs the recording on a small runtime.
///
/// # Errors
///
/// Returns a usage or recording error message.
pub fn run(args: &[String], fixtures_root: &Path) -> Result<Vec<String>, String> {
    let mut url = None;
    let mut provider = None;
    let mut label = None;
    let mut token_env = None;
    let mut confidence = "Confirmed".to_owned();
    let mut allow_remote_token = false;
    let mut iter = args.iter();
    while let Some(flag) = iter.next() {
        if flag == "--allow-remote-token" {
            allow_remote_token = true;
            continue;
        }
        let value = iter
            .next()
            .ok_or_else(|| format!("{flag} needs a value"))?
            .clone();
        match flag.as_str() {
            "--url" => url = Some(value),
            "--provider" => provider = Some(value),
            "--label" => label = Some(value),
            "--token-env" => token_env = Some(value),
            "--confidence" => confidence = value,
            other => return Err(format!("unknown option {other}")),
        }
    }
    let token = match token_env {
        Some(var) => Some(
            std::env::var(&var).map_err(|_| format!("environment variable {var} is not set"))?,
        ),
        None => None,
    };
    let opts = Options {
        url: url.ok_or("--url is required")?,
        provider: provider.ok_or("--provider is required")?,
        label: label.ok_or("--label is required")?,
        token,
        confidence,
        fixtures_root: fixtures_root.to_path_buf(),
        allow_remote_token,
    };
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .map_err(|e| format!("cannot start the runtime: {e}"))?;
    let outcome = runtime.block_on(record(&opts))?;
    let mut lines = vec![
        format!(
            "recorded {} entries to {}",
            outcome.entries,
            outcome.manifest_path.display()
        ),
        "redaction summary:".to_owned(),
        outcome.report.render(),
        "redaction diff (originals masked after two characters):".to_owned(),
        outcome.diff.join("\n"),
        "placeholders in the manifest (review the whole file before committing):".to_owned(),
        outcome.preview,
        format!(
            "set expected_confidence in the manifest if it is not {}",
            opts.confidence
        ),
    ];
    lines.retain(|l| !l.is_empty());
    Ok(lines)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rfc3339_known_dates() {
        assert_eq!(rfc3339(0), "1970-01-01T00:00:00Z");
        assert_eq!(rfc3339(951_782_400), "2000-02-29T00:00:00Z");
        assert_eq!(rfc3339(1_796_463_600), "2026-12-05T09:40:00Z");
    }

    #[test]
    fn origin_must_be_plain_http_without_userinfo_or_path() {
        assert!(parse_origin("http://127.0.0.1:11434").is_ok());
        assert!(parse_origin("http://127.0.0.1:11434/").is_ok());
        assert_eq!(parse_origin("http://[::1]:80").unwrap().host, "::1");
        for bad in [
            "https://127.0.0.1",
            "http://user:pw@host",
            "http://host/path",
            "http://host?x=1",
            "http://",
            "host:80",
        ] {
            assert!(parse_origin(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn names_are_directory_safe() {
        assert!(valid_name("ollama", false));
        assert!(valid_name("v0.5.1-cpu", true));
        for bad in ["", "../x", "A", "a/b", ".hidden", "a b"] {
            assert!(!valid_name(bad, true), "{bad}");
        }
        assert!(!valid_name("a.b", false));
    }

    #[test]
    fn options_debug_hides_the_token() {
        let opts = Options {
            url: "http://h:1".into(),
            provider: "p".into(),
            label: "l".into(),
            token: Some("super-secret-token".into()),
            confidence: "Confirmed".into(),
            fixtures_root: PathBuf::from("x"),
            allow_remote_token: false,
        };
        assert!(!format!("{opts:?}").contains("super-secret"));
    }

    #[test]
    fn model_names_take_at_most_three() {
        let body = r#"{"models":[{"name":"a"},{"name":"b"},{"name":"c"},{"name":"d"}]}"#;
        assert_eq!(model_names(body, "/models", "name"), ["a", "b", "c"]);
        assert!(model_names("not json", "/models", "name").is_empty());
    }

    #[test]
    fn probe_paths_are_unique_and_absolute() {
        let mut seen = std::collections::BTreeSet::new();
        for p in probe_paths().unwrap() {
            assert!(p.starts_with('/'), "{p}");
            assert!(seen.insert(p.clone()), "duplicate {p}");
        }
    }

    #[test]
    fn evidence_paths_are_not_requested_by_any_built_in() {
        // When a built-in starts to use one, it comes from the definitions and leaves this list.
        let derived = docs::probe_paths().unwrap();
        for path in EVIDENCE_PATHS {
            assert!(
                !derived.iter().any(|d| d == path),
                "{path} is now a built-in path"
            );
        }
        let all = probe_paths().unwrap();
        assert_eq!(all.len(), derived.len() + EVIDENCE_PATHS.len());
    }
}
