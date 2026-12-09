//! Recorder tests against wiremock (loopback only): canaries, fail-closed, no redirects, token
//! scope.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::fs;
use std::path::{Path, PathBuf};

use wiremock::matchers::any;
use wiremock::{Mock, MockServer, Request, Respond, ResponseTemplate};
use xtask::manifest::Manifest;
use xtask::record::{Options, is_private_host, probe_paths, record};

const TOKEN: &str = "rec-token-Q7xP2mVd91";

/// Canaries planted where a scrubber that only knows the token would miss them.
const CANARIES: &[&str] = &[
    "CANARYSK123456789",
    "CANARYHF1234567890",
    "canary.mailbox@leaky-corp.example.org",
    "10.77.88.99",
    "CANARYQUERY4455",
    "CANARYUSERPW",
    "alice-canary-home",
    "CANARYBEARER778899",
    "CANARYTEXTSECRET",
    "CANARYSERVERHDR9",
    "aa:bb:cc:11:22:33",
];

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("xtask-record-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn opts(server: &MockServer, label: &str, root: &Path, token: Option<&str>) -> Options {
    Options {
        url: server.uri(),
        provider: "ollama".into(),
        label: label.into(),
        token: token.map(str::to_owned),
        confidence: "Confirmed".into(),
        fixtures_root: root.to_path_buf(),
        allow_remote_token: false,
    }
}

/// Echoes the Authorization header in a body and a header and plants the canaries.
struct Server {
    /// Echo the credential with separators between its characters: a form the scrub does not
    /// know, which only the self-check's separator-stripped comparison catches.
    echo_separated: bool,
}

impl Respond for Server {
    fn respond(&self, req: &Request) -> ResponseTemplate {
        let auth = req
            .headers
            .get("authorization")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("none")
            .to_owned();
        let echoed = if self.echo_separated {
            auth.chars().flat_map(|c| [c, '.']).collect()
        } else {
            auth.clone()
        };
        let path = req.url.path();
        match path {
            "/" => ResponseTemplate::new(200)
                .insert_header("server", "hf_CANARYSERVERHDR9/1.0")
                .insert_header("www-authenticate", format!("Bearer realm=\"x\", hint=\"{echoed}\""))
                .set_body_raw(
                    format!(
                        "<html><body>Authorization: {echoed}<br>Bearer CANARYBEARER778899<br>\
                         token=CANARYTEXTSECRET<br>/home/alice-canary-home/models mac aa:bb:cc:11:22:33</body></html>"
                    ),
                    "text/html",
                ),
            "/api/tags" => ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "models": [{"name": "m1"}, {"name": "m2"}, {"name": "m3"}, {"name": "m4"}],
                "note": "CANARYSK123456789".replace("CANARY", "sk-CANARY"),
            })),
            "/api/show" => ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "modelfile": "x".repeat(900),
                "details": {"family": "llama"},
                "owner": "canary.mailbox@leaky-corp.example.org",
                "hf": "hf_CANARYHF1234567890",
                "ip": "10.77.88.99",
                "link": "http://bob:CANARYUSERPW@files.example.net/a?key=CANARYQUERY4455",
                "headers": {"Authorization": echoed},
                "litellm_params": {"api_base": "https://private.example.com", "api_key": "k"},
            })),
            _ => ResponseTemplate::new(404)
                .insert_header("content-type", "application/json")
                .set_body_string(format!("{{\"error\":\"not found\",\"echo\":\"{echoed}\"}}")),
        }
    }
}

async fn start(echo_separated: bool) -> MockServer {
    let server = MockServer::start().await;
    Mock::given(any())
        .respond_with(Server { echo_separated })
        .mount(&server)
        .await;
    server
}

fn read_manifest(path: &Path) -> (String, Manifest) {
    let text = fs::read_to_string(path).unwrap();
    let manifest = serde_json::from_str(&text).unwrap();
    (text, manifest)
}

#[tokio::test]
async fn manifest_contains_no_canary_and_no_token() {
    let server = start(false).await;
    let root = temp_dir("canaries");
    let outcome = record(&opts(&server, "run1", &root, Some(TOKEN)))
        .await
        .unwrap();
    let (text, manifest) = read_manifest(&outcome.manifest_path);

    for (i, secret) in CANARIES.iter().enumerate() {
        assert!(
            !text.contains(secret),
            "canary #{i} leaked into the manifest"
        );
    }
    assert!(!text.contains(TOKEN), "the token leaked into the manifest");
    assert!(!text.contains("127.0.0.1"), "origin host leaked");
    assert!(!outcome.preview.contains(TOKEN));
    assert!(!outcome.report.render().contains(TOKEN));
    assert!(outcome.report.total() > 10);

    // Every probe path plus the per-model requests for three of the four models.
    assert_eq!(manifest.entries.len(), probe_paths().unwrap().len() + 3);
    // The diff names the changed fields and never carries a canary or the token.
    let diff = outcome.diff.join("\n");
    assert!(diff.contains("GET / [body]"), "{diff}");
    for (i, secret) in CANARIES.iter().enumerate() {
        assert!(!diff.contains(secret), "canary #{i} leaked into the diff");
    }
    assert!(!diff.contains(TOKEN), "the token leaked into the diff");
    assert_eq!(manifest.expected_provider, "ollama");
    assert!(!manifest.synthetic);
    let post = manifest
        .entries
        .iter()
        .filter(|e| e.method == "POST")
        .count();
    assert_eq!(post, 3);
    let root_entry = manifest.entries.iter().find(|e| e.path == "/").unwrap();
    assert_eq!(root_entry.status, 200);
    assert!(root_entry.headers.content_type.as_deref() == Some("text/html"));
    let not_found = manifest
        .entries
        .iter()
        .find(|e| e.path == "/props")
        .unwrap();
    assert_eq!(not_found.status, 404);
    // Synthetic LiteLLM object, and the Ollama field cut to 200 characters.
    let show = manifest
        .entries
        .iter()
        .find(|e| e.path == "/api/show")
        .unwrap();
    let body: serde_json::Value = serde_json::from_str(&show.body).unwrap();
    assert_eq!(
        body["litellm_params"],
        serde_json::json!({"api_base": "https://api.openai.com/v1"})
    );
    assert_eq!(body["modelfile"].as_str().unwrap().chars().count(), 200);
    assert_eq!(body["headers"]["Authorization"], "<redacted>");
    fs::remove_dir_all(&root).unwrap();
}

#[tokio::test]
async fn the_token_is_sent_as_bearer_on_every_request_to_the_origin_only() {
    let server = start(false).await;
    let root = temp_dir("token-scope");
    record(&opts(&server, "run1", &root, Some(TOKEN)))
        .await
        .unwrap();
    let requests = server.received_requests().await.unwrap();
    assert!(!requests.is_empty());
    for request in &requests {
        let auth = request.headers.get("authorization").unwrap();
        assert_eq!(auth.to_str().unwrap(), format!("Bearer {TOKEN}"));
    }
    fs::remove_dir_all(&root).unwrap();
}

#[tokio::test]
async fn without_a_token_no_authorization_header_is_sent() {
    let server = start(false).await;
    let root = temp_dir("no-token");
    record(&opts(&server, "run1", &root, None)).await.unwrap();
    let requests = server.received_requests().await.unwrap();
    assert!(
        requests
            .iter()
            .all(|r| r.headers.get("authorization").is_none())
    );
    fs::remove_dir_all(&root).unwrap();
}

#[tokio::test]
async fn an_unscrubbable_canary_aborts_with_nothing_written() {
    // The server echoes the token with separators between characters: the scrub does not know that
    // form, the self-check does.
    let server = start(true).await;
    let root = temp_dir("unscrubbable");
    let err = record(&opts(&server, "run1", &root, Some(TOKEN)))
        .await
        .unwrap_err();
    assert!(err.contains("self-check failed"), "{err}");
    assert!(!err.contains(TOKEN));
    assert!(
        fs::read_dir(&root).unwrap().next().is_none(),
        "something was written under {}",
        root.display()
    );
    fs::remove_dir_all(&root).unwrap();
}

#[tokio::test]
async fn redirects_are_not_followed_and_the_token_never_leaves() {
    let other = MockServer::start().await;
    Mock::given(any())
        .respond_with(ResponseTemplate::new(200).set_body_string("elsewhere"))
        .mount(&other)
        .await;
    let origin = MockServer::start().await;
    Mock::given(any())
        .respond_with(ResponseTemplate::new(302).insert_header("location", other.uri()))
        .mount(&origin)
        .await;
    let root = temp_dir("redirect");
    let outcome = record(&opts(&origin, "run1", &root, Some(TOKEN)))
        .await
        .unwrap();
    let (_, manifest) = read_manifest(&outcome.manifest_path);
    assert!(manifest.entries.iter().all(|e| e.status == 302));
    assert!(other.received_requests().await.unwrap().is_empty());
    fs::remove_dir_all(&root).unwrap();
}

#[tokio::test]
async fn an_existing_label_is_refused_before_any_request() {
    let server = start(false).await;
    let root = temp_dir("exists");
    fs::create_dir_all(root.join("ollama/run1")).unwrap();
    let err = record(&opts(&server, "run1", &root, None))
        .await
        .unwrap_err();
    assert!(err.contains("already exists"), "{err}");
    assert!(server.received_requests().await.unwrap().is_empty());
    fs::remove_dir_all(&root).unwrap();
}

#[tokio::test]
async fn invalid_inputs_are_rejected_before_any_request() {
    let server = start(false).await;
    let root = temp_dir("invalid");
    let mut bad = opts(&server, "run1", &root, None);
    bad.url = "https://127.0.0.1:1".into();
    assert!(record(&bad).await.unwrap_err().contains("plain http"));
    let mut bad = opts(&server, "../escape", &root, None);
    bad.label = "../escape".into();
    assert!(record(&bad).await.unwrap_err().contains("--label"));
    let mut bad = opts(&server, "run1", &root, None);
    bad.url = "http://127.0.0.1:1\\@evil.example".into();
    assert!(record(&bad).await.unwrap_err().contains("no userinfo"));
    let short = opts(&server, "run1", &root, Some("short"));
    assert!(record(&short).await.unwrap_err().contains("at least"));
    assert!(server.received_requests().await.unwrap().is_empty());
    fs::remove_dir_all(&root).unwrap();
}

#[tokio::test]
async fn a_401_that_echoes_the_token_is_recorded_scrubbed() {
    let server = MockServer::start().await;
    Mock::given(any())
        .respond_with(|req: &Request| {
            let auth = req
                .headers
                .get("authorization")
                .and_then(|v| v.to_str().ok())
                .unwrap_or("none")
                .to_owned();
            ResponseTemplate::new(401)
                .insert_header(
                    "www-authenticate",
                    format!("Bearer realm=\"api\", error_description=\"bad {auth}\""),
                )
                .set_body_string(format!("{{\"error\":\"unauthorized\",\"got\":\"{auth}\"}}"))
        })
        .mount(&server)
        .await;
    let root = temp_dir("status-401");
    let outcome = record(&opts(&server, "run1", &root, Some(TOKEN)))
        .await
        .unwrap();
    let (text, manifest) = read_manifest(&outcome.manifest_path);
    assert!(!text.contains(TOKEN), "token leaked into the manifest");
    assert!(manifest.entries.iter().all(|e| e.status == 401));
    let challenge = manifest
        .entries
        .iter()
        .find_map(|e| e.headers.www_authenticate.clone())
        .expect("a www-authenticate header was recorded");
    assert!(challenge.starts_with("Bearer"), "{challenge}");
    fs::remove_dir_all(&root).unwrap();
}

#[tokio::test]
async fn repeated_www_authenticate_lines_are_recorded_joined_with_a_comma() {
    let server = MockServer::start().await;
    Mock::given(any())
        .respond_with(
            ResponseTemplate::new(401)
                .append_header("www-authenticate", "Basic realm=\"one\"")
                .append_header("www-authenticate", "Bearer realm=\"two\"")
                .set_body_string("no"),
        )
        .mount(&server)
        .await;
    let root = temp_dir("multi-auth");
    let outcome = record(&opts(&server, "run1", &root, None)).await.unwrap();
    let (_, manifest) = read_manifest(&outcome.manifest_path);
    let challenge = manifest
        .entries
        .iter()
        .find_map(|e| e.headers.www_authenticate.clone())
        .expect("a www-authenticate header was recorded");
    assert_eq!(challenge, "Basic realm=\"one\", Bearer realm=\"two\"");
    fs::remove_dir_all(&root).unwrap();
}

#[tokio::test]
async fn a_stale_temp_file_gets_a_clear_error_and_is_left_alone() {
    let server = start(false).await;
    let root = temp_dir("stale-tmp");
    let dir = root.join("ollama").join("run1");
    fs::create_dir_all(&dir).unwrap();
    let stale = dir.join("manifest.json.tmp");
    fs::write(&stale, "partial").unwrap();
    let err = record(&opts(&server, "run1", &root, None))
        .await
        .unwrap_err();
    assert!(err.contains("manifest.json.tmp"), "{err}");
    assert!(err.contains("interrupted"), "{err}");
    assert!(err.contains("delete"), "{err}");
    assert_eq!(fs::read_to_string(&stale).unwrap(), "partial");
    assert!(server.received_requests().await.unwrap().is_empty());
    fs::remove_dir_all(&root).unwrap();
}

#[tokio::test]
async fn windows_reserved_names_and_unknown_confidence_are_rejected() {
    let server = start(false).await;
    let root = temp_dir("reserved");
    for label in ["con", "nul.v1", "com1", "lpt9", "aux"] {
        let mut bad = opts(&server, label, &root, None);
        bad.label = label.into();
        assert!(
            record(&bad).await.unwrap_err().contains("--label"),
            "{label} accepted"
        );
    }
    let mut bad = opts(&server, "run1", &root, None);
    bad.confidence = "Certain".into();
    assert!(record(&bad).await.unwrap_err().contains("--confidence"));
    assert!(server.received_requests().await.unwrap().is_empty());
    fs::remove_dir_all(&root).unwrap();
}

#[tokio::test]
async fn the_token_is_refused_for_a_remote_origin_before_any_request() {
    let root = temp_dir("remote-token");
    let mut remote = Options {
        url: "http://models.example.org:11434".into(),
        provider: "ollama".into(),
        label: "run1".into(),
        token: Some(TOKEN.into()),
        confidence: "Confirmed".into(),
        fixtures_root: root.clone(),
        allow_remote_token: false,
    };
    let err = record(&remote).await.unwrap_err();
    assert!(err.contains("--allow-remote-token"), "{err}");
    assert!(!err.contains(TOKEN));
    for url in [
        "http://8.8.8.8:1",
        "http://172.32.0.1:1",
        "http://[2001:db8::1]:1",
    ] {
        remote.url = url.into();
        assert!(
            record(&remote)
                .await
                .unwrap_err()
                .contains("--allow-remote-token"),
            "{url}"
        );
    }
    assert!(fs::read_dir(&root).unwrap().next().is_none());
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn private_and_loopback_hosts_are_exactly_those_allowed_a_token() {
    for host in [
        "localhost",
        "LOCALHOST",
        "127.0.0.1",
        "10.1.2.3",
        "172.16.0.1",
        "172.31.255.1",
        "192.168.1.1",
        "::1",
        "fd00::1",
        "fe80::1",
    ] {
        assert!(is_private_host(host), "{host}");
    }
    for host in [
        "8.8.8.8",
        "172.15.0.1",
        "172.32.0.1",
        "11.0.0.1",
        "2001:db8::1",
        "example.org",
        "localhost.example.org",
        "100.64.0.1",
    ] {
        assert!(!is_private_host(host), "{host}");
    }
}

#[tokio::test]
async fn per_model_get_paths_are_recorded_with_percent_encoded_ids() {
    let server = MockServer::start().await;
    Mock::given(wiremock::matchers::path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "data": [{"id": "org/model one"}, {"id": "plain"}]
        })))
        .mount(&server)
        .await;
    Mock::given(wiremock::matchers::path("/api/v0/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "data": [{"id": "lm-model"}]
        })))
        .mount(&server)
        .await;
    let root = temp_dir("per-model");
    let outcome = record(&opts(&server, "run1", &root, None)).await.unwrap();
    let (_, manifest) = read_manifest(&outcome.manifest_path);
    let paths: Vec<&str> = manifest.entries.iter().map(|e| e.path.as_str()).collect();
    for expected in [
        "/v1/models/org%2Fmodel%20one",
        "/v1/models/plain",
        "/api/v0/models/lm-model",
    ] {
        assert!(paths.contains(&expected), "{expected} not in {paths:?}");
    }
    fs::remove_dir_all(&root).unwrap();
}

/// Every GET path the built-in provider definitions (TRD 3.4, implemented in `builtin.rs`) request:
/// the first argument of `Check::get`, `Request::get`, `ValueSource::get` and the SGLang
/// `model_info` helper, and the `ModelListSpec::openai` path. Read from the source so the list
/// cannot drift from the definitions; the per-model POST paths are covered by `PER_MODEL`.
fn builtin_get_paths() -> std::collections::BTreeSet<String> {
    let source = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../crates/llm-discovery/src/provider/builtin.rs");
    let text = fs::read_to_string(&source).unwrap();
    let re = regex::Regex::new(
        r#"(?s)(?:(?:Check|Request|ValueSource)::get|ModelListSpec::openai|model_info)\(\s*(?:[A-Za-z_:]+,\s*)?"(/[^"]*)""#,
    )
    .unwrap();
    re.captures_iter(&text).map(|c| c[1].to_owned()).collect()
}

#[test]
fn probe_paths_cover_every_builtin_get_path() {
    let paths = builtin_get_paths();
    // Guards the extraction itself: a regex that stops matching must not pass vacuously.
    assert!(
        paths.len() >= 25,
        "only {} paths extracted: {paths:?}",
        paths.len()
    );
    for must in ["/api/tags", "/get_model_info", "/.well-known/serviceinfo"] {
        assert!(paths.contains(must), "{must} not extracted: {paths:?}");
    }
    // The recorder's paths come from the built-in definitions, so the scrape above is an
    // independent check on that derivation: it must find every path the source mentions.
    let recorded = xtask::record::probe_paths().unwrap();
    for path in &paths {
        assert!(
            recorded.iter().any(|r| r == path),
            "{path} missing from the recorder's paths"
        );
    }
}

#[tokio::test]
async fn an_unreachable_server_is_an_error_with_nothing_written() {
    // A loopback listener kept bound for the whole test, so no parallel test can be handed its port,
    // that closes every connection without answering: no request can succeed.
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            drop(stream);
        }
    });
    let root = temp_dir("down");
    let err = record(&Options {
        url,
        provider: "ollama".into(),
        label: "run1".into(),
        token: Some(TOKEN.into()),
        confidence: "Confirmed".into(),
        fixtures_root: root.clone(),
        allow_remote_token: false,
    })
    .await
    .unwrap_err();
    assert!(err.contains("no request succeeded"), "{err}");
    assert!(!err.contains(TOKEN));
    assert!(fs::read_dir(&root).unwrap().next().is_none());
    fs::remove_dir_all(&root).unwrap();
}
