//! Recorder tests against wiremock (loopback only): canaries, fail-closed, no redirects, token
//! scope.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::fs;
use std::path::{Path, PathBuf};

use wiremock::matchers::any;
use wiremock::{Mock, MockServer, Request, Respond, ResponseTemplate};
use xtask::manifest::Manifest;
use xtask::record::{Options, PROBE_PATHS, record};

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
    }
}

/// Echoes the Authorization header in a body and a header and plants the canaries.
struct Server {
    echo_hex: bool,
}

impl Respond for Server {
    fn respond(&self, req: &Request) -> ResponseTemplate {
        let auth = req
            .headers
            .get("authorization")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("none")
            .to_owned();
        let echoed = if self.echo_hex {
            auth.bytes().map(|b| format!("{b:02x}")).collect()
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

async fn start(echo_hex: bool) -> MockServer {
    let server = MockServer::start().await;
    Mock::given(any())
        .respond_with(Server { echo_hex })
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

    for secret in CANARIES.iter().chain(&[TOKEN]) {
        assert!(!text.contains(secret), "{secret} leaked into the manifest");
    }
    assert!(!text.contains("127.0.0.1"), "origin host leaked");
    assert!(!outcome.preview.contains(TOKEN));
    assert!(!outcome.report.render().contains(TOKEN));
    assert!(outcome.report.total() > 10);

    // 27 probe paths plus the per-model requests for three of the four models.
    assert_eq!(manifest.entries.len(), PROBE_PATHS.len() + 3);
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
    // The server echoes the token hex-encoded: the scrub does not know that form, the self-check
    // does.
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
    let short = opts(&server, "run1", &root, Some("short"));
    assert!(record(&short).await.unwrap_err().contains("at least"));
    assert!(server.received_requests().await.unwrap().is_empty());
    fs::remove_dir_all(&root).unwrap();
}

#[tokio::test]
async fn an_unreachable_server_is_an_error_with_nothing_written() {
    // A loopback port that was bound and then released: nothing listens on it.
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    drop(listener);
    let root = temp_dir("down");
    let err = record(&Options {
        url,
        provider: "ollama".into(),
        label: "run1".into(),
        token: Some(TOKEN.into()),
        confidence: "Confirmed".into(),
        fixtures_root: root.clone(),
    })
    .await
    .unwrap_err();
    assert!(err.contains("no request succeeded"), "{err}");
    assert!(!err.contains(TOKEN));
    assert!(fs::read_dir(&root).unwrap().next().is_none());
    fs::remove_dir_all(&root).unwrap();
}
