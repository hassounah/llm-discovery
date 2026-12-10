//! Transport unit tests (S-M5): the origin gate, the key header, redirects, proxies and logging.
//!
//! Run serially: `cargo test -p llm-discovery-client --lib transport -- --test-threads=1`.

use std::fmt::{self, Write as _};
use std::net::TcpListener;
use std::process::Command;
use std::sync::{Arc, Mutex, PoisonError};

use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Metadata, Subscriber};
use wiremock::matchers::any;
use wiremock::{Mock, MockServer, ResponseTemplate};

use super::*;

const CANARY: &str = "s3cr3t-canary";
const CHILD_VAR: &str = "LLMD_CLIENT_TRANSPORT_CHILD";

fn origin_of(url: &str) -> Origin {
    Url::parse(url).expect("url").origin()
}

fn transport(url: &str, key: Option<&str>) -> Transport {
    let key = key.map(|k| ApiKey::new(k).expect("key"));
    Transport::new(origin_of(url), key.as_ref(), &ClientOptions::default()).expect("transport")
}

fn post(url: &str) -> Request<Bytes> {
    Request::builder()
        .method("POST")
        .uri(url)
        .body(Bytes::from_static(b"{}"))
        .expect("request")
}

async fn ok_server() -> MockServer {
    let server = MockServer::start().await;
    Mock::given(any())
        .respond_with(ResponseTemplate::new(200).set_body_string("hi"))
        .mount(&server)
        .await;
    server
}

async fn received(server: &MockServer) -> Vec<wiremock::Request> {
    server.received_requests().await.expect("recording is on")
}

fn assert_refused(err: &TransportError) {
    assert!(
        matches!(err, TransportError::InvalidRequest { reason } if reason == OTHER_ORIGIN),
        "{err:?}"
    );
}

// ---- The origin gate ----

#[tokio::test]
async fn a_different_scheme_is_refused_before_any_io() {
    let server = ok_server().await;
    let t = transport(&server.uri(), Some(CANARY));
    let https = server.uri().replacen("http://", "https://", 1);
    let err = t.send(post(&format!("{https}/v1/chat"))).await.unwrap_err();
    assert_refused(&err);
    assert!(received(&server).await.is_empty());
}

#[tokio::test]
async fn localhost_is_not_127_0_0_1() {
    let server = ok_server().await;
    let port = server.address().port();
    let t = transport(&server.uri(), Some(CANARY));
    let err = t
        .send(post(&format!("http://localhost:{port}/v1/chat")))
        .await
        .unwrap_err();
    assert_refused(&err);
    assert!(received(&server).await.is_empty());
}

#[tokio::test]
async fn a_different_port_is_refused_and_the_other_server_sees_nothing() {
    let (bound, other) = (ok_server().await, ok_server().await);
    let t = transport(&bound.uri(), Some(CANARY));
    for send_streaming in [false, true] {
        let req = post(&format!("{}/v1/chat", other.uri()));
        let err = if send_streaming {
            t.send_streaming(req).await
        } else {
            t.send(req).await
        }
        .unwrap_err();
        assert_refused(&err);
    }
    assert!(received(&other).await.is_empty());
    assert!(received(&bound).await.is_empty());
}

#[test]
fn an_explicit_default_port_an_upper_case_host_and_an_ipv6_origin_are_accepted() {
    let cases = [
        ("http://example.com", "http://example.com:80/v1/chat"),
        ("http://example.com:80", "http://example.com/v1/chat"),
        ("https://example.com", "https://example.com:443/x"),
        ("http://example.com", "http://EXAMPLE.com/x"),
        ("http://[::1]:8080", "http://[::1]:8080/p?q=1"),
        ("http://[::1]:8080", "http://[0:0:0:0:0:0:0:1]:8080/p"),
    ];
    for (bound, request) in cases {
        let t = transport(bound, None);
        assert!(t.prepare(post(request)).is_ok(), "{bound} vs {request}");
    }
}

#[test]
fn other_origins_and_non_absolute_uris_are_refused_by_the_gate() {
    let t = transport("http://example.com", Some(CANARY));
    for request in [
        "https://example.com/x",
        "http://example.com:81/x",
        "http://example.org/x",
        "http://sub.example.com/x",
        "http://example.com.evil.test/x",
        "/relative/path",
    ] {
        let err = t.prepare(post(request)).unwrap_err();
        assert_refused(&err);
    }
}

#[test]
fn an_opaque_origin_cannot_bind_a_transport() {
    let err = Transport::new(
        origin_of("data:text/plain,x"),
        None,
        &ClientOptions::default(),
    )
    .err()
    .expect("refused");
    assert!(matches!(err, TransportError::Setup { .. }), "{err:?}");
}

// ---- The key header ----

#[tokio::test]
async fn exactly_one_authorization_header_with_a_key_replacing_any_supplied() {
    let server = ok_server().await;
    let t = transport(&server.uri(), Some(CANARY));
    let mut req = post(&format!("{}/v1/chat", server.uri()));
    req.headers_mut()
        .insert(AUTHORIZATION, HeaderValue::from_static("Bearer other"));
    let res = t.send(req).await.expect("sent");
    assert_eq!(res.status(), 200);
    let seen = received(&server).await;
    let values: Vec<_> = seen[0].headers.get_all("authorization").iter().collect();
    assert_eq!(values.len(), 1);
    assert_eq!(values[0].as_bytes(), format!("Bearer {CANARY}").as_bytes());
}

#[tokio::test]
async fn without_a_key_no_authorization_header_is_sent() {
    let server = ok_server().await;
    let t = transport(&server.uri(), None);
    let mut req = post(&format!("{}/v1/chat", server.uri()));
    req.headers_mut()
        .insert(AUTHORIZATION, HeaderValue::from_static("Bearer smuggled"));
    t.send(req).await.expect("sent");
    let seen = received(&server).await;
    assert_eq!(seen[0].headers.get_all("authorization").iter().count(), 0);
}

#[test]
fn the_inserted_header_is_sensitive_and_the_refusal_comes_first() {
    let t = transport("http://example.com", Some(CANARY));
    let prepared = t.prepare(post("http://example.com/x")).expect("prepared");
    let value = prepared.headers().get(AUTHORIZATION).expect("header");
    assert!(value.is_sensitive());
    assert!(!format!("{value:?}").contains("canary"));
    // A refused request yields only an error: there is no request value that could carry a header.
    let err = t.prepare(post("http://example.org/x")).unwrap_err();
    assert_refused(&err);
    assert!(!format!("{err:?}{err}").contains("canary"));
}

#[tokio::test]
async fn the_configured_user_agent_is_sent() {
    let server = ok_server().await;
    let options = ClientOptions::builder()
        .user_agent("my-agent/1")
        .build()
        .expect("options");
    let t = Transport::new(origin_of(&server.uri()), None, &options).expect("transport");
    t.send(post(&format!("{}/x", server.uri())))
        .await
        .expect("sent");
    let seen = received(&server).await;
    assert_eq!(
        seen[0].headers.get("user-agent").map(HeaderValue::as_bytes),
        Some(&b"my-agent/1"[..])
    );
}

#[tokio::test]
async fn send_and_send_streaming_return_the_unread_body() {
    let server = ok_server().await;
    let t = transport(&server.uri(), None);
    assert_eq!(t.origin(), &origin_of(&server.uri()));
    for streaming in [false, true] {
        let req = post(&format!("{}/x", server.uri()));
        let res = if streaming {
            t.send_streaming(req).await
        } else {
            t.send(req).await
        }
        .expect("sent");
        assert_eq!(res.text().await.expect("body"), "hi");
    }
}

// ---- Redirects ----

#[tokio::test]
async fn a_3xx_is_a_redirect_error_that_never_carries_location() {
    let target = ok_server().await;
    let server = MockServer::start().await;
    let location = format!("{}/secret-location?token={CANARY}", target.uri());
    Mock::given(any())
        .respond_with(ResponseTemplate::new(302).insert_header("location", location.as_str()))
        .mount(&server)
        .await;
    let t = transport(&server.uri(), Some(CANARY));
    let err = t
        .send(post(&format!("{}/v1/chat", server.uri())))
        .await
        .unwrap_err();
    assert!(
        matches!(err, TransportError::Redirect { status: 302 }),
        "{err:?}"
    );
    let text = format!("{err} {err:?}");
    assert!(
        !text.contains("secret-location") && !text.contains("canary"),
        "{text}"
    );
    assert!(
        received(&target).await.is_empty(),
        "the redirect was followed"
    );
}

// ---- Errors never carry the URL ----

#[tokio::test]
async fn a_connect_failure_never_shows_the_path_or_query() {
    let port = {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        listener.local_addr().expect("addr").port()
    };
    let base = format!("http://127.0.0.1:{port}");
    let t = transport(&base, Some(CANARY));
    let err = t
        .send(post(&format!("{base}/very/secret/path?q={CANARY}")))
        .await
        .unwrap_err();
    let TransportError::Connect { reason } = &err else {
        panic!("expected Connect, got {err:?}");
    };
    for leaked in ["very", "secret", "path", "q=", CANARY, "canary"] {
        assert!(!reason.contains(leaked), "{leaked} in {reason}");
    }
    assert!(!format!("{err}").contains("secret"));
}

// ---- Logging (D31) ----

#[derive(Clone, Default)]
struct Capture(Arc<Mutex<Vec<String>>>);

struct Fields(String);

impl Visit for Fields {
    fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
        let _ = write!(self.0, "{}={value:?} ", field.name());
    }
}

impl Subscriber for Capture {
    fn enabled(&self, _: &Metadata<'_>) -> bool {
        true
    }
    fn new_span(&self, _: &Attributes<'_>) -> Id {
        Id::from_u64(1)
    }
    fn record(&self, _: &Id, _: &Record<'_>) {}
    fn record_follows_from(&self, _: &Id, _: &Id) {}
    fn event(&self, event: &Event<'_>) {
        // Only this crate's events: hyper and reqwest log at debug and trace as well.
        if !event
            .metadata()
            .target()
            .starts_with("llm_discovery_client")
        {
            return;
        }
        let mut fields = Fields(String::new());
        event.record(&mut fields);
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(format!("{} {}", event.metadata().level(), fields.0));
    }
    fn enter(&self, _: &Id) {}
    fn exit(&self, _: &Id) {}
}

#[tokio::test]
async fn the_debug_log_has_the_operation_origin_path_status_and_latency_only() {
    let capture = Capture::default();
    let _guard = tracing::subscriber::set_default(capture.clone());
    let server = ok_server().await;
    let t = transport(&server.uri(), Some(CANARY));
    let url = format!("{}/v1/chat?api_key={CANARY}&prompt=hello", server.uri());
    t.send(post(&url)).await.expect("sent");
    // A refused request does no I/O and logs nothing.
    let _ = t.send(post("http://example.org/v1/other?x=1")).await;
    let lines = capture
        .0
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone();
    assert_eq!(lines.len(), 1, "{lines:?}");
    let line = &lines[0];
    assert!(line.starts_with("DEBUG "), "{line}");
    for wanted in [
        "operation=\"send\"",
        "/v1/chat",
        "status=200",
        "latency_ms=",
        &server.uri(),
    ] {
        assert!(line.contains(wanted), "{wanted} not in {line}");
    }
    for leaked in ["api_key", "prompt", "hello", CANARY, "canary", "?"] {
        assert!(!line.contains(leaked), "{leaked} in {line}");
    }
}

// ---- Proxies (D26) ----

/// A port of the core's `proxy_variables_are_never_honoured`: every proxy variable points at a server
/// that must never be contacted, and the child process still reaches its target directly.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn proxy_variables_are_never_honoured() {
    let proxy = ok_server().await;
    let proxy_url = proxy.uri();
    let out = tokio::task::spawn_blocking(move || {
        let mut command = Command::new(std::env::current_exe().expect("current_exe"));
        command.args([
            "--exact",
            "transport::tests::proxy_child",
            "--nocapture",
            "--test-threads=1",
        ]);
        command.env(CHILD_VAR, "proxy");
        for var in [
            "HTTP_PROXY",
            "http_proxy",
            "HTTPS_PROXY",
            "https_proxy",
            "ALL_PROXY",
            "all_proxy",
        ] {
            command.env(var, &proxy_url);
        }
        command.output().expect("spawn child")
    })
    .await
    .expect("join");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success() && stdout.contains("CHILD_OK proxy"),
        "child failed.\nstdout: {stdout}\nstderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(received(&proxy).await.is_empty(), "the proxy was contacted");
}

/// Does something only when re-executed by `proxy_variables_are_never_honoured`.
#[tokio::test]
async fn proxy_child() {
    if std::env::var(CHILD_VAR).as_deref() != Ok("proxy") {
        return;
    }
    for var in ["HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"] {
        assert!(std::env::var(var).is_ok(), "{var} must be set in the child");
    }
    let target = ok_server().await;
    let t = transport(&target.uri(), None);
    let res = t
        .send(post(&format!("{}/x", target.uri())))
        .await
        .expect("a direct request");
    assert_eq!(res.status(), 200);
    assert_eq!(received(&target).await.len(), 1);
    println!("CHILD_OK proxy");
}
