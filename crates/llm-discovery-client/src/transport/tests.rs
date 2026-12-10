//! Transport unit tests (S-M5): the origin gate, the key header, redirects, proxies and logging.
//!
//! Run serially: `cargo test -p llm-discovery-client --lib transport -- --test-threads=1`.

use std::fmt::{self, Write as _};
use std::future::Future;
use std::process::Command;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::time::sleep;

use futures_util::StreamExt;
use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Metadata, Subscriber};
use wiremock::matchers::any;
use wiremock::{Mock, MockServer, ResponseTemplate};

use super::timers::{ERROR_BODY_BYTES, MAX_LINE_BYTES};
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
            t.send_streaming(req).await.unwrap_err()
        } else {
            t.send(req).await.unwrap_err()
        };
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
    assert_eq!(res.status, 200);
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
    let req = post(&format!("{}/x", server.uri()));
    let res = t.send(req).await.expect("sent");
    assert_eq!(res.body.bytes().await.expect("body"), "hi");
    let req = post(&format!("{}/x", server.uri()));
    let mut res = t.send_streaming(req).await.expect("sent");
    let mut body = Vec::new();
    while let Some(chunk) = res.stream.next().await {
        body.extend_from_slice(&chunk.expect("chunk"));
    }
    assert_eq!(body, b"hi");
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
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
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

/// Runs the logging checks in a fresh process: tracing caches a callsite's interest globally, so in a
/// shared test process another test that sends first (with no subscriber) can leave this callsite
/// disabled and the capture would see nothing.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_debug_log_has_the_operation_origin_path_status_and_latency_only() {
    let out = tokio::task::spawn_blocking(|| {
        Command::new(std::env::current_exe().expect("current_exe"))
            .args([
                "--exact",
                "transport::tests::debug_log_child",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CHILD_VAR, "log")
            .output()
            .expect("spawn child")
    })
    .await
    .expect("join");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success() && stdout.contains("CHILD_OK log"),
        "child failed.\nstdout: {stdout}\nstderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// Does something only when re-executed by the test above.
#[tokio::test]
async fn debug_log_child() {
    if std::env::var(CHILD_VAR).as_deref() != Ok("log") {
        return;
    }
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
    println!("CHILD_OK log");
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
    assert_eq!(res.status, 200);
    assert_eq!(received(&target).await.len(), 1);
    println!("CHILD_OK proxy");
}

// ---- Timers, limits and TLS (step 2.2-ii) ----
//
// The servers below are raw sockets, so a test can delay the headers, withhold the body or drip chunks.
// Options are scaled down with at least 5x margins.

const MS: Duration = Duration::from_millis(1);

fn opts(
    f: impl FnOnce(crate::options::ClientOptionsBuilder) -> crate::options::ClientOptionsBuilder,
) -> ClientOptions {
    f(ClientOptions::builder()).build().expect("options")
}

async fn read_head<S: AsyncRead + Unpin>(stream: &mut S) -> Vec<u8> {
    let mut head = Vec::new();
    let mut byte = [0_u8; 1];
    while !head.ends_with(b"\r\n\r\n") {
        if stream.read(&mut byte).await.unwrap_or(0) == 0 {
            break;
        }
        head.push(byte[0]);
    }
    // The request body is two bytes (`{}`); read it so the client is never reset mid-write.
    let mut body = [0_u8; 2];
    let _ = stream.read_exact(&mut body).await;
    head
}

/// Starts a socket server running `script` for every connection; returns its `http://` origin text.
async fn raw_server<F, Fut>(script: F) -> String
where
    F: Fn(TcpStream) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = ()> + Send + 'static,
{
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let url = format!("http://{}", listener.local_addr().expect("addr"));
    tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                return;
            };
            tokio::spawn(script(stream));
        }
    });
    url
}

fn chunked(data: &[u8]) -> Vec<u8> {
    let mut out = format!("{:x}\r\n", data.len()).into_bytes();
    out.extend_from_slice(data);
    out.extend_from_slice(b"\r\n");
    out
}

const CHUNKED_200: &[u8] = b"HTTP/1.1 200 OK\r\ntransfer-encoding: chunked\r\n\r\n";

async fn get(t: &Transport, base: &str) -> Result<Reply, TransportError> {
    t.send(post(&format!("{base}/x"))).await
}

async fn get_stream(t: &Transport, base: &str) -> Result<StreamReply, TransportError> {
    t.send_streaming(post(&format!("{base}/x"))).await
}

async fn drain(mut reply: StreamReply) -> Result<Vec<u8>, TransportError> {
    let mut body = Vec::new();
    while let Some(chunk) = reply.stream.next().await {
        body.extend_from_slice(&chunk?);
    }
    Ok(body)
}

fn is_stalled(err: &TransportError, wanted: Phase) -> bool {
    matches!(err, TransportError::Stalled { phase, .. } if *phase == wanted)
}

#[tokio::test]
async fn a_first_byte_just_under_the_limit_succeeds_and_over_it_stalls() {
    let slow = |delay: Duration| {
        move |mut s: TcpStream| async move {
            read_head(&mut s).await;
            sleep(delay).await;
            let _ = s
                .write_all(b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\n\r\nhi")
                .await;
        }
    };
    let options = opts(|b| b.first_byte_timeout(Some(1000 * MS)));
    let under = raw_server(slow(200 * MS)).await;
    let t = Transport::new(origin_of(&under), None, &options).expect("transport");
    assert_eq!(
        get(&t, &under)
            .await
            .expect("sent")
            .body
            .bytes()
            .await
            .expect("body"),
        "hi"
    );
    assert_eq!(
        drain(get_stream(&t, &under).await.expect("sent"))
            .await
            .expect("body"),
        b"hi"
    );

    let options = opts(|b| b.first_byte_timeout(Some(200 * MS)));
    let over = raw_server(slow(1500 * MS)).await;
    let t = Transport::new(origin_of(&over), None, &options).expect("transport");
    let err = get(&t, &over).await.unwrap_err();
    assert!(is_stalled(&err, Phase::FirstByte), "{err:?}");
    let err = get_stream(&t, &over).await.unwrap_err();
    assert!(is_stalled(&err, Phase::FirstByte), "{err:?}");
}

#[tokio::test]
async fn headers_then_a_withheld_body_is_a_first_byte_stall() {
    let base = raw_server(|mut s| async move {
        read_head(&mut s).await;
        let _ = s
            .write_all(b"HTTP/1.1 200 OK\r\ncontent-length: 10\r\n\r\n")
            .await;
        sleep(5000 * MS).await;
    })
    .await;
    let t = Transport::new(
        origin_of(&base),
        None,
        &opts(|b| b.first_byte_timeout(Some(200 * MS))),
    )
    .expect("transport");
    let err = get(&t, &base)
        .await
        .expect("headers arrive")
        .body
        .bytes()
        .await
        .unwrap_err();
    assert!(is_stalled(&err, Phase::FirstByte), "{err:?}");
    let err = drain(get_stream(&t, &base).await.expect("headers arrive"))
        .await
        .unwrap_err();
    assert!(is_stalled(&err, Phase::FirstByte), "{err:?}");
}

#[tokio::test]
async fn an_idle_gap_over_the_limit_stalls_between_chunks() {
    let base = raw_server(|mut s| async move {
        read_head(&mut s).await;
        let _ = s.write_all(CHUNKED_200).await;
        let _ = s.write_all(&chunked(b"a")).await;
        sleep(5000 * MS).await;
    })
    .await;
    let options = opts(|b| b.stream_idle_timeout(Some(200 * MS)));
    let t = Transport::new(origin_of(&base), None, &options).expect("transport");
    let err = get(&t, &base)
        .await
        .expect("sent")
        .body
        .bytes()
        .await
        .unwrap_err();
    assert!(is_stalled(&err, Phase::BetweenChunks), "{err:?}");
    let mut reply = get_stream(&t, &base).await.expect("sent");
    assert_eq!(
        reply.stream.next().await.expect("a chunk").expect("ok"),
        "a"
    );
    let err = reply.stream.next().await.expect("an error").unwrap_err();
    assert!(is_stalled(&err, Phase::BetweenChunks), "{err:?}");
}

#[tokio::test]
async fn with_both_timers_off_a_long_delay_succeeds() {
    let base = raw_server(|mut s| async move {
        read_head(&mut s).await;
        sleep(600 * MS).await;
        let _ = s.write_all(CHUNKED_200).await;
        let _ = s.write_all(&chunked(b"a")).await;
        sleep(600 * MS).await;
        let _ = s.write_all(&chunked(b"b")).await;
        let _ = s.write_all(b"0\r\n\r\n").await;
    })
    .await;
    let options = opts(|b| b.first_byte_timeout(None).stream_idle_timeout(None));
    let t = Transport::new(origin_of(&base), None, &options).expect("transport");
    assert_eq!(
        get(&t, &base)
            .await
            .expect("sent")
            .body
            .bytes()
            .await
            .expect("body"),
        "ab"
    );
    assert_eq!(
        drain(get_stream(&t, &base).await.expect("sent"))
            .await
            .expect("body"),
        b"ab"
    );
}

#[tokio::test]
async fn the_total_deadline_gives_timeout() {
    let base = raw_server(|mut s| async move {
        read_head(&mut s).await;
        let _ = s.write_all(CHUNKED_200).await;
        for _ in 0..40 {
            if s.write_all(&chunked(b"x")).await.is_err() {
                return;
            }
            sleep(100 * MS).await;
        }
    })
    .await;
    let options = opts(|b| b.request_timeout(Some(500 * MS)));
    let t = Transport::new(origin_of(&base), None, &options).expect("transport");
    let err = get(&t, &base)
        .await
        .expect("sent")
        .body
        .bytes()
        .await
        .unwrap_err();
    assert!(
        matches!(err, TransportError::Timeout { after } if after == 500 * MS),
        "{err:?}"
    );
    let err = drain(get_stream(&t, &base).await.expect("sent"))
        .await
        .unwrap_err();
    assert!(matches!(err, TransportError::Timeout { .. }), "{err:?}");
}

#[tokio::test]
async fn the_unary_body_limit_is_checked_by_content_length_and_by_bytes_read() {
    let declared = raw_server(|mut s| async move {
        read_head(&mut s).await;
        let _ = s
            .write_all(b"HTTP/1.1 200 OK\r\ncontent-length: 1000\r\n\r\n")
            .await;
        let _ = s.write_all(&[b'x'; 1000]).await;
    })
    .await;
    let undeclared = raw_server(|mut s| async move {
        read_head(&mut s).await;
        let _ = s.write_all(CHUNKED_200).await;
        let _ = s.write_all(&chunked(&[b'x'; 600])).await;
        let _ = s.write_all(&chunked(&[b'x'; 600])).await;
        let _ = s.write_all(b"0\r\n\r\n").await;
    })
    .await;
    let options = opts(|b| b.max_response_bytes(1000 - 1));
    for base in [&declared, &undeclared] {
        let t = Transport::new(origin_of(base), None, &options).expect("transport");
        let err = get(&t, base)
            .await
            .expect("sent")
            .body
            .bytes()
            .await
            .unwrap_err();
        assert!(
            matches!(
                err,
                TransportError::TooLarge {
                    what: "response body",
                    ..
                }
            ),
            "{err:?}"
        );
    }
    // Exactly at the limit is fine.
    let options = opts(|b| b.max_response_bytes(1000));
    let t = Transport::new(origin_of(&declared), None, &options).expect("transport");
    assert_eq!(
        get(&t, &declared)
            .await
            .expect("sent")
            .body
            .bytes()
            .await
            .expect("body")
            .len(),
        1000
    );
}

#[tokio::test]
async fn the_stream_limits_are_the_total_and_the_bytes_since_the_last_newline() {
    let big = |newline: bool| {
        move |mut s: TcpStream| async move {
            read_head(&mut s).await;
            let _ = s.write_all(CHUNKED_200).await;
            let piece = vec![b'x'; 1024 * 1024];
            for i in 0..5 {
                if newline && i == 2 {
                    let _ = s.write_all(&chunked(b"\n")).await;
                }
                if s.write_all(&chunked(&piece)).await.is_err() {
                    return;
                }
            }
            let _ = s.write_all(b"0\r\n\r\n").await;
        }
    };
    // 5 MiB with no newline: over the 4 MiB line limit.
    let base = raw_server(big(false)).await;
    let t = Transport::new(origin_of(&base), None, &ClientOptions::default()).expect("transport");
    let err = drain(get_stream(&t, &base).await.expect("sent"))
        .await
        .unwrap_err();
    assert!(
        matches!(err, TransportError::TooLarge { what: "line or event", limit } if limit == MAX_LINE_BYTES),
        "{err:?}"
    );
    // The same bytes with a newline in the middle are fine.
    let base = raw_server(big(true)).await;
    let t = Transport::new(origin_of(&base), None, &ClientOptions::default()).expect("transport");
    assert_eq!(
        drain(get_stream(&t, &base).await.expect("sent"))
            .await
            .expect("body")
            .len(),
        5 * 1024 * 1024 + 1
    );
    // The total limit.
    let options = opts(|b| b.max_stream_bytes(2 * 1024 * 1024));
    let t = Transport::new(origin_of(&base), None, &options).expect("transport");
    let err = drain(get_stream(&t, &base).await.expect("sent"))
        .await
        .unwrap_err();
    assert!(
        matches!(err, TransportError::TooLarge { what: "stream", .. }),
        "{err:?}"
    );
}

#[tokio::test]
async fn an_endless_error_body_stops_at_64_kib_without_an_error() {
    let base = raw_server(|mut s| async move {
        read_head(&mut s).await;
        let _ = s
            .write_all(b"HTTP/1.1 500 Internal Server Error\r\ntransfer-encoding: chunked\r\n\r\n")
            .await;
        loop {
            if s.write_all(&chunked(&[b'e'; 8192])).await.is_err() {
                return;
            }
        }
    })
    .await;
    let t = Transport::new(origin_of(&base), None, &ClientOptions::default()).expect("transport");
    let reply = get(&t, &base).await.expect("a 500 is a reply");
    assert_eq!(reply.status, 500);
    assert_eq!(
        reply.body.bytes().await.expect("truncated").len(),
        ERROR_BODY_BYTES
    );
    let reply = get_stream(&t, &base).await.expect("a 500 is a reply");
    assert_eq!(reply.status, 500);
    assert_eq!(
        drain(reply).await.expect("truncated").len(),
        ERROR_BODY_BYTES
    );
}

// ---- TLS (D29, D30) ----

mod tls_tests {
    use rcgen::{CertificateParams, KeyPair};
    use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};
    use tokio_rustls::TlsAcceptor;

    use super::*;
    use crate::transport::tls::{self, TrustMode};

    struct Pki {
        root_pem: String,
        root_der: CertificateDer<'static>,
        leaf: CertificateDer<'static>,
        key: PrivatePkcs8KeyDer<'static>,
    }

    fn pki() -> Pki {
        let mut params = CertificateParams::new(Vec::<String>::new()).expect("params");
        params.is_ca = rcgen::IsCa::Ca(rcgen::BasicConstraints::Unconstrained);
        params.key_usages = vec![rcgen::KeyUsagePurpose::KeyCertSign];
        let root_key = KeyPair::generate().expect("key");
        let root = params.self_signed(&root_key).expect("root");
        let leaf_key = KeyPair::generate().expect("key");
        let leaf = CertificateParams::new(vec!["localhost".to_owned()])
            .expect("params")
            .signed_by(&leaf_key, &root, &root_key)
            .expect("leaf");
        Pki {
            root_pem: root.pem(),
            root_der: root.der().clone(),
            leaf: leaf.der().clone(),
            key: PrivatePkcs8KeyDer::from(leaf_key.serialize_der()),
        }
    }

    /// An https server answering `hi`; returns `https://localhost:PORT`.
    async fn tls_server(pki: &Pki) -> String {
        let config = rustls::ServerConfig::builder_with_provider(tls::provider())
            .with_safe_default_protocol_versions()
            .expect("versions")
            .with_no_client_auth()
            .with_single_cert(
                vec![pki.leaf.clone()],
                PrivateKeyDer::Pkcs8(pki.key.clone_key()),
            )
            .expect("server config");
        let acceptor = TlsAcceptor::from(Arc::new(config));
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let url = format!(
            "https://localhost:{}",
            listener.local_addr().expect("addr").port()
        );
        tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    return;
                };
                let acceptor = acceptor.clone();
                tokio::spawn(async move {
                    let Ok(mut tls) = acceptor.accept(stream).await else {
                        return;
                    };
                    read_head(&mut tls).await;
                    let _ = tls
                        .write_all(b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\n\r\nhi")
                        .await;
                    let _ = tls.shutdown().await;
                });
            }
        });
        url
    }

    #[tokio::test]
    async fn a_custom_ca_is_trusted_and_an_unknown_issuer_is_a_tls_error() {
        let pki = pki();
        let base = tls_server(&pki).await;
        let options = opts(|b| b.ca_pem(pki.root_pem.clone().into_bytes()));
        let t = Transport::new(origin_of(&base), None, &options).expect("transport");
        assert_eq!(
            get(&t, &base)
                .await
                .expect("verified")
                .body
                .bytes()
                .await
                .expect("body"),
            "hi"
        );

        let t =
            Transport::new(origin_of(&base), None, &ClientOptions::default()).expect("transport");
        let err = get(&t, &base).await.unwrap_err();
        let TransportError::Tls { reason } = &err else {
            panic!("expected Tls, got {err:?}");
        };
        assert!(!reason.is_empty() && !reason.contains('\n'), "{reason}");
        assert!(!reason.contains("/x"), "{reason}");
    }

    #[tokio::test]
    async fn accept_invalid_certs_connects_and_a_key_needs_the_explicit_opt_in() {
        let pki = pki();
        let base = tls_server(&pki).await;
        let options = opts(|b| b.accept_invalid_certs(true));
        let t = Transport::new(origin_of(&base), None, &options).expect("transport");
        assert_eq!(get(&t, &base).await.expect("accepted").status, 200);

        let key = ApiKey::new(CANARY).expect("key");
        let err = Transport::new(origin_of(&base), Some(&key), &options)
            .err()
            .expect("refused");
        assert!(
            matches!(err, TransportError::KeyOverUnverifiedTls),
            "{err:?}"
        );
        assert!(!format!("{err} {err:?}").contains("canary"));
        let opted_in = opts(|b| {
            b.accept_invalid_certs(true)
                .send_key_over_unverified_tls(true)
        });
        assert!(Transport::new(origin_of(&base), Some(&key), &opted_in).is_ok());
        // Verification on: a key is fine.
        assert!(Transport::new(origin_of(&base), Some(&key), &ClientOptions::default()).is_ok());
    }

    #[test]
    fn every_trust_mode_builds_and_options_pick_the_expected_one() {
        let pki = pki();
        for mode in [
            TrustMode::Platform,
            TrustMode::WebpkiPlusCustom(vec![pki.root_der.clone()]),
            TrustMode::AcceptInvalid,
        ] {
            let config = tls::build(&mode).expect("builds");
            assert_eq!(config.alpn_protocols, vec![b"http/1.1".to_vec()]);
        }
        assert!(matches!(
            TrustMode::of(&ClientOptions::default()),
            TrustMode::Platform
        ));
        let ca = opts(|b| b.ca_pem(pki.root_pem.clone().into_bytes()));
        assert!(matches!(TrustMode::of(&ca), TrustMode::WebpkiPlusCustom(c) if c.len() == 1));
        let both = opts(|b| {
            b.accept_invalid_certs(true)
                .ca_pem(pki.root_pem.clone().into_bytes())
        });
        assert!(matches!(TrustMode::of(&both), TrustMode::AcceptInvalid));
    }

    #[test]
    fn a_rustls_error_is_found_in_a_source_chain_and_plain_errors_are_not() {
        let tls_error = rustls::Error::General("boom".to_owned());
        let wrapped = std::io::Error::other(tls_error);
        assert!(tls::tls_failure(&wrapped).expect("found").contains("boom"));
        assert_eq!(tls::tls_failure(&std::io::Error::other("plain")), None);
    }
}

#[tokio::test]
async fn a_total_deadline_before_the_headers_is_a_timeout_and_replies_have_a_debug() {
    let slow = raw_server(|mut s| async move {
        read_head(&mut s).await;
        sleep(5000 * MS).await;
    })
    .await;
    let options = opts(|b| b.request_timeout(Some(200 * MS)).first_byte_timeout(None));
    let t = Transport::new(origin_of(&slow), None, &options).expect("transport");
    let err = get(&t, &slow).await.unwrap_err();
    assert!(
        matches!(err, TransportError::Timeout { after } if after == 200 * MS),
        "{err:?}"
    );

    let ok = ok_server().await;
    let t = transport(&ok.uri(), None);
    let reply = get_stream(&t, &ok.uri()).await.expect("sent");
    assert!(format!("{reply:?}").contains("StreamReply"));
    let reply = get(&t, &ok.uri()).await.expect("sent");
    assert!(format!("{reply:?}").contains("Body"));
}
