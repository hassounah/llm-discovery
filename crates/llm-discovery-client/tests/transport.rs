//! T10, the transport through the public API (D24, D25, D26, S-M2, S-M5, B-M8): where requests and the key can
//! go, what the client never follows, and what the scrubbed error text may show.
//!
//! The unit tests in `src/transport` cover the transport on its own; these start from a record and a client.

#![allow(clippy::expect_used)] // test helpers outside `#[test]` fns

use std::io::{Read, Write};
use std::net::TcpListener;
use std::process::Command;
use std::time::Duration;

use llm_discovery_client::{
    ApiKey, ChatRequest, ClientError, ClientOptions, DiscoveredEndpoint, DiscoveredModel,
    ErrorKind, ModelCard, NoEndpointReason, ProviderId, Url, chat_model, chat_model_with,
    embedding_model, endpoint_client,
};
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

const KEY: &str = "sk-transport-canary-91c4e7b2d0a35f68";
const CHAT_OK: &str = r#"{"id":"c","object":"chat.completion","created":1,"model":"tiny","choices":[{"index":0,"message":{"role":"assistant","content":"hello"},"finish_reason":"stop"}]}"#;

fn key() -> ApiKey {
    ApiKey::new(KEY).expect("a usable key")
}

/// A record whose discovery origin is `base` and whose OpenAI-compatible URL is `openai`.
fn record(base: &str, openai: &str) -> DiscoveredModel {
    let origin = Url::parse(base).expect("the base URL");
    let endpoint = DiscoveredEndpoint::new(&origin)
        .expect("an origin")
        .with_provider(ProviderId::VLLM)
        .with_openai_base_url(Url::parse(&format!("{openai}/v1")).expect("the OpenAI base URL"));
    DiscoveredModel::new(
        endpoint,
        ModelCard::new_checked("tiny").expect("a model id"),
    )
}

/// A server that answers every request with `reply`.
async fn serving(reply: ResponseTemplate) -> MockServer {
    let server = MockServer::start().await;
    Mock::given(wiremock::matchers::any())
        .respond_with(reply)
        .mount(&server)
        .await;
    server
}

fn ok() -> ResponseTemplate {
    ResponseTemplate::new(200).set_body_raw(CHAT_OK, "application/json")
}

async fn count(server: &MockServer) -> usize {
    server.received_requests().await.expect("recorded").len()
}

/// A server that sends the headers of a 100-byte body, a few bytes of it, and then closes the connection.
fn resetting_server() -> String {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let base = format!(
        "http://127.0.0.1:{}",
        listener.local_addr().expect("addr").port()
    );
    std::thread::spawn(move || {
        let (mut socket, _) = listener.accept().expect("accept");
        let mut buf = [0_u8; 8192];
        let _ = socket.read(&mut buf);
        let _ = socket.write_all(
            b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: 100\r\n\r\n{\"id\":",
        );
        // Dropping the socket closes it with the body incomplete.
    });
    base
}

#[tokio::test]
async fn a_connection_that_breaks_mid_reply_is_truncated_and_transient() {
    let base = resetting_server();
    let client = chat_model(&record(&base, &base), None).expect("a client");
    let error = client
        .chat(ChatRequest::from("hi"))
        .await
        .expect_err("a cut-off reply");
    assert!(
        matches!(error, ClientError::Truncated { .. }),
        "expected Truncated, got {error:?}"
    );
    assert!(error.is_transient());
    assert!(error.to_string().contains("mid-reply; retry"), "{error}");
}

#[tokio::test]
async fn the_total_deadline_is_not_transient() {
    let slow = serving(ok().set_delay(std::time::Duration::from_secs(3))).await;
    let options = ClientOptions::builder()
        .request_timeout(Some(std::time::Duration::from_millis(300)))
        .build()
        .expect("options");
    let client =
        chat_model_with(&record(&slow.uri(), &slow.uri()), None, &options).expect("a client");
    let error = client
        .chat(ChatRequest::from("hi"))
        .await
        .expect_err("a timeout");
    assert!(matches!(error, ClientError::Timeout { .. }), "{error:?}");
    assert!(!error.is_transient());
}

#[tokio::test]
async fn a_redirect_is_refused_and_its_target_receives_nothing() {
    for status in [301, 302, 303, 307, 308] {
        let target = serving(ok()).await;
        let origin = serving(
            ResponseTemplate::new(status)
                .insert_header("location", format!("{}/v1/chat/completions", target.uri())),
        )
        .await;
        let client =
            chat_model(&record(&origin.uri(), &origin.uri()), Some(key())).expect("a client");
        let error = client.chat("hi").await.expect_err("a redirect");
        assert!(
            matches!(error, ClientError::Redirect { status: s, .. } if s == status),
            "{status}: {error:?}"
        );
        // The Location is never in the text, and the target never saw the request or the key.
        let shown = format!("{error} {error:?}");
        assert!(
            !shown.contains(&target.uri()) && !shown.contains(KEY),
            "{shown}"
        );
        assert_eq!(
            count(&target).await,
            0,
            "{status}: the redirect target was contacted"
        );
        assert_eq!(count(&origin).await, 1, "{status}: followed or retried");
    }
}

#[tokio::test]
async fn a_streamed_redirect_is_refused_too() {
    let target = serving(ok()).await;
    let origin = serving(
        ResponseTemplate::new(307).insert_header("location", format!("{}/x", target.uri())),
    )
    .await;
    let client = chat_model(&record(&origin.uri(), &origin.uri()), Some(key())).expect("a client");
    let first = client.stream(ChatRequest::from("hi")).next().await;
    assert!(
        matches!(first, Some(Err(ClientError::Redirect { .. }))),
        "{first:?}"
    );
    assert_eq!(count(&target).await, 0);
}

/// The proxy variables point at a server that must never be contacted. They are set only in a child
/// process, so no other test in this binary sees them.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn proxy_environment_variables_are_ignored() {
    let proxy = serving(ok()).await;
    let proxy_url = proxy.uri();
    let out = tokio::task::spawn_blocking(move || {
        let mut command = Command::new(std::env::current_exe().expect("current_exe"));
        command.args(["--exact", "proxy_child", "--nocapture", "--test-threads=1"]);
        command.env("TRANSPORT_TEST_CHILD", "proxy");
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
        // `NO_PROXY` would hide a proxy bug for loopback; make sure the child does not have it.
        command.env_remove("NO_PROXY").env_remove("no_proxy");
        command.output().expect("spawn the child")
    })
    .await
    .expect("join");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success() && stdout.contains("CHILD_OK proxy"),
        "child failed.\nstdout: {stdout}\nstderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(count(&proxy).await, 0, "the proxy was contacted");
}

/// Runs only when re-executed by the test above.
#[tokio::test]
async fn proxy_child() {
    if std::env::var("TRANSPORT_TEST_CHILD").as_deref() != Ok("proxy") {
        return;
    }
    let target = serving(ok()).await;
    let client = chat_model(&record(&target.uri(), &target.uri()), None).expect("a client");
    let reply = client.chat("hi").await.expect("a direct request");
    assert_eq!(reply.text(), "hello");
    assert_eq!(count(&target).await, 1);
    println!("CHILD_OK proxy");
}

#[tokio::test]
async fn a_cross_origin_openai_base_url_gets_the_traffic_and_the_key() {
    // The record names one server for discovery and another for the OpenAI API: the client talks to the
    // second, carries the key there (D25: the record is the caller's to trust), and never touches the first.
    let discovery = serving(ok()).await;
    let api = serving(ok()).await;
    let client = chat_model(&record(&discovery.uri(), &api.uri()), Some(key())).expect("a client");
    client.chat("hi").await.expect("a reply");
    assert_eq!(
        count(&discovery).await,
        0,
        "the discovery origin got traffic"
    );
    let seen = api.received_requests().await.expect("recorded");
    assert_eq!(seen.len(), 1);
    assert_eq!(
        seen[0]
            .headers
            .get("authorization")
            .and_then(|v| v.to_str().ok()),
        Some(format!("Bearer {KEY}").as_str())
    );
}

#[tokio::test]
async fn the_endpoint_client_refuses_another_origin_before_any_io() {
    let bound = serving(ok()).await;
    let other = serving(ok()).await;
    let origin = Url::parse(&bound.uri()).expect("url");
    let endpoint = DiscoveredEndpoint::new(&origin)
        .expect("an origin")
        .with_provider(ProviderId::VLLM)
        .with_openai_base_url(Url::parse(&format!("{}/v1", bound.uri())).expect("url"));
    let client = endpoint_client(&endpoint, Some(key())).expect("an endpoint client");

    // A record for a model on another server.
    let elsewhere = record(&other.uri(), &other.uri());
    let error = client
        .chat_model_for(&elsewhere)
        .expect_err("another origin");
    assert!(
        matches!(
            error,
            ClientError::NoUsableEndpoint {
                reason: NoEndpointReason::OtherEndpoint,
                ..
            }
        ),
        "{error:?}"
    );
    // An endpoint whose `base_url` is not the bound origin cannot be probed.
    let split = record(&other.uri(), &bound.uri());
    let client = endpoint_client(&split.endpoint, Some(key())).expect("an endpoint client");
    let error = client.probe_models().await.expect_err("another origin");
    assert!(
        matches!(
            error,
            ClientError::NoUsableEndpoint {
                reason: NoEndpointReason::OtherEndpoint,
                ..
            }
        ),
        "{error:?}"
    );
    assert_eq!(
        count(&bound).await + count(&other).await,
        0,
        "something was sent"
    );
}

#[tokio::test]
async fn list_models_follows_a_next_link_only_on_the_bound_origin() {
    let other = serving(ok()).await;
    let bound = MockServer::start().await;
    // Page one links to the other server: refused before a request goes anywhere.
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(
            format!(
                r#"{{"data":[{{"id":"a"}}],"next":"{}/v1/models?page=2"}}"#,
                other.uri()
            ),
            "application/json",
        ))
        .mount(&bound)
        .await;
    let origin = Url::parse(&bound.uri()).expect("url");
    let endpoint = DiscoveredEndpoint::new(&origin)
        .expect("an origin")
        .with_provider(ProviderId::VLLM)
        .with_openai_base_url(Url::parse(&format!("{}/v1", bound.uri())).expect("url"));
    let client = endpoint_client(&endpoint, Some(key())).expect("an endpoint client");
    let error = client
        .list_models()
        .await
        .expect_err("a cross-origin next link");
    assert!(matches!(error, ClientError::Decode { .. }), "{error:?}");
    assert!(!format!("{error} {error:?}").contains(&other.uri()));
    assert_eq!(count(&other).await, 0, "the other origin got the key");
    assert_eq!(count(&bound).await, 1);
}

#[tokio::test]
async fn probe_models_of_an_unspecified_address_names_list_models() {
    // B-M8: the core never probes `0.0.0.0` or cloud-metadata addresses.
    let origin = Url::parse("http://0.0.0.0:8000").expect("url");
    let endpoint = DiscoveredEndpoint::new(&origin)
        .expect("an origin")
        .with_provider(ProviderId::VLLM)
        .with_openai_base_url(Url::parse("http://0.0.0.0:8000/v1").expect("url"));
    let client = endpoint_client(&endpoint, None).expect("an endpoint client");
    let error = client.probe_models().await.expect_err("out of scope");
    let ClientError::InvalidRequest { .. } = &error else {
        panic!("expected InvalidRequest, got {error:?}");
    };
    let shown = error.to_string();
    assert!(
        shown.contains("list_models()") && shown.contains("http://0.0.0.0:8000"),
        "{shown}"
    );
}

// ---- The scrub pipeline on a failing reply (S-M2) ----

/// What the client shows for a 400 whose body is `body`.
async fn shown_for(body: String) -> String {
    let server = serving(ResponseTemplate::new(400).set_body_raw(body, "application/json")).await;
    let client = chat_model(&record(&server.uri(), &server.uri()), Some(key())).expect("a client");
    let error = client.chat("hi").await.expect_err("a 400");
    let ClientError::Status { message, body, .. } = &error else {
        panic!("expected Status, got {error:?}");
    };
    format!(
        "{} | {} | {error} | {error:?}",
        message.as_deref().unwrap_or(""),
        body
    )
}

/// A piece of the key long enough to identify it: the first and the last 12 characters.
fn fragments() -> [&'static str; 2] {
    [&KEY[..12], &KEY[KEY.len() - 12..]]
}

fn assert_no_key(shown: &str) {
    assert!(!shown.contains(KEY), "the key is shown: {shown}");
    for piece in fragments() {
        assert!(
            !shown.contains(piece),
            "a piece of the key ({piece}) is shown: {shown}"
        );
    }
}

#[tokio::test]
async fn a_key_in_the_error_body_is_redacted_in_every_form() {
    // The plain key.
    assert_no_key(
        &shown_for(format!(
            r#"{{"error":{{"message":"bad key {KEY} given"}}}}"#
        ))
        .await,
    );

    // At bytes 500 to 540 of a long message, where the cap falls in or next to it.
    for offset in [480, 500, 520, 540] {
        let message = format!("{}{KEY}{}", "x".repeat(offset), "y".repeat(100));
        assert_no_key(&shown_for(format!(r#"{{"error":{{"message":"{message}"}}}}"#)).await);
    }

    // Split by a zero-width space.
    let split = format!("{}\u{200B}{}", &KEY[..16], &KEY[16..]);
    assert_no_key(&shown_for(format!(r#"{{"error":{{"message":"echo: {split}"}}}}"#)).await);

    // Escaped as JSON `\uXXXX` for every character.
    let escaped: String = KEY
        .chars()
        .map(|c| format!("\\u{:04x}", u32::from(c)))
        .collect();
    assert_no_key(&shown_for(format!(r#"{{"error":{{"message":"echo: {escaped}"}}}}"#)).await);

    // A body that is not JSON at all.
    assert_no_key(&shown_for(format!("plain text with {KEY} inside")).await);
}

// ---- Retry-After and context-window rejections (A-3, A-4) ----

/// A record for an Ollama server (native wire) at `base`.
fn ollama_record(base: &str) -> DiscoveredModel {
    let mut record = DiscoveredModel::at(base, "tiny").expect("a record");
    record.endpoint = record.endpoint.with_provider(ProviderId::OLLAMA);
    record
}

/// A 429 that carries `Retry-After: value`.
fn rate_limited(value: &str) -> ResponseTemplate {
    ResponseTemplate::new(429)
        .insert_header("Retry-After", value)
        .set_body_raw(r#"{"error":"slow down"}"#, "application/json")
}

/// The `retry_after()` of a unary and a streamed call on each wire, for a 429 with `value`.
async fn retry_afters(value: &str) -> Vec<(&'static str, Option<Duration>)> {
    let server = serving(rate_limited(value)).await;
    let wires = [
        ("openai", record(&server.uri(), &server.uri())),
        ("ollama", ollama_record(&server.uri())),
    ];
    let mut out = Vec::new();
    for (wire, record) in wires {
        let client = chat_model(&record, None).expect("a client");
        let unary = client.chat("hi").await.expect_err("a 429");
        assert_eq!(unary.status(), Some(429), "{wire}: {unary:?}");
        out.push((wire, unary.retry_after()));
        let streamed = client
            .stream("hi")
            .collect_response()
            .await
            .expect_err("a 429");
        assert_eq!(streamed.status(), Some(429), "{wire}: {streamed:?}");
        out.push((wire, streamed.retry_after()));
    }
    out
}

#[tokio::test]
async fn a_429_with_retry_after_seconds_is_read_on_both_wires_unary_and_streamed() {
    let got = retry_afters("3").await;
    assert_eq!(got.len(), 4);
    for (wire, retry_after) in got {
        assert_eq!(retry_after, Some(Duration::from_secs(3)), "{wire}");
    }
}

#[tokio::test]
async fn a_hostile_retry_after_is_none_and_never_panics() {
    let http_date = "Wed, 21 Oct 2026 07:28:00 GMT";
    for value in [
        http_date,
        "-1",
        "+5",
        "abc",
        "1e3",
        "2.5",
        "",
        "99999999999999999999999",
    ] {
        for (wire, retry_after) in retry_afters(value).await {
            assert_eq!(retry_after, None, "{wire}: {value:?}");
        }
    }
    for (wire, retry_after) in retry_afters("18446744073709551615").await {
        assert_eq!(
            retry_after,
            Some(Duration::from_secs(u64::MAX)),
            "{wire}: the agent caps it, the client reports it"
        );
    }
}

#[tokio::test]
async fn a_429_without_the_header_has_no_retry_after() {
    let server = serving(ResponseTemplate::new(429).set_body_string("slow down")).await;
    let client = chat_model(&record(&server.uri(), &server.uri()), None).expect("a client");
    let error = client.chat("hi").await.expect_err("a 429");
    assert_eq!(error.retry_after(), None);
    assert!(error.is_transient());
}

#[tokio::test]
async fn embed_reads_retry_after_on_both_wires() {
    let server = serving(rate_limited("7")).await;
    for record in [
        record(&server.uri(), &server.uri()),
        ollama_record(&server.uri()),
    ] {
        let embedder = embedding_model(&record, None).expect("an embedder");
        let error = embedder
            .embed(vec!["a".to_owned()])
            .await
            .expect_err("a 429");
        assert_eq!(
            error.retry_after(),
            Some(Duration::from_secs(7)),
            "{error:?}"
        );
    }
}

#[tokio::test]
async fn a_context_overflow_reply_is_classified_through_the_client() {
    let body = r#"{"error":{"message":"This model's maximum context length is 4096 tokens. However, your request has 5000 input tokens.","type":"BadRequestError","code":400}}"#;
    let server = serving(ResponseTemplate::new(400).set_body_raw(body, "application/json")).await;
    let client = chat_model(&record(&server.uri(), &server.uri()), None).expect("a client");
    let error = client.chat("hi").await.expect_err("a 400");
    let overflow = error.context_overflow().expect("classified");
    assert_eq!(overflow.limit, Some(4096));
    assert_eq!(overflow.requested, Some(5000));
    assert_eq!(error.kind(), ErrorKind::Server);
}
