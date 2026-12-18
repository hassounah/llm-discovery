//! T12, the blocking module: it works from a plain `#[test]` and from `spawn_blocking`; dropping a
//! `ChatIter` while the server is silent closes the socket within a bounded time and `alive_tasks()`
//! reaches 0; `first_byte_timeout` is honoured; `collect_response` works; the names and accessors mirror
//! the async API (UX-H4).

#![allow(clippy::expect_used)] // test helpers outside `#[test]` fns

use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::Path;
use std::sync::{Mutex, MutexGuard, mpsc};
use std::time::{Duration, Instant};

use llm_discovery_client::blocking;
use llm_discovery_client::{
    ApiKey, ChatEvent, ChatRequest, ClientError, ClientOptions, DiscoveredEndpoint,
    DiscoveredModel, EmbeddingRequest, ModelFeature, ProviderId, Support, chat_model,
    chat_model_with, embedding_model, embedding_model_with, endpoint_client, endpoint_client_with,
};
use tokio::runtime::Runtime;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

const OLLAMA_REPLY: &str = r#"{"model":"tiny","created_at":"2026-01-01T00:00:00Z","message":{"role":"assistant","content":"hello"},"done":true,"done_reason":"stop","prompt_eval_count":3,"eval_count":2}"#;
const OLLAMA_STREAM: &str = concat!(
    r#"{"model":"tiny","created_at":"2026-01-01T00:00:00Z","message":{"role":"assistant","content":"hel"},"done":false}"#,
    "\n",
    r#"{"model":"tiny","created_at":"2026-01-01T00:00:00Z","message":{"role":"assistant","content":"lo"},"done":false}"#,
    "\n",
    r#"{"model":"tiny","created_at":"2026-01-01T00:00:01Z","message":{"role":"assistant","content":""},"done":true,"done_reason":"stop"}"#,
    "\n",
);

static SERIAL: Mutex<()> = Mutex::new(());

/// Held by every test that starts a stream: `alive_tasks()` counts the whole process, so these tests run one
/// at a time and the count they check means their own streams.
fn serial() -> MutexGuard<'static, ()> {
    SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn record(base: &str) -> DiscoveredModel {
    let mut record = DiscoveredModel::at(base, "tiny").expect("record");
    record.endpoint = record.endpoint.with_provider(ProviderId::OLLAMA);
    record
}

/// A wiremock server on a runtime of its own, so plain `#[test]`s can use it.
struct Server {
    _runtime: Runtime,
    server: MockServer,
}

impl Server {
    fn start(routes: Vec<(&'static str, ResponseTemplate)>) -> Self {
        let runtime = Runtime::new().expect("runtime");
        let server = runtime.block_on(async {
            let server = MockServer::start().await;
            for (route, reply) in routes {
                Mock::given(method("POST"))
                    .and(path(route))
                    .respond_with(reply)
                    .mount(&server)
                    .await;
            }
            server
        });
        Self {
            _runtime: runtime,
            server,
        }
    }

    fn uri(&self) -> String {
        self.server.uri()
    }
}

fn chat_server() -> Server {
    Server::start(vec![(
        "/api/chat",
        ResponseTemplate::new(200).set_body_raw(OLLAMA_REPLY, "application/json"),
    )])
}

#[test]
fn a_plain_test_can_chat_and_embed_and_list() {
    let server = Server::start(vec![
        (
            "/api/chat",
            ResponseTemplate::new(200).set_body_raw(OLLAMA_REPLY, "application/json"),
        ),
        (
            "/api/embed",
            ResponseTemplate::new(200).set_body_raw(
                r#"{"model":"tiny","embeddings":[[0.5,0.25]]}"#,
                "application/json",
            ),
        ),
    ]);
    let client = blocking::chat_model(&record(&server.uri()), None).expect("client");
    let reply = client.chat("hi").expect("a reply");
    assert_eq!(reply.text(), "hello");
    assert_eq!(client.model_id(), "tiny");
    assert_eq!(client.provider(), Some(&ProviderId::OLLAMA));
    assert_eq!(client.describe().model_id, "tiny");
    assert_eq!(client.supports(&ModelFeature::Tools), Support::Unknown);
    assert_eq!(client.with_model("other").model_id(), "other");
    assert!(client.card().is_some());

    let embedder = blocking::embedding_model(&record(&server.uri()), None).expect("embedder");
    let vectors = embedder.embed_texts(vec!["a".to_owned()]).expect("vectors");
    assert_eq!(vectors.dimensions(), Some(2));
    assert_eq!(embedder.embed("b").expect("vectors").len(), 1);
}

#[test]
fn it_also_works_from_spawn_blocking_inside_a_runtime() {
    let server = chat_server();
    let uri = server.uri();
    let runtime = Runtime::new().expect("runtime");
    let text = runtime.block_on(async move {
        tokio::task::spawn_blocking(move || {
            let client = blocking::chat_model(&record(&uri), None).expect("client");
            client.chat("hi").expect("a reply").text().to_owned()
        })
        .await
        .expect("joined")
    });
    assert_eq!(text, "hello");
}

#[test]
fn a_stream_collects_to_its_final_response_and_yields_the_deltas() {
    let _serial = serial();
    let server = Server::start(vec![(
        "/api/chat",
        ResponseTemplate::new(200).set_body_raw(OLLAMA_STREAM, "application/x-ndjson"),
    )]);
    let client = blocking::chat_model(&record(&server.uri()), None).expect("client");

    let mut deltas = String::new();
    let done = client
        .stream(ChatRequest::from("hi"))
        .collect_with(|event| {
            if let ChatEvent::TextDelta(piece) = event {
                deltas.push_str(piece);
            }
        })
        .expect("a final response");
    assert_eq!(deltas, "hello");
    assert_eq!(done.text(), "hello");

    let done = client.stream("hi").collect_response().expect("collected");
    assert_eq!(done.text(), "hello");

    // As a plain iterator: the last item of a good stream is `Done`.
    let last = client.stream("hi").last().expect("an item").expect("ok");
    assert!(matches!(last, ChatEvent::Done(_)));
}

#[test]
fn a_request_that_cannot_be_sent_is_the_first_item_of_the_iterator() {
    let _serial = serial();
    let server = chat_server();
    let client = blocking::chat_model(&record(&server.uri()), None).expect("client");
    let mut iter = client.stream(ChatRequest::new(Vec::new()));
    assert!(matches!(
        iter.next(),
        Some(Err(ClientError::InvalidRequest { .. }))
    ));
    assert!(iter.next().is_none());
    assert!(matches!(
        client.chat(ChatRequest::new(Vec::new())),
        Err(ClientError::InvalidRequest { .. })
    ));
}

#[test]
fn errors_come_back_typed_and_never_carry_the_key() {
    let server = Server::start(vec![(
        "/api/chat",
        ResponseTemplate::new(401).set_body_raw(r#"{"error":"nope"}"#, "application/json"),
    )]);
    let key = "sk-blocking-canary-4f1a";
    let client = blocking::chat_model(&record(&server.uri()), Some(ApiKey::new(key).expect("key")))
        .expect("client");
    let error = client.chat("hi").expect_err("401");
    assert!(
        matches!(error, ClientError::Unauthorized { key_sent: true, .. }),
        "{error:?}"
    );
    assert!(!format!("{error} {error:?} {client:?}").contains(key));
}

/// A server that reads one request, then optionally sends response headers, then says nothing. It reports
/// when the client closes the connection.
struct Silent {
    port: u16,
    closed: mpsc::Receiver<()>,
    /// Fires once the whole request has been read.
    received: mpsc::Receiver<()>,
}

impl Silent {
    fn start(send_headers: bool) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let (tx, closed) = mpsc::channel();
        let (got, received) = mpsc::channel();
        std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().expect("accept");
            socket
                .set_read_timeout(Some(Duration::from_secs(30)))
                .expect("timeout");
            // The whole request: headers, then a body of the length it declares.
            let mut seen = Vec::new();
            let mut buf = [0_u8; 4096];
            loop {
                let n = socket.read(&mut buf).expect("read the request");
                assert!(n > 0, "the client closed before it sent a request");
                seen.extend_from_slice(&buf[..n]);
                if let Some(end) = seen.windows(4).position(|w| w == b"\r\n\r\n") {
                    let head = String::from_utf8_lossy(&seen[..end]).to_ascii_lowercase();
                    let want = head
                        .lines()
                        .find_map(|l| l.strip_prefix("content-length:"))
                        .and_then(|v| v.trim().parse::<usize>().ok())
                        .unwrap_or(0);
                    if seen.len() >= end + 4 + want {
                        break;
                    }
                }
            }
            let _ = got.send(());
            if send_headers {
                socket
                    .write_all(
                        b"HTTP/1.1 200 OK\r\ncontent-type: application/x-ndjson\r\ntransfer-encoding: chunked\r\n\r\n",
                    )
                    .expect("headers");
            }
            // Silence until the client hangs up (EOF or a reset).
            loop {
                match socket.read(&mut buf) {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {}
                }
            }
            let _ = tx.send(());
        });
        Self {
            port,
            closed,
            received,
        }
    }

    fn base(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }
}

fn wait_for_no_tasks() {
    let started = Instant::now();
    while blocking::alive_tasks() != 0 {
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "{} forwarding tasks are still alive",
            blocking::alive_tasks()
        );
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[test]
fn dropping_the_iterator_while_the_server_is_silent_closes_the_socket() {
    let _serial = serial();
    for send_headers in [false, true] {
        let server = Silent::start(send_headers);
        let client = blocking::chat_model(&record(&server.base()), None).expect("client");
        let iter = client.stream("hi");
        // Wait for the request to reach the server (a cold start can take longer than any fixed sleep),
        // then let the forwarder park on the silent stream.
        server
            .received
            .recv_timeout(Duration::from_secs(10))
            .expect("the request reached the server");
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(blocking::alive_tasks(), 1, "headers sent: {send_headers}");
        let started = Instant::now();
        drop(iter);
        server
            .closed
            .recv_timeout(Duration::from_secs(5))
            .unwrap_or_else(|_| {
                panic!("the connection was not closed (headers sent: {send_headers})")
            });
        assert!(started.elapsed() < Duration::from_secs(5));
        wait_for_no_tasks();
    }
}

#[test]
fn a_finished_or_abandoned_stream_leaves_no_task_behind() {
    let _serial = serial();
    let server = Server::start(vec![(
        "/api/chat",
        ResponseTemplate::new(200).set_body_raw(OLLAMA_STREAM, "application/x-ndjson"),
    )]);
    let client = blocking::chat_model(&record(&server.uri()), None).expect("client");
    client.stream("hi").collect_response().expect("collected");
    wait_for_no_tasks();
    let mut iter = client.stream("hi");
    let _ = iter.next();
    drop(iter);
    wait_for_no_tasks();
}

#[test]
fn first_byte_timeout_is_honoured() {
    let server = Silent::start(true);
    let options = ClientOptions::builder()
        .first_byte_timeout(Some(Duration::from_millis(300)))
        .request_timeout(Some(Duration::from_secs(20)))
        .build()
        .expect("options");
    let client =
        blocking::chat_model_with(&record(&server.base()), None, &options).expect("client");
    let started = Instant::now();
    let error = client.chat("hi").expect_err("a stall");
    assert!(
        matches!(error, ClientError::Stalled { .. }),
        "expected a stall, got {error:?}"
    );
    assert!(started.elapsed() < Duration::from_secs(10));
}

#[test]
fn an_empty_model_id_is_refused_on_the_first_call() {
    let _serial = serial();
    let origin = llm_discovery_client::Url::parse("http://127.0.0.1:9").expect("url");
    let endpoint = DiscoveredEndpoint::new(&origin)
        .expect("endpoint")
        .with_provider(ProviderId::OLLAMA);
    let client = blocking::endpoint_client(&endpoint, None).expect("client");
    let chat = client.chat_model("");
    assert!(matches!(
        chat.chat("hi"),
        Err(ClientError::InvalidRequest { .. })
    ));
    assert!(matches!(
        chat.stream("hi").next(),
        Some(Err(ClientError::InvalidRequest { .. }))
    ));
    assert!(matches!(
        client.chat_model("tiny").with_model(" ").chat("hi"),
        Err(ClientError::InvalidRequest { .. })
    ));
    assert!(matches!(
        client.embedding_model("").embed_texts(vec!["a".to_owned()]),
        Err(ClientError::InvalidRequest { .. })
    ));
}

#[test]
fn the_endpoint_client_lists_and_hands_out_clients() {
    let runtime = Runtime::new().expect("runtime");
    let server = runtime.block_on(async {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/tags"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(
                r#"{"models":[{"name":"tiny","model":"tiny"}]}"#,
                "application/json",
            ))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/chat"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(OLLAMA_REPLY, "application/json"))
            .mount(&server)
            .await;
        server
    });
    let endpoint = DiscoveredEndpoint::new(&server.uri().parse().expect("url"))
        .expect("endpoint")
        .with_provider(ProviderId::OLLAMA);
    let client = blocking::endpoint_client(&endpoint, None).expect("client");
    assert_eq!(client.origin().host_str(), Some("127.0.0.1"));
    let models = client.list_models().expect("listing");
    assert_eq!(models.len(), 1);
    assert_eq!(
        client.chat_model("tiny").chat("hi").expect("reply").text(),
        "hello"
    );
    let chat = client.chat_model_for(&models[0]).expect("a chat client");
    assert_eq!(chat.model_id(), "tiny");
    assert_eq!(client.embedding_model("tiny").model_id(), "tiny");

    let other = DiscoveredEndpoint::new(&"http://127.0.0.1:9".parse().expect("url"))
        .expect("endpoint")
        .with_provider(ProviderId::OLLAMA);
    let foreign = DiscoveredModel::new(
        other,
        llm_discovery_client::ModelCard::new_checked("x").expect("id"),
    );
    assert!(client.chat_model_for(&foreign).is_err());
    // The probe of the bound server is the core's probe on this origin; an unreachable one is a typed error.
    let dead = DiscoveredEndpoint::new(&"http://127.0.0.1:9".parse().expect("url"))
        .expect("endpoint")
        .with_provider(ProviderId::OLLAMA);
    let dead = blocking::endpoint_client(&dead, None).expect("client");
    assert!(dead.probe_models().is_err());
}

// --- Parity (UX-H4) -------------------------------------------------------------------------------------

/// The names every async client has, by type. The blocking type must have each one.
const CHAT_CLIENT: &[&str] = &[
    "chat",
    "stream",
    "count_tokens",
    "model_id",
    "describe",
    "supports",
    "card",
    "provider",
    "protocol",
    "with_model",
];
const EMBEDDING_CLIENT: &[&str] = &[
    "embed",
    "embed_texts",
    "model_id",
    "describe",
    "supports",
    "card",
    "provider",
    "protocol",
    "with_model",
];
const ENDPOINT_CLIENT: &[&str] = &[
    "origin",
    "list_models",
    "probe_models",
    "chat_model",
    "chat_model_for",
    "embedding_model",
];

/// The `pub fn` names inside the first `impl <ty> {` block of `file`.
fn inherent_names(file: &str, ty: &str) -> Vec<String> {
    let text = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join(file))
        .unwrap_or_else(|e| panic!("{file}: {e}"));
    let header = format!("impl {ty} {{");
    let start = text
        .lines()
        .position(|l| l == header)
        .unwrap_or_else(|| panic!("{file} has no `{header}`"));
    text.lines()
        .skip(start + 1)
        .take_while(|l| *l != "}")
        .filter_map(|l| {
            let l = l.trim_start();
            let rest = l
                .strip_prefix("pub async fn ")
                .or_else(|| l.strip_prefix("pub fn "))?;
            Some(rest.split(['(', '<']).next()?.to_owned())
        })
        .collect()
}

fn check_parity(ty: &str, async_file: &str, list: &[&str]) {
    // What the async type has: its inherent `pub fn`s plus what the traits give it.
    let mut async_has = inherent_names(async_file, ty);
    let from_traits: &[&str] = match ty {
        "ChatClient" => &["model_id", "describe", "supports"],
        "EmbeddingClient" => &["model_id", "describe", "supports", "embed_texts"],
        _ => &[],
    };
    async_has.extend(from_traits.iter().map(|s| (*s).to_owned()));
    let blocking_has = inherent_names("src/blocking.rs", ty);
    for name in &async_has {
        assert!(
            blocking_has.contains(name),
            "async has {ty}::{name}, blocking lacks it"
        );
        assert!(
            list.contains(&name.as_str()),
            "async has {ty}::{name}, the parity list lacks it (add it, and a call to it below)"
        );
    }
    for name in list {
        assert!(
            blocking_has.iter().any(|n| n == name),
            "async has {ty}::{name}, blocking lacks it"
        );
    }
}

#[test]
fn the_blocking_clients_have_every_name_the_async_ones_have() {
    check_parity("ChatClient", "src/chat.rs", CHAT_CLIENT);
    check_parity("EmbeddingClient", "src/embed.rs", EMBEDDING_CLIENT);
    check_parity("EndpointClient", "src/endpoint.rs", ENDPOINT_CLIENT);
}

/// Never run: each name is called on the blocking type, so a missing or renamed method does not compile.
#[allow(dead_code, clippy::too_many_lines)]
fn parity_compiles(
    chat: &blocking::ChatClient,
    embedding: &blocking::EmbeddingClient,
    endpoint: &blocking::EndpointClient,
    model: &DiscoveredModel,
) {
    let _ = chat.chat("x");
    let _: blocking::ChatIter = chat.stream("x");
    let _ = chat.count_tokens("x");
    let _: &str = chat.model_id();
    let _ = chat.describe();
    let _ = chat.supports(&ModelFeature::Chat);
    let _ = chat.card();
    let _ = chat.provider();
    let _ = chat.protocol();
    let _: blocking::ChatClient = chat.with_model("m");

    let _ = embedding.embed(EmbeddingRequest::new(vec![]));
    let _ = embedding.embed_texts(vec![]);
    let _: &str = embedding.model_id();
    let _ = embedding.describe();
    let _ = embedding.supports(&ModelFeature::Embedding);
    let _ = embedding.card();
    let _ = embedding.provider();
    let _ = embedding.protocol();
    let _: blocking::EmbeddingClient = embedding.with_model("m");

    let _ = endpoint.origin();
    let _ = endpoint.list_models();
    let _ = endpoint.probe_models();
    let _: blocking::ChatClient = endpoint.chat_model("m");
    let _ = endpoint.chat_model_for(model);
    let _: blocking::EmbeddingClient = endpoint.embedding_model("m");
}

#[test]
fn the_six_free_factories_exist_on_both_paths_with_the_same_arguments() {
    type Model<'a> = &'a DiscoveredModel;
    type Endpoint<'a> = &'a DiscoveredEndpoint;
    type Key = Option<ApiKey>;
    type Opts<'a> = &'a ClientOptions;
    type R<T> = Result<T, ClientError>;

    let _: fn(Model, Key) -> R<llm_discovery_client::ChatClient> = chat_model;
    let _: fn(Model, Key) -> R<blocking::ChatClient> = blocking::chat_model;
    let _: fn(Model, Key, Opts) -> R<llm_discovery_client::ChatClient> = chat_model_with;
    let _: fn(Model, Key, Opts) -> R<blocking::ChatClient> = blocking::chat_model_with;
    let _: fn(Model, Key) -> R<llm_discovery_client::EmbeddingClient> = embedding_model;
    let _: fn(Model, Key) -> R<blocking::EmbeddingClient> = blocking::embedding_model;
    let _: fn(Model, Key, Opts) -> R<llm_discovery_client::EmbeddingClient> = embedding_model_with;
    let _: fn(Model, Key, Opts) -> R<blocking::EmbeddingClient> = blocking::embedding_model_with;
    let _: fn(Endpoint, Key) -> R<llm_discovery_client::EndpointClient> = endpoint_client;
    let _: fn(Endpoint, Key) -> R<blocking::EndpointClient> = blocking::endpoint_client;
    let _: fn(Endpoint, Key, Opts) -> R<llm_discovery_client::EndpointClient> =
        endpoint_client_with;
    let _: fn(Endpoint, Key, Opts) -> R<blocking::EndpointClient> = blocking::endpoint_client_with;
}

#[test]
fn the_blocking_types_are_send_sync_and_clone() {
    static_assertions::assert_impl_all!(blocking::ChatClient: Clone, Send, Sync, std::fmt::Debug);
    static_assertions::assert_impl_all!(blocking::EmbeddingClient: Clone, Send, Sync, std::fmt::Debug);
    static_assertions::assert_impl_all!(blocking::EndpointClient: Clone, Send, Sync, std::fmt::Debug);
    static_assertions::assert_impl_all!(blocking::ChatIter: Send, std::fmt::Debug);
}

#[test]
fn the_with_factories_accessors_and_debug_output_work() {
    let _serial = serial();
    let server = chat_server();
    let model = record(&server.uri());
    let options = ClientOptions::builder()
        .request_timeout(Some(Duration::from_secs(20)))
        .build()
        .expect("options");

    let chat = blocking::chat_model_with(&model, None, &options).expect("chat");
    assert_eq!(
        chat.protocol(),
        llm_discovery_client::Protocol::OllamaNative
    );
    assert!(format!("{chat:?}").starts_with("blocking::"));
    assert!(format!("{:?}", chat.stream("hi")).contains("ChatIter"));

    let embedder = blocking::embedding_model_with(&model, None, &options).expect("embedder");
    assert_eq!(embedder.model_id(), "tiny");
    assert_eq!(embedder.describe().model_id, "tiny");
    assert_eq!(
        embedder.supports(&ModelFeature::Embedding),
        Support::Unknown
    );
    assert!(embedder.card().is_some());
    assert_eq!(embedder.provider(), Some(&ProviderId::OLLAMA));
    assert_eq!(
        embedder.protocol(),
        llm_discovery_client::Protocol::OllamaNative
    );
    assert_eq!(embedder.with_model("e2").model_id(), "e2");
    assert!(format!("{embedder:?}").starts_with("blocking::"));

    let endpoint =
        blocking::endpoint_client_with(&model.endpoint, None, &options).expect("endpoint");
    assert!(format!("{endpoint:?}").starts_with("blocking::"));
    assert_eq!(endpoint.embedding_model("e").model_id(), "e");
    assert_eq!(endpoint.clone().origin(), endpoint.origin());
}

#[test]
fn a_stream_that_ends_without_a_final_event_is_an_error() {
    let _serial = serial();
    let server = Server::start(vec![(
        "/api/chat",
        ResponseTemplate::new(200).set_body_raw("{}\n", "application/x-ndjson"),
    )]);
    let client = blocking::chat_model(&record(&server.uri()), None).expect("client");
    assert!(client.stream("hi").collect_response().is_err());
}

#[test]
fn count_tokens_blocks_and_equals_the_async_answer() {
    let server = Server::start(vec![(
        "/tokenize",
        ResponseTemplate::new(200).set_body_raw(r#"{"count":9}"#, "application/json"),
    )]);
    let mut record = DiscoveredModel::at(&server.uri(), "tiny").expect("record");
    record.endpoint = record.endpoint.with_provider(ProviderId::VLLM);
    let sync = blocking::chat_model(&record, None).expect("client");
    let got = sync.count_tokens("hello").expect("a count");
    assert_eq!(got, Some(llm_discovery_client::TokenCount::new(9, false)));
    let runtime = Runtime::new().expect("runtime");
    let async_got = runtime.block_on(async {
        chat_model(&record, None)
            .expect("client")
            .count_tokens("hello")
            .await
            .expect("a count")
    });
    assert_eq!(got, async_got);
    // a provider with no tokenize route is None on both
    let ollama = blocking::chat_model(&self::record(&server.uri()), None).expect("client");
    assert_eq!(ollama.count_tokens("hello").expect("ok"), None);
}
