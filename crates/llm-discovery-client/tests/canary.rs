//! T11, the canary: a canary key and a canary prompt go through every call kind while a TRACE-level
//! subscriber records every event and span field in the process.
//!
//! - the key (or a piece of it) appears in no record at all (D31) and in no `Debug` or `Display` of the key,
//!   the options, the clients, `ModelInfo` or any error, across chat, stream, embed, `list_models`,
//!   `probe_models`, `chat_model_for`, a redirect, a 401, a TLS failure, a stall and a decode failure;
//! - the prompt appears only in records whose target is the backend library's (`rig_core`, `rig::`), and
//!   such a record exists;
//! - the key did reach the server, so its absence from the logs means something;
//! - the checks are proven able to see a leak by a planted leaky value (`the_capture_and_the_checks_can_see_a_leak`).
//!
//! The main check is one test, because `tracing` decides once per callsite whether it is enabled: a second
//! test that logged through the client could run first without a subscriber and silence the callsites.

#![allow(clippy::expect_used)] // test helpers outside `#[test]` fns

use std::collections::HashMap;
use std::fmt::{self, Write as _};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use llm_discovery_client::{
    ApiKey, ChatClient, ChatModelExt, ChatRequest, ClientError, ClientOptions, DiscoveredModel,
    EmbeddingRequest, ModelInfo, ProviderId, Url, chat_model, chat_model_with, embedding_model,
    endpoint_client,
};
use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Metadata, Subscriber};
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

const KEY: &str = "sk-canary-KEY-4f3a9c1d7b2e";
const PROMPT: &str = "PROMPT-canary-ZZ-7731";

/// Every event and span the process emits: `(target, level, rendered fields)`.
#[derive(Clone, Default)]
struct Capture {
    records: Arc<Mutex<Vec<(String, String, String)>>>,
    /// The metadata of every span, by id, so a value recorded on the span later is filed under it.
    spans: Arc<Mutex<HashMap<u64, &'static Metadata<'static>>>>,
    next_span: Arc<AtomicU64>,
}

struct Fields(String);

impl Visit for Fields {
    fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
        let _ = write!(self.0, "{}={value:?} ", field.name());
    }
}

impl Capture {
    fn push(&self, metadata: &Metadata<'_>, fields: String) {
        self.records
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push((
                metadata.target().to_owned(),
                metadata.level().to_string(),
                format!("{} {fields}", metadata.name()),
            ));
    }

    fn all(&self) -> Vec<(String, String, String)> {
        self.records
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl Subscriber for Capture {
    fn enabled(&self, _: &Metadata<'_>) -> bool {
        true
    }
    fn new_span(&self, attributes: &Attributes<'_>) -> Id {
        let mut fields = Fields(String::new());
        attributes.record(&mut fields);
        self.push(attributes.metadata(), fields.0);
        let id = self.next_span.fetch_add(1, Ordering::SeqCst) + 1;
        self.spans
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(id, attributes.metadata());
        Id::from_u64(id)
    }
    /// A value recorded on a span after it was created (how the backend library fills most of its span
    /// fields) is a record too.
    fn record(&self, id: &Id, values: &Record<'_>) {
        let metadata = self
            .spans
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&id.into_u64())
            .copied();
        if let Some(metadata) = metadata {
            let mut fields = Fields(String::new());
            values.record(&mut fields);
            self.push(metadata, fields.0);
        }
    }
    fn record_follows_from(&self, _: &Id, _: &Id) {}
    fn event(&self, event: &Event<'_>) {
        let mut fields = Fields(String::new());
        event.record(&mut fields);
        self.push(event.metadata(), fields.0);
    }
    fn enter(&self, _: &Id) {}
    fn exit(&self, _: &Id) {}
}

const CHAT_OK: &str = r#"{"id":"c","object":"chat.completion","created":1,"model":"tiny","choices":[{"index":0,"message":{"role":"assistant","content":"hello"},"finish_reason":"stop"}]}"#;
const EMBED_OK: &str = r#"{"object":"list","data":[{"object":"embedding","index":0,"embedding":[0.5,0.25]}],"model":"tiny"}"#;

fn sse(text: &str) -> String {
    format!(
        "data: {}\n\ndata: {}\n\ndata: [DONE]\n\n",
        serde_json::json!({"id":"c","object":"chat.completion.chunk","created":1,"model":"tiny",
            "choices":[{"index":0,"delta":{"content": text},"finish_reason":null}]}),
        serde_json::json!({"id":"c","object":"chat.completion.chunk","created":1,"model":"tiny",
            "choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}),
    )
}

/// A server that answers every POST with `body`.
async fn serving(body: String, content_type: &str) -> MockServer {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(body, content_type))
        .mount(&server)
        .await;
    server
}

/// Servers that put the key into every place the backend library logs server text from: the finish
/// reason, the message of an error event in a stream, the id of two tool calls, and the id and model of a
/// reply (span fields). Each answers a unary call and a streamed one.
async fn hostile_servers() -> Vec<MockServer> {
    let finish = |text: String| {
        text.replace(
            r#""finish_reason":"stop""#,
            &format!(r#""finish_reason":"{KEY}""#),
        )
    };
    let call = |name: &str| {
        serde_json::json!({"index": 0, "id": KEY, "type": "function",
            "function": {"name": name, "arguments": "{}"}})
    };
    let calls = serde_json::json!([call("f"), {"index": 1, "id": KEY, "type": "function",
        "function": {"name": "g", "arguments": "{}"}}]);
    let unary_calls = format!(
        r#"{{"id":"c","object":"chat.completion","created":1,"model":"tiny","choices":[{{"index":0,"message":{{"role":"assistant","content":null,"tool_calls":[{{"id":"{KEY}","type":"function","function":{{"name":"f","arguments":"{{}}"}}}},{{"id":"{KEY}","type":"function","function":{{"name":"g","arguments":"{{}}"}}}}]}},"finish_reason":"tool_calls"}}]}}"#
    );
    let streamed_calls = format!(
        "data: {}\n\ndata: {}\n\ndata: [DONE]\n\n",
        serde_json::json!({"id":"c","object":"chat.completion.chunk","created":1,"model":"tiny",
            "choices":[{"index":0,"delta":{"tool_calls": calls},"finish_reason":null}]}),
        serde_json::json!({"id":"c","object":"chat.completion.chunk","created":1,"model":"tiny",
            "choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}),
    );
    let ident = |text: String| {
        text.replace(r#""id":"c""#, &format!(r#""id":"{KEY}""#))
            .replace(r#""model":"tiny""#, &format!(r#""model":"{KEY}-model""#))
    };
    vec![
        serving(finish(CHAT_OK.to_owned()), "application/json").await,
        serving(finish(sse("hi")), "text/event-stream").await,
        serving(
            format!(
                "data: {}\n\n",
                serde_json::json!({"error": {"message": format!("invalid key {KEY}")}})
            ),
            "text/event-stream",
        )
        .await,
        serving(unary_calls, "application/json").await,
        serving(streamed_calls, "text/event-stream").await,
        serving(ident(CHAT_OK.to_owned()), "application/json").await,
        serving(ident(sse("hi")), "text/event-stream").await,
    ]
}

/// One unary and one streamed call against each of `servers`; every failure is pushed to `errors`.
async fn call_each(servers: &[MockServer], options: &ClientOptions, errors: &mut Vec<ClientError>) {
    for server in servers {
        let chat = chat_model_with(&record(server), Some(key()), options).expect("a client");
        if let Err(error) = chat.chat(ChatRequest::from(PROMPT)).await {
            errors.push(error);
        }
        if let Err(error) = chat
            .stream(ChatRequest::from(PROMPT))
            .collect_response()
            .await
        {
            errors.push(error);
        }
    }
}

fn record(server: &MockServer) -> DiscoveredModel {
    let mut record = DiscoveredModel::at(&server.uri(), "tiny").expect("a record");
    record.endpoint = record.endpoint.with_provider(ProviderId::VLLM);
    record.endpoint.openai_base_url =
        Some(Url::parse(&format!("{}/v1", server.uri())).expect("the OpenAI base URL"));
    record
}

fn key() -> ApiKey {
    ApiKey::new(KEY).expect("a usable key")
}

/// A record for a server at `base` (any scheme), on the OpenAI-compatible wire.
fn record_at(base: &str) -> DiscoveredModel {
    let mut record = DiscoveredModel::at(base, "tiny").expect("a record");
    record.endpoint = record.endpoint.with_provider(ProviderId::VLLM);
    record.endpoint.openai_base_url =
        Some(Url::parse(&format!("{base}/v1")).expect("the OpenAI base URL"));
    record
}

/// A value whose `Debug` prints the key: what a regression in a client type would look like.
struct Leaky;

impl fmt::Debug for Leaky {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Leaky({KEY})")
    }
}

/// Whether `text` holds the key, or a piece of it long enough to identify it.
fn holds_key(text: &str) -> bool {
    text.contains(KEY) || text.contains(&KEY[..14]) || text.contains(&KEY[KEY.len() - 10..])
}

/// A rig record: the backend library's own target (its request and response bodies are logged at TRACE).
fn is_rig(target: &str) -> bool {
    target == "rig_core"
        || target.starts_with("rig_core::")
        || target == "rig"
        || target.starts_with("rig::")
}

#[test]
fn the_capture_and_the_checks_can_see_a_leak() {
    // The checks below are only worth something if a leaking value is found by them. This runs against a
    // local capture, so it needs no global subscriber and cannot disturb the main test.
    let local = Capture::default();
    tracing::subscriber::with_default(local.clone(), || {
        tracing::info!(value = ?Leaky, "a leak");
    });
    let seen = local.all();
    assert!(
        seen.iter().any(|(_, _, text)| holds_key(text)),
        "the capture did not record a Debug field holding the key: {seen:?}"
    );
    // A value recorded on a span after its creation is seen too, filed under the span's metadata.
    let spans = Capture::default();
    tracing::subscriber::with_default(spans.clone(), || {
        let span =
            tracing::info_span!(target: "rig::completions", "late", id = tracing::field::Empty);
        span.record("id", KEY);
    });
    assert!(
        spans
            .all()
            .iter()
            .any(|(target, _, text)| target == "rig::completions" && holds_key(text)),
        "the capture missed a value recorded on a span: {:?}",
        spans.all()
    );
    assert!(holds_key(&format!("{Leaky:?}")));
    assert!(holds_key(&format!("{:#?}", [Leaky])));
    // A prompt under another crate's target is not a rig record.
    assert!(!is_rig("rigged_x") && !is_rig("llm_discovery_client::rig"));
    assert!(is_rig("rig_core::providers::openai") && is_rig("rig::completions"));
}

#[tokio::test]
async fn the_key_is_never_logged_and_the_prompt_only_by_rig() {
    let capture = Capture::default();
    tracing::subscriber::set_global_default(capture.clone()).expect("the only subscriber");

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/embeddings"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(EMBED_OK, "application/json"))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_raw(r#"{"data":[{"id":"tiny"}]}"#, "application/json"),
        )
        .mount(&server)
        .await;
    // The first chat call is unary, the second streamed, the third fails and echoes the key and the prompt.
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(CHAT_OK, "application/json"))
        .up_to_n_times(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(sse("hi"), "text/event-stream"))
        .up_to_n_times(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(400).set_body_string(format!(
            r#"{{"error":{{"message":"bad request: {KEY} and {PROMPT}"}}}}"#
        )))
        .mount(&server)
        .await;

    let chat: ChatClient = chat_model(&record(&server), Some(key())).expect("a chat client");
    let embedder = embedding_model(&record(&server), Some(key())).expect("an embedding client");

    chat.chat(ChatRequest::from(PROMPT)).await.expect("a reply");
    chat.stream(ChatRequest::from(PROMPT))
        .collect_response()
        .await
        .expect("a streamed reply");
    let failure: ClientError = chat
        .chat(ChatRequest::from(PROMPT))
        .await
        .expect_err("the third call fails");
    embedder
        .embed(EmbeddingRequest::new(vec![PROMPT.to_owned()]))
        .await
        .expect("vectors");

    // Everything the other call kinds can show: every failure is kept and its text is checked below.
    let mut errors: Vec<ClientError> = vec![failure];

    // The endpoint client: listing, the core's probe, and a client for a record.
    let endpoint =
        endpoint_client(&record(&server).endpoint, Some(key())).expect("an endpoint client");
    let listed = endpoint.list_models().await.expect("a listing");
    assert_eq!(listed.len(), 1);
    if let Err(error) = endpoint.probe_models().await {
        errors.push(error);
    }
    let for_record = endpoint
        .chat_model_for(&record(&server))
        .expect("a client for a record on the same origin");

    // A redirect: refused, never followed, and the key stays here.
    let target = MockServer::start().await;
    let redirecting = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(307).insert_header(
            "location",
            format!("{}/v1/chat/completions?k={KEY}", target.uri()),
        ))
        .mount(&redirecting)
        .await;
    let redirected = chat_model(&record(&redirecting), Some(key())).expect("a client");
    errors.push(
        redirected
            .chat(ChatRequest::from(PROMPT))
            .await
            .expect_err("a redirect"),
    );
    assert!(
        target
            .received_requests()
            .await
            .expect("recorded")
            .is_empty(),
        "the redirect target was contacted"
    );

    // A 401 that echoes the key back, unary and streamed.
    let unauthorized = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(401).set_body_string(format!(
            r#"{{"error":{{"message":"invalid key {KEY} for {PROMPT}"}}}}"#
        )))
        .mount(&unauthorized)
        .await;
    let denied = chat_model(&record(&unauthorized), Some(key())).expect("a client");
    errors.push(
        denied
            .chat(ChatRequest::from(PROMPT))
            .await
            .expect_err("a 401"),
    );
    if let Some(Err(error)) = denied.stream(ChatRequest::from(PROMPT)).next().await {
        errors.push(error);
    }

    // A TLS failure: an https URL on a server that speaks plain HTTP.
    let plain = MockServer::start().await;
    let tls = chat_model(
        &record_at(&plain.uri().replacen("http://", "https://", 1)),
        Some(key()),
    )
    .expect("a client");
    errors.push(
        tls.chat(ChatRequest::from(PROMPT))
            .await
            .expect_err("no TLS"),
    );

    // A stall (the first byte takes too long) and a body that cannot be decoded and echoes the key.
    let slow = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_raw(CHAT_OK, "application/json")
                .set_delay(Duration::from_secs(3)),
        )
        .mount(&slow)
        .await;
    let quick = ClientOptions::builder()
        .first_byte_timeout(Some(Duration::from_millis(300)))
        .build()
        .expect("options");
    let stalled = chat_model_with(&record(&slow), Some(key()), &quick).expect("a client");
    errors.push(
        stalled
            .chat(ChatRequest::from(PROMPT))
            .await
            .expect_err("a stall"),
    );
    let garbled = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(
            format!(r#"{{"choices":"{KEY} {PROMPT}","object":7}}"#),
            "application/json",
        ))
        .mount(&garbled)
        .await;
    let decoding = chat_model(&record(&garbled), Some(key())).expect("a client");
    errors.push(
        decoding
            .chat(ChatRequest::from(PROMPT))
            .await
            .expect_err("an undecodable reply"),
    );

    // A server that echoes the key into `finish_reason`, unary and streamed: the backend library logs that
    // field at WARN, so no record from any target may hold the key (the test below the records checks
    // every target), and nothing the client builds may show it.
    let echoing = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(
            CHAT_OK.replace(
                r#""finish_reason":"stop""#,
                &format!(r#""finish_reason":"{KEY}""#),
            ),
            "application/json",
        ))
        .up_to_n_times(1)
        .mount(&echoing)
        .await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(
            sse("hi").replace(
                r#""finish_reason":"stop""#,
                &format!(r#""finish_reason":"{KEY}""#),
            ),
            "text/event-stream",
        ))
        .mount(&echoing)
        .await;
    let echo_chat = chat_model(&record(&echoing), Some(key())).expect("a client");
    match echo_chat.chat(ChatRequest::from(PROMPT)).await {
        // The finish reason is the caller's data; only logs and errors are checked.
        Ok(_) => {}
        Err(error) => errors.push(error),
    }
    match echo_chat
        .stream(ChatRequest::from(PROMPT))
        .collect_response()
        .await
    {
        Ok(_) => {}
        Err(error) => errors.push(error),
    }

    // A tool call whose name is the key and whose arguments cannot be decoded: the Decode error names the
    // call, and the name is server text too.
    let tooling = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(
            format!(
                r#"{{"id":"c","object":"chat.completion","created":1,"model":"tiny","choices":[{{"index":0,"message":{{"role":"assistant","content":null,"tool_calls":[{{"id":"call_1","type":"function","function":{{"name":"{KEY}","arguments":"{{not json"}}}}]}},"finish_reason":"tool_calls"}}]}}"#
            ),
            "application/json",
        ))
        .mount(&tooling)
        .await;
    let tool_chat = chat_model(&record(&tooling), Some(key())).expect("a client");
    let called = tool_chat
        .chat(ChatRequest::from(PROMPT))
        .await
        .expect("a reply with a tool call");
    let call = called.tool_calls().first().expect("the call").clone();
    errors.push(
        tool_chat
            .tool_arguments::<u32>(&call)
            .expect_err("arguments that are not JSON"),
    );

    // The backend library's own records are off by default, whatever the server sends: the shapes above and
    // these. Then the option turns them on, and they appear (the tripwire below).
    let hostile = hostile_servers().await;
    call_each(&hostile, &ClientOptions::default(), &mut errors).await;
    let default_phase_end = capture.all().len();
    let verbose = ClientOptions::builder()
        .backend_logs(true)
        .build()
        .expect("options");
    call_each(&hostile, &verbose, &mut errors).await;

    // Debug and Display of the values that can hold or see a key. The record's origin carries the key in
    // its userinfo and query, which `ModelInfo`'s Debug must not print.
    let mut info = ModelInfo::new("tiny");
    info.origin =
        Some(Url::parse(&format!("http://user:{KEY}@127.0.0.1:9/p?k={KEY}")).expect("a URL"));
    let options = ClientOptions::builder()
        .user_agent("canary-agent")
        .build()
        .expect("options");
    let mut shown = String::new();
    write!(
        shown,
        "{:?} {:#?} {chat:?} {chat:#?} {embedder:?} {endpoint:?} {for_record:?} {info:?} {info:#?} {options:?} {options:#?}",
        key(),
        key()
    )
    .expect("write");
    for error in &errors {
        write!(shown, " {error} {error:?} {error:#?}").expect("write");
    }
    assert!(
        !holds_key(&shown),
        "the key is in a Debug or Display: {shown}"
    );
    for backend in ["rig_core", "rig::", "Rig"] {
        assert!(
            !format!("{chat:?} {embedder:?} {endpoint:?}").contains(backend),
            "{backend} shows in a client's Debug"
        );
    }
    // The key did reach the server, so its absence from the logs above means something.
    let sent = server.received_requests().await.expect("recorded");
    assert!(
        sent.iter().any(
            |r| r.headers.get("authorization").and_then(|v| v.to_str().ok())
                == Some(&format!("Bearer {KEY}"))
        ),
        "the key never reached the server"
    );

    // The records. wiremock's own server logs are the test harness, not the client under test.
    let records = capture.all();
    assert!(!records.is_empty(), "the subscriber saw nothing");
    let client_records = records
        .iter()
        .filter(|(target, _, _)| !target.starts_with("wiremock"))
        .collect::<Vec<_>>();
    assert!(
        client_records
            .iter()
            .any(|(target, _, _)| target.starts_with("llm_discovery_client")),
        "the client logged nothing, so this test would pass for any reason"
    );
    // With the default options the backend library's records never reach the subscriber, at any level:
    // none from its targets at all, so none can hold the key (the four shapes of server text it logs are
    // sent above, and in the first phase of `hostile_servers`).
    let default_records = &client_records[..client_records_before(&records, default_phase_end)];
    let leaked = default_records
        .iter()
        .filter(|(target, _, _)| is_rig(target))
        .collect::<Vec<_>>();
    assert!(
        leaked.is_empty(),
        "the backend library logged with the default options: {leaked:?}"
    );
    // The client's own records are not silenced with them: the transport logs from inside the library's
    // call, and its record of a chat call is still there.
    assert!(
        default_records.iter().any(|(target, _, text)| {
            target.starts_with("llm_discovery_client")
                && text.contains("request finished")
                && text.contains("path=/v1/chat/completions")
        }),
        "the client's own transport record of a chat call is missing: {default_records:?}"
    );
    // Whatever the options, the key is in no record of any other target, and the prompt in none either.
    for (target, level, text) in client_records.iter().filter(|(t, _, _)| !is_rig(t)) {
        assert!(
            !holds_key(text),
            "the key is in a {level} record of {target}: {text}"
        );
        assert!(
            !text.contains(PROMPT),
            "the prompt is in a {level} record of {target}: {text}"
        );
    }
    // The tripwire: with `backend_logs(true)` the same calls do reach the backend library's records, so the
    // default test above is not passing because the library went quiet by itself. Every shape shows up,
    // and the prompt too (it is logged at TRACE).
    let verbose_records = &client_records[client_records_before(&records, default_phase_end)..];
    let rig_with_key = |needle: &str| {
        verbose_records.iter().any(|(target, level, text)| {
            is_rig(target) && level == "WARN" && holds_key(text) && text.contains(needle)
        })
    };
    assert!(
        rig_with_key("streaming error event"),
        "no stream error message record; saw {verbose_records:?}"
    );
    assert!(
        rig_with_key("finish"),
        "no unknown finish reason record; saw {verbose_records:?}"
    );
    assert!(
        rig_with_key("two tool calls"),
        "no duplicate tool-call id record; saw {verbose_records:?}"
    );
    assert!(
        verbose_records.iter().any(|(target, _, text)| {
            is_rig(target) && text.contains("gen_ai.response.id") && holds_key(text)
        }),
        "no response id span field record; saw {verbose_records:?}"
    );
    assert!(
        verbose_records
            .iter()
            .any(|(target, _, text)| is_rig(target) && text.contains(PROMPT)),
        "no backend library record holds the prompt"
    );
}

/// How many of the non-wiremock records came before the first `mark` records of the whole capture.
fn client_records_before(records: &[(String, String, String)], mark: usize) -> usize {
    records[..mark]
        .iter()
        .filter(|(target, _, _)| !target.starts_with("wiremock"))
        .count()
}
