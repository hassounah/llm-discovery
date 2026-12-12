//! T7, per provider: core scan fixture, then `probe_with`, then `DiscoveredModel`, then chat, stream, a tool
//! round trip and embeddings; the same again from a hand-built record (D43); the `auth-ok` and `auth-required`
//! fixtures; the Ollama `/v1` override.
//!
//! The scan replies are the core's fixtures; the chat replies are this crate's (`tests/fixtures/<p>/chat`),
//! both replayed on one `wiremock` server. Every fixture is synthetic: see `tests/fixtures/SYNTHETIC.md`.

#![allow(clippy::expect_used)] // test helpers outside `#[test]` fns

mod support;

use llm_discovery::{
    Credential, Credentials, HostMatcher, ProbeReport, Providers, ScanOptions, probe_with,
};
use llm_discovery_client::{
    ApiKey, ChatEvent, ChatRequest, ClientError, ClientOptions, DiscoveredEndpoint,
    DiscoveredModel, EmbeddingRequest, FinishReason, Message, ModelCard, Protocol, ProviderId,
    ToolOutput, ToolSpec, Url, chat_model, chat_model_with, embedding_model, endpoint_client,
};
use serde_json::{Value, json};
use support::fixtures::{
    Replies, bearer, manifest, mount_chat, mount_manifest, mount_unauthorized,
};
use wiremock::MockServer;

/// The eleven built-in providers and the core scan fixture each one is replayed from.
const PROVIDERS: [(&str, &str); 11] = [
    ("ollama", "default"),
    ("vllm", "default"),
    ("sglang", "default"),
    ("llama_cpp", "single"),
    ("lm_studio", "v1"),
    ("koboldcpp", "default"),
    ("tabby_api", "default"),
    ("localai", "default"),
    ("xinference", "default"),
    ("tgi", "default"),
    ("litellm", "default"),
];

const KEY: &str = "sk-provider-canary-3d9f2a1c";

fn provider_id(name: &str) -> ProviderId {
    name.parse().expect("a provider id")
}

/// A record built by hand, as an application would (D43): the endpoint, its provider, and for an
/// OpenAI-compatible server its `/v1` URL.
fn hand_built(base: &str, provider: &str, model: &str) -> DiscoveredModel {
    let origin = Url::parse(base).expect("the server URL");
    let mut endpoint = DiscoveredEndpoint::new(&origin)
        .expect("an origin")
        .with_provider(provider_id(provider));
    if provider != "ollama" {
        endpoint = endpoint
            .with_openai_base_url(Url::parse(&format!("{base}/v1")).expect("the OpenAI base URL"));
    }
    DiscoveredModel::new(endpoint, ModelCard::new_checked(model).expect("a model id"))
}

async fn probe(server: &MockServer, key: Option<&str>, who: &str) -> ProbeReport {
    let mut builder = ScanOptions::builder();
    if let Some(key) = key {
        let port = Url::parse(&server.uri())
            .expect("url")
            .port()
            .expect("a port");
        builder = builder.credentials(Credentials::new().for_host(
            HostMatcher::Endpoint {
                host: "127.0.0.1".to_owned(),
                port,
            },
            Credential::bearer(key),
        ));
    }
    let result = probe_with(
        &server.uri(),
        &Providers::builtin(),
        &builder.build().expect("scan options"),
    )
    .await;
    match result {
        Ok(report) => report,
        Err(error) => {
            let seen = server.received_requests().await.unwrap_or_default();
            let lines: Vec<String> = seen
                .iter()
                .map(|r| {
                    let auth = r.headers.get("authorization").is_some();
                    format!("{} {} authorization={auth}", r.method, r.url.path())
                })
                .collect();
            panic!(
                "{who}: the scan fixture is not identified: {error}\n{}",
                lines.join("\n")
            )
        }
    }
}

/// Chat, stream, a tool round trip and an embedding through the client for `record`; checks what came back
/// against the fixture and what the server saw against the wire the provider uses.
async fn exercise(
    server: &MockServer,
    record: &DiscoveredModel,
    replies: &Replies,
    key: Option<&str>,
) {
    let api_key = key.map(|k| ApiKey::new(k).expect("a key"));
    let chat = chat_model(record, api_key.clone()).expect("a chat client");

    // Unary.
    let reply = chat.chat("Say hello.").await.expect("a reply");
    assert_eq!(reply.text(), replies.text("text"));
    assert_eq!(reply.finish_reason, FinishReason::Stop);
    if let Some(reasoning) = replies.json["reasoning"].as_str() {
        assert_eq!(reply.message.reasoning.as_deref(), Some(reasoning));
    }

    // Streamed.
    let mut text = String::new();
    let done = chat
        .stream(ChatRequest::from("Say hello."))
        .collect_with(|event| {
            if let ChatEvent::TextDelta(piece) = event {
                text.push_str(piece);
            }
        })
        .await
        .expect("a streamed reply");
    assert_eq!(text, replies.text("stream_text"));
    assert_eq!(done.text(), text);
    assert_eq!(done.finish_reason, FinishReason::Stop);

    // A tool round trip.
    let tool = ToolSpec::new(
        "get_weather",
        "The weather in a city.",
        json!({"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}),
    );
    let mut history = vec![Message::human("What is the weather in Oslo?")];
    let reply = chat
        .chat(ChatRequest::new(history.clone()).tool(tool.clone()))
        .await
        .expect("a tool call");
    assert_eq!(
        reply.finish_reason,
        FinishReason::ToolCalls,
        "{:?}",
        reply.finish_reason
    );
    let call = reply.tool_calls().first().expect("one tool call").clone();
    assert_eq!(
        call.name,
        replies.json["tool_call"]["name"].as_str().expect("name")
    );
    let arguments: Value = call.arguments_as().expect("object arguments");
    assert_eq!(arguments, replies.json["tool_call"]["arguments"]);
    history.push(Message::Ai(reply.message.clone()));
    history.push(Message::tool(&call, ToolOutput::text("cold")));
    let reply = chat
        .chat(ChatRequest::new(history).tool(tool))
        .await
        .expect("the answer after the tool result");
    assert_eq!(reply.text(), replies.text("final_text"));

    // Embeddings.
    let embedder = embedding_model(record, api_key).expect("an embedding client");
    let vectors = embedder
        .embed(EmbeddingRequest::new(vec!["a text".to_owned()]))
        .await
        .expect("vectors");
    let width =
        usize::try_from(replies.json["embed_width"].as_u64().expect("a width")).expect("usize");
    assert_eq!(vectors.len(), 1);
    assert_eq!(vectors.dimensions(), Some(width));

    // What the server saw: the provider's own paths, and the key on every request when one was given.
    let seen = server.received_requests().await.expect("recorded requests");
    let posts: Vec<_> = seen
        .iter()
        .filter(|r| r.method.as_str() == "POST")
        .collect();
    assert!(
        posts.iter().any(|r| r.url.path() == replies.chat_path()),
        "chat path"
    );
    assert!(
        posts.iter().any(|r| r.url.path() == replies.embed_path()),
        "embed path"
    );
    for request in &posts {
        if request.url.path() == replies.chat_path() || request.url.path() == replies.embed_path() {
            let sent = request
                .headers
                .get("authorization")
                .map(|v| v.to_str().expect("ascii").to_owned());
            assert_eq!(sent, key.map(bearer), "{}", request.url.path());
        }
    }
}

#[tokio::test]
async fn every_provider_works_from_a_scanned_record() {
    for (provider, label) in PROVIDERS {
        let server = MockServer::start().await;
        let scan = manifest(provider, label);
        mount_manifest(&server, &scan, None).await;
        let replies = Replies::load(provider);
        mount_chat(&server, &replies, None).await;

        let report = probe(&server, None, provider).await;
        assert_eq!(
            report.endpoint.provider.as_ref().map(ProviderId::as_str),
            Some(scan.expected_provider.as_str()),
            "{provider}/{label}: identified as"
        );
        let record = report
            .models
            .first()
            .unwrap_or_else(|| panic!("{provider}: no models"));
        exercise(&server, record, &replies, None).await;
    }
}

#[tokio::test]
async fn every_provider_and_the_fallback_work_from_a_hand_built_record() {
    let names = PROVIDERS
        .iter()
        .map(|(name, _)| *name)
        .chain(["openai_compatible"]);
    for provider in names {
        let server = MockServer::start().await;
        let replies = Replies::load(provider);
        mount_chat(&server, &replies, None).await;
        let record = hand_built(&server.uri(), provider, "some-model");
        exercise(&server, &record, &replies, None).await;
    }
}

#[tokio::test]
async fn a_provider_the_core_does_not_know_uses_the_generic_openai_wire() {
    let server = MockServer::start().await;
    let replies = Replies::load("openai_compatible");
    mount_chat(&server, &replies, None).await;
    let origin = Url::parse(&server.uri()).expect("url");
    let endpoint = DiscoveredEndpoint::new(&origin)
        .expect("an origin")
        .with_provider(ProviderId::custom("my-gateway").expect("a custom id"))
        .with_openai_base_url(Url::parse(&format!("{}/v1", server.uri())).expect("url"));
    let record = DiscoveredModel::new(endpoint, ModelCard::new_checked("m").expect("id"));
    exercise(&server, &record, &replies, None).await;
}

#[tokio::test]
async fn auth_ok_sends_the_key_as_a_bearer_on_every_call() {
    for (provider, _) in PROVIDERS {
        let server = MockServer::start().await;
        let ok = manifest(provider, "auth-ok");
        let replies = Replies::load(provider);
        // The scan replies are the ones an authenticated scan gets (the core tests the 401 handshake itself);
        // the chat routes answer only a request that carries the key.
        mount_manifest(&server, &ok, None).await;
        mount_chat(&server, &replies, Some(KEY)).await;
        mount_unauthorized(&server, &replies).await;

        let report = probe(&server, Some(KEY), provider).await;
        let record = report
            .models
            .first()
            .unwrap_or_else(|| panic!("{provider}: no models"));
        exercise(&server, record, &replies, Some(KEY)).await;
    }
}

#[tokio::test]
async fn auth_required_without_a_key_is_unauthorized_with_key_sent_false() {
    for (provider, _) in PROVIDERS {
        let server = MockServer::start().await;
        let replies = Replies::load(provider);
        mount_chat(&server, &replies, Some(KEY)).await;
        mount_unauthorized(&server, &replies).await;
        let record = hand_built(&server.uri(), provider, "some-model");

        let chat = chat_model(&record, None).expect("a client");
        let error = chat.chat("hi").await.expect_err("no key");
        assert!(
            matches!(
                error,
                ClientError::Unauthorized {
                    key_sent: false,
                    ..
                }
            ),
            "{provider}: {error:?}"
        );
        let first = chat.stream(ChatRequest::from("hi")).next().await;
        assert!(
            matches!(
                first,
                Some(Err(ClientError::Unauthorized {
                    key_sent: false,
                    ..
                }))
            ),
            "{provider}: {first:?}"
        );
        let embedder = embedding_model(&record, None).expect("a client");
        let error = embedder
            .embed(EmbeddingRequest::new(vec!["x".to_owned()]))
            .await
            .expect_err("no key");
        assert!(
            matches!(
                error,
                ClientError::Unauthorized {
                    key_sent: false,
                    ..
                }
            ),
            "{provider}: {error:?}"
        );

        // A wrong key says the key was sent.
        let wrong = chat_model(
            &record,
            Some(ApiKey::new("sk-wrong-key-0000").expect("key")),
        )
        .expect("a client");
        let error = wrong.chat("hi").await.expect_err("the wrong key");
        assert!(
            matches!(error, ClientError::Unauthorized { key_sent: true, .. }),
            "{provider}: {error:?}"
        );
        assert!(!format!("{error} {error:?}").contains("sk-wrong-key-0000"));
    }
}

#[tokio::test]
async fn an_ollama_record_can_be_sent_to_its_openai_endpoint() {
    let server = MockServer::start().await;
    // The server is Ollama, but the caller asks for the OpenAI-compatible wire on `/v1`.
    let replies = Replies::load("vllm");
    mount_chat(&server, &replies, None).await;
    let record = {
        let origin = Url::parse(&server.uri()).expect("url");
        let endpoint = DiscoveredEndpoint::new(&origin)
            .expect("an origin")
            .with_provider(ProviderId::OLLAMA)
            .with_openai_base_url(Url::parse(&format!("{}/v1", server.uri())).expect("url"));
        DiscoveredModel::new(
            endpoint,
            ModelCard::new_checked("llama3.2:latest").expect("id"),
        )
    };
    // Auto picks the native wire for a trusted Ollama record, so the override has to be asked for.
    let options = ClientOptions::builder()
        .protocol(Protocol::OpenAiCompatible)
        .build()
        .expect("options");
    let chat = chat_model_with(&record, None, &options).expect("a client");
    let reply = chat.chat("hi").await.expect("a reply");
    assert_eq!(reply.text(), replies.text("text"));
    let seen = server.received_requests().await.expect("recorded");
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].url.path(), "/v1/chat/completions");

    // And without the override the same record goes to the native route, which this server does not serve.
    let native = chat_model(&record, None).expect("a client");
    assert!(native.chat("hi").await.is_err());
    let seen = server.received_requests().await.expect("recorded");
    assert_eq!(seen.last().expect("a request").url.path(), "/api/chat");
}

/// The ids the core fixture lists on the route `list_models` reads (`/v1/models`, or `/api/tags` for Ollama).
fn listed_ids(provider: &str, scan: &support::fixtures::Manifest) -> Vec<String> {
    let route = if provider == "ollama" {
        "/api/tags"
    } else {
        "/v1/models"
    };
    let entry = scan
        .entries
        .iter()
        .find(|e| e.method == "GET" && e.path == route)
        .unwrap_or_else(|| panic!("{provider}: the fixture has no {route}"));
    let body: Value = serde_json::from_str(&entry.body).expect("a JSON body");
    let list = if provider == "ollama" {
        &body["models"]
    } else {
        &body["data"]
    };
    list.as_array()
        .expect("a list")
        .iter()
        .map(|m| {
            m[if provider == "ollama" { "name" } else { "id" }]
                .as_str()
                .expect("an id")
                .to_owned()
        })
        .collect()
}

#[tokio::test]
async fn the_lightweight_list_models_returns_the_fixture_ids_for_every_provider() {
    for (provider, label) in PROVIDERS {
        let server = MockServer::start().await;
        let scan = manifest(provider, label);
        mount_manifest(&server, &scan, None).await;
        let report = probe(&server, None, provider).await;
        let want = listed_ids(provider, &scan);

        for (how, endpoint) in [
            ("scanned", report.endpoint.clone()),
            (
                "hand-built",
                hand_built(&server.uri(), provider, "x").endpoint,
            ),
        ] {
            let client = endpoint_client(&endpoint, None).expect("an endpoint client");
            let models = client.list_models().await.expect("a listing");
            let got: Vec<&str> = models.iter().map(|m| m.id()).collect();
            assert_eq!(got, want, "{provider} ({how})");
            // The lightweight listing: basic cards, this client's endpoint, no enrichment.
            assert!(
                models.iter().all(|m| !m.card.enriched),
                "{provider} ({how})"
            );
            assert!(
                models.iter().all(|m| m.endpoint == endpoint),
                "{provider} ({how})"
            );
        }
        // One GET per call, on the provider's own route, and nothing else.
        let seen = server.received_requests().await.expect("recorded");
        let route = if provider == "ollama" {
            "/api/tags"
        } else {
            "/v1/models"
        };
        let listed = seen.iter().filter(|r| r.url.path() == route).count();
        assert!(listed >= 2, "{provider}: {listed} GETs of {route}");
    }
}
