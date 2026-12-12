//! T2 endpoint rows: the endpoint client is bound to one request origin (D6). `list_models` is one GET on
//! that origin; `probe_models` and `chat_model_for` refuse another origin before any I/O.

#![allow(clippy::expect_used)] // test helpers outside `#[test]` fns

use llm_discovery_client::{
    ApiKey, ChatModel, ClientError, ClientOptions, DiscoveredEndpoint, DiscoveredModel,
    EmbeddingModel, EmbeddingRequest, EndpointClient, ModelCard, NoEndpointReason, Protocol,
    ProviderId, Support, Url, endpoint_client, endpoint_client_with,
};
use static_assertions::assert_impl_all;
use wiremock::matchers::{header, method, path, query_param};
use wiremock::{Mock, MockServer, ResponseTemplate};

assert_impl_all!(EndpointClient: Clone, Send, Sync, std::fmt::Debug);

const CANARY: &str = "s3cr3t-canary-0123456789";

fn url(text: &str) -> Url {
    Url::parse(text).expect("url")
}

fn endpoint(uri: &str, provider: ProviderId) -> DiscoveredEndpoint {
    DiscoveredEndpoint::new(&url(uri))
        .expect("endpoint")
        .with_provider(provider)
}

fn openai_endpoint(uri: &str, provider: ProviderId) -> DiscoveredEndpoint {
    endpoint(uri, provider).with_openai_base_url(url(&format!("{uri}/v1")))
}

fn json(body: &str) -> ResponseTemplate {
    ResponseTemplate::new(200).set_body_raw(body, "application/json")
}

async fn requests(server: &MockServer) -> usize {
    server.received_requests().await.expect("recorded").len()
}

#[tokio::test]
async fn an_empty_model_id_is_refused_on_the_first_call_and_sends_nothing() {
    let server = MockServer::start().await;
    let client =
        endpoint_client(&openai_endpoint(&server.uri(), ProviderId::VLLM), None).expect("client");
    let chat = client.chat_model("");
    assert!(matches!(
        chat.chat("hi").await,
        Err(ClientError::InvalidRequest { .. })
    ));
    assert!(matches!(
        chat.stream("hi").next().await,
        Some(Err(ClientError::InvalidRequest { .. }))
    ));
    assert!(matches!(
        client.chat_model("tiny").with_model("").chat("hi").await,
        Err(ClientError::InvalidRequest { .. })
    ));
    let embedder = client.embedding_model("  ");
    assert!(matches!(
        embedder
            .embed(EmbeddingRequest::new(vec!["a".to_owned()]))
            .await,
        Err(ClientError::InvalidRequest { .. })
    ));
    assert!(matches!(
        embedder
            .with_model("")
            .embed(EmbeddingRequest::new(vec!["a".to_owned()]))
            .await,
        Err(ClientError::InvalidRequest { .. })
    ));
    assert_eq!(requests(&server).await, 0);
}

#[tokio::test]
async fn the_openai_wire_lists_models_with_one_get_and_basic_cards() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .and(header("authorization", format!("Bearer {CANARY}").as_str()))
        .respond_with(json(
            r#"{"object":"list","data":[{"id":"alpha"},{"id":""},{"id":"be\u200bta"},{"id":"gamma"}]}"#,
        ))
        .expect(1)
        .mount(&server)
        .await;
    let ep = openai_endpoint(&server.uri(), ProviderId::VLLM);
    let client = endpoint_client(&ep, Some(ApiKey::new(CANARY).expect("key"))).expect("client");
    assert_eq!(client.origin().as_str(), format!("{}/", server.uri()));
    let models = client.list_models().await.expect("a list");
    let ids: Vec<&str> = models.iter().map(DiscoveredModel::id).collect();
    assert_eq!(
        ids,
        ["alpha", "gamma"],
        "empty and hidden-character ids are dropped"
    );
    for model in &models {
        assert_eq!(model.endpoint, ep);
        assert!(!model.card.enriched, "{model:?}");
    }
    let chat = client.chat_model_for(&models[0]).expect("same origin");
    assert_eq!(
        chat.supports(&llm_discovery_client::ModelFeature::Tools),
        Support::Unknown
    );
    assert_eq!(requests(&server).await, 1, "one GET, nothing else");
}

#[tokio::test]
async fn ollama_native_lists_from_api_tags() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/api/tags"))
        .respond_with(json(
            r#"{"models":[{"name":"llama3:latest","model":"llama3:latest"},{"model":"only-model"}]}"#,
        ))
        .expect(1)
        .mount(&server)
        .await;
    let client =
        endpoint_client(&endpoint(&server.uri(), ProviderId::OLLAMA), None).expect("client");
    let models = client.list_models().await.expect("a list");
    let ids: Vec<&str> = models.iter().map(DiscoveredModel::id).collect();
    assert_eq!(ids, ["llama3:latest", "only-model"]);
}

#[tokio::test]
async fn same_origin_pages_are_followed_and_another_origin_is_refused_before_any_request() {
    let server = MockServer::start().await;
    let other = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(json(
            r#"{"data":[{"id":"one"}],"next":"/v1/models?page=2"}"#,
        ))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .and(query_param("page", "2"))
        .respond_with(json(r#"{"data":[{"id":"two"}]}"#))
        .with_priority(1)
        .mount(&server)
        .await;
    let client =
        endpoint_client(&openai_endpoint(&server.uri(), ProviderId::VLLM), None).expect("client");
    let ids: Vec<String> = client
        .list_models()
        .await
        .expect("both pages")
        .iter()
        .map(|m| m.id().to_owned())
        .collect();
    assert_eq!(ids, ["one", "two"]);

    // A next link to another origin is never requested.
    let evil = MockServer::start().await;
    let next = format!(
        r#"{{"data":[{{"id":"one"}}],"next":"{}/v1/models"}}"#,
        other.uri()
    );
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(json(&next))
        .mount(&evil)
        .await;
    let client =
        endpoint_client(&openai_endpoint(&evil.uri(), ProviderId::VLLM), None).expect("client");
    let error = client.list_models().await.expect_err("refused");
    assert!(matches!(error, ClientError::Decode { .. }), "{error:?}");
    assert_eq!(requests(&other).await, 0, "the other origin got nothing");
}

#[tokio::test]
async fn list_errors_are_typed_and_a_key_never_shows() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(401).set_body_string("no"))
        .mount(&server)
        .await;
    let client = endpoint_client(
        &openai_endpoint(&server.uri(), ProviderId::VLLM),
        Some(ApiKey::new(CANARY).expect("key")),
    )
    .expect("client");
    let error = client.list_models().await.expect_err("401");
    assert!(
        matches!(error, ClientError::Unauthorized { key_sent: true, .. }),
        "{error:?}"
    );
    assert!(!format!("{error} {error:?} {client:?}").contains(CANARY));

    let bad = MockServer::start().await;
    Mock::given(method("GET"))
        .respond_with(json("not json"))
        .mount(&bad)
        .await;
    let client =
        endpoint_client(&openai_endpoint(&bad.uri(), ProviderId::VLLM), None).expect("client");
    assert!(matches!(
        client.list_models().await,
        Err(ClientError::Decode { .. })
    ));
}

#[tokio::test]
async fn list_models_goes_only_to_the_bound_origin_for_a_cross_origin_record() {
    let discovery = MockServer::start().await;
    let gateway = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(json(r#"{"data":[{"id":"gw"}]}"#))
        .expect(1)
        .mount(&gateway)
        .await;
    let ep = endpoint(&discovery.uri(), ProviderId::VLLM)
        .with_openai_base_url(url(&format!("{}/v1", gateway.uri())));
    let client = endpoint_client(&ep, Some(ApiKey::new(CANARY).expect("key"))).expect("client");
    assert_eq!(client.origin().as_str(), format!("{}/", gateway.uri()));
    assert_eq!(client.list_models().await.expect("list").len(), 1);
    assert_eq!(requests(&discovery).await, 0);

    // The probe is for base_url, which is not the bound origin: refused before any I/O.
    let error = client.probe_models().await.expect_err("refused");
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
    assert_eq!(requests(&discovery).await, 0);
    assert_eq!(requests(&gateway).await, 1);
}

#[tokio::test]
async fn chat_model_for_requires_the_bound_origin() {
    let server = MockServer::start().await;
    let other = MockServer::start().await;
    let client =
        endpoint_client(&openai_endpoint(&server.uri(), ProviderId::VLLM), None).expect("client");
    let same = DiscoveredModel::new(
        openai_endpoint(&server.uri(), ProviderId::VLLM),
        ModelCard::new("m"),
    );
    let chat = client.chat_model_for(&same).expect("same origin");
    assert_eq!(chat.model_id(), "m");
    assert_eq!(chat.protocol(), Protocol::OpenAiCompatible);

    let elsewhere = DiscoveredModel::new(
        openai_endpoint(&other.uri(), ProviderId::VLLM),
        ModelCard::new("m"),
    );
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
    // An unusable record keeps its own reason.
    let empty = DiscoveredModel::new(
        openai_endpoint(&server.uri(), ProviderId::VLLM),
        ModelCard::new(""),
    );
    assert!(matches!(
        client.chat_model_for(&empty),
        Err(ClientError::NoUsableEndpoint {
            reason: NoEndpointReason::EmptyModelId,
            ..
        })
    ));
    assert_eq!(requests(&other).await + requests(&server).await, 0);
}

#[tokio::test]
async fn chat_and_embedding_clients_share_the_transport_and_the_origin() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/embeddings"))
        .and(header("authorization", format!("Bearer {CANARY}").as_str()))
        .respond_with(json(
            r#"{"object":"list","data":[{"index":0,"embedding":[0.5,0.25]}],"usage":{"prompt_tokens":1}}"#,
        ))
        .expect(1)
        .mount(&server)
        .await;
    let client = endpoint_client(
        &openai_endpoint(&server.uri(), ProviderId::VLLM),
        Some(ApiKey::new(CANARY).expect("key")),
    )
    .expect("client");
    let chat = client.chat_model("m1");
    assert_eq!(chat.model_id(), "m1");
    assert_eq!(
        chat.supports(&llm_discovery_client::ModelFeature::Tools),
        Support::Unknown
    );
    assert_eq!(chat.with_model("m2").model_id(), "m2");
    let embed = client.embedding_model("e1");
    assert_eq!(embed.model_id(), "e1");
    let vectors = embed.embed("hello").await.expect("embedding");
    assert_eq!(vectors.vectors.len(), 1);
}

#[tokio::test]
async fn probe_models_identifies_the_endpoint_when_the_origin_matches() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/"))
        .respond_with(ResponseTemplate::new(200).set_body_string("Ollama is running"))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/api/tags"))
        .respond_with(json(r#"{"models":[{"name":"llama3","model":"llama3"}]}"#))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/api/version"))
        .respond_with(json(r#"{"version":"0.5.0"}"#))
        .mount(&server)
        .await;
    let client =
        endpoint_client(&endpoint(&server.uri(), ProviderId::OLLAMA), None).expect("client");
    let report = client.probe_models().await.expect("a probe report");
    assert_eq!(report.endpoint.provider, Some(ProviderId::OLLAMA));
    assert!(
        report.models.iter().any(|m| m.id() == "llama3"),
        "{report:?}"
    );
}

#[tokio::test]
async fn probe_models_maps_an_unspecified_address_to_an_error_that_names_list_models() {
    let client =
        endpoint_client(&endpoint("http://0.0.0.0:9", ProviderId::OLLAMA), None).expect("client");
    let error = client.probe_models().await.expect_err("out of scope");
    match &error {
        ClientError::InvalidRequest { reason, .. } => {
            assert!(reason.contains("http://0.0.0.0:9"), "{reason}");
            assert!(reason.contains("list_models()"), "{reason}");
        }
        other => panic!("expected InvalidRequest, got {other:?}"),
    }
}

#[tokio::test]
async fn probe_models_maps_an_unreachable_server_to_connect() {
    // A port that nothing listens on.
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
    let port = listener.local_addr().expect("addr").port();
    drop(listener);
    let client = endpoint_client(
        &endpoint(&format!("http://127.0.0.1:{port}"), ProviderId::OLLAMA),
        None,
    )
    .expect("client");
    let error = client.probe_models().await.expect_err("nothing listens");
    assert!(matches!(error, ClientError::Connect { .. }), "{error:?}");
}

#[tokio::test]
async fn probe_models_maps_a_401_to_unauthorized_with_the_key_state() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .respond_with(ResponseTemplate::new(401))
        .mount(&server)
        .await;
    let client = endpoint_client(&endpoint(&server.uri(), ProviderId::VLLM), None).expect("client");
    let error = client.probe_models().await.expect_err("auth");
    assert!(
        matches!(
            error,
            ClientError::Unauthorized {
                key_sent: false,
                ..
            }
        ),
        "{error:?}"
    );
}

#[test]
fn the_factory_refuses_what_the_client_cannot_use() {
    // A key with certificate checks off is refused, as on the chat factories (D29).
    let ep = endpoint("https://127.0.0.1:1", ProviderId::VLLM);
    let options = ClientOptions::builder()
        .accept_invalid_certs(true)
        .build()
        .expect("options");
    let key = ApiKey::new(CANARY).expect("key");
    assert!(matches!(
        endpoint_client_with(&ep, Some(key), &options),
        Err(ClientError::KeyOverUnverifiedTls { .. })
    ));
    // Without a key it is fine.
    assert!(endpoint_client_with(&ep, None, &options).is_ok());
}

#[tokio::test]
async fn probe_models_with_a_rejected_key_says_the_key_was_sent() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .respond_with(ResponseTemplate::new(401))
        .mount(&server)
        .await;
    let client = endpoint_client(
        &endpoint(&server.uri(), ProviderId::VLLM),
        Some(ApiKey::new(CANARY).expect("key")),
    )
    .expect("client");
    let error = client.probe_models().await.expect_err("rejected");
    assert!(
        matches!(error, ClientError::Unauthorized { key_sent: true, .. }),
        "{error:?}"
    );
    assert!(!format!("{error} {error:?}").contains(CANARY));
}

/// A server whose page `p` links to page `p + 1` on the same path, up to `last` (never ending when it is
/// `None`).
async fn chain(last: Option<usize>) -> MockServer {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(json(r#"{"data":[{"id":"m0"}],"next":"/v1/models?p=1"}"#))
        .with_priority(5)
        .mount(&server)
        .await;
    for p in 1..=last.unwrap_or(40) {
        let next = if Some(p) == last {
            String::new()
        } else {
            format!(r#","next":"/v1/models?p={}""#, p + 1)
        };
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .and(query_param("p", p.to_string().as_str()))
            .respond_with(json(&format!(r#"{{"data":[{{"id":"m{p}"}}]{next}}}"#)))
            .with_priority(1)
            .mount(&server)
            .await;
    }
    server
}

#[tokio::test]
async fn a_listing_is_capped_at_16_pages_and_10000_ids() {
    let endless = chain(None).await;
    let client =
        endpoint_client(&openai_endpoint(&endless.uri(), ProviderId::VLLM), None).expect("client");
    assert!(matches!(
        client.list_models().await,
        Err(ClientError::TooLarge {
            what: "pages of models",
            limit: 16,
            ..
        })
    ));
    // 16 pages are fine.
    let sixteen = chain(Some(15)).await;
    let client =
        endpoint_client(&openai_endpoint(&sixteen.uri(), ProviderId::VLLM), None).expect("client");
    assert_eq!(client.list_models().await.expect("16 pages").len(), 16);

    // Exactly 10,000 ids are fine; one more is not.
    let exact = MockServer::start().await;
    let data: Vec<String> = (0..10_000).map(|i| format!(r#"{{"id":"m{i}"}}"#)).collect();
    Mock::given(method("GET"))
        .respond_with(json(&format!(r#"{{"data":[{}]}}"#, data.join(","))))
        .mount(&exact)
        .await;
    let client =
        endpoint_client(&openai_endpoint(&exact.uri(), ProviderId::VLLM), None).expect("client");
    assert_eq!(client.list_models().await.expect("10000 ids").len(), 10_000);

    let huge = MockServer::start().await;
    let data: Vec<String> = (0..10_001).map(|i| format!(r#"{{"id":"m{i}"}}"#)).collect();
    Mock::given(method("GET"))
        .respond_with(json(&format!(r#"{{"data":[{}]}}"#, data.join(","))))
        .mount(&huge)
        .await;
    let client =
        endpoint_client(&openai_endpoint(&huge.uri(), ProviderId::VLLM), None).expect("client");
    assert!(matches!(
        client.list_models().await,
        Err(ClientError::TooLarge {
            what: "model ids",
            ..
        })
    ));
}

#[tokio::test]
async fn a_next_link_must_keep_the_path_and_may_not_repeat_or_run_long() {
    let server = MockServer::start().await;
    let pull = MockServer::start().await;
    // Another path on the same origin (it could be an action endpoint): not requested, with or without a key.
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(json(r#"{"data":[{"id":"a"}],"next":"/api/pull?name=x"}"#))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/api/pull"))
        .respond_with(json(r#"{"data":[]}"#))
        .mount(&server)
        .await;
    let client = endpoint_client(
        &openai_endpoint(&server.uri(), ProviderId::VLLM),
        Some(ApiKey::new(CANARY).expect("key")),
    )
    .expect("client");
    assert!(matches!(
        client.list_models().await,
        Err(ClientError::Decode { .. })
    ));
    assert_eq!(
        requests(&server).await,
        1,
        "only the first page was requested"
    );

    // A page that links to itself: stopped as a repeat, not at the page cap.
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(json(r#"{"data":[{"id":"x"}],"next":"/v1/models"}"#))
        .mount(&pull)
        .await;
    let client =
        endpoint_client(&openai_endpoint(&pull.uri(), ProviderId::VLLM), None).expect("client");
    match client.list_models().await {
        Err(ClientError::Decode { reason, .. }) => assert!(reason.contains("repeats"), "{reason}"),
        other => panic!("expected a Decode error, got {other:?}"),
    }
    assert_eq!(requests(&pull).await, 1, "the repeat was not requested");

    // A link over 2 KiB.
    let long = MockServer::start().await;
    let next = format!("/v1/models?x={}", "a".repeat(3000));
    Mock::given(method("GET"))
        .respond_with(json(&format!(
            r#"{{"data":[{{"id":"x"}}],"next":"{next}"}}"#
        )))
        .mount(&long)
        .await;
    let client =
        endpoint_client(&openai_endpoint(&long.uri(), ProviderId::VLLM), None).expect("client");
    assert!(matches!(
        client.list_models().await,
        Err(ClientError::Decode { .. })
    ));
    assert_eq!(requests(&long).await, 1);
}

#[tokio::test]
async fn a_listing_reads_at_most_4_mib_and_keeps_only_sound_distinct_ids() {
    let big = MockServer::start().await;
    let body = format!(
        r#"{{"data":[{{"id":"x"}}],"pad":"{}"}}"#,
        "p".repeat(5 * 1024 * 1024)
    );
    Mock::given(method("GET"))
        .respond_with(json(&body))
        .mount(&big)
        .await;
    let client =
        endpoint_client(&openai_endpoint(&big.uri(), ProviderId::VLLM), None).expect("client");
    assert!(matches!(
        client.list_models().await,
        Err(ClientError::TooLarge { .. })
    ));

    let messy = MockServer::start().await;
    let long_id = "z".repeat(600);
    let body =
        format!(r#"{{"data":[{{"id":"a"}},{{"id":"a"}},{{"id":"{long_id}"}},{{"id":"b"}}]}}"#);
    Mock::given(method("GET"))
        .respond_with(json(&body))
        .mount(&messy)
        .await;
    let client =
        endpoint_client(&openai_endpoint(&messy.uri(), ProviderId::VLLM), None).expect("client");
    let ids: Vec<String> = client
        .list_models()
        .await
        .expect("list")
        .iter()
        .map(|m| m.id().to_owned())
        .collect();
    assert_eq!(ids, ["a", "b"], "repeats and over-long ids are dropped");

    // An empty `name` does not hide the `model`.
    let tags = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/api/tags"))
        .respond_with(json(r#"{"models":[{"name":"","model":"real"}]}"#))
        .mount(&tags)
        .await;
    let client = endpoint_client(&endpoint(&tags.uri(), ProviderId::OLLAMA), None).expect("client");
    let ids: Vec<String> = client
        .list_models()
        .await
        .expect("list")
        .iter()
        .map(|m| m.id().to_owned())
        .collect();
    assert_eq!(ids, ["real"]);
}

#[tokio::test]
async fn probe_models_uses_the_clients_user_agent_and_settings() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/"))
        .respond_with(ResponseTemplate::new(200).set_body_string("Ollama is running"))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/api/tags"))
        .respond_with(json(r#"{"models":[{"name":"llama3","model":"llama3"}]}"#))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/api/version"))
        .respond_with(json(r#"{"version":"0.5.0"}"#))
        .mount(&server)
        .await;
    let options = ClientOptions::builder()
        .user_agent("canary-agent/1.0")
        .connect_timeout(std::time::Duration::from_secs(2))
        .request_timeout(Some(std::time::Duration::from_secs(5)))
        .max_response_bytes(1024 * 1024)
        .build()
        .expect("options");
    let client = endpoint_client_with(&endpoint(&server.uri(), ProviderId::OLLAMA), None, &options)
        .expect("client");
    client.probe_models().await.expect("a probe report");
    let seen = server.received_requests().await.expect("recorded");
    assert!(!seen.is_empty());
    for request in &seen {
        assert_eq!(
            request
                .headers
                .get("user-agent")
                .and_then(|v| v.to_str().ok()),
            Some("canary-agent/1.0")
        );
    }
}

#[tokio::test]
async fn an_https_endpoint_is_never_contacted_over_http_and_the_key_never_goes_in_clear() {
    // A plain-http server on the port an https endpoint names: neither call may reach it with a request.
    let server = MockServer::start().await;
    let port = server.address().port();
    let ep = endpoint(&format!("https://127.0.0.1:{port}"), ProviderId::OLLAMA);
    let client = endpoint_client(&ep, Some(ApiKey::new(CANARY).expect("key"))).expect("client");
    assert!(client.list_models().await.is_err());
    assert!(client.probe_models().await.is_err());
    assert_eq!(
        requests(&server).await,
        0,
        "no HTTP request, so no key in clear"
    );
}

#[tokio::test]
async fn the_4_mib_budget_is_shared_by_all_pages() {
    // Three pages of 1.5 MiB: each is under any per-body cap, the third passes the shared 4 MiB.
    let server = MockServer::start().await;
    let pad = "p".repeat(3 * 512 * 1024);
    for page in 0..3 {
        let next = if page < 2 {
            format!(r#","next":"/v1/models?p={}""#, page + 1)
        } else {
            String::new()
        };
        let body = format!(r#"{{"data":[{{"id":"m{page}"}}],"pad":"{pad}"{next}}}"#);
        let mock = Mock::given(method("GET")).and(path("/v1/models"));
        let mock = if page == 0 {
            mock.respond_with(json(&body)).with_priority(5)
        } else {
            mock.and(query_param("p", page.to_string().as_str()))
                .respond_with(json(&body))
                .with_priority(1)
        };
        mock.mount(&server).await;
    }
    let client =
        endpoint_client(&openai_endpoint(&server.uri(), ProviderId::VLLM), None).expect("client");
    assert!(matches!(
        client.list_models().await,
        Err(ClientError::TooLarge { .. })
    ));
    assert_eq!(
        requests(&server).await,
        3,
        "the third page is what runs out"
    );
}

#[tokio::test]
async fn a_next_link_with_another_scheme_port_userinfo_or_fragment_is_not_followed() {
    let other = MockServer::start().await;
    let server = MockServer::start().await;
    let (host, port) = (server.address().ip().to_string(), server.address().port());
    let other_port = other.address().port();
    let links = [
        format!("https://{host}:{port}/v1/models?p=1"),
        format!("http://{host}:{other_port}/v1/models?p=1"),
        format!("http://user:pw@{host}:{port}/v1/models?p=1"),
        "/v1/models?p=1#frag".to_owned(),
        format!("//{host}:{other_port}/v1/models?p=1"),
        "/v1/%6Dodels?p=1".to_owned(),
    ];
    for link in links {
        server.reset().await;
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .respond_with(json(&format!(
                r#"{{"data":[{{"id":"a"}}],"next":"{link}"}}"#
            )))
            .mount(&server)
            .await;
        let client = endpoint_client(
            &openai_endpoint(&server.uri(), ProviderId::VLLM),
            Some(ApiKey::new(CANARY).expect("key")),
        )
        .expect("client");
        let outcome = client.list_models().await;
        // Another origin, userinfo, a fragment or a path spelled differently (`%6D` is `m`): the string
        // comparison refuses all of them, and none reaches the other server.
        assert!(
            matches!(outcome, Err(ClientError::Decode { .. })),
            "{link}: {outcome:?}"
        );
        assert_eq!(requests(&server).await, 1, "{link}: only the first page");
        assert_eq!(requests(&other).await, 0, "{link}: nothing else was asked");
    }
}

#[tokio::test]
async fn a_next_link_of_exactly_2048_bytes_is_followed_and_one_more_is_not() {
    for (length, followed) in [(2048_usize, true), (2049, false)] {
        let server = MockServer::start().await;
        let prefix = "/v1/models?x=";
        let link = format!("{prefix}{}", "a".repeat(length - prefix.len()));
        assert_eq!(link.len(), length);
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .and(query_param("x", "a".repeat(length - prefix.len()).as_str()))
            .respond_with(json(r#"{"data":[{"id":"two"}]}"#))
            .with_priority(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .respond_with(json(&format!(
                r#"{{"data":[{{"id":"one"}}],"next":"{link}"}}"#
            )))
            .with_priority(5)
            .mount(&server)
            .await;
        let client = endpoint_client(&openai_endpoint(&server.uri(), ProviderId::VLLM), None)
            .expect("client");
        let outcome = client.list_models().await;
        if followed {
            assert_eq!(outcome.expect("both pages").len(), 2, "{length} bytes");
        } else {
            assert!(
                matches!(outcome, Err(ClientError::Decode { .. })),
                "{length} bytes: {outcome:?}"
            );
            assert_eq!(requests(&server).await, 1);
        }
    }
}
