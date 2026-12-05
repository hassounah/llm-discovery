use std::time::Duration;

use serde_json::json;

use super::*;
use crate::credentials::Credential;
use crate::http::transport::{Origin, Scheme};
use crate::model::tests::sample_endpoint;
use crate::options::Limits;
use crate::pipeline::identify::{Identified, identify_endpoint};
use crate::pipeline::test_rig::{HOST, Rig, target};
use crate::provider::dsl::{Check, Expect, FieldMap, ModelListSpec, Rule};
use crate::provider::{ProviderDefBuilder, ProviderId, Providers};
use crate::test_support::fake_transport::{Canned, Failure as Scripted, RouteBuilder};
use crate::test_support::logcap::capture;

fn ctx(rig: &Rig, provider: ProviderId, port: u16, ids: &[&str]) -> EndpointCtx {
    let mut endpoint = sample_endpoint();
    endpoint.provider = Some(provider);
    endpoint.port = port;
    EndpointCtx {
        origin: Origin {
            scheme: Scheme::Http,
            host: HOST.into(),
            port,
            pin: vec![HOST.parse().unwrap()],
        },
        endpoint,
        models: ids
            .iter()
            .map(|id| ModelCard::basic((*id).to_owned(), LoadState::Unknown))
            .collect(),
        host: rig.host_ctx(),
        credential: None,
    }
}

fn from_identified(rig: &Rig, found: Identified) -> EndpointCtx {
    EndpointCtx {
        origin: found.origin,
        endpoint: found.endpoint,
        models: found.models,
        host: rig.host_ctx(),
        credential: found.credential,
    }
}

fn card<'r>(report: &'r EnrichReport, id: &str) -> &'r ModelCard {
    report
        .models
        .iter()
        .find(|c| c.id == id)
        .expect("the card is in the report")
}

fn warnings(report: &EnrichReport) -> Vec<&ScanWarning> {
    report
        .events
        .iter()
        .filter_map(|e| match e {
            ScanEvent::Warning(w) => Some(w),
            _ => None,
        })
        .collect()
}

// ---- templating ------------------------------------------------------------------------------

#[test]
fn a_model_id_is_one_percent_encoded_path_segment() {
    let path = |id: &str| render_path("/api/v0/models/{model}", id);
    assert_eq!(path("a/b:c").as_deref(), Some("/api/v0/models/a%2Fb:c"));
    assert_eq!(path("plain").as_deref(), Some("/api/v0/models/plain"));
    assert_eq!(path("100%").as_deref(), Some("/api/v0/models/100%25"));
    assert_eq!(path("a b").as_deref(), Some("/api/v0/models/a%20b"));
    assert_eq!(path("x?y#z").as_deref(), Some("/api/v0/models/x%3Fy%23z"));
    // A path with no placeholder is used as written.
    assert_eq!(
        render_path("/api/show", "anything").as_deref(),
        Some("/api/show")
    );
    // An id that is a dot segment cannot be one segment.
    assert_eq!(path("."), None);
    assert_eq!(path(".."), None);
    // Several placeholders and a placeholder inside a segment.
    assert_eq!(
        render_path("/m/{model}/info/{model}.json", "a/b").as_deref(),
        Some("/m/a%2Fb/info/a%2Fb.json")
    );
}

#[test]
fn a_hostile_id_cannot_climb_out_of_its_segment() {
    for id in ["../../etc/passwd", "a/../b", "%2e%2e", "..%2f"] {
        let path = render_path("/api/v0/models/{model}", id).unwrap();
        assert!(path.starts_with("/api/v0/models/"), "{id}: {path}");
        // Exactly one segment follows the fixed prefix: any slash in the id was encoded.
        let tail = path.trim_start_matches("/api/v0/models/");
        assert!(!tail.contains('/'), "{id}: {path}");
        assert_ne!(tail, "..", "{id}: {path}");
    }
}

#[test]
fn a_quote_injecting_id_stays_inside_its_json_string() {
    let template = json!({"model": "{model}", "options": {"names": ["{model}", 3, null]}});
    let id = r#"x","evil":"1"}, "a":{"#;
    let body = render_body(&template, id);
    // The structure is the template's, and the id is only ever a value.
    assert_eq!(body.pointer("/model").and_then(Value::as_str), Some(id));
    assert_eq!(body.as_object().map(serde_json::Map::len), Some(2));
    assert_eq!(
        body.pointer("/options/names/0").and_then(Value::as_str),
        Some(id)
    );
    assert_eq!(body.pointer("/options/names/1"), Some(&json!(3)));
    let wire = serde_json::to_vec(&body).unwrap();
    let again: Value = serde_json::from_slice(&wire).unwrap();
    assert_eq!(again, body);

    let request = Request::post_json("/api/show", template);
    let spec = per_model_request(&request, id).unwrap();
    let sent: Value = serde_json::from_slice(spec.body.as_deref().unwrap()).unwrap();
    assert_eq!(sent.pointer("/model").and_then(Value::as_str), Some(id));
    assert_eq!(spec.path, "/api/show");
}

#[test]
fn keys_are_never_templated() {
    let body = render_body(&json!({"{model}": "{model}"}), "id");
    assert_eq!(body, json!({"{model}": "id"}));
}

// ---- the specs -------------------------------------------------------------------------------

#[tokio::test]
async fn ollama_models_are_enriched_from_ps_and_show() {
    let rig = Rig::new();
    rig.ollama(11434);
    rig.json(
        11434,
        "/api/ps",
        json!({"models": [{"name": "llama3.2:latest", "context_length": 8192}]}),
    );
    rig.ft.route(
        RouteBuilder::post(HOST, 11434, "/api/show").respond(Canned::json(
            200,
            json!({
                "model_info": {"llama.context_length": 131_072, "general.architecture": "llama"},
                "capabilities": ["completion", "vision", "tools", "thinking"],
            }),
        )),
    );
    let found = identify_endpoint(&rig.env(), &target(11434), rig.host_ctx())
        .await
        .result
        .unwrap();
    let ctx = from_identified(&rig, found);
    let report = enrich_endpoint(&rig.env(), &ctx).await;

    let c = card(&report, "llama3.2:latest");
    assert!(c.enriched);
    assert_eq!(c.load_state, LoadState::Loaded);
    assert_eq!(c.served_context_length, Some(8192));
    assert_eq!(c.trained_context_length, Some(131_072));
    assert!(c.features.contains(&crate::model::ModelFeature::Vision));
    assert!(c.features.contains(&crate::model::ModelFeature::Tools));
    assert!(c.features.contains(&crate::model::ModelFeature::Reasoning));
    // The basic fields the list gave are kept.
    assert_eq!(c.quantization.as_deref(), Some("Q4_K_M"));
    assert!(matches!(
        report.events.as_slice(),
        [ScanEvent::ModelEnriched { model }] if model.card == *c
    ));
}

#[tokio::test]
async fn a_model_missing_from_the_join_list_gets_the_absent_state() {
    let rig = Rig::new();
    rig.json(
        11434,
        "/api/ps",
        json!({"models": [{"name": "loaded", "context_length": 4096}]}),
    );
    let ctx = ctx(&rig, ProviderId::OLLAMA, 11434, &["loaded", "idle"]);
    let report = enrich_endpoint(&rig.env(), &ctx).await;
    assert_eq!(card(&report, "loaded").load_state, LoadState::Loaded);
    assert_eq!(card(&report, "idle").load_state, LoadState::NotLoaded);
    assert_eq!(card(&report, "idle").served_context_length, None);
}

#[tokio::test]
async fn an_endpoint_spec_applies_to_every_model_and_unions_features() {
    let rig = Rig::new();
    rig.json(
        5001,
        "/api/extra/true_max_context_length",
        json!({"value": 16_384}),
    );
    rig.json(
        5001,
        "/api/extra/version",
        json!({"vision": true, "embeddings": false}),
    );
    let ctx = ctx(&rig, ProviderId::KOBOLDCPP, 5001, &["a", "b"]);
    let report = enrich_endpoint(&rig.env(), &ctx).await;
    for id in ["a", "b"] {
        let c = card(&report, id);
        assert_eq!(c.served_context_length, Some(16_384), "{id}");
        assert!(
            c.features.contains(&crate::model::ModelFeature::Vision),
            "{id}"
        );
        assert!(
            !c.features.contains(&crate::model::ModelFeature::Embedding),
            "{id}"
        );
    }
}

#[tokio::test]
async fn an_endpoint_spec_that_marks_loaded_touches_only_the_named_model() {
    let rig = Rig::new();
    rig.json(
        5000,
        "/v1/model",
        json!({"id": "m1", "parameters": {"max_seq_len": 8192, "use_vision": true}}),
    );
    let ctx = ctx(&rig, ProviderId::TABBY_API, 5000, &["m1", "m2"]);
    let report = enrich_endpoint(&rig.env(), &ctx).await;
    let m1 = card(&report, "m1");
    assert_eq!(m1.load_state, LoadState::Loaded);
    assert_eq!(m1.served_context_length, Some(8192));
    assert!(m1.features.contains(&crate::model::ModelFeature::Vision));
    let m2 = card(&report, "m2");
    assert_eq!(m2.load_state, LoadState::Unknown);
    assert!(!m2.enriched && m2.served_context_length.is_none());
}

#[tokio::test]
async fn a_provider_without_enrichment_makes_no_requests() {
    let rig = Rig::new();
    let ctx = ctx(&rig, ProviderId::VLLM, 8000, &["m"]);
    let report = enrich_endpoint(&rig.env(), &ctx).await;
    assert!(rig.ft.requests().is_empty());
    assert!(report.events.is_empty());
    assert!(!card(&report, "m").enriched);

    // Nor does an endpoint with no models, or one whose provider is unknown.
    let empty = self::ctx(&rig, ProviderId::OLLAMA, 11434, &[]);
    enrich_endpoint(&rig.env(), &empty).await;
    let mut unknown = self::ctx(&rig, ProviderId::OLLAMA, 11434, &["m"]);
    unknown.endpoint.provider = None;
    enrich_endpoint(&rig.env(), &unknown).await;
    assert!(rig.ft.requests().is_empty());
}

#[tokio::test]
async fn a_failed_spec_leaves_the_basic_card_and_the_others_still_run() {
    let rig = Rig::new();
    rig.get(
        5001,
        "/api/extra/true_max_context_length",
        Canned::status(500),
    );
    rig.json(5001, "/api/extra/version", json!({"vision": true}));
    let ctx = ctx(&rig, ProviderId::KOBOLDCPP, 5001, &["a"]);
    let report = enrich_endpoint(&rig.env(), &ctx).await;
    let c = card(&report, "a");
    assert_eq!(c.served_context_length, None);
    assert!(c.features.contains(&crate::model::ModelFeature::Vision));
    assert!(warnings(&report).is_empty());
}

// ---- per-model requests ----------------------------------------------------------------------

fn custom_provider() -> Providers {
    let def = ProviderDefBuilder::new(ProviderId::custom("mine").unwrap(), "Mine")
        .ports([9000])
        .affine_only(true)
        .rule(Rule::weak("root", vec![Check::get("/", Expect::Success)]))
        .model_list(ModelListSpec::openai("/v1/models"))
        .enrich(EnrichSpec::per_model(
            Request::get("/m/{model}"),
            ModelFields::new().with_family(FieldMap::ptr("/family")),
        ))
        .build()
        .unwrap();
    Providers::builtin().with(def)
}

#[tokio::test]
async fn a_model_id_with_a_slash_is_requested_as_one_encoded_segment() {
    let mut rig = Rig::new();
    rig.providers = custom_provider();
    rig.json(9000, "/m/a%2Fb:c", json!({"family": "slashed"}));
    rig.json(9000, "/m/plain", json!({"family": "flat"}));
    let ctx = ctx(
        &rig,
        ProviderId::custom("mine").unwrap(),
        9000,
        &["a/b:c", "plain"],
    );
    let report = enrich_endpoint(&rig.env(), &ctx).await;
    assert_eq!(card(&report, "a/b:c").family.as_deref(), Some("slashed"));
    assert_eq!(card(&report, "plain").family.as_deref(), Some("flat"));
    let mut paths: Vec<String> = rig.ft.requests().into_iter().map(|r| r.path).collect();
    paths.sort();
    assert_eq!(paths, ["/m/a%2Fb:c", "/m/plain"]);
}

#[tokio::test]
async fn an_id_that_cannot_be_a_segment_is_skipped_without_a_request() {
    let mut rig = Rig::new();
    rig.providers = custom_provider();
    rig.json(9000, "/m/ok", json!({"family": "f"}));
    let ctx = ctx(
        &rig,
        ProviderId::custom("mine").unwrap(),
        9000,
        &["..", "ok"],
    );
    let report = enrich_endpoint(&rig.env(), &ctx).await;
    assert_eq!(rig.ft.requests().len(), 1);
    assert!(card(&report, "ok").enriched);
    assert!(!card(&report, "..").enriched);
}

#[tokio::test]
async fn per_model_requests_respect_the_per_host_limit() {
    let mut rig = Rig::new();
    rig.options.per_host_concurrency = 3;
    rig.options.enrich_concurrency = 8;
    rig.ft.route(
        RouteBuilder::post(HOST, 11434, "/api/show")
            .respond(Canned::json(200, json!({"capabilities": ["vision"]}))),
    );
    rig.json(11434, "/api/ps", json!({"models": []}));
    let ids: Vec<String> = (0..24).map(|i| format!("m{i}")).collect();
    let refs: Vec<&str> = ids.iter().map(String::as_str).collect();
    let ctx = ctx(&rig, ProviderId::OLLAMA, 11434, &refs);
    let report = enrich_endpoint(&rig.env(), &ctx).await;
    assert!(report.models.iter().all(|c| c.enriched));
    assert!(rig.ft.peak_in_flight() <= 3, "{}", rig.ft.peak_in_flight());
    assert!(rig.ft.peak_in_flight() >= 2, "{}", rig.ft.peak_in_flight());
}

// ---- bounds ----------------------------------------------------------------------------------

#[tokio::test]
async fn a_hostile_ollama_with_4096_models_costs_at_most_the_budget() {
    let rig = Rig::new();
    // `/api/ps` fails, so only the per-model requests mark a card enriched.
    rig.get(11434, "/api/ps", Canned::status(500));
    rig.ft
        .route(RouteBuilder::post(HOST, 11434, "/api/show").respond(Canned::json(200, json!({}))));
    let ids: Vec<String> = (0..4096).map(|i| format!("model-{i}")).collect();
    let refs: Vec<&str> = ids.iter().map(String::as_str).collect();
    let ctx = ctx(&rig, ProviderId::OLLAMA, 11434, &refs);
    let report = enrich_endpoint(&rig.env(), &ctx).await;

    // The default budget is 256: `/api/ps` plus 255 `/api/show` calls.
    assert_eq!(rig.ft.requests().len(), 256);
    assert_eq!(report.counters.requests, 256);
    assert!(report.counters.budget_exhausted);
    let truncated = warnings(&report)
        .into_iter()
        .find_map(|w| match w {
            ScanWarning::EnrichTruncated {
                enriched,
                remaining,
                ..
            } => Some((*enriched, *remaining)),
            _ => None,
        })
        .expect("EnrichTruncated");
    assert_eq!(truncated.1, 4096 - 255);
    // Every model keeps a card, and the unreached ones keep the basic one.
    assert_eq!(report.models.len(), 4096);
    assert!(report.models.iter().skip(300).all(|c| !c.enriched));
}

#[tokio::test]
async fn the_enrich_deadline_truncates_instead_of_failing() {
    let mut rig = Rig::new();
    rig.options.enrich_deadline = Duration::from_millis(40);
    rig.ft
        .route(RouteBuilder::get(HOST, 11434, "/api/ps").fail(Scripted::Emfile));
    rig.ft
        .route(RouteBuilder::post(HOST, 11434, "/api/show").fail(Scripted::Emfile));
    let ctx = ctx(&rig, ProviderId::OLLAMA, 11434, &["a", "b"]);
    let report = enrich_endpoint(&rig.env(), &ctx).await;
    assert!(report.counters.deadline_hit);
    assert!(report.models.iter().all(|c| !c.enriched));
    assert!(matches!(
        warnings(&report).as_slice(),
        [ScanWarning::EnrichTruncated {
            enriched: 0,
            remaining: 2,
            ..
        }]
    ));
}

#[tokio::test]
async fn a_small_budget_is_shared_by_every_spec() {
    let mut rig = Rig::new();
    rig.options.limits = Limits::default().enrich_request_budget(2);
    rig.json(
        5001,
        "/api/extra/true_max_context_length",
        json!({"value": 4096}),
    );
    rig.json(5001, "/api/extra/version", json!({"vision": true}));
    let ctx = ctx(&rig, ProviderId::KOBOLDCPP, 5001, &["a"]);
    let report = enrich_endpoint(&rig.env(), &ctx).await;
    assert_eq!(report.counters.requests, 2);
    assert!(!report.counters.budget_exhausted);

    rig.options.limits = Limits::default().enrich_request_budget(1);
    let rig2 = rig;
    let report = enrich_endpoint(&rig2.env(), &ctx).await;
    assert!(report.counters.budget_exhausted);
}

// ---- sessions --------------------------------------------------------------------------------

#[tokio::test]
async fn the_identify_session_credential_is_presented_to_enrich() {
    let secret = Credential::bearer("tok-test");
    let rig = Rig::new();
    rig.ft.route(
        RouteBuilder::get(HOST, 5001, "/api/extra/true_max_context_length")
            .requires(&secret)
            .respond(Canned::json(200, json!({"value": 2048}))),
    );
    let mut with = ctx(&rig, ProviderId::KOBOLDCPP, 5001, &["a"]);
    with.credential = Some(secret);
    let report = enrich_endpoint(&rig.env(), &with).await;
    assert_eq!(card(&report, "a").served_context_length, Some(2048));
    assert!(rig.ft.requests().iter().all(|r| r.auth.is_some()));

    let without = ctx(&rig, ProviderId::KOBOLDCPP, 5001, &["a"]);
    let report = enrich_endpoint(&rig.env(), &without).await;
    assert_eq!(card(&report, "a").served_context_length, None);
}

// ---- LiteLLM `remote` ------------------------------------------------------------------------

const SECRET_HOST: &str = "api.vendor-secret.example";

fn litellm_info(rig: &Rig) {
    rig.json(
        4000,
        "/model/info",
        json!({"data": [
            {
                "model_name": "gpt-x",
                "litellm_params": {"model": "openai/gpt-x", "api_base": format!("https://{SECRET_HOST}/v1")},
                "model_info": {"max_input_tokens": 128_000, "supports_vision": true, "mode": "chat"}
            },
            {
                "model_name": "local",
                "litellm_params": {"model": "ollama/llama", "api_base": "http://10.1.2.3:11434"},
                "model_info": {"mode": "embedding"}
            },
            {"model_name": "no-base", "litellm_params": {"model": "x"}}
        ]}),
    );
}

#[tokio::test]
async fn litellm_cards_get_a_remote_flag_and_the_api_base_is_never_kept() {
    let (_guard, logs) = capture();
    // The harness sees what is logged: a control line proves it is listening.
    tracing::debug!("control line");

    let rig = Rig::new();
    litellm_info(&rig);
    let ctx = ctx(
        &rig,
        ProviderId::LITELLM,
        4000,
        &["gpt-x", "local", "no-base", "unlisted"],
    );
    let report = enrich_endpoint(&rig.env(), &ctx).await;

    let remote = |id: &str| card(&report, id).remote;
    assert_eq!(remote("gpt-x"), Some(true));
    assert_eq!(remote("local"), Some(false));
    assert_eq!(remote("no-base"), None);
    assert_eq!(remote("unlisted"), None);
    assert_eq!(card(&report, "gpt-x").trained_context_length, Some(128_000));
    assert!(
        card(&report, "local")
            .features
            .contains(&crate::model::ModelFeature::Embedding)
    );

    // Neither the card JSON, nor the events, nor any debug output carries the URL or its field.
    let cards = serde_json::to_string(&report.models).unwrap();
    let events = serde_json::to_string(&report.events).unwrap();
    let debug = format!("{report:?}");
    for (what, text) in [("cards", &cards), ("events", &events), ("debug", &debug)] {
        assert!(!text.contains(SECRET_HOST), "{what}: {text}");
        assert!(!text.contains("api_base"), "{what}: {text}");
        assert!(!text.contains("10.1.2.3"), "{what}: {text}");
    }
    assert!(cards.contains("\"remote\":true") && cards.contains("\"remote\":false"));

    // And nothing reached tracing.
    let logged = logs.text();
    assert!(logged.contains("control line"), "{logged}");
    assert!(
        !logged.contains(SECRET_HOST) && !logged.contains("api_base"),
        "{logged}"
    );
}

#[tokio::test]
async fn the_remote_flag_survives_a_full_identify_and_enrich_without_leaking() {
    let (_guard, logs) = capture();
    let rig = Rig::new();
    rig.get(4000, "/", Canned::text(200, "ok"));
    rig.json(4000, "/health/liveliness", json!("I'm alive!"));
    rig.json(
        4000,
        "/health/readiness",
        json!({"litellm_version": "1.50.0"}),
    );
    rig.json(
        4000,
        "/v1/models",
        json!({"data": [{"id": "gpt-x"}, {"id": "local"}]}),
    );
    litellm_info(&rig);

    let found = identify_endpoint(&rig.env(), &target(4000), rig.host_ctx()).await;
    let identified_json = serde_json::to_string(&found.events).unwrap();
    let ctx = from_identified(&rig, found.result.unwrap());
    assert_eq!(ctx.endpoint.provider, Some(ProviderId::LITELLM));
    assert_eq!(ctx.endpoint.version.as_deref(), Some("1.50.0"));
    let report = enrich_endpoint(&rig.env(), &ctx).await;
    assert_eq!(card(&report, "gpt-x").remote, Some(true));
    assert_eq!(card(&report, "local").remote, Some(false));

    let all = format!(
        "{identified_json}{}{}",
        serde_json::to_string(&report.events).unwrap(),
        logs.text()
    );
    assert!(
        !all.contains(SECRET_HOST) && !all.contains("api_base"),
        "{all}"
    );
}
