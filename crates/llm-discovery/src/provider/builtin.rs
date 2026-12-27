//! The built-in provider table (TRD 3.4), one definition per row.
//!
//! Rule names follow OI-16: `+`-joined lowercase snake_case check tags in evaluation order, unique
//! per provider and informational (behavioural, not semver-stable). Each name is a constant in
//! [`names`] so identification output and snapshots refer to one spelling.

use serde_json::{Value, json};

use super::dsl::{
    AuthHint, Check, EnrichSpec, Expect, FeatureRule, FeatureWhen, FieldMap, ModelFields,
    ModelListSpec, Request, Rule, StateMap, Transform, ValueSource,
};
use super::{ProviderDef, ProviderDefBuilder, ProviderId};
use crate::model::{LoadState, ModelFeature};

/// The fingerprint rule names of the built-in providers.
pub(crate) mod names {
    pub(crate) const TABBY_SERVICEINFO: &str = "serviceinfo_name";
    pub(crate) const TABBY_MODELS: &str = "models_owned_by";

    pub(crate) const KOBOLD_SERVICEINFO: &str = "serviceinfo_name";
    pub(crate) const KOBOLD_EXTRA_VERSION: &str = "extra_version_result+extra_version_protected";

    pub(crate) const LOCALAI_WELL_KNOWN: &str = "well_known_localai";
    pub(crate) const LOCALAI_READYZ: &str = "readyz+version_keys+no_serviceinfo";

    pub(crate) const LITELLM_LIVELINESS: &str = "health_liveliness";

    pub(crate) const XINFERENCE_AUTH: &str = "cluster_auth";
    pub(crate) const XINFERENCE_MODELS: &str = "models_owned_by";

    pub(crate) const SGLANG_ROOT: &str = "root_running";
    pub(crate) const SGLANG_MODELS: &str = "models_owned_by";
    pub(crate) const SGLANG_MODEL_INFO: &str = "model_info";
    pub(crate) const SGLANG_GET_MODEL_INFO: &str = "get_model_info";

    pub(crate) const TGI_INFO: &str = "info_router";

    pub(crate) const LLAMA_CPP_HEALTH: &str = "health_server_header";
    pub(crate) const LLAMA_CPP_MODELS: &str = "models_owned_by";
    pub(crate) const LLAMA_CPP_PROPS: &str = "props_build_info+props_default_generation_settings";

    pub(crate) const VLLM_MODELS: &str = "models_owned_by";
    pub(crate) const VLLM_VERSION: &str = "version_keys+health_status+health_empty";

    pub(crate) const LM_STUDIO_V1: &str = "api_v1_models_shape";
    pub(crate) const LM_STUDIO_V0: &str = "api_v0_models_shape";

    pub(crate) const OLLAMA_ROOT: &str = "root_text+api_version";

    pub(crate) const OPENAI_MODELS: &str = "v1_models_ids";
}

/// The built-in definitions in registry order: priority 10 to 110, then the fallback.
pub(crate) fn definitions() -> Vec<ProviderDef> {
    vec![
        tabby_api(),
        koboldcpp(),
        localai(),
        litellm(),
        xinference(),
        sglang(),
        tgi(),
        llama_cpp(),
        vllm(),
        lm_studio(),
        ollama(),
        openai_compatible(),
    ]
}

/// A built-in definition is a compile-time constant of this crate; one that fails validation is a
/// bug that the `every_builtin_builds` test catches.
fn built(builder: ProviderDefBuilder) -> ProviderDef {
    match builder.build() {
        Ok(def) => def,
        Err(e) => unreachable!("a built-in provider definition is invalid: {e}"),
    }
}

fn text(s: &str) -> Value {
    Value::String(s.to_owned())
}

fn ptr(p: &str) -> FieldMap {
    FieldMap::ptr(p)
}

fn feature(field: FieldMap, feature: ModelFeature, when: FeatureWhen) -> FeatureRule {
    FeatureRule::new(field, feature).when(when)
}

/// Adds `feature` when the array at `pointer` contains `item`.
fn has(pointer: &str, item: &str, feat: ModelFeature) -> FeatureRule {
    feature(ptr(pointer), feat, FeatureWhen::Contains(text(item)))
}

/// Adds `feature` when the field at `pointer` equals `value`.
fn is(pointer: &str, value: &str, feat: ModelFeature) -> FeatureRule {
    feature(ptr(pointer), feat, FeatureWhen::Equals(text(value)))
}

/// The state strings a llama.cpp-style `status.value` can carry.
fn status_pairs() -> Vec<(String, LoadState)> {
    [
        ("loaded", LoadState::Loaded),
        ("unloaded", LoadState::NotLoaded),
        ("loading", LoadState::Loading),
        ("sleeping", LoadState::Sleeping),
    ]
    .into_iter()
    .map(|(s, state)| (s.to_owned(), state))
    .collect()
}

/// `{"data": [{"id": ...}]}` at `/v1/models`, with `fields`.
fn openai_models(fields: ModelFields) -> ModelListSpec {
    ModelListSpec::openai("/v1/models").with_fields(fields)
}

fn tabby_api() -> ProviderDef {
    built(
        ProviderDefBuilder::new(ProviderId::TABBY_API, "TabbyAPI")
            .ports([5000])
            .priority(10)
            .emulates(ProviderId::KOBOLDCPP)
            .emulates(ProviderId::LLAMA_CPP)
            .rule(
                Rule::strong(
                    names::TABBY_SERVICEINFO,
                    vec![Check::get(
                        "/.well-known/serviceinfo",
                        Expect::json_equals("/software/name", text("TabbyAPI")),
                    )],
                )
                .with_public(true),
            )
            .rule(Rule::strong(
                names::TABBY_MODELS,
                vec![Check::get(
                    "/v1/models",
                    Expect::array_any("/data", Expect::json_equals("/owned_by", text("tabbyAPI"))),
                )],
            ))
            .model_list(openai_models(
                ModelFields::new().with_served_context(ptr("/max_model_len")),
            ))
            .enrich(
                EnrichSpec::endpoint(
                    Request::get("/v1/model"),
                    ModelFields::new()
                        .with_served_context(ptr("/parameters/max_seq_len"))
                        .with_feature(FeatureRule::new(
                            ptr("/parameters/use_vision"),
                            ModelFeature::Vision,
                        )),
                )
                .with_marks_loaded(true),
            ),
    )
}

fn koboldcpp() -> ProviderDef {
    built(
        ProviderDefBuilder::new(ProviderId::KOBOLDCPP, "KoboldCpp")
            .ports([5001])
            .priority(20)
            .emulates(ProviderId::OLLAMA)
            .emulates(ProviderId::LLAMA_CPP)
            .rule(
                Rule::strong(
                    names::KOBOLD_SERVICEINFO,
                    vec![Check::get(
                        "/.well-known/serviceinfo",
                        Expect::json_equals("/software/name", text("KoboldCpp")),
                    )],
                )
                .with_public(true),
            )
            .rule(
                Rule::strong(
                    names::KOBOLD_EXTRA_VERSION,
                    vec![
                        Check::get(
                            "/api/extra/version",
                            Expect::json_equals("/result", text("KoboldCpp")),
                        ),
                        Check::get(
                            "/api/extra/version",
                            Expect::JsonIsBool("/protected".into()),
                        ),
                    ],
                )
                .with_public(true),
            )
            .version_source(ValueSource::get("/api/extra/version", "/version"))
            // A protected KoboldCpp still answers its GETs with 200, so this flag is the only
            // signal that credentials are needed (TRD 3.4, row 20).
            .auth_hint(AuthHint::get(
                "/api/extra/version",
                "/protected",
                Value::Bool(true),
            ))
            .model_list(openai_models(
                ModelFields::new().with_state(StateMap::new(ptr("/status/value"), status_pairs())),
            ))
            .enrich(EnrichSpec::endpoint(
                Request::get("/api/extra/true_max_context_length"),
                ModelFields::new().with_served_context(ptr("/value")),
            ))
            .enrich(EnrichSpec::endpoint(
                Request::get("/api/extra/version"),
                ModelFields::new()
                    .with_feature(FeatureRule::new(ptr("/vision"), ModelFeature::Vision))
                    .with_feature(FeatureRule::new(
                        ptr("/embeddings"),
                        ModelFeature::Embedding,
                    )),
            )),
    )
}

fn localai() -> ProviderDef {
    built(
        ProviderDefBuilder::new(ProviderId::LOCALAI, "LocalAI")
            .ports([8080])
            .priority(30)
            .emulates(ProviderId::VLLM)
            .rule(
                Rule::strong(
                    names::LOCALAI_WELL_KNOWN,
                    vec![Check::get(
                        "/.well-known/localai.json",
                        Expect::AllOf(vec![
                            Expect::JsonIsString("/version".into()),
                            Expect::JsonExists("/endpoints".into()),
                        ]),
                    )],
                )
                .with_public(true),
            )
            .rule(Rule::weak(
                names::LOCALAI_READYZ,
                vec![
                    Check::get("/readyz", Expect::Success),
                    Check::get("/version", Expect::JsonKeysExactly(vec!["version".into()])),
                    Check::get("/.well-known/serviceinfo", Expect::negate(Expect::Success)),
                ],
            ))
            .version_source(ValueSource::get("/.well-known/localai.json", "/version"))
            .version_source(ValueSource::get("/version", "/version"))
            .model_list(openai_models(ModelFields::new())),
    )
}

fn litellm() -> ProviderDef {
    let fields = ModelFields::new()
        .with_trained_context(ptr("/model_info/max_input_tokens"))
        .with_feature(FeatureRule::new(
            ptr("/model_info/supports_vision"),
            ModelFeature::Vision,
        ))
        .with_feature(FeatureRule::new(
            ptr("/model_info/supports_function_calling"),
            ModelFeature::Tools,
        ))
        .with_feature(is("/model_info/mode", "embedding", ModelFeature::Embedding))
        // `remote` is computed from this field and the URL is dropped; it is never stored,
        // logged or put in an event (TRD 3.4, row 40).
        .with_remote_from(ptr("/litellm_params/api_base"));
    built(
        ProviderDefBuilder::new(ProviderId::LITELLM, "LiteLLM")
            .ports([4000])
            .priority(40)
            .rule(
                Rule::strong(
                    names::LITELLM_LIVELINESS,
                    vec![Check::get(
                        "/health/liveliness",
                        Expect::json_equals("", text("I'm alive!")),
                    )],
                )
                .with_public(true),
            )
            .version_source(ValueSource::get("/health/readiness", "/litellm_version"))
            .model_list(openai_models(ModelFields::new()))
            .enrich(EnrichSpec::join_list(
                Request::get("/model/info"),
                "/data",
                "/model_name",
                fields,
                LoadState::Unknown,
            )),
    )
}

fn xinference() -> ProviderDef {
    let fields = ModelFields::new()
        .with_display_name(ptr("/model_name"))
        .with_served_context(ptr("/context_length"))
        .with_quantization(ptr("/quantization"))
        .with_format(ptr("/model_format"))
        .with_params(FieldMap::ptr("/model_size_in_billions").transform(Transform::Billions))
        .with_feature(has("/model_ability", "chat", ModelFeature::Chat))
        .with_feature(has("/model_ability", "generate", ModelFeature::Completion))
        .with_feature(has("/model_ability", "vision", ModelFeature::Vision))
        .with_feature(has("/model_ability", "tools", ModelFeature::Tools))
        .with_feature(is("/model_type", "embedding", ModelFeature::Embedding))
        .with_feature(is("/model_type", "rerank", ModelFeature::Rerank))
        .with_default_state(LoadState::Loaded);
    built(
        ProviderDefBuilder::new(ProviderId::XINFERENCE, "Xinference")
            .ports([9997])
            .priority(50)
            .rule(
                Rule::strong(
                    names::XINFERENCE_AUTH,
                    vec![Check::get(
                        "/v1/cluster/auth",
                        Expect::AllOf(vec![
                            Expect::JsonKeysExactly(vec!["auth".into()]),
                            Expect::JsonIsBool("/auth".into()),
                        ]),
                    )],
                )
                .with_public(true),
            )
            .rule(Rule::strong(
                names::XINFERENCE_MODELS,
                vec![Check::get(
                    "/v1/models",
                    Expect::array_any(
                        "/data",
                        Expect::json_equals("/owned_by", text("xinference")),
                    ),
                )],
            ))
            .version_source(ValueSource::get("/v1/cluster/version", "/version"))
            .model_list(openai_models(fields)),
    )
}

fn sglang() -> ProviderDef {
    let model_info = |name: &'static str, path: &'static str| {
        Rule::strong(
            name,
            vec![Check::get(
                path,
                Expect::AllOf(vec![
                    Expect::JsonExists("/model_path".into()),
                    Expect::JsonIsBool("/is_generation".into()),
                ]),
            )],
        )
    };
    // A non-empty `tool_call_parser` means the server parses tool calls (TRD 3.1).
    let tools = || {
        feature(
            ptr("/tool_call_parser").transform(Transform::NonEmpty),
            ModelFeature::Tools,
            FeatureWhen::Truthy,
        )
    };
    built(
        ProviderDefBuilder::new(ProviderId::SGLANG, "SGLang")
            .ports([30000])
            .priority(60)
            .emulates(ProviderId::OLLAMA)
            .rule(
                Rule::strong(
                    names::SGLANG_ROOT,
                    vec![Check::get(
                        "/",
                        Expect::json_equals("", text("SGLang is running")),
                    )],
                )
                .with_public(true),
            )
            .rule(Rule::strong(
                names::SGLANG_MODELS,
                vec![Check::get(
                    "/v1/models",
                    Expect::array_any("/data", Expect::json_equals("/owned_by", text("sglang"))),
                )],
            ))
            .rule(model_info(names::SGLANG_MODEL_INFO, "/model_info"))
            .rule(model_info(names::SGLANG_GET_MODEL_INFO, "/get_model_info"))
            .version_source(ValueSource::get("/server_info", "/version"))
            .version_source(ValueSource::get("/get_server_info", "/version"))
            .model_list(openai_models(
                ModelFields::new()
                    .with_served_context(ptr("/max_model_len"))
                    .with_default_state(LoadState::Loaded),
            ))
            .enrich(EnrichSpec::endpoint(
                Request::get("/model_info"),
                ModelFields::new()
                    .with_feature(feature(
                        ptr("/is_generation"),
                        ModelFeature::Embedding,
                        FeatureWhen::Equals(Value::Bool(false)),
                    ))
                    .with_feature(feature(
                        ptr("/is_generation"),
                        ModelFeature::Chat,
                        FeatureWhen::Equals(Value::Bool(true)),
                    ))
                    .with_feature(tools()),
            ))
            // 0.5.6 and later; a 404 on older servers skips the spec silently (TRD 3.3).
            .enrich(EnrichSpec::endpoint(
                Request::get("/server_info"),
                ModelFields::new().with_feature(tools()),
            ))
            // The deprecated alias, the only route before 0.5.6 (OQ-3).
            .enrich(EnrichSpec::endpoint(
                Request::get("/get_server_info"),
                ModelFields::new().with_feature(tools()),
            )),
    )
}

fn tgi() -> ProviderDef {
    built(
        ProviderDefBuilder::new(ProviderId::TGI, "Text Generation Inference")
            .ports([8080, 3000])
            .priority(70)
            .rule(
                Rule::strong(
                    names::TGI_INFO,
                    vec![Check::get(
                        "/info",
                        Expect::json_equals("/router", text("text-generation-router")),
                    )],
                )
                .with_public(true),
            )
            .version_source(ValueSource::get("/info", "/version"))
            .model_list(openai_models(
                ModelFields::new().with_default_state(LoadState::Loaded),
            ))
            .enrich(EnrichSpec::endpoint(
                Request::get("/info"),
                ModelFields::new().with_served_context(ptr("/max_total_tokens")),
            )),
    )
}

fn llama_cpp() -> ProviderDef {
    let router = ModelListSpec::new(Request::get("/models"), "/data", "/id").with_fields(
        ModelFields::new().with_state(StateMap::new(ptr("/status/value"), status_pairs())),
    );
    let single = openai_models(
        ModelFields::new()
            .with_trained_context(ptr("/meta/n_ctx_train"))
            .with_feature(has("/input_modalities", "image", ModelFeature::Vision))
            .with_feature(has("/output_modalities", "audio", ModelFeature::Audio))
            .with_default_state(LoadState::Loaded),
    );
    // `is_sleeping` is a boolean; a state map reads `true` and `false` as those strings.
    let sleeping = StateMap::new(
        ptr("/is_sleeping"),
        vec![
            ("true".to_owned(), LoadState::Sleeping),
            ("false".to_owned(), LoadState::Loaded),
        ],
    );
    built(
        ProviderDefBuilder::new(ProviderId::LLAMA_CPP, "llama.cpp")
            .ports([9931, 8080])
            .priority(80)
            .rule(
                Rule::strong(
                    names::LLAMA_CPP_HEALTH,
                    vec![Check::get(
                        "/health",
                        Expect::header_equals("Server", "llama.cpp"),
                    )],
                )
                .with_public(true),
            )
            .rule(Rule::strong(
                names::LLAMA_CPP_MODELS,
                vec![Check::get(
                    "/v1/models",
                    Expect::array_any("/data", Expect::json_equals("/owned_by", text("llamacpp"))),
                )],
            ))
            .rule(Rule::weak(
                names::LLAMA_CPP_PROPS,
                vec![
                    Check::get("/props", Expect::JsonExists("/build_info".into())),
                    Check::get(
                        "/props",
                        Expect::JsonExists("/default_generation_settings".into()),
                    ),
                ],
            ))
            .version_source(ValueSource::get("/props", "/build_info"))
            .model_list(router)
            .model_list(single)
            .enrich(EnrichSpec::endpoint(
                Request::get("/props"),
                ModelFields::new()
                    .with_served_context(ptr("/default_generation_settings/n_ctx"))
                    .with_feature(FeatureRule::new(
                        ptr("/modalities/vision"),
                        ModelFeature::Vision,
                    ))
                    // Builds that report the template's capabilities default Jinja on (TRD 3.4).
                    .with_feature(FeatureRule::new(
                        ptr("/chat_template_caps/supports_tool_calls"),
                        ModelFeature::Tools,
                    ))
                    .with_state(sleeping),
            )),
    )
}

fn vllm() -> ProviderDef {
    built(
        ProviderDefBuilder::new(ProviderId::VLLM, "vLLM")
            .ports([8000])
            .priority(90)
            .rule(Rule::strong(
                names::VLLM_MODELS,
                vec![Check::get(
                    "/v1/models",
                    Expect::array_any("/data", Expect::json_equals("/owned_by", text("vllm"))),
                )],
            ))
            .rule(
                Rule::weak(
                    names::VLLM_VERSION,
                    vec![
                        Check::get("/version", Expect::JsonKeysExactly(vec!["version".into()])),
                        Check::get("/health", Expect::Status(200)),
                        Check::get("/health", Expect::BodyEquals(String::new())),
                    ],
                )
                .with_public(true),
            )
            .version_source(ValueSource::get("/version", "/version"))
            .model_list(openai_models(
                ModelFields::new()
                    .with_served_context(ptr("/max_model_len"))
                    .with_default_state(LoadState::Loaded),
            )),
    )
}

fn lm_studio() -> ProviderDef {
    let v1 = ModelListSpec::new(Request::get("/api/v1/models"), "/models", "/key").with_fields(
        ModelFields::new()
            .with_display_name(ptr("/display_name"))
            .with_quantization(ptr("/quantization/name"))
            .with_params(ptr("/params_string"))
            .with_family(ptr("/architecture"))
            .with_format(ptr("/format"))
            .with_size_bytes(ptr("/size_bytes"))
            .with_trained_context(ptr("/max_context_length"))
            .with_served_context(ptr("/loaded_instances/0/config/context_length"))
            // Loaded is `NonEmpty(/loaded_instances)`: the transform yields a boolean, read as the
            // strings `true` and `false`.
            .with_state(StateMap::new(
                FieldMap::ptr("/loaded_instances").transform(Transform::NonEmpty),
                vec![
                    ("true".to_owned(), LoadState::Loaded),
                    ("false".to_owned(), LoadState::NotLoaded),
                ],
            ))
            .with_feature(FeatureRule::new(
                ptr("/capabilities/vision"),
                ModelFeature::Vision,
            ))
            .with_feature(FeatureRule::new(
                ptr("/capabilities/trained_for_tool_use"),
                ModelFeature::Tools,
            ))
            .with_feature(FeatureRule::new(
                FieldMap::ptr("/capabilities/reasoning").transform(Transform::NonEmpty),
                ModelFeature::Reasoning,
            ))
            .with_feature(is("/type", "embedding", ModelFeature::Embedding)),
    );
    let v0 = ModelListSpec::new(Request::get("/api/v0/models"), "/data", "/id").with_fields(
        ModelFields::new()
            .with_state(StateMap::new(
                ptr("/state"),
                vec![
                    ("loaded".to_owned(), LoadState::Loaded),
                    ("not-loaded".to_owned(), LoadState::NotLoaded),
                ],
            ))
            .with_feature(is("/type", "vlm", ModelFeature::Vision))
            .with_feature(is("/type", "embeddings", ModelFeature::Embedding)),
    );
    let all_of_keys = |keys: &[&str]| {
        Expect::AllOf(
            keys.iter()
                .map(|k| Expect::JsonExists((*k).to_owned()))
                .collect(),
        )
    };
    built(
        ProviderDefBuilder::new(ProviderId::LM_STUDIO, "LM Studio")
            .ports([1234])
            .priority(100)
            .rule(Rule::strong(
                names::LM_STUDIO_V1,
                vec![Check::get(
                    "/api/v1/models",
                    Expect::array_any(
                        "/models",
                        all_of_keys(&["/key", "/type", "/loaded_instances"]),
                    ),
                )],
            ))
            .rule(Rule::strong(
                names::LM_STUDIO_V0,
                vec![Check::get(
                    "/api/v0/models",
                    Expect::array_any("/data", all_of_keys(&["/compatibility_type", "/state"])),
                )],
            ))
            .model_list(v1)
            .model_list(v0),
    )
}

fn ollama() -> ProviderDef {
    let tags = ModelListSpec::new(Request::get("/api/tags"), "/models", "/name").with_fields(
        ModelFields::new()
            .with_quantization(ptr("/details/quantization_level"))
            .with_params(ptr("/details/parameter_size"))
            .with_family(ptr("/details/family"))
            .with_format(ptr("/details/format"))
            .with_size_bytes(ptr("/size")),
    );
    let running = EnrichSpec::join_list(
        Request::get("/api/ps"),
        "/models",
        "/name",
        ModelFields::new()
            .with_served_context(ptr("/context_length"))
            .with_default_state(LoadState::Loaded),
        LoadState::NotLoaded,
    );
    let show = EnrichSpec::per_model(
        Request::post_json("/api/show", json!({ "model": "{model}" })),
        ModelFields::new()
            .with_trained_context(
                FieldMap::ptr("/model_info")
                    .transform(Transform::KeySuffix(".context_length".to_owned())),
            )
            .with_feature(has("/capabilities", "completion", ModelFeature::Completion))
            .with_feature(has("/capabilities", "vision", ModelFeature::Vision))
            .with_feature(has("/capabilities", "tools", ModelFeature::Tools))
            .with_feature(has("/capabilities", "thinking", ModelFeature::Reasoning))
            .with_feature(has("/capabilities", "embedding", ModelFeature::Embedding))
            .with_feature(has("/capabilities", "audio", ModelFeature::Audio))
            .with_feature(has("/capabilities", "speech", ModelFeature::Audio)),
    );
    built(
        ProviderDefBuilder::new(ProviderId::OLLAMA, "Ollama")
            .ports([11434])
            .priority(110)
            .rule(
                Rule::weak(
                    names::OLLAMA_ROOT,
                    vec![
                        Check::get("/", Expect::BodyEquals("Ollama is running".into())),
                        Check::get("/api/version", Expect::JsonIsString("/version".into())),
                    ],
                )
                .with_public(true),
            )
            .version_source(ValueSource::get("/api/version", "/version"))
            .model_list(tags)
            .enrich(running)
            .enrich(show),
    )
}

/// The generic OpenAI-compatible fallback: no ports, always last.
fn openai_compatible() -> ProviderDef {
    built(
        ProviderDefBuilder::new(ProviderId::OPENAI_COMPATIBLE, "OpenAI-compatible")
            .priority(1000)
            .rule(Rule::weak(
                names::OPENAI_MODELS,
                vec![Check::get(
                    "/v1/models",
                    Expect::array_all("/data", Expect::JsonIsString("/id".into())),
                )],
            ))
            .model_list(openai_models(ModelFields::new())),
    )
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;
    use crate::provider::Providers;
    use crate::provider::dsl::{Method, Strength};

    /// `^[a-z0-9_]+(\+[a-z0-9_]+)*$`
    fn is_valid_rule_name(name: &str) -> bool {
        !name.is_empty()
            && name.split('+').all(|tag| {
                !tag.is_empty()
                    && tag
                        .bytes()
                        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
            })
    }

    #[test]
    fn koboldcpp_and_litellm_carry_their_dsl_extensions() {
        let defs = definitions();
        let get = |id: &ProviderId| defs.iter().find(|d| d.id() == id).unwrap();
        let hints = get(&ProviderId::KOBOLDCPP).auth_hints();
        assert!(matches!(hints, [h] if h.pointer == "/protected" && h.equals == Value::Bool(true)));
        assert!(get(&ProviderId::OLLAMA).auth_hints().is_empty());
        let has_remote = get(&ProviderId::LITELLM).enrich().iter().any(|s| {
            matches!(s, EnrichSpec::PerModel { fields, .. } | EnrichSpec::JoinList { fields, .. } | EnrichSpec::Endpoint { fields, .. }
                if fields.remote_from.is_some())
        });
        assert!(has_remote);
    }

    #[test]
    fn every_builtin_builds_and_ids_are_the_twelve() {
        let defs = definitions();
        let mut got: Vec<&str> = defs.iter().map(|d| d.id().as_str()).collect();
        let mut expected: Vec<&str> = ProviderId::builtin_ids()
            .iter()
            .map(ProviderId::as_str)
            .collect();
        expected.sort_unstable();
        got.sort_unstable();
        assert_eq!(got, expected);
        assert_eq!(Providers::builtin().enabled().count(), 12);
    }

    #[test]
    fn priorities_and_ports_follow_the_trd_table() {
        let table: [(ProviderId, u16, &[u16]); 12] = [
            (ProviderId::TABBY_API, 10, &[5000]),
            (ProviderId::KOBOLDCPP, 20, &[5001]),
            (ProviderId::LOCALAI, 30, &[8080]),
            (ProviderId::LITELLM, 40, &[4000]),
            (ProviderId::XINFERENCE, 50, &[9997]),
            (ProviderId::SGLANG, 60, &[30000]),
            (ProviderId::TGI, 70, &[3000, 8080]),
            (ProviderId::LLAMA_CPP, 80, &[8080, 9931]),
            (ProviderId::VLLM, 90, &[8000]),
            (ProviderId::LM_STUDIO, 100, &[1234]),
            (ProviderId::OLLAMA, 110, &[11434]),
            (ProviderId::OPENAI_COMPATIBLE, 1000, &[]),
        ];
        let registry = Providers::builtin();
        for (id, priority, ports) in table {
            let def = registry.get(&id).unwrap();
            assert_eq!(def.priority(), priority, "{id}");
            assert_eq!(def.default_ports(), ports, "{id}");
            assert!(!def.affine_only(), "{id}");
            assert_eq!(def.openai_base_path(), "/v1", "{id}");
        }
    }

    #[test]
    fn rule_names_are_unique_per_provider_and_match_the_pattern() {
        for def in definitions() {
            let mut seen = BTreeSet::new();
            for rule in def.rules() {
                assert!(
                    is_valid_rule_name(&rule.name),
                    "{}: bad rule name {:?}",
                    def.id(),
                    rule.name
                );
                assert!(
                    seen.insert(rule.name.clone()),
                    "{}: {:?}",
                    def.id(),
                    rule.name
                );
            }
        }
    }

    #[test]
    fn a_rule_name_has_one_tag_per_check() {
        for def in definitions() {
            for rule in def.rules() {
                assert_eq!(
                    rule.name.split('+').count(),
                    rule.checks.len(),
                    "{}: {:?}",
                    def.id(),
                    rule.name
                );
            }
        }
    }

    #[test]
    fn public_rules_are_the_daggers_of_the_trd_table() {
        let registry = Providers::builtin();
        let public = |id: &ProviderId| -> Vec<String> {
            registry
                .get(id)
                .unwrap()
                .rules()
                .iter()
                .filter(|r| r.public)
                .map(|r| r.name.clone())
                .collect()
        };
        assert_eq!(public(&ProviderId::TABBY_API), [names::TABBY_SERVICEINFO]);
        assert_eq!(
            public(&ProviderId::KOBOLDCPP),
            [names::KOBOLD_SERVICEINFO, names::KOBOLD_EXTRA_VERSION]
        );
        assert_eq!(public(&ProviderId::LOCALAI), [names::LOCALAI_WELL_KNOWN]);
        assert_eq!(public(&ProviderId::LITELLM), [names::LITELLM_LIVELINESS]);
        assert_eq!(public(&ProviderId::XINFERENCE), [names::XINFERENCE_AUTH]);
        assert_eq!(public(&ProviderId::SGLANG), [names::SGLANG_ROOT]);
        assert_eq!(public(&ProviderId::TGI), [names::TGI_INFO]);
        assert_eq!(public(&ProviderId::LLAMA_CPP), [names::LLAMA_CPP_HEALTH]);
        assert_eq!(public(&ProviderId::VLLM), [names::VLLM_VERSION]);
        assert_eq!(public(&ProviderId::OLLAMA), [names::OLLAMA_ROOT]);
        assert!(public(&ProviderId::LM_STUDIO).is_empty());
        assert!(public(&ProviderId::OPENAI_COMPATIBLE).is_empty());
    }

    #[test]
    fn strengths_match_the_table() {
        use Strength::{Strong, Weak};
        let registry = Providers::builtin();
        let strengths = |id: &ProviderId| -> Vec<Strength> {
            registry
                .get(id)
                .unwrap()
                .rules()
                .iter()
                .map(|r| r.strength)
                .collect()
        };
        assert_eq!(strengths(&ProviderId::TABBY_API), [Strong, Strong]);
        assert_eq!(strengths(&ProviderId::KOBOLDCPP), [Strong, Strong]);
        assert_eq!(strengths(&ProviderId::LOCALAI), [Strong, Weak]);
        assert_eq!(strengths(&ProviderId::LITELLM), [Strong]);
        assert_eq!(strengths(&ProviderId::XINFERENCE), [Strong, Strong]);
        assert_eq!(
            strengths(&ProviderId::SGLANG),
            [Strong, Strong, Strong, Strong]
        );
        assert_eq!(strengths(&ProviderId::TGI), [Strong]);
        assert_eq!(strengths(&ProviderId::LLAMA_CPP), [Strong, Strong, Weak]);
        assert_eq!(strengths(&ProviderId::VLLM), [Strong, Weak]);
        assert_eq!(strengths(&ProviderId::LM_STUDIO), [Strong, Strong]);
        assert_eq!(strengths(&ProviderId::OLLAMA), [Weak]);
        assert_eq!(strengths(&ProviderId::OPENAI_COMPATIBLE), [Weak]);
    }

    #[test]
    fn sglang_reads_the_tool_call_parser_from_three_info_routes() {
        let defs = definitions();
        let def = defs.iter().find(|d| d.id() == &ProviderId::SGLANG).unwrap();
        let routes: Vec<&str> = def
            .enrich()
            .iter()
            .map(|spec| match spec {
                EnrichSpec::Endpoint {
                    request, fields, ..
                } => {
                    assert!(
                        fields.features.iter().any(|r| {
                            r.feature == ModelFeature::Tools
                                && r.when == FeatureWhen::Truthy
                                && r.field.pointer == "/tool_call_parser"
                                && r.field.transform == Some(Transform::NonEmpty)
                        }),
                        "{}",
                        request.path
                    );
                    request.path.as_str()
                }
                other => panic!("unexpected spec {other:?}"),
            })
            .collect();
        assert_eq!(routes, ["/model_info", "/server_info", "/get_server_info"]);
    }

    #[test]
    fn only_ollama_enriches_with_a_post() {
        for def in definitions() {
            let posts = def
                .enrich()
                .iter()
                .filter(|e| {
                    matches!(e, EnrichSpec::PerModel { request, .. } if request.method == Method::Post)
                })
                .count();
            let expected = usize::from(def.id() == &ProviderId::OLLAMA);
            assert_eq!(posts, expected, "{}", def.id());
        }
    }

    #[test]
    fn version_sources_follow_the_table() {
        let registry = Providers::builtin();
        let sources = |id: &ProviderId| -> Vec<(String, String)> {
            registry
                .get(id)
                .unwrap()
                .version_sources()
                .iter()
                .map(|s| (s.request.path.clone(), s.pointer.clone()))
                .collect()
        };
        let pair = |a: &str, b: &str| (a.to_owned(), b.to_owned());
        assert!(sources(&ProviderId::TABBY_API).is_empty());
        assert!(sources(&ProviderId::LM_STUDIO).is_empty());
        assert_eq!(
            sources(&ProviderId::OLLAMA),
            [pair("/api/version", "/version")]
        );
        assert_eq!(sources(&ProviderId::VLLM), [pair("/version", "/version")]);
        assert_eq!(
            sources(&ProviderId::LOCALAI),
            [
                pair("/.well-known/localai.json", "/version"),
                pair("/version", "/version")
            ]
        );
        assert_eq!(
            sources(&ProviderId::SGLANG),
            [
                pair("/server_info", "/version"),
                pair("/get_server_info", "/version")
            ]
        );
        assert_eq!(
            sources(&ProviderId::LLAMA_CPP),
            [pair("/props", "/build_info")]
        );
    }

    #[test]
    fn model_lists_follow_the_table() {
        let registry = Providers::builtin();
        let lists = |id: &ProviderId| -> Vec<String> {
            registry
                .get(id)
                .unwrap()
                .model_lists()
                .iter()
                .map(|l| l.request.path.clone())
                .collect()
        };
        assert_eq!(lists(&ProviderId::OLLAMA), ["/api/tags"]);
        assert_eq!(lists(&ProviderId::LLAMA_CPP), ["/models", "/v1/models"]);
        assert_eq!(
            lists(&ProviderId::LM_STUDIO),
            ["/api/v1/models", "/api/v0/models"]
        );
        for id in [
            ProviderId::TABBY_API,
            ProviderId::KOBOLDCPP,
            ProviderId::LOCALAI,
            ProviderId::LITELLM,
            ProviderId::XINFERENCE,
            ProviderId::SGLANG,
            ProviderId::TGI,
            ProviderId::VLLM,
            ProviderId::OPENAI_COMPATIBLE,
        ] {
            assert_eq!(lists(&id), ["/v1/models"], "{id}");
        }
    }

    #[test]
    fn default_registry_is_the_builtin_one() {
        let ids =
            |r: &Providers| -> Vec<ProviderId> { r.enabled().map(|d| d.id().clone()).collect() };
        assert_eq!(ids(&Providers::default()), ids(&Providers::builtin()));
    }

    #[test]
    fn only_keeps_the_others_as_guards() {
        let registry = Providers::only([ProviderId::OLLAMA]).unwrap();
        assert_eq!(registry.enabled().count(), 1);
        assert_eq!(registry.guards_of(&ProviderId::OLLAMA).len(), 2);
    }
}
