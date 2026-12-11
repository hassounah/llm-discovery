//! Static dialects (D21). A dialect cannot carry a runtime URL or provider id (F4), so there is one const
//! per built-in provider and one shared generic one; the base URL goes through `with_base_url`.
//!
//! Every dialect authenticates with an empty key and `OptionalBearer`, so rig never writes an
//! `Authorization` header: the transport adds it (D24). Every dialect has `catalog_priced == false`
//! (D20), so no catalog price or fact applies. A quirk changes only with a fixture or live test that
//! proves it, and the documentation reference goes beside the const.

use super::convert::media_type_known;
use crate::backend::WireFeatures;
use crate::options::Protocol;
use llm_discovery::ProviderId;
use rig_core::providers::openai::wire::{Auth, Dialect, LLAMACPP, Quirks};

/// The quirks every dialect shares: Chat Completions at `<base>/chat/completions`, an optional bearer and
/// no catalog.
const fn base_quirks() -> Quirks {
    let mut quirks = Quirks::openai();
    quirks.auth = Auth::OptionalBearer;
    quirks.catalog_priced = false;
    quirks
}

const fn dialect(name: &'static str, quirks: Quirks) -> Dialect {
    Dialect::gateway(name, "http://localhost/v1", "LLM_DISCOVERY_UNUSED").with_quirks(quirks)
}

/// Every provider without its own entry, and custom ids. The base URL always comes from the record.
pub(super) const GENERIC: Dialect = dialect("llm-discovery/generic", base_quirks());

/// vLLM serves the OpenAI Chat Completions API as is.
const VLLM: Dialect = dialect("llm-discovery/vllm", base_quirks());

/// SGLang: an OpenAI-compatible serving API, the same as vLLM.
const SGLANG: Dialect = dialect("llm-discovery/sglang", base_quirks());

/// llama.cpp's `llama-server` keeps rig's own quirks for it (`--jinja` tools, `json_schema`,
/// `reasoning_content`), with the catalog off.
const LLAMA_CPP: Dialect = {
    let mut quirks = LLAMACPP.quirks;
    quirks.auth = Auth::OptionalBearer;
    quirks.catalog_priced = false;
    dialect("llm-discovery/llama_cpp", quirks)
};

/// LM Studio's `/v1` compatibility layer.
const LM_STUDIO: Dialect = dialect("llm-discovery/lm_studio", base_quirks());

/// KoboldCpp's OpenAI-compatible endpoint. Step 2.4 (`tests/providers.rs`) replays a synthetic fixture
/// whose stream ends in a finish chunk and `[DONE]`; no recording or documentation page seen so far shows a
/// KoboldCpp stream that ends in `[DONE]` alone, so `done_without_finish_reason` stays off and a bare
/// `[DONE]` is `Truncated` (fail closed). Turn it on only when a real stream shows the need.
const KOBOLDCPP: Dialect = dialect("llm-discovery/koboldcpp", base_quirks());

/// TabbyAPI accepts a bearer key.
const TABBY_API: Dialect = dialect("llm-discovery/tabby_api", base_quirks());

/// LocalAI is an OpenAI drop-in.
const LOCALAI: Dialect = dialect("llm-discovery/localai", base_quirks());

/// Xinference's `/v1`.
const XINFERENCE: Dialect = dialect("llm-discovery/xinference", base_quirks());

/// Text Generation Inference's Messages API. Step 2.4 did not confirm that `response_format` is unsupported
/// (the documentation could not be read when this was written), so it is not refused here; a server that
/// rejects it answers with its own error, which the client returns. Change it only with a fixture or a live
/// run that shows the rejection.
const TGI: Dialect = dialect("llm-discovery/tgi", base_quirks());

/// LiteLLM, an OpenAI-format gateway.
const LITELLM: Dialect = dialect("llm-discovery/litellm", base_quirks());

/// The dialect for a provider: its own const when it is a built-in OpenAI-compatible provider, the shared
/// generic one for anything else (custom ids, `openai_compatible`, `None`).
pub(super) fn for_provider(provider: Option<&ProviderId>) -> &'static Dialect {
    let Some(provider) = provider else {
        return &GENERIC;
    };
    match provider.as_str() {
        "vllm" => &VLLM,
        "sglang" => &SGLANG,
        "llama_cpp" => &LLAMA_CPP,
        "lm_studio" => &LM_STUDIO,
        "koboldcpp" => &KOBOLDCPP,
        "tabby_api" => &TABBY_API,
        "localai" => &LOCALAI,
        "xinference" => &XINFERENCE,
        "tgi" => &TGI,
        "litellm" => &LITELLM,
        _ => &GENERIC,
    }
}

/// What `precheck` needs to know about the wire for `protocol` and `provider` (D19, §6.2).
pub(super) fn features(protocol: Protocol, provider: Option<&ProviderId>) -> WireFeatures {
    if protocol == Protocol::OllamaNative {
        return WireFeatures {
            response_format: true,
            tools: true,
            video: false,
            typed: media_type_known,
        };
    }
    let dialect = for_provider(provider);
    WireFeatures {
        response_format: dialect.quirks.supports_response_format,
        tools: dialect.quirks.supports_tools,
        // llama-server expects `input_video`, which rig does not send: refused rather than mis-sent.
        video: provider != Some(&ProviderId::LLAMA_CPP),
        typed: media_type_known,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_builtin_provider_gets_its_own_dialect_and_the_rest_share_the_generic_one() {
        let expected = [
            (ProviderId::VLLM, "llm-discovery/vllm"),
            (ProviderId::SGLANG, "llm-discovery/sglang"),
            (ProviderId::LLAMA_CPP, "llm-discovery/llama_cpp"),
            (ProviderId::LM_STUDIO, "llm-discovery/lm_studio"),
            (ProviderId::KOBOLDCPP, "llm-discovery/koboldcpp"),
            (ProviderId::TABBY_API, "llm-discovery/tabby_api"),
            (ProviderId::LOCALAI, "llm-discovery/localai"),
            (ProviderId::XINFERENCE, "llm-discovery/xinference"),
            (ProviderId::TGI, "llm-discovery/tgi"),
            (ProviderId::LITELLM, "llm-discovery/litellm"),
            (ProviderId::OPENAI_COMPATIBLE, "llm-discovery/generic"),
            (ProviderId::OLLAMA, "llm-discovery/generic"),
        ];
        for (id, name) in expected {
            assert_eq!(for_provider(Some(&id)).name, name, "{id:?}");
        }
        let custom = ProviderId::custom("my-gateway").expect("id");
        assert_eq!(for_provider(Some(&custom)).name, "llm-discovery/generic");
        assert_eq!(for_provider(None).name, "llm-discovery/generic");
    }

    #[test]
    fn no_dialect_has_a_catalog_a_credential_header_or_a_real_url() {
        for id in ProviderId::builtin_ids().iter().map(Some).chain([None]) {
            let d = for_provider(id);
            assert!(!d.quirks.catalog_priced, "{}", d.name);
            assert_eq!(d.quirks.auth, Auth::OptionalBearer, "{}", d.name);
            assert_eq!(d.base_url, "http://localhost/v1", "{}", d.name);
            assert_eq!(d.api_key_env, "LLM_DISCOVERY_UNUSED", "{}", d.name);
            assert!(d.name.starts_with("llm-discovery/"), "{}", d.name);
        }
    }

    #[test]
    fn llama_cpp_keeps_rigs_quirks() {
        let d = for_provider(Some(&ProviderId::LLAMA_CPP));
        assert!(d.quirks.supports_image_tool_results);
        assert_eq!(d.quirks.verify_path, LLAMACPP.quirks.verify_path);
    }
}
