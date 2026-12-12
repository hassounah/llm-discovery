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
    use std::fmt::Write as _;
    use std::path::Path;

    use url::Url;

    use super::*;
    use crate::backend::precheck;
    use crate::chat::{ChatRequest, ResponseFormat};
    use crate::message::{ContentPart, DocumentSource, MediaSource, Message, ToolChoice, ToolSpec};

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

    // The providers page (D64): its "what the client refuses" table is rendered from `precheck`.

    const BEGIN: &str = "<!-- generated:begin -->";
    const END: &str = "<!-- generated:end -->";
    const REGEN: &str = "LLM_DISCOVERY_CLIENT_REGEN_DOCS";

    fn part(label: &'static str, content: ContentPart) -> (&'static str, ChatRequest) {
        (
            label,
            ChatRequest::new(vec![Message::human_parts(vec![content])]),
        )
    }

    fn tool() -> ToolSpec {
        ToolSpec::new("t", "a tool", serde_json::json!({"type": "object"}))
    }

    /// The probes, one per column: a request that uses exactly one thing.
    fn probes() -> Vec<(&'static str, ChatRequest)> {
        let image = |source| ContentPart::Image {
            source,
            mime_type: Some("image/png".to_owned()),
        };
        let audio = |source| ContentPart::Audio {
            source,
            mime_type: Some("audio/wav".to_owned()),
        };
        let base64 = || MediaSource::Base64 {
            data: "aGk=".to_owned(),
        };
        let remote = || MediaSource::Url {
            url: Url::parse("https://example.com/a").expect("url"),
        };
        let text = || ChatRequest::new(vec![Message::human("hi")]);
        vec![
            part("Image (base64)", image(base64())),
            part("Image (URL)", image(remote())),
            part("Audio (base64)", audio(base64())),
            part("Audio (URL)", audio(remote())),
            part(
                "Video",
                ContentPart::Video {
                    source: base64(),
                    mime_type: Some("video/mp4".to_owned()),
                },
            ),
            part(
                "PDF",
                ContentPart::Document {
                    source: DocumentSource::Base64 {
                        data: "JVBERi0xLjQ=".to_owned(),
                    },
                    mime_type: Some("application/pdf".to_owned()),
                },
            ),
            part(
                "Text document",
                ContentPart::Document {
                    source: DocumentSource::Text {
                        text: "notes".to_owned(),
                    },
                    mime_type: None,
                },
            ),
            ("Tools", text().tool(tool())),
            (
                "`tool_choice`",
                text().tool(tool()).tool_choice(ToolChoice::Auto),
            ),
            (
                "`response_format`",
                text().response_format(ResponseFormat::json_object()),
            ),
        ]
    }

    /// The rows, as (label, protocol, provider): every built-in provider on its own wire, Ollama on both,
    /// and the fallback.
    fn rows() -> Vec<(String, Protocol, Option<ProviderId>)> {
        let mut rows = Vec::new();
        for id in ProviderId::builtin_ids() {
            if *id == ProviderId::OLLAMA {
                rows.push((
                    "`ollama` (native)".to_owned(),
                    Protocol::OllamaNative,
                    Some(id.clone()),
                ));
                rows.push((
                    "`ollama` via `/v1`".to_owned(),
                    Protocol::OpenAiCompatible,
                    Some(id.clone()),
                ));
            } else {
                rows.push((
                    format!("`{}`", id.as_str()),
                    Protocol::OpenAiCompatible,
                    Some(id.clone()),
                ));
            }
        }
        rows.push((
            "a custom id, or none".to_owned(),
            Protocol::OpenAiCompatible,
            None,
        ));
        rows
    }

    /// The generated table.
    fn refusal_table() -> String {
        let probes = probes();
        let mut out = String::from("| Server |");
        for (label, _) in &probes {
            write!(out, " {label} |").expect("write");
        }
        out.push_str("\n| --- |");
        for _ in &probes {
            out.push_str(" --- |");
        }
        out.push('\n');
        for (label, protocol, provider) in rows() {
            write!(out, "| {label} |").expect("write");
            let wire = features(protocol, provider.as_ref());
            for (_, request) in &probes {
                let cell = match precheck(protocol, wire, request) {
                    Ok(()) => "sent",
                    Err(_) => "**refused**",
                };
                write!(out, " {cell} |").expect("write");
            }
            out.push('\n');
        }
        out
    }

    /// The hand-written acceptance table's rows (label without "(unverified)", cells), from the page.
    fn hand_rows(page: &str) -> Vec<(String, Vec<String>)> {
        let mut lines = page
            .lines()
            .skip_while(|l| !l.starts_with("| Server | Image (base64)"));
        lines.next().expect("the acceptance table header");
        lines.next().expect("the acceptance table rule");
        lines
            .take_while(|l| l.starts_with('|'))
            .map(|l| {
                let cells: Vec<String> = l
                    .trim_matches('|')
                    .split('|')
                    .map(|c| c.trim().to_owned())
                    .collect();
                let label = cells[0].replace(" (unverified)", "");
                (label, cells[1..].to_vec())
            })
            .collect()
    }

    #[test]
    fn the_hand_tables_agree_with_the_generated_refusals() {
        let page = std::fs::read_to_string(page_path())
            .expect("docs/providers.md")
            .replace("\r\n", "\n");
        // Hand-table row label -> generated row label.
        let names = [
            ("Ollama (native)", "`ollama` (native)"),
            ("Ollama via `/v1`", "`ollama` via `/v1`"),
            ("vLLM", "`vllm`"),
            ("SGLang", "`sglang`"),
            ("llama.cpp", "`llama_cpp`"),
            ("LM Studio", "`lm_studio`"),
            ("KoboldCpp", "`koboldcpp`"),
            ("TabbyAPI", "`tabby_api`"),
            ("LocalAI", "`localai`"),
            ("Xinference", "`xinference`"),
            ("TGI", "`tgi`"),
            ("LiteLLM", "`litellm`"),
            ("Generic fallback", "`openai_compatible`"),
            ("Generic fallback", "a custom id, or none"),
        ];
        let hand = hand_rows(&page);
        let generated = refusal_table();
        let generated_cells = |label: &str| -> Vec<bool> {
            generated
                .lines()
                .find(|l| l.starts_with(&format!("| {label} |")))
                .unwrap_or_else(|| panic!("no generated row {label}"))
                .split('|')
                .skip(2)
                .map(|c| c.contains("refused"))
                .collect()
        };
        // Every generated row has a hand row (a new built-in provider needs one), and the reverse.
        assert_eq!(rows().len(), names.len(), "a provider has no hand row");
        assert_eq!(hand.len(), names.len() - 1, "hand rows: {hand:?}");
        for (hand_label, generated_label) in names {
            let (_, cells) = hand
                .iter()
                .find(|(h, _)| h == hand_label)
                .unwrap_or_else(|| panic!("no hand row {hand_label:?}"));
            let label = hand_label;
            let refused = generated_cells(generated_label);
            // Hand columns: image b64, image URL, audio, video, PDF, text doc. Generated columns: image
            // b64, image URL, audio b64, audio URL, video, PDF, text doc, ... (audio by URL is refused for
            // every provider and is not a hand column).
            let columns = [
                ("image (base64)", refused[0]),
                ("image (URL)", refused[1]),
                ("audio", refused[2]),
                ("video", refused[4]),
                ("PDF", refused[5]),
                ("text document", refused[6]),
            ];
            assert_eq!(cells.len(), columns.len(), "{label}: {cells:?}");
            for (cell, (column, refuses)) in cells.iter().zip(columns) {
                assert_eq!(
                    cell.contains("N (ours)"),
                    refuses,
                    "{label}, {column}: the hand table says {cell:?}, the generated table {}",
                    if refuses { "refuses" } else { "sends" }
                );
            }
        }
        // The id table names every built-in provider id.
        for id in ProviderId::builtin_ids() {
            assert!(
                page.contains(&format!("`{}`", id.as_str())),
                "the id table does not name {}",
                id.as_str()
            );
        }
    }

    fn page_path() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/providers.md")
    }

    /// The page with its generated section replaced by `table`.
    fn page_with(page: &str, table: &str) -> String {
        let start = page.find(BEGIN).expect("the begin marker") + BEGIN.len();
        let end = page.find(END).expect("the end marker");
        assert!(start <= end, "the markers are out of order");
        format!("{}\n\n{}\n{}", &page[..start], table, &page[end..])
    }

    #[test]
    fn providers_page_matches_the_precheck_table() {
        let path = page_path();
        // A checkout may turn line endings into CRLF; the page is compared as LF text and written as LF.
        let page = std::fs::read_to_string(&path)
            .expect("docs/providers.md")
            .replace("\r\n", "\n");
        let want = page_with(&page, &refusal_table());
        if std::env::var_os(REGEN).is_some() {
            std::fs::write(&path, &want).expect("write docs/providers.md");
            return;
        }
        assert!(
            page == want,
            "docs/providers.md is out of date with the precheck table; regenerate it with\n    \
             {REGEN}=1 cargo test -p llm-discovery-client --lib providers_page\n"
        );
    }

    #[test]
    fn the_refusal_table_has_the_cells_the_trd_table_has() {
        let table = refusal_table();
        let row = |name: &str| -> Vec<String> {
            table
                .lines()
                .find(|l| l.starts_with(&format!("| {name} |")))
                .unwrap_or_else(|| panic!("no row {name}"))
                .split('|')
                .skip(2)
                .map(|c| c.trim().to_owned())
                .collect()
        };
        // Columns: image b64, image URL, audio b64, audio URL, video, PDF, text doc, tools, tool_choice,
        // response_format.
        let refused = "**refused**";
        let native = row("`ollama` (native)");
        assert_eq!(native[1], refused, "Ollama native takes no image URL");
        assert_eq!(native[2], refused);
        assert_eq!(native[4], refused);
        assert_eq!(native[5], refused);
        assert_eq!(native[8], refused, "no tool_choice on Ollama native");
        let llama = row("`llama_cpp`");
        assert_eq!(llama[4], refused, "llama.cpp expects input_video");
        assert_eq!(llama[1], "sent");
        let vllm = row("`vllm`");
        assert!(vllm[..3].iter().all(|c| c == "sent"));
        for name in ["`vllm`", "`litellm`", "a custom id, or none"] {
            assert_eq!(row(name)[3], refused, "{name}: audio is base64 only");
        }
    }
}
