//! Schema and coverage checks for `tests/fixtures/**/manifest.json` (plan step 0.4).
//!
//! The manifests are read with plain serde. Entries a manifest does not list are served as
//! 404 by the matrix, so a fixture only records the paths its provider answers.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use serde::Deserialize;

use llm_discovery::ProviderId;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Headers {
    #[serde(default)]
    server: Option<String>,
    #[serde(default, rename = "content-type")]
    content_type: Option<String>,
    #[serde(default, rename = "www-authenticate")]
    www_authenticate: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Entry {
    method: String,
    path: String,
    #[serde(default)]
    req_body: Option<String>,
    status: u16,
    headers: Headers,
    body: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    expected_provider: String,
    expected_confidence: String,
    synthetic: bool,
    recorded_at: String,
    entries: Vec<Entry>,
}

/// The 11 built-in providers, each with the labels a fixture set must offer.
const PROVIDERS: [&str; 11] = [
    "ollama",
    "vllm",
    "sglang",
    "llama_cpp",
    "lm_studio",
    "koboldcpp",
    "tabby_api",
    "localai",
    "xinference",
    "tgi",
    "litellm",
];

const NEGATIVE: [&str; 5] = [
    "nginx-default",
    "grafana",
    "jupyter",
    "impostor-401",
    "hostile-strings",
];

const CONFIDENCES: [&str; 4] = ["Confirmed", "Probable", "PortGuess", "Unidentified"];

/// Largest body a recorded entry may hold.
const MAX_BODY: usize = 64 * 1024;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

/// Every `(provider dir, label, manifest)` under the fixtures root.
fn load() -> Vec<(String, String, Manifest)> {
    let mut out = Vec::new();
    for provider in fs::read_dir(root()).unwrap() {
        let provider = provider.unwrap();
        if !provider.file_type().unwrap().is_dir() {
            continue;
        }
        let pname = provider.file_name().to_string_lossy().into_owned();
        for label in fs::read_dir(provider.path()).unwrap() {
            let label = label.unwrap();
            let lname = label.file_name().to_string_lossy().into_owned();
            let path = label.path().join("manifest.json");
            let text =
                fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            let manifest: Manifest =
                serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            out.push((pname.clone(), lname, manifest));
        }
    }
    out
}

#[test]
fn every_manifest_parses_with_plain_serde_and_is_well_formed() {
    let all = load();
    assert!(!all.is_empty());
    for (provider, label, m) in &all {
        let who = format!("{provider}/{label}");
        assert!(
            m.expected_provider == "none"
                || PROVIDERS.contains(&m.expected_provider.as_str())
                || m.expected_provider == ProviderId::OPENAI_COMPATIBLE.as_str(),
            "{who}: unknown expected_provider {:?}",
            m.expected_provider
        );
        assert!(
            CONFIDENCES.contains(&m.expected_confidence.as_str()),
            "{who}: bad confidence {:?}",
            m.expected_confidence
        );
        assert!(
            m.recorded_at.len() == 20 && m.recorded_at.ends_with('Z'),
            "{who}: recorded_at must be RFC 3339 UTC"
        );
        assert!(!m.entries.is_empty(), "{who}: no entries");

        let mut seen = BTreeSet::new();
        for e in &m.entries {
            assert!(
                e.method == "GET" || e.method == "POST",
                "{who}: method {}",
                e.method
            );
            assert!(
                e.path.starts_with('/') && !e.path.starts_with("//"),
                "{who}: path {}",
                e.path
            );
            assert!((100..600).contains(&e.status), "{who}: status {}", e.status);
            assert_eq!(
                e.method == "POST",
                e.req_body.is_some(),
                "{who}: {} {} req_body only on POST",
                e.method,
                e.path
            );
            assert!(e.body.len() <= MAX_BODY, "{who}: body over 64 KiB");
            assert!(
                seen.insert((e.method.clone(), e.path.clone(), e.req_body.clone())),
                "{who}: duplicate {} {}",
                e.method,
                e.path
            );
            if let Some(ct) = &e.headers.content_type
                && ct.contains("json")
                && e.status < 400
            {
                assert!(
                    serde_json::from_str::<serde_json::Value>(&e.body).is_ok(),
                    "{who}: {} body is not JSON",
                    e.path
                );
            }
            if e.status == 401 {
                assert!(
                    e.headers.www_authenticate.is_some()
                        || e.headers.server.is_some()
                        || e.headers.content_type.is_some(),
                    "{who}: 401 without headers"
                );
            }
        }
    }
}

#[test]
fn every_provider_has_a_default_and_an_auth_variant() {
    let mut labels: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for (p, l, _) in load() {
        labels.entry(p).or_default().insert(l);
    }
    for p in PROVIDERS {
        let set = labels
            .get(p)
            .unwrap_or_else(|| panic!("no fixtures for {p}"));
        let base = match p {
            "llama_cpp" => set.contains("single") && set.contains("router"),
            "lm_studio" => set.contains("v1") && set.contains("v0"),
            _ => set.contains("default"),
        };
        assert!(base, "{p}: missing its base set(s): {set:?}");
        assert!(
            set.contains("auth-required") && set.contains("auth-ok"),
            "{p}: needs auth-required and auth-ok: {set:?}"
        );
    }
}

#[test]
fn the_five_negative_sets_exist() {
    let labels: BTreeSet<String> = load()
        .into_iter()
        .filter(|(p, _, _)| p == "_negative")
        .map(|(_, l, _)| l)
        .collect();
    for n in NEGATIVE {
        assert!(labels.contains(n), "missing _negative/{n}");
    }
}

#[test]
fn emulation_traps_exist_and_expect_the_emulator() {
    let all = load();
    let find = |p: &str, l: &str| {
        all.iter()
            .find(|(pp, ll, _)| pp == p && ll == l)
            .map(|(_, _, m)| m)
            .unwrap_or_else(|| panic!("missing trap {p}/{l}"))
    };
    let kobold = find("koboldcpp", "trap-ollama-emulation-api-version");
    assert_eq!(kobold.expected_provider, "koboldcpp");
    assert!(
        kobold
            .entries
            .iter()
            .any(|e| e.path == "/api/version" && e.body.contains("0.7.0"))
    );
    let sglang = find("sglang", "trap-ollama-root-route");
    assert_eq!(sglang.expected_provider, "sglang");
    assert!(
        sglang
            .entries
            .iter()
            .any(|e| e.path == "/" && e.body == "Ollama is running")
    );
    let tabby = find("tabby_api", "trap-extra-version-without-protected");
    assert_eq!(tabby.expected_provider, "tabby_api");
    assert!(
        tabby
            .entries
            .iter()
            .any(|e| e.path == "/api/extra/version" && !e.body.contains("protected"))
    );
    let localai = find("localai", "trap-version-and-health-look-like-vllm");
    assert_eq!(localai.expected_provider, "localai");
    assert!(
        localai
            .entries
            .iter()
            .any(|e| e.path == "/health" && e.body.is_empty())
    );
    let impostor = find("llama_cpp", "trap-impostor-props");
    assert_ne!(impostor.expected_provider, "llama_cpp");
    assert!(impostor.entries.iter().any(|e| e.path == "/props"));
}

#[test]
fn negative_sets_identify_as_nothing_or_openai_compatible() {
    for (p, l, m) in load() {
        if p == "_negative" && l != "hostile-strings" {
            assert!(
                m.expected_provider == "none" || m.expected_provider == "openai_compatible",
                "_negative/{l}: {}",
                m.expected_provider
            );
        }
    }
}

#[test]
fn hostile_sets_carry_control_and_format_characters_in_every_extracted_field() {
    let all = load();
    let body_of = |p: &str, l: &str, path: &str| -> String {
        let (_, _, m) = all.iter().find(|(pp, ll, _)| pp == p && ll == l).unwrap();
        m.entries
            .iter()
            .filter(|e| e.path == path)
            .map(|e| e.body.clone())
            .collect::<Vec<_>>()
            .join("\n")
    };
    let hostile = |s: &str| -> bool {
        // JSON bodies carry the characters as escapes, text bodies as the characters themselves.
        s.contains("\\u001b")
            || s.contains('\u{1b}')
            || s.contains("\\u202e")
            || s.contains("\\u200b")
            || s.contains("\\u0085")
    };
    let h = "_negative";
    let l = "hostile-strings";
    // version, family, quantization, parameter size, format, id, feature, and the error body.
    for path in [
        "/api/version",
        "/api/tags",
        "/api/show",
        "/api/ps",
        "/v1/models",
    ] {
        assert!(hostile(&body_of(h, l, path)), "{path} has no hostile text");
    }
    let tags = body_of(h, l, "/api/tags");
    for field in ["format", "family", "parameter_size", "quantization_level"] {
        let at = tags.find(field).unwrap_or_else(|| panic!("no {field}"));
        assert!(
            hostile(&tags[at..(at + 60).min(tags.len())]),
            "{field} is clean"
        );
    }
    let lm = body_of("lm_studio", "hostile-display-name", "/api/v1/models");
    for field in [
        "display_name",
        "architecture",
        "\"name\":\"Q4",
        "params_string",
    ] {
        let at = lm.find(field).unwrap_or_else(|| panic!("no {field}"));
        assert!(
            hostile(&lm[at..(at + 60).min(lm.len())]),
            "{field} is clean"
        );
    }
}

#[test]
fn counts_synthetic_fixtures() {
    let all = load();
    let synthetic = all.iter().filter(|(_, _, m)| m.synthetic).count();
    // CI prints this line; real recordings replace synthetic sets over time (R-14).
    println!("synthetic fixtures: {synthetic}/{}", all.len());
    assert_eq!(
        synthetic,
        all.len(),
        "a hand-written set must say synthetic: true"
    );
}
