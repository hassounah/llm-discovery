//! UX-L4: every example has a `// Run:` line, and the line names the example and the features its manifest
//! entry requires, so a copied command works.

#![allow(clippy::expect_used)] // test helpers outside `#[test]` fns

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).to_path_buf()
}

/// `[[example]]` entries of the manifest: name to its `required-features` (sorted).
fn required_features() -> BTreeMap<String, Vec<String>> {
    let manifest = std::fs::read_to_string(root().join("Cargo.toml")).expect("Cargo.toml");
    let mut found = BTreeMap::new();
    let mut table: Option<&str> = None;
    let mut name: Option<String> = None;
    for line in manifest.lines().map(str::trim) {
        if line.starts_with('[') {
            table = Some(line);
            name = None;
            continue;
        }
        if table != Some("[[example]]") {
            continue;
        }
        if let Some(value) = line.strip_prefix("name = ") {
            let n = value.trim_matches('"').to_owned();
            found.entry(n.clone()).or_insert_with(Vec::new);
            name = Some(n);
        } else if let (Some(value), Some(n)) = (line.strip_prefix("required-features = "), &name) {
            let mut features: Vec<String> = value
                .trim_matches(['[', ']'])
                .split(',')
                .map(|f| f.trim().trim_matches('"').to_owned())
                .filter(|f| !f.is_empty())
                .collect();
            features.sort();
            found.insert(n.clone(), features);
        }
    }
    found
}

/// The example files, by name.
fn examples() -> Vec<(String, String)> {
    let mut out = Vec::new();
    for entry in std::fs::read_dir(root().join("examples")).expect("examples/") {
        let path = entry.expect("entry").path();
        if path.extension().is_some_and(|e| e == "rs") {
            let name = path
                .file_stem()
                .and_then(|s| s.to_str())
                .expect("a name")
                .to_owned();
            out.push((
                name,
                std::fs::read_to_string(&path).expect("example source"),
            ));
        }
    }
    out.sort();
    out
}

/// The command in the example's `// Run:` line.
fn run_line(source: &str) -> Option<&str> {
    source.lines().find_map(|l| l.strip_prefix("// Run: "))
}

#[test]
fn every_example_has_a_run_line_that_matches_its_manifest_entry() {
    let manifest = required_features();
    let examples = examples();
    assert!(examples.len() >= 10, "{} examples found", examples.len());
    for (name, source) in &examples {
        let line = run_line(source).unwrap_or_else(|| panic!("{name}.rs has no `// Run:` line"));
        let words: Vec<&str> = line.split_whitespace().collect();
        assert_eq!(
            &words[..3],
            ["cargo", "run", "-p"],
            "{name}: starts with cargo run -p"
        );
        assert_eq!(words[3], "llm-discovery-client", "{name}: the package");
        let at = words
            .iter()
            .position(|w| *w == "--example")
            .unwrap_or_else(|| panic!("{name}: no --example in `{line}`"));
        assert_eq!(words[at + 1], name, "{name}: the example name in `{line}`");

        let mut features: Vec<String> = words
            .iter()
            .position(|w| *w == "--features")
            .map(|i| words[i + 1].split(',').map(str::to_owned).collect())
            .unwrap_or_default();
        features.sort();
        let required = manifest.get(name).cloned().unwrap_or_default();
        assert_eq!(
            features, required,
            "{name}: `{line}` must pass exactly the manifest's required-features"
        );
    }
}

#[test]
fn every_manifest_example_has_a_file_and_every_example_that_takes_arguments_says_so() {
    let manifest = required_features();
    let examples = examples();
    for name in manifest.keys() {
        assert!(
            examples.iter().any(|(n, _)| n == name),
            "the manifest names example {name}, which has no file"
        );
    }
    for (name, source) in &examples {
        let line = run_line(source).expect("a run line");
        // `mock` needs no server; every other example takes a base URL and a model id.
        let takes_arguments = line.ends_with("<base-url> <model-id>");
        assert_eq!(takes_arguments, name != "mock", "{name}: `{line}`");
    }
}

// --- The README (UX-M4, UX-M6, UX-L1) -------------------------------------------------------------------

fn readme() -> String {
    std::fs::read_to_string(root().join("README.md")).expect("README.md")
}

/// The tracing target prefixes the backend library logs under (rig-core 0.47.2): explicit `rig::` targets
/// (`rig::completions`, `rig::embedding`, ...) and, for events with no target, its module path `rig_core::`.
/// The README's log-filter advice must silence every one.
const BACKEND_LOG_TARGETS: [&str; 2] = ["rig", "rig_core"];

#[test]
fn the_log_filter_advice_names_every_backend_target() {
    let readme = readme();
    let text = normalised(&readme);
    let all = BACKEND_LOG_TARGETS
        .iter()
        .map(|t| format!("{t}=off"))
        .collect::<Vec<_>>()
        .join(",");
    assert!(
        text.contains(&format!("`{all}`")),
        "the README does not advise filtering with `{all}`"
    );
    assert!(
        text.contains(&format!("EnvFilter::new(\"info,{all}\")")),
        "the README's EnvFilter example does not use {all}"
    );
    // No place advises a filter that silences only some targets.
    for target in BACKEND_LOG_TARGETS {
        let lone = format!("EnvFilter::new(\"info,{target}=off\")");
        assert!(!text.contains(&lone), "the README advises only {lone}");
    }
}

fn normalised(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// The code blocks of the README that follow a `<!-- mirrors examples/<name>.rs -->` marker: the example
/// name and the block's lines.
fn mirrored_blocks(readme: &str) -> Vec<(String, Vec<String>)> {
    let mut found = Vec::new();
    let mut lines = readme.lines();
    while let Some(line) = lines.next() {
        let Some(name) = line
            .trim()
            .strip_prefix("<!-- mirrors examples/")
            .and_then(|rest| rest.strip_suffix(".rs -->"))
        else {
            continue;
        };
        let fence = lines.next().expect("a fence after the marker");
        assert_eq!(
            fence, "```rust,no_run",
            "{name}: a mirrored block is no_run"
        );
        let body: Vec<String> = lines
            .by_ref()
            .take_while(|l| *l != "```")
            .map(str::to_owned)
            .collect();
        found.push((name.to_owned(), body));
    }
    found
}

/// The lines a reader sees (a line starting `# ` is hidden scaffolding), in paragraphs.
fn visible_paragraphs(block: &[String]) -> Vec<String> {
    let mut paragraphs = vec![String::new()];
    for line in block {
        if line == "#" || line.starts_with("# ") {
            continue;
        }
        if line.trim().is_empty() {
            if !paragraphs.last().is_some_and(String::is_empty) {
                paragraphs.push(String::new());
            }
        } else if let Some(last) = paragraphs.last_mut() {
            last.push_str(line);
            last.push('\n');
        }
    }
    paragraphs.retain(|p| !p.trim().is_empty());
    paragraphs
}

#[test]
fn each_mirrored_readme_block_appears_verbatim_in_its_example() {
    let readme = readme();
    let blocks = mirrored_blocks(&readme);
    assert!(blocks.len() >= 3, "{} mirrored blocks", blocks.len());
    let examples = examples();
    for (name, block) in blocks {
        let (_, source) = examples
            .iter()
            .find(|(n, _)| *n == name)
            .unwrap_or_else(|| {
                panic!("the README mirrors examples/{name}.rs, which does not exist")
            });
        let source = normalised(source);
        let paragraphs = visible_paragraphs(&block);
        assert!(!paragraphs.is_empty(), "{name}: nothing visible");
        for paragraph in paragraphs {
            assert!(
                source.contains(&normalised(&paragraph)),
                "the README block for {name} has drifted from examples/{name}.rs; this part is not in it:\n{paragraph}"
            );
        }
    }
}

#[test]
fn every_rust_block_in_the_readme_is_mirrored_and_not_run() {
    let readme = readme();
    let fences = readme.lines().filter(|l| l.starts_with("```rust")).count();
    assert_eq!(
        fences,
        mirrored_blocks(&readme).len(),
        "a rust block has no marker"
    );
}

#[test]
fn the_readmes_first_line_names_the_manifests_rust_version() {
    let manifest = std::fs::read_to_string(root().join("Cargo.toml")).expect("Cargo.toml");
    let msrv = manifest
        .lines()
        .find_map(|l| l.strip_prefix("rust-version = "))
        .expect("a rust-version")
        .trim_matches('"')
        .to_owned();
    let readme = readme();
    let first = readme.lines().next().expect("a first line");
    assert!(first.contains(&msrv), "`{first}` does not name Rust {msrv}");
}

#[test]
fn the_readmes_links_are_absolute_so_they_work_on_docs_rs_and_crates_io() {
    for line in readme().lines() {
        let mut rest = line;
        while let Some(at) = rest.find("](") {
            let target = &rest[at + 2..];
            assert!(
                target.starts_with("https://") || target.starts_with('#'),
                "a relative link in the README: {line}"
            );
            rest = target;
        }
    }
}

// --- The rustdoc sentences (UX-M5) ----------------------------------------------------------------------

/// The doc comment lines (`///` and `//!`) of `file`, with the markers removed and the spaces collapsed.
fn doc_text(file: &str) -> String {
    let text = std::fs::read_to_string(root().join(file)).expect("a source file");
    let docs: Vec<&str> = text
        .lines()
        .map(str::trim_start)
        .filter_map(|l| l.strip_prefix("///").or_else(|| l.strip_prefix("//!")))
        .collect();
    normalised(&docs.join(" "))
}

fn assert_doc(file: &str, sentence: &str) {
    assert!(
        doc_text(file).contains(&normalised(sentence)),
        "{file} lost the rustdoc sentence: {sentence}"
    );
}

/// The doc comment directly above `pub fn <name>(` in lib.rs.
fn factory_docs(name: &str) -> String {
    let text = std::fs::read_to_string(root().join("src/lib.rs")).expect("lib.rs");
    let lines: Vec<&str> = text.lines().collect();
    let at = lines
        .iter()
        .position(|l| l.starts_with(&format!("pub fn {name}(")))
        .unwrap_or_else(|| panic!("no pub fn {name}"));
    let docs: Vec<&str> = lines[..at]
        .iter()
        .rev()
        .take_while(|l| l.starts_with("///") || l.starts_with("#["))
        .filter_map(|l| l.strip_prefix("///"))
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    normalised(&docs.join(" "))
}

#[test]
fn the_required_rustdoc_sentences_are_in_the_sources() {
    // D51: how to read `Support`.
    assert_doc("src/support.rs", "to decide whether to offer a feature");
    assert_doc("src/support.rs", "to rely on");
    // D55: `text`, not `content`.
    assert_doc("src/message.rs", "hence `text`, not `content`");
    // D23: a timer set to `None` can hold the connection forever.
    let options = doc_text("src/options.rs");
    assert!(
        options.matches("hold the connection forever").count() >= 3,
        "the root, first_byte_timeout and stream_idle_timeout say a stalled server can hold the connection forever"
    );
    // The probe: a fresh scanner per call, and the addresses the core refuses.
    assert_doc("src/endpoint.rs", "with a fresh core scanner per call");
    assert_doc(
        "src/endpoint.rs",
        "The core never probes unspecified or cloud-metadata addresses",
    );
    // The caller runs tools.
    assert_doc("src/chat.rs", "the caller runs tools");
    assert!(readme().contains("the caller runs tools"));
}

#[test]
fn the_connect_anywhere_sentence_is_on_the_crate_root_and_every_factory() {
    let sentence = normalised(
        "The client connects to whatever the record names; checking that a record comes from a source you \
         trust is the caller's job.",
    );
    assert!(doc_text("src/lib.rs").contains(&sentence), "the crate root");
    for name in [
        "chat_model",
        "chat_model_with",
        "embedding_model",
        "embedding_model_with",
        "endpoint_client",
        "endpoint_client_with",
    ] {
        assert!(
            factory_docs(name).contains(&sentence),
            "the rustdoc of {name} lacks the connect-anywhere sentence"
        );
    }
}
