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
