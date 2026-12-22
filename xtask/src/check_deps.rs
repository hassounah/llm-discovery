//! `cargo xtask check-deps`: persistent dependency-graph invariants.
//!
//! - `aws-lc-rs` is absent from the whole workspace graph.
//! - Exactly one hyper 1.x and exactly one rustls 0.23 are present.
//! - No openssl.
//! - The core's normal tree has no `rig-*` and no `schemars`; the client's has no `rig-reqwest` and no
//!   `rig-derive`; the client's requirement on the core is in the same `0.x` series (D37).
//! - The same series rule holds on the agent edges (agent-core to the core and to the client).
//! - The agent crate's direct normal dependencies are free of rig, `rmcp`, `jsonschema`, a YAML crate and
//!   a regex crate, except the optional `regex` and `regex-syntax` that only `fs-tools` enables (D237; the
//!   skill matchers stay hand-written, D113); the facade pins agent-core exactly and has no regex crate of
//!   its own; `rustix`, `crc32fast` and `unicode-normalization` are optional and enabled only by
//!   `file-store` (`rustix`, `crc32fast`) and `fs-sandbox` (`rustix`, `unicode-normalization`); `regex` and
//!   `regex-syntax` are optional and enabled only by `fs-tools`.
//! - The real graph: agent-core's normal tree has no `regex*` crate without `fs-tools`, and has `regex` with
//!   it (DR11).
//! - The policy-side files of `fs_sandbox` do no file-system I/O, and only `lexical.rs` mints a `Rest`.
//! - Every `# floor:` marker in the two agent manifests and the TUI's follows D77 (numbers only).
//! - Logging stays in one file (D105): nothing under `crates/llm-discovery-agent-core/src` except
//!   `obs.rs` may use `tracing`, a log macro, `println!` and its kin, `dbg!`, or a direct `stderr()` or
//!   `stdout()` handle.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use regex::Regex;
use serde_json::Value;

use crate::check_floors::{self, Version};

/// The crate that holds the agent code (D113).
const AGENT_CORE: &str = "llm-discovery-agent-core";
/// The facade crate users depend on.
const FACADE: &str = "llm-discovery-agent";
/// The manifests whose floor markers are checked, relative to the workspace root: the two agent crates and
/// the TUI, which depends on the agent (D130).
const AGENT_MANIFESTS: &[&str] = &[
    "crates/llm-discovery-agent-core/Cargo.toml",
    "crates/llm-discovery-agent/Cargo.toml",
    "crates/llm-discovery-tui/Cargo.toml",
];
/// Where the logging guard looks, relative to the workspace root.
const LOGGING_SCOPE: &str = "crates/llm-discovery-agent-core/src";
/// The one file allowed to log.
const OBS_FILE: &str = "obs.rs";

/// The edges whose requirement must stay in the same `0.x` series (D37, D41): the client re-exports core
/// types, and the agent crate re-exports both.
const SERIES_EDGES: &[(&str, &str)] = &[
    ("llm-discovery-client", "llm-discovery"),
    (AGENT_CORE, "llm-discovery"),
    (AGENT_CORE, "llm-discovery-client"),
];

/// Crates that must never appear in the graph.
const FORBIDDEN: &[&str] = &[
    "aws-lc-rs",
    "aws-lc-sys",
    "aws-lc-fips-sys",
    "openssl",
    "openssl-sys",
    "native-tls",
];

/// Parses `cargo tree --prefix none` output into crate name -> set of `version [source]` keys.
///
/// The source (the trailing `(path or git url)`) is part of the key, so two crates with the same
/// version from different sources count as two. The `(*)` and `(proc-macro)` markers are not
/// sources.
pub fn parse_tree(text: &str) -> BTreeMap<String, BTreeSet<String>> {
    let mut crates: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        let (Some(name), Some(version)) = (parts.next(), parts.next()) else {
            continue;
        };
        let Some(version) = version.strip_prefix('v') else {
            continue;
        };
        let source: Vec<&str> = parts
            .filter(|p| *p != "(*)" && *p != "(proc-macro)" && !p.contains('\u{1b}'))
            .collect();
        let key = if source.is_empty() {
            version.to_owned()
        } else {
            format!("{version} {}", source.join(" "))
        };
        crates.entry(name.to_owned()).or_default().insert(key);
    }
    crates
}

/// Checks the invariants against a parsed graph. Returns the problems found.
pub fn check_graph(crates: &BTreeMap<String, BTreeSet<String>>) -> Vec<String> {
    let mut problems = Vec::new();
    for name in FORBIDDEN {
        if crates.contains_key(*name) {
            problems.push(format!(
                "forbidden crate `{name}` is in the dependency graph"
            ));
        }
    }
    for (name, prefix) in [("hyper", "1."), ("rustls", "0.23.")] {
        let found: Vec<&str> = crates.get(name).map_or_else(Vec::new, |versions| {
            versions
                .iter()
                .filter(|v| v.starts_with(prefix))
                .map(String::as_str)
                .collect()
        });
        if found.len() != 1 {
            problems.push(format!(
                "expected exactly one {name} {prefix}x, found {}: {found:?}",
                found.len()
            ));
        }
    }
    problems
}

/// Checks the core's normal tree (D37): the core must never depend on rig or schemars.
pub fn check_core_tree(crates: &BTreeMap<String, BTreeSet<String>>) -> Vec<String> {
    crates
        .keys()
        .filter(|name| name.starts_with("rig-") || *name == "schemars")
        .map(|name| format!("`{name}` is in the llm-discovery normal dependency tree"))
        .collect()
}

/// Checks the client's normal tree (D37): rig's own reqwest and derive crates stay out.
pub fn check_client_tree(crates: &BTreeMap<String, BTreeSet<String>>) -> Vec<String> {
    ["rig-reqwest", "rig-derive"]
        .into_iter()
        .filter(|name| crates.contains_key(*name))
        .map(|name| format!("`{name}` is in the llm-discovery-client normal dependency tree"))
        .collect()
}

/// Checks that each requirement on [`SERIES_EDGES`] has the same `0.x` minor as the crate it names
/// (D37, D41), because the depending crate re-exports its types.
pub fn check_series(edges: &[check_floors::Edge]) -> Vec<String> {
    let mut problems = Vec::new();
    for (from, to) in SERIES_EDGES {
        let Some(edge) = edges.iter().find(|e| e.from == *from && e.to == *to) else {
            problems.push(format!("found no {from} -> {to} dependency"));
            continue;
        };
        if edge.lower.series() != edge.local.series() {
            problems.push(format!(
                "{from} requires {to} `{}`, but {to} is {}: a breaking {to} release must be a breaking \
                 {from} release, so the requirement must be in the same series",
                edge.req, edge.local
            ));
        }
    }
    problems
}

/// The package named `name` in a `cargo metadata` document.
fn package<'a>(metadata: &'a Value, name: &str) -> Option<&'a Value> {
    metadata
        .get("packages")?
        .as_array()?
        .iter()
        .find(|p| p.get("name").and_then(Value::as_str) == Some(name))
}

/// The dependencies of `package` as `cargo metadata` lists them (every kind and target).
fn dependencies(package: &Value) -> impl Iterator<Item = &Value> {
    package
        .get("dependencies")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
}

/// Whether a dependency entry of `cargo metadata` is a normal one (not dev, not build).
fn is_normal(dep: &Value) -> bool {
    dep.get("kind").is_none_or(Value::is_null)
}

/// The names of a package's direct normal dependencies, from `cargo metadata`, each with whether it is
/// optional.
///
/// # Errors
///
/// Returns a message when the package is not in the document.
pub fn direct_normal_dependencies(
    metadata: &Value,
    name: &str,
) -> Result<Vec<(String, bool)>, String> {
    let package =
        package(metadata, name).ok_or_else(|| format!("cargo metadata has no `{name}`"))?;
    Ok(dependencies(package)
        .filter(|d| is_normal(d))
        .filter_map(|d| {
            let optional = d.get("optional").and_then(Value::as_bool) == Some(true);
            d.get("name")
                .and_then(Value::as_str)
                .map(|n| (n.to_owned(), optional))
        })
        .collect())
}

/// Whether the agent crate may not depend on `name` directly: rig, an MCP client, a JSON-schema validator,
/// a YAML parser or a regex engine (the skill format and the matchers are hand-written, D113).
///
/// The one exception is the optional `regex` and `regex-syntax` that only `fs-tools` enables (D237): they are
/// allowed when `optional`. `fancy-regex`, `regex-lite` and `regex-automata` stay forbidden outright, so nobody
/// bypasses `RegexBuilder`'s limits by building automata directly.
fn forbidden_agent_dependency(name: &str, optional: bool) -> bool {
    if matches!(name, "regex" | "regex-syntax") {
        return !optional;
    }
    name.starts_with("rig-")
        || name.starts_with("yaml-rust")
        || matches!(
            name,
            "rig"
                | "rmcp"
                | "jsonschema"
                | "serde_yaml"
                | "serde_yml"
                | "fancy-regex"
                | "regex-lite"
                | "regex-automata"
        )
}

/// Checks the direct normal dependencies of agent-core, each with its `optional` flag. Transitive ones are
/// not checked: a regex crate that only a dependency of a dependency pulls in is fine.
pub fn check_agent_tree(direct: &[(String, bool)]) -> Vec<String> {
    direct
        .iter()
        .filter(|(name, optional)| forbidden_agent_dependency(name, *optional))
        .map(|(name, _)| format!("`{name}` is a direct normal dependency of {AGENT_CORE}"))
        .collect()
}

/// Checks that the facade has no regex crate of its own: `regex`, `regex-syntax` and `regex-automata` reach
/// it only through agent-core's `fs-tools` feature (D237).
pub fn check_facade_tree(metadata: &Value) -> Vec<String> {
    let Some(facade) = package(metadata, FACADE) else {
        return vec![format!("cargo metadata has no `{FACADE}`")];
    };
    dependencies(facade)
        .filter(|d| is_normal(d))
        .filter_map(|d| d.get("name").and_then(Value::as_str))
        .filter(|name| matches!(*name, "regex" | "regex-syntax" | "regex-automata"))
        .map(|name| format!("`{name}` is a direct normal dependency of {FACADE}"))
        .collect()
}

/// Checks the facade's one dependency: agent-core, pinned with `=` to agent-core's local version (D113).
/// This edge has no D77 floor marker; the pin is its rule.
pub fn check_facade_pin(metadata: &Value) -> Vec<String> {
    let (Some(facade), Some(core)) = (package(metadata, FACADE), package(metadata, AGENT_CORE))
    else {
        return vec![format!("cargo metadata lacks {FACADE} or {AGENT_CORE}")];
    };
    let normal: Vec<&Value> = dependencies(facade).filter(|d| is_normal(d)).collect();
    let [dep] = normal.as_slice() else {
        return vec![format!(
            "{FACADE} must have exactly one normal dependency ({AGENT_CORE}), found {}",
            normal.len()
        )];
    };
    if dep.get("name").and_then(Value::as_str) != Some(AGENT_CORE) {
        return vec![format!(
            "{FACADE}'s only normal dependency must be {AGENT_CORE}"
        )];
    }
    let req = dep.get("req").and_then(Value::as_str).unwrap_or_default();
    let local = core
        .get("version")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let mut problems = Vec::new();
    if req != format!("={local}") {
        problems.push(format!(
            "{FACADE} requires {AGENT_CORE} `{req}`, but the pin must be exactly `={local}` \
             (the facade and agent-core release together)"
        ));
    }
    // the dependency entry itself: no features turned on behind the feature table's back (a
    // `features = ["__test-support"]` would ship the test mock through the facade), and the defaults off, so the
    // facade's own features alone decide what agent-core enables
    let no_features = dep
        .get("features")
        .and_then(Value::as_array)
        .is_some_and(Vec::is_empty);
    if !no_features {
        problems.push(format!(
            "{FACADE}'s dependency on {AGENT_CORE} must not name `features`; forward them in [features]"
        ));
    }
    if dep.get("uses_default_features").and_then(Value::as_bool) != Some(false) {
        problems.push(format!(
            "{FACADE}'s dependency on {AGENT_CORE} must set `default-features = false`"
        ));
    }
    problems.extend(check_facade_features(facade, core));
    problems
}

/// Checks that the facade forwards every public agent-core feature one to one (`name = ["agent-core/name"]`),
/// has the same default set, and has no `__test-support` feature (1.1-A7).
fn check_facade_features(facade: &Value, core: &Value) -> Vec<String> {
    const INTERNAL: &str = "__test-support";
    let features_of = |p: &Value| -> serde_json::Map<String, Value> {
        p.get("features")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default()
    };
    let (facade_features, core_features) = (features_of(facade), features_of(core));
    let mut problems = Vec::new();
    if facade_features.contains_key(INTERNAL) {
        problems.push(format!("{FACADE} must not have a `{INTERNAL}` feature"));
    }
    for name in core_features.keys() {
        if name == INTERNAL {
            continue;
        }
        if name == "default" {
            if facade_features.get(name) != core_features.get(name) {
                problems.push(format!(
                    "{FACADE}'s default features must equal {AGENT_CORE}'s"
                ));
            }
            continue;
        }
        let want = Value::Array(vec![Value::String(format!("{AGENT_CORE}/{name}"))]);
        if facade_features.get(name) != Some(&want) {
            problems.push(format!(
                "{FACADE} must forward feature `{name}` as exactly [\"{AGENT_CORE}/{name}\"]"
            ));
        }
    }
    for name in facade_features.keys() {
        if name != "default" && name != INTERNAL && !core_features.contains_key(name) {
            problems.push(format!(
                "{FACADE} has feature `{name}`, which {AGENT_CORE} lacks"
            ));
        }
    }
    problems
}

/// Checks that `rustix`, `crc32fast`, `unicode-normalization`, `regex` and `regex-syntax` are optional
/// dependencies of agent-core, and that only the features listed for each enable it: `rustix` by `file-store`
/// and `fs-sandbox`, `crc32fast` by `file-store`, `unicode-normalization` by `fs-sandbox`, `regex` and
/// `regex-syntax` by `fs-tools`. Each listed feature must exist and must enable the dependency with `dep:`.
/// A weak entry (`regex?/std`) does not enable the dependency, so it is allowed anywhere.
pub fn check_optional(metadata: &Value) -> Vec<String> {
    const GATED: &[(&str, &[&str])] = &[
        ("rustix", &["file-store", "fs-sandbox"]),
        ("crc32fast", &["file-store"]),
        ("unicode-normalization", &["fs-sandbox"]),
        ("regex", &["fs-tools"]),
        ("regex-syntax", &["fs-tools"]),
    ];
    let Some(core) = package(metadata, AGENT_CORE) else {
        return vec![format!("cargo metadata has no `{AGENT_CORE}`")];
    };
    let mut problems = Vec::new();
    for (name, _) in GATED {
        let entries: Vec<&Value> = dependencies(core)
            .filter(|d| is_normal(d) && d.get("name").and_then(Value::as_str) == Some(name))
            .collect();
        if entries.is_empty() {
            problems.push(format!("{AGENT_CORE} has no `{name}` dependency"));
        }
        if entries
            .iter()
            .any(|d| d.get("optional").and_then(Value::as_bool) != Some(true))
        {
            problems.push(format!(
                "`{name}` must be an optional dependency of {AGENT_CORE}"
            ));
        }
    }
    let Some(features) = core.get("features").and_then(Value::as_object) else {
        problems.push(format!("cargo metadata lists no features for {AGENT_CORE}"));
        return problems;
    };
    for (feature, enables) in features {
        let enables: Vec<&str> = enables
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .collect();
        for (name, allowed) in GATED {
            let mentioned = feature == name || enables.iter().any(|e| enables_dependency(e, name));
            if allowed.contains(&feature.as_str()) {
                if !enables.iter().any(|e| *e == format!("dep:{name}")) {
                    problems.push(format!("the `{feature}` feature must enable `dep:{name}`"));
                }
            } else if mentioned {
                problems.push(format!(
                    "the `{feature}` feature enables `{name}`; only {} may",
                    allowed
                        .iter()
                        .map(|f| format!("`{f}`"))
                        .collect::<Vec<_>>()
                        .join(" and ")
                ));
            }
        }
    }
    let required: BTreeSet<&str> = GATED
        .iter()
        .flat_map(|(_, allowed)| allowed.iter().copied())
        .collect();
    for feature in required {
        if !features.contains_key(feature) {
            problems.push(format!("{AGENT_CORE} has no `{feature}` feature"));
        }
    }
    problems
}

/// Whether a feature entry (`dep:x`, `x`, `x/f`, `dep:x/f`) turns on dependency `name`. The weak form `x?/f`
/// only configures `x` when something else enables it, so it does not count.
fn enables_dependency(entry: &str, name: &str) -> bool {
    let entry = entry.strip_prefix("dep:").unwrap_or(entry);
    entry == name || entry.starts_with(&format!("{name}/"))
}

/// Checks the `# floor: X (…)` markers of one agent manifest (D77). Only the numbers count, never the text
/// in brackets (Decision 10). For each `llm-discovery = {` and `llm-discovery-client = {` line with a
/// trailing marker `X`, with requirement lower bound `L` and the dependency's local version `V`:
///
/// 1. when `V < X` (the marked version is not reached), `X >= L`: a marker below its requirement fails;
/// 2. when `V >= X`, `L >= X`: release-plz bumped the dependency, so the requirement must have been raised
///    to the marker or past it (it moves to each new local version). A requirement below the marker fails
///    (the offline form of "on a release PR, local above published", §M16).
///
/// A line with no marker is skipped, and so is every other dependency, the facade's `=` pin included.
///
/// # Errors
///
/// Returns a message when the checker's own patterns cannot be built.
pub fn check_floor_markers(
    file: &str,
    manifest: &str,
    locals: &BTreeMap<String, Version>,
) -> Result<Vec<String>, String> {
    let line = Regex::new(
        r"^\s*(llm-discovery|llm-discovery-client|llm-discovery-agent)\s*=\s*\{([^}]*)\}\s*#\s*floor:\s*(\S+)",
    )
    .map_err(|e| e.to_string())?;
    let version = Regex::new(r#"version\s*=\s*"([^"]*)""#).map_err(|e| e.to_string())?;
    let assignment = Regex::new(r"^\s*([A-Za-z0-9_-]+)\s*[.=]").map_err(|e| e.to_string())?;
    let mut problems = Vec::new();
    for (number, text) in manifest.lines().enumerate() {
        let Some(caps) = line.captures(text) else {
            // Fail closed: a line that mentions `floor:` in any case and is not another crate's
            // `name = ...` line must have matched. That catches `# Floor:` typos, `workspace = true`,
            // tables and a marker on a continuation line.
            let others = assignment.captures(text).is_some_and(|c| {
                !matches!(
                    &c[1],
                    "llm-discovery"
                            | "llm-discovery-client"
                            | "llm-discovery-agent"
                            // Keys of a dependency table: `[dependencies.llm-discovery]` and friends.
                            | "version"
                            | "path"
                            | "features"
                            | "default-features"
                            | "optional"
                            | "package"
                            | "workspace"
                )
            });
            // A line that is only a comment is prose about markers, not a marker. A comment that itself
            // starts with `# floor:` is a marker that sits on its own line, away from its dependency (L7),
            // and is an error.
            let lowered = text.trim_start().to_ascii_lowercase();
            let prose = lowered.starts_with('#')
                && !lowered
                    .trim_start_matches('#')
                    .trim_start()
                    .starts_with("floor:");
            if text.to_ascii_lowercase().contains("floor:") && !others && !prose {
                problems.push(format!(
                    "{file}:{}: a `floor:` marker that is not in the form \
                     `llm-discovery[-client|-agent] = {{ ... version = \"X\" ... }} # floor: X (...)`: {}",
                    number + 1,
                    text.trim()
                ));
            }
            continue;
        };
        let (dep, body, marker) = (&caps[1], &caps[2], &caps[3]);
        let at = format!("{file}:{}: `{dep}`", number + 1);
        let Some(floor) = Version::parse(marker)
            .filter(|_| marker.split('.').all(|part| part.parse::<u64>().is_ok()))
        else {
            problems.push(format!("{at}: cannot read the floor marker `{marker}`"));
            continue;
        };
        let Some(requirement) = version.captures(body).map(|c| c[1].to_owned()) else {
            problems.push(format!("{at}: has a floor marker but no `version`"));
            continue;
        };
        let lower = match check_floors::lower_bound(&requirement) {
            Ok(lower) => lower,
            Err(e) => {
                problems.push(format!("{at}: {e}"));
                continue;
            }
        };
        let too_high = || {
            format!(
                "{at}: the floor marker {floor} is below the requirement `{requirement}`; \
                 the requirement may not be higher than the addition needs"
            )
        };
        match locals.get(dep) {
            None => {
                if floor < lower {
                    problems.push(too_high());
                }
                problems.push(format!(
                    "{at}: cannot check the marker: no local version of {dep} in `cargo metadata`"
                ));
            }
            // The marked version exists locally, so a release has moved the requirement: it may sit at the
            // marker or above it (release-plz raises it to each new local version), never below.
            Some(local) if *local >= floor => {
                if lower < floor {
                    problems.push(format!(
                        "{at}: {dep} is {local} here, at or above the floor marker {floor}, but the \
                         requirement `{requirement}` was not raised to {floor}"
                    ));
                }
            }
            // The marked version is not reached yet: the requirement is the local version and may not
            // exceed what the addition needs.
            Some(_) => {
                if floor < lower {
                    problems.push(too_high());
                }
            }
        }
    }
    Ok(problems)
}

/// The local versions of the two libraries the markers refer to, from `cargo metadata`.
fn marker_locals(metadata: &Value) -> BTreeMap<String, Version> {
    ["llm-discovery", "llm-discovery-client", FACADE]
        .into_iter()
        .filter_map(|name| {
            let version = package(metadata, name)?.get("version")?.as_str()?;
            Some((name.to_owned(), Version::parse(version)?))
        })
        .collect()
}

/// Blanks everything in Rust source that is not code: `//` comments, `/* */` comments (nested), string
/// and byte-string literals, raw strings (`r"…"`, `r#"…"#`, `br#"…"#`) and character literals. Every
/// blanked byte becomes a space and newlines are kept, so line numbers survive.
pub fn strip_non_code(source: &str) -> String {
    let bytes = source.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let blank = |out: &mut Vec<u8>, byte: u8| out.push(if byte == b'\n' { b'\n' } else { b' ' });
    let is_ident = |byte: u8| byte.is_ascii_alphanumeric() || byte == b'_';
    let mut i = 0;
    while i < bytes.len() {
        let byte = bytes[i];
        let next = bytes.get(i + 1).copied();
        if byte == b'/' && next == Some(b'/') {
            while i < bytes.len() && bytes[i] != b'\n' {
                blank(&mut out, bytes[i]);
                i += 1;
            }
        } else if byte == b'/' && next == Some(b'*') {
            let mut depth = 0_usize;
            while i < bytes.len() {
                if bytes[i] == b'/' && bytes.get(i + 1) == Some(&b'*') {
                    depth += 1;
                    out.extend_from_slice(b"  ");
                    i += 2;
                } else if bytes[i] == b'*' && bytes.get(i + 1) == Some(&b'/') {
                    depth -= 1;
                    out.extend_from_slice(b"  ");
                    i += 2;
                    if depth == 0 {
                        break;
                    }
                } else {
                    blank(&mut out, bytes[i]);
                    i += 1;
                }
            }
        } else if byte == b'"' {
            blank(&mut out, byte);
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' {
                    blank(&mut out, bytes[i]);
                    i += 1;
                    if i < bytes.len() {
                        blank(&mut out, bytes[i]);
                        i += 1;
                    }
                } else if bytes[i] == b'"' {
                    blank(&mut out, bytes[i]);
                    i += 1;
                    break;
                } else {
                    blank(&mut out, bytes[i]);
                    i += 1;
                }
            }
        } else if byte == b'r' && raw_string_start(bytes, i, is_ident).is_some() {
            let hashes = raw_string_start(bytes, i, is_ident).unwrap_or(0);
            // `r`, the hashes and the opening quote.
            let opening = 1 + hashes + 1;
            out.extend(std::iter::repeat_n(b' ', opening));
            i += opening;
            let mut closing = vec![b'"'];
            closing.extend(std::iter::repeat_n(b'#', hashes));
            while i < bytes.len() {
                if bytes[i..].starts_with(&closing) {
                    out.extend(std::iter::repeat_n(b' ', closing.len()));
                    i += closing.len();
                    break;
                }
                blank(&mut out, bytes[i]);
                i += 1;
            }
        } else if byte == b'\'' {
            match char_literal_len(source, i) {
                Some(len) => {
                    for &b in &bytes[i..i + len] {
                        blank(&mut out, b);
                    }
                    i += len;
                }
                None => {
                    out.push(byte);
                    i += 1;
                }
            }
        } else {
            out.push(byte);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// When a raw string starts at `bytes[at]` (an `r`), the number of `#` in its delimiter.
fn raw_string_start(bytes: &[u8], at: usize, is_ident: impl Fn(u8) -> bool) -> Option<usize> {
    // `r` ends an identifier such as `bar` or `for`; only `r`, `br` and `cr` at a token start open a raw
    // string.
    if at > 0
        && is_ident(bytes[at - 1])
        && !(matches!(bytes[at - 1], b'b' | b'c') && (at < 2 || !is_ident(bytes[at - 2])))
    {
        return None;
    }
    let mut j = at + 1;
    while bytes.get(j) == Some(&b'#') {
        j += 1;
    }
    (bytes.get(j) == Some(&b'"')).then_some(j - at - 1)
}

/// The byte length of the character literal that starts at `source[at]` (a `'`), or `None` for a lifetime
/// or a stray quote.
fn char_literal_len(source: &str, at: usize) -> Option<usize> {
    let rest = &source[at + 1..];
    let mut chars = rest.chars();
    let first = chars.next()?;
    if first == '\\' {
        // An escape: `'\n'`, `'\''`, `'\x41'`, `'\u{1F600}'`. The closing quote is within 12 bytes.
        let end = rest.char_indices().skip(2).find(|(_, c)| *c == '\'')?.0;
        return (end <= 12).then_some(end + 2);
    }
    if first == '\'' {
        return None;
    }
    (chars.next() == Some('\'')).then_some(first.len_utf8() + 2)
}

/// One rule of the logging guard.
struct Rule {
    pattern: Regex,
    what: &'static str,
}

fn logging_rules() -> Result<Vec<Rule>, String> {
    let build = |pattern: &str, what: &'static str| -> Result<Rule, String> {
        Ok(Rule {
            pattern: Regex::new(pattern).map_err(|e| e.to_string())?,
            what,
        })
    };
    Ok(vec![
        build(r"\btracing\s*::", "`tracing::`")?,
        build(r"\buse\s+(?:::)?tracing\b", "`use tracing`")?,
        build(r"\bextern\s+crate\s+tracing\b", "`extern crate tracing`")?,
        build(r"#\s*\[\s*instrument\b", "`#[instrument]`")?,
        build(
            r"\b(?:trace|debug|info|warn|error|event|span|log)\s*!\s*[(\[{]",
            "a log macro",
        )?,
        build(
            r"\b(?:println|eprintln|print|eprint|dbg)\s*!\s*[(\[{]",
            "a print or `dbg!` macro",
        )?,
        build(
            r"\b(?:stderr|stdout)\s*\(\s*\)",
            "a direct handle on stderr or stdout",
        )?,
    ])
}

/// The rule for `obs.rs` itself: no `?field` or `%field` formatting in an event (a `Debug` or `Display`
/// of a value would put arbitrary text in the log).
fn field_formatting_rule() -> Result<Rule, String> {
    Ok(Rule {
        pattern: Regex::new(r"[(,=]\s*[?%]\s*[A-Za-z_&*(]").map_err(|e| e.to_string())?,
        what: "`?field` or `%field` formatting",
    })
}

/// Checks one source file against the logging guard. `is_obs` selects the `obs.rs` rule instead of the
/// rest. Returns one problem per offending line and rule.
///
/// # Errors
///
/// Returns a message when the checker's own patterns cannot be built.
pub fn check_logging_source(
    label: &str,
    source: &str,
    is_obs: bool,
) -> Result<Vec<String>, String> {
    let rules = if is_obs {
        vec![field_formatting_rule()?]
    } else {
        logging_rules()?
    };
    let code = strip_non_code(source);
    let lines: Vec<&str> = code.lines().collect();
    let place = if is_obs { "in" } else { "outside" };
    let mut found_at: Vec<(usize, usize, String)> = Vec::new();
    for (index, rule) in rules.iter().enumerate() {
        // The rules run on the whole text, so a call that rustfmt split over lines is still seen; the
        // line comes from the offset of the match. One problem per offending line and rule.
        let mut reported = BTreeSet::new();
        for found in rule.pattern.find_iter(&code) {
            // For the `obs.rs` rule the offender is the `?` or `%`, which may be on a later line than
            // the `(` or `,` that opens the match.
            let at = if is_obs {
                found.start() + found.as_str().find(['?', '%']).unwrap_or(0)
            } else {
                found.start()
            };
            let number = code[..at].matches('\n').count();
            if reported.insert(number) {
                let text = lines.get(number).map_or("", |l| l.trim());
                found_at.push((
                    number,
                    index,
                    format!(
                        "{label}:{}: {} {place} {OBS_FILE} (D105): {text}",
                        number + 1,
                        rule.what,
                    ),
                ));
            }
        }
    }
    if is_obs {
        found_at.extend(obs_signature_problems(label, &code));
    }
    found_at.sort();
    Ok(found_at
        .into_iter()
        .map(|(_, _, problem)| problem)
        .collect())
}

/// The types a function in `obs.rs` may take (SM9): integers, `bool`, `Duration`, `Option`, and the crate's typed
/// ids, enums and records that carry no free text. Anything else is rejected, so a new parameter type has to be
/// added here on purpose. Paths are checked by their last segment, and `mut` is a keyword, not a type.
///
/// A type that carries free text is not on it, even when its own fields look harmless: `ToolCall` (the model's
/// name and id), `SkillError` and `StopReason` (their messages) are passed as `ToolName`, `SkillErrorCode` and
/// `StopCode`. Limit of the rule: it reads the name, not the type behind it, so a `type` alias that gives an
/// allowed name to a free-text type (`type Url = String;`) is not seen. Keep aliases out of the crate; a review
/// of a new allowlist entry checks what the name means.
const OBS_PARAM_TYPES: &[&str] = &[
    "u8",
    "u16",
    "u32",
    "u64",
    "usize",
    "i32",
    "i64",
    "isize",
    "bool",
    "Duration",
    "Option",
    "mut",
    "TurnId",
    "SessionId",
    "ToolName",
    "CallId",
    "SkillName",
    "ModelInfo",
    "Url",
    "ErrorKind",
    "SkillErrorCode",
    "SkillTrust",
    "SkillHiddenReason",
    "CatalogueTrim",
    "LoadReport",
    "StopCode",
    "UsageTotals",
    "Seam",
    "Unbounded",
    "HookPoint",
    "ToolSeam",
    "PoolSeam",
    "Recount",
    "SummaryCause",
    "FallbackCall",
    // 0008: toolkit and grant lines. `GrantKey` holds a value that is free text; the functions that take it log
    // its owner and kind only, which `GrantKey::new` restricts to a fixed pattern.
    "ToolkitName",
    "LoadVia",
    "UnloadReason",
    "ToolkitDropReason",
    "GrantScope",
    "GrantKey",
    "RevokeReason",
];

/// `code` with every `#[cfg(test)]` item blanked out (newlines kept, so line numbers hold): the attribute and the
/// item after it, to the `;` or to the `}` that closes its first `{`. The braces are balanced, so a module that
/// holds braces of its own is skipped whole and what follows it is still read.
fn without_test_items(code: &str) -> String {
    let mut bytes = code.as_bytes().to_vec();
    let attribute = "#[cfg(test)]";
    let mut from = 0;
    while let Some(found) = code[from..].find(attribute) {
        let start = from + found;
        let mut end = start + attribute.len();
        let mut depth = 0usize;
        for (at, byte) in bytes.iter().enumerate().skip(end) {
            match byte {
                b';' if depth == 0 => {
                    end = at + 1;
                    break;
                }
                b'{' => depth += 1,
                b'}' => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        end = at + 1;
                        break;
                    }
                }
                _ => {}
            }
            end = at + 1;
        }
        for byte in &mut bytes[start..end] {
            if *byte != b'\n' {
                *byte = b' ';
            }
        }
        from = end;
    }
    String::from_utf8(bytes).unwrap_or_else(|_| code.to_owned())
}

/// The first part of a parameter type that is not on the allowlist, if any.
fn disallowed_param_type(ty: &str) -> Option<String> {
    if let Some(bracket) = ty
        .chars()
        .find(|c| matches!(c, '[' | ']' | '*' | '(' | ')'))
    {
        return Some(bracket.to_string());
    }
    let mut word = String::new();
    let mut words = Vec::new();
    for c in ty.chars().chain(std::iter::once(' ')) {
        if c.is_alphanumeric() || c == '_' || c == ':' || c == '\'' {
            word.push(c);
        } else if !word.is_empty() {
            words.push(std::mem::take(&mut word));
        }
    }
    words
        .into_iter()
        .filter(|word| !word.starts_with('\''))
        .map(|word| word.rsplit("::").next().unwrap_or("").to_owned())
        .find(|last| !OBS_PARAM_TYPES.contains(&last.as_str()))
}

/// The signature rule for `obs.rs` (SM9), failing closed: every `fn` item in the file, of any visibility, takes
/// only the types on `OBS_PARAM_TYPES` and has no generic parameters. A function that takes free text could be
/// handed content by a caller; the typed parameters make that impossible. Items under `#[cfg(test)]` are
/// skipped. The parameter list is read with its brackets balanced, so a `)` inside a type does not end it.
/// `code` has its comments and string literals blanked out.
fn obs_signature_problems(label: &str, code: &str) -> Vec<(usize, usize, String)> {
    let Ok(function) = Regex::new(r"\bfn\s+(\w+)\s*") else {
        return Vec::new();
    };
    let code = without_test_items(code);
    let lines: Vec<&str> = code.lines().collect();
    let mut problems = Vec::new();
    for found in function.captures_iter(&code) {
        let (Some(whole), Some(name)) = (found.get(0), found.get(1)) else {
            continue;
        };
        let rest = &code[whole.end()..];
        let reason = if rest.starts_with('<') {
            Some("generic parameters".to_owned())
        } else if rest.starts_with('(') {
            let mut depth = 0usize;
            let mut params = Vec::new();
            let mut start = 1;
            for (at, c) in rest.char_indices() {
                match c {
                    '(' | '[' | '{' | '<' => depth += 1,
                    ')' | ']' | '}' | '>' => {
                        depth = depth.saturating_sub(1);
                        if depth == 0 {
                            params.push(&rest[start..at]);
                            break;
                        }
                    }
                    ',' if depth == 1 => {
                        params.push(&rest[start..at]);
                        start = at + 1;
                    }
                    _ => {}
                }
            }
            params.iter().find_map(|param| {
                let ty = param.split_once(':').map_or(*param, |(_, ty)| ty);
                disallowed_param_type(ty).map(|bad| format!("the type `{bad}`"))
            })
        } else {
            None
        };
        let Some(reason) = reason else {
            continue;
        };
        let number = code[..whole.start()].matches('\n').count();
        let text = lines.get(number).map_or("", |l| l.trim());
        problems.push((
            number,
            usize::MAX,
            format!(
                "{label}:{}: `{}` takes {reason} in {OBS_FILE} (SM9): {text}",
                number + 1,
                name.as_str(),
            ),
        ));
    }
    problems
}

/// Collects every `.rs` file under `dir`, sorted.
fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let entries = fs::read_dir(dir).map_err(|e| format!("cannot read {}: {e}", dir.display()))?;
    let mut paths: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|e| e.path())).collect();
    paths.sort();
    for path in paths {
        if path.is_dir() {
            rust_files(&path, out)?;
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            out.push(path);
        }
    }
    Ok(())
}

/// The D105 logging guard over `crates/llm-discovery-agent-core/src`.
///
/// # Errors
///
/// Returns a message when the directory cannot be read or holds no source (a guard that sees nothing must
/// not report success).
pub fn check_logging_guard(root: &Path) -> Result<Vec<String>, String> {
    let dir = root.join(LOGGING_SCOPE);
    let mut files = Vec::new();
    rust_files(&dir, &mut files)?;
    if files.is_empty() {
        return Err(format!(
            "the logging guard found no .rs file under {LOGGING_SCOPE}"
        ));
    }
    let mut problems = Vec::new();
    for path in files {
        let label = path
            .strip_prefix(root)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");
        let is_obs =
            path.parent() == Some(dir.as_path()) && path.file_name().is_some_and(|n| n == OBS_FILE);
        let source = fs::read_to_string(&path)
            .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        problems.extend(check_logging_source(&label, &source, is_obs)?);
    }
    Ok(problems)
}

/// Where the `fs_sandbox` module lives, relative to the workspace root.
const FS_SANDBOX_DIR: &str = "crates/llm-discovery-agent-core/src/fs_sandbox";
/// The policy-side files of `fs_sandbox` (PS-H2): pure rules that must never touch the file system, so that
/// no syscall can come before the deny check.
const POLICY_FILES: &[&str] = &[
    "shape.rs",
    "syntax.rs",
    "fold.rs",
    "deny.rs",
    "lexical.rs",
    "grant.rs",
    "message.rs",
    "permit.rs",
    "display.rs",
];
/// The files that may call `mint(`: `permit.rs` defines `Rest::mint`, and `lexical.rs` is the one caller.
const MINT_FILES: &[&str] = &["lexical.rs", "permit.rs"];

/// Checks one `fs_sandbox` source file. `policy` selects the no-I/O rules for the policy-side files;
/// `may_mint` lets the file call `Rest::mint(`. Comments and string literals are ignored, so rustdoc prose
/// is not flagged. Returns one problem per offending line and rule.
///
/// # Errors
///
/// Returns a message when the checker's own patterns cannot be built.
pub fn check_policy_io_source(
    label: &str,
    source: &str,
    policy: bool,
    may_mint: bool,
) -> Result<Vec<String>, String> {
    let build = |pattern: &str, what: &'static str| -> Result<Rule, String> {
        Ok(Rule {
            pattern: Regex::new(pattern).map_err(|e| e.to_string())?,
            what,
        })
    };
    let mut rules = Vec::new();
    if policy {
        rules.push(build(r"\bstd\s*::\s*fs\b", "`std::fs`")?);
        rules.push(build(r"\bstd\s*::\s*\{[^}]*\bfs\b", "`std::{fs}`")?);
        rules.push(build(r"\bfs\s*::", "`fs::`")?);
        rules.push(build(r"\brustix\b", "`rustix`")?);
        rules.push(build(
            r"\.\s*symlink_metadata\s*\(",
            "`.symlink_metadata(`",
        )?);
        rules.push(build(r"\bcanonicalize\s*\(", "`canonicalize(`")?);
        // `Path` and `PathBuf` methods that read the file system (N3).
        for (pattern, what) in [
            (r"\.\s*exists\s*\(", "`.exists(`"),
            (r"\.\s*try_exists\s*\(", "`.try_exists(`"),
            (r"\.\s*is_dir\s*\(", "`.is_dir(`"),
            (r"\.\s*is_file\s*\(", "`.is_file(`"),
            (r"\.\s*is_symlink\s*\(", "`.is_symlink(`"),
            (r"\.\s*metadata\s*\(", "`.metadata(`"),
            (r"\.\s*read_dir\s*\(", "`.read_dir(`"),
            (r"\.\s*read_link\s*\(", "`.read_link(`"),
            (r"\blibc\s*::", "`libc::`"),
        ] {
            rules.push(build(pattern, what)?);
        }
    }
    if !may_mint {
        // Any call named `mint`, so the wrapper in `lexical.rs`, a fn pointer or an alias cannot slip past (N2).
        rules.push(build(r"\bmint\s*\(", "`mint(`")?);
        rules.push(build(
            r"\bRest\s+as\b",
            "`Rest as` (an alias of the permit)",
        )?);
        // The function used as a value (`let m = Rest::mint;`), which has no `(`.
        rules.push(build(
            r"\bRest\s*::\s*mint\s*[;,)\]}]",
            "`Rest::mint` as a value",
        )?);
    }
    let code = strip_non_code(source);
    let lines: Vec<&str> = code.lines().collect();
    let mut found_at: Vec<(usize, usize, String)> = Vec::new();
    for (index, rule) in rules.iter().enumerate() {
        let mut reported = BTreeSet::new();
        for found in rule.pattern.find_iter(&code) {
            let number = code[..found.start()].matches('\n').count();
            if reported.insert(number) {
                let text = lines.get(number).map_or("", |l| l.trim());
                found_at.push((
                    number,
                    index,
                    format!(
                        "{label}:{}: {} is not allowed in this fs_sandbox file (PS-H2): {text}",
                        number + 1,
                        rule.what,
                    ),
                ));
            }
        }
    }
    found_at.sort();
    Ok(found_at.into_iter().map(|(_, _, p)| p).collect())
}

/// The `fs_sandbox` I/O scan (PS-H2): the policy-side files do no file-system I/O, and `Rest::mint(`
/// appears only in `lexical.rs`. The `tests` directory is not scanned.
///
/// # Errors
///
/// Returns a message when a policy file cannot be read (a scan that sees nothing must not report success).
pub fn check_policy_io(root: &Path) -> Result<Vec<String>, String> {
    let dir = root.join(FS_SANDBOX_DIR);
    let mut files = Vec::new();
    rust_files(&dir, &mut files)?;
    let mut problems = Vec::new();
    for name in POLICY_FILES {
        if !files.contains(&dir.join(name)) {
            problems.push(format!("{FS_SANDBOX_DIR}/{name} is missing"));
        }
    }
    for path in files {
        if path.starts_with(dir.join("tests")) {
            continue;
        }
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let at_top = path.parent() == Some(dir.as_path());
        let label = path
            .strip_prefix(root)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");
        let source = fs::read_to_string(&path)
            .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        let policy = at_top && POLICY_FILES.contains(&name);
        let may_mint = at_top && MINT_FILES.contains(&name);
        problems.extend(check_policy_io_source(&label, &source, policy, may_mint)?);
    }
    Ok(problems)
}

/// Runs `cargo tree` with `extra` arguments and parses its output.
fn cargo_tree(root: &Path, extra: &[&str]) -> Result<BTreeMap<String, BTreeSet<String>>, String> {
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let output = Command::new(cargo)
        .current_dir(root)
        .arg("tree")
        .args(extra)
        .args([
            // CI sets CARGO_TERM_COLOR=always; escape codes would end up in the parsed keys.
            "--color", "never", "--prefix", "none", "--locked",
        ])
        .output()
        .map_err(|e| format!("failed to run cargo tree: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "cargo tree failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    Ok(parse_tree(&String::from_utf8_lossy(&output.stdout)))
}

/// The features that DR11 turns on without `fs-tools`: every public one except it.
const REGEX_FREE_FEATURES: &str = "context,file-store,fs-sandbox,blocking,schemars";

/// DR11: checks agent-core's normal tree (proc-macros left out, because `regex` reaches the graph as a build-time
/// dependency of one) without and with `fs-tools`. Without it no crate may start with `regex`; with it `regex`
/// must be there. Checking the crate names is more robust than `cargo tree -i regex`, which fails when `regex`
/// is absent.
pub fn check_regex_graph(
    without: &BTreeMap<String, BTreeSet<String>>,
    with: &BTreeMap<String, BTreeSet<String>>,
) -> Vec<String> {
    let mut problems = Vec::new();
    for name in without.keys().filter(|n| n.starts_with("regex")) {
        problems.push(format!(
            "`{name}` is in {AGENT_CORE}'s normal tree without `fs-tools`; only `fs-tools` may bring a regex crate"
        ));
    }
    if !with.contains_key("regex") {
        problems.push(format!(
            "`regex` is missing from {AGENT_CORE}'s normal tree with `fs-tools`"
        ));
    }
    problems
}

/// Runs `cargo tree` over the workspace and checks the result.
///
/// # Errors
///
/// Returns a message when `cargo tree` cannot be run or prints nothing recognisable (a parser that
/// sees nothing must not report success).
pub fn run(root: &Path) -> Result<Vec<String>, String> {
    let workspace = cargo_tree(
        root,
        &[
            "--workspace",
            "--all-features",
            "--target",
            "all",
            "--edges",
            "all",
        ],
    )?;
    if !workspace.contains_key("llm-discovery") {
        return Err("cargo tree output does not list the llm-discovery crate".to_owned());
    }
    let mut problems = check_graph(&workspace);

    // D37: the normal trees of the two published libraries.
    let normal = ["--all-features", "--target", "all", "--edges", "normal"];
    let core = cargo_tree(root, &[&["-p", "llm-discovery"], &normal[..]].concat())?;
    if !core.contains_key("llm-discovery") {
        return Err("the core's cargo tree does not list the llm-discovery crate".to_owned());
    }
    problems.extend(check_core_tree(&core));
    let client = cargo_tree(
        root,
        &[&["-p", "llm-discovery-client"], &normal[..]].concat(),
    )?;
    if !client.contains_key("llm-discovery-client") {
        return Err(
            "the client's cargo tree does not list the llm-discovery-client crate".to_owned(),
        );
    }
    problems.extend(check_client_tree(&client));

    let metadata = check_floors::workspace_metadata(root)?;
    problems.extend(check_series(&check_floors::edges(&metadata)?));
    problems.extend(check_agent_tree(&direct_normal_dependencies(
        &metadata, AGENT_CORE,
    )?));
    problems.extend(check_facade_pin(&metadata));
    problems.extend(check_facade_tree(&metadata));
    problems.extend(check_optional(&metadata));
    let regex_tree = |features: &str| {
        cargo_tree(
            root,
            &[
                "-p",
                AGENT_CORE,
                "--edges",
                "normal,no-proc-macro",
                "--no-default-features",
                "--features",
                features,
            ],
        )
    };
    let without = regex_tree(REGEX_FREE_FEATURES)?;
    if !without.contains_key(AGENT_CORE) {
        return Err(format!("the cargo tree of {AGENT_CORE} does not list it"));
    }
    let with = regex_tree(&format!("{REGEX_FREE_FEATURES},fs-tools"))?;
    problems.extend(check_regex_graph(&without, &with));
    let locals = marker_locals(&metadata);
    for manifest in AGENT_MANIFESTS {
        let path = root.join(manifest);
        let text = fs::read_to_string(&path)
            .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        problems.extend(check_floor_markers(manifest, &text, &locals)?);
    }
    problems.extend(check_logging_guard(root)?);
    problems.extend(check_policy_io(root)?);
    Ok(problems)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    const GOOD: &str = "llm-discovery v0.1.0 (/x)\nhyper v1.13.0\nhyper v1.13.0 (*)\nrustls v0.23.48\nurl v2.5.9\n";

    #[test]
    fn clean_graph_passes() {
        assert!(check_graph(&parse_tree(GOOD)).is_empty());
    }

    #[test]
    fn aws_lc_rs_is_flagged() {
        let text = format!("{GOOD}aws-lc-rs v1.9.0\naws-lc-sys v0.20.0\n");
        let problems = check_graph(&parse_tree(&text));
        assert_eq!(problems.len(), 2);
        assert!(problems[0].contains("aws-lc-rs"));
    }

    #[test]
    fn openssl_is_flagged() {
        let problems = check_graph(&parse_tree(&format!("{GOOD}openssl v0.10.0\n")));
        assert_eq!(problems.len(), 1);
    }

    #[test]
    fn duplicate_or_missing_hyper_and_rustls_are_flagged() {
        let dup = format!("{GOOD}hyper v1.12.0\nrustls v0.23.40\n");
        let problems = check_graph(&parse_tree(&dup));
        assert_eq!(problems.len(), 2, "{problems:?}");
        let none = check_graph(&parse_tree("url v2.5.9\n"));
        assert_eq!(none.len(), 2);
    }

    #[test]
    fn other_major_versions_do_not_count() {
        let text = format!("{GOOD}hyper v0.14.30\nrustls v0.21.0\n");
        assert!(check_graph(&parse_tree(&text)).is_empty());
    }

    #[test]
    fn fips_sys_is_flagged() {
        let problems = check_graph(&parse_tree(&format!("{GOOD}aws-lc-fips-sys v0.13.0\n")));
        assert_eq!(problems.len(), 1);
    }

    #[test]
    fn same_version_from_two_sources_counts_twice() {
        let text = format!("{GOOD}hyper v1.13.0 (https://example.invalid/hyper?rev=abc)\n");
        let problems = check_graph(&parse_tree(&text));
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(problems[0].contains("hyper"));
    }

    #[test]
    fn markers_are_not_sources() {
        let text = "hyper v1.13.0 (*)\nhyper v1.13.0\nrustls v0.23.48 (proc-macro)\n";
        let crates = parse_tree(text);
        assert_eq!(crates["hyper"].len(), 1);
        assert_eq!(crates["rustls"].len(), 1);
    }

    #[test]
    fn colored_markers_are_not_sources() {
        let text = "hyper v1.13.0\nhyper v1.13.0 \u{1b}[33m\u{1b}[2m(*)\u{1b}[39m\u{1b}[22m\n";
        assert_eq!(parse_tree(text)["hyper"].len(), 1);
    }

    #[test]
    fn non_crate_lines_are_ignored() {
        assert!(parse_tree("\n[dev-dependencies]\nfoo\n").is_empty());
    }

    fn tree(names: &[&str]) -> BTreeMap<String, BTreeSet<String>> {
        let text: String = names.iter().map(|n| format!("{n} v1.0.0\n")).collect();
        parse_tree(&text)
    }

    #[test]
    fn a_planted_rig_or_schemars_in_the_core_tree_fails() {
        assert!(check_core_tree(&tree(&["llm-discovery", "url", "serde"])).is_empty());
        for planted in ["rig-core", "rig-http", "rig-derive", "schemars"] {
            let problems = check_core_tree(&tree(&["llm-discovery", planted]));
            assert_eq!(problems.len(), 1, "{planted}");
            assert!(problems[0].contains(planted));
        }
        // A crate that merely contains the letters is fine.
        assert!(check_core_tree(&tree(&["trigger", "rigid"])).is_empty());
    }

    #[test]
    fn a_planted_rig_reqwest_or_derive_in_the_client_tree_fails() {
        // rig-core and rig-http are the client's backend and are allowed.
        assert!(
            check_client_tree(&tree(&["llm-discovery-client", "rig-core", "rig-http"])).is_empty()
        );
        for planted in ["rig-reqwest", "rig-derive"] {
            let problems = check_client_tree(&tree(&["llm-discovery-client", "rig-core", planted]));
            assert_eq!(problems.len(), 1, "{planted}");
            assert!(problems[0].contains(planted));
        }
    }

    fn dep(name: &str, req: &str, kind: Value, optional: bool) -> Value {
        json!({"name": name, "req": req, "kind": kind, "optional": optional, "path": "/w",
               "features": [], "uses_default_features": false})
    }

    /// A `cargo metadata` document with the four packages the agent checks read, in their good state.
    fn good_metadata() -> Value {
        json!({
            "workspace_members": ["core", "client", "agent-core", "facade"],
            "packages": [
                {"id": "core", "name": "llm-discovery", "version": "0.1.2", "publish": null,
                 "dependencies": [], "features": {}},
                {"id": "client", "name": "llm-discovery-client", "version": "0.1.0", "publish": null,
                 "dependencies": [dep("llm-discovery", "^0.1.2", Value::Null, false)],
                 "features": {}},
                {"id": "agent-core", "name": "llm-discovery-agent-core", "version": "0.1.0",
                 "publish": null,
                 "dependencies": [
                    dep("llm-discovery", "^0.1.2", Value::Null, false),
                    dep("llm-discovery-client", "^0.1.0", Value::Null, false),
                    dep("tokio", "^1.54", Value::Null, false),
                    dep("crc32fast", "^1.5", Value::Null, true),
                    dep("unicode-normalization", "^0.1.24", Value::Null, true),
                    dep("regex", "^1.13.2", Value::Null, true),
                    dep("regex-syntax", "^0.8.12", Value::Null, true),
                    dep("rustix", "^1", Value::Null, true),
                    dep("insta", "^1", json!("dev"), false)
                 ],
                 "features": {
                    "default": ["context", "file-store"],
                    "context": [],
                    "file-store": ["dep:crc32fast", "dep:rustix"],
                    "fs-sandbox": ["dep:rustix", "dep:unicode-normalization"],
                    "fs-tools": ["fs-sandbox", "dep:regex", "dep:regex-syntax"],
                    "blocking": ["tokio/rt-multi-thread"]
                 }},
                {"id": "facade", "name": "llm-discovery-agent", "version": "0.1.0", "publish": null,
                 "dependencies": [
                    dep("llm-discovery-agent-core", "=0.1.0", Value::Null, false),
                    dep("tokio", "^1.54", json!("dev"), false)
                 ],
                 "features": {
                    "default": ["context", "file-store"],
                    "context": ["llm-discovery-agent-core/context"],
                    "file-store": ["llm-discovery-agent-core/file-store"],
                    "fs-sandbox": ["llm-discovery-agent-core/fs-sandbox"],
                    "fs-tools": ["llm-discovery-agent-core/fs-tools"],
                    "blocking": ["llm-discovery-agent-core/blocking"]
                 }}
            ]
        })
    }

    /// The good document after `change` edited the package named `name`.
    fn changed(name: &str, change: impl FnOnce(&mut Value)) -> Value {
        let mut metadata = good_metadata();
        let packages = metadata["packages"].as_array_mut().expect("packages");
        let package = packages
            .iter_mut()
            .find(|p| p["name"] == name)
            .expect("a package");
        change(package);
        metadata
    }

    fn edges_of(metadata: &Value) -> Vec<check_floors::Edge> {
        check_floors::edges(metadata).expect("edges")
    }

    #[test]
    fn the_good_metadata_passes_every_agent_check() {
        let metadata = good_metadata();
        assert!(check_series(&edges_of(&metadata)).is_empty());
        let direct = direct_normal_dependencies(&metadata, AGENT_CORE).expect("direct");
        assert_eq!(
            direct,
            [
                ("llm-discovery".to_owned(), false),
                ("llm-discovery-client".to_owned(), false),
                ("tokio".to_owned(), false),
                ("crc32fast".to_owned(), true),
                ("unicode-normalization".to_owned(), true),
                ("regex".to_owned(), true),
                ("regex-syntax".to_owned(), true),
                ("rustix".to_owned(), true),
            ]
        );
        assert!(check_agent_tree(&direct).is_empty());
        assert!(check_facade_pin(&metadata).is_empty());
        assert!(check_optional(&metadata).is_empty());
    }

    #[test]
    fn each_series_edge_must_share_the_minor_of_what_it_requires() {
        // (the client's requirement on the core, the core's version)
        for (req, core) in [
            ("^0.1.1", "0.1.1"),
            ("0.1", "0.1.5"),
            ("^0.1.2", "0.1.2"),
            ("^2.1", "2.5.0"),
        ] {
            let metadata = changed("llm-discovery", |p| p["version"] = json!(core));
            let metadata = {
                let mut m = metadata;
                for package in m["packages"].as_array_mut().expect("packages") {
                    for dep in package["dependencies"].as_array_mut().expect("deps") {
                        if dep["name"] == "llm-discovery" {
                            dep["req"] = json!(req);
                        }
                    }
                }
                m
            };
            assert!(
                check_series(&edges_of(&metadata)).is_empty(),
                "{req} {core}"
            );
        }
        for (req, core) in [("^0.2", "0.1.1"), ("^0.1.1", "0.2.0"), ("^1.0", "2.0.0")] {
            let mut metadata = changed("llm-discovery", |p| p["version"] = json!(core));
            for package in metadata["packages"].as_array_mut().expect("packages") {
                for dep in package["dependencies"].as_array_mut().expect("deps") {
                    if dep["name"] == "llm-discovery" {
                        dep["req"] = json!(req);
                    }
                }
            }
            let problems = check_series(&edges_of(&metadata));
            // The client edge and the agent-core edge both name the core.
            assert_eq!(problems.len(), 2, "{req} {core}: {problems:?}");
            assert!(
                problems.iter().all(|p| p.contains("series")),
                "{problems:?}"
            );
        }
    }

    #[test]
    fn an_agent_core_edge_in_another_series_fails() {
        let metadata = changed(AGENT_CORE, |p| {
            p["dependencies"][1]["req"] = json!("^0.2.0");
        });
        let problems = check_series(&edges_of(&metadata));
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(problems[0].contains("llm-discovery-agent-core requires llm-discovery-client"));
    }

    #[test]
    fn a_missing_series_edge_is_a_problem() {
        assert_eq!(check_series(&[]).len(), SERIES_EDGES.len());
    }

    #[test]
    fn a_planted_direct_forbidden_dependency_fails() {
        for planted in [
            "rig-core",
            "rig-http",
            "rmcp",
            "jsonschema",
            "serde_yaml",
            "serde_yml",
            "yaml-rust",
            "yaml-rust2",
            "regex",
            "fancy-regex",
            "regex-lite",
        ] {
            let metadata = changed(AGENT_CORE, |p| {
                p["dependencies"].as_array_mut().expect("deps").push(dep(
                    planted,
                    "1",
                    Value::Null,
                    false,
                ));
            });
            let direct = direct_normal_dependencies(&metadata, AGENT_CORE).expect("direct");
            let problems = check_agent_tree(&direct);
            assert_eq!(problems.len(), 1, "{planted}: {problems:?}");
            assert!(problems[0].contains(planted), "{problems:?}");
        }
    }

    #[test]
    fn a_dev_dependency_or_a_transitive_regex_does_not_fail_the_agent_tree() {
        // A dev-dependency is not a normal one.
        let metadata = changed(AGENT_CORE, |p| {
            p["dependencies"].as_array_mut().expect("deps").push(dep(
                "regex",
                "1",
                json!("dev"),
                false,
            ));
        });
        let direct = direct_normal_dependencies(&metadata, AGENT_CORE).expect("direct");
        assert!(check_agent_tree(&direct).is_empty());
        // A regex crate that only a dependency pulls in is not in the direct list at all.
        let plain = |names: &[&str]| -> Vec<(String, bool)> {
            names.iter().map(|n| ((*n).to_owned(), false)).collect()
        };
        assert!(check_agent_tree(&plain(&["serde", "tracing"])).is_empty());
        // Crates that merely start with the same letters are fine.
        assert!(check_agent_tree(&plain(&["rigid", "regexp-like"])).is_empty());
    }

    #[test]
    fn direct_dependencies_of_an_unknown_package_is_an_error() {
        assert!(direct_normal_dependencies(&good_metadata(), "nope").is_err());
    }

    #[test]
    fn the_facade_pin_must_be_an_exact_match_of_agent_cores_version() {
        let with_req = |req: &str| changed(FACADE, |p| p["dependencies"][0]["req"] = json!(req));
        assert!(check_facade_pin(&with_req("=0.1.0")).is_empty());
        for bad in ["^0.1.0", "0.1.0", ">=0.1.0", "=0.1.1", "=0.2.0", "=0.1"] {
            let problems = check_facade_pin(&with_req(bad));
            assert_eq!(problems.len(), 1, "{bad}: {problems:?}");
            assert!(problems[0].contains("=0.1.0"), "{problems:?}");
        }
        // A pin that differs from agent-core's local version fails.
        let bumped = changed(AGENT_CORE, |p| p["version"] = json!("0.1.1"));
        assert_eq!(check_facade_pin(&bumped).len(), 1);
    }

    #[test]
    fn the_facade_dependency_names_no_features_and_turns_the_defaults_off() {
        // `features = ["__test-support"]` on the dependency entry fails
        let featured = changed(FACADE, |p| {
            p["dependencies"][0]["features"] = json!(["__test-support"]);
        });
        let found = check_facade_pin(&featured);
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(found[0].contains("must not name `features`"), "{found:?}");
        // dropping `default-features = false` fails
        let defaults = changed(FACADE, |p| {
            p["dependencies"][0]["uses_default_features"] = json!(true);
        });
        let found = check_facade_pin(&defaults);
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(found[0].contains("default-features = false"), "{found:?}");
        // a missing field is not a pass
        let unreadable = changed(FACADE, |p| {
            let entry = p["dependencies"][0].as_object_mut().expect("entry");
            entry.remove("features");
            entry.remove("uses_default_features");
        });
        assert_eq!(check_facade_pin(&unreadable).len(), 2);
    }

    #[test]
    fn the_facade_forwards_every_core_feature_one_to_one_and_has_no_test_support() {
        // A feature agent-core has and the facade lacks fails.
        let missing = changed(FACADE, |p| {
            p["features"].as_object_mut().expect("f").remove("blocking");
        });
        assert_one(
            &check_facade_pin(&missing),
            "must forward feature `blocking`",
        );
        // A feature that forwards something else fails.
        let wrong = changed(FACADE, |p| p["features"]["context"] = json!([]));
        assert_one(&check_facade_pin(&wrong), "must forward feature `context`");
        // A forward plus an extra entry fails.
        let extra = changed(FACADE, |p| {
            p["features"]["blocking"] = json!(["llm-discovery-agent-core/blocking", "dep:tokio"]);
        });
        assert_one(&check_facade_pin(&extra), "must forward feature `blocking`");
        // A different default set fails.
        let default = changed(FACADE, |p| p["features"]["default"] = json!(["context"]));
        assert_one(&check_facade_pin(&default), "default features must equal");
        // `__test-support` on the facade fails.
        let internal = changed(FACADE, |p| {
            p["features"]["__test-support"] = json!(["llm-discovery-agent-core/__test-support"]);
        });
        assert_one(
            &check_facade_pin(&internal),
            "must not have a `__test-support`",
        );
        // A facade feature agent-core lacks fails.
        let invented = changed(FACADE, |p| p["features"]["extra"] = json!([]));
        assert_one(&check_facade_pin(&invented), "has feature `extra`");
    }

    /// Exactly one problem, and it is the one `needle` names.
    fn assert_one(found: &[String], needle: &str) {
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(found[0].contains(needle), "{found:?} lacks `{needle}`");
    }

    #[test]
    fn the_facade_must_have_exactly_one_normal_dependency_and_it_is_agent_core() {
        let two = changed(FACADE, |p| {
            p["dependencies"].as_array_mut().expect("deps").push(dep(
                "serde",
                "1",
                Value::Null,
                false,
            ));
        });
        assert_eq!(check_facade_pin(&two).len(), 1);
        let other = changed(FACADE, |p| {
            p["dependencies"][0]["name"] = json!("llm-discovery")
        });
        assert_eq!(check_facade_pin(&other).len(), 1);
        let none = changed(FACADE, |p| p["dependencies"] = json!([]));
        assert_eq!(check_facade_pin(&none).len(), 1);
        assert_eq!(check_facade_pin(&json!({"packages": []})).len(), 1);
    }

    #[test]
    fn gated_dependencies_must_be_optional_and_only_their_features_enable_them() {
        // A non-optional rustix fails.
        let required = changed(AGENT_CORE, |p| {
            for d in p["dependencies"].as_array_mut().expect("deps") {
                if d["name"] == "rustix" {
                    d["optional"] = json!(false);
                }
            }
        });
        let problems = check_optional(&required);
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(problems[0].contains("rustix") && problems[0].contains("optional"));

        // Another feature that enables one of them, in each spelling.
        for entry in ["dep:rustix", "rustix", "rustix/fs", "dep:rustix/fs"] {
            let leaked = changed(AGENT_CORE, |p| p["features"]["blocking"] = json!([entry]));
            let problems = check_optional(&leaked);
            assert_eq!(problems.len(), 1, "{entry}: {problems:?}");
            assert!(problems[0].contains("blocking"), "{problems:?}");
        }
        let default_leak = changed(AGENT_CORE, |p| {
            p["features"]["default"] = json!(["context", "dep:crc32fast"]);
        });
        assert_eq!(check_optional(&default_leak).len(), 1);

        // file-store must enable both, with `dep:`.
        let missing = changed(AGENT_CORE, |p| {
            p["features"]["file-store"] = json!(["dep:rustix"])
        });
        let problems = check_optional(&missing);
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(problems[0].contains("crc32fast"));

        // An implicit feature (a dependency enabled without `dep:`) is a leak too.
        let implicit = changed(AGENT_CORE, |p| p["features"]["rustix"] = json!([]));
        assert!(!check_optional(&implicit).is_empty());

        // A missing dependency is reported.
        let gone = changed(AGENT_CORE, |p| {
            p["dependencies"]
                .as_array_mut()
                .expect("deps")
                .retain(|d| d["name"] != "crc32fast");
        });
        assert!(
            check_optional(&gone)
                .iter()
                .any(|p| p.contains("no `crc32fast`"))
        );
    }

    #[test]
    fn fs_sandbox_may_enable_rustix_but_not_crc32fast() {
        // The good metadata has `fs-sandbox` enabling `rustix` and `unicode-normalization`.
        assert!(check_optional(&good_metadata()).is_empty());
        let leaked = changed(AGENT_CORE, |p| {
            p["features"]["fs-sandbox"] =
                json!(["dep:rustix", "dep:unicode-normalization", "dep:crc32fast"]);
        });
        let problems = check_optional(&leaked);
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(problems[0].contains("fs-sandbox") && problems[0].contains("crc32fast"));
    }

    #[test]
    fn fs_sandbox_must_enable_rustix_and_unicode_normalization_and_must_exist() {
        let no_rustix = changed(AGENT_CORE, |p| {
            p["features"]["fs-sandbox"] = json!(["dep:unicode-normalization"]);
        });
        let problems = check_optional(&no_rustix);
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(problems[0].contains("fs-sandbox") && problems[0].contains("dep:rustix"));

        let no_normalization = changed(AGENT_CORE, |p| {
            p["features"]["fs-sandbox"] = json!(["dep:rustix"]);
        });
        let problems = check_optional(&no_normalization);
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(problems[0].contains("dep:unicode-normalization"));

        let gone = changed(AGENT_CORE, |p| {
            p["features"]
                .as_object_mut()
                .expect("features")
                .remove("fs-sandbox");
        });
        let problems = check_optional(&gone);
        assert!(
            problems
                .iter()
                .any(|p| p.contains("no `fs-sandbox` feature")),
            "{problems:?}"
        );
    }

    #[test]
    fn blocking_must_not_enable_rustix_or_unicode_normalization() {
        for entry in [
            "dep:rustix",
            "rustix/fs",
            "dep:unicode-normalization",
            "unicode-normalization",
        ] {
            let leaked = changed(AGENT_CORE, |p| p["features"]["blocking"] = json!([entry]));
            let problems = check_optional(&leaked);
            assert_eq!(problems.len(), 1, "{entry}: {problems:?}");
            assert!(problems[0].contains("blocking"), "{problems:?}");
        }
    }

    #[test]
    fn unicode_normalization_must_be_optional() {
        let required = changed(AGENT_CORE, |p| {
            for d in p["dependencies"].as_array_mut().expect("deps") {
                if d["name"] == "unicode-normalization" {
                    d["optional"] = json!(false);
                }
            }
        });
        let problems = check_optional(&required);
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(problems[0].contains("unicode-normalization") && problems[0].contains("optional"));
    }

    fn io_scan(source: &str) -> Vec<String> {
        check_policy_io_source("deny.rs", source, true, false).expect("rules")
    }

    #[test]
    fn each_file_system_form_in_a_policy_file_fails() {
        for planted in [
            "use std::fs;",
            "use std::{fs, io};",
            "fn f() { let _ = std::fs::read(\"x\"); }",
            "fn f() { let _ = fs::metadata(\"x\"); }",
            "use rustix::fs::stat;",
            "fn f(p: &Path) { let _ = p.symlink_metadata(); }",
            "fn f(p: &Path) { let _ = p . symlink_metadata (); }",
            "fn f(p: &Path) { let _ = fs2::canonicalize (p); }",
        ] {
            let problems = io_scan(planted);
            assert!(!problems.is_empty(), "not caught: {planted}");
            assert!(problems[0].starts_with("deny.rs:1:"), "{problems:?}");
        }
    }

    #[test]
    fn file_system_text_in_comments_and_literals_or_other_words_passes() {
        for fine in [
            "// std::fs::read and canonicalize(x) and rustix\nfn f() {}",
            "/// uses `fs::read` and `.symlink_metadata(`\nfn f() {}",
            "fn f() -> &'static str { \"std::fs rustix canonicalize(\" }",
            "fn f() { let x = Probe::lstat_kind(); let _ = x; }",
            "fn f() { let ifs = 1; let _ = ifs; }",
            "fn f() { let _ = canonical_dir(); let _ = rustixes(); }",
        ] {
            assert!(io_scan(fine).is_empty(), "flagged: {fine}");
        }
    }

    #[test]
    fn rest_mint_is_allowed_only_in_lexical() {
        let call = "fn f() { let _ = Rest::mint(&[], vec![], op); }";
        let denied = check_policy_io_source("deny.rs", call, true, false).expect("rules");
        assert_eq!(denied.len(), 1, "{denied:?}");
        assert!(denied[0].contains("`mint(`"), "{denied:?}");
        let spaced = "fn f() { let _ = Rest :: mint (&[], vec![], op); }";
        assert_eq!(
            check_policy_io_source("unix.rs", spaced, false, false)
                .expect("rules")
                .len(),
            1
        );
        assert!(
            check_policy_io_source("lexical.rs", call, true, true)
                .expect("rules")
                .is_empty()
        );
        let in_comment = "// Rest::mint(x)\nfn f() {}";
        assert!(
            check_policy_io_source("deny.rs", in_comment, true, false)
                .expect("rules")
                .is_empty()
        );
    }

    #[test]
    fn a_wrapper_an_alias_and_a_fn_pointer_do_not_get_past_the_mint_rule() {
        for planted in [
            "fn f() { let _ = lexical::mint(&[], vec![], op, set, input); }",
            "fn f() { let _ = mint (&[], vec![], op, set, input); }",
            "use super::permit::Rest as R;",
            "fn f() { let m = Rest::mint; let _ = m; }",
            "fn f() { let t = (Rest::mint, 1); let _ = t; }",
        ] {
            let problems = check_policy_io_source("unix.rs", planted, false, false).expect("rules");
            assert!(!problems.is_empty(), "not caught: {planted}");
        }
        // The two files that own it are still allowed.
        let own = "fn mint() {}\nfn f() { let _ = mint(1); let _ = Rest::mint(1); }";
        assert!(
            check_policy_io_source("permit.rs", own, true, true)
                .expect("rules")
                .is_empty()
        );
        // A word that only contains `mint` is fine.
        assert!(
            check_policy_io_source("unix.rs", "fn f() { let _ = admint(1); }", false, false)
                .expect("rules")
                .is_empty()
        );
    }

    #[test]
    fn path_io_methods_and_libc_in_a_policy_file_fail() {
        for planted in [
            "fn f(p: &Path) { let _ = p.exists(); }",
            "fn f(p: &Path) { let _ = p.try_exists(); }",
            "fn f(p: &Path) { let _ = p.is_dir(); }",
            "fn f(p: &Path) { let _ = p.is_file(); }",
            "fn f(p: &Path) { let _ = p.is_symlink(); }",
            "fn f(p: &Path) { let _ = p.metadata(); }",
            "fn f(p: &Path) { let _ = p.read_dir(); }",
            "fn f(p: &Path) { let _ = p.read_link(); }",
            "fn f(p: &Path) { let _ = p . exists (); }",
            "fn f() { let _ = libc::getpid(); }",
        ] {
            let problems = io_scan(planted);
            assert!(!problems.is_empty(), "not caught: {planted}");
        }
        // The same calls are fine in a file that does I/O.
        assert!(
            check_policy_io_source(
                "unix.rs",
                "fn f(p: &Path) { let _ = p.exists(); }",
                false,
                false
            )
            .expect("rules")
            .is_empty()
        );
        // And a method of another name is not flagged.
        assert!(
            io_scan("fn f(x: &Set) { let _ = x.exists_in(1); let _ = x.is_dir_rule(); }")
                .is_empty()
        );
    }

    #[test]
    fn non_policy_files_may_do_io() {
        let source = "use std::fs;\nfn f() { let _ = fs::read(\"x\"); let _ = canonicalize(p); }";
        assert!(
            check_policy_io_source("unix.rs", source, false, false)
                .expect("rules")
                .is_empty()
        );
    }

    #[test]
    fn the_policy_io_scan_reports_one_problem_per_line_and_rule() {
        let source = "fn f() {\n    let _ = fs::read(\"a\");\n    let _ = fs::read(\"b\"); let _ = fs::read(\"c\");\n}";
        let problems = io_scan(source);
        assert_eq!(problems.len(), 2, "{problems:?}");
        assert!(problems[0].starts_with("deny.rs:2:") && problems[1].starts_with("deny.rs:3:"));
    }

    fn locals(core: &str, client: &str) -> BTreeMap<String, Version> {
        BTreeMap::from([
            (
                "llm-discovery".to_owned(),
                Version::parse(core).expect("version"),
            ),
            (
                "llm-discovery-client".to_owned(),
                Version::parse(client).expect("version"),
            ),
            (FACADE.to_owned(), Version::parse("0.1.0").expect("version")),
        ])
    }

    fn core_line(version: &str, marker: &str) -> String {
        format!(
            "llm-discovery = {{ path = \"../llm-discovery\", version = \"{version}\", default-features = false }}{marker}\n"
        )
    }

    fn markers(manifest: &str, core: &str, client: &str) -> Vec<String> {
        check_floor_markers("Cargo.toml", manifest, &locals(core, client)).expect("rules")
    }

    fn tui_line(version: &str, marker: &str) -> String {
        format!(
            "llm-discovery-agent = {{ path = \"../llm-discovery-agent\", version = \"{version}\", default-features = false, features = [\"context\"], optional = true }}{marker}\n"
        )
    }

    fn agent_locals(agent: &str) -> BTreeMap<String, Version> {
        BTreeMap::from([(FACADE.to_owned(), Version::parse(agent).expect("version"))])
    }

    #[test]
    fn the_tui_marker_on_the_agent_dependency_is_checked() {
        let ok = tui_line("0.1.0", " # floor: 0.1.0 (D130)");
        let problems =
            check_floor_markers("tui/Cargo.toml", &ok, &agent_locals("0.1.0")).expect("rules");
        assert!(problems.is_empty(), "{problems:?}");
        // a marker below the requirement, before the agent reaches the marker
        let too_high = tui_line("0.1.2", " # floor: 0.1.1 (D130)");
        let problems = check_floor_markers("tui/Cargo.toml", &too_high, &agent_locals("0.1.0"))
            .expect("rules");
        assert!(
            problems.iter().any(|p| p.contains("below the requirement")),
            "{problems:?}"
        );
        // the agent reached the marker but the requirement was not raised to it
        let stale = tui_line("0.1.0", " # floor: 0.1.1 (D130)");
        let problems =
            check_floor_markers("tui/Cargo.toml", &stale, &agent_locals("0.1.1")).expect("rules");
        assert!(
            problems.iter().any(|p| p.contains("was not raised")),
            "{problems:?}"
        );
        // a misspelt marker on the agent line is an error, not silently skipped
        let typo = tui_line("0.1.0", " # Floor: 0.1.0 (D130)");
        let problems =
            check_floor_markers("tui/Cargo.toml", &typo, &agent_locals("0.1.0")).expect("rules");
        assert_eq!(problems.len(), 1, "{problems:?}");
    }

    #[test]
    fn the_tui_manifest_is_among_the_checked_manifests() {
        assert!(AGENT_MANIFESTS.contains(&"crates/llm-discovery-tui/Cargo.toml"));
    }

    #[test]
    fn a_floor_marker_below_its_requirement_fails() {
        let manifest = core_line("0.1.4", " # floor: 0.1.3 (C-1, step 2.2)");
        let problems = markers(&manifest, "0.1.2", "0.1.0");
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(
            problems[0].contains("below the requirement"),
            "{problems:?}"
        );
    }

    #[test]
    fn a_local_version_at_or_above_the_marker_needs_the_requirement_raised() {
        let manifest = core_line("0.1.2", " # floor: 0.1.3 (C-1, step 2.2)");
        // The core was bumped to 0.1.3 and the requirement still says 0.1.2.
        let problems = markers(&manifest, "0.1.3", "0.1.0");
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(problems[0].contains("not raised to 0.1.3"), "{problems:?}");
        // Above the marker too.
        assert_eq!(markers(&manifest, "0.1.9", "0.1.0").len(), 1);
        // Raised: passes.
        let raised = core_line("0.1.3", " # floor: 0.1.3 (C-1, step 2.2)");
        assert!(markers(&raised, "0.1.3", "0.1.0").is_empty());
    }

    #[test]
    fn a_requirement_above_the_marker_passes_once_the_marked_version_is_reached() {
        // A later release: release-plz raised the requirement to the new local version, past the marker.
        let later = core_line("0.1.4", " # floor: 0.1.3 (C-1, step 2.2)");
        assert!(markers(&later, "0.1.4", "0.1.0").is_empty());
        assert!(markers(&later, "0.1.3", "0.1.0").is_empty());
        let client = "llm-discovery-client = { path = \"../llm-discovery-client\", version = \"0.1.2\" } # floor: 0.1.1 (A-1)\n";
        assert!(markers(client, "0.1.2", "0.1.2").is_empty());
        assert!(markers(client, "0.1.2", "0.1.1").is_empty());
        // Below the marker still fails, whatever the local version above it.
        let below = core_line("0.1.2", " # floor: 0.1.3 (C-1, step 2.2)");
        for local in ["0.1.3", "0.1.4", "0.1.9"] {
            let problems = markers(&below, local, "0.1.0");
            assert_eq!(problems.len(), 1, "{local}: {problems:?}");
            assert!(problems[0].contains("not raised to 0.1.3"), "{problems:?}");
        }
        // Before the marked version is reached, a requirement above the marker is still too high.
        let too_high = core_line("0.1.4", " # floor: 0.1.3 (C-1, step 2.2)");
        let problems = markers(&too_high, "0.1.2", "0.1.0");
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(
            problems[0].contains("below the requirement"),
            "{problems:?}"
        );
    }

    #[test]
    fn a_marker_above_the_local_version_with_the_requirement_at_local_passes() {
        let manifest = core_line("0.1.2", " # floor: 0.1.3 (C-1, step 2.2)");
        assert!(markers(&manifest, "0.1.2", "0.1.0").is_empty());
    }

    #[test]
    fn only_the_numbers_of_a_marker_count_not_its_text() {
        for text in [
            "(C-1, step 2.2)",
            "(anything at all)",
            "(0.9.9 is not read)",
            "",
        ] {
            let manifest = core_line("0.1.2", &format!(" # floor: 0.1.3 {text}"));
            assert!(markers(&manifest, "0.1.2", "0.1.0").is_empty(), "{text}");
        }
    }

    #[test]
    fn lines_without_a_marker_and_other_dependencies_are_skipped() {
        let manifest = format!(
            "{}{}{}",
            core_line("0.1.2", ""),
            "llm-discovery-agent-core = { path = \"../llm-discovery-agent-core\", version = \"=0.1.0\", default-features = false }\n",
            "tokio = { version = \"1.54\" } # floor: 9.9.9\n",
        );
        assert!(markers(&manifest, "0.1.2", "0.1.0").is_empty());
    }

    #[test]
    fn the_client_line_and_dev_lines_are_checked_too() {
        let manifest = "llm-discovery-client = { path = \"../llm-discovery-client\", version = \"0.1.1\", features = [\"__test-support\"] } # floor: 0.1.1 (A-1)\n";
        assert!(markers(manifest, "0.1.2", "0.1.0").is_empty());
        // The client reached the floor and the line says so: fine. It reached it and the line lags:
        let lagging = "llm-discovery-client = { path = \"../llm-discovery-client\", version = \"0.1.0\" } # floor: 0.1.1 (A-1)\n";
        assert_eq!(markers(lagging, "0.1.2", "0.1.1").len(), 1);
        assert!(markers(lagging, "0.1.2", "0.1.0").is_empty());
    }

    #[test]
    fn an_unreadable_marker_or_a_missing_version_is_reported() {
        let unreadable = core_line("0.1.2", " # floor: soon (x)");
        assert_eq!(markers(&unreadable, "0.1.2", "0.1.0").len(), 1);
        let no_version = "llm-discovery = { path = \"../llm-discovery\" } # floor: 0.1.3 (x)\n";
        let problems = markers(no_version, "0.1.2", "0.1.0");
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(problems[0].contains("no `version`"));
    }

    #[test]
    fn a_floor_line_that_matches_no_marker_form_is_reported() {
        let forms = [
            // A typo in the keyword.
            "llm-discovery = { path = \"../llm-discovery\", version = \"0.1.2\" } # Floor: 0.1.2 (x)\n",
            "llm-discovery = { path = \"../llm-discovery\", version = \"0.1.2\" } # note floor: 0.1.2\n",
            // The workspace form and a bare version.
            "llm-discovery.workspace = true # floor: 0.1.2 (x)\n",
            "llm-discovery-client = \"0.1.0\" # floor: 0.1.0 (x)\n",
            // A table, and a marker on a continuation line.
            "[dependencies.llm-discovery]\nversion = \"0.1.2\" # floor: 0.1.2\n",
            "llm-discovery = { path = \"../llm-discovery\",\n    version = \"0.1.2\" } # floor: 0.1.2 (x)\n",
        ];
        for manifest in forms {
            let problems = markers(manifest, "0.1.2", "0.1.0");
            assert!(
                problems.iter().any(|p| p.contains("not in the form")),
                "not reported: {manifest}: {problems:?}"
            );
        }
        // The line number and text are in the message.
        let problems = markers(
            &format!(
                "{}llm-discovery.workspace = true # floor: 0.1.2\n",
                core_line("0.1.2", "")
            ),
            "0.1.2",
            "0.1.0",
        );
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(problems[0].contains("Cargo.toml:2:"), "{problems:?}");
        // A marker on a line of its own, above its dependency, is misplaced (L7), in any case and spacing.
        for detached in [
            "# floor: 0.1.2",
            "#floor: 0.1.2 (x)",
            "  # Floor: 0.1.2",
            "## floor: 0.1.2",
        ] {
            let manifest = format!("{detached}\n{}", core_line("0.1.2", ""));
            let problems = markers(&manifest, "0.1.2", "0.1.0");
            assert_eq!(problems.len(), 1, "{detached}: {problems:?}");
            assert!(problems[0].contains("Cargo.toml:1:"), "{problems:?}");
        }
        // Prose that mentions the marker elsewhere in the comment is still prose.
        let prose = "# a `# floor: X (addition, step)` marker goes at the end of the line\n";
        assert!(markers(prose, "0.1.2", "0.1.0").is_empty());
        // Another crate's marker, and a plain comment about nothing, are not ours to check.
        let fine = "tokio = { version = \"1.54\" } # floor: 9.9.9\nserde.workspace = true # floor: 1.0.0\n# a comment\n";
        assert!(markers(fine, "0.1.2", "0.1.0").is_empty());
    }

    #[test]
    fn a_wildcard_floor_is_unreadable() {
        for marker in ["x", "*", "0.x", "0.1.*", "0.1.x"] {
            let manifest = core_line("0.1.2", &format!(" # floor: {marker} (a)"));
            let problems = markers(&manifest, "0.1.2", "0.1.0");
            assert_eq!(problems.len(), 1, "{marker}: {problems:?}");
            assert!(problems[0].contains("cannot read"), "{problems:?}");
        }
        // Short numeric forms still read.
        let manifest = core_line("0.1.0", " # floor: 0.1 (a)");
        assert!(markers(&manifest, "0.1.0", "0.1.0").is_empty());
    }

    #[test]
    fn a_missing_local_version_is_an_error_not_a_skip() {
        let manifest = core_line("0.1.2", " # floor: 0.1.3 (C-1)");
        let problems =
            check_floor_markers("Cargo.toml", &manifest, &BTreeMap::new()).expect("rules");
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(
            problems[0].contains("no local version of llm-discovery"),
            "{problems:?}"
        );
        // Only the missing dependency is reported.
        let only_client = BTreeMap::from([(
            "llm-discovery-client".to_owned(),
            Version::parse("0.1.0").expect("version"),
        )]);
        assert_eq!(
            check_floor_markers("Cargo.toml", &manifest, &only_client)
                .expect("rules")
                .len(),
            1
        );
    }

    #[test]
    fn the_real_agent_manifests_pass_the_marker_check() {
        // The tree's own versions, as `check-deps` reads them: fixed ones go stale at the next
        // release PR, which raises the requirements past them.
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let locals = marker_locals(&check_floors::workspace_metadata(&root).expect("metadata"));
        for manifest in AGENT_MANIFESTS {
            let text = fs::read_to_string(root.join(manifest)).expect("a manifest");
            let problems = check_floor_markers(manifest, &text, &locals).expect("rules");
            assert!(problems.is_empty(), "{manifest}: {problems:?}");
        }
    }

    fn logging(source: &str) -> Vec<String> {
        check_logging_source("lib.rs", source, false).expect("rules")
    }

    #[test]
    fn each_planted_logging_form_outside_obs_fails() {
        for planted in [
            "fn f() { tracing::info!(\"x\"); }",
            "use tracing;",
            "use tracing as t;",
            "use ::tracing::info;",
            "pub use tracing::Level;",
            "extern crate tracing;",
            "#[instrument]\nfn f() {}",
            "#[ instrument(skip_all) ]\nfn f() {}",
            "fn f() { info!(\"x\"); }",
            "fn f() { trace!(\"x\"); }",
            "fn f() { debug!(\"x\"); }",
            "fn f() { warn!(\"x\"); }",
            "fn f() { error!(\"x\"); }",
            "fn f() { event!(Level::INFO, \"x\"); }",
            "fn f() { span!(Level::INFO, \"x\"); }",
            "fn f() { log!(\"x\"); }",
            "fn f() { info! (\"x\"); }",
            "fn f() { info!{\"x\"}; }",
            "fn f() { println!(\"x\"); }",
            "fn f() { eprintln!(\"x\"); }",
            "fn f() { print!(\"x\"); }",
            "fn f() { eprint!(\"x\"); }",
            "fn f() { dbg!(1); }",
            "fn f() { std::println!(\"x\"); }",
            "fn f() { let _ = std::io::stderr().write_all(b\"x\"); }",
            "fn f() { let _ = io::stdout().write_all(b\"x\"); }",
            "use std::io::stderr;\nfn f() { let _ = stderr().write_all(b\"x\"); }",
            "fn f() { let _ = stdout ( ) ; }",
        ] {
            let problems = logging(planted);
            assert!(!problems.is_empty(), "not caught: {planted}");
            assert!(problems[0].starts_with("lib.rs:"), "{problems:?}");
        }
    }

    #[test]
    fn the_same_text_in_comments_and_literals_passes() {
        for fine in [
            "// tracing::info!(\"x\"); println!(\"y\");\nfn f() {}",
            "/// use tracing; dbg!(1)\nfn f() {}",
            "//! eprintln!(\"x\")\nfn f() {}",
            "/* tracing::info!(\"x\") */ fn f() {}",
            "/* outer /* nested println!(\"x\") */ still a comment dbg!(1) */ fn f() {}",
            "fn f() -> &'static str { \"tracing::info!(1); println!(2); dbg!(3)\" }",
            "fn f() -> &'static str { \"with \\\" an escaped quote then println!(1)\" }",
            "fn f() -> &'static str { r\"info!(1) and tracing::\" }",
            "fn f() -> &'static str { r#\"a \"quoted\" println!(1)\"# }",
            "fn f() -> &'static str { r##\"a \"# not the end dbg!(1)\"## }",
            "fn f() -> &'static [u8] { b\"println!(1)\" }",
            "fn f() -> &'static [u8] { br#\"println!(1)\"# }",
            "fn f() -> char { '\"' }\nfn g() -> &'static str { \"dbg!(1)\" }",
            "fn f<'a>(x: &'a str) -> &'a str { x }",
        ] {
            assert_eq!(logging(fine), Vec::<String>::new(), "{fine}");
        }
    }

    #[test]
    fn code_after_a_comment_or_string_is_still_checked() {
        assert!(!logging("/* ok */ fn f() { dbg!(1); }").is_empty());
        assert!(!logging("fn f() { let _ = \"ok\"; dbg!(1); }").is_empty());
        assert!(!logging("fn f() { let _ = r#\"ok\"#; println!(\"x\"); }").is_empty());
        assert!(!logging("// a comment\nfn f() { dbg!(1); }").is_empty());
        // The line number is the real one.
        let problems = logging("// one\n/* two\nthree */\nfn f() { dbg!(1); }");
        assert!(problems[0].starts_with("lib.rs:4:"), "{problems:?}");
    }

    #[test]
    fn identifiers_that_merely_contain_a_macro_name_pass() {
        for fine in [
            "fn f() { debug_assert!(true); }",
            "fn f() { compile_error!(\"x\"); }",
            "fn f() { let info = 1; let _ = info; }",
            "fn f() { let x = a.error(); }",
            "fn f() { sprint!(1); }",
            "fn f() { self.warn(); }",
            "fn f() { let tracing_enabled = true; let _ = tracing_enabled; }",
        ] {
            assert_eq!(logging(fine), Vec::<String>::new(), "{fine}");
        }
    }

    #[test]
    fn obs_rs_may_log_but_not_with_question_or_percent_formatting() {
        let obs = |source: &str| check_logging_source("obs.rs", source, true).expect("rules");
        assert_eq!(
            obs("fn f() { tracing::info!(count = 3, \"x\"); }"),
            Vec::<String>::new()
        );
        for planted in [
            "fn f() { tracing::info!(value = ?v, \"x\"); }",
            "fn f() { tracing::info!(value = %v, \"x\"); }",
            "fn f() { tracing::info!(?v); }",
            "fn f() { tracing::info!(%v); }",
            "fn f() { tracing::info!(a = 1, ?v); }",
            "fn f() { tracing::info!(a = 1, % v); }",
        ] {
            let problems = obs(planted);
            assert_eq!(problems.len(), 1, "not caught: {planted}");
            assert!(problems[0].contains("in obs.rs"), "{problems:?}");
        }
        // The try operator and the remainder operator are not formatting.
        for fine in [
            "fn f() -> Result<(), E> { g()?; h()?.x; Ok(()) }",
            "fn f(a: u32, b: u32) -> u32 { a % b }",
            "fn f(a: u32) -> u32 { (a) % 2 }",
        ] {
            assert_eq!(obs(fine), Vec::<String>::new(), "{fine}");
        }
        // Inside a string or a comment.
        assert_eq!(
            obs("// tracing::info!(?v)\nfn f() {}"),
            Vec::<String>::new()
        );
    }

    #[test]
    fn an_obs_function_may_not_take_free_text() {
        let obs = |source: &str| check_logging_source("obs.rs", source, true).expect("rules");
        for planted in [
            "pub(crate) fn a(tool: &str) {}",
            "pub(crate) fn a(tool: &'static str) {}",
            "pub(crate) fn a(n: u32, text: String) {}",
            "pub(crate) fn a(v: &serde_json::Value) {}",
            "pub(crate) fn a(v: Value) {}",
            "pub(crate) fn a(v: Option<&str>) {}",
            "pub(crate) fn a<'x>(v: &'x str) {}",
            "pub(crate)  fn  a (\n    n: u32,\n    text: &mut String,\n) {}",
            // fail closed on every shape that can carry free text (4.4 review L1 to L3)
            "pub(crate) fn a<T: AsRef<str>>(t: T) {}",
            "pub(crate) fn a<T>(t: T) {}",
            "pub(crate) fn a(t: impl std::fmt::Display) {}",
            "pub(crate) fn a(t: &dyn std::fmt::Display) {}",
            "pub(crate) fn a(t: Box<dyn Debug>) {}",
            "pub(crate) fn a(f: fn(u32), t: &str) {}",
            "pub(crate) fn a(f: fn(u32)) {}",
            "pub(crate) fn a(f: &dyn Fn(u32), n: u32) {}",
            "pub(crate) fn a(pair: (u32, String)) {}",
            "pub(crate) fn a(list: &[String]) {}",
            // every visibility is covered (the rule was once bypassed by writing `pub` for `pub(crate)`)
            "fn a(text: &str) {}",
            "pub fn a(text: &str) {}",
            "pub(super) fn a(text: &str) {}",
            "pub(in crate::x) fn a(text: &str) {}",
            "async fn a(text: &str) {}",
            // an allowlist: a type that is not on it is refused, whatever it is
            "fn a(args: std::fmt::Arguments) {}",
            "fn a(path: &Path) {}",
            "fn a(bytes: &[u8]) {}",
            "fn a(bytes: Vec<u8>) {}",
            "fn a(cause: &dyn Error) {}",
            "fn a(thing: &NewType) {}",
            // a violation that follows a test module is still found
            "#[cfg(test)]\nmod tests {\n    fn ok() { if true { } }\n}\nfn a(text: &str) {}",
            // and so is one that follows a test item that ends in `;`
            "#[cfg(test)]\nuse std::fmt;\nfn a(text: &str) {}",
            // a function that follows a test-only function is still found
            "#[cfg(test)]\nfn helper(n: u32) {}\nfn a(text: &str) {}",
            // `cfg(any(test, ..))` is not test-only: the item is compiled in a normal build, so it is checked
            "#[cfg(any(test, feature = \"x\"))]\nfn a(text: &str) {}",
            "#[cfg(all(test, feature = \"x\"))]\nfn a(text: &str) {}",
            // the types that carry free text are off the list
            "fn a(call: &ToolCall) {}",
            "fn a(error: &SkillError) {}",
            "fn a(stop: &StopReason) {}",
        ] {
            let problems = obs(planted);
            assert_eq!(problems.len(), 1, "not caught: {planted}: {problems:?}");
            assert!(problems[0].contains("(SM9)"), "{problems:?}");
            // the problem is on the line of the offending `fn a`, whatever comes before it
            let line = planted
                .lines()
                .position(|l| l.contains("fn a") || l.contains("fn  a"))
                .map_or(1, |n| n + 1);
            assert!(
                problems[0].contains(&format!("obs.rs:{line}:")),
                "{problems:?}"
            );
        }
        for fine in [
            "pub(crate) fn a(turn: &TurnId, kind: ErrorKind, n: u32) {}",
            "pub(crate) fn a(url: &Url) -> String { String::new() }",
            "pub(crate) fn a() {}",
            "pub(crate) fn a(name: &SkillName) { let _ = \"&str String Value\"; }",
            "// pub(crate) fn a(text: &str) {}\nfn f() {}",
            // what the real file takes: ids, enums, numbers, a duration, an optional id, paths ending in one
            "fn a(s: Option<&SessionId>, d: Duration, n: usize, c: crate::outcome::Seam, k: std::time::Duration) {}",
            "pub(crate) fn a(m: &ModelInfo, u: &Url) -> &'static str { \"x\" }",
            "fn a(stop: StopCode, error: SkillErrorCode, tool: Option<&ToolName>) {}",
            // a test module may take anything, braces and all
            "#[cfg(test)]\npub(crate) mod tests {\n    pub(crate) fn h<T>(t: &str, f: impl Fn(u8)) -> T { loop { } }\n    fn g() { if true { } }\n}",
            "#[cfg(test)]\nfn helper(text: &str) {}",
        ] {
            assert_eq!(obs(fine), Vec::<String>::new(), "{fine}");
        }
        // only obs.rs has the rule
        let elsewhere =
            check_logging_source("other.rs", "pub(crate) fn a(t: &str) {}", false).expect("rules");
        assert_eq!(elsewhere, Vec::<String>::new());
    }

    #[test]
    fn rustfmt_layouts_split_over_lines_are_still_caught_with_the_right_line() {
        let obs = |source: &str| check_logging_source("obs.rs", source, true).expect("rules");
        // The shapes rustfmt produces for a long event.
        let after_comma = "fn f() {\n    tracing::info!(\n        count = 3,\n        ?value,\n        \"x\"\n    );\n}\n";
        let problems = obs(after_comma);
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(problems[0].starts_with("obs.rs:4:"), "{problems:?}");
        let after_paren =
            "fn f() {\n    tracing::info!(\n        %value,\n        \"x\"\n    );\n}\n";
        let problems = obs(after_paren);
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(problems[0].starts_with("obs.rs:3:"), "{problems:?}");
        let split_equals =
            "fn f() {\n    tracing::info!(\n        value =\n            ?v,\n    );\n}\n";
        assert_eq!(obs(split_equals).len(), 1);
        // Two offenders on two lines are two problems, in line order.
        let two = "fn f() {\n    tracing::info!(\n        ?a,\n        ?b,\n    );\n}\n";
        let problems = obs(two);
        assert_eq!(problems.len(), 2, "{problems:?}");
        assert!(problems[0].starts_with("obs.rs:3:") && problems[1].starts_with("obs.rs:4:"));
        // A split layout without formatting stays clean.
        let fine = "fn f() -> Result<(), E> {\n    tracing::info!(\n        count = 3,\n        name = \"x\",\n    );\n    g(\n        a,\n        b,\n    )?;\n    Ok(())\n}\n";
        assert_eq!(obs(fine), Vec::<String>::new());
    }

    #[test]
    fn a_log_call_split_over_lines_is_caught_outside_obs() {
        let problems = logging("fn f() {\n    tracing\n        ::info!(\"x\");\n}\n");
        assert!(!problems.is_empty(), "{problems:?}");
        let problems = logging("fn f() {\n    info!\n    (\"x\");\n}\n");
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(problems[0].starts_with("lib.rs:2:"), "{problems:?}");
    }

    #[test]
    fn raw_c_strings_are_blanked_like_raw_strings() {
        assert_eq!(
            logging(
                "const A: &CStr = cr\"tracing::info!(x)\";\nconst B: &CStr = cr#\"println!(x)\"#;\n"
            ),
            Vec::<String>::new()
        );
        // An identifier ending in `cr` is not a raw string opener.
        assert!(!logging("fn f() { let cr = 1; tracing::info!(cr); }").is_empty());
    }

    #[test]
    fn strip_non_code_keeps_length_lines_and_real_code() {
        let source = "a // b\n/* c\nd */ e \"f\" 'g' r#\"h\"# i\nj";
        let stripped = strip_non_code(source);
        assert_eq!(stripped.len(), source.len());
        assert_eq!(stripped.lines().count(), source.lines().count());
        let words: Vec<&str> = stripped.split_whitespace().collect();
        assert_eq!(words, ["a", "e", "i", "j"]);
        // Non-ASCII text inside a string or char literal survives as blanks of the same width.
        let unicode = "x \"héllo\" 'é' y";
        assert_eq!(
            strip_non_code(unicode)
                .split_whitespace()
                .collect::<Vec<_>>(),
            ["x", "y"]
        );
    }

    #[test]
    fn the_guard_is_clean_on_the_real_skeleton_tree() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let problems = check_logging_guard(&root).expect("the tree");
        assert_eq!(problems, Vec::<String>::new());
    }

    #[test]
    fn the_guard_reads_every_file_and_skips_only_the_top_level_obs_rs() {
        let dir = std::env::temp_dir().join(format!("xtask-guard-{}", std::process::id()));
        let src = dir.join(LOGGING_SCOPE);
        fs::create_dir_all(src.join("sub")).expect("dirs");
        fs::write(src.join("lib.rs"), "pub mod sub;\n").expect("write");
        fs::write(src.join("obs.rs"), "fn f() { tracing::info!(n = 1); }\n").expect("write");
        // A file called obs.rs in a subdirectory is not the logging file.
        fs::write(src.join("sub").join("obs.rs"), "fn f() { dbg!(1); }\n").expect("write");
        fs::write(
            src.join("sub").join("mod.rs"),
            "fn f() { println!(\"x\"); }\n",
        )
        .expect("write");
        let problems = check_logging_guard(&dir).expect("guard");
        let _ = fs::remove_dir_all(&dir);
        assert_eq!(problems.len(), 2, "{problems:?}");
        assert!(problems.iter().any(|p| p.contains("sub/obs.rs:1")));
        assert!(problems.iter().any(|p| p.contains("sub/mod.rs:1")));
    }

    #[test]
    fn a_guard_that_finds_no_source_fails_closed() {
        let dir = std::env::temp_dir().join(format!("xtask-guard-empty-{}", std::process::id()));
        fs::create_dir_all(dir.join(LOGGING_SCOPE)).expect("dirs");
        let result = check_logging_guard(&dir);
        let _ = fs::remove_dir_all(&dir);
        assert!(result.is_err());
        assert!(check_logging_guard(Path::new("/nonexistent-root")).is_err());
    }

    /// DR01-DR11 (0008, TRD 7.7a): the regex rules of D237.
    mod rows {
        use super::*;

        fn core_direct(metadata: &Value) -> Vec<(String, bool)> {
            direct_normal_dependencies(metadata, AGENT_CORE).expect("direct")
        }

        fn all_checks(metadata: &Value) -> Vec<String> {
            let mut problems = check_agent_tree(&core_direct(metadata));
            problems.extend(check_facade_tree(metadata));
            problems.extend(check_optional(metadata));
            problems.extend(check_facade_pin(metadata));
            problems
        }

        #[test]
        fn dr01_the_real_workspace_passes() {
            let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
            let metadata = check_floors::workspace_metadata(&root).expect("metadata");
            let problems = all_checks(&metadata);
            assert!(problems.is_empty(), "{problems:?}");
            let direct = core_direct(&metadata);
            for name in ["regex", "regex-syntax"] {
                assert!(
                    direct.iter().any(|(n, optional)| n == name && *optional),
                    "{name} must be an optional direct dependency"
                );
            }
            // the sha2 edge is unconditional and resolves to 0.11.3 in the lock
            assert!(direct.iter().any(|(n, optional)| n == "sha2" && !*optional));
            let lock = fs::read_to_string(root.join("Cargo.lock")).expect("lock");
            let core = lock
                .split("[[package]]")
                .find(|p| p.contains("name = \"llm-discovery-agent-core\""))
                .expect("agent-core in the lock");
            assert!(core.contains("\"sha2 0.11.3\""), "{core}");
        }

        #[test]
        fn dr02_a_required_regex_fails() {
            let metadata = changed(AGENT_CORE, |p| {
                for d in p["dependencies"].as_array_mut().expect("deps") {
                    if d["name"] == "regex" {
                        d["optional"] = json!(false);
                    }
                }
            });
            let problems = all_checks(&metadata);
            assert!(
                problems
                    .iter()
                    .any(|p| p.contains("`regex` is a direct normal dependency")),
                "{problems:?}"
            );
            assert!(
                problems
                    .iter()
                    .any(|p| p.contains("`regex` must be an optional dependency")),
                "{problems:?}"
            );
        }

        #[test]
        fn dr03_fs_sandbox_enabling_regex_fails() {
            let metadata = changed(AGENT_CORE, |p| {
                p["features"]["fs-sandbox"] =
                    json!(["dep:rustix", "dep:unicode-normalization", "dep:regex"]);
            });
            let problems = check_optional(&metadata);
            assert_eq!(problems.len(), 1, "{problems:?}");
            assert!(problems[0].contains("fs-sandbox") && problems[0].contains("regex"));
        }

        #[test]
        fn dr04_the_implicit_enable_form_fails() {
            let metadata = changed(AGENT_CORE, |p| {
                p["features"]["context"] = json!(["regex/std"])
            });
            let problems = check_optional(&metadata);
            assert_eq!(problems.len(), 1, "{problems:?}");
            assert!(problems[0].contains("context"));
            // the same for regex-syntax
            let metadata = changed(AGENT_CORE, |p| {
                p["features"]["context"] = json!(["regex-syntax/std"]);
            });
            assert_eq!(check_optional(&metadata).len(), 1);
        }

        #[test]
        fn dr05_a_weak_entry_passes() {
            let metadata = changed(AGENT_CORE, |p| {
                p["features"]["blocking"] = json!(["regex?/std"]);
            });
            assert!(check_optional(&metadata).is_empty());
        }

        #[test]
        fn dr06_the_default_set_enabling_regex_fails() {
            let metadata = changed(AGENT_CORE, |p| {
                p["features"]["default"] = json!(["context", "file-store", "dep:regex"]);
            });
            let problems = check_optional(&metadata);
            assert_eq!(problems.len(), 1, "{problems:?}");
            assert!(problems[0].contains("default"));
        }

        #[test]
        fn dr07_other_regex_engines_are_forbidden_outright() {
            for planted in ["fancy-regex", "regex-lite"] {
                // optional, and enabled only by fs-tools, still fails
                let metadata = changed(AGENT_CORE, |p| {
                    p["dependencies"].as_array_mut().expect("deps").push(dep(
                        planted,
                        "1",
                        Value::Null,
                        true,
                    ));
                    p["features"]["fs-tools"] = json!([
                        "fs-sandbox",
                        "dep:regex",
                        "dep:regex-syntax",
                        format!("dep:{planted}")
                    ]);
                });
                let problems = check_agent_tree(&core_direct(&metadata));
                assert_eq!(problems.len(), 1, "{planted}: {problems:?}");
                assert!(problems[0].contains(planted));
            }
        }

        #[test]
        fn dr08_regex_automata_is_forbidden_as_a_direct_dependency() {
            for optional in [false, true] {
                let metadata = changed(AGENT_CORE, |p| {
                    p["dependencies"].as_array_mut().expect("deps").push(dep(
                        "regex-automata",
                        "0.4",
                        Value::Null,
                        optional,
                    ));
                });
                let problems = check_agent_tree(&core_direct(&metadata));
                assert_eq!(problems.len(), 1, "{problems:?}");
                assert!(problems[0].contains("regex-automata"));
            }
        }

        #[test]
        fn dr09_the_facade_may_not_depend_on_a_regex_crate() {
            assert!(check_facade_tree(&good_metadata()).is_empty());
            for planted in ["regex", "regex-syntax", "regex-automata"] {
                let metadata = changed(FACADE, |p| {
                    p["dependencies"].as_array_mut().expect("deps").push(dep(
                        planted,
                        "1",
                        Value::Null,
                        false,
                    ));
                });
                let problems = check_facade_tree(&metadata);
                assert_eq!(problems.len(), 1, "{planted}: {problems:?}");
                assert!(problems[0].contains(planted));
            }
            // a dev-dependency is not a normal one
            let dev = changed(FACADE, |p| {
                p["dependencies"].as_array_mut().expect("deps").push(dep(
                    "regex",
                    "1",
                    json!("dev"),
                    false,
                ));
            });
            assert!(check_facade_tree(&dev).is_empty());
        }

        #[test]
        fn dr10_fs_tools_must_enable_every_regex_crate_it_lists() {
            let metadata = changed(AGENT_CORE, |p| {
                p["features"]["fs-tools"] = json!(["fs-sandbox", "dep:regex"]);
            });
            let problems = check_optional(&metadata);
            assert_eq!(problems.len(), 1, "{problems:?}");
            assert!(problems[0].contains("fs-tools") && problems[0].contains("dep:regex-syntax"));
            // and the feature must exist
            let gone = changed(AGENT_CORE, |p| {
                p["features"]
                    .as_object_mut()
                    .expect("features")
                    .remove("fs-tools");
            });
            assert!(
                check_optional(&gone)
                    .iter()
                    .any(|p| p.contains("no `fs-tools` feature"))
            );
        }

        fn tree_of(names: &[&str]) -> BTreeMap<String, BTreeSet<String>> {
            let text: String = names.iter().map(|n| format!("{n} v1.0.0\n")).collect();
            parse_tree(&text)
        }

        #[test]
        fn dr11_the_real_graph_has_regex_only_with_fs_tools() {
            let clean = tree_of(&[AGENT_CORE, "serde"]);
            let with = tree_of(&[AGENT_CORE, "regex", "regex-syntax", "regex-automata"]);
            assert!(check_regex_graph(&clean, &with).is_empty());
            // a regex crate without fs-tools, whichever one
            for leaked in ["regex", "regex-syntax", "regex-automata", "regex-lite"] {
                let without = tree_of(&[AGENT_CORE, leaked]);
                let problems = check_regex_graph(&without, &with);
                assert_eq!(problems.len(), 1, "{leaked}: {problems:?}");
                assert!(problems[0].contains(leaked));
            }
            // no regex even with fs-tools: the feature does not reach it
            let problems = check_regex_graph(&clean, &clean);
            assert_eq!(problems.len(), 1, "{problems:?}");
            assert!(problems[0].contains("missing"));
        }

        #[test]
        fn dr11_on_the_real_tree() {
            let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
            let problems = run(&root).expect("check-deps runs");
            assert!(problems.is_empty(), "{problems:?}");
        }
    }
}
