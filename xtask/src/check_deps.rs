//! `cargo xtask check-deps`: persistent dependency-graph invariants.
//!
//! - `aws-lc-rs` is absent from the whole workspace graph.
//! - Exactly one hyper 1.x and exactly one rustls 0.23 are present.
//! - No openssl.
//! - The core's normal tree has no `rig-*` and no `schemars`; the client's has no `rig-reqwest` and no
//!   `rig-derive`; the client's requirement on the core is in the same `0.x` series (D37).

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::process::Command;

use crate::check_floors;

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

/// Checks that the client's requirement on the core has the same `0.x` minor as the core (D37, D41),
/// because the client re-exports core types.
pub fn check_client_requirement(edges: &[check_floors::Edge]) -> Vec<String> {
    let Some(edge) = edges
        .iter()
        .find(|e| e.from == "llm-discovery-client" && e.to == "llm-discovery")
    else {
        return vec!["found no llm-discovery-client -> llm-discovery dependency".to_owned()];
    };
    if edge.lower.series() == edge.local.series() {
        Vec::new()
    } else {
        vec![format!(
            "llm-discovery-client requires llm-discovery `{}`, but the core is {}: a breaking core \
             release must be a breaking client release, so the requirement must be in the same series",
            edge.req, edge.local
        )]
    }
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
    problems.extend(check_client_requirement(&check_floors::workspace_edges(
        root,
    )?));
    Ok(problems)
}

#[cfg(test)]
mod tests {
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

    fn edges_with(client_req: &str, core_version: &str) -> Vec<check_floors::Edge> {
        let metadata = serde_json::json!({
            "workspace_members": ["core", "client"],
            "packages": [
                {"id": "core", "name": "llm-discovery", "version": core_version, "publish": null,
                 "dependencies": []},
                {"id": "client", "name": "llm-discovery-client", "version": "0.1.0", "publish": null,
                 "dependencies": [{"name": "llm-discovery", "req": client_req, "kind": null,
                                   "path": "/w/core"}]}
            ]
        });
        check_floors::edges(&metadata).expect("edges")
    }

    #[test]
    fn the_client_requirement_must_share_the_cores_minor() {
        for (req, core) in [
            ("^0.1.1", "0.1.1"),
            ("0.1", "0.1.5"),
            ("^0.1.2", "0.1.2"),
            ("^2.1", "2.5.0"),
        ] {
            assert!(
                check_client_requirement(&edges_with(req, core)).is_empty(),
                "{req} {core}"
            );
        }
        for (req, core) in [("^0.2", "0.1.1"), ("^0.1.1", "0.2.0"), ("^1.0", "2.0.0")] {
            let problems = check_client_requirement(&edges_with(req, core));
            assert_eq!(problems.len(), 1, "{req} {core}");
            assert!(problems[0].contains("same series") || problems[0].contains("series"));
        }
    }

    #[test]
    fn a_missing_client_edge_is_a_problem() {
        assert_eq!(check_client_requirement(&[]).len(), 1);
    }
}
