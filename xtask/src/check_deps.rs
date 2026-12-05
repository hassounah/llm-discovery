//! `cargo xtask check-deps`: persistent dependency-graph invariants.
//!
//! - `aws-lc-rs` is absent from the whole workspace graph.
//! - Exactly one hyper 1.x and exactly one rustls 0.23 are present.
//! - No openssl.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::process::Command;

/// Crates that must never appear in the graph.
const FORBIDDEN: &[&str] = &[
    "aws-lc-rs",
    "aws-lc-sys",
    "openssl",
    "openssl-sys",
    "native-tls",
];

/// Parses `cargo tree --prefix none` output into crate name -> set of versions.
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
        crates
            .entry(name.to_owned())
            .or_default()
            .insert(version.to_owned());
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
        let count = crates.get(name).map_or(0, |versions| {
            versions.iter().filter(|v| v.starts_with(prefix)).count()
        });
        if count != 1 {
            problems.push(format!(
                "expected exactly one {name} {prefix}x, found {count}"
            ));
        }
    }
    problems
}

/// Runs `cargo tree` over the workspace and checks the result.
///
/// # Errors
///
/// Returns a message when `cargo tree` cannot be run.
pub fn run(root: &Path) -> Result<Vec<String>, String> {
    let output = Command::new("cargo")
        .current_dir(root)
        .args([
            "tree",
            "--workspace",
            "--all-features",
            "--edges",
            "all",
            "--prefix",
            "none",
            "--locked",
        ])
        .output()
        .map_err(|e| format!("failed to run cargo tree: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "cargo tree failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    let crates = parse_tree(&String::from_utf8_lossy(&output.stdout));
    Ok(check_graph(&crates))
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
    fn non_crate_lines_are_ignored() {
        assert!(parse_tree("\n[dev-dependencies]\nfoo\n").is_empty());
    }
}
