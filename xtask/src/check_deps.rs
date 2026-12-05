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

/// Runs `cargo tree` over the workspace and checks the result.
///
/// # Errors
///
/// Returns a message when `cargo tree` cannot be run or prints nothing recognisable (a parser that
/// sees nothing must not report success).
pub fn run(root: &Path) -> Result<Vec<String>, String> {
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let output = Command::new(cargo)
        .current_dir(root)
        .args([
            "tree",
            "--workspace",
            "--all-features",
            "--target",
            "all",
            // CI sets CARGO_TERM_COLOR=always; escape codes would end up in the parsed keys.
            "--color",
            "never",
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
    if !crates.contains_key("llm-discovery") {
        return Err("cargo tree output does not list the llm-discovery crate".to_owned());
    }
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
}
