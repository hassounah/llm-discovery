//! `cargo xtask check-package`: asserts what `cargo package` would publish for the five published
//! crates (`llm-discovery`, `llm-discovery-client`, `llm-discovery-tui`, `llm-discovery-agent-core` and
//! `llm-discovery-agent`).
//!
//! Fixtures, snapshots, recorded TUI data, spikes and anything unexpected must never be packaged. The
//! two agent crates ship no `tests/` at all; the facade ships its examples and agent-core its two doc
//! pages.

use std::fs;
use std::path::Path;
use std::process::Command;

/// Path prefixes that must never be packaged.
const FORBIDDEN_PREFIXES: &[&str] = &[
    "tests/fixtures/",
    "tests/snapshots/",
    "tests/data/",
    "spikes/",
    "../",
];

/// Exact files that may be packaged.
const ALLOWED_FILES: &[&str] = &[
    "Cargo.toml",
    "Cargo.toml.orig",
    "Cargo.lock",
    "README.md",
    "LICENSE-MIT",
    "LICENSE-APACHE",
    ".cargo_vcs_info.json",
];

/// Prefixes under which files may be packaged.
const ALLOWED_PREFIXES: &[&str] = &["src/", "docs/", "examples/"];

/// Integration tests may be packaged, but only Rust sources.
fn is_test_source(path: &str) -> bool {
    path.starts_with("tests/") && Path::new(path).extension().is_some_and(|ext| ext == "rs")
}

/// The published packages and the entry point each must contain.
const PACKAGES: &[(&str, &str)] = &[
    ("llm-discovery", "src/lib.rs"),
    ("llm-discovery-client", "src/lib.rs"),
    ("llm-discovery-tui", "src/main.rs"),
    ("llm-discovery-agent-core", "src/lib.rs"),
    ("llm-discovery-agent", "src/lib.rs"),
];

/// The agent crate that holds the code and the two doc pages its package must contain.
const AGENT_CORE: &str = "llm-discovery-agent-core";
const AGENT_CORE_PAGES: &[&str] = &[
    "docs/errors.md",
    "docs/session-format.md",
    "docs/fs-sandbox.md",
];

/// The facade, whose package must contain every example of its source tree.
const FACADE: &str = "llm-discovery-agent";
const FACADE_EXAMPLES: &str = "crates/llm-discovery-agent/examples";

/// The extra rules of the two agent packages. `examples` are the facade's example files on disk
/// (`examples/<name>.rs`), which its package must list.
pub fn check_agent_list(name: &str, list: &str, examples: &[String]) -> Vec<String> {
    if name != AGENT_CORE && name != FACADE {
        return Vec::new();
    }
    let paths: Vec<String> = list
        .lines()
        .map(|l| l.trim().replace('\\', "/"))
        .filter(|l| !l.is_empty())
        .collect();
    let mut problems: Vec<String> = paths
        .iter()
        .filter(|p| p.starts_with("tests/") || p.contains("/fixtures/"))
        .map(|p| format!("`{p}` must not be packaged: the agent crates ship no tests or fixtures"))
        .collect();
    let required: Vec<&str> = if name == AGENT_CORE {
        AGENT_CORE_PAGES.to_vec()
    } else {
        examples.iter().map(String::as_str).collect()
    };
    for file in required {
        if !paths.iter().any(|p| p == file) {
            problems.push(format!("`{file}` is missing from the package"));
        }
    }
    if name == FACADE && examples.is_empty() {
        problems.push(format!(
            "found no example under {FACADE_EXAMPLES} to require"
        ));
    }
    problems
}

/// The facade's example files, as the paths they have in its package (`examples/<name>.rs`).
///
/// # Errors
///
/// Returns a message when the directory cannot be read.
fn facade_examples(root: &Path) -> Result<Vec<String>, String> {
    let dir = root.join(FACADE_EXAMPLES);
    let mut found: Vec<String> = fs::read_dir(&dir)
        .map_err(|e| format!("cannot read {}: {e}", dir.display()))?
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|ext| ext == "rs"))
        .filter_map(|p| {
            p.file_name()
                .map(|n| format!("examples/{}", n.to_string_lossy()))
        })
        .collect();
    found.sort();
    Ok(found)
}

/// The arguments of the verify build: `cargo package -p <every package> --locked --allow-dirty`, built
/// from [`PACKAGES`] so a package added there is verified too.
fn verify_args() -> Vec<String> {
    let mut args = vec!["package".to_owned()];
    for (name, _) in PACKAGES {
        args.push("-p".to_owned());
        args.push((*name).to_owned());
    }
    args.extend(
        ["--locked", "--allow-dirty", "--color", "never"]
            .into_iter()
            .map(str::to_owned),
    );
    args
}

/// How many packages `cargo package` reported packaging (its `Packaging <name>` lines on stderr).
fn packaged_count(stderr: &str) -> usize {
    stderr
        .lines()
        .filter(|l| l.trim_start().starts_with("Packaging "))
        .count()
}

/// Checks a file list (one path per line, as printed by `cargo package --list`) against the
/// package's entry point (`src/lib.rs` or `src/main.rs`).
pub fn check_list(list: &str, entry: &str) -> Vec<String> {
    let mut problems = Vec::new();
    let mut has_manifest = false;
    let mut has_entry = false;
    for path in list.lines().map(str::trim).filter(|l| !l.is_empty()) {
        let path = path.replace('\\', "/");
        if path == "Cargo.toml" {
            has_manifest = true;
        }
        if path == entry {
            has_entry = true;
        }
        if FORBIDDEN_PREFIXES.iter().any(|p| path.starts_with(p)) || path.contains("/snapshots/") {
            problems.push(format!("`{path}` must not be packaged"));
            continue;
        }
        let allowed = ALLOWED_FILES.contains(&path.as_str())
            || ALLOWED_PREFIXES.iter().any(|p| path.starts_with(p))
            || is_test_source(&path);
        if !allowed {
            problems.push(format!("`{path}` is not in the expected package file list"));
        }
    }
    if !has_manifest {
        problems.push("Cargo.toml is missing from the package".to_owned());
    }
    if !has_entry {
        problems.push(format!("{entry} is missing from the package"));
    }
    problems
}

/// Lists the files of every published package and checks them, then builds all of them from their own
/// tarballs.
///
/// The client, the TUI and the agent crates depend on library versions that are not on crates.io before
/// the first release, so the packages are packaged together: cargo resolves each library from the other
/// tarballs (the facade's exact pin on agent-core included).
///
/// # Errors
///
/// Returns a message when `cargo package --list` fails or the packages do not build from their own
/// tarballs (`cargo package` verifies by default).
pub fn run(root: &Path) -> Result<Vec<String>, String> {
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let mut problems = Vec::new();
    let examples = facade_examples(root)?;
    for (name, entry) in PACKAGES {
        let output = Command::new(&cargo)
            .current_dir(root)
            .args(["package", "-p", name, "--locked", "--list"])
            .output()
            .map_err(|e| format!("failed to run cargo package: {e}"))?;
        if !output.status.success() {
            return Err(format!(
                "cargo package --list failed for {name}: {}",
                String::from_utf8_lossy(&output.stderr).trim()
            ));
        }
        let list = String::from_utf8_lossy(&output.stdout);
        problems.extend(
            check_list(&list, entry)
                .into_iter()
                .chain(check_agent_list(name, &list, &examples))
                .map(|p| format!("{name}: {p}")),
        );
    }
    if !problems.is_empty() {
        return Ok(problems);
    }
    let verify = Command::new(&cargo)
        .current_dir(root)
        .args(verify_args())
        .output()
        .map_err(|e| format!("failed to run cargo package: {e}"))?;
    let stderr = String::from_utf8_lossy(&verify.stderr);
    if !verify.status.success() {
        return Err(format!(
            "cargo package (verify build) failed: {}",
            stderr.trim()
        ));
    }
    let packaged = packaged_count(&stderr);
    if packaged != PACKAGES.len() {
        problems.push(format!(
            "cargo package packaged {packaged} crates, expected {}",
            PACKAGES.len()
        ));
    }
    Ok(problems)
}

#[cfg(test)]
mod tests {
    use super::*;

    const GOOD: &str = "Cargo.toml\nCargo.toml.orig\nREADME.md\nsrc/lib.rs\nsrc/error.rs\ndocs/troubleshooting.md\nexamples/probe.rs\ntests/api_traits.rs\ntests/support/mod.rs\n";

    #[test]
    fn expected_list_passes() {
        assert!(check_list(GOOD, "src/lib.rs").is_empty());
    }

    #[test]
    fn a_binary_package_needs_main_rs() {
        let problems = check_list(GOOD, "src/main.rs");
        assert_eq!(problems, vec!["src/main.rs is missing from the package"]);
    }

    #[test]
    fn snapshots_under_src_are_rejected() {
        let problems = check_list(
            &format!("{GOOD}src/provider/snapshots/a.snap\n"),
            "src/lib.rs",
        );
        assert_eq!(problems.len(), 1, "{problems:?}");
    }

    #[test]
    fn fixtures_snapshots_data_and_spikes_are_rejected() {
        for bad in [
            "tests/fixtures/ollama/a/manifest.json",
            "tests/snapshots/x.snap",
            "tests/data/run.ndjson",
            "spikes/transport-spike/Cargo.toml",
        ] {
            let problems = check_list(&format!("{GOOD}{bad}\n"), "src/lib.rs");
            assert_eq!(problems.len(), 1, "{bad}: {problems:?}");
            assert!(problems[0].contains("must not be packaged"));
        }
    }

    #[test]
    fn unexpected_files_are_rejected() {
        let problems = check_list(&format!("{GOOD}.env\nscripts/x.sh\n"), "src/lib.rs");
        assert_eq!(problems.len(), 2);
    }

    #[test]
    fn missing_manifest_or_lib_is_reported() {
        let problems = check_list("README.md\n", "src/lib.rs");
        assert_eq!(problems.len(), 2);
    }

    #[test]
    fn non_rust_files_under_tests_are_rejected() {
        let problems = check_list(
            &format!("{GOOD}tests/other/big.bin\ntests/x.json\n"),
            "src/lib.rs",
        );
        assert_eq!(problems.len(), 2, "{problems:?}");
    }

    #[test]
    fn parent_directory_paths_are_rejected() {
        let problems = check_list(&format!("{GOOD}../secret.txt\n"), "src/lib.rs");
        assert_eq!(problems.len(), 1);
        assert!(problems[0].contains("must not be packaged"));
    }

    #[test]
    fn windows_separators_are_normalised() {
        let problems = check_list(&format!("{GOOD}tests\\fixtures\\a.json\n"), "src/lib.rs");
        assert_eq!(problems.len(), 1);
    }

    #[test]
    fn the_verify_arguments_are_built_from_packages_in_order() {
        let args = verify_args();
        let named: Vec<&str> = args
            .windows(2)
            .filter(|pair| pair[0] == "-p")
            .map(|pair| pair[1].as_str())
            .collect();
        let expected: Vec<&str> = PACKAGES.iter().map(|(name, _)| *name).collect();
        assert_eq!(named, expected);
        assert_eq!(args.first().map(String::as_str), Some("package"));
        for flag in ["--locked", "--allow-dirty"] {
            assert!(args.iter().any(|a| a == flag), "{flag}");
        }
        // Five published crates, the two agent crates among them.
        assert_eq!(expected.len(), 5);
        assert!(expected.contains(&AGENT_CORE) && expected.contains(&FACADE));
    }

    const CORE_LIST: &str = "Cargo.toml\nREADME.md\nsrc/lib.rs\ndocs/errors.md\ndocs/session-format.md\ndocs/fs-sandbox.md\n";

    #[test]
    fn agent_core_must_list_every_doc_page_and_no_tests() {
        assert!(check_agent_list(AGENT_CORE, CORE_LIST, &[]).is_empty());
        let problems = check_agent_list(
            AGENT_CORE,
            "Cargo.toml\nsrc/lib.rs\ndocs/errors.md\ndocs/fs-sandbox.md\n",
            &[],
        );
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(problems[0].contains("docs/session-format.md"));
        let problems = check_agent_list(
            AGENT_CORE,
            "Cargo.toml\nsrc/lib.rs\ndocs/errors.md\ndocs/session-format.md\n",
            &[],
        );
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(problems[0].contains("docs/fs-sandbox.md"));
        let shipped = check_agent_list(
            AGENT_CORE,
            &format!("{CORE_LIST}tests/turn_loop.rs\ntests/fixtures/sessions/a.json\n"),
            &[],
        );
        assert_eq!(shipped.len(), 2, "{shipped:?}");
        assert!(shipped.iter().all(|p| p.contains("must not be packaged")));
    }

    #[test]
    fn the_facade_must_list_its_examples_and_no_tests() {
        let examples = vec![
            "examples/blocking.rs".to_owned(),
            "examples/typed.rs".to_owned(),
        ];
        let list = "Cargo.toml\nsrc/lib.rs\nexamples/blocking.rs\nexamples/typed.rs\n";
        assert!(check_agent_list(FACADE, list, &examples).is_empty());
        let problems = check_agent_list(
            FACADE,
            "Cargo.toml\nsrc/lib.rs\nexamples/blocking.rs\n",
            &examples,
        );
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(problems[0].contains("examples/typed.rs"));
        let shipped = check_agent_list(FACADE, &format!("{list}tests/paths.rs\n"), &examples);
        assert_eq!(shipped.len(), 1, "{shipped:?}");
        // No example on disk is itself a problem: the rule would check nothing.
        assert_eq!(check_agent_list(FACADE, list, &[]).len(), 1);
    }

    #[test]
    fn the_other_packages_have_no_agent_rules() {
        assert!(check_agent_list("llm-discovery", "tests/api.rs\n", &[]).is_empty());
        assert!(check_agent_list("llm-discovery-client", "", &[]).is_empty());
    }

    #[test]
    fn the_facade_example_files_are_read_from_disk_sorted() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let found = facade_examples(&root).expect("the examples");
        assert!(
            found.contains(&"examples/blocking.rs".to_owned()),
            "{found:?}"
        );
        let mut sorted = found.clone();
        sorted.sort();
        assert_eq!(found, sorted);
        assert!(facade_examples(Path::new("/nonexistent-root")).is_err());
    }

    #[test]
    fn packaged_crates_are_counted_from_the_packaging_lines() {
        let stderr = "   Packaging a v0.1.0 (/x)\n    Updating index\n   Packaging b v0.1.0 (/y)\n  Verifying a v0.1.0\n";
        assert_eq!(packaged_count(stderr), 2);
        assert_eq!(packaged_count(""), 0);
    }
}
