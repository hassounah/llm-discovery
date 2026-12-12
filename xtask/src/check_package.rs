//! `cargo xtask check-package`: asserts what `cargo package` would publish for `llm-discovery` and
//! `llm-discovery-tui`.
//!
//! Fixtures, snapshots, recorded TUI data, spikes and anything unexpected must never be packaged.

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
];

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

/// Lists the files of the three published packages and checks them, then builds all three from their
/// own tarballs.
///
/// The client and the TUI depend on library versions that are not on crates.io before the first
/// release, so the three are packaged together: cargo resolves each library from the other tarballs.
///
/// # Errors
///
/// Returns a message when `cargo package --list` fails or the packages do not build from their own
/// tarballs (`cargo package` verifies by default).
pub fn run(root: &Path) -> Result<Vec<String>, String> {
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let mut problems = Vec::new();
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
        problems.extend(
            check_list(&String::from_utf8_lossy(&output.stdout), entry)
                .into_iter()
                .map(|p| format!("{name}: {p}")),
        );
    }
    if !problems.is_empty() {
        return Ok(problems);
    }
    let verify = Command::new(&cargo)
        .current_dir(root)
        .args([
            "package",
            "-p",
            "llm-discovery",
            "-p",
            "llm-discovery-client",
            "-p",
            "llm-discovery-tui",
            "--locked",
            "--allow-dirty",
        ])
        .output()
        .map_err(|e| format!("failed to run cargo package: {e}"))?;
    if !verify.status.success() {
        return Err(format!(
            "cargo package (verify build) failed: {}",
            String::from_utf8_lossy(&verify.stderr).trim()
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
}
