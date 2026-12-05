//! Repository automation tasks (unpublished). Run through the `cargo xtask` alias.

#![forbid(unsafe_code)]

mod api_scan;
mod check_actions;
mod check_deps;
mod check_package;

use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "usage: cargo xtask <command>\n\ncommands:\n  api-scan        fail when a public item exposes a foreign type outside the allow-list\n  check-deps      dependency-graph invariants (no aws-lc, one hyper 1.x, one rustls 0.23)\n  check-actions   every workflow `uses:` is SHA-pinned and matches its tag comment\n  check-package   the packaged file list is the expected one";

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .map(PathBuf::from)
        .unwrap_or_default()
}

fn report(name: &str, result: Result<Vec<String>, String>) -> ExitCode {
    match result {
        Ok(problems) if problems.is_empty() => {
            println!("{name}: clean");
            ExitCode::SUCCESS
        }
        Ok(problems) => {
            for problem in &problems {
                eprintln!("{name}: {problem}");
            }
            ExitCode::FAILURE
        }
        Err(message) => {
            eprintln!("{name}: {message}");
            ExitCode::FAILURE
        }
    }
}

fn main() -> ExitCode {
    let root = workspace_root();
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 1 {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    }
    match args.first().map(String::as_str) {
        Some("api-scan") => report(
            "api-scan",
            api_scan::run(&root).map(|v| v.iter().map(ToString::to_string).collect()),
        ),
        Some("check-deps") => report("check-deps", check_deps::run(&root)),
        Some("check-actions") => report(
            "check-actions",
            check_actions::run(&root, &check_actions::GitLsRemote),
        ),
        Some("check-package") => report("check-package", check_package::run(&root)),
        _ => {
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
    }
}
