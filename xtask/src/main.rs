//! Repository automation tasks (unpublished). Run through the `cargo xtask` alias.

#![forbid(unsafe_code)]

mod api_scan;
mod check_actions;
mod check_deps;
mod check_diagnostics;
mod check_floors;
mod check_package;

use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "usage: cargo xtask <command>\n\ncommands:\n  api-scan        fail when a public item exposes a foreign type outside the allow-list\n  check-deps      dependency-graph invariants (no aws-lc, one hyper 1.x, one rustls 0.23; the agent crates' dependencies, floor markers and logging guard)\n  check-diagnostics  the agent crate's on_unimplemented message still holds its two key phrases\n  check-actions   every workflow `uses:` is SHA-pinned and matches its tag comment\n  check-package   the packaged file list is the expected one\n  check-floors    every workspace dependency requirement's lower bound builds (D62; queries crates.io)\n  docs [--check]  render the provider table into docs/providers.md and the READMEs; --check fails on drift\n  record         record and scrub a fixture: --url http://HOST:PORT --provider ID --label TAG [--token-env VAR] [--allow-remote-token] [--confidence C]";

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

fn record(args: &[String], root: &std::path::Path) -> ExitCode {
    let fixtures = root.join("crates/llm-discovery/tests/fixtures");
    match xtask::record::run(args, &fixtures) {
        Ok(lines) => {
            for line in lines {
                println!("{line}");
            }
            ExitCode::SUCCESS
        }
        Err(message) => {
            eprintln!("record: {message}");
            ExitCode::FAILURE
        }
    }
}

fn main() -> ExitCode {
    let root = workspace_root();
    let args: Vec<String> = std::env::args().skip(1).collect();
    // `record` takes flags; every other command takes none.
    if let Some((command, rest)) = args.split_first()
        && command == "record"
    {
        return record(rest, &root);
    }
    if let Some((command, rest)) = args.split_first()
        && command == "docs"
    {
        return match rest {
            [] => report("docs", xtask::docs::run(&root, false)),
            [flag] if flag == "--check" => report("docs", xtask::docs::run(&root, true)),
            _ => {
                eprintln!("{USAGE}");
                ExitCode::from(2)
            }
        };
    }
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
        Some("check-diagnostics") => report("check-diagnostics", check_diagnostics::run(&root)),
        Some("check-actions") => report(
            "check-actions",
            check_actions::run(&root, &check_actions::GitLsRemote),
        ),
        Some("check-package") => report("check-package", check_package::run(&root)),
        Some("check-floors") => report("check-floors", check_floors::run(&root)),
        _ => {
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
    }
}
