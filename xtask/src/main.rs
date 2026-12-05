//! Repository automation tasks (unpublished). Run through the `cargo xtask` alias.

#![forbid(unsafe_code)]

mod api_scan;

use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "usage: cargo xtask <command>\n\ncommands:\n  api-scan   fail when a public item exposes a foreign type outside the allow-list";

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .map(PathBuf::from)
        .unwrap_or_default()
}

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    match args.next().as_deref() {
        Some("api-scan") => match api_scan::run(&workspace_root()) {
            Ok(violations) if violations.is_empty() => {
                println!("api-scan: clean");
                ExitCode::SUCCESS
            }
            Ok(violations) => {
                for violation in &violations {
                    eprintln!("api-scan: {violation}");
                }
                ExitCode::FAILURE
            }
            Err(message) => {
                eprintln!("api-scan: {message}");
                ExitCode::FAILURE
            }
        },
        _ => {
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
    }
}
