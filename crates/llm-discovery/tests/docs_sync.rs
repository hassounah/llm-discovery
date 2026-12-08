//! The docs agree with the code and with each other (plan step 5.1a).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

use std::collections::BTreeSet;

use llm_discovery::Providers;

const README: &str = include_str!("../README.md");
const PROVIDERS_MD: &str = include_str!("../docs/providers.md");
const EXAMPLE: &str = include_str!("../examples/scan_local_networks.rs");

const BEGIN: &str = "<!-- xtask:providers:begin -->";
const END: &str = "<!-- xtask:providers:end -->";

/// The text between the xtask markers.
fn table(doc: &str) -> &str {
    let from = doc.find(BEGIN).expect("begin marker") + BEGIN.len();
    let to = doc.find(END).expect("end marker");
    doc[from..to].trim()
}

/// The first fenced block of `doc` that opens with a fence starting `fence`, with LF line endings
/// (a Windows checkout may have CRLF).
fn block(doc: &str, fence: &str) -> String {
    let doc = doc.replace("\r\n", "\n");
    let start = doc.find(fence).expect("fence") + fence.len();
    let body = &doc[start..];
    let end = body.find("\n```").expect("closing fence");
    body[..end].trim_start_matches('\n').to_owned()
}

#[test]
fn the_readme_table_is_the_generated_table() {
    let rows = |doc: &str| -> Vec<String> {
        doc.lines()
            .filter(|l| l.starts_with('|'))
            .map(str::to_owned)
            .collect()
    };
    assert_eq!(rows(table(README)), rows(PROVIDERS_MD));
}

#[test]
fn the_documented_ports_are_the_ports_the_scan_sweeps() {
    let documented: BTreeSet<u16> = table(README)
        .lines()
        .filter(|l| l.starts_with("| `"))
        .filter_map(|l| l.split('|').nth(3))
        .flat_map(|cell| cell.split(','))
        .filter_map(|p| p.trim().parse().ok())
        .collect();
    let swept: BTreeSet<u16> = Providers::builtin()
        .port_plan()
        .ports()
        .iter()
        .copied()
        .collect();
    assert_eq!(documented, swept);
}

#[test]
fn the_readme_quick_start_is_the_scan_local_networks_example() {
    let quick_start = block(README, "```rust,no_run\n");
    let example = EXAMPLE.replace("\r\n", "\n");
    assert_eq!(quick_start.trim_end(), example.trim_end());
}

#[test]
fn the_scan_empty_result_paragraph_is_verbatim() {
    let paragraph = "Returns the models found. An empty vector does not mean \"nothing is there\": servers that require credentials, or whose TLS certificate was rejected, have no models and are not in this list. Use `scan_stream(..).collect_all()` to get those endpoints and the warnings, or enable a `tracing` subscriber: such cases are always logged at WARN.";
    assert!(README.contains(paragraph));
    let squash = |s: &str| {
        s.replace("\n/// ", " ")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
    };
    assert!(squash(include_str!("../src/scanner.rs")).contains(&squash(paragraph)));
}
