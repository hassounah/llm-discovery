//! Peak memory of a large scan (plan step 3.6). Linux only and `#[ignore]`: it reads the process's
//! high-water mark, so it must run alone, as the nightly job does
//! (`cargo test --test rss -- --ignored`).

#![cfg(target_os = "linux")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

mod support;

use std::sync::Arc;

use llm_discovery::{ScanOptions, scan_stream_with};
use support::{Behaviour, RawServer, Responder, head_path, http_response, loopback, ollama_on};

const ENDPOINTS: usize = 64;
const BODY: usize = 3 * 1024 * 1024 + 512 * 1024;
/// Peak growth allowed over the baseline (corrected section 9.2).
const LIMIT_KIB: u64 = 128 * 1024;

/// `VmHWM`, the peak resident set, in KiB.
fn peak_rss_kib() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    status
        .lines()
        .find_map(|l| l.strip_prefix("VmHWM:"))
        .and_then(|v| v.split_whitespace().next())
        .and_then(|n| n.parse().ok())
        .expect("VmHWM")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "reads the process high-water mark; run alone (nightly)"]
async fn sixty_four_endpoints_serving_near_cap_bodies_stay_within_the_rss_limit() {
    let text = [("content-type", "text/plain")];
    let json = [("content-type", "application/json")];
    let big = Arc::new({
        let pad = "x".repeat(BODY);
        format!(r#"{{"models":[{{"name":"big","pad":"{pad}"}}]}}"#).into_bytes()
    });
    let mut servers = Vec::new();
    for _ in 0..ENDPOINTS {
        let big = Arc::clone(&big);
        servers.push(
            RawServer::start(Behaviour::Respond(Responder::new(
                move |head: &str| match head_path(head).as_str() {
                    "/" => http_response("200 OK", &text, b"Ollama is running"),
                    "/api/version" => http_response("200 OK", &json, br#"{"version":"0.12.6"}"#),
                    "/api/tags" => http_response("200 OK", &json, &big),
                    _ => http_response("404 Not Found", &[], b""),
                },
            )))
            .await,
        );
    }
    let ports: Vec<u16> = servers.iter().map(|s| s.addr.port()).collect();
    let providers = ollama_on(ports);

    let before = peak_rss_kib();
    let outcome = scan_stream_with(&providers, loopback(), &ScanOptions::default())
        .unwrap()
        .collect_all()
        .await
        .unwrap();
    let growth = peak_rss_kib().saturating_sub(before);
    eprintln!(
        "peak RSS grew {} MiB over {} endpoints ({} models)",
        growth / 1024,
        ENDPOINTS,
        outcome.models.len()
    );
    assert_eq!(outcome.endpoints.len(), ENDPOINTS);
    assert_eq!(outcome.models.len(), ENDPOINTS, "every body was parsed");
    assert!(growth <= LIMIT_KIB, "peak RSS grew {} MiB", growth / 1024);
}
