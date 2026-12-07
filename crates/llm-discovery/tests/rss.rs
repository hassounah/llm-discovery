//! Peak memory of a large scan (plan step 3.6). Linux only and `#[ignore]`: it reads the process's
//! high-water mark, so it must run alone, as the nightly job does
//! (`cargo test --test rss -- --ignored`).
//!
//! The servers sit on 64 different loopback addresses (127.0.0.2 and up) sharing one port, so the
//! per-host request limit of four does not throttle the scan: all 64 endpoints are in flight at
//! once, which is what the memory bound has to survive. A third answer with a length, a third in
//! chunks (no length to go by) and a third with near-cap bytes that are not UTF-8.

#![cfg(target_os = "linux")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

mod support;

use std::sync::Arc;

use llm_discovery::{ScanOptions, Targets, scan_stream_with};
use support::{Behaviour, RawServer, http_response, ollama_on};
use tokio::net::TcpListener;

const ENDPOINTS: usize = 64;
const BODY: usize = 3 * 1024 * 1024 + 512 * 1024;
/// Peak growth allowed over the baseline (corrected section 9.2).
// 160 MiB: the scan measures about 120-130 MiB here (the 64 MiB budget plus connection buffers and
// the parsed results), and runner noise adds tens of MiB. 160 leaves headroom so the test does not
// flake, and still fails loudly on the 252 MiB the unbounded design used.
const LIMIT_KIB: u64 = 160 * 1024;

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

/// The same bytes as one chunked response: no `Content-Length`, so the reader cannot know the size
/// up front.
fn chunked(body: &[u8]) -> Vec<u8> {
    let mut out =
        b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n"
            .to_vec();
    for piece in body.chunks(16 * 1024) {
        out.extend_from_slice(format!("{:x}\r\n", piece.len()).as_bytes());
        out.extend_from_slice(piece);
        out.extend_from_slice(b"\r\n");
    }
    out.extend_from_slice(b"0\r\n\r\n");
    out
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
    // The responses exist once and are shared, so the servers add no memory of their own: what the
    // test measures is the library's.
    let lists = [
        Arc::new(http_response("200 OK", &json, &big)),
        Arc::new(chunked(&big)),
        Arc::new(http_response("200 OK", &json, &vec![0xFF_u8; BODY])),
    ];
    drop(big);
    let root = Arc::new(http_response("200 OK", &text, b"Ollama is running"));
    let version = Arc::new(http_response("200 OK", &json, br#"{"version":"0.12.6"}"#));

    // One port, 64 loopback addresses.
    let first = TcpListener::bind(("127.0.0.2", 0)).await.unwrap();
    let port = first.local_addr().unwrap().port();
    let mut listeners = vec![first];
    for host in 3..=(ENDPOINTS + 1) {
        let addr = format!("127.0.0.{host}");
        listeners.push(TcpListener::bind((addr.as_str(), port)).await.unwrap());
    }
    let mut servers = Vec::new();
    for (index, listener) in listeners.into_iter().enumerate() {
        servers.push(RawServer::start_on(
            listener,
            Behaviour::SharedRoutes(vec![
                ("/".to_owned(), Arc::clone(&root)),
                ("/api/version".to_owned(), Arc::clone(&version)),
                ("/api/tags".to_owned(), Arc::clone(&lists[index % 3])),
            ]),
        ));
    }
    let providers = ollama_on([port]);
    let targets: Targets = format!("127.0.0.2-127.0.0.{}", ENDPOINTS + 1)
        .parse()
        .unwrap();

    let before = peak_rss_kib();
    let outcome = scan_stream_with(&providers, targets, &ScanOptions::default())
        .unwrap()
        .collect_all()
        .await
        .unwrap();
    let growth = peak_rss_kib().saturating_sub(before);
    let pressure = outcome
        .warnings
        .iter()
        .filter(|w| w.kind() == "memory_budget_exhausted")
        .count();
    eprintln!(
        "peak RSS grew {} MiB over {} endpoints ({} models, {} memory warnings)",
        growth / 1024,
        ENDPOINTS,
        outcome.models.len(),
        pressure
    );
    assert!(!outcome.models.is_empty(), "some bodies were read");
    assert!(growth <= LIMIT_KIB, "peak RSS grew {} MiB", growth / 1024);
}
