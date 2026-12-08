//! Many small chunked responses must not exhaust the memory budget (impl review follow-up).
//!
//! A body with no `Content-Length` is charged as it grows, not at the 4 MiB cap, so 64 endpoints
//! answering with about 10 KB each fit the default 64 MiB budget with room to spare. The servers sit
//! on 64 loopback addresses so the per-host limit does not serialise them.

#![cfg(target_os = "linux")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

mod support;

use std::sync::Arc;

use llm_discovery::{ScanEvent, ScanOptions, Targets, scan_stream_with};
use support::{Behaviour, RawServer, ollama_on};
use tokio::net::TcpListener;

const ENDPOINTS: usize = 64;

/// A complete HTTP response whose body is sent in 1 KB chunks, with no `Content-Length`.
fn chunked(content_type: &str, body: &[u8]) -> Vec<u8> {
    let mut out = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nTransfer-Encoding: chunked\r\n\r\n"
    )
    .into_bytes();
    for piece in body.chunks(1000) {
        out.extend_from_slice(format!("{:x}\r\n", piece.len()).as_bytes());
        out.extend_from_slice(piece);
        out.extend_from_slice(b"\r\n");
    }
    out.extend_from_slice(b"0\r\n\r\n");
    out
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn sixty_four_small_chunked_endpoints_all_identify_without_memory_pressure() {
    let tags = {
        let pad = "x".repeat(10_000);
        format!(r#"{{"models":[{{"name":"small","pad":"{pad}"}}]}}"#).into_bytes()
    };
    let root = Arc::new(chunked("text/plain", b"Ollama is running"));
    let version = Arc::new(chunked("application/json", br#"{"version":"0.12.6"}"#));
    let tags = Arc::new(chunked("application/json", &tags));

    let first = TcpListener::bind(("127.0.0.2", 0)).await.unwrap();
    let port = first.local_addr().unwrap().port();
    let mut listeners = vec![first];
    for host in 3..=(ENDPOINTS + 1) {
        let addr = format!("127.0.0.{host}");
        listeners.push(TcpListener::bind((addr.as_str(), port)).await.unwrap());
    }
    let _servers: Vec<RawServer> = listeners
        .into_iter()
        .map(|listener| {
            RawServer::start_on(
                listener,
                Behaviour::SharedRoutes(vec![
                    ("/".to_owned(), Arc::clone(&root)),
                    ("/api/version".to_owned(), Arc::clone(&version)),
                    ("/api/tags".to_owned(), Arc::clone(&tags)),
                ]),
            )
        })
        .collect();

    let targets: Targets = format!("127.0.0.2-127.0.0.{}", ENDPOINTS + 1)
        .parse()
        .unwrap();
    let mut stream =
        scan_stream_with(&ollama_on([port]), targets, &ScanOptions::default()).unwrap();
    let (mut identified, mut aliased, mut pressure) = (0, 0, 0);
    while let Some(event) = stream.next_event().await {
        match event {
            ScanEvent::ProviderIdentified { .. } => identified += 1,
            // Loopback addresses of one machine are one server: later ones are folded into the first
            // after they were identified.
            ScanEvent::EndpointAliased { .. } => aliased += 1,
            ScanEvent::Warning(w) if w.kind() == "memory_budget_exhausted" => pressure += 1,
            _ => {}
        }
    }
    assert_eq!(pressure, 0, "memory warnings");
    assert_eq!(identified, ENDPOINTS, "every endpoint identified");
    assert_eq!(aliased, ENDPOINTS - 1, "and folded into one server");
}
