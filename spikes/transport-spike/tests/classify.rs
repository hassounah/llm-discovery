//! Property 3: table-driven `FetchError` classification over every harness behaviour.

use std::collections::HashMap;
use std::net::{IpAddr, Ipv4Addr};
use std::time::Duration;

use tokio::net::TcpListener;
use transport_spike::classify::{FetchError, TABLE};
use transport_spike::option_a::{Origin, Transport};
use transport_spike::raw::{Behaviour, RawServer, http_response};
use transport_spike::tls::{TestPki, TlsServer, self_signed};
use transport_spike::tls_config::TrustMode;

const LOCAL: IpAddr = IpAddr::V4(Ipv4Addr::LOCALHOST);
const CAP: usize = 64 * 1024;
const DEADLINE: Duration = Duration::from_millis(600);

fn origin(https: bool, host: &str, port: u16) -> Origin {
    Origin {
        https,
        host: host.to_owned(),
        port,
    }
}

async fn plain(behaviour: Behaviour) -> FetchError {
    let server = RawServer::start(behaviour).await;
    let transport = Transport::new(&TrustMode::WebpkiPlusCustom(vec![]), Duration::from_secs(2))
        .expect("transport");
    let scan = transport.begin_scan(HashMap::new());
    scan.fetch(
        &origin(false, "127.0.0.1", server.addr.port()),
        "/",
        None,
        CAP,
        DEADLINE,
    )
    .await
    .expect_err("must fail")
}

async fn tls_case(leaf_names: &[&str], expired: bool, self_signed_leaf: bool) -> FetchError {
    let pki = TestPki::new();
    let leaf = if self_signed_leaf {
        self_signed(leaf_names)
    } else if expired {
        pki.issue_expired(leaf_names)
    } else {
        pki.issue(leaf_names)
    };
    let server = TlsServer::start(&leaf, http_response("200 OK", &[], b"ok")).await;
    let transport = Transport::new(
        &TrustMode::WebpkiPlusCustom(vec![pki.root_der()]),
        Duration::from_secs(2),
    )
    .expect("transport");
    let scan = transport.begin_scan(HashMap::from([("gpu1.test".to_owned(), vec![LOCAL])]));
    scan.fetch(
        &origin(true, "gpu1.test", server.addr.port()),
        "/",
        None,
        CAP,
        Duration::from_secs(5),
    )
    .await
    .expect_err("must fail")
}

async fn run_case(case: &str) -> FetchError {
    match case {
        "accept_never_answer" => plain(Behaviour::AcceptNeverAnswer).await,
        "close_immediately" => plain(Behaviour::CloseImmediately).await,
        "garbage" => plain(Behaviour::Garbage).await,
        "tls_bytes_on_plain" => plain(Behaviour::TlsBytesOnPlain).await,
        "lying_content_length" => plain(Behaviour::LyingContentLength).await,
        "truncated_chunked" => plain(Behaviour::TruncatedChunked).await,
        "huge_header" => plain(Behaviour::HugeHeader(2 * 1024 * 1024)).await,
        "refused" => {
            let listener = TcpListener::bind(("127.0.0.1", 0)).await.expect("bind");
            let port = listener.local_addr().expect("addr").port();
            drop(listener);
            let transport =
                Transport::new(&TrustMode::WebpkiPlusCustom(vec![]), Duration::from_secs(2))
                    .expect("transport");
            let scan = transport.begin_scan(HashMap::new());
            scan.fetch(
                &origin(false, "127.0.0.1", port),
                "/",
                None,
                CAP,
                Duration::from_secs(5),
            )
            .await
            .expect_err("refused")
        }
        "http400_to_tls_client" => {
            let server = RawServer::start(Behaviour::Http400).await;
            let transport =
                Transport::new(&TrustMode::WebpkiPlusCustom(vec![]), Duration::from_secs(2))
                    .expect("transport");
            let scan = transport.begin_scan(HashMap::new());
            scan.fetch(
                &origin(true, "127.0.0.1", server.addr.port()),
                "/",
                None,
                CAP,
                Duration::from_secs(5),
            )
            .await
            .expect_err("tls to plaintext")
        }
        "self_signed" => tls_case(&["gpu1.test"], false, true).await,
        "name_mismatch" => tls_case(&["other.test"], false, false).await,
        "expired" => tls_case(&["gpu1.test"], true, false).await,
        "unpinned_host" => {
            let transport =
                Transport::new(&TrustMode::WebpkiPlusCustom(vec![]), Duration::from_secs(2))
                    .expect("transport");
            let scan = transport.begin_scan(HashMap::new());
            scan.fetch(
                &origin(false, "nowhere.test", 9),
                "/",
                None,
                CAP,
                Duration::from_secs(5),
            )
            .await
            .expect_err("unpinned")
        }
        other => panic!("table row {other} has no harness case"),
    }
}

#[tokio::test]
async fn classification_table_matches_every_harness_behaviour() {
    let mut failures = Vec::new();
    for row in TABLE {
        let got = run_case(row.case).await;
        eprintln!(
            "CLASSIFY os={} case={} got={} ({got:?})",
            std::env::consts::OS,
            row.case,
            got.kind()
        );
        let allowed_windows = cfg!(windows) && row.windows_also.contains(&got.kind());
        if got.kind() != row.expected && !allowed_windows {
            failures.push(format!(
                "{}: expected {} (windows also {:?}), got {got:?}",
                row.case, row.expected, row.windows_also
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "classification mismatches:\n{}",
        failures.join("\n")
    );
}
