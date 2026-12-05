//! Properties 1, 1b, 2, 4, 5 and 6 of TRD 3.6.7.

use std::collections::HashMap;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::time::{Duration, Instant};

use tokio::net::TcpListener;
use transport_spike::classify::{ConnectKind, FetchError};
use transport_spike::option_a::{Origin, TlsStatus, Transport};
use transport_spike::raw::{Behaviour, RawServer, http_response};
use transport_spike::tls::{TestPki, TlsServer};
use transport_spike::tls_config::TrustMode;

const SECOND: Duration = Duration::from_secs(1);
const CAP: usize = 64 * 1024;
const LOCAL4: IpAddr = IpAddr::V4(Ipv4Addr::LOCALHOST);
const LOCAL6: IpAddr = IpAddr::V6(Ipv6Addr::LOCALHOST);

fn plain_transport() -> Transport {
    Transport::new(&TrustMode::WebpkiPlusCustom(vec![]), 2 * SECOND).expect("transport")
}

fn origin(https: bool, host: &str, port: u16) -> Origin {
    Origin {
        https,
        host: host.to_owned(),
        port,
    }
}

fn pin(host: &str, ip: IpAddr) -> HashMap<String, Vec<IpAddr>> {
    HashMap::from([(host.to_owned(), vec![ip])])
}

fn ok_response() -> Vec<u8> {
    http_response("200 OK", &[], b"ok")
}

/// Two listeners on the same port number, one on 127.0.0.1 and one on ::1.
async fn dual_listeners() -> Option<(TcpListener, TcpListener)> {
    for _ in 0..50 {
        let v4 = TcpListener::bind((LOCAL4, 0)).await.ok()?;
        let port = v4.local_addr().ok()?.port();
        if let Ok(v6) = TcpListener::bind((LOCAL6, port)).await {
            return Some((v4, v6));
        }
    }
    None
}

// ---- Property 1: pinned IP with hostname SNI; unknown names fail closed ----

#[tokio::test]
async fn p1_pinned_ip_with_hostname_sni_and_fail_closed() {
    let pki = TestPki::new();
    let leaf = pki.issue(&["gpu1.test"]);
    let server = TlsServer::start(&leaf, ok_response()).await;
    let port = server.addr.port();
    let transport = Transport::new(
        &TrustMode::WebpkiPlusCustom(vec![pki.root_der()]),
        2 * SECOND,
    )
    .expect("transport");
    let scan = transport.begin_scan(pin("gpu1.test", LOCAL4));

    let got = scan
        .fetch(&origin(true, "gpu1.test", port), "/", None, CAP, 5 * SECOND)
        .await
        .expect("pinned fetch");
    assert_eq!(got.status, 200);
    assert_eq!(got.tls, TlsStatus::Verified);
    let accepts = server.accepts();
    assert_eq!(accepts.len(), 1);
    assert_eq!(accepts[0].sni.as_deref(), Some("gpu1.test"));
    assert_eq!(accepts[0].peer.ip(), LOCAL4);

    // A name that is not in the pin map fails closed and never reaches the network.
    let err = scan
        .fetch(
            &origin(true, "other.test", port),
            "/",
            None,
            CAP,
            5 * SECOND,
        )
        .await
        .expect_err("unpinned name must fail");
    assert_eq!(err, FetchError::Connect(ConnectKind::Other));
    assert_eq!(scan.unpinned_lookups(), 1);
    assert_eq!(
        server.accepts().len(),
        1,
        "no connection for the unpinned name"
    );
}

// ---- Property 1b: no connection sharing across scans with different pins ----

#[tokio::test]
async fn p1b_back_to_back_scans_do_not_share_connections() {
    let Some((l4, l6)) = dual_listeners().await else {
        eprintln!("SKIP p1b: no IPv6 loopback");
        return;
    };
    let port = l4.local_addr().expect("addr").port();
    let s4 = RawServer::start_on(l4, Behaviour::Static(ok_response()));
    let s6 = RawServer::start_on(l6, Behaviour::Static(ok_response()));
    let transport = plain_transport();
    let o = origin(false, "gpu1.test", port);

    let a = transport.begin_scan(pin("gpu1.test", LOCAL4));
    assert_eq!(transport.pin_entries(), 1);
    for _ in 0..2 {
        a.fetch(&o, "/", None, CAP, 5 * SECOND)
            .await
            .expect("scan A");
    }
    a.end();
    assert_eq!(transport.pin_entries(), 0, "pin map empty after scan A");

    let b = transport.begin_scan(pin("gpu1.test", LOCAL6));
    b.fetch(&o, "/", None, CAP, 5 * SECOND)
        .await
        .expect("scan B");
    b.end();

    assert_eq!(
        s4.accepts().len(),
        1,
        "scan A used one connection, to its own pin"
    );
    assert_eq!(s4.requests().len(), 2);
    assert_eq!(
        s6.accepts().len(),
        1,
        "scan B opened its own connection to its own pin"
    );
    assert_eq!(s6.requests().len(), 1);
    assert_eq!(transport.pin_entries(), 0);
}

#[tokio::test]
async fn p1b_concurrent_scans_do_not_share_connections() {
    let Some((l4, l6)) = dual_listeners().await else {
        eprintln!("SKIP p1b: no IPv6 loopback");
        return;
    };
    let port = l4.local_addr().expect("addr").port();
    let s4 = RawServer::start_on(l4, Behaviour::Static(ok_response()));
    let s6 = RawServer::start_on(l6, Behaviour::Static(ok_response()));
    let transport = plain_transport();
    let o = origin(false, "gpu1.test", port);

    let a = transport.begin_scan(pin("gpu1.test", LOCAL4));
    let b = transport.begin_scan(pin("gpu1.test", LOCAL6));
    assert_eq!(transport.pin_entries(), 2);
    for _ in 0..3 {
        let (ra, rb) = tokio::join!(
            a.fetch(&o, "/", None, CAP, 5 * SECOND),
            b.fetch(&o, "/", None, CAP, 5 * SECOND)
        );
        ra.expect("scan A");
        rb.expect("scan B");
    }
    a.end();
    b.end();
    assert_eq!(s4.accepts().len(), 1);
    assert_eq!(s4.requests().len(), 3);
    assert_eq!(s6.accepts().len(), 1);
    assert_eq!(s6.requests().len(), 3);
    assert_eq!(transport.pin_entries(), 0, "pin map empty after both scans");
}

/// Negative control: a single client whose pins are swapped between "scans" reuses the pooled
/// connection to the old pin. This is why the design uses one client per scan.
#[tokio::test]
async fn p1b_negative_control_shared_client_leaks_pool() {
    let Some((l4, l6)) = dual_listeners().await else {
        eprintln!("SKIP p1b: no IPv6 loopback");
        return;
    };
    let port = l4.local_addr().expect("addr").port();
    let s4 = RawServer::start_on(l4, Behaviour::Static(ok_response()));
    let s6 = RawServer::start_on(l6, Behaviour::Static(ok_response()));
    let transport = plain_transport();
    let o = origin(false, "gpu1.test", port);

    let shared = transport.begin_scan(pin("gpu1.test", LOCAL4));
    shared
        .fetch(&o, "/", None, CAP, 5 * SECOND)
        .await
        .expect("first");
    shared.replace_pins(pin("gpu1.test", LOCAL6));
    shared
        .fetch(&o, "/", None, CAP, 5 * SECOND)
        .await
        .expect("second");
    assert_eq!(
        s4.requests().len(),
        2,
        "pool reused the connection to the stale pin"
    );
    assert_eq!(s6.accepts().len(), 0, "the new pin was never contacted");
}

// ---- Property 2: connect + response <= request timeout ----

#[tokio::test]
async fn p2_total_timeout_bounds_connect_and_response() {
    let server = RawServer::start(Behaviour::AcceptNeverAnswer).await;
    let scan = plain_transport().begin_scan(HashMap::new());
    let started = Instant::now();
    let err = scan
        .fetch(
            &origin(false, "127.0.0.1", server.addr.port()),
            "/",
            None,
            CAP,
            Duration::from_millis(300),
        )
        .await
        .expect_err("must time out");
    let elapsed = started.elapsed();
    assert_eq!(err, FetchError::Timeout);
    assert!(elapsed < Duration::from_millis(1500), "took {elapsed:?}");
}

#[tokio::test]
async fn p2_total_timeout_covers_a_drip_fed_body() {
    let server = RawServer::start(Behaviour::DripFeed {
        delay: Duration::from_millis(60),
    })
    .await;
    let scan = plain_transport().begin_scan(HashMap::new());
    let started = Instant::now();
    let err = scan
        .fetch(
            &origin(false, "127.0.0.1", server.addr.port()),
            "/",
            None,
            CAP,
            Duration::from_millis(400),
        )
        .await
        .expect_err("must time out");
    assert_eq!(err, FetchError::Timeout);
    assert!(started.elapsed() < Duration::from_millis(2000));
}

// ---- Property 4: manual redirects ----

fn redirect(location: &str) -> Vec<u8> {
    http_response("302 Found", &[("Location", location)], b"")
}

async fn redirect_outcome(location: &str) -> (Result<u16, FetchError>, usize) {
    let server =
        RawServer::start(Behaviour::Sequence(vec![redirect(location), ok_response()])).await;
    let scan = plain_transport().begin_scan(HashMap::new());
    let got = scan
        .fetch(
            &origin(false, "127.0.0.1", server.addr.port()),
            "/start",
            None,
            CAP,
            5 * SECOND,
        )
        .await
        .map(|f| f.status);
    (got, server.requests().len())
}

#[tokio::test]
async fn p4_relative_redirect_is_followed_when_anonymous() {
    let (got, requests) = redirect_outcome("/next").await;
    assert_eq!(got, Ok(200));
    assert_eq!(requests, 2);
}

#[tokio::test]
async fn p4_location_variants_are_refused() {
    for location in [
        "//evil/",
        "//127.0.0.1:1/",
        "http://127.0.0.1:1/",
        "http://localhost/",
        "https://127.0.0.1/",
        "http://user:pw@127.0.0.1/x",
        "http://user@127.0.0.1/x",
    ] {
        let (got, requests) = redirect_outcome(location).await;
        assert_eq!(got, Err(FetchError::Redirect), "location {location}");
        assert_eq!(requests, 1, "location {location} must not be followed");
    }
}

#[tokio::test]
async fn p4_same_host_different_port_is_refused() {
    let other = RawServer::start(Behaviour::Static(ok_response())).await;
    let location = format!("http://127.0.0.1:{}/x", other.addr.port());
    let (got, _) = redirect_outcome(&location).await;
    assert_eq!(got, Err(FetchError::Redirect));
    assert!(
        other.accepts().is_empty(),
        "the other port was never contacted"
    );
}

#[tokio::test]
async fn p4_more_than_three_hops_is_refused() {
    let server = RawServer::start(Behaviour::Static(redirect("/loop"))).await;
    let scan = plain_transport().begin_scan(HashMap::new());
    let err = scan
        .fetch(
            &origin(false, "127.0.0.1", server.addr.port()),
            "/loop",
            None,
            CAP,
            5 * SECOND,
        )
        .await
        .expect_err("loop");
    assert_eq!(err, FetchError::Redirect);
    assert_eq!(
        server.requests().len(),
        4,
        "the original request plus three followed hops"
    );
}

#[tokio::test]
async fn p4_authenticated_request_never_follows_a_redirect() {
    let server =
        RawServer::start(Behaviour::Sequence(vec![redirect("/next"), ok_response()])).await;
    let scan = plain_transport().begin_scan(HashMap::new());
    let got = scan
        .fetch(
            &origin(false, "127.0.0.1", server.addr.port()),
            "/start",
            Some("tok"),
            CAP,
            5 * SECOND,
        )
        .await
        .expect("3xx is returned, not an error");
    assert_eq!(got.status, 302);
    let requests = server.requests();
    assert_eq!(requests.len(), 1);
    assert!(
        requests[0]
            .to_ascii_lowercase()
            .contains("authorization: bearer tok")
    );
}

#[tokio::test]
async fn p4_https_to_http_downgrade_is_refused() {
    let pki = TestPki::new();
    let leaf = pki.issue(&["gpu1.test"]);
    let server = TlsServer::start(&leaf, redirect("http://gpu1.test/x")).await;
    let transport = Transport::new(
        &TrustMode::WebpkiPlusCustom(vec![pki.root_der()]),
        2 * SECOND,
    )
    .expect("transport");
    let scan = transport.begin_scan(pin("gpu1.test", LOCAL4));
    let err = scan
        .fetch(
            &origin(true, "gpu1.test", server.addr.port()),
            "/",
            None,
            CAP,
            5 * SECOND,
        )
        .await
        .expect_err("downgrade");
    assert_eq!(err, FetchError::Redirect);
    assert_eq!(server.requests().len(), 1);
}

// ---- Property 5: streaming body cap, identity encoding ----

#[tokio::test]
async fn p5_content_length_over_cap_aborts_early() {
    let server = RawServer::start(Behaviour::HugeContentLengthHeadersOnly).await;
    let scan = plain_transport().begin_scan(HashMap::new());
    let started = Instant::now();
    let err = scan
        .fetch(
            &origin(false, "127.0.0.1", server.addr.port()),
            "/",
            None,
            1024,
            5 * SECOND,
        )
        .await
        .expect_err("too large");
    assert_eq!(err, FetchError::BodyTooLarge);
    assert!(
        started.elapsed() < 2 * SECOND,
        "aborted on the header, did not wait for the body"
    );
}

#[tokio::test]
async fn p5_streamed_body_over_cap_aborts_while_streaming() {
    let server = RawServer::start(Behaviour::EndlessChunked).await;
    let scan = plain_transport().begin_scan(HashMap::new());
    let started = Instant::now();
    let err = scan
        .fetch(
            &origin(false, "127.0.0.1", server.addr.port()),
            "/",
            None,
            4096,
            5 * SECOND,
        )
        .await
        .expect_err("too large");
    assert_eq!(err, FetchError::BodyTooLarge);
    assert!(started.elapsed() < 3 * SECOND);
}

#[tokio::test]
async fn p5_body_under_cap_is_returned_and_identity_encoding_is_sent() {
    let server = RawServer::start(Behaviour::Static(http_response(
        "200 OK",
        &[],
        b"0123456789",
    )))
    .await;
    let scan = plain_transport().begin_scan(HashMap::new());
    let got = scan
        .fetch(
            &origin(false, "127.0.0.1", server.addr.port()),
            "/",
            None,
            10,
            5 * SECOND,
        )
        .await
        .expect("fits exactly");
    assert_eq!(got.body, b"0123456789");
    let head = server.requests().remove(0).to_ascii_lowercase();
    assert!(
        head.contains("accept-encoding: identity"),
        "request was: {head}"
    );
    assert!(!head.contains("gzip") && !head.contains("br") && !head.contains("deflate"));
    assert!(head.contains("user-agent: llm-discovery-spike"));
}

// ---- Property 6: EMFILE (unix), triggered in a child process ----

#[cfg(unix)]
mod emfile {
    use std::fs::File;
    use std::process::Command;

    use super::*;

    const CASE_VAR: &str = "LLMD_CHILD_CASE";

    #[test]
    fn p6_emfile_maps_to_emfile_in_a_child_with_lowered_nofile() {
        let exe = std::env::current_exe().expect("current_exe");
        let out = Command::new(exe)
            .args([
                "--exact",
                "emfile::emfile_child",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CASE_VAR, "emfile")
            .output()
            .expect("spawn child");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success() && stdout.contains("CHILD_OK emfile"),
            "child failed.\nstdout: {stdout}\nstderr: {stderr}"
        );
    }

    /// Only does anything when re-executed by the parent test with `LLMD_CHILD_CASE=emfile`.
    #[tokio::test]
    async fn emfile_child() {
        if std::env::var(CASE_VAR).as_deref() != Ok("emfile") {
            return;
        }
        let server = RawServer::start(Behaviour::Static(ok_response())).await;
        let port = server.addr.port();
        let scan = plain_transport().begin_scan(HashMap::new());

        let (_, hard) = rlimit::getrlimit(rlimit::Resource::NOFILE).expect("getrlimit");
        rlimit::setrlimit(rlimit::Resource::NOFILE, hard.min(128), hard).expect("setrlimit");
        let mut held = Vec::new();
        while let Ok(f) = File::open("/dev/null") {
            held.push(f);
        }

        let err = scan
            .fetch(
                &origin(false, "127.0.0.1", port),
                "/",
                None,
                CAP,
                3 * SECOND,
            )
            .await
            .expect_err("no descriptors left");
        drop(held);
        assert_eq!(err, FetchError::Emfile);
        println!("CHILD_OK emfile");
    }
}
