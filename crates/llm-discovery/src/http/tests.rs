//! Transport properties 1 to 6 and 1b (TRD 3.6.7), TLS behaviour, error classification, proxy
//! isolation and body handling, against local listeners only.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::sync::Arc;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use tokio::net::TcpListener;
use tokio::sync::Barrier;

use super::classify::UnpinnedHost;
use super::client::{HttpTransport, ScanTransport, TransportConfig};
use super::fetch::{emfile_backoff, fetch_retrying_emfile};
use super::tls::{TrustMode, parse_pem};
use super::transport::{
    BodyClass, FetchError, FetchFuture, Fetched, Method, Origin, ParsedBody, RequestSpec, Scheme,
    Transport,
};
use crate::credentials::Credential;
use crate::model::TlsStatus;
use crate::pipeline::limits::MemoryBudget;
use crate::test_support::child::{assert_child_ok, in_child, run_child};
use crate::test_support::raw::{Behaviour, RawServer, http_response};
use crate::test_support::tls::{TestPki, TlsServer, self_signed};

const SECOND: Duration = Duration::from_secs(1);
const LOCAL4: IpAddr = IpAddr::V4(Ipv4Addr::LOCALHOST);
const LOCAL6: IpAddr = IpAddr::V6(Ipv6Addr::LOCALHOST);

fn settings() -> TransportConfig {
    TransportConfig {
        connect_timeout_max: 2 * SECOND,
        ..TransportConfig::default()
    }
}

fn plain_transport() -> HttpTransport {
    HttpTransport::new(&TrustMode::WebpkiPlusCustom(vec![]), settings()).expect("transport")
}

fn plain_scan() -> ScanTransport {
    plain_transport().begin_scan()
}

/// An origin on an IP literal, which needs no pin.
fn ip_origin(https: bool, port: u16) -> Origin {
    origin(https, "127.0.0.1", port, &[])
}

fn origin(https: bool, host: &str, port: u16, pin: &[IpAddr]) -> Origin {
    Origin {
        scheme: if https { Scheme::Https } else { Scheme::Http },
        host: host.to_owned(),
        port,
        pin: pin.to_vec(),
    }
}

fn get(path: &str) -> RequestSpec {
    RequestSpec {
        method: Method::Get,
        path: path.to_owned(),
        body: None,
    }
}

async fn fetch(
    scan: &ScanTransport,
    origin: &Origin,
    path: &str,
    auth: Option<&Credential>,
    timeout: Duration,
) -> Result<Fetched, FetchError> {
    scan.fetch(origin, &get(path), BodyClass::List, auth, timeout)
        .await
}

/// The status, or the stable kind of the error.
fn outcome(r: &Result<Fetched, FetchError>) -> Result<u16, &'static str> {
    r.as_ref().map(|f| f.status).map_err(FetchError::kind)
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

/// Lets the pool check the connection back in before the next request (check-in is asynchronous).
async fn settle() {
    tokio::time::sleep(Duration::from_millis(100)).await;
}

// ---- Property 1: pinned IP with hostname SNI; unknown names fail closed ----

#[tokio::test]
async fn p1_pinned_ip_with_hostname_sni_and_fail_closed() {
    let pki = TestPki::new();
    let leaf = pki.issue(&["gpu1.test"]);
    let server = TlsServer::start(&leaf, ok_response()).await;
    let port = server.addr.port();
    let transport = HttpTransport::new(
        &TrustMode::WebpkiPlusCustom(vec![pki.root_der()]),
        settings(),
    )
    .expect("transport");
    let scan = transport.begin_scan();

    let got = fetch(
        &scan,
        &origin(true, "gpu1.test", port, &[LOCAL4]),
        "/",
        None,
        5 * SECOND,
    )
    .await
    .expect("pinned fetch");
    assert_eq!(got.status, 200);
    assert_eq!(got.tls, TlsStatus::Verified);
    let accepts = server.accepts();
    assert_eq!(accepts.len(), 1);
    let first = accepts.first().expect("one accept");
    assert_eq!(first.sni.as_deref(), Some("gpu1.test"));
    assert_eq!(first.peer.ip(), LOCAL4);

    // A name with no pin fails closed and never reaches the network.
    let err = fetch(
        &scan,
        &origin(true, "other.test", port, &[]),
        "/",
        None,
        5 * SECOND,
    )
    .await
    .expect_err("unpinned name must fail");
    assert_eq!(err.kind(), "connect-other");
    assert_eq!(scan.unpinned_lookups(), 1);
    assert_eq!(
        server.accepts().len(),
        1,
        "no connection for the unpinned name"
    );
}

#[tokio::test]
async fn a_hostname_is_never_resolved_through_system_dns() {
    // `localhost` resolves on every machine. Without a pin it must still fail closed.
    let server = RawServer::start(Behaviour::Static(ok_response())).await;
    let scan = plain_scan();
    let err = fetch(
        &scan,
        &origin(false, "localhost", server.addr.port(), &[]),
        "/",
        None,
        5 * SECOND,
    )
    .await
    .expect_err("localhost is not pinned");
    assert_eq!(err.kind(), "connect-other");
    assert!(server.accepts().is_empty());
}

#[tokio::test]
async fn pin_entries_are_counted_and_removed_when_the_scan_ends() {
    let server = RawServer::start(Behaviour::Static(ok_response())).await;
    let transport = plain_transport();
    assert_eq!(transport.pin_entries(), 0);
    let scan = transport.begin_scan();
    let o = origin(false, "gpu1.test", server.addr.port(), &[LOCAL4]);
    fetch(&scan, &o, "/", None, 5 * SECOND).await.expect("ok");
    assert_eq!(transport.pin_entries(), 1);
    // Fetching again re-pins the same name without growing the map.
    fetch(&scan, &o, "/", None, 5 * SECOND).await.expect("ok");
    assert_eq!(transport.pin_entries(), 1);
    // IP literals are not pinned.
    fetch(
        &scan,
        &ip_origin(false, server.addr.port()),
        "/",
        None,
        5 * SECOND,
    )
    .await
    .expect("ok");
    assert_eq!(transport.pin_entries(), 1);
    scan.end();
    assert_eq!(
        transport.pin_entries(),
        0,
        "the pin map is empty after the scan"
    );

    // Dropping a scan without calling `end` clears it too.
    let dropped = transport.begin_scan();
    fetch(&dropped, &o, "/", None, 5 * SECOND)
        .await
        .expect("ok");
    assert_eq!(transport.pin_entries(), 1);
    drop(dropped);
    assert_eq!(transport.pin_entries(), 0);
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

    let a = transport.begin_scan();
    let oa = origin(false, "gpu1.test", port, &[LOCAL4]);
    for _ in 0..2 {
        fetch(&a, &oa, "/", None, 5 * SECOND).await.expect("scan A");
        settle().await;
    }
    a.end();
    assert_eq!(transport.pin_entries(), 0, "pin map empty after scan A");

    let b = transport.begin_scan();
    let ob = origin(false, "gpu1.test", port, &[LOCAL6]);
    fetch(&b, &ob, "/", None, 5 * SECOND).await.expect("scan B");
    b.end();

    // Pool check-in is asynchronous, so scan A may open one or two connections; what must hold is
    // that every request landed on its own scan's pin and scan B never touched scan A's listener.
    assert!((1..=2).contains(&s4.accepts().len()), "scan A accepts");
    assert_eq!(s4.requests().len(), 2, "scan A requests only on its pin");
    assert_eq!(s6.accepts().len(), 1, "scan B opened its own connection");
    assert_eq!(s6.requests().len(), 1);
    assert!(
        s4.accepts().iter().all(|p| p.ip() == LOCAL4)
            && s6.accepts().iter().all(|p| p.ip() == LOCAL6),
        "every connection came from the matching loopback family"
    );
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
    let oa = origin(false, "gpu1.test", port, &[LOCAL4]);
    let ob = origin(false, "gpu1.test", port, &[LOCAL6]);

    let a = transport.begin_scan();
    let b = transport.begin_scan();
    for _ in 0..3 {
        // One name, two scans, two different pins: each scan gets its own entry.
        let (ra, rb) = tokio::join!(
            fetch(&a, &oa, "/", None, 5 * SECOND),
            fetch(&b, &ob, "/", None, 5 * SECOND)
        );
        ra.expect("scan A");
        rb.expect("scan B");
        settle().await;
    }
    assert_eq!(transport.pin_entries(), 2);
    a.end();
    b.end();
    // Each listener serves exactly its own scan's three requests; a shared pool would move requests
    // across listeners. Connection counts are bounded, not exact, because check-in is asynchronous.
    assert_eq!(s4.requests().len(), 3);
    assert_eq!(s6.requests().len(), 3);
    assert!((1..=3).contains(&s4.accepts().len()));
    assert!((1..=3).contains(&s6.accepts().len()));
    assert_eq!(transport.pin_entries(), 0, "pin map empty after both scans");
}

/// Several endpoints can share one name with different pin sets (one name resolving to two
/// addresses, each scanned as its own endpoint). The pool is keyed by name and port, so each pin set
/// gets its own client: with the pool warmed on the first listener, a request for the other set still
/// lands on the other listener, and the first keeps being served by its own.
#[tokio::test]
async fn endpoints_sharing_a_name_with_different_pins_each_reach_their_own_address() {
    let Some((l4, l6)) = dual_listeners().await else {
        eprintln!("SKIP shared name: no IPv6 loopback");
        return;
    };
    let port = l4.local_addr().expect("addr").port();
    let s4 = RawServer::start_on(l4, Behaviour::Static(ok_response()));
    let s6 = RawServer::start_on(l6, Behaviour::Static(ok_response()));
    let transport = plain_transport();
    let scan = transport.begin_scan();
    let first = origin(false, "gpu1.test", port, &[LOCAL4]);
    let other = origin(false, "gpu1.test", port, &[LOCAL6]);

    // Warm the pool on the first listener, then switch.
    for _ in 0..2 {
        fetch(&scan, &first, "/", None, 5 * SECOND)
            .await
            .expect("first");
        settle().await;
    }
    for _ in 0..2 {
        fetch(&scan, &other, "/", None, 5 * SECOND)
            .await
            .expect("other");
        settle().await;
    }
    fetch(&scan, &first, "/", None, 5 * SECOND)
        .await
        .expect("first again");
    assert_eq!(s4.requests().len(), 3, "the first pin served its requests");
    assert_eq!(s6.requests().len(), 2, "the second pin served its own");
    assert!(s4.accepts().iter().all(|p| p.ip() == LOCAL4));
    assert!(s6.accepts().iter().all(|p| p.ip() == LOCAL6));
    assert_eq!(scan.client_count(), 2, "one client per pin set");
    assert_eq!(transport.pin_entries(), 2);
    scan.end();
    assert_eq!(transport.pin_entries(), 0, "no pin entry outlives the scan");
}

/// The same, with the two endpoints in flight at once, repeated so a shared pool would show.
#[tokio::test]
async fn concurrent_endpoints_sharing_a_name_each_reach_their_own_address() {
    let Some((l4, l6)) = dual_listeners().await else {
        eprintln!("SKIP shared name: no IPv6 loopback");
        return;
    };
    let port = l4.local_addr().expect("addr").port();
    let s4 = RawServer::start_on(l4, Behaviour::Static(ok_response()));
    let s6 = RawServer::start_on(l6, Behaviour::Static(ok_response()));
    let transport = plain_transport();
    let scan = transport.begin_scan();
    let oa = origin(false, "gpu1.test", port, &[LOCAL4]);
    let ob = origin(false, "gpu1.test", port, &[LOCAL6]);
    for _ in 0..3 {
        let (ra, rb) = tokio::join!(
            fetch(&scan, &oa, "/", None, 5 * SECOND),
            fetch(&scan, &ob, "/", None, 5 * SECOND)
        );
        ra.expect("v4 endpoint");
        rb.expect("v6 endpoint");
        settle().await;
    }
    assert_eq!(s4.requests().len(), 3);
    assert_eq!(s6.requests().len(), 3);
    assert!(s4.accepts().iter().all(|p| p.ip() == LOCAL4));
    assert!(s6.accepts().iter().all(|p| p.ip() == LOCAL6));
    assert_eq!(scan.client_count(), 2);
    drop(scan);
    assert_eq!(
        transport.pin_entries(),
        0,
        "dropping the scan clears the pins"
    );
}

/// The same set in a different order, case or with duplicates is the same client.
#[tokio::test]
async fn the_same_pin_set_in_any_order_reuses_one_client() {
    let server = RawServer::start(Behaviour::Static(ok_response())).await;
    let port = server.addr.port();
    let scan = plain_scan();
    for (host, pins) in [
        ("gpu1.test", vec![LOCAL4, LOCAL6]),
        ("GPU1.test", vec![LOCAL6, LOCAL4, LOCAL6]),
        ("gpu1.TEST", vec![LOCAL4, LOCAL6, LOCAL4]),
    ] {
        fetch(
            &scan,
            &origin(false, host, port, &pins),
            "/",
            None,
            5 * SECOND,
        )
        .await
        .expect("fetch");
        assert_eq!(scan.client_count(), 1, "{host} {pins:?}");
    }
    // A different set, or a different name, is a new client.
    fetch(
        &scan,
        &origin(false, "gpu1.test", port, &[LOCAL4]),
        "/",
        None,
        5 * SECOND,
    )
    .await
    .expect("subset");
    fetch(
        &scan,
        &origin(false, "gpu2.test", port, &[LOCAL4, LOCAL6]),
        "/",
        None,
        5 * SECOND,
    )
    .await
    .expect("other name");
    assert_eq!(scan.client_count(), 3);
}

/// Follow-up #97: a sweep over a /16 must not build one reqwest client per address.
#[test]
fn ip_literal_origins_share_one_client() {
    let scan = plain_scan();
    for host in [
        "10.0.0.1",
        "10.0.0.2",
        "192.168.1.9",
        "::1",
        "[::1]",
        "fe80::1",
    ] {
        scan.client_for(&origin(false, host, 80, &[]))
            .expect("client");
        scan.client_for(&origin(true, host, 443, &[LOCAL4]))
            .expect("client");
    }
    assert_eq!(scan.client_count(), 1);
    // A hostname still gets its own.
    scan.client_for(&origin(false, "gpu1.test", 80, &[LOCAL4]))
        .expect("client");
    assert_eq!(scan.client_count(), 2);
}

// ---- Property 2: connect + response <= request timeout ----

#[tokio::test]
async fn p2_total_timeout_bounds_connect_and_response() {
    let server = RawServer::start(Behaviour::AcceptNeverAnswer).await;
    let scan = plain_scan();
    let started = Instant::now();
    let err = fetch(
        &scan,
        &ip_origin(false, server.addr.port()),
        "/",
        None,
        Duration::from_millis(300),
    )
    .await
    .expect_err("must time out");
    let elapsed = started.elapsed();
    assert_eq!(err.kind(), "timeout");
    assert!(
        // Real sockets, wall clock: a loaded runner needs room above the 300 ms timeout, and a
        // wait that ignored the timeout would take seconds.
        elapsed >= Duration::from_millis(250) && elapsed < Duration::from_millis(3000),
        "took {elapsed:?}"
    );
}

/// The per-request timeout is a total from the start of connecting, so connect, TLS handshake and
/// response share one budget. A server that accepts TCP and never answers the ClientHello stalls the
/// handshake phase. A true blackhole connect (SYN dropped) needs a non-routable address, which tests
/// may not use; that phase is covered by design: the client connect timeout is `connect_timeout.max`
/// and the same request timeout wraps the whole connect.
#[tokio::test]
async fn p2_total_timeout_covers_the_tls_handshake_phase() {
    let server = RawServer::start(Behaviour::AcceptNeverAnswer).await;
    let scan = plain_scan();
    let started = Instant::now();
    let err = fetch(
        &scan,
        &ip_origin(true, server.addr.port()),
        "/",
        None,
        Duration::from_millis(300),
    )
    .await
    .expect_err("handshake never completes");
    let elapsed = started.elapsed();
    assert_eq!(server.accepts().len(), 1, "TCP connect did succeed");
    assert!(
        matches!(err.kind(), "timeout" | "connect-timed-out"),
        "got {err:?}"
    );
    assert!(
        // Real sockets, wall clock: a loaded runner needs room above the 300 ms timeout, and a
        // wait that ignored the timeout would take seconds.
        elapsed >= Duration::from_millis(250) && elapsed < Duration::from_millis(3000),
        "took {elapsed:?}"
    );
}

#[tokio::test]
async fn p2_total_timeout_covers_a_drip_fed_body() {
    let server = RawServer::start(Behaviour::DripFeed {
        delay: Duration::from_millis(60),
    })
    .await;
    let scan = plain_scan();
    let started = Instant::now();
    let err = fetch(
        &scan,
        &ip_origin(false, server.addr.port()),
        "/",
        None,
        Duration::from_millis(400),
    )
    .await
    .expect_err("must time out");
    assert_eq!(err.kind(), "timeout");
    assert!(started.elapsed() < Duration::from_millis(4000));
}

// ---- Property 4: manual redirects ----

fn redirect(location: &str) -> Vec<u8> {
    http_response("302 Found", &[("Location", location)], b"")
}

/// Serves a 302 whose `Location` is built from the server's own port, so every variant differs from
/// the request origin in exactly the property under test and is not refused merely for its port.
async fn redirect_outcome(
    location_for: impl FnOnce(u16) -> String,
) -> (Result<u16, &'static str>, usize) {
    let listener = TcpListener::bind((LOCAL4, 0)).await.expect("bind");
    let port = listener.local_addr().expect("addr").port();
    let location = location_for(port);
    let server = RawServer::start_on(
        listener,
        Behaviour::Sequence(vec![redirect(&location), ok_response()]),
    );
    let scan = plain_scan();
    let got = fetch(
        &scan,
        &ip_origin(false, server.addr.port()),
        "/start",
        None,
        5 * SECOND,
    )
    .await;
    (outcome(&got), server.requests().len())
}

#[tokio::test]
async fn p4_relative_redirect_is_followed_when_anonymous() {
    let (got, requests) = redirect_outcome(|_| "/next".to_owned()).await;
    assert_eq!(got, Ok(200));
    assert_eq!(requests, 2);
}

#[tokio::test]
async fn p4_same_origin_absolute_and_protocol_relative_locations_are_followed() {
    // Control for the refusal cases below: these differ from the origin in nothing but spelling.
    for build in [
        (|p: u16| format!("http://127.0.0.1:{p}/next")) as fn(u16) -> String,
        |p| format!("//127.0.0.1:{p}/next"),
    ] {
        let (got, requests) = redirect_outcome(build).await;
        assert_eq!(got, Ok(200));
        assert_eq!(requests, 2);
    }
}

#[tokio::test]
async fn p4_location_variants_are_refused() {
    // Each variant uses the server's real port, so it is refused only for the stated reason.
    type Build = fn(u16) -> String;
    let variants: [(&str, Build); 5] = [
        ("userinfo user:pw", |p| {
            format!("http://user:pw@127.0.0.1:{p}/x")
        }),
        ("userinfo user only", |p| {
            format!("http://user@127.0.0.1:{p}/x")
        }),
        ("scheme upgrade", |p| format!("https://127.0.0.1:{p}/x")),
        ("different host", |p| format!("http://localhost:{p}/x")),
        ("protocol-relative other host", |p| {
            format!("//evil.test:{p}/x")
        }),
    ];
    for (name, build) in variants {
        let (got, requests) = redirect_outcome(build).await;
        assert_eq!(got, Err("redirect"), "variant {name}");
        assert_eq!(requests, 1, "variant {name} must not be followed");
    }
}

#[tokio::test]
async fn p4_same_host_different_port_is_refused() {
    let other = RawServer::start(Behaviour::Static(ok_response())).await;
    let other_port = other.addr.port();
    let (got, _) = redirect_outcome(move |_| format!("http://127.0.0.1:{other_port}/x")).await;
    assert_eq!(got, Err("redirect"));
    assert!(
        other.accepts().is_empty(),
        "the other port was never contacted"
    );
}

#[tokio::test]
async fn p4_only_followable_statuses_with_location_are_redirects() {
    // 304 and friends, and a followable status without Location, come back as plain responses.
    for (status, code, headers) in [
        ("304 Not Modified", 304, vec![("Location", "/next")]),
        ("300 Multiple Choices", 300, vec![("Location", "/next")]),
        ("305 Use Proxy", 305, vec![("Location", "/next")]),
        ("302 Found", 302, vec![]),
        ("304 Not Modified", 304, vec![]),
    ] {
        let server =
            RawServer::start(Behaviour::Static(http_response(status, &headers, b""))).await;
        let scan = plain_scan();
        let got = fetch(
            &scan,
            &ip_origin(false, server.addr.port()),
            "/",
            None,
            5 * SECOND,
        )
        .await
        .unwrap_or_else(|e| panic!("{status} {headers:?} must not be an error: {e}"));
        assert_eq!(got.status, code);
        assert_eq!(server.requests().len(), 1, "{status} must not be followed");
    }
}

#[tokio::test]
async fn p4_all_five_followable_statuses_are_followed() {
    for code in [
        "301 Moved Permanently",
        "302 Found",
        "303 See Other",
        "307 Temporary Redirect",
        "308 Permanent Redirect",
    ] {
        let server = RawServer::start(Behaviour::Sequence(vec![
            http_response(code, &[("Location", "/next")], b""),
            ok_response(),
        ]))
        .await;
        let scan = plain_scan();
        let got = fetch(
            &scan,
            &ip_origin(false, server.addr.port()),
            "/",
            None,
            5 * SECOND,
        )
        .await
        .expect(code);
        assert_eq!(got.status, 200, "{code}");
        assert_eq!(server.requests().len(), 2, "{code}");
    }
}

#[tokio::test]
async fn p4_more_than_three_hops_is_refused() {
    let server = RawServer::start(Behaviour::Static(redirect("/loop"))).await;
    let scan = plain_scan();
    let err = fetch(
        &scan,
        &ip_origin(false, server.addr.port()),
        "/loop",
        None,
        5 * SECOND,
    )
    .await
    .expect_err("loop");
    assert_eq!(err.kind(), "redirect");
    assert_eq!(
        server.requests().len(),
        4,
        "the original request plus three followed hops"
    );
}

#[tokio::test]
async fn p4_authenticated_request_never_follows_a_redirect_and_sends_its_header() {
    let server =
        RawServer::start(Behaviour::Sequence(vec![redirect("/next"), ok_response()])).await;
    let scan = plain_scan();
    let cred = Credential::bearer("tok");
    let got = fetch(
        &scan,
        &ip_origin(false, server.addr.port()),
        "/start",
        Some(&cred),
        5 * SECOND,
    )
    .await
    .expect("3xx is returned, not an error");
    assert_eq!(got.status, 302);
    let requests = server.requests();
    assert_eq!(requests.len(), 1);
    assert!(
        requests
            .iter()
            .all(|r| r.to_ascii_lowercase().contains("authorization: bearer tok"))
    );
}

#[tokio::test]
async fn a_custom_header_credential_is_sent_under_its_own_name() {
    let server = RawServer::start(Behaviour::Static(ok_response())).await;
    let scan = plain_scan();
    let cred = Credential::header("X-Api-Key", "k123").expect("header");
    fetch(
        &scan,
        &ip_origin(false, server.addr.port()),
        "/",
        Some(&cred),
        5 * SECOND,
    )
    .await
    .expect("ok");
    let head = server.requests().remove(0).to_ascii_lowercase();
    assert!(head.contains("x-api-key: k123"), "{head}");
    assert!(!head.contains("authorization"), "{head}");
}

#[tokio::test]
async fn p4_https_to_http_downgrade_is_refused() {
    let pki = TestPki::new();
    let leaf = pki.issue(&["gpu1.test"]);
    // The Location uses the server's real port: it differs from the origin only in scheme.
    let listener = TcpListener::bind((LOCAL4, 0)).await.expect("bind");
    let port = listener.local_addr().expect("addr").port();
    let server = TlsServer::start_on(
        listener,
        &leaf,
        redirect(&format!("http://gpu1.test:{port}/x")),
    );
    let transport = HttpTransport::new(
        &TrustMode::WebpkiPlusCustom(vec![pki.root_der()]),
        settings(),
    )
    .expect("transport");
    let scan = transport.begin_scan();
    let err = fetch(
        &scan,
        &origin(true, "gpu1.test", port, &[LOCAL4]),
        "/",
        None,
        5 * SECOND,
    )
    .await
    .expect_err("downgrade");
    assert_eq!(err.kind(), "redirect");
    assert_eq!(server.requests().len(), 1);
}

#[tokio::test]
async fn a_post_is_sent_as_json_and_never_follows_a_redirect() {
    let server =
        RawServer::start(Behaviour::Sequence(vec![redirect("/next"), ok_response()])).await;
    let scan = plain_scan();
    let req = RequestSpec {
        method: Method::PostJson,
        path: "/api/show".to_owned(),
        body: Some(br#"{"model":"m"}"#.to_vec()),
    };
    let got = scan
        .fetch(
            &ip_origin(false, server.addr.port()),
            &req,
            BodyClass::Enrich,
            None,
            5 * SECOND,
        )
        .await
        .expect("3xx is returned");
    assert_eq!(got.status, 302);
    let requests = server.requests();
    assert_eq!(requests.len(), 1);
    let head = requests.concat().to_ascii_lowercase();
    assert!(head.starts_with("post /api/show "), "{head}");
    assert!(head.contains("content-type: application/json"), "{head}");
}

#[tokio::test]
async fn a_path_without_a_leading_slash_is_refused_before_any_connection() {
    let server = RawServer::start(Behaviour::Static(ok_response())).await;
    let scan = plain_scan();
    for path in ["v1/models", "@evil.test/x", ""] {
        let err = fetch(
            &scan,
            &ip_origin(false, server.addr.port()),
            path,
            None,
            SECOND,
        )
        .await
        .expect_err(path);
        assert_eq!(err.kind(), "other", "{path:?}");
    }
    assert!(server.accepts().is_empty());
}

#[tokio::test]
async fn an_ipv6_literal_origin_is_bracketed() {
    let Ok(listener) = TcpListener::bind((LOCAL6, 0)).await else {
        eprintln!("SKIP: no IPv6 loopback");
        return;
    };
    let server = RawServer::start_on(listener, Behaviour::Static(ok_response()));
    let scan = plain_scan();
    let o = origin(false, "::1", server.addr.port(), &[]);
    let got = fetch(&scan, &o, "/", None, 5 * SECOND).await.expect("ok");
    assert_eq!(got.status, 200);
}

// ---- Property 5: streaming body cap, identity encoding ----

#[tokio::test]
async fn p5_content_length_over_cap_aborts_early() {
    let server = RawServer::start(Behaviour::HugeContentLengthHeadersOnly).await;
    let scan = plain_scan().with_caps(1024, 1024);
    let started = Instant::now();
    let err = fetch(
        &scan,
        &ip_origin(false, server.addr.port()),
        "/",
        None,
        5 * SECOND,
    )
    .await
    .expect_err("too large");
    assert_eq!(err.kind(), "body-too-large");
    assert!(
        started.elapsed() < 2 * SECOND,
        "aborted on the header, did not wait for the body"
    );
}

#[tokio::test]
async fn p5_streamed_body_over_cap_aborts_while_streaming() {
    let server = RawServer::start(Behaviour::EndlessChunked).await;
    let scan = plain_scan().with_caps(4096, 4096);
    let started = Instant::now();
    let err = fetch(
        &scan,
        &ip_origin(false, server.addr.port()),
        "/",
        None,
        5 * SECOND,
    )
    .await
    .expect_err("too large");
    assert_eq!(err.kind(), "body-too-large");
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
    let scan = plain_scan().with_caps(10, 10);
    let got = fetch(
        &scan,
        &ip_origin(false, server.addr.port()),
        "/",
        None,
        5 * SECOND,
    )
    .await
    .expect("fits exactly");
    assert_eq!(*got.body, ParsedBody::Text("0123456789".to_owned()));
    let head = server.requests().remove(0).to_ascii_lowercase();
    assert!(
        head.contains("accept-encoding: identity"),
        "request was: {head}"
    );
    assert!(!head.contains("gzip") && !head.contains("deflate"));
    assert!(head.contains("user-agent: llm-discovery/"), "{head}");
}

#[tokio::test]
async fn the_body_class_selects_the_cap() {
    let body = vec![b'x'; 2000];
    let server = RawServer::start(Behaviour::Static(http_response("200 OK", &[], &body))).await;
    let scan = plain_scan().with_caps(1000, 4000);
    let o = ip_origin(false, server.addr.port());
    let small = scan
        .fetch(&o, &get("/"), BodyClass::Fingerprint, None, 5 * SECOND)
        .await
        .expect_err("over the fingerprint cap");
    assert_eq!(small.kind(), "body-too-large");
    for class in [BodyClass::List, BodyClass::Enrich] {
        let ok = scan
            .fetch(&o, &get("/"), class, None, 5 * SECOND)
            .await
            .expect("under the list cap");
        assert_eq!(ok.status, 200);
    }
}

// ---- Bodies and headers ----

async fn body_of(raw_body: &[u8], scan: ScanTransport) -> Result<ParsedBody, FetchError> {
    let server = RawServer::start(Behaviour::Static(http_response("200 OK", &[], raw_body))).await;
    fetch(
        &scan,
        &ip_origin(false, server.addr.port()),
        "/",
        None,
        5 * SECOND,
    )
    .await
    .map(|f| (*f.body).clone())
}

#[tokio::test]
async fn bodies_are_parsed_once_into_empty_text_or_json() {
    assert_eq!(body_of(b"", plain_scan()).await.unwrap(), ParsedBody::Empty);
    assert_eq!(
        body_of(b"plain words", plain_scan()).await.unwrap(),
        ParsedBody::Text("plain words".into())
    );
    assert_eq!(
        body_of(br#" {"data":[{"id":"m"}]} "#, plain_scan())
            .await
            .unwrap(),
        ParsedBody::Json(serde_json::json!({"data":[{"id":"m"}]}))
    );
    assert_eq!(
        body_of(b"[1,2]", plain_scan()).await.unwrap(),
        ParsedBody::Json(serde_json::json!([1, 2]))
    );
    // A JSON string is a document too: LiteLLM and SGLang answer with one. Bare literals stay text.
    assert_eq!(
        body_of(br#""I'm alive!""#, plain_scan()).await.unwrap(),
        ParsedBody::Json(serde_json::json!("I'm alive!"))
    );
    assert_eq!(
        body_of(b"\"unterminated", plain_scan()).await.unwrap(),
        ParsedBody::Text("\"unterminated".into())
    );
    assert_eq!(
        body_of(b"true", plain_scan()).await.unwrap(),
        ParsedBody::Text("true".into())
    );
    // Broken JSON, and JSON nested past 128 levels, stay text and never overflow the stack.
    assert_eq!(
        body_of(b"{\"a\":", plain_scan()).await.unwrap(),
        ParsedBody::Text("{\"a\":".into())
    );
    let deep = format!("{}{}", "[".repeat(5000), "]".repeat(5000));
    assert!(matches!(
        body_of(deep.as_bytes(), plain_scan()).await.unwrap(),
        ParsedBody::Text(_)
    ));
    // Bytes that are not UTF-8 are kept lossily.
    assert!(matches!(
        body_of(&[0xff, 0xfe, b'a'], plain_scan()).await.unwrap(),
        ParsedBody::Text(t) if t.ends_with('a')
    ));
}

#[tokio::test]
async fn deeply_nested_json_of_every_shape_stays_text_and_never_crashes() {
    // RUSTSEC-2026-0650: nesting past the depth limit could overflow the stack when parsed into a
    // Value. Objects, arrays and mixes of the two, at and far past the limit, must all come back as
    // text through the real parse path.
    let nest =
        |open: &str, close: &str, n: usize| format!("{}1{}", open.repeat(n), close.repeat(n));
    let shapes = [
        ("[", "]"),
        ("{\"a\":", "}"),
        ("[{\"a\":", "}]"),
        ("{\"a\":[", "]}"),
    ];
    for (open, close) in shapes {
        for n in [200, 5000, 100_000] {
            let body = nest(open, close, n);
            let parsed = body_of(body.as_bytes(), plain_scan()).await;
            assert!(
                matches!(parsed, Ok(ParsedBody::Text(_)) | Err(_)),
                "{open} x {n}: parsed as JSON"
            );
        }
    }
    // Within the limit it is still JSON.
    let shallow = nest("[", "]", 100);
    assert!(matches!(
        body_of(shallow.as_bytes(), plain_scan()).await.unwrap(),
        ParsedBody::Json(_)
    ));
}

#[tokio::test]
async fn a_four_mib_array_of_zeros_cannot_fit_the_memory_budget() {
    let mut body = vec![b'['];
    while body.len() < 4 * 1024 * 1024 - 1 {
        body.extend_from_slice(b"0,");
    }
    body.push(b']');
    let budget = MemoryBudget::new(64 * 1024 * 1024);
    let err = body_of(&body, plain_scan().with_memory_budget(budget.clone()))
        .await
        .expect_err("cannot fit");
    assert_eq!(err.kind(), "body-too-large");
    // The same body is fine without a budget (it is only the parse charge that is too large).
    assert!(
        body_of(&body, plain_scan().with_caps(8 << 20, 8 << 20))
            .await
            .is_ok()
    );
    // And a small JSON body passes the budget.
    assert!(
        body_of(b"{\"a\":1}", plain_scan().with_memory_budget(budget))
            .await
            .is_ok()
    );
}

#[tokio::test]
async fn a_parsed_body_is_charged_until_its_response_is_dropped() {
    let budget = MemoryBudget::new(1024 * 1024);
    let total = budget.total_bytes();
    let scan = plain_scan().with_memory_budget(budget.clone());
    let body = br#"{"a":[1,2,3],"b":"text"}"#;
    let server = RawServer::start(Behaviour::Static(http_response("200 OK", &[], body))).await;
    let origin = ip_origin(false, server.addr.port());

    let first = fetch(&scan, &origin, "/", None, 5 * SECOND).await.unwrap();
    let charged = total - budget.available_bytes();
    assert!(charged > 0, "the body is charged while it is alive");
    // A clone shares the one charge, and the last drop releases it.
    let second = first.clone();
    drop(first);
    assert_eq!(total - budget.available_bytes(), charged);
    drop(second);
    assert_eq!(budget.available_bytes(), total);
    // While the body was parsed the raw bytes were charged as well.
    assert!(budget.peak_charged_bytes() >= charged);

    // An empty body costs nothing.
    let empty = RawServer::start(Behaviour::Static(http_response("200 OK", &[], b""))).await;
    let r = fetch(
        &scan,
        &ip_origin(false, empty.addr.port()),
        "/",
        None,
        5 * SECOND,
    )
    .await
    .unwrap();
    assert!(r.charge.is_none());
}

#[tokio::test]
async fn a_full_budget_refuses_the_next_body_at_once_instead_of_waiting() {
    let budget = MemoryBudget::new(64 * 1024);
    let hold = budget.try_charge(budget.total_bytes()).expect("all of it");
    let scan = plain_scan().with_memory_budget(budget.clone());
    let server = RawServer::start(Behaviour::Static(http_response(
        "200 OK",
        &[],
        br#"{"a":1}"#,
    )))
    .await;
    let origin = ip_origin(false, server.addr.port());
    let started = Instant::now();
    let err = fetch(&scan, &origin, "/", None, 30 * SECOND)
        .await
        .expect_err("no room for the body");
    assert_eq!(err.kind(), "budget-exhausted", "{err:?}");
    assert!(started.elapsed() < 5 * SECOND, "it did not wait for room");
    // Once room appears, the same fetch succeeds.
    drop(hold);
    assert!(fetch(&scan, &origin, "/", None, 5 * SECOND).await.is_ok());
}

#[tokio::test]
async fn two_fetches_each_holding_a_body_and_asking_for_another_both_fail_promptly() {
    use crate::pipeline::limits::BYTES_PER_UNIT;

    // Room for exactly two small bodies (plain text, so there is no second charge for a parsed form).
    // Each task keeps the response it already has (and so its
    // charge) and asks for a second one: with a blocking charge they would wait on each other.
    let budget = MemoryBudget::new(2 * BYTES_PER_UNIT);
    let scan = Arc::new(plain_scan().with_memory_budget(budget.clone()));
    let server = RawServer::start(Behaviour::Static(http_response(
        "200 OK",
        &[],
        b"plain text",
    )))
    .await;
    let origin = ip_origin(false, server.addr.port());
    let gates = Arc::new((Barrier::new(2), Barrier::new(2)));

    let task = |scan: Arc<ScanTransport>, origin: Origin, gates: Arc<(Barrier, Barrier)>| async move {
        let held = fetch(&scan, &origin, "/", None, 30 * SECOND).await.unwrap();
        // Both tasks hold their first body before either asks for the second...
        gates.0.wait().await;
        let second = fetch(&scan, &origin, "/", None, 30 * SECOND).await;
        // ...and neither lets go of it until both second requests have been answered.
        gates.1.wait().await;
        drop(held);
        second.map(|_| ()).map_err(|e| e.kind())
    };
    let started = Instant::now();
    let (a, b) = tokio::time::timeout(5 * SECOND, async {
        tokio::join!(
            task(Arc::clone(&scan), origin.clone(), Arc::clone(&gates)),
            task(Arc::clone(&scan), origin.clone(), Arc::clone(&gates))
        )
    })
    .await
    .expect("neither task waits on the other");
    assert!(started.elapsed() < 5 * SECOND);
    // Both budgets units were held by the first bodies, so both second fetches are refused, and
    // as resource pressure, never as a timeout.
    assert_eq!([a, b], [Err("budget-exhausted"), Err("budget-exhausted")]);
    assert_eq!(budget.available_bytes(), budget.total_bytes());
}

#[tokio::test]
async fn a_declared_body_is_charged_before_its_first_byte_arrives() {
    // The server promises 1 MiB and sends none of it. The budget must already be charged for it,
    // otherwise many such servers could each hold a megabyte that the budget never saw.
    let budget = MemoryBudget::new(4 * 1024 * 1024);
    let scan = Arc::new(plain_scan().with_memory_budget(budget.clone()));
    let server = RawServer::start(Behaviour::DeclaredLengthHeadersOnly(1024 * 1024)).await;
    let origin = ip_origin(false, server.addr.port());
    let pending = {
        let scan = Arc::clone(&scan);
        tokio::spawn(async move {
            fetch(&scan, &origin, "/", None, 30 * SECOND)
                .await
                .map(|_| ())
        })
    };
    for _ in 0..200 {
        if budget.available_bytes() <= budget.total_bytes() - 1024 * 1024 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(
        budget.available_bytes() <= budget.total_bytes() - 1024 * 1024,
        "{} bytes free of {}",
        budget.available_bytes(),
        budget.total_bytes()
    );
    pending.abort();
    let _ = pending.await;
    assert_eq!(budget.available_bytes(), budget.total_bytes(), "released");
}

#[tokio::test]
async fn a_declared_body_that_does_not_fit_is_refused_before_it_is_read() {
    let budget = MemoryBudget::new(64 * 1024);
    let scan = plain_scan().with_memory_budget(budget.clone());
    // Fits an empty budget, not the one that is left.
    let _held = budget.try_charge(48 * 1024).unwrap();
    let server = RawServer::start(Behaviour::DeclaredLengthHeadersOnly(32 * 1024)).await;
    let started = Instant::now();
    let err = fetch(
        &scan,
        &ip_origin(false, server.addr.port()),
        "/",
        None,
        30 * SECOND,
    )
    .await
    .expect_err("refused");
    assert_eq!(err.kind(), "budget-exhausted");
    assert!(started.elapsed() < 5 * SECOND, "never waited for the body");
}

#[tokio::test]
async fn a_body_of_unknown_length_is_charged_as_it_grows_not_at_the_cap() {
    // 10 KB in chunks, no Content-Length, against a cap of 4 MiB: the charge is what arrived,
    // not the cap, so many small chunked responses do not exhaust the budget.
    let body = vec![b'a'; 10_000];
    let mut wire = Vec::new();
    for piece in body.chunks(1000) {
        wire.extend_from_slice(format!("{:x}\r\n", piece.len()).as_bytes());
        wire.extend_from_slice(piece);
        wire.extend_from_slice(b"\r\n");
    }
    wire.extend_from_slice(b"0\r\n\r\n");
    let mut raw = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n".to_vec();
    raw.extend_from_slice(&wire);
    let server = RawServer::start(Behaviour::Static(raw)).await;
    let budget = MemoryBudget::new(64 * 1024 * 1024);
    let scan = plain_scan()
        .with_caps(4 * 1024 * 1024, 4 * 1024 * 1024)
        .with_memory_budget(budget.clone());
    let got = fetch(
        &scan,
        &ip_origin(false, server.addr.port()),
        "/",
        None,
        30 * SECOND,
    )
    .await
    .unwrap();
    assert_eq!(got.charge.as_ref().unwrap().bytes(), 10_000);
    // The chunks and the joined copy were charged together for a moment, and not more.
    assert!(
        budget.peak_charged_bytes() <= 24 * 1024,
        "{}",
        budget.peak_charged_bytes()
    );
}

#[tokio::test]
async fn a_chunked_body_is_charged_while_it_is_still_in_flight() {
    // The server sends 1 KiB a millisecond and never ends. Part way through, the budget must
    // already be short by about what has arrived: the charge follows the bytes, not the end.
    let budget = MemoryBudget::new(64 * 1024 * 1024);
    let scan = plain_scan()
        .with_caps(4 * 1024 * 1024, 4 * 1024 * 1024)
        .with_memory_budget(budget.clone());
    let server = RawServer::start(Behaviour::EndlessChunked).await;
    let origin = ip_origin(false, server.addr.port());
    let call = fetch(&scan, &origin, "/", None, 30 * SECOND);
    tokio::pin!(call);
    // Timer granularity differs by platform (Windows sleeps in ~15 ms steps), so wait until enough
    // has arrived rather than for a fixed time. The body cannot finish: the server never ends it.
    let mut held = 0;
    let deadline = Instant::now() + Duration::from_secs(10);
    while held < 16 * 1024 && Instant::now() < deadline {
        tokio::select! {
            _ = &mut call => panic!("an endless body cannot finish this soon"),
            () = tokio::time::sleep(Duration::from_millis(25)) => {}
        }
        held = budget.total_bytes() - budget.available_bytes();
    }
    assert!(
        held >= 16 * 1024,
        "only {held} bytes charged while in flight"
    );
    assert!(
        held <= 1024 * 1024,
        "{held} bytes charged: more than has arrived could explain"
    );
}

#[tokio::test]
async fn an_endless_body_of_unknown_length_stops_when_the_budget_cannot_grow() {
    // The server never stops. The charge doubles with the body and is refused at the budget.
    let budget = MemoryBudget::new(512 * 1024);
    // Another fetch holds 300 KiB, so the endless body can only grow by what is left.
    let other = budget.try_charge(300 * 1024).expect("room");
    let scan = plain_scan()
        .with_caps(4 * 1024 * 1024, 4 * 1024 * 1024)
        .with_memory_budget(budget.clone());
    let server = RawServer::start(Behaviour::EndlessChunked).await;
    let err = fetch(
        &scan,
        &ip_origin(false, server.addr.port()),
        "/",
        None,
        30 * SECOND,
    )
    .await
    .expect_err("refused");
    // Only a refused growth charge can end it: if nothing were charged as chunks arrived, the body
    // would run to the 4 MiB cap and fail as body-too-large instead.
    assert_eq!(err.kind(), "budget-exhausted");
    assert!(
        budget.peak_charged_bytes() > 0,
        "chunks were charged as they arrived"
    );
    assert!(budget.peak_charged_bytes() <= 512 * 1024);
    drop(other);
    assert_eq!(budget.available_bytes(), budget.total_bytes(), "released");
}

#[tokio::test]
async fn a_slow_drip_body_is_charged_while_it_trickles_in_and_released_after() {
    // The response arrives one byte at a time. The charge is taken when the headers arrive, long
    // before the last byte, so slowness does not buy memory the budget never saw.
    let budget = MemoryBudget::new(64 * 1024);
    let scan = Arc::new(plain_scan().with_memory_budget(budget.clone()));
    let server = RawServer::start(Behaviour::DripFeed {
        delay: Duration::from_millis(5),
    })
    .await;
    let origin = ip_origin(false, server.addr.port());
    let pending = {
        let scan = Arc::clone(&scan);
        tokio::spawn(async move { fetch(&scan, &origin, "/", None, 30 * SECOND).await })
    };
    let mut seen_charged = false;
    for _ in 0..400 {
        if budget.available_bytes() < budget.total_bytes() {
            seen_charged = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    assert!(seen_charged, "charged before the body was complete");
    assert!(!pending.is_finished(), "still trickling");
    let got = pending.await.unwrap();
    drop(got);
    assert_eq!(budget.available_bytes(), budget.total_bytes(), "released");
}

#[tokio::test]
async fn text_that_is_not_utf8_is_charged_three_times_its_length() {
    // The lossy copy can triple the bytes; the raw bytes are charged too while it is made.
    let body = vec![0xFF_u8; 2000];
    let server = RawServer::start(Behaviour::Static(http_response("200 OK", &[], &body))).await;
    let origin = ip_origin(false, server.addr.port());

    let roomy = plain_scan().with_memory_budget(MemoryBudget::new(64 * 1024));
    let got = fetch(&roomy, &origin, "/", None, 30 * SECOND)
        .await
        .unwrap();
    assert_eq!(got.charge.as_ref().unwrap().bytes(), 6000);

    // The raw bytes and their lossy copy (8000 in all) fit an empty budget of 10 KiB, but not once 4 KiB of it is taken: the
    // raw bytes were read, the lossy copy cannot be paid for, and that is pressure, not size.
    let budget = MemoryBudget::new(10 * 1024);
    let _taken = budget.try_charge(4 * 1024).unwrap();
    let tight = plain_scan().with_memory_budget(budget);
    let err = fetch(&tight, &origin, "/", None, 30 * SECOND)
        .await
        .expect_err("refused");
    assert_eq!(err.kind(), "budget-exhausted");
}

#[tokio::test]
async fn valid_text_is_charged_its_length_and_json_its_parse_charge() {
    let json = br#"{"a":[1,2]}"#;
    let server = RawServer::start(Behaviour::Static(http_response("200 OK", &[], json))).await;
    let scan = plain_scan().with_memory_budget(MemoryBudget::new(64 * 1024));
    let got = fetch(
        &scan,
        &ip_origin(false, server.addr.port()),
        "/",
        None,
        30 * SECOND,
    )
    .await
    .unwrap();
    assert_eq!(
        got.charge.as_ref().unwrap().bytes(),
        crate::pipeline::limits::parse_charge(json)
    );
    let text = RawServer::start(Behaviour::Static(http_response("200 OK", &[], b"plain"))).await;
    let got = fetch(
        &scan,
        &ip_origin(false, text.addr.port()),
        "/",
        None,
        30 * SECOND,
    )
    .await
    .unwrap();
    assert_eq!(got.charge.as_ref().unwrap().bytes(), 5);
}

#[tokio::test]
async fn response_headers_are_lowercased_sanitized_and_bounded() {
    let mut headers = vec![
        // A tab is a legal header byte and a Cc character, so it is the one that reaches the sanitizer.
        ("Server", "ollama\tx"),
        ("X-Mixed-CASE", "v"),
        ("Content-Type", "application/json"),
    ];
    let names: Vec<String> = (0..70).map(|i| format!("X-H{i:03}")).collect();
    for n in &names {
        headers.push((n.as_str(), "1"));
    }
    let server = RawServer::start(Behaviour::Static(http_response("200 OK", &headers, b""))).await;
    let got = fetch(
        &plain_scan(),
        &ip_origin(false, server.addr.port()),
        "/",
        None,
        5 * SECOND,
    )
    .await
    .expect("ok");
    assert!(got.headers.len() <= 64, "{}", got.headers.len());
    assert!(
        got.headers
            .iter()
            .all(|(k, _)| *k == k.to_ascii_lowercase())
    );
    let find = |k: &str| {
        got.headers
            .iter()
            .find(|(n, _)| n == k)
            .map(|(_, v)| v.clone())
    };
    assert_eq!(find("server").as_deref(), Some("ollamax"));
    assert_eq!(find("x-mixed-case").as_deref(), Some("v"));
    assert_eq!(find("content-type").as_deref(), Some("application/json"));
}

// ---- Property 6: EMFILE ----

#[test]
fn emfile_backoff_is_jittered_between_50_and_200_ms() {
    let samples: Vec<Duration> = (0..200).map(|_| emfile_backoff()).collect();
    assert!(
        samples
            .iter()
            .all(|d| *d >= Duration::from_millis(50) && *d <= Duration::from_millis(200))
    );
    let first = samples.first().copied();
    assert!(samples.iter().any(|d| Some(*d) != first), "no jitter");
}

/// Fails with `Emfile` a fixed number of times, then answers.
struct FlakyFds {
    left: Mutex<u32>,
}

impl Transport for FlakyFds {
    fn fetch<'a>(
        &'a self,
        _origin: &'a Origin,
        _req: &'a RequestSpec,
        _class: BodyClass,
        _auth: Option<&'a Credential>,
        _timeout: Duration,
    ) -> FetchFuture<'a> {
        Box::pin(async move {
            {
                let mut left = self.left.lock().expect("lock");
                if *left > 0 {
                    *left -= 1;
                    return Err(FetchError::Emfile);
                }
            }
            Ok(Fetched {
                status: 200,
                headers: Vec::new(),
                body: Arc::new(ParsedBody::Empty),
                charge: None,
                tls: TlsStatus::None,
            })
        })
    }
}

#[tokio::test]
async fn emfile_is_retried_after_a_backoff_and_counted() {
    let t = FlakyFds {
        left: Mutex::new(2),
    };
    let (got, emfiles) = fetch_retrying_emfile(
        &t,
        &ip_origin(false, 1),
        &get("/"),
        BodyClass::Fingerprint,
        None,
        SECOND,
        Instant::now() + 5 * SECOND,
    )
    .await;
    assert_eq!(got.expect("third try succeeds").status, 200);
    assert_eq!(emfiles, 2);
}

#[tokio::test]
async fn emfile_retries_never_outlive_the_deadline() {
    let t = FlakyFds {
        left: Mutex::new(u32::MAX),
    };
    let started = Instant::now();
    let (got, emfiles) = fetch_retrying_emfile(
        &t,
        &ip_origin(false, 1),
        &get("/"),
        BodyClass::Fingerprint,
        None,
        SECOND,
        Instant::now() + Duration::from_millis(400),
    )
    .await;
    assert_eq!(got.expect_err("still out of fds").kind(), "emfile");
    assert!(emfiles >= 1);
    assert!(started.elapsed() < Duration::from_millis(1000));
    // A deadline that has already passed is a timeout, with no request made.
    let (got, emfiles) = fetch_retrying_emfile(
        &t,
        &ip_origin(false, 1),
        &get("/"),
        BodyClass::Fingerprint,
        None,
        SECOND,
        Instant::now(),
    )
    .await;
    assert_eq!(got.expect_err("expired").kind(), "timeout");
    assert_eq!(emfiles, 0);
}

#[cfg(unix)]
#[test]
fn p6_emfile_maps_to_emfile_in_a_child_with_lowered_nofile() {
    let out = run_child("http::tests::emfile_child", "emfile", &[]);
    assert_child_ok(&out, "emfile");
}

/// Only does anything when re-executed by the parent test with `LLMD_CHILD_CASE=emfile`.
#[cfg(unix)]
#[tokio::test]
async fn emfile_child() {
    use std::fs::File;

    if !in_child("emfile") {
        return;
    }
    let server = RawServer::start(Behaviour::Static(ok_response())).await;
    let port = server.addr.port();
    let scan = plain_scan();

    let (_, hard) = rlimit::getrlimit(rlimit::Resource::NOFILE).expect("getrlimit");
    rlimit::setrlimit(rlimit::Resource::NOFILE, hard.min(128), hard).expect("setrlimit");
    let mut held = Vec::new();
    while let Ok(f) = File::open("/dev/null") {
        held.push(f);
    }

    let err = fetch(&scan, &ip_origin(false, port), "/", None, 3 * SECOND)
        .await
        .expect_err("no descriptors left");
    drop(held);
    assert_eq!(err.kind(), "emfile");
    println!("CHILD_OK emfile");
}

// ---- Property 3: classification table ----

/// One row of the classification table.
struct Expect {
    case: &'static str,
    /// The expected `FetchError::kind()` on every OS.
    expected: &'static str,
    /// Additional kinds tolerated on Windows (measured variance).
    windows_also: &'static [&'static str],
}

const fn row(case: &'static str, expected: &'static str) -> Expect {
    Expect {
        case,
        expected,
        windows_also: &[],
    }
}

/// The expected outcome per harness behaviour.
const TABLE: &[Expect] = &[
    row("accept_never_answer", "timeout"),
    row("close_immediately", "protocol"),
    row("garbage", "protocol"),
    row("tls_bytes_on_plain", "protocol"),
    row("lying_content_length", "protocol"),
    row("truncated_chunked", "protocol"),
    row("huge_header", "protocol"),
    // Windows retries a refused loopback connect for about two seconds, so it can race the 2 s
    // client connect timeout (measured: one CI run refused, another timed out).
    Expect {
        case: "refused",
        expected: "connect-refused",
        windows_also: &["connect-timed-out"],
    },
    row("http400_to_tls_client", "tls-other"),
    row("self_signed", "tls-unknown-issuer"),
    row("name_mismatch", "tls-name-mismatch"),
    row("expired", "tls-expired"),
    row("unpinned_host", "connect-other"),
];

async fn plain_case(behaviour: Behaviour) -> FetchError {
    let server = RawServer::start(behaviour).await;
    fetch(
        &plain_scan(),
        &ip_origin(false, server.addr.port()),
        "/",
        None,
        Duration::from_millis(600),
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
    let server = TlsServer::start(&leaf, ok_response()).await;
    let transport = HttpTransport::new(
        &TrustMode::WebpkiPlusCustom(vec![pki.root_der()]),
        settings(),
    )
    .expect("transport");
    fetch(
        &transport.begin_scan(),
        &origin(true, "gpu1.test", server.addr.port(), &[LOCAL4]),
        "/",
        None,
        5 * SECOND,
    )
    .await
    .expect_err("must fail")
}

async fn run_case(case: &str) -> FetchError {
    match case {
        "accept_never_answer" => plain_case(Behaviour::AcceptNeverAnswer).await,
        "close_immediately" => plain_case(Behaviour::CloseImmediately).await,
        "garbage" => plain_case(Behaviour::Garbage).await,
        "tls_bytes_on_plain" => plain_case(Behaviour::TlsBytesOnPlain).await,
        "lying_content_length" => plain_case(Behaviour::LyingContentLength).await,
        "truncated_chunked" => plain_case(Behaviour::TruncatedChunked).await,
        "huge_header" => plain_case(Behaviour::HugeHeader(2 * 1024 * 1024)).await,
        "refused" => {
            let listener = TcpListener::bind(("127.0.0.1", 0)).await.expect("bind");
            let port = listener.local_addr().expect("addr").port();
            drop(listener);
            fetch(
                &plain_scan(),
                &ip_origin(false, port),
                "/",
                None,
                5 * SECOND,
            )
            .await
            .expect_err("refused")
        }
        "http400_to_tls_client" => {
            let server = RawServer::start(Behaviour::Http400).await;
            fetch(
                &plain_scan(),
                &ip_origin(true, server.addr.port()),
                "/",
                None,
                5 * SECOND,
            )
            .await
            .expect_err("tls to plaintext")
        }
        "self_signed" => tls_case(&["gpu1.test"], false, true).await,
        "name_mismatch" => tls_case(&["other.test"], false, false).await,
        "expired" => tls_case(&["gpu1.test"], true, false).await,
        "unpinned_host" => fetch(
            &plain_scan(),
            &origin(false, "nowhere.test", 9, &[]),
            "/",
            None,
            5 * SECOND,
        )
        .await
        .expect_err("unpinned"),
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

#[test]
fn an_unpinned_host_error_names_the_host_only() {
    let e = UnpinnedHost("nowhere.test".into());
    assert_eq!(e.to_string(), "host \"nowhere.test\" is not in the pin map");
}

// ---- TLS matrix ----

async fn tls_fetch_with(mode: &TrustMode, server: &TlsServer) -> Result<TlsStatus, FetchError> {
    let transport = HttpTransport::new(mode, settings()).expect("transport");
    fetch(
        &transport.begin_scan(),
        &origin(true, "gpu1.test", server.addr.port(), &[LOCAL4]),
        "/",
        None,
        5 * SECOND,
    )
    .await
    .map(|f| f.tls)
}

#[tokio::test]
async fn custom_ca_via_pem_blob_verifies() {
    let pki = TestPki::new();
    let server = TlsServer::start(&pki.issue(&["gpu1.test"]), ok_response()).await;
    let roots = parse_pem(pki.root_pem().as_bytes()).expect("pem");
    assert_eq!(roots.len(), 1);
    let got = tls_fetch_with(&TrustMode::WebpkiPlusCustom(roots), &server).await;
    assert_eq!(got.ok(), Some(TlsStatus::Verified));
}

#[tokio::test]
async fn unknown_root_is_rejected_without_the_custom_ca() {
    let pki = TestPki::new();
    let server = TlsServer::start(&pki.issue(&["gpu1.test"]), ok_response()).await;
    let got = tls_fetch_with(&TrustMode::WebpkiPlusCustom(vec![]), &server).await;
    assert_eq!(got.expect_err("untrusted").kind(), "tls-unknown-issuer");
}

#[tokio::test]
async fn self_signed_certificate_fails() {
    let pki = TestPki::new();
    let server = TlsServer::start(&self_signed(&["gpu1.test"]), ok_response()).await;
    let got = tls_fetch_with(&TrustMode::WebpkiPlusCustom(vec![pki.root_der()]), &server).await;
    assert_eq!(got.expect_err("untrusted").kind(), "tls-unknown-issuer");
}

#[tokio::test]
async fn accept_invalid_succeeds_and_is_marked_unverified() {
    let server = TlsServer::start(&self_signed(&["gpu1.test"]), ok_response()).await;
    let got = tls_fetch_with(&TrustMode::AcceptInvalid, &server).await;
    assert_eq!(got.ok(), Some(TlsStatus::Unverified));
}

#[tokio::test]
async fn accept_invalid_still_accepts_a_name_mismatch_but_marks_it() {
    let server = TlsServer::start(&self_signed(&["other.test"]), ok_response()).await;
    let got = tls_fetch_with(&TrustMode::AcceptInvalid, &server).await;
    assert_eq!(got.ok(), Some(TlsStatus::Unverified));
}

#[tokio::test]
async fn plain_http_has_no_tls_status() {
    let server = RawServer::start(Behaviour::Static(ok_response())).await;
    let got = fetch(
        &plain_scan(),
        &ip_origin(false, server.addr.port()),
        "/",
        None,
        5 * SECOND,
    )
    .await
    .expect("ok");
    assert_eq!(got.tls, TlsStatus::None);
}

#[test]
fn pem_parsing_accepts_certificates_and_rejects_anything_else() {
    let pki = TestPki::new();
    let two = format!("{}\n{}", pki.root_pem(), TestPki::new().root_pem());
    assert_eq!(parse_pem(two.as_bytes()).expect("pem").len(), 2);
    assert!(parse_pem(b"").is_err());
    assert!(parse_pem(b"not a certificate").is_err());
    assert!(parse_pem(b"-----BEGIN CERTIFICATE-----\n!!!\n-----END CERTIFICATE-----\n").is_err());
}

/// Records, per OS, whether the platform verifier honours injected extra roots (the "public CA"
/// case). Where it does not, the library relies on the webpki path (OI-10). The result is printed as
/// `EXTRA_ROOT_SUPPORT`; Linux is additionally asserted.
#[tokio::test]
async fn platform_verifier_extra_root_support_is_recorded() {
    let pki = TestPki::new();
    let server = TlsServer::start(&pki.issue(&["gpu1.test"]), ok_response()).await;
    let mode = TrustMode::PlatformWithExtraRoots(vec![pki.root_der()]);
    let outcome = match HttpTransport::new(&mode, settings()) {
        Err(e) => format!("unsupported (verifier construction failed: {e})"),
        Ok(_) => match tls_fetch_with(&mode, &server).await {
            Ok(TlsStatus::Verified) => "supported".to_owned(),
            other => format!("unsupported ({other:?})"),
        },
    };
    eprintln!("EXTRA_ROOT_SUPPORT os={} {outcome}", std::env::consts::OS);
    if cfg!(target_os = "linux") {
        assert_eq!(outcome, "supported");
    }
}

#[test]
fn only_accept_invalid_is_unverified() {
    assert!(TrustMode::AcceptInvalid.is_unverified());
    assert!(!TrustMode::Platform.is_unverified());
    assert!(!TrustMode::WebpkiPlusCustom(vec![]).is_unverified());
}

// ---- Isolation from the process environment (Sec L3, L4) ----

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn proxy_variables_are_never_honoured() {
    let proxy = RawServer::start(Behaviour::Static(ok_response())).await;
    let url = format!("http://{}", proxy.addr);
    let out = tokio::task::spawn_blocking(move || {
        let envs: Vec<(&str, &str)> = [
            "HTTP_PROXY",
            "http_proxy",
            "HTTPS_PROXY",
            "https_proxy",
            "ALL_PROXY",
            "all_proxy",
        ]
        .into_iter()
        .map(|k| (k, url.as_str()))
        .collect();
        run_child("http::tests::proxy_child", "proxy", &envs)
    })
    .await
    .expect("join");
    assert_child_ok(&out, "proxy");
    assert!(
        proxy.accepts().is_empty() && proxy.requests().is_empty(),
        "the proxy saw {} connections",
        proxy.accepts().len()
    );
}

/// Only does anything when re-executed by `proxy_variables_are_never_honoured`, with every proxy
/// variable pointing at a listener that must never be contacted.
#[tokio::test]
async fn proxy_child() {
    if !in_child("proxy") {
        return;
    }
    for k in ["HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"] {
        assert!(std::env::var(k).is_ok(), "{k} must be set in the child");
    }
    let target = RawServer::start(Behaviour::Static(ok_response())).await;
    let pki = TestPki::new();
    let tls_target = TlsServer::start(&pki.issue(&["gpu1.test"]), ok_response()).await;
    let transport = HttpTransport::new(
        &TrustMode::WebpkiPlusCustom(vec![pki.root_der()]),
        settings(),
    )
    .expect("transport");
    let scan = transport.begin_scan();
    let plain = fetch(
        &scan,
        &origin(false, "gpu1.test", target.addr.port(), &[LOCAL4]),
        "/",
        None,
        5 * SECOND,
    )
    .await
    .expect("direct http");
    let secure = fetch(
        &scan,
        &origin(true, "gpu1.test", tls_target.addr.port(), &[LOCAL4]),
        "/",
        None,
        5 * SECOND,
    )
    .await
    .expect("direct https");
    assert_eq!((plain.status, secure.status), (200, 200));
    assert_eq!(
        target.requests().len(),
        1,
        "the request went straight to the target"
    );
    assert_eq!(tls_target.requests().len(), 1);
    println!("CHILD_OK proxy");
}

#[test]
fn no_process_global_crypto_provider_is_installed() {
    let out = run_child("http::tests::provider_child", "provider", &[]);
    assert_child_ok(&out, "provider");
}

/// Builds every kind of client, makes requests, and checks that nothing installed a process-global
/// default provider.
#[tokio::test]
async fn provider_child() {
    if !in_child("provider") {
        return;
    }
    assert!(rustls::crypto::CryptoProvider::get_default().is_none());
    let pki = TestPki::new();
    let server = TlsServer::start(&pki.issue(&["gpu1.test"]), ok_response()).await;
    for mode in [
        TrustMode::WebpkiPlusCustom(vec![pki.root_der()]),
        TrustMode::AcceptInvalid,
    ] {
        let transport = HttpTransport::new(&mode, settings()).expect("transport");
        let got = fetch(
            &transport.begin_scan(),
            &origin(true, "gpu1.test", server.addr.port(), &[LOCAL4]),
            "/",
            None,
            5 * SECOND,
        )
        .await
        .expect("https");
        assert_eq!(got.status, 200);
    }
    // The platform verifier builds with the explicit provider too.
    let _ = HttpTransport::new(&TrustMode::Platform, settings());
    assert!(
        rustls::crypto::CryptoProvider::get_default().is_none(),
        "a global default provider was installed"
    );
    println!("CHILD_OK provider");
}
