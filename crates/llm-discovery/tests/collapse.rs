//! Same-machine collapse (plan step 3.6). Linux only: it needs a LAN address on this machine, and
//! the `local-subnets` feature, which is what tells the scan which addresses are its own.

#![cfg(all(target_os = "linux", feature = "local-subnets"))]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

mod support;

use std::net::{IpAddr, Ipv4Addr, UdpSocket};

use std::time::Duration;

use llm_discovery::{ConnectTimeout, ScanEvent, ScanOptions, Targets, scan_stream_with};
use support::{Behaviour, RawServer, drain, ollama, ollama_on, ollama_routes};

/// This machine's private LAN address, found without sending a packet (a connected UDP socket only
/// picks a route). `None` when there is no private address, so the test has nothing to collapse.
fn lan_ip() -> Option<Ipv4Addr> {
    let socket = UdpSocket::bind("0.0.0.0:0").ok()?;
    socket.connect("192.0.2.1:9").ok()?;
    match socket.local_addr().ok()?.ip() {
        IpAddr::V4(ip) if ip.is_private() && !ip.is_loopback() => Some(ip),
        _ => None,
    }
}

#[tokio::test]
async fn one_server_seen_at_loopback_and_the_lan_address_is_one_model_with_an_alias() {
    let Some(lan) = lan_ip() else {
        eprintln!("skipped: no private LAN address on this machine");
        return;
    };
    // Listen on every interface, so both addresses reach the same server.
    let listener = tokio::net::TcpListener::bind(("0.0.0.0", 0)).await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let _server = RawServer::start_on(listener, Behaviour::Routes(ollama_routes()));
    let providers = ollama_on([port]);
    let targets: Targets = format!("127.0.0.1,{lan}").parse().unwrap();

    let mut stream = scan_stream_with(&providers, targets.clone(), &options()).unwrap();
    let events = drain(&mut stream).await;
    let aliased: Vec<_> = events
        .iter()
        .filter_map(|e| match e {
            ScanEvent::EndpointAliased { canonical, alias } => Some((canonical, alias)),
            _ => None,
        })
        .collect();
    assert_eq!(aliased.len(), 1, "{aliased:?} in {events:?}");
    assert_eq!(aliased[0].0.host_str(), Some("127.0.0.1"));
    assert_eq!(aliased[0].1.host_str(), Some(lan.to_string().as_str()));

    let outcome = scan_stream_with(&providers, targets, &options())
        .unwrap()
        .collect_all()
        .await
        .unwrap();
    assert_eq!(outcome.models.len(), 1, "{:?}", outcome.models);
    assert_eq!(outcome.endpoints.len(), 1);
    let endpoint = &outcome.endpoints[0];
    assert_eq!(endpoint.host.ip, IpAddr::V4(Ipv4Addr::LOCALHOST));
    assert_eq!(endpoint.also_reachable_at.len(), 1);
    assert_eq!(
        endpoint.also_reachable_at[0].host_str(),
        Some(lan.to_string().as_str())
    );
    assert_eq!(
        outcome.models[0].endpoint.also_reachable_at,
        endpoint.also_reachable_at
    );
}

#[tokio::test]
async fn two_different_servers_on_loopback_ports_are_never_collapsed() {
    let a = RawServer::start(ollama()).await;
    let b = RawServer::start(ollama()).await;
    let providers = ollama_on([a.addr.port(), b.addr.port()]);
    let outcome = scan_stream_with(
        &providers,
        "127.0.0.1".parse::<Targets>().unwrap(),
        &ScanOptions::default(),
    )
    .unwrap()
    .collect_all()
    .await
    .unwrap();
    assert_eq!(outcome.endpoints.len(), 2);
    assert_eq!(outcome.models.len(), 2);
}

/// A generous fixed connect timeout, so a loaded machine cannot turn a slow connect into a missing
/// endpoint and so into a missing alias.
fn options() -> ScanOptions {
    ScanOptions::builder()
        .connect_timeout(ConnectTimeout::Fixed(Duration::from_secs(5)))
        .build()
        .unwrap()
}
