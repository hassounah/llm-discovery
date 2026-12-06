//! Every valid capability set (plan step 3.6, rules of step 3.3a), table-driven.
//!
//! Each set scans `127.0.0.1` with one listener on Ollama's re-pointed port and one hint at it. What
//! may happen is decided by the set alone, and a set with neither PortSweep nor Identify must not
//! connect to the listener at all.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

mod support;

use std::collections::BTreeSet;
use std::time::Duration;

use llm_discovery::{Capabilities, Capability, Hint, ScanEvent, ScanOptions, scan_stream_with};
use support::{RawServer, drain, loopback, ollama, ollama_on};

const ALL: [Capability; 5] = [
    Capability::Hints,
    Capability::HostAlive,
    Capability::PortSweep,
    Capability::Identify,
    Capability::Enrich,
];

fn sets() -> Vec<Capabilities> {
    (0_u32..32)
        .map(|mask| {
            ALL.iter()
                .enumerate()
                .filter(|(i, _)| mask & (1 << i) != 0)
                .fold(Capabilities::NONE, |acc, (_, c)| acc.with(*c))
        })
        .filter(|c| c.validate().is_ok())
        .collect()
}

fn names(caps: Capabilities) -> String {
    caps.iter()
        .map(|c| format!("{c:?}"))
        .collect::<Vec<_>>()
        .join("+")
}

#[test]
fn there_are_exactly_twenty_three_valid_sets() {
    assert_eq!(sets().len(), 23);
}

#[tokio::test]
async fn every_valid_set_does_exactly_what_its_capabilities_authorise() {
    for caps in sets() {
        let label = names(caps);
        let server = RawServer::start(ollama()).await;
        let providers = ollama_on([server.addr.port()]);
        let hint: Hint = format!("http://127.0.0.1:{}", server.addr.port())
            .parse()
            .unwrap();
        let options = ScanOptions::builder()
            .capabilities(caps)
            .hints([hint])
            .ping_timeout(Duration::from_millis(200))
            .build()
            .unwrap();
        let mut stream = scan_stream_with(&providers, loopback(), &options).unwrap();
        let events = drain(&mut stream).await;
        tokio::time::sleep(Duration::from_millis(50)).await;

        let has = |c| caps.contains(c);
        let any = |pred: fn(&ScanEvent) -> bool| events.iter().any(pred);

        // Frame: `Started` first, `Finished` last, and the set is echoed.
        match events.first() {
            Some(ScanEvent::Started { capabilities, .. }) => {
                assert_eq!(*capabilities, caps, "{label}");
            }
            other => panic!("{label}: first event {other:?}"),
        }
        assert!(
            matches!(events.last(), Some(ScanEvent::Finished(_))),
            "{label}"
        );

        // Which events the set can produce.
        assert_eq!(
            any(|e| matches!(e, ScanEvent::HintFound { .. })),
            has(Capability::Hints),
            "{label}: HintFound"
        );
        assert_eq!(
            any(|e| matches!(e, ScanEvent::HostAlive { .. })),
            has(Capability::HostAlive),
            "{label}: HostAlive"
        );
        assert_eq!(
            any(|e| matches!(e, ScanEvent::PortOpen { .. })),
            has(Capability::PortSweep),
            "{label}: PortOpen"
        );
        assert_eq!(
            any(|e| matches!(e, ScanEvent::ProviderIdentified { .. })),
            has(Capability::Identify),
            "{label}: ProviderIdentified"
        );
        assert_eq!(
            any(|e| matches!(e, ScanEvent::ModelFound { .. })),
            has(Capability::Identify),
            "{label}: ModelFound"
        );

        // `StageComplete` is emitted for enabled stages only.
        let completed: BTreeSet<String> = events
            .iter()
            .filter_map(|e| match e {
                ScanEvent::StageComplete { stage, .. } => Some(format!("{stage:?}")),
                _ => None,
            })
            .collect();
        let enabled: BTreeSet<String> = caps.iter().map(|c| format!("{c:?}")).collect();
        assert_eq!(completed, enabled, "{label}: StageComplete");

        // No network authority, no connection.
        if !has(Capability::PortSweep) && !has(Capability::Identify) {
            assert!(
                server.accepts().is_empty(),
                "{label}: connected to the listener: {:?}",
                server.accepts()
            );
        }
        // Nothing but Identify sends an HTTP request.
        if !has(Capability::Identify) {
            assert!(
                server.requests().is_empty(),
                "{label}: {:?}",
                server.requests()
            );
        }
    }
}
