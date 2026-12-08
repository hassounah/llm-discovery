//! The blocking mirror (plan step 3.5), against raw loopback servers.
//!
//! The servers live on a runtime of the test's own; the code under test uses its private one.

#![cfg(feature = "blocking")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

mod support;

use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use llm_discovery::blocking;
use llm_discovery::{ProviderId, Providers, ScanError, ScanEvent, ScanOptions, Targets};
use support::{Behaviour, RawServer, ollama, ollama_on};
use tokio::runtime::Runtime;

/// The tests share the private runtime, so the task-count test must not overlap the others.
static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(PoisonError::into_inner)
}

fn serve(rt: &Runtime, behaviour: Behaviour) -> RawServer {
    rt.block_on(RawServer::start(behaviour))
}

/// Only Ollama, on the test server's port: a loopback scan must not probe the other built-in ports,
/// where a real service on the developer's machine would answer.
fn providers_on(server: &RawServer) -> Providers {
    ollama_on([server.addr.port()])
}

fn url(server: &RawServer) -> String {
    format!("127.0.0.1:{}", server.addr.port())
}

#[test]
fn probe_works_from_a_plain_thread() {
    let _g = serial();
    let rt = Runtime::new().unwrap();
    let server = serve(&rt, ollama());
    let report = blocking::probe_with(
        &url(&server),
        &providers_on(&server),
        &ScanOptions::default(),
    )
    .unwrap();
    assert_eq!(report.endpoint.provider, Some(ProviderId::OLLAMA));
    assert!(!report.models.is_empty());
}

#[test]
fn scan_works_from_a_plain_thread() {
    let _g = serial();
    let rt = Runtime::new().unwrap();
    let server = serve(&rt, ollama());
    let models =
        blocking::scan_with(&providers_on(&server), local(), &ScanOptions::default()).unwrap();
    assert!(!models.is_empty());
    assert!(models.iter().all(|m| m.endpoint.port == server.addr.port()));
}

#[test]
fn scan_and_probe_work_from_spawn_blocking() {
    let _g = serial();
    let rt = Runtime::new().unwrap();
    let server = serve(&rt, ollama());
    let (providers, target) = (providers_on(&server), url(&server));
    let (models, report) = rt.block_on(async {
        let p = providers.clone();
        let scan = tokio::task::spawn_blocking(move || {
            blocking::scan_with(&p, local(), &ScanOptions::default())
        });
        let probe = tokio::task::spawn_blocking(move || {
            blocking::probe_with(&target, &providers, &ScanOptions::default())
        });
        (scan.await.unwrap(), probe.await.unwrap())
    });
    assert!(!models.unwrap().is_empty());
    assert!(report.is_ok());
}

#[test]
fn scan_without_identify_is_refused() {
    let _g = serial();
    let options = ScanOptions::builder()
        .capabilities(llm_discovery::Capabilities::NONE.with(llm_discovery::Capability::PortSweep))
        .build()
        .unwrap();
    let err = blocking::scan_with(&Providers::builtin(), local(), &options).unwrap_err();
    assert!(matches!(err, ScanError::IdentifyRequired), "{err}");
}

#[test]
fn the_iterator_yields_started_first_and_finished_last_exactly_once() {
    let _g = serial();
    let rt = Runtime::new().unwrap();
    let server = serve(&rt, ollama());
    let events: Vec<ScanEvent> =
        blocking::scan_iter_with(&providers_on(&server), local(), &ScanOptions::default())
            .unwrap()
            .collect();
    assert!(matches!(events.first(), Some(ScanEvent::Started { .. })));
    assert!(matches!(events.last(), Some(ScanEvent::Finished(_))));
    let finished = events
        .iter()
        .filter(|e| matches!(e, ScanEvent::Finished(_)))
        .count();
    assert_eq!(finished, 1);
    assert!(
        events
            .iter()
            .any(|e| matches!(e, ScanEvent::ModelFound { .. }))
    );
}

#[cfg(feature = "__test-support")]
#[test]
fn dropping_the_iterator_cancels_the_scan_and_frees_its_tasks() {
    let _g = serial();
    let rt = Runtime::new().unwrap();
    // A server that never answers keeps the scan busy until it is cancelled.
    let server = serve(&rt, Behaviour::AcceptNeverAnswer);
    // Make sure the private runtime exists, and let earlier tasks settle, before measuring.
    let _ = blocking::alive_tasks();
    let baseline = settled(None);

    let mut iter =
        blocking::scan_iter_with(&providers_on(&server), local(), &ScanOptions::default()).unwrap();
    assert!(matches!(iter.next(), Some(ScanEvent::Started { .. })));
    assert!(blocking::alive_tasks() > baseline, "the scan is running");
    let token = iter.cancel_token();
    drop(iter);
    assert!(token.is_cancelled());
    assert_eq!(settled(Some(baseline)), baseline, "every task ended");
}

#[cfg(feature = "__test-support")]
#[test]
fn dropping_an_iterator_that_has_been_idle_frees_its_tasks_too() {
    let _g = serial();
    let rt = Runtime::new().unwrap();
    let server = serve(&rt, Behaviour::AcceptNeverAnswer);
    let _ = blocking::alive_tasks();
    let baseline = settled(None);

    let mut iter =
        blocking::scan_iter_with(&providers_on(&server), local(), &ScanOptions::default()).unwrap();
    assert!(matches!(iter.next(), Some(ScanEvent::Started { .. })));
    // The scan is waiting on a server that never answers: no counter moves for several progress
    // intervals, then the iterator goes away.
    std::thread::sleep(Duration::from_millis(500));
    assert!(blocking::alive_tasks() > baseline, "the scan is running");
    drop(iter);
    assert_eq!(settled(Some(baseline)), baseline, "every task ended");
}

#[cfg(feature = "__test-support")]
/// Polls the live task count until it stops changing (or reaches `target`), for at most about 4 s.
fn settled(target: Option<usize>) -> usize {
    let mut last = blocking::alive_tasks();
    for _ in 0..80 {
        if target == Some(last) {
            return last;
        }
        std::thread::sleep(Duration::from_millis(50));
        let now = blocking::alive_tasks();
        if target.is_none() && now == last {
            return now;
        }
        last = now;
    }
    last
}

#[test]
fn a_slow_consumer_pauses_the_scan_instead_of_losing_events() {
    let _g = serial();
    let rt = Runtime::new().unwrap();
    let server = serve(&rt, ollama());
    let mut iter =
        blocking::scan_iter_with(&providers_on(&server), local(), &ScanOptions::default()).unwrap();
    std::thread::sleep(Duration::from_millis(300));
    let started = Instant::now();
    let events: Vec<ScanEvent> = iter.by_ref().collect();
    assert!(started.elapsed() < Duration::from_secs(30));
    assert!(matches!(events.first(), Some(ScanEvent::Started { .. })));
    assert!(matches!(events.last(), Some(ScanEvent::Finished(_))));
}

#[test]
fn the_blocking_module_never_enters_the_runtime_with_a_blocking_call() {
    let source = include_str!("../src/blocking.rs");
    assert!(!source.contains(&["block", "_on"].concat()));
}

fn local() -> Targets {
    "127.0.0.1".parse().unwrap()
}
