//! Cancellation, drop and deadlines (plan step 3.6).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

mod support;

use std::time::{Duration, Instant};

use llm_discovery::{ScanError, ScanEvent, ScanOptions, Scanner, scan_stream_with, scan_with};
use support::{Behaviour, RawServer, drain, loopback, ollama, ollama_on};

/// The local target is 250 ms. These are real sockets on a shared runner, so the bound is generous:
/// what it must catch is cancellation waiting for a stalled request's own timeout (3 s by default).
const CI_BOUND: Duration = Duration::from_secs(2);

#[tokio::test]
async fn cancelling_ends_the_stream_within_the_bound() {
    let stall = RawServer::start(Behaviour::AcceptNeverAnswer).await;
    let providers = ollama_on([stall.addr.port()]);
    let mut stream = scan_stream_with(&providers, loopback(), &ScanOptions::default()).unwrap();
    // Let the scan reach the stalled request.
    while let Some(event) = stream.next_event().await {
        if matches!(event, ScanEvent::PortOpen { .. }) {
            break;
        }
    }
    tokio::time::sleep(Duration::from_millis(100)).await;
    let began = Instant::now();
    stream.cancel();
    let rest = drain(&mut stream).await;
    let took = began.elapsed();
    eprintln!("the stream ended {took:?} after cancel (local target 250 ms)");
    assert!(took <= CI_BOUND, "{took:?}");
    assert!(matches!(rest.last(), Some(ScanEvent::Finished(s)) if s.cancelled));
    assert_eq!(
        rest.iter()
            .filter(|e| matches!(e, ScanEvent::Finished(_)))
            .count(),
        1
    );
}

#[test]
fn dropping_the_stream_aborts_every_task() {
    // A dedicated multi-thread runtime, so the live-task count is ours alone.
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let stall = rt.block_on(RawServer::start(Behaviour::AcceptNeverAnswer));
    let providers = ollama_on([stall.addr.port()]);
    let metrics = rt.metrics();
    let baseline = settled(&metrics, None);

    let mut stream = {
        let _enter = rt.enter();
        scan_stream_with(&providers, loopback(), &ScanOptions::default()).unwrap()
    };
    rt.block_on(async {
        while let Some(event) = stream.next_event().await {
            if matches!(event, ScanEvent::PortOpen { .. }) {
                break;
            }
        }
    });
    assert!(metrics.num_alive_tasks() > baseline, "the scan is running");
    drop(stream);
    assert_eq!(
        settled(&metrics, Some(baseline)),
        baseline,
        "every task ended"
    );
}

#[test]
fn dropping_a_stream_that_has_been_idle_for_a_while_aborts_every_task() {
    // After the counters stop changing the progress ticker has nothing to report. It must still end
    // with the scan: a ticker left behind wakes ten times a second for the life of the process.
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let stall = rt.block_on(RawServer::start(Behaviour::AcceptNeverAnswer));
    let providers = ollama_on([stall.addr.port()]);
    let metrics = rt.metrics();
    let baseline = settled(&metrics, None);

    let mut stream = {
        let _enter = rt.enter();
        scan_stream_with(&providers, loopback(), &ScanOptions::default()).unwrap()
    };
    rt.block_on(async {
        while let Some(event) = stream.next_event().await {
            if matches!(event, ScanEvent::PortOpen { .. }) {
                break;
            }
        }
        // Several progress intervals with nothing changing.
        tokio::time::sleep(Duration::from_millis(500)).await;
    });
    assert!(metrics.num_alive_tasks() > baseline, "the scan is running");
    drop(stream);
    assert_eq!(
        settled(&metrics, Some(baseline)),
        baseline,
        "every task ended, the ticker included"
    );
}

/// Polls the live-task count until it reaches `target` (or stops changing), for about 4 s.
fn settled(metrics: &tokio::runtime::RuntimeMetrics, target: Option<usize>) -> usize {
    let mut last = metrics.num_alive_tasks();
    for _ in 0..80 {
        if target == Some(last) {
            return last;
        }
        std::thread::sleep(Duration::from_millis(50));
        let now = metrics.num_alive_tasks();
        if target.is_none() && now == last {
            return now;
        }
        last = now;
    }
    last
}

#[tokio::test]
async fn the_scan_deadline_returns_deadline_exceeded_with_the_partial_models() {
    let fast = RawServer::start(ollama()).await;
    let stall = RawServer::start(Behaviour::AcceptNeverAnswer).await;
    let providers = ollama_on([fast.addr.port(), stall.addr.port()]);
    let options = ScanOptions::builder()
        .scan_deadline(Some(Duration::from_millis(800)))
        .build()
        .unwrap();
    let began = Instant::now();
    let err = scan_with(&providers, loopback(), &options)
        .await
        .unwrap_err();
    assert!(
        began.elapsed() < Duration::from_secs(5),
        "{:?}",
        began.elapsed()
    );
    match err {
        ScanError::DeadlineExceeded { models, .. } => {
            assert_eq!(models.len(), 1, "{models:?}");
            assert_eq!(models[0].endpoint.port, fast.addr.port());
        }
        other => panic!("{other}"),
    }
}

#[tokio::test]
async fn two_concurrent_scans_on_one_scanner_are_cancelled_independently() {
    let stall = RawServer::start(Behaviour::AcceptNeverAnswer).await;
    let providers = ollama_on([stall.addr.port()]);
    let scanner = Scanner::new(providers, ScanOptions::default()).unwrap();
    let mut a = scanner.scan_stream(loopback()).unwrap();
    let mut b = scanner.scan_stream(loopback()).unwrap();
    tokio::time::sleep(Duration::from_millis(300)).await;

    a.cancel();
    let a_events = drain(&mut a).await;
    assert!(matches!(a_events.last(), Some(ScanEvent::Finished(s)) if s.cancelled));
    assert!(!b.cancel_token().is_cancelled());
    // `b` is still working: it does not finish while we watch.
    let waited = tokio::time::timeout(Duration::from_millis(500), async {
        loop {
            if matches!(b.next_event().await, Some(ScanEvent::Finished(_)) | None) {
                break;
            }
        }
    })
    .await;
    assert!(waited.is_err(), "b ended with a");

    b.cancel();
    let b_events = drain(&mut b).await;
    assert!(matches!(b_events.last(), Some(ScanEvent::Finished(s)) if s.cancelled));
}

#[tokio::test]
async fn a_caller_token_cancels_the_scan_and_the_scan_never_cancels_the_caller() {
    let stall = RawServer::start(Behaviour::AcceptNeverAnswer).await;
    let providers = ollama_on([stall.addr.port()]);
    let scanner = Scanner::new(providers, ScanOptions::default()).unwrap();
    let parent = llm_discovery::CancelToken::new();
    let task = {
        let parent = parent.clone();
        tokio::spawn(async move { scanner.scan_with_cancel(loopback(), &parent).await })
    };
    tokio::time::sleep(Duration::from_millis(300)).await;
    parent.cancel();
    let err = tokio::time::timeout(CI_BOUND * 3, task)
        .await
        .expect("the scan ended")
        .unwrap()
        .unwrap_err();
    assert!(matches!(err, ScanError::Cancelled { .. }), "{err}");
}
