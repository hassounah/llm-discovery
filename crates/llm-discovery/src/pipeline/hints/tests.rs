use std::sync::Arc;

use tokio::sync::mpsc;
use url::Url;

use super::*;
use crate::cancel::CancelToken;
use crate::pipeline::stage::{EventSink, HostMap, StageStatsHandle};

fn hint(origin: &str) -> Hint {
    Hint::new(Url::parse(origin).unwrap()).unwrap()
}

struct Rig {
    input: mpsc::Sender<Hint>,
    output: mpsc::Receiver<Hint>,
    events: mpsc::Receiver<ScanEvent>,
    stats: StageStatsHandle,
    cancel: CancelToken,
    ctx: Option<StageCtx<Hint, Hint>>,
}

fn rig(output_capacity: usize) -> Rig {
    let (input, in_rx) = mpsc::channel(16);
    let (out_tx, output) = mpsc::channel(output_capacity);
    let (ev_tx, events) = mpsc::channel(16);
    let cancel = CancelToken::new();
    let stats = StageStatsHandle::new();
    let ctx = StageCtx {
        input: in_rx,
        output: out_tx,
        stats: stats.clone(),
        hosts: Arc::new(HostMap::default()),
        cancel: cancel.clone(),
        events: EventSink::new(ev_tx, cancel.clone()),
    };
    Rig {
        input,
        output,
        events,
        stats,
        cancel,
        ctx: Some(ctx),
    }
}

#[tokio::test]
async fn every_hint_is_reported_then_forwarded_in_order() {
    let mut r = rig(16);
    let origins = [
        "http://10.0.0.5:11434",
        "https://10.0.0.6:8443",
        "http://box.lan:8000",
    ];
    for o in origins {
        r.input.send(hint(o)).await.unwrap();
    }
    drop(r.input);
    run_hints(r.ctx.take().unwrap()).await;

    let mut reported = Vec::new();
    while let Ok(ScanEvent::HintFound { hint }) = r.events.try_recv() {
        reported.push(hint.origin().to_string());
    }
    let mut forwarded = Vec::new();
    while let Ok(hint) = r.output.try_recv() {
        forwarded.push(hint.origin().to_string());
    }
    let expect: Vec<String> = origins
        .iter()
        .map(|o| Url::parse(o).unwrap().to_string())
        .collect();
    assert_eq!(reported, expect);
    assert_eq!(forwarded, expect);
    let stats = r.stats.snapshot();
    assert_eq!((stats.items_in, stats.items_out), (3, 3));
}

#[tokio::test]
async fn a_hint_carries_its_provider_through() {
    let mut r = rig(4);
    let with = hint("http://10.0.0.5:8080").with_provider(crate::provider::ProviderId::VLLM);
    r.input.send(with.clone()).await.unwrap();
    drop(r.input);
    run_hints(r.ctx.take().unwrap()).await;
    let ScanEvent::HintFound { hint: reported } = r.events.try_recv().unwrap() else {
        panic!("a HintFound event");
    };
    assert_eq!(reported, with);
    assert_eq!(r.output.try_recv().unwrap(), with);
}

#[tokio::test]
async fn no_hints_is_an_empty_stage() {
    let mut r = rig(4);
    drop(r.input);
    run_hints(r.ctx.take().unwrap()).await;
    assert!(r.events.try_recv().is_err());
    assert!(r.output.try_recv().is_err());
    assert_eq!(r.stats.snapshot().items_in, 0);
}

#[tokio::test]
async fn a_cancelled_scan_stops_the_stage_even_with_a_full_output() {
    // The output holds one hint and nobody reads it, so the second send blocks until cancelled.
    let r = rig(1);
    for o in [
        "http://10.0.0.5:1",
        "http://10.0.0.5:2",
        "http://10.0.0.5:3",
    ] {
        r.input.send(hint(o)).await.unwrap();
    }
    let cancel = r.cancel.clone();
    let mut events = r.events;
    let task = tokio::spawn(run_hints(r.ctx.unwrap()));
    // Drain events so only the output is the blocker.
    let drain = tokio::spawn(async move { while events.recv().await.is_some() {} });
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    cancel.cancel();
    tokio::time::timeout(std::time::Duration::from_secs(5), task)
        .await
        .expect("the stage ended after cancel")
        .unwrap();
    drain.abort();
}

#[tokio::test]
async fn a_dropped_receiver_ends_the_stage() {
    let r = rig(4);
    r.input.send(hint("http://10.0.0.5:1")).await.unwrap();
    r.input.send(hint("http://10.0.0.5:2")).await.unwrap();
    drop(r.output);
    run_hints(r.ctx.unwrap()).await;
    // The first forward failed, so the second hint was never taken.
    assert_eq!(r.stats.snapshot().items_in, 1);
}
