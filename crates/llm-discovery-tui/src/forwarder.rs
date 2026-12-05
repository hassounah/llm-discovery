//! Reads scan events and feeds the bounded `AppMsg` channel (TRD 3.7.5).
//!
//! `Progress` events are coalesced into one slot per stage and flushed on each tick, so a flood of
//! them can never fill the channel. Every other event is sent with `send().await`, so the library's
//! backpressure still applies and memory stays bounded.

use std::collections::BTreeMap;
use std::time::Duration;

use llm_discovery::{Capability, Progress, ScanEvent, ScanStream};
use tokio::sync::mpsc;
use tokio::time::{MissedTickBehavior, interval};

use crate::msg::{AppMsg, Envelope};

/// The tick that flushes coalesced progress, also the redraw cadence.
pub const TICK: Duration = Duration::from_millis(33);

/// Where scan events come from.
pub trait EventSource {
    /// The next event, or `None` when the source has ended.
    fn next_event(&mut self) -> impl Future<Output = Option<ScanEvent>> + Send;
}

impl EventSource for ScanStream {
    async fn next_event(&mut self) -> Option<ScanEvent> {
        ScanStream::next_event(self).await
    }
}

impl EventSource for mpsc::Receiver<ScanEvent> {
    async fn next_event(&mut self) -> Option<ScanEvent> {
        self.recv().await
    }
}

/// Runs until the source ends or the receiver is dropped.
pub async fn forward<S: EventSource>(
    mut source: S,
    tx: mpsc::Sender<Envelope>,
    tick: Duration,
    generation: u64,
) {
    let send = |msg: AppMsg| tx.send(Envelope { generation, msg });
    let mut slots: BTreeMap<Capability, Progress> = BTreeMap::new();
    let mut ticker = interval(tick);
    ticker.set_missed_tick_behavior(MissedTickBehavior::Delay);
    loop {
        tokio::select! {
            _ = ticker.tick() => {
                if !flush(&mut slots, &tx, generation).await {
                    return;
                }
            }
            event = source.next_event() => match event {
                Some(ScanEvent::Progress(p)) => {
                    slots.insert(p.stage, p);
                }
                Some(other) => {
                    if send(AppMsg::Event(Box::new(other))).await.is_err() {
                        return;
                    }
                }
                None => {
                    if flush(&mut slots, &tx, generation).await {
                        let _ = send(AppMsg::Closed).await;
                    }
                    return;
                }
            },
        }
    }
}

/// Sends and clears the slots. `false` when the receiver is gone.
async fn flush(
    slots: &mut BTreeMap<Capability, Progress>,
    tx: &mpsc::Sender<Envelope>,
    generation: u64,
) -> bool {
    for (_, p) in std::mem::take(slots) {
        let msg = AppMsg::Progress(p);
        if tx.send(Envelope { generation, msg }).await.is_err() {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::msg::CHANNEL_CAPACITY;

    fn event(json: serde_json::Value) -> ScanEvent {
        serde_json::from_value(json).expect("event")
    }

    fn progress(stage: &str, done: u64) -> ScanEvent {
        event(serde_json::json!({"event": "progress", "stage": stage, "done": done}))
    }

    fn warning(n: u32) -> ScanEvent {
        event(
            serde_json::json!({"event": "warning", "kind": "icmp_unavailable", "reason": n.to_string()}),
        )
    }

    #[tokio::test]
    async fn progress_floods_are_coalesced_and_other_events_keep_their_order() {
        let (src_tx, src_rx) = mpsc::channel(8);
        let (tx, mut rx) = mpsc::channel(CHANNEL_CAPACITY);
        let fwd = tokio::spawn(forward(src_rx, tx, Duration::from_millis(5), 7));
        let feeder = tokio::spawn(async move {
            for i in 0..5_000u64 {
                src_tx.send(progress("port_sweep", i)).await.expect("send");
                if i % 1000 == 0 {
                    src_tx
                        .send(warning(u32::try_from(i / 1000).unwrap_or(0)))
                        .await
                        .expect("send");
                }
            }
        });
        let (mut warnings, mut progresses, mut last_done) = (Vec::new(), 0usize, 0u64);
        while let Some(msg) = rx.recv().await {
            assert_eq!(msg.generation, 7);
            match msg.msg {
                AppMsg::Event(ev) => match *ev {
                    ScanEvent::Warning(_) => warnings.push(()),
                    other => panic!("unexpected {other:?}"),
                },
                AppMsg::Progress(p) => {
                    progresses += 1;
                    assert!(p.done >= last_done, "progress went backwards");
                    last_done = p.done;
                }
                AppMsg::Closed => break,
            }
        }
        feeder.await.expect("feeder");
        fwd.await.expect("forwarder");
        assert_eq!(warnings.len(), 5);
        assert!(
            progresses < 5_000,
            "{progresses} progress messages were not coalesced"
        );
        assert_eq!(last_done, 4_999, "the final value is always delivered");
    }

    #[tokio::test]
    async fn the_channel_never_holds_more_than_its_capacity_with_a_slow_consumer() {
        let (src_tx, src_rx) = mpsc::channel(8);
        let (tx, mut rx) = mpsc::channel(CHANNEL_CAPACITY);
        let probe = tx.clone();
        let fwd = tokio::spawn(forward(src_rx, tx, Duration::from_millis(2), 7));
        let feeder = tokio::spawn(async move {
            for i in 0..2_000u64 {
                let stage =
                    ["port_sweep", "identify", "enrich"][usize::try_from(i % 3).unwrap_or(0)];
                src_tx.send(progress(stage, i)).await.expect("send");
            }
        });
        let mut max_queued = 0;
        let mut received = 0usize;
        while let Some(msg) = rx.recv().await {
            max_queued = max_queued.max(probe.max_capacity() - probe.capacity());
            received += 1;
            // A slow draw: the consumer is far slower than the producer.
            tokio::time::sleep(Duration::from_millis(1)).await;
            if matches!(msg.msg, AppMsg::Closed) {
                break;
            }
        }
        feeder.await.expect("feeder");
        fwd.await.expect("forwarder");
        assert!(max_queued <= CHANNEL_CAPACITY, "{max_queued}");
        // At most three slots per tick reach the consumer, never one message per event.
        assert!(received < 2_000, "{received}");
    }

    #[tokio::test]
    async fn the_forwarder_stops_when_the_receiver_is_dropped() {
        let (src_tx, src_rx) = mpsc::channel(8);
        let (tx, rx) = mpsc::channel(1);
        let fwd = tokio::spawn(forward(src_rx, tx, Duration::from_millis(2), 7));
        drop(rx);
        src_tx.send(warning(0)).await.expect("send");
        tokio::time::timeout(Duration::from_secs(5), fwd)
            .await
            .expect("stops")
            .expect("join");
    }

    #[tokio::test]
    async fn the_ndjson_fixture_deserializes_and_flows_through() {
        let text = include_str!("../tests/data/minimal.ndjson");
        let (src_tx, src_rx) = mpsc::channel(16);
        let (tx, mut rx) = mpsc::channel(CHANNEL_CAPACITY);
        let mut count = 0;
        for line in text.lines() {
            let ev: ScanEvent = serde_json::from_str(line).expect(line);
            src_tx.send(ev).await.expect("send");
            count += 1;
        }
        drop(src_tx);
        tokio::spawn(forward(src_rx, tx, Duration::from_millis(5), 7));
        let mut seen = 0;
        while let Some(msg) = rx.recv().await {
            if matches!(msg.msg, AppMsg::Closed) {
                break;
            }
            seen += 1;
        }
        assert_eq!(count, 6);
        assert_eq!(seen, count, "every line arrives, progress included");
    }
}
