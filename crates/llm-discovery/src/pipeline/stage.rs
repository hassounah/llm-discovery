//! Stage interfaces (TRD 3.6.6).
//!
//! Every stage is an async function over a [`StageCtx`]: it reads items from `input`, writes items
//! to `output`, reports counters through `stats`, and sends events through `events`.
//!
//! Permit rules the bodies must follow:
//!
//! - **P1.** No permit is ever held across a channel `send().await`.
//! - **P2.** Acquire per-host, then global HTTP, then memory; release in reverse order.
//! - **P3.** `HostCtx` entries live in a map of `Weak` references; every `EndpointCtx` keeps an `Arc`.
//! - **P4.** Acquire the permit before `JoinSet::spawn`.
//! - **P5.** Memory permits never cause hold-and-wait.

use std::collections::HashMap;
use std::net::IpAddr;
use std::sync::{Arc, Mutex, PoisonError, Weak};

use tokio::sync::{Semaphore, mpsc};
use tokio::task::JoinError;
use url::Url;

use super::ledger::EventTap;
use crate::cancel::CancelToken;
use crate::capability::Capability;
use crate::credentials::Credential;
use crate::event::{INTERNAL_ERROR, ScanEvent, ScanWarning, StageStats};
use crate::http::transport::Origin;
use crate::model::{DiscoveredEndpoint, ModelCard};

/// Channel capacity for hosts.
pub(crate) const HOST_CHANNEL: usize = 256;
/// Channel capacity for open ports.
pub(crate) const PORT_CHANNEL: usize = 256;
/// Channel capacity for endpoint contexts.
pub(crate) const ENDPOINT_CHANNEL: usize = 64;
/// Channel capacity for events.
pub(crate) const EVENT_CHANNEL: usize = 1024;

/// Per-host state shared by Identify and Enrich for the same host.
#[derive(Debug)]
pub(crate) struct HostCtx {
    /// Limits concurrent HTTP requests to this host.
    pub(crate) per_host: Arc<Semaphore>,
}

impl HostCtx {
    pub(crate) fn new(permits: usize) -> Self {
        Self {
            per_host: Arc::new(Semaphore::new(permits)),
        }
    }
}

/// The per-scan map of host contexts. Entries are `Weak`: a context lives as long as some endpoint
/// holds an `Arc` to it.
#[derive(Debug, Default)]
pub(crate) struct HostMap {
    entries: Mutex<HashMap<IpAddr, Weak<HostCtx>>>,
}

impl HostMap {
    /// Returns the live context for `ip`, creating one with `permits` per-host permits if needed.
    pub(crate) fn get_or_create(&self, ip: IpAddr, permits: usize) -> Arc<HostCtx> {
        let mut entries = self.entries.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(live) = entries.get(&ip).and_then(Weak::upgrade) {
            return live;
        }
        let ctx = Arc::new(HostCtx::new(permits));
        entries.insert(ip, Arc::downgrade(&ctx));
        ctx
    }
}

/// A handle through which a stage updates its counters.
#[derive(Debug, Clone)]
pub(crate) struct StageStatsHandle(Arc<Mutex<StageStats>>);

impl StageStatsHandle {
    pub(crate) fn new() -> Self {
        Self(Arc::new(Mutex::new(StageStats::zeroed())))
    }

    /// Applies `f` to the counters.
    pub(crate) fn update(&self, f: impl FnOnce(&mut StageStats)) {
        f(&mut self.0.lock().unwrap_or_else(PoisonError::into_inner));
    }

    /// A copy of the counters.
    pub(crate) fn snapshot(&self) -> StageStats {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

/// Sends events, never blocking cancellation: every send races the cancel token.
#[derive(Debug, Clone)]
pub(crate) struct EventSink {
    tx: mpsc::Sender<ScanEvent>,
    cancel: CancelToken,
    tap: Option<Arc<dyn EventTap>>,
}

impl EventSink {
    #[cfg(test)]
    pub(crate) fn new(tx: mpsc::Sender<ScanEvent>, cancel: CancelToken) -> Self {
        Self {
            tx,
            cancel,
            tap: None,
        }
    }

    /// A sink whose events pass through `tap` first (the scan ledger).
    pub(crate) fn tapped(
        tx: mpsc::Sender<ScanEvent>,
        cancel: CancelToken,
        tap: Arc<dyn EventTap>,
    ) -> Self {
        Self {
            tx,
            cancel,
            tap: Some(tap),
        }
    }

    /// Whether the receiving side has been dropped.
    pub(crate) fn is_closed(&self) -> bool {
        self.tx.is_closed()
    }

    /// Sends `event`. Returns `false` when the scan was cancelled or the receiver is gone.
    ///
    /// A tap may drop the event or add events after it. Those are sent in order, and the result is
    /// `false` as soon as one send fails.
    pub(crate) async fn send(&self, event: ScanEvent) -> bool {
        let events = match &self.tap {
            Some(tap) => tap.observe(event),
            None => vec![event],
        };
        for event in events {
            let sent = tokio::select! {
                // Cancellation first: a send on a cancelled scan fails the same way every time, even
                // when the channel has room.
                biased;
                () = self.cancel.cancelled() => false,
                sent = self.tx.send(event) => sent.is_ok(),
            };
            if !sent {
                return false;
            }
        }
        true
    }
}

/// The warning for a task that panicked, which the ledger counts in `ScanSummary::internal_errors`.
///
/// The warning needs a URL. With `ip` it is `http://<ip>/`; without one it is
/// `llm-discovery-internal://<stage>/`, which names the stage and no endpoint. `None` only if the
/// URL cannot be built, which does not happen for these inputs.
pub(crate) fn internal_error_warning(stage: Capability, ip: Option<IpAddr>) -> Option<ScanWarning> {
    let mut url = match ip {
        Some(_) => Url::parse("http://localhost/").ok()?,
        None => {
            let name = format!("{stage:?}").to_lowercase();
            Url::parse(&format!("llm-discovery-internal://{name}/")).ok()?
        }
    };
    if let Some(ip) = ip {
        url.set_ip_host(ip).ok()?;
    }
    Some(ScanWarning::EndpointError {
        url,
        stage,
        message: INTERNAL_ERROR.to_owned(),
    })
}

/// Handles the outcome of joining a stage-internal task: a panic is logged and reported as an
/// internal error (rule M5). Cancellation is the normal way tasks are stopped and is ignored.
///
/// Returns whether the task panicked.
pub(crate) async fn report_join_error(
    events: &EventSink,
    stage: Capability,
    ip: Option<IpAddr>,
    error: &JoinError,
) -> bool {
    if !error.is_panic() {
        return false;
    }
    tracing::error!(?stage, ?ip, "a stage task panicked");
    if let Some(warning) = internal_error_warning(stage, ip) {
        let _ = events.send(ScanEvent::Warning(warning)).await;
    }
    true
}

/// Everything a stage needs.
pub(crate) struct StageCtx<In, Out> {
    pub(crate) input: mpsc::Receiver<In>,
    pub(crate) output: mpsc::Sender<Out>,
    pub(crate) stats: StageStatsHandle,
    pub(crate) hosts: Arc<HostMap>,
    pub(crate) cancel: CancelToken,
    pub(crate) events: EventSink,
}

/// An identified endpoint on its way from Identify to Enrich.
///
/// Identify finishes all of its requests, drops its cache and every permit, and only then sends the
/// context (rule P1).
#[derive(Debug, Clone)]
pub(crate) struct EndpointCtx {
    pub(crate) origin: Origin,
    pub(crate) endpoint: DiscoveredEndpoint,
    /// The basic cards Identify listed, for Enrich to fill in.
    pub(crate) models: Vec<ModelCard>,
    pub(crate) host: Arc<HostCtx>,
    /// The credential Identify's session was accepted with, so Enrich keeps using it.
    pub(crate) credential: Option<Credential>,
}

// T0 lives in `pipeline::hints`, T1 in `pipeline::alive`, T2 in `pipeline::sweep` (`run_sweep`),
// and T3 and T4 in `pipeline::stages` (`run_identify`, `run_enrich`).

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_map_shares_live_contexts_and_recreates_dropped_ones() {
        let map = HostMap::default();
        let ip: IpAddr = "10.0.0.5".parse().unwrap();
        let a = map.get_or_create(ip, 2);
        let b = map.get_or_create(ip, 2);
        assert!(Arc::ptr_eq(&a, &b));
        assert_eq!(a.per_host.available_permits(), 2);
        drop((a, b));
        let c = map.get_or_create(ip, 3);
        assert_eq!(c.per_host.available_permits(), 3);
    }

    #[test]
    fn stats_handle_updates_are_visible_in_snapshots() {
        let stats = StageStatsHandle::new();
        let other = stats.clone();
        other.update(|s| s.requests += 2);
        assert_eq!(stats.snapshot().requests, 2);
    }

    #[tokio::test]
    async fn event_sink_delivers_and_reports_cancellation() {
        let (tx, mut rx) = mpsc::channel(1);
        let cancel = CancelToken::new();
        let sink = EventSink::new(tx, cancel.clone());
        let event = ScanEvent::Warning(crate::event::ScanWarning::HintsIgnored { count: 1 });
        assert!(sink.send(event.clone()).await);
        assert!(rx.recv().await.is_some());

        // Fill the channel, then cancel: a blocked send must return false instead of hanging.
        assert!(sink.send(event.clone()).await);
        cancel.cancel();
        assert!(!sink.send(event).await);
    }
}
