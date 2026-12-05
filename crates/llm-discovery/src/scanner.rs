//! Entry points: free functions, [`Scanner`], [`ScanStream`] and [`ModelAccumulator`].
//!
//! Step 1.0 declares the public shape. The bodies land in plan steps 2.3 (probe) and 3.3b (scans).

use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use futures_core::Stream;
use tokio::sync::mpsc;

use crate::cancel::CancelToken;
use crate::error::{ProbeError, ScanError};
use crate::event::ScanEvent;
use crate::model::DiscoveredModel;
use crate::options::ScanOptions;
use crate::outcome::{ProbeReport, ScanOutcome};
use crate::pipeline::SummaryState;
use crate::provider::Providers;
use crate::target::Targets;

/// Returns the models found.
///
/// An empty vector does not mean "nothing is there": servers that require credentials, or whose TLS
/// certificate was rejected, have no models and are not in this list. Use
/// `scan_stream(..).collect_all()` to get those endpoints and the warnings, or enable a `tracing`
/// subscriber: such cases are always logged at WARN.
///
/// Requires the Identify capability. Results are deduplicated, collapsed across same-machine
/// addresses and sorted by (host IP, port, model id).
///
/// # Errors
///
/// Returns a [`ScanError`] when the targets, options or capabilities are invalid, or the scan is
/// cancelled or exceeds its deadline.
pub async fn scan(
    providers: &Providers,
    targets: impl Into<Targets>,
) -> Result<Vec<DiscoveredModel>, ScanError> {
    let _ = (providers, targets.into());
    unimplemented!("scan lands in plan step 3.3b")
}

/// Like [`scan`], with explicit options.
///
/// # Errors
///
/// See [`scan`].
pub async fn scan_with(
    providers: &Providers,
    targets: impl Into<Targets>,
    options: &ScanOptions,
) -> Result<Vec<DiscoveredModel>, ScanError> {
    let _ = (providers, targets.into(), options);
    unimplemented!("scan_with lands in plan step 3.3b")
}

/// Starts a scan and returns its events.
///
/// # Errors
///
/// Returns a [`ScanError`] when the HTTP client cannot be built.
pub fn scan_stream(
    providers: &Providers,
    targets: impl Into<Targets>,
) -> Result<ScanStream, ScanError> {
    let _ = (providers, targets.into());
    unimplemented!("scan_stream lands in plan step 3.3b")
}

/// Like [`scan_stream`], with explicit options.
///
/// # Errors
///
/// See [`scan_stream`].
pub fn scan_stream_with(
    providers: &Providers,
    targets: impl Into<Targets>,
    options: &ScanOptions,
) -> Result<ScanStream, ScanError> {
    let _ = (providers, targets.into(), options);
    unimplemented!("scan_stream_with lands in plan step 3.3b")
}

/// Probes one endpoint with the built-in providers and default options.
///
/// Accepts `http(s)://host[:port][/path]` (any path is ignored) or `host:port`.
///
/// # Errors
///
/// Returns a [`ProbeError`] describing why the endpoint could not be probed.
pub async fn probe(url: &str) -> Result<ProbeReport, ProbeError> {
    let _ = url;
    unimplemented!("probe lands in plan step 2.3")
}

/// Probes one endpoint with explicit providers and options.
///
/// # Errors
///
/// See [`probe`].
pub async fn probe_with(
    url: &str,
    providers: &Providers,
    options: &ScanOptions,
) -> Result<ProbeReport, ProbeError> {
    let _ = (url, providers, options);
    unimplemented!("probe_with lands in plan step 2.3")
}

/// Runs scans with one reusable, immutable client, registry and option set.
#[derive(Clone)]
pub struct Scanner {
    inner: Arc<ScannerInner>,
}

struct ScannerInner {
    providers: Providers,
    options: ScanOptions,
}

impl Scanner {
    /// Builds a scanner.
    ///
    /// # Errors
    ///
    /// Fails only on environment problems: TLS configuration or root store loading
    /// (`ScanError::HttpClient`).
    pub fn new(providers: Providers, options: ScanOptions) -> Result<Self, ScanError> {
        Ok(Self {
            inner: Arc::new(ScannerInner { providers, options }),
        })
    }

    /// Runs a scan and returns the models. See [`scan`].
    ///
    /// # Errors
    ///
    /// See [`scan`].
    pub async fn scan(
        &self,
        targets: impl Into<Targets>,
    ) -> Result<Vec<DiscoveredModel>, ScanError> {
        let _ = (&self.inner.providers, &self.inner.options, targets.into());
        unimplemented!("Scanner::scan lands in plan step 3.3b")
    }

    /// Like [`scan`](Scanner::scan), cancellable through `cancel`. Cancelling one scan never
    /// affects another on the same scanner.
    ///
    /// # Errors
    ///
    /// See [`scan`].
    pub async fn scan_with_cancel(
        &self,
        targets: impl Into<Targets>,
        cancel: &CancelToken,
    ) -> Result<Vec<DiscoveredModel>, ScanError> {
        let _ = (targets.into(), cancel);
        unimplemented!("Scanner::scan_with_cancel lands in plan step 3.3b")
    }

    /// Starts a scan and returns its events.
    ///
    /// # Errors
    ///
    /// Returns a [`ScanError`] when the scan cannot be started.
    pub fn scan_stream(&self, targets: impl Into<Targets>) -> Result<ScanStream, ScanError> {
        let _ = targets.into();
        unimplemented!("Scanner::scan_stream lands in plan step 3.3b")
    }

    /// Probes one endpoint. See [`probe`].
    ///
    /// # Errors
    ///
    /// See [`probe`].
    pub async fn probe(&self, url: &str) -> Result<ProbeReport, ProbeError> {
        let _ = url;
        unimplemented!("Scanner::probe lands in plan step 2.3")
    }
}

/// The events of a running scan.
///
/// **Poll this stream, or the scan pauses**: events are back-pressured. Dropping the stream cancels
/// the scan.
pub struct ScanStream {
    events: mpsc::Receiver<ScanEvent>,
    cancel: CancelToken,
    summary: Arc<SummaryState>,
}

impl ScanStream {
    /// The next event, or `None` after `Finished`. No `StreamExt` import needed.
    pub async fn next_event(&mut self) -> Option<ScanEvent> {
        let _ = (&mut self.events, &self.summary);
        unimplemented!("ScanStream::next_event lands in plan step 3.3b")
    }

    /// Cancels the scan.
    pub fn cancel(&self) {
        self.cancel.cancel();
    }

    /// A token that cancels this scan. It is a child of any token passed to `scan_with_cancel`.
    #[must_use]
    pub fn cancel_token(&self) -> CancelToken {
        self.cancel.clone()
    }

    /// Collects the models. Maps `ScanSummary::error` back to the typed [`ScanError`].
    ///
    /// # Errors
    ///
    /// Returns the scan's [`ScanError`], so a failed scan never looks like an empty one.
    pub async fn collect_models(self) -> Result<Vec<DiscoveredModel>, ScanError> {
        unimplemented!("ScanStream::collect_models lands in plan step 3.3b")
    }

    /// Collects everything the scan found. Maps `ScanSummary::error` back to the typed [`ScanError`].
    ///
    /// # Errors
    ///
    /// See [`collect_models`](ScanStream::collect_models).
    pub async fn collect_all(self) -> Result<ScanOutcome, ScanError> {
        unimplemented!("ScanStream::collect_all lands in plan step 3.3b")
    }
}

impl Stream for ScanStream {
    type Item = ScanEvent;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let _ = cx;
        unimplemented!("ScanStream polling lands in plan step 3.3b")
    }
}

/// Incremental upsert, dedupe and collapse helper for custom stream consumers.
#[derive(Debug, Default)]
pub struct ModelAccumulator {
    models: Vec<DiscoveredModel>,
}

impl ModelAccumulator {
    /// Applies one event. Returns `true` when the model set changed.
    pub fn push(&mut self, ev: &ScanEvent) -> bool {
        let _ = ev;
        unimplemented!("ModelAccumulator::push lands in plan step 1.5")
    }

    /// The current models: deduplicated, collapsed and sorted.
    #[must_use]
    pub fn models(&self) -> Vec<DiscoveredModel> {
        self.models.clone()
    }
}
