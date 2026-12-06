//! A blocking mirror of the async API, behind the `blocking` feature.
//!
//! Every call runs on a private multi-thread runtime (two workers, created on first use and kept for
//! the life of the process). The scan is *spawned* onto it and the caller waits on a channel, so
//! these functions are legal from any thread, including `spawn_blocking` threads and plain
//! `#[test]`s. They never enter the runtime with a blocking call of its own.
//!
//! Calling them from an async worker thread blocks that worker for the duration of the call. That is
//! an anti-pattern, but it cannot deadlock, because the scan runs on the private runtime.

use std::sync::OnceLock;
use std::sync::mpsc::{self, Receiver, SyncSender, TrySendError};
use std::time::Duration;

use tokio::runtime::{Builder, Runtime};

use crate::cancel::CancelToken;
use crate::error::{ProbeError, ScanError};
use crate::event::ScanEvent;
use crate::model::DiscoveredModel;
use crate::options::ScanOptions;
use crate::outcome::ProbeReport;
use crate::provider::Providers;
use crate::scanner::{self, ScanStream};
use crate::target::Targets;

/// Events buffered between the scan and a [`ScanIter`]. A slow consumer pauses the scan.
const ITER_BUFFER: usize = 256;

/// How long the forwarding task waits before retrying a full buffer.
const FULL_RETRY: Duration = Duration::from_millis(5);

static RUNTIME: OnceLock<Result<Runtime, String>> = OnceLock::new();

fn runtime() -> Result<&'static Runtime, String> {
    RUNTIME
        .get_or_init(|| {
            Builder::new_multi_thread()
                .worker_threads(2)
                .thread_name("llm-discovery-blocking")
                .enable_all()
                .build()
                .map_err(|e| format!("failed to start the blocking runtime: {e}"))
        })
        .as_ref()
        .map_err(Clone::clone)
}

fn runtime_error(message: String) -> ScanError {
    ScanError::HttpClient(message.into())
}

/// Returns the models found. See [`crate::scan`].
///
/// # Errors
///
/// See [`crate::scan`].
pub fn scan(
    providers: &Providers,
    targets: impl Into<Targets>,
) -> Result<Vec<DiscoveredModel>, ScanError> {
    scan_with(providers, targets, &ScanOptions::default())
}

/// Like [`scan`], with explicit options.
///
/// # Errors
///
/// See [`crate::scan`].
pub fn scan_with(
    providers: &Providers,
    targets: impl Into<Targets>,
    options: &ScanOptions,
) -> Result<Vec<DiscoveredModel>, ScanError> {
    let runtime = runtime().map_err(runtime_error)?;
    let (providers, targets, options) = (providers.clone(), targets.into(), options.clone());
    let (tx, rx) = mpsc::channel();
    runtime.spawn(async move {
        let result = scanner::scan_with(&providers, targets, &options).await;
        let _ = tx.send(result);
    });
    rx.recv()
        .unwrap_or_else(|_| Err(runtime_error("the scan task ended without a result".into())))
}

/// Starts a scan and returns its events as an iterator.
///
/// Dropping the iterator cancels the scan.
///
/// # Errors
///
/// Returns a [`ScanError`] when the scan cannot be started.
pub fn scan_iter(
    providers: &Providers,
    targets: impl Into<Targets>,
) -> Result<ScanIter, ScanError> {
    scan_iter_with(providers, targets, &ScanOptions::default())
}

/// Like [`scan_iter`], with explicit options.
///
/// # Errors
///
/// See [`scan_iter`].
pub fn scan_iter_with(
    providers: &Providers,
    targets: impl Into<Targets>,
    options: &ScanOptions,
) -> Result<ScanIter, ScanError> {
    let runtime = runtime().map_err(runtime_error)?;
    // The stream spawns its driver onto the current runtime, so create it inside the private one.
    let stream = {
        let _enter = runtime.enter();
        scanner::scan_stream_with(providers, targets, options)?
    };
    let cancel = stream.cancel_token();
    let (tx, rx) = mpsc::sync_channel(ITER_BUFFER);
    runtime.spawn(forward(stream, tx));
    Ok(ScanIter { events: rx, cancel })
}

/// Moves events from the stream into the iterator's bounded buffer without ever blocking a worker
/// thread: a full buffer is retried after a short sleep, which is how a slow consumer pauses the
/// scan. It ends when the stream does, or when the iterator is dropped.
async fn forward(mut stream: ScanStream, tx: SyncSender<ScanEvent>) {
    while let Some(event) = stream.next_event().await {
        let mut pending = event;
        loop {
            match tx.try_send(pending) {
                Ok(()) => break,
                Err(TrySendError::Disconnected(_)) => return,
                Err(TrySendError::Full(back)) => {
                    pending = back;
                    tokio::time::sleep(FULL_RETRY).await;
                }
            }
        }
    }
}

/// The events of a running scan, as a blocking iterator. Dropping it cancels the scan.
///
/// **Iterate it, or the scan pauses**: the buffer between them holds 256 events.
pub struct ScanIter {
    events: Receiver<ScanEvent>,
    cancel: CancelToken,
}

impl ScanIter {
    /// Cancels the scan. The iterator then ends after `Finished`.
    pub fn cancel(&self) {
        self.cancel.cancel();
    }

    /// A token that cancels this scan.
    #[must_use]
    pub fn cancel_token(&self) -> CancelToken {
        self.cancel.clone()
    }
}

impl Iterator for ScanIter {
    type Item = ScanEvent;

    fn next(&mut self) -> Option<ScanEvent> {
        self.events.recv().ok()
    }
}

impl Drop for ScanIter {
    fn drop(&mut self) {
        self.cancel.cancel();
    }
}

/// Probes one endpoint with the built-in providers. See [`crate::probe`].
///
/// # Errors
///
/// See [`crate::probe`].
pub fn probe(url: &str) -> Result<ProbeReport, ProbeError> {
    probe_with(url, &Providers::builtin(), &ScanOptions::default())
}

/// Probes one endpoint with explicit providers and options.
///
/// # Errors
///
/// See [`crate::probe`].
pub fn probe_with(
    url: &str,
    providers: &Providers,
    options: &ScanOptions,
) -> Result<ProbeReport, ProbeError> {
    let runtime = runtime()
        .map_err(|message| crate::pipeline::probe::client_error(url, &runtime_error(message)))?;
    let (url, providers, options) = (url.to_owned(), providers.clone(), options.clone());
    let (tx, rx) = mpsc::channel();
    runtime.spawn(async move {
        let result = scanner::probe_with(&url, &providers, &options).await;
        let _ = tx.send(result);
    });
    rx.recv().unwrap_or(Err(ProbeError::Cancelled))
}

/// The number of tasks alive on the private runtime. Test hook, behind the `__test-support` feature.
#[cfg(feature = "__test-support")]
#[doc(hidden)]
#[must_use]
pub fn alive_tasks() -> usize {
    runtime().map_or(0, |r| r.metrics().num_alive_tasks())
}
