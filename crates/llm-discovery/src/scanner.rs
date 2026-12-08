//! Entry points: free functions, [`Scanner`], [`ScanStream`] and [`ModelAccumulator`].
//!
//! Step 1.0 declares the public shape. The bodies land in plan steps 2.3 (probe) and 3.3b (scans).

use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::collections::btree_map::Entry;
use std::pin::Pin;
use std::sync::{Arc, OnceLock};
use std::task::{Context, Poll};
use std::time::Instant;

use futures_core::Stream;
use tokio::runtime::Handle;
use tokio::sync::mpsc;
use tokio::task::AbortHandle;
use url::Url;

use crate::cancel::CancelToken;
use crate::capability::Capability;
use crate::collect::Collector;
use crate::error::{ProbeError, ScanError};
use crate::event::{ScanEvent, ScanSummary};
use crate::http::client::{HttpTransport, TransportConfig};
use crate::http::tls::TrustMode;
use crate::model::DiscoveredModel;
use crate::options::ScanOptions;
use crate::outcome::{ProbeReport, ScanOutcome, sort_models};
use crate::pipeline::SummaryState;
use crate::pipeline::driver::{Backends, ScanInput, empty_summary, run_scan};
use crate::pipeline::identify::Env;
use crate::pipeline::limits::MemoryBudget;
use crate::pipeline::probe;
use crate::pipeline::stage::EVENT_CHANNEL;
use crate::provider::Providers;
use crate::target::Targets;
use crate::target::resolve::{Resolve, SystemResolver};

/// Returns the models found. An empty vector does not mean "nothing is there": servers that require credentials, or whose TLS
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
    scan_with(providers, targets, &ScanOptions::default()).await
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
    require_identify(options)?;
    Scanner::for_free_function(providers, options)?
        .start(targets.into(), None)?
        .collect_models()
        .await
}

/// Starts a scan and returns its events.
///
/// **Poll the stream, or the scan pauses**: events are back-pressured. Dropping the stream cancels
/// the scan.
///
/// # Runtime
///
/// The scan runs on the current tokio runtime, which must have its I/O and time drivers enabled
/// (`Builder::enable_all`, or `#[tokio::main]`). On a runtime without them every connect panics;
/// that is reported as `ScanSummary::internal_errors` and `EndpointError` warnings, and the scan
/// finds nothing.
///
/// # Errors
///
/// Returns a [`ScanError`] when the HTTP client cannot be built, or `NoRuntime` when called outside
/// a tokio runtime. Failures of the scan itself (an unresolvable target, an empty scope) arrive as
/// a lone `Finished` event whose summary carries the `error`; `collect_*` return them typed.
pub fn scan_stream(
    providers: &Providers,
    targets: impl Into<Targets>,
) -> Result<ScanStream, ScanError> {
    scan_stream_with(providers, targets, &ScanOptions::default())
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
    Scanner::for_free_function(providers, options)?.start(targets.into(), None)
}

/// `scan` and its relatives need the models, so they refuse a capability set without Identify
/// before any network activity.
fn require_identify(options: &ScanOptions) -> Result<(), ScanError> {
    if options.capabilities.contains(Capability::Identify) {
        Ok(())
    } else {
        Err(ScanError::IdentifyRequired)
    }
}

/// Probes one endpoint with the built-in providers and default options.
///
/// Accepts `http(s)://host[:port][/path]` (any path is ignored) or `host:port`.
///
/// # Errors
///
/// Returns a [`ProbeError`] describing why the endpoint could not be probed.
pub async fn probe(url: &str) -> Result<ProbeReport, ProbeError> {
    probe_with(url, &Providers::builtin(), &ScanOptions::default()).await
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
    // A bad URL is reported before anything about the client, so the caller fixes the input first.
    let scanner =
        Scanner::for_free_function(providers, options).map_err(|e| probe::client_error(url, &e))?;
    scanner.probe(url).await
}

/// How server certificates are checked under `options`: accepting any certificate wins, then
/// custom CAs on top of the bundled roots, then the platform verifier.
fn trust_mode(options: &ScanOptions) -> TrustMode {
    if options.accept_invalid_certs {
        TrustMode::AcceptInvalid
    } else if options.ca_certs.is_empty() {
        TrustMode::Platform
    } else {
        TrustMode::WebpkiPlusCustom(options.ca_certs.clone())
    }
}

fn transport_config(options: &ScanOptions) -> TransportConfig {
    TransportConfig {
        connect_timeout_max: options.connect_timeout.max(),
        user_agent: options.limits.user_agent.clone(),
        fingerprint_bytes: options.limits.fingerprint_response_bytes,
        max_bytes: options.limits.max_response_bytes,
    }
}

fn build_transport(options: &ScanOptions) -> Result<HttpTransport, ScanError> {
    HttpTransport::new(&trust_mode(options), transport_config(options))
        .map_err(|e| ScanError::HttpClient(Box::new(e)))
}

/// The process-wide default client: the platform verifier and the default timeouts.
static DEFAULT_TRANSPORT: OnceLock<Arc<HttpTransport>> = OnceLock::new();

/// The transport a free function uses: the shared default when nothing TLS-relevant (trust
/// settings, connect timeout, user agent) differs from the defaults, so `scan()` in a loop does not
/// reload root stores; otherwise one of its own. Body caps are applied per scan, so they never
/// force a new client.
fn shared_transport(options: &ScanOptions) -> Result<Arc<HttpTransport>, ScanError> {
    let defaults = transport_config(&ScanOptions::default());
    let wanted = transport_config(options);
    let is_default = !options.accept_invalid_certs
        && options.ca_certs.is_empty()
        && wanted.connect_timeout_max == defaults.connect_timeout_max
        && wanted.user_agent == defaults.user_agent;
    if !is_default {
        return build_transport(options).map(Arc::new);
    }
    if let Some(shared) = DEFAULT_TRANSPORT.get() {
        return Ok(Arc::clone(shared));
    }
    let built = Arc::new(build_transport(options)?);
    Ok(Arc::clone(DEFAULT_TRANSPORT.get_or_init(|| built)))
}

/// Runs scans with one reusable, immutable client, registry and option set.
///
/// Scans started from one `Scanner` (or from several) at the same time each size their pools from
/// the process's whole file-descriptor budget, so they compete for descriptors instead of
/// sharing a plan. Split `connect_concurrency` and `identify_concurrency` between them.
#[derive(Clone)]
pub struct Scanner {
    inner: Arc<ScannerInner>,
}

struct ScannerInner {
    providers: Providers,
    options: ScanOptions,
    /// The TLS configuration, built once. Each probe or scan makes its own clients from it.
    transport: Arc<HttpTransport>,
}

impl Scanner {
    /// Builds a scanner.
    ///
    /// # Errors
    ///
    /// Fails only on environment problems: TLS configuration or root store loading
    /// (`ScanError::HttpClient`).
    pub fn new(providers: Providers, options: ScanOptions) -> Result<Self, ScanError> {
        let transport = Arc::new(build_transport(&options)?);
        Ok(Self::from_parts(providers, options, transport))
    }

    /// A scanner for a free function: same as [`Scanner::new`], but sharing the default client.
    fn for_free_function(providers: &Providers, options: &ScanOptions) -> Result<Self, ScanError> {
        let transport = shared_transport(options)?;
        Ok(Self::from_parts(
            providers.clone(),
            options.clone(),
            transport,
        ))
    }

    fn from_parts(
        providers: Providers,
        options: ScanOptions,
        transport: Arc<HttpTransport>,
    ) -> Self {
        Self {
            inner: Arc::new(ScannerInner {
                providers,
                options,
                transport,
            }),
        }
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
        require_identify(&self.inner.options)?;
        self.start(targets.into(), None)?.collect_models().await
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
        require_identify(&self.inner.options)?;
        self.start(targets.into(), Some(cancel))?
            .collect_models()
            .await
    }

    /// Starts a scan and returns its events.
    ///
    /// **Poll the stream, or the scan pauses**: events are back-pressured.
    ///
    /// # Errors
    ///
    /// Returns a [`ScanError`] when the scan cannot be started (`NoRuntime` outside a tokio runtime).
    pub fn scan_stream(&self, targets: impl Into<Targets>) -> Result<ScanStream, ScanError> {
        self.start(targets.into(), None)
    }

    /// Starts one scan: its own transport state, memory budget and cancel token (a child of
    /// `parent`), and a driver task on the current runtime.
    fn start(
        &self,
        targets: Targets,
        parent: Option<&CancelToken>,
    ) -> Result<ScanStream, ScanError> {
        let inner = &self.inner;
        let limits = &inner.options.limits;
        let transport = inner
            .transport
            .begin_scan()
            .with_caps(limits.fingerprint_response_bytes, limits.max_response_bytes)
            .with_memory_budget(MemoryBudget::new(limits.memory_budget_bytes));
        let input = ScanInput {
            providers: inner.providers.clone(),
            options: inner.options.clone(),
            targets,
        };
        ScanStream::spawn(
            input,
            Backends::real(Arc::new(transport)),
            SystemResolver,
            parent,
        )
    }

    /// Probes one endpoint. See [`probe`].
    ///
    /// # Errors
    ///
    /// See [`probe`].
    pub async fn probe(&self, url: &str) -> Result<ProbeReport, ProbeError> {
        let inner = &self.inner;
        let limits = &inner.options.limits;
        // The probe's clients, pools and pin entries are its own and are dropped when it ends.
        let transport = inner
            .transport
            .begin_scan()
            .with_caps(limits.fingerprint_response_bytes, limits.max_response_bytes)
            .with_memory_budget(MemoryBudget::new(limits.memory_budget_bytes));
        let cancel = CancelToken::new();
        let env = Env {
            transport: &transport,
            providers: &inner.providers,
            options: &inner.options,
            cancel: &cancel,
            global_http: None,
        };
        let result = probe::probe_url(&env, &SystemResolver, url).await;
        drop(env);
        transport.end();
        result
    }
}

/// The events of a running scan.
///
/// **Poll this stream, or the scan pauses**: events are back-pressured. Dropping the stream cancels
/// the scan. `Finished` is always the last event, and is yielded exactly once.
pub struct ScanStream {
    events: mpsc::Receiver<ScanEvent>,
    cancel: CancelToken,
    summary: Arc<SummaryState>,
    driver: AbortHandle,
    began: Instant,
    scan_id: String,
    /// The typed error of a scan that failed before `Started`, taken with the summary.
    failure: Option<ScanError>,
    finished: bool,
}

impl ScanStream {
    /// Spawns the driver onto the current runtime.
    pub(crate) fn spawn<R: Resolve + 'static>(
        input: ScanInput,
        backends: Backends,
        resolver: R,
        parent: Option<&CancelToken>,
    ) -> Result<Self, ScanError> {
        let runtime = Handle::try_current().map_err(|_| ScanError::NoRuntime)?;
        let cancel = parent.map_or_else(CancelToken::new, CancelToken::child);
        let (tx, events) = mpsc::channel(EVENT_CHANNEL);
        let summary = Arc::new(SummaryState::default());
        let task = runtime.spawn({
            let cancel = cancel.clone();
            let summary = Arc::clone(&summary);
            async move { run_scan(input, backends, &resolver, tx, cancel, summary).await }
        });
        Ok(Self {
            events,
            cancel,
            summary,
            driver: task.abort_handle(),
            began: Instant::now(),
            scan_id: String::new(),
            failure: None,
            finished: false,
        })
    }

    /// The next event, or `None` after `Finished`. No `StreamExt` import needed.
    ///
    /// **Poll the stream, or the scan pauses.** Cancel-safe: dropping the future loses no event.
    pub async fn next_event(&mut self) -> Option<ScanEvent> {
        std::future::poll_fn(|cx| self.poll_event(cx)).await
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
        self.collect_all().await.map(|outcome| outcome.models)
    }

    /// Collects everything the scan found. Maps `ScanSummary::error` back to the typed [`ScanError`].
    ///
    /// # Errors
    ///
    /// See [`collect_models`](ScanStream::collect_models).
    pub async fn collect_all(mut self) -> Result<ScanOutcome, ScanError> {
        let mut collector = Collector::default();
        while let Some(event) = self.next_event().await {
            collector.push(&event);
        }
        collector.finish(self.failure.take())
    }

    fn poll_event(&mut self, cx: &mut Context<'_>) -> Poll<Option<ScanEvent>> {
        if self.finished {
            return Poll::Ready(None);
        }
        match self.events.poll_recv(cx) {
            Poll::Pending => Poll::Pending,
            Poll::Ready(Some(event)) => {
                if let ScanEvent::Started { scan_id, .. } = &event {
                    self.scan_id.clone_from(scan_id);
                }
                Poll::Ready(Some(event))
            }
            Poll::Ready(None) => {
                self.finished = true;
                Poll::Ready(Some(ScanEvent::Finished(self.final_summary())))
            }
        }
    }

    /// The summary the driver recorded. If the driver died without one (a panic), the scan is
    /// reported as cancelled rather than as an empty success.
    fn final_summary(&mut self) -> ScanSummary {
        self.failure = self.summary.take_error();
        self.summary.take_summary().unwrap_or_else(|| {
            tracing::error!("the scan task ended without a summary");
            let mut summary = empty_summary(self.scan_id.clone(), self.began, None);
            summary.cancelled = true;
            summary
        })
    }
}

impl Drop for ScanStream {
    fn drop(&mut self) {
        // Cooperative first, then the hard stop: dropping a task's `JoinHandle` only detaches it.
        self.cancel.cancel();
        self.driver.abort();
    }
}

impl Stream for ScanStream {
    type Item = ScanEvent;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.get_mut().poll_event(cx)
    }
}

/// Incremental upsert, dedupe and collapse helper for custom stream consumers.
#[derive(Debug, Default)]
pub struct ModelAccumulator {
    models: BTreeMap<(Url, String), DiscoveredModel>,
    aliases: BTreeSet<Url>,
}

impl ModelAccumulator {
    /// Applies one event. Returns `true` when the model set changed.
    ///
    /// - `ModelFound` inserts a model unless its key is already present (a duplicate never
    ///   replaces a card, so it cannot undo an enrichment).
    /// - `ModelEnriched` replaces the card for the same key.
    /// - `EndpointAliased` drops every model of the alias endpoint, including models that arrived
    ///   before the event, and ignores later ones.
    ///
    /// Every other event leaves the set unchanged.
    pub fn push(&mut self, ev: &ScanEvent) -> bool {
        match ev {
            ScanEvent::ModelFound { model } => {
                if self.aliases.contains(model.base_url()) {
                    return false;
                }
                match self.models.entry(model.key()) {
                    Entry::Occupied(_) => false,
                    Entry::Vacant(slot) => {
                        slot.insert(model.clone());
                        true
                    }
                }
            }
            ScanEvent::ModelEnriched { model } => {
                if self.aliases.contains(model.base_url()) {
                    return false;
                }
                self.models.insert(model.key(), model.clone()) != Some(model.clone())
            }
            ScanEvent::EndpointAliased { alias, .. } => {
                let fresh = self.aliases.insert(alias.clone());
                let before = self.models.len();
                self.models.retain(|(origin, _), _| origin != alias);
                fresh && before != self.models.len()
            }
            _ => false,
        }
    }

    /// The current models: deduplicated, collapsed and sorted by (host IP, port, model id).
    #[must_use]
    pub fn models(&self) -> Vec<DiscoveredModel> {
        let mut out: Vec<DiscoveredModel> = self.models.values().cloned().collect();
        sort_models(&mut out);
        out
    }
}

#[cfg(test)]
mod stream_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::tests::sample_model;

    fn found(m: &DiscoveredModel) -> ScanEvent {
        ScanEvent::ModelFound { model: m.clone() }
    }

    fn enriched(m: &DiscoveredModel) -> ScanEvent {
        ScanEvent::ModelEnriched { model: m.clone() }
    }

    fn on(host: &str, id: &str) -> DiscoveredModel {
        let mut m = sample_model();
        m.endpoint.host = crate::target::HostRef::from_ip(host.parse().unwrap());
        m.endpoint.base_url = Url::parse(&format!("http://{host}:11434")).unwrap();
        m.card.id = id.to_owned();
        m
    }

    #[test]
    fn duplicate_found_does_not_change_the_set() {
        let mut acc = ModelAccumulator::default();
        let m = sample_model();
        assert!(acc.push(&found(&m)));
        assert!(!acc.push(&found(&m)));
        assert_eq!(acc.models(), vec![m]);
    }

    #[test]
    fn enrichment_replaces_and_a_later_duplicate_found_cannot_undo_it() {
        let mut acc = ModelAccumulator::default();
        let basic = sample_model();
        let mut rich = basic.clone();
        rich.card.display_name = Some("Llama".into());
        assert!(acc.push(&found(&basic)));
        assert!(acc.push(&enriched(&rich)));
        assert!(!acc.push(&enriched(&rich)));
        assert!(!acc.push(&found(&basic)));
        assert_eq!(acc.models(), vec![rich]);
    }

    #[test]
    fn enrichment_without_a_prior_found_still_inserts() {
        let mut acc = ModelAccumulator::default();
        assert!(acc.push(&enriched(&sample_model())));
        assert_eq!(acc.models().len(), 1);
    }

    #[test]
    fn alias_models_are_dropped_whichever_order_the_events_arrive() {
        let canon = on("127.0.0.1", "m");
        let alias = on("192.168.1.20", "m");
        let aliased = ScanEvent::EndpointAliased {
            canonical: canon.base_url().clone(),
            alias: alias.base_url().clone(),
        };

        // The alias's model arrives before the aliasing event.
        let mut acc = ModelAccumulator::default();
        assert!(acc.push(&found(&canon)));
        assert!(acc.push(&found(&alias)));
        assert!(acc.push(&aliased));
        assert!(!acc.push(&aliased));
        assert_eq!(acc.models(), vec![canon.clone()]);

        // The aliasing event arrives first; later alias events are ignored.
        let mut acc = ModelAccumulator::default();
        assert!(!acc.push(&aliased));
        assert!(acc.push(&found(&canon)));
        assert!(!acc.push(&found(&alias)));
        assert!(!acc.push(&enriched(&alias)));
        assert_eq!(acc.models(), vec![canon]);
    }

    #[test]
    fn models_come_out_sorted_and_other_events_are_ignored() {
        let mut acc = ModelAccumulator::default();
        for m in [
            on("10.0.0.9", "b"),
            on("10.0.0.9", "a"),
            on("10.0.0.1", "z"),
        ] {
            acc.push(&found(&m));
        }
        let ids: Vec<_> = acc
            .models()
            .iter()
            .map(|m| (m.endpoint.host.ip.to_string(), m.id().to_owned()))
            .collect();
        assert_eq!(
            ids,
            [
                ("10.0.0.1".to_owned(), "z".to_owned()),
                ("10.0.0.9".to_owned(), "a".to_owned()),
                ("10.0.0.9".to_owned(), "b".to_owned()),
            ]
        );
        let warning = ScanEvent::Warning(crate::event::ScanWarning::HintsIgnored { count: 1 });
        assert!(!acc.push(&warning));
    }
}
