//! The per-endpoint request layer shared by Identify and Enrich (TRD 3.6.4, 3.6.5).
//!
//! A [`Fetcher`] wraps a [`Transport`] with everything an endpoint's requests have in common: one
//! deadline for the whole step, one request budget that counts every attempt (retries and
//! authenticated retries included), a small response cache, the per-host and global HTTP permits
//! (acquired per request and never held across anything else), and cancellation.
//!
//! The cache stores parsed responses. Identify's cache is dropped before the endpoint is handed to
//! Enrich (rule P1), which starts its own.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use tokio::sync::Semaphore;
use tokio::time::Instant;
use url::Url;

use super::stage::HostCtx;
use crate::cancel::CancelToken;
use crate::capability::Capability;
use crate::credentials::Credential;
use crate::event::ScanWarning;
use crate::http::transport::{
    BodyClass, ConnectKind, FetchError, Fetched, Origin, ParsedBody, RequestSpec, TlsFailure,
    Transport,
};

/// The first pause after an out-of-descriptors error. It doubles up to [`EMFILE_BACKOFF_MAX`].
const EMFILE_BACKOFF: Duration = Duration::from_millis(5);
/// The longest pause after an out-of-descriptors error.
const EMFILE_BACKOFF_MAX: Duration = Duration::from_millis(200);

/// The bounds of one endpoint's step.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Bounds {
    /// The deadline for the whole step.
    pub(crate) deadline: Duration,
    /// The most requests, retries included.
    pub(crate) budget: u16,
    /// The timeout of one request.
    pub(crate) timeout: Duration,
    /// How many times a retryable failure is tried again.
    pub(crate) retries: u8,
    /// The most bytes of responses kept in the cache (`Limits::endpoint_cache_bytes`).
    pub(crate) cache_bytes: usize,
}

/// Why a request produced no response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Failure {
    /// The connection failed.
    Connect(ConnectKind),
    /// TLS failed.
    Tls(TlsFailure),
    /// A parse error, or EOF or reset before the headers.
    Protocol,
    /// The request timed out.
    Timeout,
    /// The body exceeded its cap.
    TooLarge,
    /// A redirect that policy refuses.
    Redirect,
    /// Any other transport error.
    Other,
}

impl From<FetchError> for Failure {
    fn from(e: FetchError) -> Self {
        match e {
            FetchError::Connect(kind) => Self::Connect(kind),
            FetchError::Tls(t) => Self::Tls(t),
            FetchError::Protocol => Self::Protocol,
            FetchError::Timeout => Self::Timeout,
            FetchError::BodyTooLarge => Self::TooLarge,
            FetchError::Redirect => Self::Redirect,
            // Emfile is retried inside the fetcher and never surfaces, and neither does
            // `BudgetExhausted`: it becomes the inconclusive `Resp::Exhausted` and is never a
            // `Failure`, so resource pressure cannot read as "not this provider".
            FetchError::Emfile | FetchError::BudgetExhausted | FetchError::Other(_) => Self::Other,
        }
    }
}

impl Failure {
    fn retryable(&self) -> bool {
        matches!(
            self,
            Self::Timeout | Self::Protocol | Self::Other | Self::Connect(ConnectKind::Other)
        )
    }
}

/// What a request came to.
#[derive(Debug, Clone)]
pub(crate) enum Resp {
    /// A response arrived, with any status.
    Ok(Arc<Fetched>),
    /// The request failed.
    Failed(Failure),
    /// The request budget was spent; nothing was sent.
    Exhausted,
    /// The step deadline passed.
    DeadlinePassed,
    /// The scan was cancelled.
    Cancelled,
}

impl Resp {
    /// The response, when there is one.
    pub(crate) fn fetched(&self) -> Option<&Arc<Fetched>> {
        match self {
            Self::Ok(f) => Some(f),
            _ => None,
        }
    }

    /// The response when it is a 2xx.
    pub(crate) fn success(&self) -> Option<&Arc<Fetched>> {
        self.fetched().filter(|f| (200..300).contains(&f.status))
    }

    /// Whether the server answered 401 or 403.
    pub(crate) fn is_challenge(&self) -> bool {
        self.fetched()
            .is_some_and(|f| matches!(f.status, 401 | 403))
    }

    /// Whether the step cannot go on: the deadline passed, the budget is spent or the scan was
    /// cancelled.
    pub(crate) fn is_terminal(&self) -> bool {
        matches!(
            self,
            Self::Exhausted | Self::DeadlinePassed | Self::Cancelled
        )
    }
}

/// Counters a step reports into `StageStats`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Counters {
    /// Requests sent, retries included.
    pub(crate) requests: u64,
    /// Requests that carried a credential (also counted in `requests`).
    pub(crate) authenticated: u64,
    /// Requests that were retries.
    pub(crate) retries: u64,
    /// Requests that ended in an error.
    pub(crate) errors: u64,
    /// Requests that timed out.
    pub(crate) timed_out: u64,
    /// Out-of-descriptors errors absorbed.
    pub(crate) emfile: u64,
    /// The budget ran out.
    pub(crate) budget_exhausted: bool,
    /// A response exceeded its byte cap.
    pub(crate) too_large: bool,
    /// The deadline passed.
    pub(crate) deadline_hit: bool,
}

#[derive(Default)]
struct Inner {
    /// Requests sent without a credential.
    used: u16,
    /// Requests sent with one. They draw from their own pool of the same size, so a server that
    /// gates everything (and spends most of `used` on the anonymous pass) can still be read once
    /// a credential is accepted. An endpoint therefore sends at most twice its budget.
    used_authenticated: u16,
    cache: HashMap<String, Resp>,
    /// Bytes retained by the cached responses, against `Bounds::cache_bytes`.
    cache_held: usize,
    /// The path of the first response that exceeded its cap, for the one warning per endpoint.
    too_large_path: Option<String>,
    /// The scan's memory budget, not this endpoint's request budget, ran out.
    exhausted_by_memory: bool,
    counters: Counters,
}

impl Inner {
    fn pool(&mut self, authenticated: bool) -> &mut u16 {
        if authenticated {
            &mut self.used_authenticated
        } else {
            &mut self.used
        }
    }
}

/// The bytes a response keeps alive: its memory charge, or an estimate when it has none (canned
/// responses in tests, scans without a budget).
fn retained_bytes(fetched: &Fetched) -> usize {
    if let Some(charge) = &fetched.charge {
        return charge.bytes();
    }
    match &*fetched.body {
        ParsedBody::Empty => 0,
        ParsedBody::Text(text) => text.len(),
        ParsedBody::Json(value) => value.to_string().len(),
    }
}

enum Sent {
    Done(Result<Fetched, FetchError>),
    Deadline,
    Cancelled,
}

/// Sends the requests of one endpoint within its bounds.
///
/// Cloning-by-view: [`Fetcher::with_origin`] and [`Fetcher::with_auth`] return views that share the
/// deadline, the budget and the cache (keys carry the scheme and whether credentials were used).
pub(crate) struct Fetcher<'a> {
    transport: &'a dyn Transport,
    origin: Origin,
    host: Arc<HostCtx>,
    global: Option<Arc<Semaphore>>,
    cancel: &'a CancelToken,
    auth: Option<&'a Credential>,
    bounds: Bounds,
    deadline: Instant,
    inner: Arc<Mutex<Inner>>,
}

impl<'a> Fetcher<'a> {
    /// A fetcher whose deadline starts now.
    pub(crate) fn new(
        transport: &'a dyn Transport,
        origin: Origin,
        host: Arc<HostCtx>,
        global: Option<Arc<Semaphore>>,
        cancel: &'a CancelToken,
        bounds: Bounds,
    ) -> Self {
        Self {
            transport,
            origin,
            host,
            global,
            cancel,
            auth: None,
            bounds,
            deadline: Instant::now() + bounds.deadline,
            inner: Arc::default(),
        }
    }

    /// A view of the same step against another origin (the https attempt).
    pub(crate) fn with_origin(&self, origin: Origin) -> Fetcher<'a> {
        Fetcher {
            transport: self.transport,
            origin,
            host: Arc::clone(&self.host),
            global: self.global.clone(),
            cancel: self.cancel,
            auth: self.auth,
            bounds: self.bounds,
            deadline: self.deadline,
            inner: Arc::clone(&self.inner),
        }
    }

    /// A view that presents `credential` on every request.
    pub(crate) fn with_auth(&self, credential: &'a Credential) -> Fetcher<'a> {
        Fetcher {
            auth: Some(credential),
            ..self.with_origin(self.origin.clone())
        }
    }

    /// The origin requests go to.
    pub(crate) fn origin(&self) -> &Origin {
        &self.origin
    }

    /// Whether this view presents credentials.
    pub(crate) fn authenticated(&self) -> bool {
        self.auth.is_some()
    }

    /// The time left before the deadline.
    pub(crate) fn remaining(&self) -> Duration {
        self.deadline.saturating_duration_since(Instant::now())
    }

    /// Whether the step should stop asking: it was cancelled or the deadline passed.
    pub(crate) fn halted(&self) -> bool {
        self.cancel.is_cancelled() || self.lock().counters.deadline_hit
    }

    /// The per-request timeout.
    pub(crate) fn timeout(&self) -> Duration {
        self.bounds.timeout
    }

    /// The counters so far.
    pub(crate) fn counters(&self) -> Counters {
        self.lock().counters
    }

    /// The number of cached responses.
    #[cfg(test)]
    pub(crate) fn cache_len(&self) -> usize {
        self.lock().cache.len()
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn key(&self, req: &RequestSpec, class: BodyClass) -> String {
        let body = req
            .body
            .as_deref()
            .map(String::from_utf8_lossy)
            .unwrap_or_default();
        format!(
            "{:?}|{}|{:?}|{class:?}|{}|{body}",
            self.origin.scheme,
            u8::from(self.auth.is_some()),
            req.method,
            req.path,
        )
    }

    /// Sends `req`, or answers from the cache. `retry` allows retries of retryable failures.
    pub(crate) async fn fetch(&self, req: &RequestSpec, class: BodyClass, retry: bool) -> Resp {
        let key = self.key(req, class);
        if let Some(hit) = self.lock().cache.get(&key) {
            return hit.clone();
        }
        let resp = self.send_with_retries(req, class, retry).await;
        match &resp {
            Resp::Ok(fetched) => {
                // The cache holds at most `cache_bytes` of bodies per endpoint, so one hostile
                // endpoint cannot pin the scan's whole memory budget. A response that does not fit
                // is returned but not kept; asking for it again costs a request, and nothing else.
                let size = retained_bytes(fetched);
                let mut inner = self.lock();
                if inner.cache_held.saturating_add(size) <= self.bounds.cache_bytes {
                    inner.cache_held += size;
                    inner.cache.insert(key, resp.clone());
                }
            }
            Resp::Failed(_) => {
                self.lock().cache.insert(key, resp.clone());
            }
            Resp::Exhausted | Resp::DeadlinePassed | Resp::Cancelled => {}
        }
        resp
    }

    /// Whether a request was given up because the scan's memory budget was full (PR #18 review M4).
    pub(crate) fn memory_exhausted(&self) -> bool {
        self.lock().exhausted_by_memory
    }

    /// The warnings for resource limits this endpoint hit: one for a response over its cap and
    /// one for the scan's memory budget running out. Each is raised at most once per endpoint.
    pub(crate) fn pressure_warnings(&self, url: &Url, stage: Capability) -> Vec<ScanWarning> {
        let inner = self.lock();
        let mut out = Vec::new();
        if let Some(path) = &inner.too_large_path {
            out.push(
                ScanWarning::ResponseTooLarge {
                    url: url.clone(),
                    path: path.clone(),
                }
                .sanitized(),
            );
        }
        if inner.counters.budget_exhausted && inner.exhausted_by_memory {
            out.push(ScanWarning::MemoryBudgetExhausted {
                url: url.clone(),
                stage,
            });
        }
        out
    }

    async fn send_with_retries(&self, req: &RequestSpec, class: BodyClass, retry: bool) -> Resp {
        let attempts = if retry {
            u32::from(self.bounds.retries) + 1
        } else {
            1
        };
        let mut attempt = 0_u32;
        let mut backoff = EMFILE_BACKOFF;
        loop {
            if self.cancel.is_cancelled() {
                return Resp::Cancelled;
            }
            let left = self.remaining();
            if left.is_zero() {
                self.lock().counters.deadline_hit = true;
                return Resp::DeadlinePassed;
            }
            {
                let mut inner = self.lock();
                let authed = self.auth.is_some();
                if *inner.pool(authed) >= self.bounds.budget {
                    inner.counters.budget_exhausted = true;
                    return Resp::Exhausted;
                }
                *inner.pool(authed) += 1;
                inner.counters.requests += 1;
                if self.auth.is_some() {
                    inner.counters.authenticated += 1;
                }
                if attempt > 0 {
                    inner.counters.retries += 1;
                }
            }
            match self
                .send(req, class, self.bounds.timeout.min(left), left)
                .await
            {
                Sent::Cancelled => return Resp::Cancelled,
                Sent::Deadline => {
                    self.lock().counters.deadline_hit = true;
                    return Resp::DeadlinePassed;
                }
                Sent::Done(Ok(fetched)) => return Resp::Ok(Arc::new(fetched)),
                Sent::Done(Err(FetchError::Emfile)) => {
                    // Out of descriptors: back off and retry without charging the budget.
                    {
                        let mut inner = self.lock();
                        let authed = self.auth.is_some();
                        let pool = inner.pool(authed);
                        *pool = pool.saturating_sub(1);
                        inner.counters.requests = inner.counters.requests.saturating_sub(1);
                        if self.auth.is_some() {
                            inner.counters.authenticated =
                                inner.counters.authenticated.saturating_sub(1);
                        }
                        inner.counters.emfile += 1;
                    }
                    tokio::time::sleep(backoff.min(self.remaining())).await;
                    backoff = (backoff * 2).min(EMFILE_BACKOFF_MAX);
                }
                Sent::Done(Err(FetchError::BudgetExhausted)) => {
                    // Resource pressure, not an answer about the endpoint: the same inconclusive,
                    // uncached outcome as a spent request budget. The request is taken back from
                    // its pool, since it produced nothing.
                    let mut inner = self.lock();
                    let authed = self.auth.is_some();
                    let pool = inner.pool(authed);
                    *pool = pool.saturating_sub(1);
                    inner.counters.budget_exhausted = true;
                    inner.exhausted_by_memory = true;
                    return Resp::Exhausted;
                }
                Sent::Done(Err(e)) => {
                    let failure = Failure::from(e);
                    if failure.retryable() && attempt + 1 < attempts {
                        attempt += 1;
                        continue;
                    }
                    let mut inner = self.lock();
                    inner.counters.errors += 1;
                    if failure == Failure::TooLarge {
                        inner.counters.too_large = true;
                        inner.too_large_path.get_or_insert_with(|| req.path.clone());
                    }
                    if failure == Failure::Timeout {
                        inner.counters.timed_out += 1;
                    }
                    return Resp::Failed(failure);
                }
            }
        }
    }

    /// One transport call under the per-host then the global permit (rule P2), bounded by the
    /// deadline and cancellation. Both permits are released when this returns.
    async fn send(
        &self,
        req: &RequestSpec,
        class: BodyClass,
        timeout: Duration,
        left: Duration,
    ) -> Sent {
        let call = async {
            let _host = self.host.per_host.acquire().await.ok()?;
            let _global = match &self.global {
                Some(pool) => Some(pool.acquire().await.ok()?),
                None => None,
            };
            Some(
                self.transport
                    .fetch(&self.origin, req, class, self.auth, timeout)
                    .await,
            )
        };
        tokio::select! {
            biased;
            () = self.cancel.cancelled() => Sent::Cancelled,
            done = tokio::time::timeout(left, call) => match done {
                Err(_elapsed) => Sent::Deadline,
                Ok(None) => Sent::Done(Err(FetchError::Other("permit pool closed".into()))),
                Ok(Some(result)) => Sent::Done(result),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::http::transport::{Method, Scheme};
    use crate::test_support::fake_transport::{
        Canned, Failure as Scripted, FakeTransport, RouteBuilder,
    };

    fn origin() -> Origin {
        Origin {
            scheme: Scheme::Http,
            host: "10.0.0.5".into(),
            port: 8000,
            pin: vec!["10.0.0.5".parse().unwrap()],
        }
    }

    fn get(path: &str) -> RequestSpec {
        RequestSpec {
            method: Method::Get,
            path: path.into(),
            body: None,
        }
    }

    fn bounds(budget: u16, retries: u8) -> Bounds {
        Bounds {
            deadline: Duration::from_secs(5),
            budget,
            timeout: Duration::from_millis(500),
            retries,
            cache_bytes: 1 << 20,
        }
    }

    fn fetcher<'a>(ft: &'a FakeTransport, cancel: &'a CancelToken, bounds: Bounds) -> Fetcher<'a> {
        Fetcher::new(
            ft,
            origin(),
            Arc::new(HostCtx::new(4)),
            None,
            cancel,
            bounds,
        )
    }

    fn route(path: &str) -> RouteBuilder {
        RouteBuilder::get("10.0.0.5", 8000, path)
    }

    #[tokio::test]
    async fn a_repeated_request_is_answered_from_the_cache() {
        let ft = FakeTransport::new();
        ft.route(route("/a").respond(Canned::json(200, json!({"x": 1}))));
        let cancel = CancelToken::new();
        let f = fetcher(&ft, &cancel, bounds(8, 0));
        let first = f.fetch(&get("/a"), BodyClass::Fingerprint, false).await;
        let second = f.fetch(&get("/a"), BodyClass::Fingerprint, false).await;
        assert!(first.success().is_some() && second.success().is_some());
        assert_eq!(ft.requests().len(), 1);
        assert_eq!(f.counters().requests, 1);
        // The body class is part of the key: a list fetch of the same path goes out again.
        f.fetch(&get("/a"), BodyClass::List, false).await;
        assert_eq!(ft.requests().len(), 2);
        assert_eq!(f.cache_len(), 2);
    }

    #[tokio::test]
    async fn the_budget_counts_every_request_and_then_refuses_without_sending() {
        let ft = FakeTransport::new();
        ft.route(route("/a"));
        ft.route(route("/b"));
        ft.route(route("/c"));
        let cancel = CancelToken::new();
        let f = fetcher(&ft, &cancel, bounds(2, 0));
        assert!(
            f.fetch(&get("/a"), BodyClass::Fingerprint, false)
                .await
                .success()
                .is_some()
        );
        assert!(
            f.fetch(&get("/b"), BodyClass::Fingerprint, false)
                .await
                .success()
                .is_some()
        );
        let third = f.fetch(&get("/c"), BodyClass::Fingerprint, false).await;
        assert!(matches!(third, Resp::Exhausted));
        assert!(third.is_terminal());
        assert_eq!(ft.requests().len(), 2);
        assert!(f.counters().budget_exhausted);
        // An exhausted answer is not cached: it says nothing about the path.
        assert_eq!(f.cache_len(), 2);
    }

    #[tokio::test]
    async fn memory_pressure_is_inconclusive_uncached_and_never_a_failure() {
        let ft = FakeTransport::new();
        ft.route(route("/m").fail(Scripted::BudgetExhausted));
        let cancel = CancelToken::new();
        let f = fetcher(&ft, &cancel, bounds(5, 3));
        for _ in 0..2 {
            let got = f.fetch(&get("/m"), BodyClass::Fingerprint, true).await;
            // Not `Failed`: a gate would read that as "not this provider".
            assert!(matches!(got, Resp::Exhausted), "{got:?}");
        }
        // Not retried, and the second ask reached the transport again: nothing was cached.
        assert_eq!(ft.requests().len(), 2);
        assert_eq!(f.cache_len(), 0);
        assert!(f.counters().budget_exhausted);
    }

    #[tokio::test]
    async fn the_cache_keeps_at_most_cache_bytes_of_bodies_per_endpoint() {
        let ft = FakeTransport::new();
        ft.route(route("/a").respond(Canned::text(200, "a".repeat(600))));
        ft.route(route("/b").respond(Canned::text(200, "b".repeat(600))));
        let cancel = CancelToken::new();
        let f = fetcher(
            &ft,
            &cancel,
            Bounds {
                cache_bytes: 1000,
                ..bounds(8, 0)
            },
        );
        assert!(
            f.fetch(&get("/a"), BodyClass::Fingerprint, false)
                .await
                .success()
                .is_some()
        );
        // 600 more would pass 1000: answered, but not kept.
        assert!(
            f.fetch(&get("/b"), BodyClass::Fingerprint, false)
                .await
                .success()
                .is_some()
        );
        assert_eq!(f.cache_len(), 1);
        // The first is still served from the cache; the second goes out again.
        f.fetch(&get("/a"), BodyClass::Fingerprint, false).await;
        f.fetch(&get("/b"), BodyClass::Fingerprint, false).await;
        assert_eq!(ft.requests().len(), 3);
    }

    #[tokio::test]
    async fn a_too_large_response_and_memory_pressure_each_warn_once_per_endpoint() {
        let ft = FakeTransport::new();
        ft.route(route("/big").fail(Scripted::BodyTooLarge));
        ft.route(route("/m1").fail(Scripted::BudgetExhausted));
        ft.route(route("/m2").fail(Scripted::BudgetExhausted));
        let cancel = CancelToken::new();
        let f = fetcher(&ft, &cancel, bounds(8, 0));
        let url = Url::parse("http://10.0.0.5:8000").unwrap();
        assert!(f.pressure_warnings(&url, Capability::Identify).is_empty());
        for path in ["/big", "/big", "/m1", "/m2"] {
            f.fetch(&get(path), BodyClass::Fingerprint, false).await;
        }
        let warnings = f.pressure_warnings(&url, Capability::Identify);
        let kinds: Vec<_> = warnings.iter().map(ScanWarning::kind).collect();
        assert_eq!(kinds, ["response_too_large", "memory_budget_exhausted"]);
        assert!(matches!(
            warnings.first(),
            Some(ScanWarning::ResponseTooLarge { path, .. }) if path == "/big"
        ));
    }
    #[tokio::test]
    async fn retries_are_charged_to_the_budget() {
        let ft = FakeTransport::new();
        ft.route(route("/flaky").fail(Scripted::Protocol));
        let cancel = CancelToken::new();
        let f = fetcher(&ft, &cancel, bounds(3, 5));
        let got = f.fetch(&get("/flaky"), BodyClass::Fingerprint, true).await;
        // Three attempts spent the budget; the fourth was refused before it was sent.
        assert!(matches!(got, Resp::Exhausted), "{got:?}");
        assert_eq!(ft.requests().len(), 3);
        assert_eq!(f.counters().requests, 3);
        assert_eq!(f.counters().retries, 2);
    }

    #[tokio::test]
    async fn retries_stop_after_the_configured_count_and_cover_retryable_failures_only() {
        let ft = FakeTransport::new();
        ft.route(route("/proto").fail(Scripted::Protocol));
        ft.route(route("/refused").fail(Scripted::Connect(ConnectKind::Refused)));
        let cancel = CancelToken::new();
        let f = fetcher(&ft, &cancel, bounds(20, 2));
        let got = f.fetch(&get("/proto"), BodyClass::Fingerprint, true).await;
        assert!(matches!(got, Resp::Failed(Failure::Protocol)), "{got:?}");
        assert_eq!(ft.requests().len(), 3);
        let got = f
            .fetch(&get("/refused"), BodyClass::Fingerprint, true)
            .await;
        assert!(matches!(
            got,
            Resp::Failed(Failure::Connect(ConnectKind::Refused))
        ));
        assert_eq!(ft.requests().len(), 4);
        // The gate asks for no retries.
        ft.route(route("/gate").fail(Scripted::Protocol));
        f.fetch(&get("/gate"), BodyClass::Fingerprint, false).await;
        assert_eq!(ft.requests().len(), 5);
    }

    #[tokio::test]
    async fn emfile_is_absorbed_without_charging_the_budget() {
        let ft = FakeTransport::new();
        ft.route(route("/a").fail(Scripted::Emfile));
        let cancel = CancelToken::new();
        let mut b = bounds(1, 0);
        b.deadline = Duration::from_millis(60);
        let f = fetcher(&ft, &cancel, b);
        let got = f.fetch(&get("/a"), BodyClass::Fingerprint, false).await;
        // It keeps backing off until the deadline, never exhausting the budget of one.
        assert!(matches!(got, Resp::DeadlinePassed), "{got:?}");
        let c = f.counters();
        assert!(c.emfile >= 2, "{c:?}");
        assert!(!c.budget_exhausted && c.deadline_hit, "{c:?}");
        assert_eq!(c.requests, 0);
    }

    #[tokio::test]
    async fn a_timeout_is_reported_and_counted() {
        let ft = FakeTransport::new();
        ft.route(route("/slow").latency(Duration::from_secs(60)));
        let cancel = CancelToken::new();
        let f = fetcher(&ft, &cancel, bounds(4, 0));
        let got = f.fetch(&get("/slow"), BodyClass::Fingerprint, false).await;
        assert!(matches!(got, Resp::Failed(Failure::Timeout)));
        assert_eq!(f.counters().timed_out, 1);
        assert_eq!(f.counters().errors, 1);
    }

    #[tokio::test]
    async fn a_passed_deadline_sends_nothing() {
        let ft = FakeTransport::new();
        ft.route(route("/a"));
        let cancel = CancelToken::new();
        let mut b = bounds(4, 0);
        b.deadline = Duration::ZERO;
        let f = fetcher(&ft, &cancel, b);
        let got = f.fetch(&get("/a"), BodyClass::Fingerprint, false).await;
        assert!(matches!(got, Resp::DeadlinePassed));
        assert!(ft.requests().is_empty());
        assert!(f.counters().deadline_hit);
    }

    #[tokio::test]
    async fn a_cancelled_scan_sends_nothing() {
        let ft = FakeTransport::new();
        ft.route(route("/a"));
        let cancel = CancelToken::new();
        cancel.cancel();
        let f = fetcher(&ft, &cancel, bounds(4, 0));
        let got = f.fetch(&get("/a"), BodyClass::Fingerprint, false).await;
        assert!(matches!(got, Resp::Cancelled));
        assert!(ft.requests().is_empty());
    }

    #[tokio::test]
    async fn authenticated_views_have_their_own_pool_and_cache() {
        let secret = Credential::bearer("tok");
        let ft = FakeTransport::new();
        ft.route(route("/a").requires(&secret).respond(Canned::status(200)));
        let cancel = CancelToken::new();
        let f = fetcher(&ft, &cancel, bounds(2, 0));
        let plain = f.fetch(&get("/a"), BodyClass::Fingerprint, false).await;
        assert!(plain.is_challenge());
        let authed = f.with_auth(&secret);
        assert!(authed.authenticated() && !f.authenticated());
        let again = authed
            .fetch(&get("/a"), BodyClass::Fingerprint, false)
            .await;
        assert!(again.success().is_some());
        assert_eq!(f.counters().requests, 2);
        // The anonymous pool of two is not spent by the one anonymous request so far, and the
        // authenticated pool has its own two: each view can send two before it is refused.
        let b = get("/b");
        assert!(!matches!(
            f.fetch(&b, BodyClass::Fingerprint, false).await,
            Resp::Exhausted
        ));
        assert!(matches!(
            f.fetch(&get("/c"), BodyClass::Fingerprint, false).await,
            Resp::Exhausted
        ));
        assert!(!matches!(
            authed.fetch(&b, BodyClass::Fingerprint, false).await,
            Resp::Exhausted
        ));
        assert!(matches!(
            authed
                .fetch(&get("/c"), BodyClass::Fingerprint, false)
                .await,
            Resp::Exhausted
        ));
        assert_eq!(f.counters().requests, 4);
    }

    #[tokio::test]
    async fn the_per_host_semaphore_bounds_concurrency() {
        let ft = FakeTransport::new();
        for p in ["/a", "/b", "/c", "/d"] {
            ft.route(route(p));
        }
        let cancel = CancelToken::new();
        let f = Fetcher::new(
            &ft,
            origin(),
            Arc::new(HostCtx::new(2)),
            None,
            &cancel,
            bounds(8, 0),
        );
        let reqs: Vec<RequestSpec> = ["/a", "/b", "/c", "/d"].map(get).into();
        let all = futures_util::future::join_all(
            reqs.iter()
                .map(|r| f.fetch(r, BodyClass::Fingerprint, false)),
        )
        .await;
        assert!(all.iter().all(|r| r.success().is_some()));
        assert!(ft.peak_in_flight() <= 2, "{}", ft.peak_in_flight());
    }
}
