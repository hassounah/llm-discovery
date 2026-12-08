//! A scripted [`Transport`] for in-crate tests.
//!
//! Routes are matched on origin (host name or pinned IP, and port), method and path. A route can
//! require a credential: without it the route answers with its `unauthorized` response (401 by
//! default), and with the expected credential it answers with the real one. Every request is recorded.
//! Latency is simulated, not slept: a route whose latency exceeds the request timeout times out.

use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use hyper::header::HeaderValue;

use crate::credentials::Credential;
use crate::http::transport::{
    BodyClass, ConnectKind, FetchError, FetchFuture, Fetched, Method, Origin, ParsedBody,
    RequestSpec, TlsFailure, Transport,
};
use crate::model::TlsStatus;
use crate::test_support::gauges::Gauge;

/// A failure a route can be scripted to produce.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Failure {
    Connect(ConnectKind),
    Tls(TlsFailure),
    Protocol,
    Timeout,
    Emfile,
    Redirect,
    /// The body exceeds its cap.
    BodyTooLarge,
    /// The transport panics, as a bug in a stage task would.
    Panic,
    /// The scan's memory budget has no room for the body.
    BudgetExhausted,
}

impl Failure {
    fn to_error(&self) -> FetchError {
        match self {
            Self::Connect(k) => FetchError::Connect(*k),
            Self::Tls(t) => FetchError::Tls(t.clone()),
            Self::Protocol => FetchError::Protocol,
            Self::Timeout => FetchError::Timeout,
            Self::Emfile => FetchError::Emfile,
            Self::Redirect => FetchError::Redirect,
            Self::BudgetExhausted => FetchError::BudgetExhausted,
            Self::BodyTooLarge => FetchError::BodyTooLarge,
            Self::Panic => FetchError::Other("scripted panic".into()),
        }
    }
}

/// A canned response.
#[derive(Debug, Clone)]
pub(crate) struct Canned {
    pub(crate) status: u16,
    pub(crate) headers: Vec<(String, String)>,
    pub(crate) body: CannedBody,
}

/// The body of a canned response.
#[derive(Debug, Clone)]
pub(crate) enum CannedBody {
    Empty,
    Text(String),
    Json(serde_json::Value),
}

impl Canned {
    pub(crate) fn status(status: u16) -> Self {
        Self {
            status,
            headers: Vec::new(),
            body: CannedBody::Empty,
        }
    }

    pub(crate) fn json(status: u16, body: serde_json::Value) -> Self {
        Self {
            status,
            headers: Vec::new(),
            body: CannedBody::Json(body),
        }
    }

    pub(crate) fn text(status: u16, body: impl Into<String>) -> Self {
        Self {
            status,
            headers: Vec::new(),
            body: CannedBody::Text(body.into()),
        }
    }

    pub(crate) fn header(mut self, name: &str, value: &str) -> Self {
        self.headers
            .push((name.to_ascii_lowercase(), value.to_owned()));
        self
    }

    fn size(&self) -> usize {
        match &self.body {
            CannedBody::Empty => 0,
            CannedBody::Text(t) => t.len(),
            CannedBody::Json(v) => v.to_string().len(),
        }
    }

    fn into_fetched(self) -> Fetched {
        let body = match self.body {
            CannedBody::Empty => ParsedBody::Empty,
            CannedBody::Text(t) => ParsedBody::Text(t),
            CannedBody::Json(v) => ParsedBody::Json(v),
        };
        Fetched {
            status: self.status,
            headers: self.headers,
            body: Arc::new(body),
            charge: None,
            tls: TlsStatus::None,
        }
    }
}

/// What a route does when matched.
#[derive(Debug, Clone)]
enum Outcome {
    Respond(Canned),
    Fail(Failure),
}

#[derive(Debug, Clone)]
struct Route {
    host: String,
    port: u16,
    method: Method,
    path: String,
    outcome: Outcome,
    /// When set, the credential must be presented, else `unauthorized` is returned.
    requires: Option<HeaderValue>,
    unauthorized: Canned,
    latency: Duration,
    /// Requests left to fail, and how, before the route answers normally.
    transient: Option<(u32, Failure)>,
}

/// Builds a route. Finish with [`FakeTransport::route`].
#[derive(Debug, Clone)]
pub(crate) struct RouteBuilder {
    route: Route,
}

impl RouteBuilder {
    /// A GET of `path` on `host:port`. `host` is the origin host name or one of its pinned IPs.
    pub(crate) fn get(host: &str, port: u16, path: &str) -> Self {
        Self::new(host, port, Method::Get, path)
    }

    /// A JSON POST to `path` on `host:port`.
    pub(crate) fn post(host: &str, port: u16, path: &str) -> Self {
        Self::new(host, port, Method::PostJson, path)
    }

    fn new(host: &str, port: u16, method: Method, path: &str) -> Self {
        Self {
            route: Route {
                host: host.to_owned(),
                port,
                method,
                path: path.to_owned(),
                outcome: Outcome::Respond(Canned::status(200)),
                requires: None,
                unauthorized: Canned::status(401),
                latency: Duration::ZERO,
                transient: None,
            },
        }
    }

    pub(crate) fn respond(mut self, canned: Canned) -> Self {
        self.route.outcome = Outcome::Respond(canned);
        self
    }

    pub(crate) fn fail(mut self, failure: Failure) -> Self {
        self.route.outcome = Outcome::Fail(failure);
        self
    }

    /// Fails the first `times` requests with `failure`, then answers as the route says.
    pub(crate) fn fail_first(mut self, times: u32, failure: Failure) -> Self {
        self.route.transient = Some((times, failure));
        self
    }

    /// Answers `unauthorized` (401 by default) unless `credential` is presented.
    pub(crate) fn requires(mut self, credential: &Credential) -> Self {
        self.route.requires = credential.to_header().ok().map(|(_, v)| v);
        self
    }

    /// Changes what is answered without the credential, for example a 403.
    pub(crate) fn unauthorized(mut self, canned: Canned) -> Self {
        self.route.unauthorized = canned;
        self
    }

    /// Simulated latency: longer than the request timeout means `FetchError::Timeout`.
    pub(crate) fn latency(mut self, latency: Duration) -> Self {
        self.route.latency = latency;
        self
    }
}

/// One request the transport saw.
#[derive(Debug, Clone)]
pub(crate) struct Recorded {
    pub(crate) host: String,
    pub(crate) port: u16,
    pub(crate) method: Method,
    pub(crate) path: String,
    /// The `Authorization` or custom header value presented, if any (a sensitive value: its
    /// `Debug` output is redacted).
    pub(crate) auth: Option<HeaderValue>,
    pub(crate) class: BodyClass,
}

/// A transport that answers from a script instead of the network.
#[derive(Debug)]
pub(crate) struct FakeTransport {
    routes: Mutex<Vec<Route>>,
    log: Mutex<Vec<Recorded>>,
    in_flight: Arc<Gauge>,
    fingerprint_cap: usize,
    max_cap: usize,
    unrouted_404: bool,
}

impl Default for FakeTransport {
    fn default() -> Self {
        Self {
            routes: Mutex::new(Vec::new()),
            log: Mutex::new(Vec::new()),
            in_flight: Gauge::new(),
            fingerprint_cap: 64 * 1024,
            max_cap: 4 * 1024 * 1024,
            unrouted_404: false,
        }
    }
}

impl FakeTransport {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// A path with no route answers 404 on a host and port that has routes, as a real server
    /// does, instead of refusing the connection. A host and port with no route at all still
    /// refuses.
    pub(crate) fn with_404_for_unrouted_paths(mut self) -> Self {
        self.unrouted_404 = true;
        self
    }

    /// Overrides the body caps (`Fingerprint`, and `List` and `Enrich`).
    pub(crate) fn with_caps(mut self, fingerprint: usize, max: usize) -> Self {
        self.fingerprint_cap = fingerprint;
        self.max_cap = max;
        self
    }

    /// Adds a route. Earlier routes win when several match.
    pub(crate) fn route(&self, builder: RouteBuilder) -> &Self {
        self.routes
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(builder.route);
        self
    }

    /// Every request seen so far, in order.
    pub(crate) fn requests(&self) -> Vec<Recorded> {
        self.log
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// The highest number of requests that were in flight together.
    pub(crate) fn peak_in_flight(&self) -> usize {
        self.in_flight.peak()
    }

    fn cap(&self, class: BodyClass) -> usize {
        match class {
            BodyClass::Fingerprint => self.fingerprint_cap,
            BodyClass::List | BodyClass::Enrich => self.max_cap,
        }
    }

    fn answer(
        &self,
        origin: &Origin,
        req: &RequestSpec,
        class: BodyClass,
        auth: Option<&Credential>,
        timeout: Duration,
    ) -> Result<Fetched, FetchError> {
        let presented = auth.and_then(|c| c.to_header().ok()).map(|(_, v)| v);
        self.log
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(Recorded {
                host: origin.host.clone(),
                port: origin.port,
                method: req.method,
                path: req.path.clone(),
                auth: presented.clone(),
                class,
            });

        let on_host = |r: &Route| {
            r.port == origin.port
                && (r.host == origin.host || origin.pin.iter().any(|ip| ip.to_string() == r.host))
        };
        let (route, host_has_routes, transient) = {
            let mut routes = self.routes.lock().unwrap_or_else(PoisonError::into_inner);
            let host_has_routes = routes.iter().any(on_host);
            let found = routes
                .iter_mut()
                .find(|r| on_host(r) && r.method == req.method && r.path == req.path);
            // A route scripted to fail its first few requests spends one of them here.
            let (route, transient) = match found {
                Some(r) => {
                    let transient = match &mut r.transient {
                        Some((left, failure)) if *left > 0 => {
                            *left -= 1;
                            Some(failure.clone())
                        }
                        _ => None,
                    };
                    (Some(r.clone()), transient)
                }
                None => (None, None),
            };
            (route, host_has_routes, transient)
        };
        if let (Some(failure), Some(_)) = (&transient, &route) {
            return Err(failure.to_error());
        }
        let Some(route) = route else {
            if self.unrouted_404 && host_has_routes {
                return Ok(Canned::status(404).into_fetched());
            }
            return Err(FetchError::Connect(ConnectKind::Refused));
        };
        if route.latency > timeout {
            return Err(FetchError::Timeout);
        }
        // A route that requires a credential answers `unauthorized` without it, whatever its
        // outcome is: a failure scripted behind a credential happens only after it is presented.
        let accepted = match (&route.requires, &presented) {
            (Some(want), Some(got)) => want == got,
            (Some(_), None) => false,
            (None, _) => true,
        };
        let canned = match &route.outcome {
            _ if !accepted => route.unauthorized.clone(),
            Outcome::Fail(Failure::Panic) => panic!("scripted panic"),
            Outcome::Fail(f) => return Err(f.to_error()),
            Outcome::Respond(c) => c.clone(),
        };
        if canned.size() > self.cap(class) {
            return Err(FetchError::BodyTooLarge);
        }
        Ok(canned.into_fetched())
    }
}

impl Transport for FakeTransport {
    fn fetch<'a>(
        &'a self,
        origin: &'a Origin,
        req: &'a RequestSpec,
        class: BodyClass,
        auth: Option<&'a Credential>,
        timeout: Duration,
    ) -> FetchFuture<'a> {
        Box::pin(async move {
            let _in_flight = self.in_flight.enter();
            // Let concurrent callers interleave, so the gauge sees real overlap.
            tokio::task::yield_now().await;
            self.answer(origin, req, class, auth, timeout)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http::transport::Scheme;
    use serde_json::json;
    use static_assertions::assert_impl_all;

    assert_impl_all!(FakeTransport: Send, Sync);

    const T: Duration = Duration::from_secs(1);

    fn origin(host: &str, port: u16, pin: &[&str]) -> Origin {
        Origin {
            scheme: Scheme::Http,
            host: host.to_owned(),
            port,
            pin: pin.iter().map(|s| s.parse().unwrap()).collect(),
        }
    }

    fn get(path: &str) -> RequestSpec {
        RequestSpec {
            method: Method::Get,
            path: path.to_owned(),
            body: None,
        }
    }

    #[test]
    fn can_be_used_as_a_transport_object() {
        let _transport: Box<dyn Transport> = Box::new(FakeTransport::new());
    }

    #[tokio::test]
    async fn canned_responses_carry_status_headers_and_a_parsed_body() {
        let ft = FakeTransport::new();
        ft.route(
            RouteBuilder::get("10.0.0.5", 11434, "/api/version")
                .respond(Canned::json(200, json!({"version": "0.5.1"})).header("Server", "ollama")),
        );
        let o = origin("10.0.0.5", 11434, &["10.0.0.5"]);
        let got = ft
            .fetch(&o, &get("/api/version"), BodyClass::Fingerprint, None, T)
            .await
            .unwrap();
        assert_eq!(got.status, 200);
        assert_eq!(
            got.headers,
            vec![("server".to_owned(), "ollama".to_owned())]
        );
        assert_eq!(*got.body, ParsedBody::Json(json!({"version": "0.5.1"})));

        let text = FakeTransport::new();
        text.route(RouteBuilder::get("h", 1, "/").respond(Canned::text(200, "hello")));
        let got = text
            .fetch(
                &origin("h", 1, &[]),
                &get("/"),
                BodyClass::Fingerprint,
                None,
                T,
            )
            .await
            .unwrap();
        assert_eq!(*got.body, ParsedBody::Text("hello".into()));

        let empty = FakeTransport::new();
        empty.route(RouteBuilder::get("h", 1, "/"));
        let got = empty
            .fetch(
                &origin("h", 1, &[]),
                &get("/"),
                BodyClass::Fingerprint,
                None,
                T,
            )
            .await
            .unwrap();
        assert_eq!((got.status, &*got.body), (200, &ParsedBody::Empty));
    }

    #[tokio::test]
    async fn routes_match_by_host_name_or_pinned_ip_port_method_and_path() {
        let ft = FakeTransport::new();
        ft.route(RouteBuilder::get("gpu1.lan", 8000, "/v1/models"));
        ft.route(RouteBuilder::post("gpu1.lan", 8000, "/api/show").respond(Canned::status(201)));
        let named = origin("gpu1.lan", 8000, &["10.0.0.5"]);
        assert_eq!(
            ft.fetch(&named, &get("/v1/models"), BodyClass::List, None, T)
                .await
                .unwrap()
                .status,
            200
        );
        let post = RequestSpec {
            method: Method::PostJson,
            path: "/api/show".into(),
            body: Some(b"{}".to_vec()),
        };
        assert_eq!(
            ft.fetch(&named, &post, BodyClass::Enrich, None, T)
                .await
                .unwrap()
                .status,
            201
        );
        // The scripted host can also be an IP the origin is pinned to.
        let ft2 = FakeTransport::new();
        ft2.route(RouteBuilder::get("10.0.0.5", 8000, "/"));
        assert!(
            ft2.fetch(&named, &get("/"), BodyClass::Fingerprint, None, T)
                .await
                .is_ok()
        );
        // Wrong port, host, path or method is a refused connection.
        for (o, r) in [
            (origin("gpu1.lan", 8001, &[]), get("/v1/models")),
            (origin("other", 8000, &[]), get("/v1/models")),
            (named.clone(), get("/nope")),
            (named.clone(), post.clone()),
        ] {
            if r.method == Method::PostJson && r.path == "/api/show" {
                continue;
            }
            let e = ft
                .fetch(&o, &r, BodyClass::List, None, T)
                .await
                .unwrap_err();
            assert!(
                matches!(e, FetchError::Connect(ConnectKind::Refused)),
                "{e:?}"
            );
        }
        // A POST to a path that only has a GET route is refused.
        let wrong_method = RequestSpec {
            method: Method::PostJson,
            path: "/v1/models".into(),
            body: None,
        };
        let e = ft
            .fetch(&named, &wrong_method, BodyClass::List, None, T)
            .await
            .unwrap_err();
        assert!(matches!(e, FetchError::Connect(ConnectKind::Refused)));
    }

    #[tokio::test]
    async fn a_401_becomes_200_only_with_the_expected_credential() {
        let good = Credential::bearer("k");
        let ft = FakeTransport::new();
        ft.route(
            RouteBuilder::get("h", 1, "/v1/models")
                .respond(Canned::json(200, json!({"data": []})))
                .requires(&good),
        );
        ft.route(
            RouteBuilder::get("h", 1, "/other")
                .requires(&good)
                .unauthorized(Canned::status(403)),
        );
        let o = origin("h", 1, &[]);
        let status = |r: Result<Fetched, FetchError>| r.unwrap().status;
        assert_eq!(
            status(
                ft.fetch(&o, &get("/v1/models"), BodyClass::List, None, T)
                    .await
            ),
            401
        );
        let wrong = Credential::bearer("nope");
        assert_eq!(
            status(
                ft.fetch(&o, &get("/v1/models"), BodyClass::List, Some(&wrong), T)
                    .await
            ),
            401
        );
        assert_eq!(
            status(
                ft.fetch(&o, &get("/v1/models"), BodyClass::List, Some(&good), T)
                    .await
            ),
            200
        );
        assert_eq!(
            status(ft.fetch(&o, &get("/other"), BodyClass::List, None, T).await),
            403
        );
        // The credential is recorded as presented, without a way to print it.
        let log = ft.requests();
        assert_eq!(log.len(), 4);
        assert!(log[0].auth.is_none());
        assert!(log[2].auth.as_ref().unwrap().is_sensitive());
        assert!(!format!("{log:?}").contains("Bearer k"));
    }

    #[tokio::test]
    async fn failures_and_latency_are_scripted() {
        let ft = FakeTransport::new();
        ft.route(
            RouteBuilder::get("h", 1, "/refused").fail(Failure::Connect(ConnectKind::Refused)),
        );
        ft.route(RouteBuilder::get("h", 1, "/tls").fail(Failure::Tls(TlsFailure::UnknownIssuer)));
        ft.route(RouteBuilder::get("h", 1, "/emfile").fail(Failure::Emfile));
        ft.route(RouteBuilder::get("h", 1, "/slow").latency(Duration::from_secs(5)));
        let o = origin("h", 1, &[]);
        let err = |p: &'static str| {
            let ft = &ft;
            let o = &o;
            async move {
                ft.fetch(o, &get(p), BodyClass::Fingerprint, None, T)
                    .await
                    .unwrap_err()
            }
        };
        assert!(matches!(
            err("/refused").await,
            FetchError::Connect(ConnectKind::Refused)
        ));
        assert!(matches!(
            err("/tls").await,
            FetchError::Tls(TlsFailure::UnknownIssuer)
        ));
        assert!(matches!(err("/emfile").await, FetchError::Emfile));
        assert!(matches!(err("/slow").await, FetchError::Timeout));
        // A generous timeout lets the slow route answer.
        let ok = ft
            .fetch(
                &o,
                &get("/slow"),
                BodyClass::Fingerprint,
                None,
                Duration::from_secs(10),
            )
            .await;
        assert!(ok.is_ok());
        for f in [Failure::Protocol, Failure::Timeout, Failure::Redirect] {
            let e = FakeTransport::new();
            e.route(RouteBuilder::get("h", 1, "/").fail(f.clone()));
            let got = e
                .fetch(&o, &get("/"), BodyClass::Fingerprint, None, T)
                .await
                .unwrap_err();
            assert_eq!(
                std::mem::discriminant(&got),
                std::mem::discriminant(&f.to_error())
            );
        }
    }

    #[tokio::test]
    async fn body_caps_follow_the_class() {
        let big = Canned::text(200, "x".repeat(2000));
        let ft = FakeTransport::new().with_caps(1000, 4000);
        ft.route(RouteBuilder::get("h", 1, "/").respond(big));
        let o = origin("h", 1, &[]);
        let e = ft
            .fetch(&o, &get("/"), BodyClass::Fingerprint, None, T)
            .await
            .unwrap_err();
        assert!(matches!(e, FetchError::BodyTooLarge));
        for class in [BodyClass::List, BodyClass::Enrich] {
            assert!(ft.fetch(&o, &get("/"), class, None, T).await.is_ok());
        }
    }

    #[tokio::test]
    async fn requests_are_recorded_in_order_and_concurrency_is_gauged() {
        let ft = Arc::new(FakeTransport::new());
        ft.route(RouteBuilder::get("h", 1, "/a"));
        ft.route(RouteBuilder::get("h", 1, "/b"));
        let o = Arc::new(origin("h", 1, &[]));
        let mut tasks = Vec::new();
        for p in ["/a", "/b", "/a", "/b"] {
            let (ft, o) = (Arc::clone(&ft), Arc::clone(&o));
            tasks.push(tokio::spawn(async move {
                ft.fetch(&o, &get(p), BodyClass::Fingerprint, None, T)
                    .await
                    .map(|f| f.status)
            }));
        }
        for t in tasks {
            assert_eq!(t.await.unwrap().unwrap(), 200);
        }
        let log = ft.requests();
        assert_eq!(log.len(), 4);
        assert!(log.iter().all(|r| r.host == "h" && r.port == 1));
        assert!(ft.peak_in_flight() >= 2);
    }
}
