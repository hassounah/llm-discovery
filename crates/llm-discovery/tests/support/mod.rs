//! Shared helpers for the black-box tests: the raw-socket and TLS servers used by the in-crate
//! suite, included by path so both suites run against the same harness.

#![allow(
    dead_code,
    unused_imports,
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::indexing_slicing
)]

#[path = "../../src/test_support/logcap.rs"]
pub mod logcap;
#[path = "../../src/test_support/raw.rs"]
pub mod raw;
#[path = "../../src/test_support/tls.rs"]
pub mod tls;

pub(crate) use raw::{Behaviour, RawServer, Responder, http_response};
pub(crate) use tls::{TestPki, TlsServer, self_signed};

/// The request path of a request head, without its query.
pub fn head_path(head: &str) -> String {
    head.split_whitespace()
        .nth(1)
        .and_then(|target| target.split('?').next())
        .unwrap_or("")
        .to_owned()
}

/// The request method of a request head.
pub fn head_method(head: &str) -> String {
    head.split_whitespace().next().unwrap_or("").to_owned()
}

/// The value of the `Authorization` header of a request head, if any.
pub fn authorization(head: &str) -> Option<String> {
    head.lines().skip(1).find_map(|line| {
        let (name, value) = line.split_once(':')?;
        name.trim()
            .eq_ignore_ascii_case("authorization")
            .then(|| value.trim().to_owned())
    })
}

/// `401` with a bearer challenge.
pub fn unauthorized() -> Vec<u8> {
    http_response(
        "401 Unauthorized",
        &[
            ("www-authenticate", "Bearer"),
            ("content-type", "application/json"),
        ],
        br#"{"error":"unauthorized"}"#,
    )
}

/// A `302` to `location`.
pub fn redirect(location: &str) -> Vec<u8> {
    http_response("302 Found", &[("location", location)], b"")
}

/// The response `routes` give `path`, or an empty `404`.
pub fn answer(routes: &[(String, Vec<u8>)], path: &str) -> Vec<u8> {
    routes.iter().find(|(p, _)| p == path).map_or_else(
        || http_response("404 Not Found", &[], b""),
        |(_, r)| r.clone(),
    )
}

/// Whether the head carries `Authorization: Bearer <secret>`.
pub fn has_bearer(head: &str, secret: &str) -> bool {
    authorization(head).as_deref() == Some(&format!("Bearer {secret}"))
}

/// `routes`, answered only to a request carrying `Bearer <secret>`. Everything else gets a `401`,
/// except the paths in `public`, which are answered as they are.
pub fn gated_routes(
    secret: &str,
    public: &[&str],
    routes: Vec<(String, Vec<u8>)>,
) -> impl Fn(&str) -> Vec<u8> + Send + Sync + 'static {
    let secret = secret.to_owned();
    let public: Vec<String> = public.iter().map(|p| (*p).to_owned()).collect();
    move |head: &str| {
        let path = head_path(head);
        if public.contains(&path) || has_bearer(head, &secret) {
            answer(&routes, &path)
        } else {
            unauthorized()
        }
    }
}

/// The routes of a small Ollama: the root banner, the version and the model list.
pub fn ollama_routes() -> Vec<(String, Vec<u8>)> {
    let text = [("content-type", "text/plain; charset=utf-8")];
    let json = [("content-type", "application/json; charset=utf-8")];
    vec![
        (
            "/".to_owned(),
            http_response("200 OK", &text, b"Ollama is running"),
        ),
        (
            "/api/version".to_owned(),
            http_response("200 OK", &json, br#"{"version":"0.12.6"}"#),
        ),
        (
            "/api/tags".to_owned(),
            http_response(
                "200 OK",
                &json,
                br#"{"models":[{"name":"qwen2.5:7b","size":4683087332}]}"#,
            ),
        ),
        (
            "/api/ps".to_owned(),
            http_response("200 OK", &json, br#"{"models":[]}"#),
        ),
    ]
}

/// The server behaviour for [`ollama_routes`].
pub fn ollama() -> Behaviour {
    Behaviour::Routes(ollama_routes())
}

// ---- end-to-end helpers (plan step 3.6) ---------------------------------------------------------

/// Providers with only Ollama enabled, on `ports`, so a loopback scan reaches only the test servers
/// and never a real service on the machine running the tests.
pub fn ollama_on(ports: impl IntoIterator<Item = u16>) -> llm_discovery::Providers {
    llm_discovery::Providers::only([llm_discovery::ProviderId::OLLAMA])
        .unwrap()
        .set_ports(llm_discovery::ProviderId::OLLAMA, ports)
        .unwrap()
}

/// The targets `127.0.0.1`.
pub fn loopback() -> llm_discovery::Targets {
    "127.0.0.1".parse().unwrap()
}

/// Every event of a stream, with a bound so a hang fails the test instead of the run.
pub async fn drain(stream: &mut llm_discovery::ScanStream) -> Vec<llm_discovery::ScanEvent> {
    let mut out = Vec::new();
    while let Some(event) =
        tokio::time::timeout(std::time::Duration::from_secs(60), stream.next_event())
            .await
            .expect("the stream ended within a minute")
    {
        out.push(event);
    }
    out
}
