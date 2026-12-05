//! Shared helpers for the black-box tests: the raw-socket and TLS servers used by the in-crate
//! suite, included by path so both suites run against the same harness.

#![allow(
    dead_code,
    unused_imports,
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::indexing_slicing
)]

#[path = "../../src/test_support/raw.rs"]
pub mod raw;
#[path = "../../src/test_support/tls.rs"]
pub mod tls;

pub(crate) use raw::{Behaviour, RawServer, http_response};
pub(crate) use tls::{TestPki, TlsServer, self_signed};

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
