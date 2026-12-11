//! What the runnable examples share: reading `<base-url> <model-id>`, building the record, and printing an
//! error the way a person reads it.

#![allow(dead_code)] // each example uses a part of this module

use std::fmt;

use llm_discovery_client::{ApiKey, DiscoveredModel, Url};

/// What an example's `main` returns on failure. Rust prints a returned error with `Debug`, which for a
/// library error is a struct dump; this prints the error's `Display` text instead (the process exits with 1).
pub struct Failure(String);

impl fmt::Debug for Failure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl<E: std::error::Error + 'static> From<E> for Failure {
    fn from(error: E) -> Self {
        Self(error.to_string())
    }
}

/// The two command-line arguments. With either missing, or a base URL that does not start with `http://` or
/// `https://`, it prints a one-line message and exits with 2.
pub fn arguments(example: &str) -> (String, String) {
    let mut args = std::env::args().skip(1);
    match (args.next(), args.next()) {
        (Some(base), Some(model)) => {
            if !(base.starts_with("http://") || base.starts_with("https://")) {
                eprintln!("base-url needs a scheme, for example http://127.0.0.1:8080");
                std::process::exit(2);
            }
            (base, model)
        }
        _ => {
            eprintln!(
                "usage: cargo run -p llm-discovery-client --example {example} -- <base-url> <model-id>\n\
                 for example: http://127.0.0.1:8080 my-model (an OpenAI-compatible server)"
            );
            std::process::exit(2);
        }
    }
}

/// The record for an OpenAI-compatible server at `base` (its API is under `<base>/v1`).
///
/// Records that `llm-discovery` finds carry all of this already; a hand-built one needs the second URL.
pub fn record(base: &str, model: &str) -> Result<DiscoveredModel, Failure> {
    let mut record = DiscoveredModel::at(base, model)?;
    record.endpoint.openai_base_url =
        Some(Url::parse(&format!("{}/v1", base.trim_end_matches('/')))?);
    Ok(record)
}

/// An API key from `LLM_API_KEY`, when the server wants one. It is never printed.
pub fn key() -> Result<Option<ApiKey>, Failure> {
    Ok(ApiKey::from_env("LLM_API_KEY")?)
}
