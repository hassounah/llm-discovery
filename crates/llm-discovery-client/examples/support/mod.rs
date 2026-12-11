//! What the runnable examples share: reading `<base-url> <model-id>` and building the record.

#![allow(dead_code)] // each example uses a part of this module

use llm_discovery_client::{ApiKey, DiscoveredModel, Url};

/// The two command-line arguments. With either missing it prints a one-line usage message and exits with 2.
pub fn arguments(example: &str) -> (String, String) {
    let mut args = std::env::args().skip(1);
    match (args.next(), args.next()) {
        (Some(base), Some(model)) => (base, model),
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
pub fn record(base: &str, model: &str) -> Result<DiscoveredModel, Box<dyn std::error::Error>> {
    let mut record = DiscoveredModel::at(base, model)?;
    record.endpoint.openai_base_url =
        Some(Url::parse(&format!("{}/v1", base.trim_end_matches('/')))?);
    Ok(record)
}

/// An API key from `LLM_API_KEY`, when the server wants one. It is never printed.
pub fn key() -> Result<Option<ApiKey>, Box<dyn std::error::Error>> {
    Ok(ApiKey::from_env("LLM_API_KEY")?)
}
