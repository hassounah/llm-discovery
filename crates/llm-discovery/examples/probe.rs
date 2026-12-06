//! Checks one endpoint: which server software it is and which models it lists.
//!
//! Run: `cargo run --example probe -- http://127.0.0.1:11434` (the URL defaults to that one).
//! Expected output, for Ollama:
//!
//! ```text
//! Ollama at http://127.0.0.1:11434
//! llama3.2:latest
//! ```
//!
//! A server that is not running gives `error: could not connect to ...: connection refused`, and
//! one that wants a key gives `error: ... requires credentials`.

use llm_discovery::probe;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let url = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "http://127.0.0.1:11434".to_owned());
    // `{e}` is the readable message; returning the error from `main` would print its Debug form.
    let report = match probe(&url).await {
        Ok(report) => report,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    };

    let name = report
        .endpoint
        .provider_name
        .as_deref()
        .unwrap_or("unknown");
    println!("{name} at {}", report.endpoint.base_url);
    for model in &report.models {
        println!("{}", model.id());
    }
    for warning in &report.warnings {
        eprintln!("warning[{}]: {warning}", warning.kind());
    }
    Ok(())
}
