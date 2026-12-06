//! Finds a model and builds the `/v1/chat/completions` request a test harness would send to it.
//!
//! Run: `cargo run --example harness_openai -- 127.0.0.1` (the target defaults to 127.0.0.1).
//! Expected output, with Ollama running:
//!
//! ```text
//! POST http://127.0.0.1:11434/v1/chat/completions
//! {"messages":[{"content":"Say hello.","role":"user"}],"model":"llama3.2:latest"}
//! ```
//!
//! Two rules this example follows, and a real harness should too:
//!
//! - A model id comes from the server, so it is untrusted text. It is only ever placed in a JSON
//!   string value (serde escapes it); it is never pasted into the prompt or a command line.
//! - The credentials used for scanning are not forwarded to a discovered endpoint. A key for the
//!   server you pick is a separate decision that you make, for that one server.
//!
//! The request is printed, not sent, because this crate's public API does not expose an HTTP client.

use llm_discovery::{Providers, Targets, scan};
use serde_json::json;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let target = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "127.0.0.1".to_owned());

    let models = scan(&Providers::builtin(), Targets::parse(&target)?).await?;
    // The first model of a server that speaks the OpenAI API.
    let Some((model, base)) = models
        .iter()
        .find_map(|m| m.openai_base_url().map(|base| (m, base)))
    else {
        eprintln!("no model with an OpenAI-compatible endpoint found");
        return Ok(());
    };

    let url = format!("{}/chat/completions", base.as_str().trim_end_matches('/'));
    let body = json!({
        "model": model.id(),
        "messages": [{"role": "user", "content": "Say hello."}],
    });
    println!("POST {url}");
    println!("{body}");
    Ok(())
}
