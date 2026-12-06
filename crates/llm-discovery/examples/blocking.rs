//! The same scan without async: the blocking API, for programs that have no runtime of their own.
//!
//! Run: `cargo run --example blocking --features blocking -- 127.0.0.1` (the target defaults to
//! 127.0.0.1). Expected output, with Ollama running:
//!
//! ```text
//! ollama  http://127.0.0.1:11434/v1  llama3.2:latest
//! ```
//!
//! With nothing listening it prints `no models found`.

use llm_discovery::blocking;
use llm_discovery::{Providers, Targets};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let target = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "127.0.0.1".to_owned());

    let models = blocking::scan(&Providers::builtin(), Targets::parse(&target)?)?;
    for model in &models {
        println!("{model}");
    }
    if models.is_empty() {
        eprintln!("no models found");
    }
    Ok(())
}
