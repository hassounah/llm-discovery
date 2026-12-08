//! Adds a provider the library does not know, and a port a built-in provider does not use by default.
//!
//! Run: `cargo run --example custom_provider -- 127.0.0.1` (the target defaults to 127.0.0.1).
//! Expected output, if an OpenAI-compatible gateway listens on port 9000:
//!
//! ```text
//! my-gateway  http://127.0.0.1:9000/v1  some-model
//! ```
//!
//! With nothing listening it prints `no models found`.

use llm_discovery::{ProviderDef, ProviderId, Providers, Targets, scan};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let target = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "127.0.0.1".to_owned());

    // A server that speaks the OpenAI list-models format on port 9000.
    let gateway =
        ProviderDef::openai_compatible(ProviderId::custom("my-gateway")?, "My gateway", [9000])?;
    let providers = Providers::builtin()
        .with(gateway)
        // Text Generation Inference sometimes sits behind port 80.
        .add_ports(ProviderId::TGI, [80])?;

    let models = scan(&providers, Targets::parse(&target)?).await?;
    for model in &models {
        println!("{model}");
    }
    if models.is_empty() {
        eprintln!("no models found");
    }
    Ok(())
}
