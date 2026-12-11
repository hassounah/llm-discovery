//! Asking for JSON and reading it back as a Rust type, with the schema derived from the type.

// Run: cargo run -p llm-discovery-client --example typed --features schemars -- <base-url> <model-id>

mod support;

use llm_discovery_client::schemars::JsonSchema;
use llm_discovery_client::{ChatModelExt, ChatRequest, chat_model};
use serde::Deserialize;

/// A city and its weather. The doc comments become the schema's descriptions.
#[derive(Debug, Deserialize, JsonSchema)]
#[schemars(crate = "llm_discovery_client::schemars")]
struct Weather {
    /// The city.
    city: String,
    /// The temperature in degrees Celsius.
    celsius: f64,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (base, model) = support::arguments("typed");
    let client = chat_model(&support::record(&base, &model)?, support::key()?)?;
    let weather: Weather = client
        .structured_typed(ChatRequest::from("Invent the weather in Oslo.").max_tokens(200))
        .await?;
    println!("{}: {} degrees C", weather.city, weather.celsius);
    Ok(())
}
