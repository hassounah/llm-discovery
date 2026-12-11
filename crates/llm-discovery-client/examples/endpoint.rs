//! One client for a whole server: list its models, then chat with one of them on the same connection.

// Run: cargo run -p llm-discovery-client --example endpoint -- <base-url> <model-id>

mod support;

use llm_discovery_client::endpoint_client;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (base, model) = support::arguments("endpoint");
    let record = support::record(&base, &model)?;
    let endpoint = endpoint_client(&record.endpoint, support::key()?)?;
    println!("bound to {}", endpoint.origin());

    // The lightweight listing: one request, basic cards.
    for listed in endpoint.list_models().await? {
        println!("  {}", listed.id());
    }

    // A chat client for the model you named, on the same transport.
    let reply = endpoint
        .chat_model(&model)
        .chat("Say hi in three words.")
        .await?;
    println!("{}", reply.text());
    Ok(())
}
