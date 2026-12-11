//! No scan: a record built by hand (D43), with the provider named, and a streamed answer.

// Run: cargo run -p llm-discovery-client --example direct -- <base-url> <model-id>

mod support;

use llm_discovery_client::{ChatEvent, ChatRequest, DiscoveredModel, ProviderId, Url, chat_model};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (base, model) = support::arguments("direct");
    // `at` takes the server's origin and the model id. Name the provider so the client uses the right wire;
    // an OpenAI-compatible server also needs the URL of its API.
    let mut record = DiscoveredModel::at(&base, &model)?;
    record.endpoint = record
        .endpoint
        .with_provider(ProviderId::VLLM)
        .with_openai_base_url(Url::parse(&format!("{}/v1", base.trim_end_matches('/')))?);
    let client = chat_model(&record, support::key()?)?;

    let reply = client
        .stream(ChatRequest::from("Say hi.").max_tokens(100))
        .collect_with(|event| {
            if let ChatEvent::TextDelta(piece) = event {
                print!("{piece}");
            }
        })
        .await?;
    println!(
        "\n[{} tokens]",
        reply.usage.and_then(|u| u.total_tokens()).unwrap_or(0)
    );
    Ok(())
}
