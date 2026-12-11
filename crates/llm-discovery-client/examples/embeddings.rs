//! Embedding a few texts: one vector per input, all of one width.

// Run: cargo run -p llm-discovery-client --example embeddings -- <base-url> <model-id>

mod support;

use llm_discovery_client::{EmbeddingRequest, embedding_model};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (base, model) = support::arguments("embeddings");
    let client = embedding_model(&support::record(&base, &model)?, support::key()?)?;
    let texts = vec!["the sky is blue".to_owned(), "grass is green".to_owned()];
    let vectors = client.embed(EmbeddingRequest::new(texts)).await?;
    println!(
        "{} vectors of {} numbers each",
        vectors.len(),
        vectors.dimensions().unwrap_or(0)
    );
    Ok(())
}
