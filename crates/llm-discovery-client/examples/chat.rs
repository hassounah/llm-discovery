//! One question, one answer.

// Run: cargo run -p llm-discovery-client --example chat -- <base-url> <model-id>

mod support;

use llm_discovery_client::{ChatRequest, Message, chat_model};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (base, model) = support::arguments("chat");
    let client = chat_model(&support::record(&base, &model)?, support::key()?)?;
    let request = ChatRequest::new(vec![
        Message::system("Answer in one short sentence."),
        Message::human("Why is the sky blue?"),
    ])
    .max_tokens(200);
    let reply = client.chat(request).await?;
    println!("{}", reply.text());
    println!("(finished: {:?})", reply.finish_reason);
    Ok(())
}
