//! Printing the reply as it arrives, then keeping the finished message for the next turn.

// Run: cargo run -p llm-discovery-client --example stream -- <base-url> <model-id>

mod support;

use std::io::Write;

use llm_discovery_client::{ChatEvent, ChatRequest, Message, chat_model};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (base, model) = support::arguments("stream");
    let client = chat_model(&support::record(&base, &model)?, support::key()?)?;
    let mut history = vec![Message::human("Count from one to five, in words.")];

    let reply = client
        .stream(ChatRequest::new(history.clone()).max_tokens(200))
        .collect_with(|event| {
            if let ChatEvent::TextDelta(piece) = event {
                print!("{piece}");
                let _ = std::io::stdout().flush();
            }
        })
        .await?;
    println!();

    // The finished message goes back into the history for the next turn.
    history.push(Message::Ai(reply.message));
    history.push(Message::human("Now backwards."));
    let reply = client
        .chat(ChatRequest::new(history).max_tokens(200))
        .await?;
    println!("{}", reply.text());
    Ok(())
}
