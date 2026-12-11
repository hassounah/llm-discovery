//! The blocking API: no async runtime in your code. Dropping the iterator cancels the request.

// Run: cargo run -p llm-discovery-client --example blocking --features blocking -- <base-url> <model-id>

mod support;

use llm_discovery_client::{ChatEvent, blocking};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (base, model) = support::arguments("blocking");
    let client = blocking::chat_model(&support::record(&base, &model)?, support::key()?)?;

    let reply = client.chat("Say hi in three words.")?;
    println!("{}", reply.text());

    // A stream is an iterator; `collect_with` prints the deltas as they arrive.
    client.stream("Count to five.").collect_with(|event| {
        if let ChatEvent::TextDelta(piece) = event {
            print!("{piece}");
        }
    })?;
    println!();
    Ok(())
}
