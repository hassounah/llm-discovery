//! Asking for JSON that matches a schema, and reading it back as a Rust type.

// Run: cargo run -p llm-discovery-client --example structured -- <base-url> <model-id>

mod support;

use llm_discovery_client::{ChatModelExt, ChatRequest, chat_model};
use serde::Deserialize;
use serde_json::json;

#[derive(Debug, Deserialize)]
struct Person {
    name: String,
    age: u32,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (base, model) = support::arguments("structured");
    let client = chat_model(&support::record(&base, &model)?, support::key()?)?;
    let schema = json!({
        "type": "object",
        "properties": {"name": {"type": "string"}, "age": {"type": "integer", "minimum": 0}},
        "required": ["name", "age"],
        "additionalProperties": false
    });
    let person: Person = client
        .structured(
            ChatRequest::from("Invent a person: a name and an age.").max_tokens(200),
            schema,
        )
        .await?;
    println!("{} is {}", person.name, person.age);
    Ok(())
}
