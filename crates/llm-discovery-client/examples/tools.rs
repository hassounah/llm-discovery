//! A tool call: the model asks, the caller runs the tool, the model answers.
//!
//! The client never runs a tool. It hands back the call, and the program decides what to do with it.

// Run: cargo run -p llm-discovery-client --example tools -- <base-url> <model-id>

mod support;

use llm_discovery_client::{
    ChatModelExt, ChatRequest, Message, ToolChoice, ToolOutput, ToolSpec, chat_model,
};
use serde::Deserialize;
use serde_json::json;

#[derive(Deserialize)]
struct Weather {
    city: String,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (base, model) = support::arguments("tools");
    let client = chat_model(&support::record(&base, &model)?, support::key()?)?;
    let weather = ToolSpec::new(
        "get_weather",
        "The current weather in a city.",
        json!({"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}),
    );
    let mut history = vec![Message::human("What is the weather in Oslo? Use the tool.")];
    let request = ChatRequest::new(history.clone())
        .tool(weather.clone())
        .tool_choice(ToolChoice::Auto)
        .max_tokens(200);
    let reply = client.chat(request).await?;

    if reply.tool_calls().is_empty() {
        println!("the model answered directly: {}", reply.text());
        return Ok(());
    }
    history.push(Message::Ai(reply.message.clone()));
    for call in reply.tool_calls() {
        // Arguments are model output: decode them as a type, and handle the error.
        let args: Weather = client.tool_arguments(call)?;
        println!("the model called {}({})", call.name, args.city);
        let output =
            ToolOutput::json(json!({"city": args.city, "forecast": "light rain", "celsius": 7}));
        history.push(Message::tool(call, output));
    }
    let reply = client
        .chat(ChatRequest::new(history).tool(weather).max_tokens(200))
        .await?;
    println!("{}", reply.text());
    Ok(())
}
