// cargo run -p llm-discovery-agent --features schemars --example typed -- <base-url> <model>
//! Typed tools: the arguments are a struct, and the JSON schema the model sees is derived from it. Shown twice: with
//! `ToolSet::typed` for a closure, and with the `TypedTool` trait for a tool that is a type of its own.

use llm_discovery_agent::schemars::JsonSchema;
use llm_discovery_agent::{
    Agent, AgentEvent, DiscoveredModel, ModelPool, SlotOptions, ToolContext, ToolError, ToolOutput,
    ToolSet, Typed, TypedTool,
};
use serde::Deserialize;

/// The arguments of the `weather` tool. The doc comments become the descriptions the model reads.
#[derive(Deserialize, JsonSchema)]
#[schemars(crate = "llm_discovery_agent::schemars")]
struct Weather {
    /// The city to look up.
    city: String,
}

#[derive(Deserialize, JsonSchema)]
#[schemars(crate = "llm_discovery_agent::schemars")]
struct Add {
    /// The first number.
    a: i64,
    /// The second number.
    b: i64,
}

/// A tool as a type: its name, description and argument struct are in one place.
struct Adder;

impl TypedTool for Adder {
    type Args = Add;
    type Output = i64;
    const NAME: &'static str = "add";

    fn description(&self) -> String {
        "Adds two whole numbers".to_owned()
    }

    async fn call(&self, args: Add, _cx: ToolContext<()>) -> Result<i64, ToolError> {
        Ok(args.a + args.b)
    }
}

#[tokio::main]
async fn main() {
    // print the error with `Display`: it is for the person running this (a store error can name a file path)
    if let Err(error) = run().await {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}

async fn run() -> Result<(), Box<dyn std::error::Error>> {
    // The server's context window (`num_ctx`). Without it the window is assumed to be 4096 tokens.
    const WINDOW: u64 = 8192;
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [base_url, model, ..] = args.as_slice() else {
        eprintln!(
            "usage: cargo run -p llm-discovery-agent --features schemars --example typed -- <base-url> <model>"
        );
        std::process::exit(2);
    };
    let record = DiscoveredModel::at(base_url, model)?;
    let pool = ModelPool::builder()
        .record_with(&record, None, SlotOptions::new().with_window(WINDOW))?
        .build()?;

    let tools =
        ToolSet::new()
            .typed(
                "weather",
                "The weather in a city",
                |args: Weather, _cx| async move {
                    Ok(ToolOutput::text(format!("Sunny in {}", args.city)))
                },
            )
            .with(Typed(Adder));
    let agent = Agent::builder(pool).tools(tools).build()?;

    let mut run = agent.ask("What is 17 plus 25, and what is the weather in Oslo?");
    while let Some(event) = run.next().await {
        match &event {
            AgentEvent::Finished(outcome) => println!("\n{}", outcome.stop),
            AgentEvent::Failed(error) => eprintln!("[failed: {error}]"),
            other => {
                if let Some(text) = other.text_delta() {
                    print!("{text}");
                }
            }
        }
    }
    Ok(())
}
