// cargo run -p llm-discovery-agent --example autonomous -- <base-url> <model> [task]
//! An unattended run under a budget: it works without a person, so it has a deadline and a cap on model calls, and
//! it reports why it stopped and what it used.

use std::time::Duration;

use llm_discovery_agent::{
    Agent, AgentConfig, Budget, DiscoveredModel, ModelPool, SlotOptions, ToolOutput, ToolSet,
    ToolSpec,
};
use serde::Deserialize;
use serde_json::json;

#[derive(Deserialize)]
struct Expression {
    expression: String,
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
    let [base_url, model, rest @ ..] = args.as_slice() else {
        eprintln!(
            "usage: cargo run -p llm-discovery-agent --example autonomous -- <base-url> <model> [task]"
        );
        std::process::exit(2);
    };
    let task = rest.first().map_or(
        "Add 17 and 25 with the calculator, then say the result.",
        String::as_str,
    );
    let record = DiscoveredModel::at(base_url, model)?;
    let pool = ModelPool::builder()
        .record_with(&record, None, SlotOptions::new().with_window(WINDOW))?
        .build()?;

    let tools = ToolSet::new().function(
        ToolSpec::new(
            "calculator",
            "Evaluates an arithmetic expression",
            json!({"type":"object","properties":{"expression":{"type":"string"}},"required":["expression"]}),
        ),
        |args: Expression, _cx| async move {
            Ok(ToolOutput::text(format!("(pretend result of {})", args.expression)))
        },
    );

    // Both limits are set: the deadline bounds the time, and `max_model_calls` bounds the cost, whatever the
    // model decides to do.
    let budget = Budget::new()
        .with_deadline(Duration::from_secs(120))
        .with_max_model_calls(8);
    let agent = Agent::builder(pool)
        .tools(tools)
        .config(AgentConfig::new().with_budget(budget))
        .build()?;

    let outcome = agent.ask(task).outcome().await?;
    if let Some(reply) = &outcome.reply {
        println!("{}", reply.text);
    }
    // Stopped is not failed: a budget stop is an `Ok` outcome with its reason.
    println!("stop: {}", outcome.stop);
    println!("usage: {:?}", outcome.usage);
    Ok(())
}
