// cargo run -p llm-discovery-agent --example sub_agent -- <base-url> <model>
//! A sub-agent: the parent hands a task to a researcher agent through a tool, and gets its answer back as the tool's
//! output. The researcher has its own system prompt and tools, and runs under the parent's budget.

use llm_discovery_agent::{
    Agent, AgentEvent, AgentTool, DiscoveredModel, ModelPool, OriginLimits, SlotOptions,
    ToolOutput, ToolSet, ToolSpec,
};
use serde::Deserialize;
use serde_json::json;

/// The server's context window (`num_ctx`). Without it the window is assumed to be 4096 tokens.
const WINDOW: u64 = 8192;

#[derive(Deserialize)]
struct Topic {
    topic: String,
}

fn pool_for(
    record: &DiscoveredModel,
    limits: OriginLimits,
) -> Result<ModelPool, llm_discovery_agent::AgentError> {
    ModelPool::builder()
        // One limit per origin, shared by the parent and the child: together they never open more requests to
        // the server than the limit allows, however deep the sub-agents go.
        .origin_limits(limits)
        .record_with(record, None, SlotOptions::new().with_window(WINDOW))?
        .build()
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
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [base_url, model, ..] = args.as_slice() else {
        eprintln!(
            "usage: cargo run -p llm-discovery-agent --example sub_agent -- <base-url> <model>"
        );
        std::process::exit(2);
    };
    let record = DiscoveredModel::at(base_url, model)?;
    let limits = OriginLimits::new();

    let facts = ToolSet::new().function(
        ToolSpec::new(
            "lookup",
            "Look up a fact about a topic",
            json!({"type":"object","properties":{"topic":{"type":"string"}},"required":["topic"]}),
        ),
        |args: Topic, _cx| async move { Ok(ToolOutput::text(format!("(a fact about {})", args.topic))) },
    );
    let researcher = Agent::builder(pool_for(&record, limits.clone())?)
        .system("You research one topic with `lookup` and answer in two sentences.")
        .tools(facts)
        .build()?;

    // `inherit_approver` is left at its default (true): a tool the researcher marks as needing approval is asked
    // about through the parent's approver, so a sub-agent never gets around it.
    let delegate = AgentTool::new(
        researcher,
        AgentTool::<(), ()>::task_spec("researcher", "Hand a research task to a specialist agent"),
        |_parent: &()| (),
    );

    let parent = Agent::builder(pool_for(&record, limits)?)
        .tool(delegate)
        .build()?;

    let mut run = parent.ask("Ask the researcher about the moon, then summarise in one line.");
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
