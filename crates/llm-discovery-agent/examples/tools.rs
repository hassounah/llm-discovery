// cargo run -p llm-discovery-agent --example tools -- <base-url> <model>
//! Tools and approvals: the model may call a harmless tool freely, and a tool that changes something is asked
//! about on the terminal first.

use llm_discovery_agent::{
    Agent, AgentEvent, ApprovalDecision, ApproverFn, DiscoveredModel, ModelPool, SlotOptions,
    ToolError, ToolOutput, ToolSet, ToolSpec, ToolTraits,
};
use serde::Deserialize;
use serde_json::json;

#[derive(Deserialize)]
struct City {
    city: String,
}

#[derive(Deserialize)]
struct Number {
    value: String,
}

#[derive(Deserialize)]
struct Note {
    text: String,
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
        eprintln!("usage: cargo run -p llm-discovery-agent --example tools -- <base-url> <model>");
        std::process::exit(2);
    };
    let record = DiscoveredModel::at(base_url, model)?;
    let pool = ModelPool::builder()
        .record_with(&record, None, SlotOptions::new().with_window(WINDOW))?
        .build()?;

    let city = json!({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]});
    let number =
        json!({"type":"object","properties":{"value":{"type":"string"}},"required":["value"]});
    let note = json!({"type":"object","properties":{"text":{"type":"string"}},"required":["text"]});
    let tools = ToolSet::new()
        .function(
            ToolSpec::new("weather", "The weather in a city", city),
            |args: City, _cx| async move { Ok(ToolOutput::text(format!("Sunny in {}", args.city))) },
        )
        // A tool that can fail. `ToolError::from_display` makes the error's text the tool's result, and the model
        // sees that text: it reads "invalid digit found in string" and can try again with a number. Pass only
        // errors whose message you are happy to show it (an I/O error that names a path is usually not).
        // A tool's output is fenced as untrusted data by default. This one returns only a number it computed, so it
        // opts out; the tools that return what a page or a file says should not.
        .function_with(
            ToolSpec::new("double", "Doubles a whole number", number),
            ToolTraits::new().with_untrusted_output(false),
            |args: Number, _cx| async move {
                let value: i64 = args.value.parse().map_err(|e| ToolError::from_display(&e))?;
                Ok(ToolOutput::text((value * 2).to_string()))
            },
        )
        // Marked: the library asks the approver before every call, whatever the policy says.
        .function_with(
            ToolSpec::new("save_note", "Save a note to disk", note),
            ToolTraits::new().with_requires_approval(true),
            |args: Note, _cx| async move { Ok(ToolOutput::text(format!("saved {} bytes", args.text.len()))) },
        );

    let agent = Agent::builder(pool)
        .tools(tools)
        .approver(ApproverFn::blocking(|request, _app: &()| {
            // `display_arguments` is cut and stripped of control characters, so a hostile argument cannot
            // rewrite the terminal. Never print the raw JSON of a call here.
            eprintln!(
                "approve {}({})? [y/N]",
                request.call.name,
                request.display_arguments()
            );
            let mut line = String::new();
            let _ = std::io::stdin().read_line(&mut line);
            if line.trim() == "y" {
                ApprovalDecision::Approve
            } else {
                ApprovalDecision::deny("declined at the terminal")
            }
        }))
        .build()?;

    let mut run = agent.ask("What is the weather in Oslo? Then save a note about it.");
    while let Some(event) = run.next().await {
        match &event {
            AgentEvent::ToolFinished(exchange) => eprintln!("[tool {}]", exchange.call.name),
            AgentEvent::Finished(outcome) => println!("{}", outcome.stop),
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
