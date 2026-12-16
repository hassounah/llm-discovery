// cargo run -p llm-discovery-agent --features blocking --example blocking -- <base-url> <model>
//! The blocking API: no async runtime in your code. `blocking::Agent` wraps an agent, and a run is an iterator of
//! events. It drives the agent on a private worker thread, so it is not for use from inside an async task.

use std::io::Write;

use llm_discovery_agent::blocking;
use llm_discovery_agent::{Agent, AgentEvent, DiscoveredModel, ModelPool, SlotOptions};

fn main() {
    // an error is printed with `Display`, which never carries more than its message
    if let Err(error) = run() {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [base_url, model, ..] = args.as_slice() else {
        eprintln!(
            "usage: cargo run -p llm-discovery-agent --features blocking --example blocking -- <base-url> <model>"
        );
        std::process::exit(2);
    };
    let record = DiscoveredModel::at(base_url, model)?;
    let pool = ModelPool::builder()
        .record_with(&record, None, SlotOptions::new())?
        .build()?;
    let agent = blocking::Agent::new(Agent::builder(pool).build()?);

    for event in agent.ask("Say hello in five words.") {
        match &event {
            AgentEvent::Finished(outcome) => println!("\n{}", outcome.stop),
            AgentEvent::Failed(error) => eprintln!("[failed: {error}]"),
            other => {
                if let Some(text) = other.text_delta() {
                    print!("{text}");
                    std::io::stdout().flush()?;
                }
            }
        }
    }
    Ok(())
}
