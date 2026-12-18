// cargo run -p llm-discovery-agent --example background -- <base-url> <model> [questions]
//! Background turns under a supervisor: several questions run at once on separate sessions, the supervisor bounds
//! how many and for how long, and `drain` waits for them at the end.

use std::time::Duration;

use llm_discovery_agent::{
    Agent, DiscoveredModel, ModelPool, RunContext, Session, SlotOptions, Supervisor,
    SupervisorConfig, TurnInput,
};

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
            "usage: cargo run -p llm-discovery-agent --example background -- <base-url> <model> [questions]"
        );
        std::process::exit(2);
    };
    let questions: usize = rest.first().and_then(|n| n.parse().ok()).unwrap_or(3);
    let record = DiscoveredModel::at(base_url, model)?;
    let pool = ModelPool::builder()
        .record_with(&record, None, SlotOptions::new().with_window(WINDOW))?
        .build()?;
    let agent = Agent::builder(pool).build()?;

    // `turn_timeout` is set: a turn that hangs is cancelled after two minutes, whatever the model does.
    let supervisor = Supervisor::try_new(
        SupervisorConfig::new().with_turn_timeout(Some(Duration::from_secs(120))),
    )?;

    let mut turns = Vec::new();
    for n in 1..=questions {
        // One session per turn: a session takes one turn at a time.
        let session = Session::transient();
        let input = TurnInput::text(format!("Give me one fact about the number {n}."));
        let handle = supervisor.start_background(&agent, &session, input, RunContext::default())?;
        turns.push((n, handle));
    }
    for (n, handle) in turns {
        match handle.outcome().await {
            Ok(outcome) => {
                let reply = outcome.reply.map(|reply| reply.text).unwrap_or_default();
                println!("{n}: {reply} [{}]", outcome.stop);
            }
            Err(error) => eprintln!("{n}: failed: {error}"),
        }
    }

    // At shutdown: stop taking turns, give the rest 10 seconds, then cancel them.
    let report = supervisor.drain(Duration::from_secs(10)).await;
    eprintln!(
        "[{} finished, {} cancelled]",
        report.finished, report.aborted
    );
    Ok(())
}
