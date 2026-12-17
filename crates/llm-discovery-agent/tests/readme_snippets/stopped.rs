use llm_discovery_agent::{Agent, AgentError, Stopped};

// `into_result` is `Ok` for a reply you can use and `Err(Stopped)` for any other stop, so `?` works in a function
// that returns `Box<dyn std::error::Error>`.
async fn answer(agent: &Agent<()>) -> Result<String, Box<dyn std::error::Error>> {
    let outcome = agent.ask("What is 2 + 2?").outcome().await?;
    let reply = outcome.into_result()?;
    Ok(reply.text)
}

// To tell the stops apart, keep the outcome and read `stop`. A turn that reached the step limit still has a
// reply, because the loop makes one last call without tools; `reply_text` returns it.
async fn explain(agent: &Agent<()>) -> Result<(), AgentError> {
    let outcome = agent.ask("What is 2 + 2?").outcome().await?;
    match outcome.reply_text() {
        Some(text) if outcome.stop.is_completed() => println!("{text}"),
        Some(text) => println!("{text}\n[partial: {}]", outcome.stop),
        None => eprintln!("stopped with no reply: {}", outcome.stop),
    }
    Ok(())
}

fn what_went_wrong(error: &Stopped) -> String {
    format!("{} (steps: {})", error.stop, error.outcome.steps.len())
}
