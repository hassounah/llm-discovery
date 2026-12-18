use llm_discovery_agent::{Agent, AgentBuilder, AgentError, ModelPool, RunContext, TurnInput};

struct YourContext {
    user: String,
}

async fn demo(pool: ModelPool) -> Result<(), AgentError> {
    let agent: Agent<YourContext> = AgentBuilder::<YourContext>::new(pool).build()?;
    let cx = RunContext::new(YourContext { user: "ada".into() });
    let outcome = agent
        .run(Vec::new(), TurnInput::text("hello"), cx)
        .outcome()
        .await?;
    println!("{:?}", outcome.reply_text());
    Ok(())
}
