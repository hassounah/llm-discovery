use llm_discovery_agent::{Agent, ModelPool, Providers, SlotOptions, Target, scan};

async fn from_a_scan(host: &str) -> Result<(), Box<dyn std::error::Error>> {
    // Find the models a server offers, then put the first one in a pool.
    let records = scan(&Providers::builtin(), Target::host(host)?).await?;
    let record = records.first().ok_or("the server offers no model")?;
    let pool = ModelPool::builder()
        .record_with(record, None, SlotOptions::new().with_window(8192))?
        .build()?;
    let agent = Agent::builder(pool).build()?;
    println!("{:?}", agent.ask("hello").outcome().await?.reply_text());
    Ok(())
}
