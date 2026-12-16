// cargo run -p llm-discovery-agent --example chat -- <base-url> <model> [session]
//! A multi-turn chat on a durable session: type a line, read the reply, quit with an empty line. Run it again with
//! the same session name and the conversation goes on from the files in `./sessions`.

use std::io::{BufRead, Write};
use std::sync::Arc;

use llm_discovery_agent::{
    Agent, AgentEvent, DiscoveredModel, FileStore, ModelPool, Opened, Session, SessionId,
    SlotOptions,
};

#[tokio::main]
async fn main() {
    // an error is printed with `Display`, which never carries more than its message
    if let Err(error) = run().await {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}

async fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [base_url, model, rest @ ..] = args.as_slice() else {
        eprintln!(
            "usage: cargo run -p llm-discovery-agent --example chat -- <base-url> <model> [session]"
        );
        std::process::exit(2);
    };
    let session_name = rest.first().map_or("chat", String::as_str);

    // Without `with_window` the window is assumed to be 4096 tokens; set the server's real one.
    let record = DiscoveredModel::at(base_url, model)?;
    let pool = ModelPool::builder()
        .record_with(&record, None, SlotOptions::new())?
        .build()?;
    let agent = Agent::builder(pool)
        .system("You are a helpful assistant. Answer briefly.")
        .build()?;

    // The store scrubs every secret the agent's redactor knows, so a registered secret never reaches the files.
    let store = Arc::new(
        FileStore::builder("./sessions")
            .redactor(agent.redactor())
            .build()?,
    );
    let Opened {
        session, report, ..
    } = Session::open_or_create(store, SessionId::new(session_name)?).await?;
    if !report.is_clean() {
        eprintln!("[the session had damage and was repaired: {report:?}]");
    }

    let stdin = std::io::stdin();
    for line in stdin.lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            break;
        }
        let mut run = agent.chat(&session, line);
        while let Some(event) = run.next().await {
            if let Some(text) = event.text_delta() {
                print!("{text}");
                std::io::stdout().flush()?;
            }
            match &event {
                // Stopped is not failed: the reason says why the turn ended.
                AgentEvent::Finished(outcome) if !outcome.stop.is_completed() => {
                    eprintln!("\n[stopped: {}]", outcome.stop);
                }
                AgentEvent::Failed(error) => eprintln!("\n[failed: {error}]"),
                _ => {}
            }
        }
        println!();
    }
    Ok(())
}
