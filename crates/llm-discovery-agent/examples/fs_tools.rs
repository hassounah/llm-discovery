// cargo run -p llm-discovery-agent --features fs-tools --example fs_tools -- <base-url> <model> <directory>
//! The fs toolkit: an agent that lists, finds, searches, reads and edits files inside one allowed directory.
//!
//! Paths outside the directory are asked about on the terminal. The question shows what the call would do and the
//! scopes on offer, using each scope's own label; the answer is one letter. A grant that outlives the turn
//! ("session" or "always") is printed by a sink, which is where an app would save it.

use llm_discovery_agent::fs_sandbox::{Access, Sandbox};
use llm_discovery_agent::fs_tools::FsAccess;
use llm_discovery_agent::{
    Agent, AgentEvent, ApprovalDecision, ApproverFn, BoxFuture, DiscoveredModel, Grant, GrantScope,
    GrantSink, GrantSinkError, ModelPool, SinkContext, SlotOptions,
};

/// Prints every grant the person chose to keep. An app would write it to its settings instead.
struct PrintingSink;

impl GrantSink for PrintingSink {
    fn save<'a>(
        &'a self,
        grant: &'a Grant,
        _cx: &'a SinkContext,
    ) -> BoxFuture<'a, Result<(), GrantSinkError>> {
        eprintln!(
            "[grant kept: {} for {}]",
            grant.label(),
            grant.scope().label()
        );
        Box::pin(std::future::ready(Ok(())))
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
    let [base_url, model, directory, ..] = args.as_slice() else {
        eprintln!(
            "usage: cargo run -p llm-discovery-agent --features fs-tools --example fs_tools -- <base-url> <model> <directory>"
        );
        std::process::exit(2);
    };
    let record = DiscoveredModel::at(base_url, model)?;
    let pool = ModelPool::builder()
        .record_with(&record, None, SlotOptions::new().with_window(WINDOW))?
        .build()?;

    // The directory is the only place the model may write; anything else needs an answer from the person.
    let access = FsAccess::new(Sandbox::for_dir(directory, Access::ReadWrite)?);

    let agent = Agent::builder(pool)
        .fs_tools(access)
        .grant_sink(PrintingSink)
        .approver(ApproverFn::blocking(|request, _app: &()| {
            // The detail is built by the library: its texts are cleaned, so they are safe to print.
            eprintln!("{}: {}", clean(&request.call.name), clean(&request.reason));
            let Some(detail) = &request.detail else {
                eprintln!("allow this call? [y/N]");
                return match read_answer().as_str() {
                    "y" => ApprovalDecision::approve(),
                    _ => ApprovalDecision::deny("declined at the terminal"),
                };
            };
            eprintln!("  {}", detail.summary());
            for subject in detail.subjects() {
                // the library sets the marker when the tool comes from a source the app does not trust
                let marker = if subject.untrusted() {
                    " [untrusted source]"
                } else {
                    ""
                };
                eprintln!("  - {}{marker}", subject.label());
            }
            // One letter per scope on offer, then n for no. A scope without a letter is not offered.
            let scopes: Vec<GrantScope> = detail
                .scopes()
                .iter()
                .copied()
                .filter(|scope| letter(*scope).is_some())
                .collect();
            let offered: Vec<String> = scopes
                .iter()
                .filter_map(|scope| Some(format!("{} = {}", letter(*scope)?, scope.label())))
                .collect();
            eprintln!("  allow: {}, n = no", offered.join(", "));
            let answer = read_answer();
            match scopes
                .iter()
                .find(|scope| letter(**scope).as_deref() == Some(answer.as_str()))
            {
                Some(GrantScope::Once) => ApprovalDecision::approve(),
                Some(scope) => ApprovalDecision::approve_for(*scope),
                None => ApprovalDecision::deny("declined at the terminal"),
            }
        }))
        .build()?;

    let mut run = agent.ask(
        "Find the Rust files in this directory, read the shortest one, and tell me what it does.",
    );
    while let Some(event) = run.next().await {
        match &event {
            AgentEvent::ToolFinished(exchange) => {
                eprintln!("[tool {}]", clean(&exchange.call.name))
            }
            AgentEvent::Finished(outcome) => println!("{}", outcome.stop),
            AgentEvent::Failed(error) => eprintln!("[failed: {error}]"),
            other => {
                if let Some(text) = other.text_delta() {
                    print!("{}", clean(text));
                }
            }
        }
    }
    Ok(())
}

/// The letter that stands for a scope in the question. A scope this example does not know has no letter, so it
/// cannot be chosen and the call can only be declined.
fn letter(scope: GrantScope) -> Option<String> {
    match scope {
        GrantScope::Once => Some("o"),
        GrantScope::Turn => Some("t"),
        GrantScope::Session => Some("s"),
        GrantScope::Always => Some("a"),
        _ => None,
    }
    .map(str::to_owned)
}

/// Text from the model or a file with its control characters removed (a newline is kept), so an escape sequence in
/// a file cannot move the cursor or fake a prompt on the terminal.
fn clean(text: &str) -> String {
    text.chars()
        .filter(|c| *c == '\n' || !c.is_control())
        .collect()
}

/// One trimmed line from the terminal; an empty or unreadable line is an empty answer.
fn read_answer() -> String {
    let mut line = String::new();
    let _ = std::io::stdin().read_line(&mut line);
    line.trim().to_lowercase()
}
