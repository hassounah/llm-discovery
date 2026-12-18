// cargo run -p llm-discovery-agent --example approval_channel -- <base-url> <model>
//! An approver backed by a channel: the agent's side sends each request out and waits, and another task (in a real
//! app, a UI) answers. The question also appears as an `ApprovalRequested` event in the stream.

use std::time::Duration;

use llm_discovery_agent::{
    Agent, AgentEvent, ApprovalDecision, ApprovalRequest, Approver, BoxFuture, DiscoveredModel,
    ModelPool, SlotOptions, ToolOutput, ToolSet, ToolSpec, ToolTraits, TurnContext,
};
use serde::Deserialize;
use serde_json::json;
use tokio::sync::{mpsc, oneshot};

type Question = (ApprovalRequest, oneshot::Sender<ApprovalDecision>);

/// Sends every request to whoever holds the other end of the channel and waits for the answer.
struct ChannelApprover {
    questions: mpsc::Sender<Question>,
}

impl Approver for ChannelApprover {
    fn decide<'a>(
        &'a self,
        request: ApprovalRequest,
        _cx: &'a TurnContext<()>,
    ) -> BoxFuture<'a, ApprovalDecision> {
        Box::pin(async move {
            let (reply, answer) = oneshot::channel();
            if self.questions.send((request, reply)).await.is_err() {
                return ApprovalDecision::deny("nobody is listening for approvals");
            }
            // A dropped reply is a refusal, never an approval.
            answer
                .await
                .unwrap_or_else(|_| ApprovalDecision::deny("the approval was abandoned"))
        })
    }
}

#[derive(Deserialize)]
struct Path {
    path: String,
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
        eprintln!(
            "usage: cargo run -p llm-discovery-agent --example approval_channel -- <base-url> <model>"
        );
        std::process::exit(2);
    };
    let record = DiscoveredModel::at(base_url, model)?;
    let pool = ModelPool::builder()
        .record_with(&record, None, SlotOptions::new().with_window(WINDOW))?
        .build()?;

    let spec = ToolSpec::new(
        "delete_file",
        "Delete a file",
        json!({"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}),
    );
    let tools = ToolSet::new().function_with(
        spec,
        ToolTraits::new().with_requires_approval(true),
        |args: Path, _cx| async move {
            // a pretend tool: nothing is deleted
            Ok(ToolOutput::text(format!("would delete {}", args.path)))
        },
    );

    let (questions, mut inbox) = mpsc::channel::<Question>(4);
    // The other task: in a real app this is the UI. Here it asks on the terminal.
    let ui = tokio::spawn(async move {
        while let Some((request, reply)) = inbox.recv().await {
            let shown = format!("{} {}", request.call.name, request.display_arguments());
            let answer = tokio::task::spawn_blocking(move || {
                eprintln!("approve {shown}? [y/N]");
                let mut line = String::new();
                let _ = std::io::stdin().read_line(&mut line);
                if line.trim() == "y" {
                    ApprovalDecision::Approve
                } else {
                    ApprovalDecision::deny("declined")
                }
            })
            .await
            .unwrap_or_else(|_| ApprovalDecision::deny("the prompt failed"));
            let _ = reply.send(answer);
        }
    });

    let agent = Agent::builder(pool)
        .tools(tools)
        .approver(ChannelApprover { questions })
        // Set on purpose: without an answer in a minute the call is refused, and the turn goes on.
        .approval_timeout(Some(Duration::from_secs(60)))
        .build()?;

    let mut run = agent.ask("Please delete the file notes.txt.");
    while let Some(event) = run.next().await {
        match &event {
            AgentEvent::ApprovalRequested(request) => {
                eprintln!("[event: approval requested for {}]", request.call.name);
            }
            AgentEvent::Finished(outcome) => println!("{}", outcome.stop),
            AgentEvent::Failed(error) => eprintln!("[failed: {error}]"),
            other => {
                if let Some(text) = other.text_delta() {
                    print!("{text}");
                }
            }
        }
    }
    drop(agent); // closes the channel, so the UI task ends
    ui.await?;
    Ok(())
}
