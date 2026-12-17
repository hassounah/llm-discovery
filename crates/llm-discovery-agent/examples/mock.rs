// cargo run -p llm-discovery-agent --example mock
//! An agent over a mock model: one tool round, one approval, no network and no arguments.

use llm_discovery_agent::mock::MockChatModel;
use llm_discovery_agent::{
    Agent, AiMessage, ApprovalDecision, ApproverFn, ChatResponse, FinishReason, ModelPool,
    ToolCall, ToolOutput, ToolSet, ToolSpec, ToolTraits,
};
use serde_json::json;

#[derive(serde::Deserialize)]
struct Greeting {
    who: String,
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
    let mut wants_the_tool = AiMessage::new("");
    wants_the_tool.tool_calls = vec![ToolCall::new("1", "greet", json!({"who": "world"}))];
    let model = MockChatModel::new("mock")
        .reply(ChatResponse::new(wants_the_tool, FinishReason::ToolCalls))
        .reply(ChatResponse::new(
            AiMessage::new("Done."),
            FinishReason::Stop,
        ));

    // A tool marked `requires_approval` is always asked about first (D78).
    let spec = ToolSpec::new("greet", "Greets someone", json!({"type": "object"}));
    let tools = ToolSet::new().function_with(
        spec,
        ToolTraits::new().with_requires_approval(true),
        |args: Greeting, _cx| async move {
            Ok(ToolOutput::text(format!(
                "Hello from the mock agent, {}",
                args.who
            )))
        },
    );

    let agent = Agent::builder(ModelPool::single(model))
        .tools(tools)
        .approver(ApproverFn::new(|request, _cx| async move {
            println!("approve {request}"); // Display sanitizes the arguments
            ApprovalDecision::Approve
        }))
        .build()?;

    let outcome = agent.ask("Say hello").outcome().await?;
    for exchange in outcome.steps.iter().flat_map(|step| step.tools.iter()) {
        if let llm_discovery_agent::ToolResult::Output { output, .. } = &exchange.result {
            println!("{}", serde_json::to_string(output)?);
        }
    }
    println!("{}", outcome.stop);
    Ok(())
}
