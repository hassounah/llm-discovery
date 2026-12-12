//! A scripted model: no server, no network. The first example to run.

// Run: cargo run -p llm-discovery-client --example mock

use llm_discovery_client::mock::MockChatModel;
use llm_discovery_client::{AiMessage, ChatModel, ChatRequest, ChatResponse, FinishReason};

#[tokio::main]
async fn main() -> Result<(), llm_discovery_client::ClientError> {
    let model = MockChatModel::new("scripted").reply(ChatResponse::new(
        AiMessage::new("Hello from the mock model."),
        FinishReason::Stop,
    ));
    let reply = model.chat(ChatRequest::from("Hi")).await?;
    println!("{}", reply.text());
    println!("the mock saw {} request(s)", model.requests().len());
    Ok(())
}
