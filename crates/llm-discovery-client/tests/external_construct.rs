//! T13: every public type can be built from outside the crate, and both traits can be implemented with
//! only their required methods (D4, D45). `Send`, `Sync` and object safety are asserted here too.

#![allow(clippy::expect_used)] // test helpers outside `#[test]` fns

use std::future::Future;
use std::pin::Pin;

use llm_discovery_client::mock::{MockChatModel, MockEmbeddingModel, MockFailure};
use llm_discovery_client::{
    AiMessage, ApiKey, ChatClient, ChatEvent, ChatModel, ChatModelExt, ChatRequest, ChatResponse,
    ChatStream, ClientError, ClientOptions, ContentPart, EmbeddingClient, EmbeddingModel,
    EmbeddingModelExt, EmbeddingRequest, Embeddings, FinishReason, JsonSchemaFormat, Message,
    ModelFeature, ModelInfo, Protocol, ReasoningEffort, ResponseFormat, Support, ToolCall,
    ToolChoice, ToolOutput, ToolSpec, Usage,
};
use serde_json::json;
use static_assertions::{assert_impl_all, assert_obj_safe};

assert_obj_safe!(ChatModel, EmbeddingModel);
assert_impl_all!(ChatClient: Send, Sync, Clone, std::fmt::Debug);
assert_impl_all!(EmbeddingClient: Send, Sync, Clone, std::fmt::Debug);
assert_impl_all!(ChatStream: Send, futures_core::Stream);
assert_impl_all!(ClientError: Send, Sync, std::error::Error);
assert_impl_all!(MockChatModel: Send, Sync);
assert_impl_all!(MockEmbeddingModel: Send, Sync);
assert_impl_all!(ChatRequest: Send, Sync, Clone);
assert_impl_all!(ChatResponse: Send, Sync, Clone);
assert_impl_all!(Embeddings: Send, Sync, Clone);
assert_impl_all!(ClientOptions: Send, Sync, Clone);

/// Only the required methods: if a required method is ever added, this stops compiling.
struct MinimalChat;

impl ChatModel for MinimalChat {
    fn model_id(&self) -> &str {
        "minimal"
    }

    fn supports(&self, _feature: &ModelFeature) -> Support {
        Support::Unknown
    }

    fn chat(
        &self,
        request: ChatRequest,
    ) -> Pin<Box<dyn Future<Output = Result<ChatResponse, ClientError>> + Send + '_>> {
        let text = format!("{} message(s)", request.messages.len());
        Box::pin(async move { Ok(ChatResponse::new(AiMessage::new(text), FinishReason::Stop)) })
    }

    fn stream(&self, _request: ChatRequest) -> ChatStream {
        ChatStream::from_events([Ok(ChatEvent::TextDelta("x".into()))])
    }
}

struct MinimalEmbedding;

impl EmbeddingModel for MinimalEmbedding {
    fn model_id(&self) -> &str {
        "minimal"
    }

    fn supports(&self, _feature: &ModelFeature) -> Support {
        Support::Unknown
    }

    fn embed(
        &self,
        request: EmbeddingRequest,
    ) -> Pin<Box<dyn Future<Output = Result<Embeddings, ClientError>> + Send + '_>> {
        let n = request.inputs.len();
        Box::pin(async move { Ok(Embeddings::new(vec![vec![0.0]; n])) })
    }
}

fn block_on<T>(f: impl Future<Output = T>) -> T {
    tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("runtime")
        .block_on(f)
}

#[test]
fn the_traits_are_implementable_with_only_required_methods() {
    let chat: &dyn ChatModel = &MinimalChat;
    assert_eq!(chat.describe(), ModelInfo::new("minimal"));
    let reply = block_on(chat.invoke("hi")).expect("reply");
    assert_eq!(reply.text, "1 message(s)");
    let embed: &dyn EmbeddingModel = &MinimalEmbedding;
    assert_eq!(embed.describe().model_id, "minimal");
    let vectors = block_on(embed.embed_texts(vec!["a".into(), "b".into()])).expect("vectors");
    assert_eq!(vectors.len(), 2);
}

#[test]
fn every_public_value_type_is_built_from_outside() {
    let call = ToolCall::new("1", "weather", json!({"city": "Oslo"}));
    let spec = ToolSpec::new("weather", "Get weather", json!({"type": "object"}));
    let request = ChatRequest::new(vec![
        Message::system("be brief"),
        Message::human("hi"),
        Message::ai("hello"),
        Message::tool(&call, ToolOutput::text("sunny")),
        Message::human_parts(vec![ContentPart::text("part")]),
    ])
    .tool(spec)
    .tool_choice(ToolChoice::tool("weather"))
    .temperature(0.2)
    .top_p(0.9)
    .max_tokens(64)
    .seed(1)
    .stop(vec!["END".into()])
    .reasoning_effort(ReasoningEffort::Low)
    .response_format(ResponseFormat::json_object())
    .json_schema(JsonSchemaFormat::new(json!({})).name("x").strict(true))
    .extra("think", json!(false));
    assert_eq!(request.messages.len(), 5);

    let response = ChatResponse::new(
        AiMessage::new("ok").with_tool_call(call.clone()),
        FinishReason::ToolCalls,
    )
    .with_usage(Usage::new(Some(1), Some(2)));
    assert_eq!(response.tool_calls().len(), 1);
    assert_eq!(response.usage.and_then(|u| u.total_tokens()), Some(3));

    let embeddings = Embeddings::new(vec![vec![1.0]]).with_usage(Usage::new(Some(1), None));
    assert_eq!(embeddings.len(), 1);
    let request = EmbeddingRequest::new(vec!["a".into()])
        .dimensions(8)
        .truncate(true);
    assert_eq!(request.dimensions, Some(8));

    let mut info = ModelInfo::new("m");
    info.protocol = Some(Protocol::OllamaNative);
    assert_eq!(info.model_id, "m");
    assert!(ApiKey::new("sk-test-key").is_ok());
    let options = ClientOptions::builder().build().expect("default options");
    let _ = options.clone();
    for event in [
        ChatEvent::TextDelta("t".into()),
        ChatEvent::ReasoningDelta("r".into()),
        ChatEvent::tool_call_start(0, "weather"),
        ChatEvent::tool_call_delta(0, "{}"),
        ChatEvent::ToolCallEnd(call),
        ChatEvent::Done(response),
    ] {
        let _ = event.clone();
    }
}

#[test]
fn the_mocks_work_through_the_public_api() {
    let chat = MockChatModel::new("m")
        .reply(ChatResponse::new(AiMessage::new("hi"), FinishReason::Stop))
        .fail(MockFailure::Timeout);
    assert_eq!(block_on(chat.invoke("a")).expect("reply").text, "hi");
    assert!(matches!(
        block_on(chat.invoke("b")),
        Err(ClientError::Timeout { .. })
    ));
    let embed = MockEmbeddingModel::new("e").reply(Embeddings::new(vec![vec![1.0]]));
    assert_eq!(
        block_on(embed.embed_texts(vec!["x".into()]))
            .expect("vectors")
            .len(),
        1
    );
}
