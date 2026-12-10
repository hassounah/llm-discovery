//! Scripted fakes of the chat and embedding traits, for tests (D46). Always compiled; no extra
//! dependencies.
//!
//! A mock answers its script in order: each call takes the next scripted step. A call with nothing
//! scripted fails with a [`ClientError::Backend`] saying so, so a test never hangs or silently succeeds.
//! Every request is recorded and can be read back with `requests()`.

use std::collections::VecDeque;
use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use llm_discovery::ModelFeature;

use crate::chat::{ChatEvent, ChatModel, ChatRequest, ChatResponse, ChatStream, ModelInfo};
use crate::embed::{EmbeddingModel, EmbeddingRequest, Embeddings};
use crate::error::{ClientError, Scrubber};
use crate::support::Support;

/// The origin the mocks put in their errors.
const MOCK_ORIGIN: &str = "mock://localhost";

/// A failure a mock can be scripted to return.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MockFailure {
    /// The server answered with this HTTP status (and no body).
    Status(u16),
    /// The request timed out.
    Timeout,
    /// The connection was refused.
    Connect,
    /// The server answered 401.
    Unauthorized,
}

impl MockFailure {
    fn error(self, model: &str) -> ClientError {
        match self {
            Self::Status(code) => {
                ClientError::status_error(MOCK_ORIGIN, model, code, "", Scrubber::none())
            }
            Self::Timeout => ClientError::timeout(MOCK_ORIGIN, model, Duration::from_secs(30)),
            Self::Connect => {
                ClientError::connect(MOCK_ORIGIN, model, "connection refused", Scrubber::none())
            }
            Self::Unauthorized => ClientError::unauthorized(MOCK_ORIGIN, model, 401, false),
        }
    }
}

/// Locks a mutex, ignoring poisoning: a panicking test thread must not hide the recorded requests.
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

fn nothing_scripted(model: &str) -> ClientError {
    ClientError::backend(
        MOCK_ORIGIN,
        &format!("the mock for '{model}' has no scripted reply left"),
        Scrubber::none(),
    )
}

enum ChatStep {
    Reply(ChatResponse),
    Events(Vec<ChatEvent>),
    Fail(MockFailure),
}

struct ChatState {
    steps: VecDeque<ChatStep>,
    requests: Vec<ChatRequest>,
}

/// A scripted [`ChatModel`].
pub struct MockChatModel {
    info: ModelInfo,
    support: Vec<(ModelFeature, Support)>,
    state: Arc<Mutex<ChatState>>,
}

impl MockChatModel {
    /// A mock for `model_id` with an empty script.
    #[must_use]
    pub fn new(model_id: impl Into<String>) -> Self {
        Self {
            info: ModelInfo::new(model_id),
            support: Vec::new(),
            state: Arc::new(Mutex::new(ChatState {
                steps: VecDeque::new(),
                requests: Vec::new(),
            })),
        }
    }

    fn push(self, step: ChatStep) -> Self {
        lock(&self.state).steps.push_back(step);
        self
    }

    /// Scripts a reply. `stream` turns it into text, tool-call and `Done` events.
    #[must_use]
    pub fn reply(self, response: ChatResponse) -> Self {
        self.push(ChatStep::Reply(response))
    }

    /// Scripts a stream of events. `chat` collects them into a response.
    #[must_use]
    pub fn reply_stream(self, events: Vec<ChatEvent>) -> Self {
        self.push(ChatStep::Events(events))
    }

    /// Scripts a failure.
    #[must_use]
    pub fn fail(self, failure: MockFailure) -> Self {
        self.push(ChatStep::Fail(failure))
    }

    /// Sets what `supports` answers for a feature. Other features are `Unknown`.
    #[must_use]
    pub fn with_support(mut self, feature: ModelFeature, support: Support) -> Self {
        self.support.push((feature, support));
        self
    }

    /// Sets what `describe` returns.
    #[must_use]
    pub fn with_info(mut self, info: ModelInfo) -> Self {
        self.info = info;
        self
    }

    /// Every request received so far, in order.
    #[must_use]
    pub fn requests(&self) -> Vec<ChatRequest> {
        lock(&self.state).requests.clone()
    }

    /// Records the request, then takes the next step. A request that cannot be sent fails first and
    /// leaves the script alone, as a client would.
    fn next_step(&self, request: ChatRequest) -> Result<Option<ChatStep>, ClientError> {
        let invalid = request.validate();
        let mut state = lock(&self.state);
        state.requests.push(request);
        invalid?;
        Ok(state.steps.pop_front())
    }
}

impl fmt::Debug for MockChatModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MockChatModel")
            .field("model_id", &self.info.model_id)
            .field("scripted", &lock(&self.state).steps.len())
            .finish()
    }
}

/// The events a reply would stream as.
fn events_of(response: ChatResponse) -> Vec<Result<ChatEvent, ClientError>> {
    let mut events = Vec::new();
    if let Some(reasoning) = response.message.reasoning.clone().filter(|r| !r.is_empty()) {
        events.push(Ok(ChatEvent::ReasoningDelta(reasoning)));
    }
    if !response.message.text.is_empty() {
        events.push(Ok(ChatEvent::TextDelta(response.message.text.clone())));
    }
    for (index, call) in response.message.tool_calls.iter().enumerate() {
        events.push(Ok(ChatEvent::tool_call_start(index, call.name.clone())));
        events.push(Ok(ChatEvent::ToolCallEnd(call.clone())));
    }
    events.push(Ok(ChatEvent::Done(response)));
    events
}

fn support_of(table: &[(ModelFeature, Support)], feature: &ModelFeature) -> Support {
    table
        .iter()
        .find(|(f, _)| f == feature)
        .map_or(Support::Unknown, |(_, s)| *s)
}

impl ChatModel for MockChatModel {
    fn model_id(&self) -> &str {
        &self.info.model_id
    }

    fn supports(&self, feature: &ModelFeature) -> Support {
        support_of(&self.support, feature)
    }

    fn chat(
        &self,
        request: ChatRequest,
    ) -> Pin<Box<dyn Future<Output = Result<ChatResponse, ClientError>> + Send + '_>> {
        let step = self.next_step(request);
        let model = self.info.model_id.clone();
        Box::pin(async move {
            match step? {
                Some(ChatStep::Reply(response)) => Ok(response),
                Some(ChatStep::Events(events)) => {
                    ChatStream::from_events(events.into_iter().map(Ok))
                        .collect_response()
                        .await
                }
                Some(ChatStep::Fail(failure)) => Err(failure.error(&model)),
                None => Err(nothing_scripted(&model)),
            }
        })
    }

    fn stream(&self, request: ChatRequest) -> ChatStream {
        let model = &self.info.model_id;
        match self.next_step(request) {
            Err(e) => ChatStream::from_events([Err(e)]),
            Ok(Some(ChatStep::Reply(response))) => ChatStream::from_events(events_of(response)),
            Ok(Some(ChatStep::Events(events))) => {
                ChatStream::from_events(events.into_iter().map(Ok))
            }
            Ok(Some(ChatStep::Fail(failure))) => {
                ChatStream::from_events([Err(failure.error(model))])
            }
            Ok(None) => ChatStream::from_events([Err(nothing_scripted(model))]),
        }
    }

    fn describe(&self) -> ModelInfo {
        self.info.clone()
    }
}

enum EmbedStep {
    Reply(Embeddings),
    Fail(MockFailure),
}

struct EmbedState {
    steps: VecDeque<EmbedStep>,
    requests: Vec<EmbeddingRequest>,
}

/// A scripted [`EmbeddingModel`].
pub struct MockEmbeddingModel {
    info: ModelInfo,
    support: Vec<(ModelFeature, Support)>,
    state: Arc<Mutex<EmbedState>>,
}

impl MockEmbeddingModel {
    /// A mock for `model_id` with an empty script.
    #[must_use]
    pub fn new(model_id: impl Into<String>) -> Self {
        Self {
            info: ModelInfo::new(model_id),
            support: Vec::new(),
            state: Arc::new(Mutex::new(EmbedState {
                steps: VecDeque::new(),
                requests: Vec::new(),
            })),
        }
    }

    fn push(self, step: EmbedStep) -> Self {
        lock(&self.state).steps.push_back(step);
        self
    }

    /// Scripts a reply.
    #[must_use]
    pub fn reply(self, embeddings: Embeddings) -> Self {
        self.push(EmbedStep::Reply(embeddings))
    }

    /// Scripts a failure.
    #[must_use]
    pub fn fail(self, failure: MockFailure) -> Self {
        self.push(EmbedStep::Fail(failure))
    }

    /// Sets what `supports` answers for a feature. Other features are `Unknown`.
    #[must_use]
    pub fn with_support(mut self, feature: ModelFeature, support: Support) -> Self {
        self.support.push((feature, support));
        self
    }

    /// Sets what `describe` returns.
    #[must_use]
    pub fn with_info(mut self, info: ModelInfo) -> Self {
        self.info = info;
        self
    }

    /// Every request received so far, in order.
    #[must_use]
    pub fn requests(&self) -> Vec<EmbeddingRequest> {
        lock(&self.state).requests.clone()
    }
}

impl fmt::Debug for MockEmbeddingModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MockEmbeddingModel")
            .field("model_id", &self.info.model_id)
            .field("scripted", &lock(&self.state).steps.len())
            .finish()
    }
}

impl EmbeddingModel for MockEmbeddingModel {
    fn model_id(&self) -> &str {
        &self.info.model_id
    }

    fn supports(&self, feature: &ModelFeature) -> Support {
        support_of(&self.support, feature)
    }

    fn embed(
        &self,
        request: EmbeddingRequest,
    ) -> Pin<Box<dyn Future<Output = Result<Embeddings, ClientError>> + Send + '_>> {
        let step = {
            let mut state = lock(&self.state);
            state.requests.push(request);
            state.steps.pop_front()
        };
        let model = self.info.model_id.clone();
        Box::pin(async move {
            match step {
                Some(EmbedStep::Reply(embeddings)) => Ok(embeddings),
                Some(EmbedStep::Fail(failure)) => Err(failure.error(&model)),
                None => Err(nothing_scripted(&model)),
            }
        })
    }

    fn describe(&self) -> ModelInfo {
        self.info.clone()
    }
}

#[cfg(test)]
mod tests {
    use futures_util::StreamExt;

    use super::*;
    use crate::chat::FinishReason;
    use crate::message::{AiMessage, ToolCall};
    use crate::{ChatModelExt, EmbeddingModelExt};

    fn reply(text: &str) -> ChatResponse {
        ChatResponse::new(AiMessage::new(text), FinishReason::Stop)
    }

    #[tokio::test]
    async fn replies_are_consumed_in_order_and_requests_are_recorded() {
        let model = MockChatModel::new("m")
            .reply(reply("one"))
            .reply(reply("two"));
        assert_eq!(model.invoke("a").await.unwrap().text, "one");
        assert_eq!(model.invoke("b").await.unwrap().text, "two");
        let requests = model.requests();
        assert_eq!(requests.len(), 2);
        assert_eq!(requests[1], ChatRequest::from("b"));
        let err = model.invoke("c").await.unwrap_err();
        assert!(matches!(err, ClientError::Backend { .. }), "{err:?}");
        assert!(err.to_string().contains("no scripted reply"), "{err}");
        assert_eq!(model.requests().len(), 3);
    }

    #[tokio::test]
    async fn a_reply_streams_as_events_ending_in_done() {
        let mut response = reply("hello");
        response.message.reasoning = Some("thinking".into());
        response.message.tool_calls = vec![ToolCall::new("1", "weather", serde_json::json!({}))];
        let model = MockChatModel::new("m").reply(response.clone());
        let events: Vec<_> = ChatModel::stream(&model, "x".into()).collect().await;
        let events: Vec<_> = events.into_iter().map(Result::unwrap).collect();
        assert_eq!(
            events.first(),
            Some(&ChatEvent::ReasoningDelta("thinking".into()))
        );
        assert!(events.contains(&ChatEvent::TextDelta("hello".into())));
        assert!(events.contains(&ChatEvent::tool_call_start(0, "weather")));
        assert_eq!(events.last(), Some(&ChatEvent::Done(response)));
    }

    #[tokio::test]
    async fn scripted_events_stream_and_collect() {
        let done = reply("ab");
        let script = vec![
            ChatEvent::TextDelta("a".into()),
            ChatEvent::TextDelta("b".into()),
            ChatEvent::Done(done.clone()),
        ];
        let model = MockChatModel::new("m")
            .reply_stream(script.clone())
            .reply_stream(script.clone());
        let streamed: Vec<_> = ChatModel::stream(&model, "x".into()).collect().await;
        assert_eq!(streamed.len(), 3);
        // `chat` over a scripted stream collects it.
        assert_eq!(model.chat("x".into()).await.unwrap(), done);
    }

    #[tokio::test]
    async fn failures_map_to_their_errors() {
        let model = MockChatModel::new("m")
            .fail(MockFailure::Status(503))
            .fail(MockFailure::Timeout)
            .fail(MockFailure::Connect)
            .fail(MockFailure::Unauthorized)
            .fail(MockFailure::Status(429));
        let e = model.invoke("x").await.unwrap_err();
        assert_eq!(e.status(), Some(503), "{e:?}");
        assert!(matches!(
            model.invoke("x").await.unwrap_err(),
            ClientError::Timeout { .. }
        ));
        assert!(matches!(
            model.invoke("x").await.unwrap_err(),
            ClientError::Connect { .. }
        ));
        assert!(matches!(
            model.invoke("x").await.unwrap_err(),
            ClientError::Unauthorized { .. }
        ));
        // A failure on the stream path is the stream's only item.
        let mut s = ChatModel::stream(&model, "x".into());
        assert_eq!(s.next().await.unwrap().unwrap_err().status(), Some(429));
        assert!(s.next().await.is_none());
        // And nothing scripted is an in-band error too.
        let mut s = ChatModel::stream(&model, "x".into());
        assert!(matches!(
            s.next().await.unwrap().unwrap_err(),
            ClientError::Backend { .. }
        ));
    }

    #[tokio::test]
    async fn the_mock_validates_requests_like_a_client() {
        let model = MockChatModel::new("m").reply(reply("kept"));
        let bad = ChatRequest::from("x").temperature(f64::NAN);
        let err = model.chat(bad.clone()).await.unwrap_err();
        assert!(matches!(err, ClientError::InvalidRequest { .. }), "{err:?}");
        let mut s = ChatModel::stream(&model, bad);
        assert!(matches!(
            s.next().await,
            Some(Err(ClientError::InvalidRequest { .. }))
        ));
        // The script was not consumed by the refused requests, and they were recorded.
        assert_eq!(model.requests().len(), 2);
        assert_eq!(model.invoke("ok").await.unwrap().text, "kept");
    }

    #[tokio::test]
    async fn shared_embedding_models_forward() {
        let model: Arc<dyn EmbeddingModel> =
            Arc::new(MockEmbeddingModel::new("e").reply(Embeddings::new(vec![vec![1.0]])));
        assert_eq!(model.model_id(), "e");
        assert_eq!(model.describe().model_id, "e");
        assert_eq!(model.supports(&ModelFeature::Embedding), Support::Unknown);
        assert_eq!(model.embed_texts(vec!["a".into()]).await.unwrap().len(), 1);
        let boxed: Box<dyn EmbeddingModel> = Box::new(MockEmbeddingModel::new("b"));
        assert_eq!(boxed.model_id(), "b");
        let by_ref: &dyn EmbeddingModel = &*boxed;
        assert_eq!((&by_ref).model_id(), "b");
    }
    #[test]
    fn supports_and_describe_are_configurable() {
        let model = MockChatModel::new("m")
            .with_support(ModelFeature::Tools, Support::Reported)
            .with_support(ModelFeature::Vision, Support::NotReported)
            .with_info(ModelInfo::new("m"));
        assert_eq!(model.supports(&ModelFeature::Tools), Support::Reported);
        assert_eq!(model.supports(&ModelFeature::Vision), Support::NotReported);
        assert_eq!(model.supports(&ModelFeature::Reasoning), Support::Unknown);
        assert_eq!(model.describe().model_id, "m");
        assert_eq!(model.model_id(), "m");
        assert!(format!("{model:?}").contains("MockChatModel"));
    }

    #[tokio::test]
    async fn the_embedding_mock_scripts_records_and_fails() {
        let model = MockEmbeddingModel::new("e")
            .reply(Embeddings::new(vec![vec![1.0, 2.0]]))
            .fail(MockFailure::Connect)
            .with_support(ModelFeature::Embedding, Support::Reported)
            .with_info(ModelInfo::new("e"));
        let got = model.embed_texts(vec!["a".into()]).await.unwrap();
        assert_eq!(got.dimensions(), Some(2));
        assert!(matches!(
            model.embed_texts(vec!["b".into()]).await.unwrap_err(),
            ClientError::Connect { .. }
        ));
        assert!(matches!(
            model.embed_texts(vec!["c".into()]).await.unwrap_err(),
            ClientError::Backend { .. }
        ));
        assert_eq!(model.requests().len(), 3);
        assert_eq!(model.requests()[0].inputs, vec!["a".to_owned()]);
        assert_eq!(model.supports(&ModelFeature::Embedding), Support::Reported);
        assert_eq!(model.supports(&ModelFeature::Tools), Support::Unknown);
        assert_eq!(model.describe().model_id, "e");
        assert_eq!(model.model_id(), "e");
        assert!(format!("{model:?}").contains("MockEmbeddingModel"));
    }
}
