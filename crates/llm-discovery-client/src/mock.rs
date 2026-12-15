//! Scripted fakes of the chat and embedding traits, for tests. Always compiled; no extra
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

use futures_util::stream;
use llm_discovery::ModelFeature;

use crate::chat::{
    ChatEvent, ChatModel, ChatRequest, ChatResponse, ChatStream, FinishReason, ModelInfo,
    TokenCount,
};
use crate::embed::{EmbeddingModel, EmbeddingRequest, Embeddings};
use crate::error::{ClientError, Scrubber};
use crate::message::{AiMessage, ToolCall};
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
    /// The server answered with this HTTP status and this body. For a body built at run time, use
    /// [`MockChatModel::fail_with_body`].
    StatusWithBody {
        /// The HTTP status.
        status: u16,
        /// The reply body.
        body: &'static str,
    },
    /// The server answered HTTP 400 with a context-window rejection (a vLLM-style message) that
    /// [`ClientError::context_overflow`] classifies, carrying whichever sizes are `Some`.
    ContextOverflow {
        /// The model's limit in tokens.
        limit: Option<u64>,
        /// The request's size in tokens.
        requested: Option<u64>,
    },
    /// The server answered HTTP 429 with `Retry-After: <retry_after_secs>`.
    RateLimited {
        /// The `Retry-After` delta-seconds.
        retry_after_secs: u64,
    },
}

/// The body a [`MockFailure::ContextOverflow`] answers with.
fn overflow_body(limit: Option<u64>, requested: Option<u64>) -> String {
    match (limit, requested) {
        (Some(l), Some(r)) => format!(
            "This model's maximum context length is {l} tokens. However, your request has {r} input tokens."
        ),
        (Some(l), None) => format!("This model's maximum context length is {l} tokens."),
        (None, Some(r)) => format!(
            "This model's maximum context length is exceeded: your request has {r} input tokens."
        ),
        (None, None) => "This model's maximum context length is exceeded.".to_owned(),
    }
}

impl MockFailure {
    fn error(self, model: &str) -> ClientError {
        match self {
            Self::Status(code) => {
                ClientError::status_error(MOCK_ORIGIN, model, code, "", None, Scrubber::none())
            }
            Self::StatusWithBody { status, body } => {
                ClientError::status_error(MOCK_ORIGIN, model, status, body, None, Scrubber::none())
            }
            Self::ContextOverflow { limit, requested } => ClientError::status_error(
                MOCK_ORIGIN,
                model,
                400,
                &overflow_body(limit, requested),
                None,
                Scrubber::none(),
            ),
            Self::RateLimited { retry_after_secs } => ClientError::status_error(
                MOCK_ORIGIN,
                model,
                429,
                "",
                Some(Duration::from_secs(retry_after_secs)),
                Scrubber::none(),
            ),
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

fn body_error(model: &str, status: u16, body: &str) -> ClientError {
    ClientError::status_error(MOCK_ORIGIN, model, status, body, None, Scrubber::none())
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
    FailBody(u16, String),
    StreamThenFail(Vec<ChatEvent>, MockFailure),
    Hang,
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
    /// What `count_tokens` answers; `None` means "cannot count".
    token_count: Option<u64>,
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
            token_count: None,
        }
    }

    fn push(self, step: ChatStep) -> Self {
        lock(&self.state).steps.push_back(step);
        self
    }

    /// Sets what `count_tokens` answers: `Some(n)` is `Ok(Some(TokenCount { tokens: n, templated: false }))`,
    /// and `None` (the default) is `Ok(None)`, "cannot count". A count is not a request: it is not recorded
    /// by [`requests`](Self::requests) and uses no scripted step.
    #[must_use]
    pub fn with_token_count(mut self, tokens: Option<u64>) -> Self {
        self.token_count = tokens;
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

    /// Scripts a reply with the given text, tool calls and finish reason.
    #[must_use]
    pub fn reply_with_finish(
        self,
        text: impl Into<String>,
        calls: Vec<ToolCall>,
        finish: FinishReason,
    ) -> Self {
        let mut message = AiMessage::new(text);
        message.tool_calls = calls;
        self.reply(ChatResponse::new(message, finish))
    }

    /// Scripts an HTTP error whose body is built at run time (a canary, overflow numbers).
    ///
    /// The body goes through the same scrub pipeline as a real server's.
    #[must_use]
    pub fn fail_with_body(self, status: u16, body: impl Into<String>) -> Self {
        self.push(ChatStep::FailBody(status, body.into()))
    }

    /// Scripts a stream that yields `events` and then fails with `failure`. `chat` fails with it too.
    #[must_use]
    pub fn reply_stream_then_fail(self, events: Vec<ChatEvent>, failure: MockFailure) -> Self {
        self.push(ChatStep::StreamThenFail(events, failure))
    }

    /// Scripts a call that never completes: `chat` never resolves and `stream` never yields. Drop the
    /// future or the stream to end it (a cancel test does).
    #[must_use]
    pub fn hang(self) -> Self {
        self.push(ChatStep::Hang)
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

    fn count_tokens(
        &self,
        _request: &ChatRequest,
    ) -> Pin<Box<dyn Future<Output = Result<Option<TokenCount>, ClientError>> + Send + '_>> {
        let count = self
            .token_count
            .map(|tokens| TokenCount::new(tokens, false));
        Box::pin(std::future::ready(Ok(count)))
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
                Some(ChatStep::FailBody(status, body)) => Err(body_error(&model, status, &body)),
                Some(ChatStep::StreamThenFail(events, failure)) => {
                    let items = events
                        .into_iter()
                        .map(Ok)
                        .chain([Err(failure.error(&model))]);
                    ChatStream::from_events(items).collect_response().await
                }
                Some(ChatStep::Hang) => std::future::pending().await,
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
            Ok(Some(ChatStep::FailBody(status, body))) => {
                ChatStream::from_events([Err(body_error(model, status, &body))])
            }
            Ok(Some(ChatStep::StreamThenFail(events, failure))) => ChatStream::from_events(
                events
                    .into_iter()
                    .map(Ok)
                    .chain([Err(failure.error(model))]),
            ),
            Ok(Some(ChatStep::Hang)) => ChatStream::from_stream(stream::pending()),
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
    use crate::error::ContextOverflow;
    use crate::{ChatModelExt, EmbeddingModelExt};

    static_assertions::assert_impl_all!(MockFailure: Copy, Eq);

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

    fn done(text: &str) -> ChatEvent {
        ChatEvent::Done(reply(text))
    }

    #[tokio::test]
    async fn the_new_failures_carry_what_they_promise() {
        let model = MockChatModel::new("m")
            .fail(MockFailure::ContextOverflow {
                limit: Some(4096),
                requested: Some(5000),
            })
            .fail(MockFailure::ContextOverflow {
                limit: None,
                requested: None,
            })
            .fail(MockFailure::RateLimited {
                retry_after_secs: 7,
            })
            .fail(MockFailure::StatusWithBody {
                status: 503,
                body: "overloaded",
            })
            .fail(MockFailure::Status(500));
        let e = model.invoke("a").await.unwrap_err();
        assert_eq!(e.status(), Some(400));
        assert_eq!(
            e.context_overflow(),
            Some(ContextOverflow::new(Some(4096), Some(5000)))
        );
        let e = model.invoke("b").await.unwrap_err();
        assert_eq!(e.context_overflow(), Some(ContextOverflow::new(None, None)));
        let e = model.invoke("c").await.unwrap_err();
        assert_eq!(e.status(), Some(429));
        assert_eq!(e.retry_after(), Some(Duration::from_secs(7)));
        assert!(e.is_transient());
        let e = model.invoke("d").await.unwrap_err();
        assert!(e.to_string().contains("overloaded"), "{e}");
        assert_eq!(e.context_overflow(), None);
        assert_eq!(model.invoke("e").await.unwrap_err().retry_after(), None);
    }

    #[tokio::test]
    async fn the_new_failures_stream_too() {
        let model = MockChatModel::new("m")
            .fail(MockFailure::RateLimited {
                retry_after_secs: 2,
            })
            .fail(MockFailure::ContextOverflow {
                limit: Some(10),
                requested: None,
            });
        let e = ChatModel::stream(&model, "x".into())
            .collect_response()
            .await
            .unwrap_err();
        assert_eq!(e.retry_after(), Some(Duration::from_secs(2)));
        let e = ChatModel::stream(&model, "x".into())
            .collect_response()
            .await
            .unwrap_err();
        assert_eq!(
            e.context_overflow(),
            Some(ContextOverflow::new(Some(10), None))
        );
    }

    #[tokio::test]
    async fn fail_with_body_builds_the_body_at_run_time() {
        let limit = 2048;
        let model = MockChatModel::new("m")
            .fail_with_body(
                400,
                format!("This model's maximum context length is {limit} tokens."),
            )
            .fail_with_body(500, "boom");
        let e = model.invoke("a").await.unwrap_err();
        assert_eq!(
            e.context_overflow(),
            Some(ContextOverflow::new(Some(2048), None))
        );
        let e = ChatModel::stream(&model, "x".into())
            .collect_response()
            .await
            .unwrap_err();
        assert_eq!(e.status(), Some(500));
        assert!(e.to_string().contains("boom"), "{e}");
    }

    #[tokio::test]
    async fn fail_with_body_goes_through_the_mock_scrub_without_a_key() {
        let model = MockChatModel::new("m").fail_with_body(500, "line one\nline two");
        let shown = model.invoke("a").await.unwrap_err().to_string();
        assert!(!shown.contains('\n'), "{shown:?}");
    }

    #[tokio::test]
    async fn a_stream_then_a_failure_yields_the_events_then_the_error() {
        let events = vec![
            ChatEvent::TextDelta("par".into()),
            ChatEvent::TextDelta("tial".into()),
        ];
        let model = MockChatModel::new("m")
            .reply_stream_then_fail(events.clone(), MockFailure::Timeout)
            .reply_stream_then_fail(events.clone(), MockFailure::Connect);
        let mut stream = ChatModel::stream(&model, "x".into());
        assert_eq!(stream.next().await.unwrap().unwrap(), events[0]);
        assert_eq!(stream.next().await.unwrap().unwrap(), events[1]);
        let error = stream.next().await.unwrap().unwrap_err();
        assert!(matches!(error, ClientError::Timeout { .. }), "{error:?}");
        assert!(stream.next().await.is_none());
        // The unary path fails with the same error.
        let error = model.invoke("y").await.unwrap_err();
        assert!(matches!(error, ClientError::Connect { .. }), "{error:?}");
    }

    #[tokio::test]
    async fn reply_with_finish_sets_text_calls_and_reason() {
        let call = ToolCall::new("1", "weather", serde_json::json!({"city": "Oslo"}));
        let model = MockChatModel::new("m")
            .reply_with_finish("", vec![call.clone()], FinishReason::ToolCalls)
            .reply_with_finish("cut", vec![], FinishReason::Length);
        let first = model.chat("a".into()).await.unwrap();
        assert_eq!(first.message.tool_calls, vec![call]);
        assert_eq!(first.finish_reason, FinishReason::ToolCalls);
        let second = ChatModel::stream(&model, "b".into())
            .collect_response()
            .await
            .unwrap();
        assert_eq!(second.message.text, "cut");
        assert_eq!(second.finish_reason, FinishReason::Length);
    }

    #[tokio::test(start_paused = true)]
    async fn a_hung_unary_call_never_resolves() {
        let model = MockChatModel::new("m").hang().reply(reply("after"));
        let outcome = tokio::time::timeout(Duration::from_secs(3600), model.invoke("a")).await;
        assert!(outcome.is_err(), "a hung call resolved");
        // The script moved on: the next call gets the next step.
        assert_eq!(model.invoke("b").await.unwrap().text, "after");
    }

    #[tokio::test(start_paused = true)]
    async fn a_hung_stream_never_yields_and_dropping_it_leaves_no_task() {
        let model = MockChatModel::new("m").hang().reply_stream(vec![done("x")]);
        let mut stream = ChatModel::stream(&model, "a".into());
        let outcome = tokio::time::timeout(Duration::from_secs(3600), stream.next()).await;
        assert!(outcome.is_err(), "a hung stream yielded");
        drop(stream);

        // A task that owns a hung stream is ended by an abort, and nothing outlives it.
        let mut hung = ChatModel::stream(&MockChatModel::new("h").hang(), "a".into());
        let task = tokio::spawn(async move { hung.next().await });
        tokio::task::yield_now().await;
        task.abort();
        assert!(task.await.unwrap_err().is_cancelled());
        let alive = tokio::runtime::Handle::current()
            .metrics()
            .num_alive_tasks();
        assert_eq!(alive, 0, "a task is still alive");
        // The mock itself still works.
        assert_eq!(model.invoke("b").await.unwrap().text, "x");
    }
}
