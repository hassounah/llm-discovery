//! A blocking mirror of the async API, behind the `blocking` feature.
//!
//! The factories and the clients have the async names and accessors. Every call is *spawned* onto a private
//! two-worker runtime (created on first use and kept for the life of the process) and the caller waits on a
//! channel, so these functions are legal from any thread, including `spawn_blocking` threads and plain
//! `#[test]`s. Called from an async worker thread they block that worker, which is an anti-pattern but
//! cannot deadlock, because the work runs on the private runtime.
//!
//! [`ChatClient::stream`] returns a [`ChatIter`]. Dropping it cancels the request at once, even while the
//! server is silent: the forwarding task `select!`s between the next event and a cancel signal that `Drop`
//! fires, and the stream (with its socket) is dropped as soon as the signal arrives.

use std::fmt;
use std::future::Future;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender, TrySendError};
use std::time::Duration;

use tokio::runtime::{Builder, Runtime};
use tokio::sync::oneshot;

use crate::error::Scrubber;
use crate::{
    ApiKey, ChatEvent, ChatModel, ChatRequest, ChatResponse, ClientError, ClientOptions,
    DiscoveredEndpoint, DiscoveredModel, EmbeddingModel, EmbeddingRequest, Embeddings, ModelCard,
    ModelFeature, ModelInfo, ProbeReport, Protocol, ProviderId, Support, TokenCount, Url,
};

/// Events buffered between the stream and a [`ChatIter`]. A slow consumer pauses the forwarder.
const ITER_BUFFER: usize = 256;

/// How long the forwarder waits before retrying a full buffer.
const FULL_RETRY: Duration = Duration::from_millis(5);

static RUNTIME: OnceLock<Result<Runtime, String>> = OnceLock::new();

/// Forwarding tasks that have been started and have not ended.
static ALIVE: AtomicUsize = AtomicUsize::new(0);

fn runtime() -> Result<&'static Runtime, ClientError> {
    RUNTIME
        .get_or_init(|| {
            Builder::new_multi_thread()
                .worker_threads(2)
                .thread_name("llm-discovery-client-blocking")
                .enable_all()
                .build()
                .map_err(|e| format!("failed to start the blocking runtime: {e}"))
        })
        .as_ref()
        .map_err(|reason| runtime_error(reason))
}

fn runtime_error(reason: &str) -> ClientError {
    ClientError::backend("the blocking runtime", reason, Scrubber::none())
}

/// Runs `future` on the private runtime and waits for its result.
fn run<T: Send + 'static>(
    future: impl Future<Output = Result<T, ClientError>> + Send + 'static,
) -> Result<T, ClientError> {
    let runtime = runtime()?;
    let (tx, rx) = mpsc::channel();
    runtime.spawn(async move {
        let _ = tx.send(future.await);
    });
    rx.recv()
        .unwrap_or_else(|_| Err(runtime_error("the call ended without a result")))
}

/// The number of stream-forwarding tasks still running. A test hook: after a [`ChatIter`] is dropped it
/// reaches 0.
#[cfg(feature = "__test-support")]
#[doc(hidden)]
#[must_use]
pub fn alive_tasks() -> usize {
    ALIVE.load(Ordering::SeqCst)
}

/// Counts one forwarding task from before it is spawned until it ends.
struct Alive;

impl Alive {
    fn new() -> Self {
        ALIVE.fetch_add(1, Ordering::SeqCst);
        Self
    }
}

impl Drop for Alive {
    fn drop(&mut self) {
        ALIVE.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Like [`crate::chat_model`].
///
/// # Errors
///
/// As [`crate::chat_model`].
pub fn chat_model(
    model: &DiscoveredModel,
    api_key: Option<ApiKey>,
) -> Result<ChatClient, ClientError> {
    crate::chat_model(model, api_key).map(ChatClient::wrap)
}

/// Like [`crate::chat_model_with`].
///
/// # Errors
///
/// As [`crate::chat_model_with`].
pub fn chat_model_with(
    model: &DiscoveredModel,
    api_key: Option<ApiKey>,
    options: &ClientOptions,
) -> Result<ChatClient, ClientError> {
    crate::chat_model_with(model, api_key, options).map(ChatClient::wrap)
}

/// Like [`crate::embedding_model`].
///
/// # Errors
///
/// As [`crate::embedding_model`].
pub fn embedding_model(
    model: &DiscoveredModel,
    api_key: Option<ApiKey>,
) -> Result<EmbeddingClient, ClientError> {
    crate::embedding_model(model, api_key).map(EmbeddingClient::wrap)
}

/// Like [`crate::embedding_model_with`].
///
/// # Errors
///
/// As [`crate::embedding_model_with`].
pub fn embedding_model_with(
    model: &DiscoveredModel,
    api_key: Option<ApiKey>,
    options: &ClientOptions,
) -> Result<EmbeddingClient, ClientError> {
    crate::embedding_model_with(model, api_key, options).map(EmbeddingClient::wrap)
}

/// Like [`crate::endpoint_client`].
///
/// # Errors
///
/// As [`crate::endpoint_client`].
pub fn endpoint_client(
    endpoint: &DiscoveredEndpoint,
    api_key: Option<ApiKey>,
) -> Result<EndpointClient, ClientError> {
    crate::endpoint_client(endpoint, api_key).map(EndpointClient::wrap)
}

/// Like [`crate::endpoint_client_with`].
///
/// # Errors
///
/// As [`crate::endpoint_client_with`].
pub fn endpoint_client_with(
    endpoint: &DiscoveredEndpoint,
    api_key: Option<ApiKey>,
    options: &ClientOptions,
) -> Result<EndpointClient, ClientError> {
    crate::endpoint_client_with(endpoint, api_key, options).map(EndpointClient::wrap)
}

/// The blocking [`crate::ChatClient`]. Cloning is cheap.
#[derive(Clone)]
pub struct ChatClient {
    inner: crate::ChatClient,
}

impl ChatClient {
    fn wrap(inner: crate::ChatClient) -> Self {
        Self { inner }
    }

    /// One unary call.
    ///
    /// # Errors
    ///
    /// As [`crate::ChatClient::chat`].
    pub fn chat(&self, request: impl Into<ChatRequest>) -> Result<ChatResponse, ClientError> {
        let request = request.into();
        let client = self.inner.clone();
        run(async move { client.chat(request).await })
    }

    /// How many tokens the server counts in `request`, when it can say.
    ///
    /// # Errors
    ///
    /// As [`crate::ChatClient::count_tokens`].
    pub fn count_tokens(
        &self,
        request: impl Into<ChatRequest>,
    ) -> Result<Option<TokenCount>, ClientError> {
        let request = request.into();
        let client = self.inner.clone();
        run(async move { client.count_tokens(request).await })
    }

    /// One streamed call. Dropping the iterator cancels the request at once.
    pub fn stream(&self, request: impl Into<ChatRequest>) -> ChatIter {
        let request = request.into();
        let client = self.inner.clone();
        start_stream(move || client.stream(request))
    }

    /// The model id this client talks to.
    #[must_use]
    pub fn model_id(&self) -> &str {
        self.inner.model_id()
    }

    /// What the client knows about its model.
    #[must_use]
    pub fn describe(&self) -> ModelInfo {
        ChatModel::describe(&self.inner)
    }

    /// What the server reported about a feature. Never enforced.
    #[must_use]
    pub fn supports(&self, feature: &ModelFeature) -> Support {
        self.inner.supports(feature)
    }

    /// The protocol in use.
    #[must_use]
    pub fn protocol(&self) -> Protocol {
        self.inner.protocol()
    }

    /// The model's card, when the client was built from one.
    #[must_use]
    pub fn card(&self) -> Option<&ModelCard> {
        self.inner.card()
    }

    /// The provider, when the record named one.
    #[must_use]
    pub fn provider(&self) -> Option<&ProviderId> {
        self.inner.provider()
    }

    /// The same endpoint and transport, for another model.
    #[must_use]
    pub fn with_model(&self, model_id: &str) -> ChatClient {
        Self::wrap(self.inner.with_model(model_id))
    }
}

impl fmt::Debug for ChatClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "blocking::{:?}", self.inner)
    }
}

/// Forwards `stream` into `tx` until the stream ends, the receiver goes away or `cancel` fires. Returning
/// drops the stream, which closes the connection.
async fn forward(
    mut stream: crate::ChatStream,
    tx: SyncSender<Result<ChatEvent, ClientError>>,
    mut cancel: oneshot::Receiver<()>,
) {
    loop {
        let item = tokio::select! {
            biased;
            _ = &mut cancel => return,
            item = stream.next() => item,
        };
        let Some(mut item) = item else {
            return;
        };
        // `Done` and an error end the stream: nothing is polled after them, so a panic there cannot append
        // an item after the documented last one.
        let terminal = matches!(item, Ok(ChatEvent::Done(_)) | Err(_));
        loop {
            match tx.try_send(item) {
                Ok(()) if terminal => return,
                Ok(()) => break,
                Err(TrySendError::Disconnected(_)) => return,
                Err(TrySendError::Full(back)) => {
                    item = back;
                    tokio::select! {
                        biased;
                        _ = &mut cancel => return,
                        () = tokio::time::sleep(FULL_RETRY) => {}
                    }
                }
            }
        }
    }
}

/// Starts the forwarding task for the stream `make` builds (on the private runtime) and returns its iterator.
fn start_stream(make: impl FnOnce() -> crate::ChatStream + Send + 'static) -> ChatIter {
    let (tx, rx) = mpsc::sync_channel(ITER_BUFFER);
    let (cancel, cancelled) = oneshot::channel();
    let iter = ChatIter {
        events: rx,
        cancel: Some(cancel),
    };
    match runtime() {
        Ok(runtime) => {
            let alive = Alive::new();
            runtime.spawn(async move {
                let _alive = alive;
                // If anything below panics, the guard's drop sends the iterator a last error.
                let mut guard = Unfinished {
                    tx: tx.clone(),
                    finished: false,
                };
                forward(make(), tx, cancelled).await;
                guard.finished = true;
            });
        }
        Err(error) => {
            let _ = tx.try_send(Err(error));
        }
    }
    iter
}

/// Sends the iterator a final error when the forwarding task ends without finishing (a panic), so the
/// caller sees the cause rather than a stream that "ended without a final event".
struct Unfinished {
    tx: SyncSender<Result<ChatEvent, ClientError>>,
    finished: bool,
}

impl Drop for Unfinished {
    fn drop(&mut self) {
        if !self.finished {
            // A full buffer (the caller has not drained it) leaves the iterator's own end-of-stream.
            let _ = self
                .tx
                .try_send(Err(runtime_error("the stream task ended unexpectedly")));
        }
    }
}

/// The events of a streamed reply, as an iterator. [`ChatEvent::Done`] is the last item of a successful
/// stream; an error is the last item of a failed one. **Dropping it cancels the request at once**, even
/// while the server is silent.
pub struct ChatIter {
    events: Receiver<Result<ChatEvent, ClientError>>,
    cancel: Option<oneshot::Sender<()>>,
}

impl ChatIter {
    /// Reads the stream to its [`ChatEvent::Done`] and returns that response.
    ///
    /// # Errors
    ///
    /// The first error in the stream, or [`ClientError::Decode`] when it ends without `Done`.
    pub fn collect_response(self) -> Result<ChatResponse, ClientError> {
        self.collect_with(|_| {})
    }

    /// Like [`collect_response`](Self::collect_response), calling `f` on every event first.
    ///
    /// # Errors
    ///
    /// As [`collect_response`](Self::collect_response).
    pub fn collect_with(self, mut f: impl FnMut(&ChatEvent)) -> Result<ChatResponse, ClientError> {
        for item in self {
            let event = item?;
            f(&event);
            if let ChatEvent::Done(response) = event {
                return Ok(response);
            }
        }
        Err(ClientError::decode(
            "the reply stream",
            None,
            "the stream ended without a final event",
            Scrubber::none(),
        ))
    }
}

impl Iterator for ChatIter {
    type Item = Result<ChatEvent, ClientError>;

    fn next(&mut self) -> Option<Self::Item> {
        self.events.recv().ok()
    }
}

impl Drop for ChatIter {
    fn drop(&mut self) {
        if let Some(cancel) = self.cancel.take() {
            let _ = cancel.send(());
        }
    }
}

impl fmt::Debug for ChatIter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ChatIter").finish_non_exhaustive()
    }
}

/// The blocking [`crate::EmbeddingClient`]. Cloning is cheap.
#[derive(Clone)]
pub struct EmbeddingClient {
    inner: crate::EmbeddingClient,
}

impl EmbeddingClient {
    fn wrap(inner: crate::EmbeddingClient) -> Self {
        Self { inner }
    }

    /// One batch of inputs.
    ///
    /// # Errors
    ///
    /// As [`crate::EmbeddingClient::embed`].
    pub fn embed(&self, request: impl Into<EmbeddingRequest>) -> Result<Embeddings, ClientError> {
        let request = request.into();
        let client = self.inner.clone();
        run(async move { client.embed(request).await })
    }

    /// Embeds these texts as one batch.
    ///
    /// # Errors
    ///
    /// As [`embed`](Self::embed).
    pub fn embed_texts(&self, inputs: Vec<String>) -> Result<Embeddings, ClientError> {
        self.embed(EmbeddingRequest::new(inputs))
    }

    /// The model id this client talks to.
    #[must_use]
    pub fn model_id(&self) -> &str {
        self.inner.model_id()
    }

    /// What the client knows about its model.
    #[must_use]
    pub fn describe(&self) -> ModelInfo {
        EmbeddingModel::describe(&self.inner)
    }

    /// What the server reported about a feature. Never enforced.
    #[must_use]
    pub fn supports(&self, feature: &ModelFeature) -> Support {
        self.inner.supports(feature)
    }

    /// The protocol in use.
    #[must_use]
    pub fn protocol(&self) -> Protocol {
        self.inner.protocol()
    }

    /// The model's card, when the client was built from one.
    #[must_use]
    pub fn card(&self) -> Option<&ModelCard> {
        self.inner.card()
    }

    /// The provider, when the record named one.
    #[must_use]
    pub fn provider(&self) -> Option<&ProviderId> {
        self.inner.provider()
    }

    /// The same endpoint and transport, for another model.
    #[must_use]
    pub fn with_model(&self, model_id: &str) -> EmbeddingClient {
        Self::wrap(self.inner.with_model(model_id))
    }
}

impl fmt::Debug for EmbeddingClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "blocking::{:?}", self.inner)
    }
}

/// The blocking [`crate::EndpointClient`]: bound to one request origin. Cloning is cheap.
#[derive(Clone)]
pub struct EndpointClient {
    inner: crate::EndpointClient,
}

impl EndpointClient {
    fn wrap(inner: crate::EndpointClient) -> Self {
        Self { inner }
    }

    /// The request origin this client is bound to.
    #[must_use]
    pub fn origin(&self) -> &Url {
        self.inner.origin()
    }

    /// The server's models, from one listing.
    ///
    /// # Errors
    ///
    /// As [`crate::EndpointClient::list_models`].
    pub fn list_models(&self) -> Result<Vec<DiscoveredModel>, ClientError> {
        let client = self.inner.clone();
        run(async move { client.list_models().await })
    }

    /// A full probe of the bound server.
    ///
    /// # Errors
    ///
    /// As [`crate::EndpointClient::probe_models`].
    pub fn probe_models(&self) -> Result<ProbeReport, ClientError> {
        let client = self.inner.clone();
        run(async move { client.probe_models().await })
    }

    /// A chat client for `model_id` on this client's transport.
    #[must_use]
    pub fn chat_model(&self, model_id: &str) -> ChatClient {
        ChatClient::wrap(self.inner.chat_model(model_id))
    }

    /// A chat client for the model a record names, on this client's transport.
    ///
    /// # Errors
    ///
    /// As [`crate::EndpointClient::chat_model_for`].
    pub fn chat_model_for(&self, model: &DiscoveredModel) -> Result<ChatClient, ClientError> {
        self.inner.chat_model_for(model).map(ChatClient::wrap)
    }

    /// An embedding client for `model_id` on this client's transport.
    #[must_use]
    pub fn embedding_model(&self, model_id: &str) -> EmbeddingClient {
        EmbeddingClient::wrap(self.inner.embedding_model(model_id))
    }
}

impl fmt::Debug for EndpointClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "blocking::{:?}", self.inner)
    }
}

#[cfg(test)]
mod tests {
    use std::task::Poll;

    use super::*;

    #[test]
    fn a_panic_in_the_forwarder_reaches_the_caller_as_a_backend_error() {
        let iter = start_stream(|| {
            crate::ChatStream::from_stream(futures_util::stream::poll_fn(
                |_| -> Poll<Option<Result<ChatEvent, ClientError>>> { panic!("the stream broke") },
            ))
        });
        let error = iter.collect_response().expect_err("an error, not a reply");
        assert!(
            matches!(error, ClientError::Backend { .. }),
            "expected Backend, got {error:?}"
        );
        assert!(error.to_string().contains("ended unexpectedly"), "{error}");
    }

    #[test]
    fn nothing_is_polled_after_done_so_a_later_panic_adds_no_item() {
        let mut polled = false;
        let iter = start_stream(move || {
            crate::ChatStream::from_stream(futures_util::stream::poll_fn(
                move |_| -> Poll<Option<Result<ChatEvent, ClientError>>> {
                    assert!(!polled, "polled again after the terminal item");
                    polled = true;
                    Poll::Ready(Some(Ok(ChatEvent::Done(crate::ChatResponse::new(
                        crate::AiMessage::new("ok"),
                        crate::FinishReason::Stop,
                    )))))
                },
            ))
        });
        let items: Vec<_> = iter.collect();
        assert_eq!(items.len(), 1, "{items:?}");
        assert!(matches!(items[0], Ok(ChatEvent::Done(_))), "{items:?}");
    }

    #[test]
    fn a_panic_while_building_the_stream_is_reported_the_same_way() {
        let iter = start_stream(|| panic!("no stream"));
        assert!(matches!(
            iter.collect_response(),
            Err(ClientError::Backend { .. })
        ));
    }
}
