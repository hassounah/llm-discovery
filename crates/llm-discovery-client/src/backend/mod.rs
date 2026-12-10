//! Backend selection. The rig backend is the only one (private, D1).
//!
//! [`Backend`] is the internal seam the clients sit on: `ChatClient` and `EmbeddingClient` hold an
//! `Arc<dyn Backend>`, so they are complete before the rig wiring (2.3a-1) exists. Step 2.3a-2 adds
//! `precheck` below it.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use crate::chat::{ChatRequest, ChatResponse, ChatStream};
use crate::embed::{EmbeddingRequest, Embeddings};
use crate::error::ClientError;

mod rig;

pub(crate) use rig::RigBackend;

/// A boxed, sendable future.
pub(crate) type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// What a chat or embedding client needs from the wire below it. Every error it returns has already
/// been through the scrub pipeline.
pub(crate) trait Backend: Send + Sync {
    /// One unary chat call.
    fn chat(&self, request: ChatRequest) -> BoxFuture<'_, Result<ChatResponse, ClientError>>;

    /// One streamed chat call. Errors arrive in-band.
    fn stream(&self, request: ChatRequest) -> ChatStream;

    /// One embedding call.
    fn embed(&self, request: EmbeddingRequest) -> BoxFuture<'_, Result<Embeddings, ClientError>>;

    /// The same endpoint and transport, bound to another model id.
    fn with_model(&self, model_id: &str) -> Arc<dyn Backend>;
}
