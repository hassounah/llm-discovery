//! The rig-backed implementation. Everything here is private: rig and its types never appear in the
//! crate's public API (D36).
//!
//! [`RigBackend`] builds one chat model on the crate's own transport (F3): a static dialect, the base URL
//! from the target, no catalog facts (D20) and rig's own idle timer off (D23), because the transport times
//! replies. It maps requests and errors in `convert`.

#[cfg(test)]
mod conformance_tests;
mod convert;
mod dialects;
mod embed;
mod http;
mod list;
mod ollama;
mod openai;
mod quiet;
mod stream;
#[cfg(test)]
mod tests;
mod tokenize;

use std::sync::Arc;

use rig_core::driver::DynModel;
use rig_core::operation::Completion;

use super::{Backend, BoxFuture};
use crate::chat::{ChatRequest, ChatResponse, ChatStream, TokenCount};
use crate::dispatch::Target;
use crate::embed::{EmbeddingRequest, Embeddings};
use crate::error::ClientError;
use crate::key::ApiKey;
use crate::options::Protocol;
use crate::transport::Transport;

use convert::ErrorContext;

/// The chat model for `target`, sending through `transport`.
pub(crate) fn chat(target: &Target, transport: Transport) -> DynModel<Completion> {
    match target.protocol {
        Protocol::OllamaNative => ollama::chat(target, transport),
        _ => openai::chat(target, transport),
    }
}

/// A [`Backend`] over rig: one transport bound to one origin, and one chat model on it.
pub(crate) struct RigBackend {
    target: Target,
    transport: Transport,
    /// Held to scrub server text (D13). The transport holds the header value.
    key: Option<ApiKey>,
    model: DynModel<Completion>,
    /// The request origin as text, for errors and logs.
    origin: String,
    /// Whether the library's own log records reach the caller's subscriber (off by default, see
    /// [`quiet`]).
    backend_logs: bool,
}

impl RigBackend {
    /// Builds the backend for a resolved target on a transport bound to its origin. With `backend_logs`
    /// the library's own records reach the caller's subscriber; without it they are dropped.
    pub(crate) fn new(
        target: Target,
        transport: Transport,
        key: Option<ApiKey>,
        backend_logs: bool,
    ) -> Self {
        let model = chat(&target, transport.clone());
        let origin = target.origin.ascii_serialization();
        Self {
            target,
            transport,
            key,
            model,
            origin,
            backend_logs,
        }
    }

    /// A client made with an empty model id (`EndpointClient::chat_model("")`, `with_model("")`) is
    /// refused at its first call, as the factories refuse a record with no model id.
    fn check_model(&self) -> Result<(), ClientError> {
        if self.target.model.trim().is_empty() {
            return Err(ClientError::invalid_request(
                "the model id is empty; give the id the server lists",
            ));
        }
        Ok(())
    }

    fn context(&self) -> ErrorContext<'_> {
        ErrorContext {
            origin: &self.origin,
            model: &self.target.model,
            key: self.key.as_ref(),
        }
    }
}

impl Backend for RigBackend {
    fn chat(&self, request: ChatRequest) -> BoxFuture<'_, Result<ChatResponse, ClientError>> {
        Box::pin(async move {
            self.check_model()?;
            super::precheck(
                self.target.protocol,
                dialects::features(self.target.protocol, self.target.provider.as_ref()),
                &request,
            )?;
            let mapped = convert::request(&request, self.target.protocol)?;
            // D31: the operation, origin, model and protocol; never a body, a query or the key.
            tracing::debug!(
                operation = "chat",
                origin = %self.origin,
                model = %self.target.model,
                protocol = ?self.target.protocol,
                "sending"
            );
            let reply = quiet::quiet(self.backend_logs, async { self.model.call(mapped).await })
                .await
                .map_err(|e| convert::map_error(&e, &self.context()))?;
            convert::response(&reply, &self.context())
        })
    }

    fn stream(&self, request: ChatRequest) -> ChatStream {
        let features = dialects::features(self.target.protocol, self.target.provider.as_ref());
        if let Err(error) = self
            .check_model()
            .and_then(|()| super::precheck(self.target.protocol, features, &request))
        {
            return ChatStream::from_events([Err(error)]);
        }
        stream::stream(
            &self.model,
            request,
            self.target.protocol,
            self.context(),
            self.backend_logs,
        )
    }

    fn embed(&self, request: EmbeddingRequest) -> BoxFuture<'_, Result<Embeddings, ClientError>> {
        Box::pin(async move {
            self.check_model()?;
            embed::embed(&self.transport, &self.target, self.context(), request).await
        })
    }

    fn list_models(&self) -> BoxFuture<'_, Result<Vec<String>, ClientError>> {
        Box::pin(list::list(&self.transport, &self.target, self.context()))
    }

    fn count_tokens(
        &self,
        request: &ChatRequest,
    ) -> BoxFuture<'_, Result<Option<TokenCount>, ClientError>> {
        // the text is built here so that the future does not borrow the request
        let text = request.flattened_text();
        Box::pin(async move {
            tokenize::count(&self.transport, &self.target, self.context(), &text).await
        })
    }

    fn with_model(&self, model_id: &str) -> Arc<dyn Backend> {
        let mut target = self.target.clone();
        model_id.clone_into(&mut target.model);
        Arc::new(Self::new(
            target,
            self.transport.clone(),
            self.key.clone(),
            self.backend_logs,
        ))
    }
}
