//! Embedding requests and results, the embedding traits and `EmbeddingClient` (TRD 4.4, 4.2, D53).

use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use llm_discovery::{ModelCard, ModelFeature, ProviderId};

use crate::backend::Backend;
use crate::chat::{ModelInfo, Usage};
use crate::error::{ClientError, origin_text};
use crate::options::Protocol;
use crate::support::Support;

/// An embedding request: one batch per call. The caller chunks; the server's limit comes back as a
/// `Status` error.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct EmbeddingRequest {
    /// The texts to embed.
    pub inputs: Vec<String>,
    /// Ask for vectors of this length, where the server supports it.
    pub dimensions: Option<u32>,
    /// Ask the server to truncate over-long inputs, where it supports it.
    pub truncate: Option<bool>,
    /// Extra JSON fields for the request body.
    pub extra_body: Option<serde_json::Map<String, serde_json::Value>>,
}

impl EmbeddingRequest {
    /// A request for these inputs.
    #[must_use]
    pub fn new(inputs: Vec<String>) -> Self {
        Self {
            inputs,
            dimensions: None,
            truncate: None,
            extra_body: None,
        }
    }

    /// Sets the vector length.
    #[must_use]
    pub fn dimensions(mut self, d: u32) -> Self {
        self.dimensions = Some(d);
        self
    }

    /// Sets truncation.
    #[must_use]
    pub fn truncate(mut self, t: bool) -> Self {
        self.truncate = Some(t);
        self
    }
}

/// Embedding vectors, one per input, in input order.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct Embeddings {
    /// The vectors.
    pub vectors: Vec<Vec<f32>>,
    /// Token counts, when the server sent them.
    pub usage: Option<Usage>,
}

impl Embeddings {
    /// Embeddings with no usage.
    #[must_use]
    pub fn new(vectors: Vec<Vec<f32>>) -> Self {
        Self {
            vectors,
            usage: None,
        }
    }

    /// Sets the usage.
    #[must_use]
    pub fn with_usage(mut self, u: Usage) -> Self {
        self.usage = Some(u);
        self
    }

    /// The number of vectors.
    #[must_use]
    pub fn len(&self) -> usize {
        self.vectors.len()
    }

    /// Whether there are no vectors.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.vectors.is_empty()
    }

    /// The length of the first vector, or `None` when there are none.
    #[must_use]
    pub fn dimensions(&self) -> Option<usize> {
        self.vectors.first().map(Vec::len)
    }

    /// The vectors as slices. (`impl Iterator` is already `#[must_use]`.)
    pub fn iter(&self) -> impl Iterator<Item = &[f32]> {
        self.vectors.iter().map(Vec::as_slice)
    }
}

/// An embedding model: the object-safe trait that [`EmbeddingClient`] and the [mock](crate::mock)
/// implement. Methods added after 0.1.0 always have a default body (D4).
pub trait EmbeddingModel: Send + Sync {
    /// The model id this client talks to.
    fn model_id(&self) -> &str;

    /// What the server reported about a feature. Never enforced.
    fn supports(&self, feature: &ModelFeature) -> Support;

    /// One batch of inputs. The caller chunks; the server's limit comes back as a `Status` error.
    fn embed(
        &self,
        request: EmbeddingRequest,
    ) -> Pin<Box<dyn Future<Output = Result<Embeddings, ClientError>> + Send + '_>>;

    /// What the client knows about its model. The default has only the model id.
    fn describe(&self) -> ModelInfo {
        ModelInfo::new(self.model_id())
    }
}

/// Helpers over any [`EmbeddingModel`], including `dyn EmbeddingModel`. Blanket-implemented; never
/// implement it.
pub trait EmbeddingModelExt: EmbeddingModel {
    /// Embeds these texts as one batch.
    fn embed_texts(
        &self,
        inputs: Vec<String>,
    ) -> impl Future<Output = Result<Embeddings, ClientError>> + Send;
}

impl<M: EmbeddingModel + ?Sized> EmbeddingModelExt for M {
    fn embed_texts(
        &self,
        inputs: Vec<String>,
    ) -> impl Future<Output = Result<Embeddings, ClientError>> + Send {
        self.embed(EmbeddingRequest::new(inputs))
    }
}

struct EmbeddingInner {
    backend: Arc<dyn Backend>,
    info: ModelInfo,
    card: Option<ModelCard>,
}

/// An embedding client for one model on one endpoint. Cloning is cheap. `Debug` prints the provider,
/// origin (`scheme://host:port`), model id and protocol; never the key.
#[derive(Clone)]
pub struct EmbeddingClient {
    inner: Arc<EmbeddingInner>,
}

impl EmbeddingClient {
    /// Assembles a client from its parts. The factories (2.3a-1) are the only callers.
    #[allow(dead_code)]
    pub(crate) fn from_parts(
        backend: Arc<dyn Backend>,
        info: ModelInfo,
        card: Option<ModelCard>,
    ) -> Self {
        Self {
            inner: Arc::new(EmbeddingInner {
                backend,
                info,
                card,
            }),
        }
    }

    /// One batch of inputs. Shadows the trait method so a `Vec<String>` or a request both work.
    ///
    /// # Errors
    ///
    /// Whatever the call returns.
    pub async fn embed(
        &self,
        request: impl Into<EmbeddingRequest>,
    ) -> Result<Embeddings, ClientError> {
        self.inner.backend.embed(request.into()).await
    }

    /// The provider, when the record named one.
    #[must_use]
    pub fn provider(&self) -> Option<&ProviderId> {
        self.inner.info.provider.as_ref()
    }

    /// The protocol in use.
    #[must_use]
    pub fn protocol(&self) -> Protocol {
        self.inner.info.protocol.unwrap_or(Protocol::Auto)
    }

    /// The model's card, when the client was built from one.
    #[must_use]
    pub fn card(&self) -> Option<&ModelCard> {
        self.inner.card.as_ref()
    }

    /// The same endpoint and transport, for another model. The new client has no card.
    #[must_use]
    pub fn with_model(&self, model_id: &str) -> EmbeddingClient {
        let mut info = self.inner.info.clone();
        info.model_id = model_id.to_owned();
        EmbeddingClient::from_parts(self.inner.backend.with_model(model_id), info, None)
    }
}

impl EmbeddingModel for EmbeddingClient {
    fn model_id(&self) -> &str {
        &self.inner.info.model_id
    }

    fn supports(&self, feature: &ModelFeature) -> Support {
        self.inner
            .card
            .as_ref()
            .map_or(Support::Unknown, |card| Support::of_card(card, feature))
    }

    fn embed(
        &self,
        request: EmbeddingRequest,
    ) -> Pin<Box<dyn Future<Output = Result<Embeddings, ClientError>> + Send + '_>> {
        Box::pin(EmbeddingClient::embed(self, request))
    }

    fn describe(&self) -> ModelInfo {
        self.inner.info.clone()
    }
}

macro_rules! forward_embedding_model {
    ($($ty:ty),+) => {$(
        impl<M: EmbeddingModel + ?Sized> EmbeddingModel for $ty {
            fn model_id(&self) -> &str {
                (**self).model_id()
            }

            fn supports(&self, feature: &ModelFeature) -> Support {
                (**self).supports(feature)
            }

            fn embed(
                &self,
                request: EmbeddingRequest,
            ) -> Pin<Box<dyn Future<Output = Result<Embeddings, ClientError>> + Send + '_>> {
                (**self).embed(request)
            }

            fn describe(&self) -> ModelInfo {
                (**self).describe()
            }
        }
    )+};
}

forward_embedding_model!(Arc<M>, Box<M>, &M);

impl fmt::Debug for EmbeddingClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EmbeddingClient")
            .field("provider", &self.inner.info.provider)
            .field("origin", &self.inner.info.origin.as_ref().map(origin_text))
            .field("model", &self.inner.info.model_id)
            .field("protocol", &self.inner.info.protocol)
            .finish()
    }
}

impl From<Vec<String>> for EmbeddingRequest {
    fn from(inputs: Vec<String>) -> Self {
        Self::new(inputs)
    }
}

impl From<&str> for EmbeddingRequest {
    fn from(input: &str) -> Self {
        Self::new(vec![input.to_owned()])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_defaults_and_setters() {
        let r = EmbeddingRequest::new(vec!["a".into()]);
        assert_eq!(
            (r.dimensions, r.truncate, r.extra_body.is_none()),
            (None, None, true)
        );
        let r = r.dimensions(256).truncate(true);
        assert_eq!((r.dimensions, r.truncate), (Some(256), Some(true)));
        assert_eq!(r.inputs, vec!["a".to_owned()]);
    }

    #[test]
    fn embeddings_accessors() {
        let e = Embeddings::new(vec![vec![1.0, 2.0], vec![3.0, 4.0]]);
        assert_eq!((e.len(), e.is_empty(), e.dimensions()), (2, false, Some(2)));
        assert_eq!(
            e.iter().collect::<Vec<_>>(),
            vec![&[1.0, 2.0][..], &[3.0, 4.0][..]]
        );
        assert!(e.usage.is_none());
        let e = e.with_usage(Usage::new(Some(5), None));
        assert_eq!(e.usage.unwrap().input_tokens, Some(5));
        let none = Embeddings::new(vec![]);
        assert_eq!(
            (none.len(), none.is_empty(), none.dimensions()),
            (0, true, None)
        );
    }

    struct FakeBackend(String);

    impl Backend for FakeBackend {
        fn chat(
            &self,
            _: crate::chat::ChatRequest,
        ) -> crate::backend::BoxFuture<'_, Result<crate::chat::ChatResponse, ClientError>> {
            Box::pin(async {
                Err(ClientError::backend(
                    "o",
                    "unused",
                    crate::error::Scrubber::none(),
                ))
            })
        }

        fn stream(&self, _: crate::chat::ChatRequest) -> crate::chat::ChatStream {
            crate::chat::ChatStream::from_events([])
        }

        fn embed(
            &self,
            request: EmbeddingRequest,
        ) -> crate::backend::BoxFuture<'_, Result<Embeddings, ClientError>> {
            let vectors = request
                .inputs
                .iter()
                .map(|s| vec![s.len() as f32, self.0.len() as f32])
                .collect();
            Box::pin(async move { Ok(Embeddings::new(vectors)) })
        }

        fn with_model(&self, model_id: &str) -> Arc<dyn Backend> {
            Arc::new(FakeBackend(model_id.to_owned()))
        }
    }

    fn client() -> EmbeddingClient {
        let mut info = ModelInfo::new("nomic");
        info.origin = Some(url::Url::parse("http://u:p@127.0.0.1:11434/x?k=1").unwrap());
        info.protocol = Some(Protocol::OllamaNative);
        EmbeddingClient::from_parts(Arc::new(FakeBackend("nomic".into())), info, None)
    }

    #[tokio::test]
    async fn the_client_embeds_strings_vectors_and_requests() {
        let c = client();
        assert_eq!(c.embed("abc").await.unwrap().vectors, vec![vec![3.0, 5.0]]);
        assert_eq!(
            c.embed(vec!["a".to_owned(), "bb".to_owned()])
                .await
                .unwrap()
                .len(),
            2
        );
        assert_eq!(
            c.embed(EmbeddingRequest::new(vec![])).await.unwrap().len(),
            0
        );
        let model: &dyn EmbeddingModel = &c;
        assert_eq!(model.model_id(), "nomic");
        assert_eq!(model.embed_texts(vec!["z".into()]).await.unwrap().len(), 1);
    }

    #[test]
    fn accessors_with_model_support_and_debug() {
        let c = client();
        assert_eq!(c.protocol(), Protocol::OllamaNative);
        assert!(c.provider().is_none() && c.card().is_none());
        assert_eq!(c.describe().model_id, "nomic");
        assert_eq!(c.supports(&ModelFeature::Embedding), Support::Unknown);
        let shown = format!("{c:?}");
        for secret in ["u:p", "/x", "k=1"] {
            assert!(!shown.contains(secret), "{secret} in {shown}");
        }
        assert!(shown.contains("http://127.0.0.1:11434"), "{shown}");
        assert_eq!(c.with_model("other").model_id(), "other");

        let mut card = ModelCard::new("nomic");
        card.enriched = true;
        card.features = [ModelFeature::Embedding].into_iter().collect();
        let with_card = EmbeddingClient::from_parts(
            Arc::new(FakeBackend("n".into())),
            ModelInfo::new("nomic"),
            Some(card),
        );
        assert_eq!(
            with_card.supports(&ModelFeature::Embedding),
            Support::Reported
        );
        assert_eq!(
            with_card.supports(&ModelFeature::Chat),
            Support::NotReported
        );
        assert_eq!(with_card.protocol(), Protocol::Auto);
    }
}
