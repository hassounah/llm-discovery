//! Embedding requests and results (TRD 4.4, D53). The traits and `EmbeddingClient` arrive in 2.1c.

use crate::chat::Usage;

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
}
