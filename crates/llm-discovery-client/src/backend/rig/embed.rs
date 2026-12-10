//! The embedding call. The embedding wires arrive in step 2.3b; until then this is a stub.

use crate::embed::{EmbeddingRequest, Embeddings};
use crate::error::ClientError;

/// Embeds `request`. Step 2.3b replaces the body.
#[allow(clippy::unused_async)]
pub(super) async fn embed(_request: EmbeddingRequest) -> Result<Embeddings, ClientError> {
    unimplemented!("the embedding wires arrive in step 2.3b")
}
