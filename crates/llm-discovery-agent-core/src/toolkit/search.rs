//! The catalogue search seam (TRD 3.3, 3.11) and its built-in word matcher.
//!
//! Step 0 freezes the signatures. B6 writes the matcher; until then it finds nothing.

use std::sync::Arc;

use super::catalogue::{CatalogueHit, CatalogueItem, SearchError};
use crate::agent::TurnContext;
use crate::ids::BoxFuture;

/// Searches the catalogue for `find_tools` (D184). Return indices into `items`; the library keeps only valid,
/// distinct ones, in order, at most `limit`. Relevance, not authorization: `items` holds only what may be shown.
pub trait CatalogueSearch<C = ()>: Send + Sync {
    /// The hits for `query`, best first.
    fn search<'a>(
        &'a self,
        query: &'a str,
        items: &'a [CatalogueItem],
        limit: usize,
        cx: &'a TurnContext<C>,
    ) -> BoxFuture<'a, Result<Vec<CatalogueHit>, SearchError>>;
}

impl<C, T: CatalogueSearch<C> + ?Sized> CatalogueSearch<C> for Arc<T> {
    fn search<'a>(
        &'a self,
        query: &'a str,
        items: &'a [CatalogueItem],
        limit: usize,
        cx: &'a TurnContext<C>,
    ) -> BoxFuture<'a, Result<Vec<CatalogueHit>, SearchError>> {
        (**self).search(query, items, limit, cx)
    }
}

/// The built-in word matcher (TRD 3.11). Deterministic, with no dependency.
#[derive(Debug, Clone, Copy, Default)]
pub struct WordMatch;

impl<C> CatalogueSearch<C> for WordMatch {
    fn search<'a>(
        &'a self,
        query: &'a str,
        items: &'a [CatalogueItem],
        limit: usize,
        cx: &'a TurnContext<C>,
    ) -> BoxFuture<'a, Result<Vec<CatalogueHit>, SearchError>> {
        // STUB(0008): B6 writes the matcher. Fail closed: no hits.
        let _ = (query, items, limit, cx);
        Box::pin(async { Ok(Vec::new()) })
    }
}
