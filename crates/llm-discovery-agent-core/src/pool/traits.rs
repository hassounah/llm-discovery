//! The pool's two extension traits (TRD 4.10).

use std::sync::Arc;

use llm_discovery::DiscoveredModel;
use llm_discovery_client::{ApiKey, ModelInfo};

use super::{ModelRequirements, ModelSlot};
use crate::ids::BoxFuture;

/// Ranks the slots for a turn.
pub trait ModelSelector: Send + Sync {
    /// Indices of acceptable slots, best first. Quarantined slots are never passed in (D83).
    fn rank(&self, slots: &[ModelSlot], need: &ModelRequirements) -> Vec<usize>;
}

impl<T: ModelSelector + ?Sized> ModelSelector for Arc<T> {
    fn rank(&self, slots: &[ModelSlot], need: &ModelRequirements) -> Vec<usize> {
        (**self).rank(slots, need)
    }
}

/// The app's answer to "every model failed": fresh records it vouches for (D6). Called at most once per turn,
/// under `RefreshPolicy`'s timeout and the turn's deadline and cancel token (D83).
pub trait RecordSource: Send + Sync {
    /// Fresh records, each with the key for its origin.
    fn refresh<'a>(
        &'a self,
        exhausted: &'a [ModelInfo],
    ) -> BoxFuture<'a, Vec<(DiscoveredModel, Option<ApiKey>)>>;
}

impl<T: RecordSource + ?Sized> RecordSource for Arc<T> {
    fn refresh<'a>(
        &'a self,
        exhausted: &'a [ModelInfo],
    ) -> BoxFuture<'a, Vec<(DiscoveredModel, Option<ApiKey>)>> {
        (**self).refresh(exhausted)
    }
}
