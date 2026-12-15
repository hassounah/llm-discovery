//! The pool's two extension traits (TRD 4.10).

use std::sync::Arc;

use llm_discovery::DiscoveredModel;
use llm_discovery_client::{ApiKey, ModelInfo};

use super::{ModelRequirements, ModelSlot};
use crate::ids::BoxFuture;

/// Ranks the slots for a turn.
///
/// The slice it gets is already filtered: quarantined slots, slots outside the turn's tier and slots that do
/// not meet the requirements are not in it, and the indices it returns are positions **in that slice**.
/// A slot it leaves out is never used for the turn, not even as a fallback. A panic, and an empty answer for
/// a non-empty slice, make the pool use its built-in ranking instead.
pub trait ModelSelector: Send + Sync {
    /// Indices of acceptable slots, best first. Quarantined slots are never passed in (D83).
    fn rank(&self, slots: &[ModelSlot], need: &ModelRequirements) -> Vec<usize>;
}

impl<T: ModelSelector + ?Sized> ModelSelector for Arc<T> {
    fn rank(&self, slots: &[ModelSlot], need: &ModelRequirements) -> Vec<usize> {
        (**self).rank(slots, need)
    }
}

/// The shipped selector for declared order (D31): it keeps the order in which the slots were added and skips
/// the ranking keys (reported features, loaded, served context). Install it with
/// [`ModelPoolBuilder::in_order`](super::ModelPoolBuilder::in_order).
///
/// The filter still applies before it, and so does the cool-down demotion (D108).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct InOrder;

impl ModelSelector for InOrder {
    fn rank(&self, slots: &[ModelSlot], _need: &ModelRequirements) -> Vec<usize> {
        (0..slots.len()).collect()
    }
}

/// The app's answer to "every model failed": fresh records it vouches for (D6). Called at most once per turn,
/// under `RefreshPolicy`'s timeout and the turn's deadline and cancel token (D83).
///
/// A panic, a timeout and a cancel all give no records. A key is opaque to the pool, so it cannot check that a
/// key belongs to the record it comes with: match the key against [`ModelPool::send_origin`](crate::ModelPool::send_origin) exactly (scheme,
/// host and port), never against the record's `base_url`, which a hostile record can point at a trusted host
/// while its `openai_base_url` sends elsewhere. Bind each key to the origin it belongs to: the pool
/// attaches a key only to a record it accepts, and a key sent to an `http` origin travels in clear text.
/// Records at an origin no trusted slot uses follow `RefreshPolicy.scope`; `ModelPool::promote` trusts a
/// quarantined origin, and it trusts every quarantined slot at that origin, including any added since the
/// warning.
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
