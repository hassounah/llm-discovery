//! The streamed chat call. The stream mapper arrives in step 2.3b; until then this is a stub.

use rig_core::driver::DynModel;
use rig_core::operation::Completion;

use super::convert::ErrorContext;
use crate::chat::{ChatRequest, ChatStream};
use crate::options::Protocol;

/// Streams `request` through `model`. Step 2.3b replaces the body, and carries the M2 items with it: cap
/// what the adapter accumulates into the final response, abort any spawned task when the stream is dropped,
/// and test that dropping a `ChatStream` closes the connection.
pub(super) fn stream(
    _model: &DynModel<Completion>,
    _request: ChatRequest,
    _protocol: Protocol,
    _ctx: ErrorContext<'_>,
) -> ChatStream {
    unimplemented!("the stream mapper arrives in step 2.3b")
}
