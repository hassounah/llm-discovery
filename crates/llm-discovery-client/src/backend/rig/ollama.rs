//! The Ollama-native chat wire (`/api/chat`).

use rig_core::driver::DynModel;
use rig_core::operation::Completion;
use rig_core::providers::ollama::OllamaConfig;

use crate::dispatch::Target;
use crate::transport::Transport;

/// The native chat model: it takes `think` and `num_ctx`, which the `/v1` wire cannot send (F7).
pub(super) fn chat(target: &Target, transport: Transport) -> DynModel<Completion> {
    OllamaConfig::new()
        .with_base_url(target.base.as_str())
        .connect(transport)
        .native_completion(target.model.as_str())
        .with_idle_timeout(None)
        .erase()
}
