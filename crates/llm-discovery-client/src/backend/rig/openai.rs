//! The OpenAI-compatible chat wire (`/v1/chat/completions`).

use rig_core::driver::DynModel;
use rig_core::operation::Completion;
use rig_core::providers::openai::OpenAIConfig;
use rig_core::wire::Secret;

use super::dialects::for_provider;
use crate::dispatch::Target;
use crate::transport::Transport;

/// A Chat Completions model on the generic dialect. The key is never given to rig: the transport adds the
/// `Authorization` header (D24), so the config key stays empty.
pub(super) fn chat(target: &Target, transport: Transport) -> DynModel<Completion> {
    OpenAIConfig::with_key(for_provider(target.provider.as_ref()), Secret::default())
        .with_base_url(target.base.as_str())
        .connect(transport)
        .chat(target.model.as_str())
        .with_idle_timeout(None)
        .erase()
}
