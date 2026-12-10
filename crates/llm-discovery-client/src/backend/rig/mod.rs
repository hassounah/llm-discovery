//! The rig-backed implementation. Everything here is private: rig and its types never appear in the
//! crate's public API (D36).
//!
//! `chat` builds one chat model on the crate's own transport (F3): a static dialect, the base URL from the
//! target, no catalog facts (D20) and rig's own idle timer off (D23), because the transport times replies.

mod convert;
mod dialects;
mod embed;
mod http;
mod ollama;
mod openai;
mod stream;
#[cfg(test)]
mod tests;

use rig_core::driver::DynModel;
use rig_core::operation::Completion;

use crate::dispatch::Target;
use crate::options::Protocol;
use crate::transport::Transport;

/// The chat model for `target`, sending through `transport`.
pub(crate) fn chat(target: &Target, transport: Transport) -> DynModel<Completion> {
    match target.protocol {
        Protocol::OllamaNative => ollama::chat(target, transport),
        _ => openai::chat(target, transport),
    }
}
