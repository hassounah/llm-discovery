//! Static dialects (D21). A dialect cannot carry a runtime URL or provider id (F4), so there is one const
//! per built-in provider and this shared generic one; the base URL goes through `with_base_url`.

use rig_core::providers::openai::wire::Dialect;

/// Every provider without its own quirks, and custom ids. Chat Completions at `<base>/chat/completions`.
pub(super) const GENERIC: Dialect = Dialect::gateway(
    "llm-discovery/generic",
    "http://localhost/v1",
    "LLM_DISCOVERY_UNUSED",
);
