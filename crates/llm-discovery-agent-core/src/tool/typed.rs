//! Typed tools (TRD 4.8, `schemars` feature). The adapters and `ToolSet::typed` are step 2.3.

use std::future::Future;

use llm_discovery_client::schemars::JsonSchema;
use serde::Serialize;
use serde::de::DeserializeOwned;

use super::{ToolContext, ToolError, ToolTraits};

/// A tool whose arguments are a typed struct with a derived schema.
pub trait TypedTool<C = ()>: Send + Sync + 'static {
    /// The arguments.
    type Args: DeserializeOwned + JsonSchema + Send;
    /// The output; a `String` becomes `ToolOutput::Text`.
    type Output: Serialize;
    /// The tool's name.
    const NAME: &'static str;

    /// The description the model sees.
    fn description(&self) -> String;

    /// What the loop may assume about the tool.
    fn traits(&self) -> ToolTraits {
        ToolTraits::default()
    }

    /// Runs one call.
    fn call(
        &self,
        args: Self::Args,
        cx: ToolContext<C>,
    ) -> impl Future<Output = Result<Self::Output, ToolError>> + Send;
}

/// Adapts a [`TypedTool`] to `Tool` (no blanket impl: coherence).
#[derive(Debug, Clone)]
pub struct Typed<T>(pub T);
