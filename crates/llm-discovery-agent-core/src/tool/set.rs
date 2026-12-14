//! `ToolSet` (TRD 4.8). Step 2.1 holds the tools and sources; the build-time checks of 2.2b and the typed
//! adapters of 2.3 come later.

use std::future::Future;
use std::sync::Arc;

use llm_discovery_client::{ToolOutput, ToolSpec};
use serde::de::DeserializeOwned;

use super::{FnTool, SourceTrust, Tool, ToolContext, ToolError, ToolSource, ToolTraits};

/// A named source and how much it is trusted.
#[allow(dead_code)] // `source` and `trust` are read by the dispatcher in step 2.3
pub(crate) struct SourceEntry<C> {
    pub(crate) prefix: String,
    pub(crate) source: Arc<dyn ToolSource<C>>,
    pub(crate) trust: SourceTrust,
}

/// Name to tool, plus namespaced sources. Duplicate or invalid names are a build error.
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::{ToolOutput, ToolSet, ToolSpec};
///
/// let set = ToolSet::<()>::new().function(
///     ToolSpec::new("echo", "echoes", serde_json::json!({"type": "object"})),
///     |text: String, _cx| async move { Ok(ToolOutput::text(text)) },
/// );
/// assert_eq!(set.len(), 1);
/// ```
pub struct ToolSet<C = ()> {
    pub(crate) tools: Vec<Arc<dyn Tool<C>>>,
    pub(crate) sources: Vec<SourceEntry<C>>,
}

impl<C> Default for ToolSet<C> {
    fn default() -> Self {
        Self {
            tools: Vec::new(),
            sources: Vec::new(),
        }
    }
}

impl<C: Send + Sync + 'static> ToolSet<C> {
    /// An empty set.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a tool.
    #[must_use]
    pub fn with(mut self, t: impl Tool<C> + 'static) -> Self {
        self.tools.push(Arc::new(t));
        self
    }

    /// Adds a source. Names become `prefix__tool`. The prefix is required (D80).
    #[must_use]
    pub fn with_source(
        mut self,
        prefix: &str,
        s: impl ToolSource<C> + 'static,
        trust: SourceTrust,
    ) -> Self {
        self.sources.push(SourceEntry {
            prefix: prefix.to_owned(),
            source: Arc::new(s),
            trust,
        });
        self
    }

    /// Adds an async closure tool.
    #[must_use]
    pub fn function<A, F, Fut>(self, spec: ToolSpec, f: F) -> Self
    where
        A: DeserializeOwned + Send + 'static,
        F: Fn(A, ToolContext<C>) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<ToolOutput, ToolError>> + Send + 'static,
    {
        self.with(FnTool::new(spec, f))
    }

    /// Adds an async closure tool with traits.
    #[must_use]
    pub fn function_with<A, F, Fut>(self, spec: ToolSpec, traits: ToolTraits, f: F) -> Self
    where
        A: DeserializeOwned + Send + 'static,
        F: Fn(A, ToolContext<C>) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<ToolOutput, ToolError>> + Send + 'static,
    {
        self.with(FnTool::new(spec, f).with_traits(traits))
    }

    /// Adds a sync closure tool, run on `spawn_blocking`.
    #[must_use]
    pub fn blocking_function<A, F>(self, spec: ToolSpec, traits: ToolTraits, f: F) -> Self
    where
        A: DeserializeOwned + Send + 'static,
        F: Fn(A, &C) -> Result<ToolOutput, ToolError> + Send + Sync + 'static,
    {
        self.with(FnTool::blocking(spec, f).with_traits(traits))
    }
}

impl<C> ToolSet<C> {
    /// The number of tools, sources not counted.
    #[must_use]
    pub fn len(&self) -> usize {
        self.tools.len()
    }

    /// Whether there are no tools and no sources.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tools.is_empty() && self.sources.is_empty()
    }
}

impl<C> std::fmt::Debug for ToolSet<C> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ToolSet")
            .field("tools", &self.tools.len())
            .field("sources", &self.sources.len())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ids::BoxFuture;

    struct NoTools;

    impl ToolSource for NoTools {
        fn list(&self) -> BoxFuture<'_, Vec<ToolSpec>> {
            Box::pin(std::future::ready(Vec::new()))
        }

        fn get(&self, _name: &str) -> Option<Arc<dyn Tool<()>>> {
            None
        }
    }

    fn spec(name: &str) -> ToolSpec {
        ToolSpec::new(name, "d", serde_json::json!({"type": "object"}))
    }

    #[test]
    fn the_builders_collect_tools_and_sources() {
        let set = ToolSet::<()>::new()
            .function(spec("a"), |_: serde_json::Value, _cx| async {
                Ok(ToolOutput::text("a"))
            })
            .function_with(
                spec("b"),
                ToolTraits::new().with_read_only(true),
                |_: serde_json::Value, _cx| async { Ok(ToolOutput::text("b")) },
            )
            .blocking_function(
                spec("c"),
                ToolTraits::default(),
                |_: serde_json::Value, _app| Ok(ToolOutput::text("c")),
            )
            .with_source("mcp", NoTools, SourceTrust::Trusted);
        assert_eq!(set.len(), 3);
        assert!(!set.is_empty());
        assert_eq!(set.sources.len(), 1);
        assert_eq!(set.sources[0].prefix, "mcp");
        assert!(ToolSet::<()>::new().is_empty());
        assert!(format!("{set:?}").contains("ToolSet"));
    }
}
