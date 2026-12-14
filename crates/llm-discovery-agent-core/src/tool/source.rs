//! Dynamic tool sources (TRD 4.8, D80).

use std::sync::Arc;

use llm_discovery_client::ToolSpec;

use super::{Tool, ToolTraits};
use crate::ids::BoxFuture;

/// How much the app trusts a [`ToolSource`] (D80). The default is `Untrusted`.
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::{SourceTrust, ToolTraits};
///
/// assert_eq!(SourceTrust::default(), SourceTrust::Untrusted);
/// let _trusted = SourceTrust::over(ToolTraits::new().with_read_only(true));
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Default)]
pub enum SourceTrust {
    /// Tool hints are ignored: every tool is treated as untrusted output with approval required.
    #[default]
    Untrusted,
    /// Tool hints are honoured.
    Trusted,
    /// The source's traits are replaced by these for every tool.
    #[non_exhaustive]
    Override {
        /// The traits.
        traits: ToolTraits,
    },
}

impl SourceTrust {
    /// An override of every tool's traits.
    #[must_use]
    pub fn over(traits: ToolTraits) -> Self {
        Self::Override { traits }
    }
}

/// A dynamic set of tools: an MCP server in a follow-up crate, a plugin host. Dispatch uses the specs as
/// listed and calls `get` only for listed names (D80).
pub trait ToolSource<C = ()>: Send + Sync {
    /// The tools now. Called once per turn; at most 128 are used.
    fn list(&self) -> BoxFuture<'_, Vec<ToolSpec>>;

    /// The tool for a listed name, resolved against the last list snapshot.
    fn get(&self, name: &str) -> Option<Arc<dyn Tool<C>>>;
}

impl<C, T: ToolSource<C> + ?Sized> ToolSource<C> for Arc<T> {
    fn list(&self) -> BoxFuture<'_, Vec<ToolSpec>> {
        (**self).list()
    }

    fn get(&self, name: &str) -> Option<Arc<dyn Tool<C>>> {
        (**self).get(name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Empty;

    impl ToolSource for Empty {
        fn list(&self) -> BoxFuture<'_, Vec<ToolSpec>> {
            Box::pin(std::future::ready(Vec::new()))
        }

        fn get(&self, _name: &str) -> Option<Arc<dyn Tool<()>>> {
            None
        }
    }

    #[tokio::test]
    async fn an_arc_source_forwards() {
        let shared: Arc<dyn ToolSource<()>> = Arc::new(Empty);
        assert!(shared.list().await.is_empty());
        assert!(shared.get("x").is_none());
        assert_eq!(SourceTrust::default(), SourceTrust::Untrusted);
        assert!(matches!(
            SourceTrust::over(ToolTraits::new()),
            SourceTrust::Override { .. }
        ));
    }
}
