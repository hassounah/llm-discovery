//! `StagedContext` (TRD 4.11, D35-D42). Declared in step 2.1; the stages are step 3.3a and the wiring is step
//! 3.3b. Until then it behaves like the pass-through manager.

use super::passthrough::PassThrough;
use super::{ContextConfig, ContextManager, ContextOverflowStop, FitInput, FitReport, View};
use crate::error::ConfigError;
use crate::ids::BoxFuture;

/// The built-in context manager: elide, summarize, drop turns, truncate the input, fail closed (D39).
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::{ContextConfig, StagedContext};
///
/// let _manager = StagedContext::new(ContextConfig::default());
/// ```
#[derive(Debug, Clone)]
pub struct StagedContext {
    config: ContextConfig,
    fallback: PassThrough,
}

impl StagedContext {
    /// A manager with `config`.
    #[must_use]
    pub fn new(config: ContextConfig) -> Self {
        Self {
            config,
            fallback: PassThrough::new(),
        }
    }

    /// A manager with `config`, after `ContextConfig::validate`.
    ///
    /// # Errors
    ///
    /// A `ConfigError` for a value that would make every fit wrong.
    pub fn try_new(config: ContextConfig) -> Result<Self, ConfigError> {
        config.validate()?;
        Ok(Self::new(config))
    }

    /// The options.
    #[must_use]
    pub fn config(&self) -> &ContextConfig {
        &self.config
    }
}

impl Default for StagedContext {
    fn default() -> Self {
        Self::new(ContextConfig::default())
    }
}

impl ContextManager for StagedContext {
    fn fit<'a>(
        &'a self,
        view: View,
        input: FitInput<'a>,
    ) -> BoxFuture<'a, Result<(View, Option<FitReport>), ContextOverflowStop>> {
        self.fallback.fit(view, input)
    }

    fn fit_config(&self) -> Option<&ContextConfig> {
        Some(&self.config)
    }
}

#[cfg(test)]
mod tests {
    use llm_discovery_client::{ChatRequest, Message};

    use super::*;
    use crate::config::Notices;
    use crate::context::{Origin, ViewItem};
    use crate::testing::mock_slot;

    #[tokio::test]
    async fn until_3_3b_it_passes_the_view_through() {
        let manager = StagedContext::default();
        assert_eq!(manager.config().assumed_window, 4096);
        let slot = mock_slot();
        let request = ChatRequest::new(Vec::new());
        let notices = Notices::default();
        let view = View::new(vec![ViewItem::new(Message::human("x"), Origin::Transient)]);
        let (out, report) = manager
            .fit(view.clone(), FitInput::new(&slot, &request, &[], &notices))
            .await
            .unwrap();
        assert_eq!(out, view);
        assert!(report.is_some());
    }
}
