//! Hooks (TRD 4.9).

use std::sync::Arc;

use llm_discovery_client::ChatRequest;

use crate::agent::TurnContext;
use crate::ids::BoxFuture;
use crate::tool::ToolExchange;

/// What a hook tells the loop.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HookAction {
    /// Carry on.
    Continue,
    /// End the turn with `StopReason::HookStop`.
    #[non_exhaustive]
    Stop {
        /// A code the app can match.
        code: String,
        /// A message for logs and the reply.
        message: String,
    },
}

impl HookAction {
    /// A stop.
    #[must_use]
    pub fn stop(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self::Stop {
            code: code.into(),
            message: message.into(),
        }
    }
}

/// Where a checkpoint is called from.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Checkpoint {
    /// Before a step.
    BeforeStep,
    /// Before a tool call.
    BeforeTool,
    /// Every `checkpoint_interval` while a reply streams.
    DuringStream,
}

/// Optional interception. Every method defaults to `Continue`.
pub trait Hook<C = ()>: Send + Sync {
    /// Called before each step, before each tool call and every `checkpoint_interval` while streaming. A
    /// mid-turn authorization re-check is a hook that returns `Stop`.
    fn checkpoint<'a>(
        &'a self,
        at: Checkpoint,
        cx: &'a TurnContext<C>,
    ) -> BoxFuture<'a, HookAction> {
        let _ = (at, cx);
        Box::pin(std::future::ready(HookAction::Continue))
    }

    /// The request is counted again after this hook (D89); tools added here are not offered.
    fn before_model<'a>(
        &'a self,
        request: &'a mut ChatRequest,
        cx: &'a TurnContext<C>,
    ) -> BoxFuture<'a, HookAction> {
        let _ = (request, cx);
        Box::pin(std::future::ready(HookAction::Continue))
    }

    /// Runs before `ToolFinished` and before persistence, so an app can scrub here (a documented guarantee).
    fn after_tool<'a>(
        &'a self,
        exchange: &'a mut ToolExchange,
        cx: &'a TurnContext<C>,
    ) -> BoxFuture<'a, HookAction> {
        let _ = (exchange, cx);
        Box::pin(std::future::ready(HookAction::Continue))
    }
}

impl<C, T: Hook<C> + ?Sized> Hook<C> for Arc<T> {
    fn checkpoint<'a>(
        &'a self,
        at: Checkpoint,
        cx: &'a TurnContext<C>,
    ) -> BoxFuture<'a, HookAction> {
        (**self).checkpoint(at, cx)
    }

    fn before_model<'a>(
        &'a self,
        request: &'a mut ChatRequest,
        cx: &'a TurnContext<C>,
    ) -> BoxFuture<'a, HookAction> {
        (**self).before_model(request, cx)
    }

    fn after_tool<'a>(
        &'a self,
        exchange: &'a mut ToolExchange,
        cx: &'a TurnContext<C>,
    ) -> BoxFuture<'a, HookAction> {
        (**self).after_tool(exchange, cx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::turn_context;

    struct Plain;
    impl Hook for Plain {}

    #[tokio::test]
    async fn every_default_method_continues() {
        let cx = turn_context(());
        let hook = Plain;
        assert_eq!(
            hook.checkpoint(Checkpoint::BeforeStep, &cx).await,
            HookAction::Continue
        );
        let mut request = ChatRequest::new(Vec::new());
        assert_eq!(
            hook.before_model(&mut request, &cx).await,
            HookAction::Continue
        );
        let mut exchange = crate::testing::exchange("t");
        assert_eq!(
            hook.after_tool(&mut exchange, &cx).await,
            HookAction::Continue
        );
        let shared: Arc<dyn Hook<()>> = Arc::new(Plain);
        assert_eq!(
            shared.checkpoint(Checkpoint::DuringStream, &cx).await,
            HookAction::Continue
        );
        assert_eq!(
            shared.before_model(&mut request, &cx).await,
            HookAction::Continue
        );
        assert_eq!(
            shared.after_tool(&mut exchange, &cx).await,
            HookAction::Continue
        );
    }

    #[test]
    fn stop_carries_a_code_and_a_message() {
        assert_eq!(
            HookAction::stop("revoked", "access removed"),
            HookAction::Stop {
                code: "revoked".to_owned(),
                message: "access removed".to_owned()
            }
        );
        assert_ne!(Checkpoint::BeforeTool, Checkpoint::BeforeStep);
    }
}
