//! Closure tools (TRD 4.8, D98).

use std::future::Future;
use std::sync::Arc;

use llm_discovery::CancelToken;
use llm_discovery_client::{ToolCall, ToolOutput, ToolSpec};
use serde::de::DeserializeOwned;

use super::traits::decode_arguments;
use super::{Tool, ToolContext, ToolError, ToolTraits};
use crate::ids::BoxFuture;

/// What a tool that panicked or was cut short reports (D90).
pub(crate) const TOOL_FAILED: &str = "the tool failed unexpectedly";

type Handler<C> = dyn Fn(ToolCall, ToolContext<C>) -> BoxFuture<'static, Result<ToolOutput, ToolError>>
    + Send
    + Sync;

/// Cancels its token when dropped: the call's future ended or was dropped, so work still polling the token stops.
struct CancelOnDrop(CancelToken);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

/// A tool made from a closure. `blocking` runs a sync closure on `spawn_blocking` (D98).
pub struct FnTool<C = ()> {
    spec: ToolSpec,
    traits: ToolTraits,
    handler: Box<Handler<C>>,
}

impl<C: Send + Sync + 'static> FnTool<C> {
    /// A tool from an async closure over the decoded arguments.
    pub fn new<A, F, Fut>(spec: ToolSpec, f: F) -> Self
    where
        A: DeserializeOwned + Send + 'static,
        F: Fn(A, ToolContext<C>) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<ToolOutput, ToolError>> + Send + 'static,
    {
        let handler = move |call: ToolCall,
                            cx: ToolContext<C>|
              -> BoxFuture<'static, Result<ToolOutput, ToolError>> {
            match decode_arguments::<A>(&call) {
                Ok(args) => Box::pin(f(args, cx)),
                Err(error) => Box::pin(std::future::ready(Err(error))),
            }
        };
        Self {
            spec,
            traits: ToolTraits::default(),
            handler: Box::new(handler),
        }
    }

    /// A tool from a sync closure, run on `spawn_blocking`. A panic is a `Failed` result.
    ///
    /// The closure takes `&C`, the app's context, where `new` takes a whole `ToolContext<C>`: a blocking thread
    /// cannot be stopped, so it gets no cancel token, progress sink or approver, only the app data.
    ///
    /// A call whose future is dropped (a timeout, a cancel after the grace period) leaves the closure running
    /// to completion: it cannot be stopped. It keeps its side effects and holds a thread of the blocking pool
    /// (512 by default) until it returns, while the model is told the call timed out or was cancelled. Make the
    /// closure idempotent, and use [`blocking_cancellable`](Self::blocking_cancellable) (a token to poll) or
    /// `ToolSet::function` and `cx.cancel()` for work that must stop.
    pub fn blocking<A, F>(spec: ToolSpec, f: F) -> Self
    where
        A: DeserializeOwned + Send + 'static,
        F: Fn(A, &C) -> Result<ToolOutput, ToolError> + Send + Sync + 'static,
    {
        let f = Arc::new(f);
        let handler = move |call: ToolCall,
                            cx: ToolContext<C>|
              -> BoxFuture<'static, Result<ToolOutput, ToolError>> {
            let f = Arc::clone(&f);
            Box::pin(async move {
                let args = decode_arguments::<A>(&call)?;
                tokio::task::spawn_blocking(move || {
                    crate::worker::off_the_workers(|| f(args, cx.app()))
                })
                .await
                .unwrap_or_else(|_| Err(ToolError::failed(TOOL_FAILED)))
            })
        };
        Self {
            spec,
            traits: ToolTraits::default(),
            handler: Box::new(handler),
        }
    }

    /// A tool from a sync closure that also gets the call's cancel token, run on `spawn_blocking` (G7, D192).
    /// The closure is expected to poll the token and return early; it cannot be stopped otherwise.
    ///
    /// The token is a child of the call's own: it is cancelled when the turn stops or the call times out, and also
    /// when the call's future is dropped, so a closure that polls it ends within one look and gives its blocking
    /// thread back. A panic in the closure is a `Failed` result, as in [`blocking`](Self::blocking).
    pub fn blocking_cancellable<A, F>(spec: ToolSpec, f: F) -> Self
    where
        A: DeserializeOwned + Send + 'static,
        F: Fn(A, &C, &CancelToken) -> Result<ToolOutput, ToolError> + Send + Sync + 'static,
    {
        let f = Arc::new(f);
        let handler = move |call: ToolCall,
                            cx: ToolContext<C>|
              -> BoxFuture<'static, Result<ToolOutput, ToolError>> {
            let f = Arc::clone(&f);
            Box::pin(async move {
                let args = decode_arguments::<A>(&call)?;
                let token = cx.cancel().child();
                let _stop_on_drop = CancelOnDrop(token.clone());
                tokio::task::spawn_blocking(move || {
                    crate::worker::off_the_workers(|| f(args, cx.app(), &token))
                })
                .await
                .unwrap_or_else(|_| Err(ToolError::failed(TOOL_FAILED)))
            })
        };
        Self {
            spec,
            traits: ToolTraits::default(),
            handler: Box::new(handler),
        }
    }

    /// Sets the traits.
    #[must_use]
    pub fn with_traits(mut self, t: ToolTraits) -> Self {
        self.traits = t;
        self
    }
}

impl<C: Send + Sync + 'static> Tool<C> for FnTool<C> {
    fn spec(&self) -> ToolSpec {
        self.spec.clone()
    }

    fn traits(&self) -> ToolTraits {
        self.traits.clone()
    }

    fn call(
        &self,
        call: ToolCall,
        cx: ToolContext<C>,
    ) -> BoxFuture<'_, Result<ToolOutput, ToolError>> {
        (self.handler)(call, cx)
    }
}

impl<C> std::fmt::Debug for FnTool<C> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FnTool")
            .field("name", &self.spec.name)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use serde::Deserialize;

    use super::*;
    use crate::testing::tool_context;

    #[derive(Deserialize)]
    struct Args {
        n: u32,
    }

    fn spec() -> ToolSpec {
        ToolSpec::new("double", "doubles", serde_json::json!({"type": "object"}))
    }

    #[tokio::test]
    async fn an_async_closure_decodes_and_runs() {
        let tool = FnTool::<()>::new(spec(), |a: Args, _cx| async move {
            Ok(ToolOutput::text((a.n * 2).to_string()))
        });
        let out = tool
            .call(
                ToolCall::new("1", "double", serde_json::json!({"n": 4})),
                tool_context((), "1"),
            )
            .await;
        assert_eq!(out.unwrap(), ToolOutput::text("8"));
        let bad = tool
            .call(
                ToolCall::new("1", "double", serde_json::json!({"n": "x"})),
                tool_context((), "1"),
            )
            .await;
        assert!(matches!(bad, Err(ToolError::InvalidArguments { .. })));
        assert_eq!(tool.spec().name, "double");
        assert_eq!(tool.traits(), ToolTraits::default());
    }

    mod rows {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::time::Duration;

        use super::*;

        /// P12 (G7): the closure of `blocking_cancellable` sees the cancel after the call's future was dropped (a
        /// timeout) and again when the turn's token is cancelled; its result and a panic come through as for
        /// `blocking`.
        #[tokio::test]
        async fn p12_blocking_cancellable_sees_the_cancel_after_a_timeout() {
            let seen = Arc::new(AtomicBool::new(false));
            let flag = Arc::clone(&seen);
            let tool = FnTool::<()>::blocking_cancellable(spec(), move |_a: Args, _app, cancel| {
                while !cancel.is_cancelled() {
                    std::thread::sleep(Duration::from_millis(1));
                }
                flag.store(true, Ordering::SeqCst);
                Ok(ToolOutput::text("stopped"))
            });
            let call = tool.call(
                ToolCall::new("1", "double", serde_json::json!({"n": 1})),
                tool_context((), "1"),
            );
            assert!(
                tokio::time::timeout(Duration::from_millis(30), call)
                    .await
                    .is_err()
            );
            for _ in 0..200 {
                if seen.load(Ordering::SeqCst) {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            assert!(seen.load(Ordering::SeqCst), "the closure saw the cancel");
        }

        /// P12, the turn's own cancel and the plain results.
        #[tokio::test]
        async fn p12_the_turns_cancel_reaches_the_closure_and_results_come_through() {
            let cx = tool_context((), "1");
            let turn_cancel = cx.cancel().clone();
            let tool = FnTool::<()>::blocking_cancellable(spec(), |a: Args, _app, cancel| {
                if a.n == 0 {
                    while !cancel.is_cancelled() {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    return Err(ToolError::Cancelled);
                }
                if a.n == 99 {
                    panic!("boom");
                }
                Ok(ToolOutput::text((a.n * 2).to_string()))
            });
            let ok = tool
                .call(
                    ToolCall::new("1", "double", serde_json::json!({"n": 4})),
                    tool_context((), "1"),
                )
                .await;
            assert_eq!(ok.unwrap(), ToolOutput::text("8"));
            let panicked = tool
                .call(
                    ToolCall::new("1", "double", serde_json::json!({"n": 99})),
                    tool_context((), "1"),
                )
                .await;
            assert_eq!(panicked, Err(ToolError::failed(TOOL_FAILED)));
            let bad = tool
                .call(
                    ToolCall::new("1", "double", serde_json::json!({"n": "x"})),
                    tool_context((), "1"),
                )
                .await;
            assert!(matches!(bad, Err(ToolError::InvalidArguments { .. })));
            let waiting = tool.call(
                ToolCall::new("1", "double", serde_json::json!({"n": 0})),
                cx,
            );
            let canceller = tokio::spawn(async move {
                tokio::time::sleep(Duration::from_millis(20)).await;
                turn_cancel.cancel();
            });
            assert_eq!(waiting.await, Err(ToolError::Cancelled));
            canceller.await.unwrap();
        }
    }

    #[tokio::test]
    async fn a_blocking_closure_gets_the_app_and_a_panic_is_a_failure() {
        let tool = FnTool::<u32>::blocking(spec(), |a: Args, app| {
            Ok(ToolOutput::text((a.n + *app).to_string()))
        })
        .with_traits(ToolTraits::new().with_read_only(true));
        let out = tool
            .call(
                ToolCall::new("1", "double", serde_json::json!({"n": 1})),
                tool_context(10_u32, "1"),
            )
            .await;
        assert_eq!(out.unwrap(), ToolOutput::text("11"));
        assert!(tool.traits().read_only);
        let panics = FnTool::<()>::blocking(spec(), |_a: Args, _app| panic!("boom"));
        let out = panics
            .call(
                ToolCall::new("1", "double", serde_json::json!({"n": 1})),
                tool_context((), "1"),
            )
            .await;
        assert_eq!(out, Err(ToolError::failed(TOOL_FAILED)));
        let bad = panics
            .call(
                ToolCall::new("1", "double", serde_json::json!({})),
                tool_context((), "1"),
            )
            .await;
        assert!(matches!(bad, Err(ToolError::InvalidArguments { .. })));
        assert!(format!("{tool:?}").contains("double"));
    }
}
