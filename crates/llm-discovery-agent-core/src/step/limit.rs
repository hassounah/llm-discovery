//! The re-count of D89: the final request is counted again after `Hook::before_model` and after the origin
//! permit, with the installed counter (the heuristic when none is installed), against a `hard_limit` computed
//! from the request's final `max_tokens`. A counter that panics gives the heuristic for that call (D90).

use std::sync::Arc;

use llm_discovery_client::ChatRequest;

use super::Recheck;
#[cfg(feature = "context")]
use super::guarded;
#[cfg(feature = "context")]
use crate::context::{ContextBudget, ContextConfig, FixedCost, HeuristicCounter, TokenEstimate};
use crate::context::{ContextOverflowStop, TokenCounter};
use crate::ids::BoxFuture;
#[cfg(feature = "context")]
use crate::obs;
use crate::obs::Recount;
use crate::pool::ModelSlot;

/// The checker one turn uses.
#[derive(Clone)]
pub(crate) struct Limit {
    slot: ModelSlot,
    counter: Option<Arc<dyn TokenCounter>>,
    /// The context manager's own options: the limit is derived from the same window and reserve the fit used.
    #[cfg(feature = "context")]
    config: ContextConfig,
    /// The window a server named in an overflow reply (D40), which the fit used too.
    #[cfg(feature = "context")]
    learned: Option<u64>,
}

impl Limit {
    /// A checker for `slot`. `counter` is the app's, if it installed one.
    pub(crate) fn new(slot: ModelSlot, counter: Option<Arc<dyn TokenCounter>>) -> Self {
        Self {
            slot,
            counter,
            #[cfg(feature = "context")]
            config: ContextConfig::default(),
            #[cfg(feature = "context")]
            learned: None,
        }
    }

    /// Derives the limit with the window the manager learned from a server (D40).
    #[cfg(feature = "context")]
    pub(crate) fn with_learned(mut self, learned: Option<u64>) -> Self {
        self.learned = learned;
        self
    }

    /// Derives the limit from `config` instead of the defaults (D89).
    #[cfg(feature = "context")]
    pub(crate) fn with_config(mut self, config: ContextConfig) -> Self {
        self.config = config;
        self
    }

    /// Counts `request`; `Some` when it is over the limit. `phase` names the re-count in the log.
    #[cfg(feature = "context")]
    pub(crate) async fn check(
        &self,
        request: &ChatRequest,
        phase: Recount,
    ) -> Option<ContextOverflowStop> {
        let heuristic = HeuristicCounter::new()
            .with_media_tokens(self.config.media_tokens)
            .with_padding(self.config.heuristic_padding);
        let estimate: TokenEstimate = match &self.counter {
            Some(counter) => match guarded(|| counter.count(request)).await {
                Some(estimate) => estimate,
                None => {
                    obs::counter_panicked();
                    heuristic.count(request).await
                }
            },
            None => heuristic.count(request).await,
        };
        let budget = ContextBudget::derive_with_learned(
            &self.slot,
            request,
            FixedCost::default(),
            &self.config,
            self.learned,
        );
        if estimate.tokens > budget.hard_limit {
            obs::request_over_limit(phase);
            return Some(ContextOverflowStop::new(
                estimate.tokens,
                budget.hard_limit,
                estimate.exact,
                Some(budget.window_source),
            ));
        }
        None
    }

    /// Without the `context` feature there is no re-count.
    #[cfg(not(feature = "context"))]
    #[allow(clippy::unused_async)]
    pub(crate) async fn check(
        &self,
        request: &ChatRequest,
        phase: Recount,
    ) -> Option<ContextOverflowStop> {
        let _ = (&self.slot, &self.counter, request, phase);
        None
    }
}

/// The re-count after the permit; the one after the hook is called by the turn directly.
pub(crate) struct AfterPermit(pub(crate) Limit);

impl Recheck for AfterPermit {
    fn over_limit<'a>(
        &'a self,
        request: &'a ChatRequest,
    ) -> BoxFuture<'a, Option<ContextOverflowStop>> {
        Box::pin(self.0.check(request, Recount::AfterPermit))
    }
}

/// Never over the limit: for turns without context management.
pub(crate) struct NoRecheck;

impl Recheck for NoRecheck {
    fn over_limit<'a>(
        &'a self,
        _request: &'a ChatRequest,
    ) -> BoxFuture<'a, Option<ContextOverflowStop>> {
        Box::pin(std::future::ready(None))
    }
}
