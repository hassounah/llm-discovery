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
    /// The counter the fit used, calibrated by what servers reported (D130). Used when the app installed no
    /// counter of its own.
    #[cfg(feature = "context")]
    calibrated: Option<HeuristicCounter>,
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
            #[cfg(feature = "context")]
            calibrated: None,
        }
    }

    /// Counts with the calibrated counter the fit used (D130).
    #[cfg(feature = "context")]
    pub(crate) fn with_calibrated(mut self, counter: Option<HeuristicCounter>) -> Self {
        self.calibrated = counter;
        self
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
        // the fit's calibrated counter when it has one, else the plain estimate (D130)
        let heuristic = self.calibrated.unwrap_or_else(|| {
            HeuristicCounter::new()
                .with_media_tokens(self.config.media_tokens)
                .with_padding(self.config.heuristic_padding)
        });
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

#[cfg(all(test, feature = "context"))]
mod tests {
    use llm_discovery_client::Message;

    use super::*;
    use crate::context::{ContextManager, PromptBasis, ReplyObservation, StagedContext};
    use crate::testing::mock_slot;

    /// A request whose plain estimate is `factor` times the hard limit of `slot`.
    async fn request_of(slot: &ModelSlot, factor: f64) -> (ChatRequest, u64) {
        let probe = ChatRequest::new(Vec::new());
        let config = ContextConfig::default();
        let budget =
            ContextBudget::derive_with_learned(slot, &probe, FixedCost::default(), &config, None);
        let plain = HeuristicCounter::new().with_padding(config.heuristic_padding);
        let cost = |words: usize| {
            let request = ChatRequest::new(vec![Message::human("word ".repeat(words))]);
            let plain = &plain;
            async move { plain.count(&request).await.tokens }
        };
        // the cost is linear in the words, so two samples give the slope and the framing
        let (low, high) = (cost(100).await, cost(1100).await);
        let per_word = (high - low) as f64 / 1000.0;
        let wanted = budget.hard_limit as f64 * factor;
        let words = ((wanted - (low as f64 - 100.0 * per_word)) / per_word) as usize;
        let request = ChatRequest::new(vec![Message::human("word ".repeat(words))]);
        (request, budget.hard_limit)
    }

    async fn calibrated_low(slot: &ModelSlot) -> StagedContext {
        let manager = StagedContext::default();
        // the server says the prompt was a tenth of what the estimate claimed
        for _ in 0..12 {
            let mut seen = ReplyObservation::new()
                .with_input_tokens(100)
                .with_estimated_tokens(1000);
            // an all-prose prompt, so the ratio may rise (as the fit records for a real reply)
            seen.basis = Some(PromptBasis {
                prose_share_bp: 10_000,
                has_media: false,
                heuristic: 1000,
            });
            manager.observe(slot, &seen);
        }
        manager
    }

    #[tokio::test]
    async fn a_request_that_fits_the_calibrated_count_is_not_refused_by_the_recount() {
        let slot = mock_slot();
        let (request, hard_limit) = request_of(&slot, 1.3).await;
        let plain = Limit::new(slot.clone(), None);
        assert!(
            plain.check(&request, Recount::AfterPermit).await.is_some(),
            "over the limit at the plain estimate ({hard_limit})"
        );
        let manager = calibrated_low(&slot).await;
        let calibrated =
            Limit::new(slot.clone(), None).with_calibrated(manager.calibrated_counter(&slot));
        assert!(
            calibrated
                .check(&request, Recount::AfterPermit)
                .await
                .is_none(),
            "the fit counts this under the limit, so the re-count must too"
        );
    }

    #[tokio::test]
    async fn a_request_really_over_the_limit_is_still_refused_when_calibrated() {
        let slot = mock_slot();
        let (request, _) = request_of(&slot, 30.0).await;
        let manager = calibrated_low(&slot).await;
        let limit =
            Limit::new(slot.clone(), None).with_calibrated(manager.calibrated_counter(&slot));
        assert!(limit.check(&request, Recount::AfterPermit).await.is_some());
    }

    #[tokio::test]
    async fn a_custom_counter_still_wins_over_the_calibrated_one() {
        struct Huge;
        impl TokenCounter for Huge {
            fn count<'a>(&'a self, _request: &'a ChatRequest) -> BoxFuture<'a, TokenEstimate> {
                Box::pin(std::future::ready(TokenEstimate::new(u64::MAX / 2, true)))
            }
        }
        let slot = mock_slot();
        let (request, _) = request_of(&slot, 0.1).await;
        let manager = calibrated_low(&slot).await;
        let limit = Limit::new(slot.clone(), Some(Arc::new(Huge)))
            .with_calibrated(manager.calibrated_counter(&slot));
        assert!(limit.check(&request, Recount::AfterPermit).await.is_some());
    }
}
