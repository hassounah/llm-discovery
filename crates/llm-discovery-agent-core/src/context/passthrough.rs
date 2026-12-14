//! The pass-through manager (Decision 6): the view goes to the model unchanged, with a report that carries the
//! estimate. It lets the loop (step 2.2) run before `StagedContext` exists (step 3.3b).

use super::{
    ContextBudget, ContextConfig, ContextManager, ContextOverflowStop, FitInput, FitReport,
    FixedCost, HeuristicCounter, View,
};
use crate::ids::BoxFuture;
use llm_discovery_client::ChatRequest;

/// Counts the view and returns it unchanged.
#[derive(Debug, Clone, Default)]
pub(crate) struct PassThrough {
    config: ContextConfig,
}

impl PassThrough {
    /// A manager with the default context options.
    #[cfg_attr(not(test), allow(dead_code))] // chosen by the loop in step 2.2
    pub(crate) fn new() -> Self {
        Self::default()
    }

    fn fit_now(&self, view: View, input: &FitInput<'_>) -> (View, FitReport) {
        let counter = HeuristicCounter::new()
            .with_media_tokens(self.config.media_tokens)
            .with_padding(self.config.heuristic_padding);
        let mut request: ChatRequest = input.request.clone();
        request.messages = view.messages();
        let estimate = counter.estimate(&request);
        let budget = ContextBudget::derive(
            input.slot,
            input.request,
            FixedCost::default(),
            &self.config,
        );
        (view, FitReport::unchanged(estimate, budget.summary()))
    }
}

impl ContextManager for PassThrough {
    fn fit<'a>(
        &'a self,
        view: View,
        input: FitInput<'a>,
    ) -> BoxFuture<'a, Result<(View, Option<FitReport>), ContextOverflowStop>> {
        let (view, report) = self.fit_now(view, &input);
        Box::pin(std::future::ready(Ok((view, Some(report)))))
    }

    fn fit_config(&self) -> Option<&ContextConfig> {
        Some(&self.config)
    }
}

#[cfg(test)]
mod tests {
    use llm_discovery_client::Message;

    use super::*;
    use crate::config::Notices;
    use crate::context::{Origin, ViewItem};
    use crate::ids::Seq;
    use crate::testing::mock_slot;

    #[tokio::test]
    async fn the_view_is_returned_unchanged_with_the_estimate() {
        let manager = PassThrough::new();
        let slot = mock_slot();
        let request = ChatRequest::new(Vec::new());
        let notices = Notices::default();
        let view = View::new(vec![
            ViewItem::new(Message::human("hello there"), Origin::record(Seq(1))),
            ViewItem::new(Message::ai("hi"), Origin::record(Seq(2))),
        ]);
        let input = FitInput::new(&slot, &request, &[], &notices);
        let (out, report) = manager.fit(view.clone(), input).await.unwrap();
        assert_eq!(out, view);
        let report = report.unwrap();
        assert!(report.before.tokens > 0 && !report.before.exact);
        assert_eq!(report.before, report.after);
        assert_eq!((report.elided, report.dropped_turns), (0, 0));
        assert_eq!(report.budget.window, 4096);
    }

    #[tokio::test]
    async fn it_works_through_an_arc() {
        let shared: std::sync::Arc<dyn ContextManager> = std::sync::Arc::new(PassThrough::new());
        let slot = mock_slot();
        let request = ChatRequest::new(Vec::new());
        let notices = Notices::default();
        let input = FitInput::new(&slot, &request, &[], &notices);
        let (out, report) = shared.fit(View::default(), input).await.unwrap();
        assert!(out.items.is_empty() && report.is_some());
    }
}
