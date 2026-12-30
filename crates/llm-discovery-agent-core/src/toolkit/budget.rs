//! The schema budget (D180, D262). Crate-private. A1 writes the per-toolkit cost and `toolkit_costs`; A2 adds the
//! per-turn counter chain and the load refusals.

use std::collections::HashMap;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex, PoisonError};

use llm_discovery_client::{ChatRequest, ToolSpec};

use super::config::ToolkitConfig;
use super::load::{find_tools_spec, load_toolkit_spec};
use super::{Toolkit, ToolkitCost};
use crate::context::{ContextManager, TokenCounter};
use crate::ids::ToolkitName;
use crate::pool::ModelSlot;
use crate::skill::load_skill_spec;
use crate::step::guarded;
use crate::tool::{Tool, ToolSet};

/// The tokens one tool spec costs, counted as a request that holds only that spec (§3.9). With the `context`
/// feature it is the heuristic counter's count; without it, `ceil(bytes / 3 * 1.15)` over the name, the
/// description and the parameters JSON, which is never below the heuristic for JSON.
pub(crate) fn spec_tokens(spec: &ToolSpec) -> u64 {
    #[cfg(feature = "context")]
    {
        let mut request = llm_discovery_client::ChatRequest::new(Vec::new());
        request.tools = vec![spec.clone()];
        crate::context::HeuristicCounter::new()
            .estimate(&request)
            .tokens
    }
    #[cfg(not(feature = "context"))]
    {
        let bytes = spec.name.len() + spec.description.len() + spec.parameters.to_string().len();
        // integer ceiling of bytes * 1.15 / 3, as bytes * 115 / 300
        u64::try_from(bytes)
            .unwrap_or(u64::MAX)
            .saturating_mul(115)
            .div_ceil(300)
    }
}

/// The counter a turn costs specs with: the first available of the app's `token_counter`, the manager's
/// calibrated counter, the heuristic and, without the `context` feature, the bytes estimate (§3.9, L13).
pub(crate) enum SpecCounter {
    /// The app's counter, asked for the turn's slot. `key` names the slot for the memo.
    Custom {
        counter: Arc<dyn TokenCounter>,
        slot: Box<ModelSlot>,
        key: String,
    },
    /// What servers reported calibrated the heuristic to. It moves between turns, so it is never memoised.
    #[cfg(feature = "context")]
    Calibrated(crate::context::HeuristicCounter),
    /// The heuristic, or the bytes estimate without `context`.
    Plain,
}

impl SpecCounter {
    /// The chain for a turn on `slot` (`slot_key` identifies it for the memo).
    pub(crate) fn for_turn(
        custom: Option<&Arc<dyn TokenCounter>>,
        #[cfg_attr(not(feature = "context"), allow(unused_variables))] manager: Option<
            &Arc<dyn ContextManager>,
        >,
        slot: &ModelSlot,
        slot_key: String,
    ) -> Self {
        if let Some(counter) = custom {
            return Self::Custom {
                counter: Arc::clone(counter),
                slot: Box::new(slot.clone()),
                key: slot_key,
            };
        }
        #[cfg(feature = "context")]
        if let Some(calibrated) = manager.and_then(|m| m.calibrated_counter(slot)) {
            return Self::Calibrated(calibrated);
        }
        Self::Plain
    }

    /// The memo key of this counter, `None` when its answers are not memoised.
    fn memo_key(&self) -> Option<String> {
        match self {
            Self::Custom { key, .. } => Some(format!("custom:{key}")),
            #[cfg(feature = "context")]
            Self::Calibrated(_) => None,
            Self::Plain => Some("plain".to_owned()),
        }
    }

    /// The tokens of one spec, as a request that holds only it. A counter that panics gives the plain count
    /// for that spec (D90).
    pub(crate) async fn count(&self, spec: &ToolSpec) -> u64 {
        self.count_real(spec)
            .await
            .unwrap_or_else(|| spec_tokens(spec))
    }

    /// The tokens of `text` as one system message, with the same chain (and the same panic fall-back) as a spec.
    pub(crate) async fn count_text(&self, text: &str) -> u64 {
        let request = ChatRequest::new(vec![llm_discovery_client::Message::system(text)]);
        let real = match self {
            Self::Custom { counter, slot, .. } => guarded(|| counter.count_for(slot, &request))
                .await
                .map(|estimate| estimate.tokens),
            #[cfg(feature = "context")]
            Self::Calibrated(calibrated) => Some(calibrated.estimate(&request).tokens),
            Self::Plain => None,
        };
        real.unwrap_or_else(|| {
            u64::try_from(text.len())
                .unwrap_or(u64::MAX)
                .saturating_mul(115)
                .div_ceil(300)
        })
    }

    /// The counter's own answer, `None` when it panicked: a fallback is not a result, and is never memoised.
    async fn count_real(&self, spec: &ToolSpec) -> Option<u64> {
        match self {
            Self::Custom { counter, slot, .. } => {
                let mut request = ChatRequest::new(Vec::new());
                request.tools = vec![spec.clone()];
                guarded(|| counter.count_for(slot, &request))
                    .await
                    .map(|estimate| estimate.tokens)
            }
            #[cfg(feature = "context")]
            Self::Calibrated(calibrated) => {
                let mut request = ChatRequest::new(Vec::new());
                request.tools = vec![spec.clone()];
                Some(calibrated.estimate(&request).tokens)
            }
            Self::Plain => Some(spec_tokens(spec)),
        }
    }
}

/// What each toolkit's specs cost per counter, so a counter is asked once per (toolkit, counter) (L18, D262).
#[derive(Debug, Default)]
pub(crate) struct CostMemo {
    costs: Mutex<HashMap<(ToolkitName, String), u64>>,
}

impl CostMemo {
    /// The schema cost of `specs`, counted with `counter` unless this agent counted `name` with it already.
    pub(crate) async fn cost(
        &self,
        name: &ToolkitName,
        specs: &[ToolSpec],
        counter: &SpecCounter,
    ) -> u64 {
        // the visible subset of a toolkit's tools can differ between turns (the policy's `toolkit_visible`), so
        // the key holds a fingerprint of the specs that are counted
        let fingerprint = {
            let mut hasher = DefaultHasher::new();
            for spec in specs {
                spec.name.hash(&mut hasher);
                spec.description.hash(&mut hasher);
                spec.parameters.to_string().hash(&mut hasher);
            }
            hasher.finish()
        };
        let key = counter
            .memo_key()
            .map(|key| (name.clone(), format!("{key}#{fingerprint:x}")));
        if let Some(key) = &key
            && let Some(known) = self
                .costs
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .get(key)
        {
            return *known;
        }
        let mut total = 0_u64;
        let mut all_real = true;
        for spec in specs {
            match counter.count_real(spec).await {
                Some(tokens) => total = total.saturating_add(tokens),
                None => {
                    all_real = false;
                    total = total.saturating_add(spec_tokens(spec));
                }
            }
        }
        if all_real && let Some(key) = key {
            self.costs
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .insert(key, total);
        }
        total
    }
}

/// The window of `slot` when it is known: the app's window, then the model card's served length (a zero is a
/// missing value).
pub(crate) fn known_window(slot: &ModelSlot) -> Option<u64> {
    slot.options
        .window
        .or_else(|| slot.card.as_ref().and_then(|c| c.served_context_length))
        .filter(|window| *window > 0)
}

/// The effective schema budget for `window`: `min(schema_budget, window * schema_window_percent / 100)` (§3.9).
pub(crate) fn effective_budget(config: &ToolkitConfig, window: u64) -> u64 {
    let share = window.saturating_mul(u64::from(config.effective_schema_window_percent())) / 100;
    config.schema_budget.min(share)
}

/// The schema cost of every registered toolkit, in registration order (UX-H5). `window` is the default slot's
/// window, when known. The room is the effective budget less the base tools, the two toolkit meta tools and,
/// when the agent has skills (`skill_loader` is its tool name), the skill loader; without a known window, the
/// room is `None`.
pub(crate) fn toolkit_costs<C: Send + Sync + 'static>(
    base: &ToolSet<C>,
    toolkits: &[Toolkit<C>],
    config: &ToolkitConfig,
    window: Option<u64>,
    skill_loader: Option<&str>,
) -> Vec<ToolkitCost> {
    let fixed: u64 = base
        .tools
        .iter()
        .map(|tool| spec_tokens(&tool.spec()))
        .sum::<u64>()
        .saturating_add(skill_loader.map_or(0, |name| spec_tokens(&load_skill_spec(name))))
        .saturating_add(spec_tokens(&load_toolkit_spec(&config.loader_name, None)))
        .saturating_add(spec_tokens(&find_tools_spec(&config.search_name)));
    let room = window.map(|window| effective_budget(config, window).saturating_sub(fixed));
    toolkits
        .iter()
        .map(|kit| {
            let tokens = kit
                .tools()
                .iter()
                .map(|tool| spec_tokens(&tool.spec()))
                .fold(0_u64, u64::saturating_add);
            ToolkitCost::new(kit.name().clone(), tokens, room)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tool::{FnTool, Tool};
    use crate::{ToolOutput, ToolkitName};

    /// One agent, two turns that see different subsets of one toolkit's tools: each is costed on its own specs.
    #[tokio::test]
    async fn a2_budget_memo_visible_subset_is_costed_on_its_own_specs() {
        let memo = CostMemo::default();
        let counter = SpecCounter::Plain;
        let name = ToolkitName::new("fs").unwrap();
        let small = ToolSpec::new("a", "short", serde_json::json!({"type": "object"}));
        let big = ToolSpec::new(
            "b",
            "long ".repeat(400),
            serde_json::json!({"type": "object"}),
        );
        let both = vec![small.clone(), big];
        let full = memo.cost(&name, &both, &counter).await;
        let subset = memo
            .cost(&name, std::slice::from_ref(&small), &counter)
            .await;
        assert!(subset < full, "{subset} vs {full}");
        assert_eq!(subset, spec_tokens(&small));
        // and the first answer is still memoised per subset
        assert_eq!(memo.cost(&name, &both, &counter).await, full);
    }

    /// A counter that panics.
    struct Panics;

    impl TokenCounter for Panics {
        fn count<'a>(
            &'a self,
            _request: &'a ChatRequest,
        ) -> crate::ids::BoxFuture<'a, crate::TokenEstimate> {
            panic!("the counter failed");
        }
    }

    /// A counter that panicked gave the plain count for this turn only: the fallback is not memoised, so a
    /// later turn with a working counter is asked again.
    #[tokio::test]
    async fn a2_budget_memo_never_keeps_a_panic_fallback() {
        let memo = CostMemo::default();
        let counter = SpecCounter::Custom {
            counter: Arc::new(Panics),
            slot: Box::new(crate::testing::mock_slot()),
            key: "k".to_owned(),
        };
        let name = ToolkitName::new("fs").unwrap();
        let spec = ToolSpec::new("a", "short", serde_json::json!({"type": "object"}));
        let cost = memo
            .cost(&name, std::slice::from_ref(&spec), &counter)
            .await;
        assert_eq!(cost, spec_tokens(&spec), "the plain count stands in");
        assert!(memo.costs.lock().unwrap().is_empty());
    }

    fn tool(name: &str, description: &str) -> FnTool<()> {
        FnTool::new(
            ToolSpec::new(name, description, serde_json::json!({"type": "object"})),
            |_: serde_json::Value, _cx| async { Ok(ToolOutput::text("ok")) },
        )
    }

    /// The formula used without the `context` feature is never below the heuristic counter's count for a JSON
    /// schema (§3.9, step 4).
    #[test]
    fn the_fallback_formula_is_never_below_the_heuristic() {
        let spec = ToolSpec::new(
            "read_file",
            "Read a text file",
            serde_json::json!({
                "type": "object",
                "properties": {"path": {"type": "string", "description": "The file."}},
                "required": ["path"],
                "additionalProperties": false
            }),
        );
        let bytes = spec.name.len() + spec.description.len() + spec.parameters.to_string().len();
        let formula = u64::try_from(bytes)
            .unwrap()
            .saturating_mul(115)
            .div_ceil(300);
        let mut request = llm_discovery_client::ChatRequest::new(Vec::new());
        request.tools = vec![spec];
        #[cfg(feature = "context")]
        {
            let heuristic = crate::context::HeuristicCounter::new()
                .estimate(&request)
                .tokens;
            assert!(formula >= heuristic, "{formula} < {heuristic}");
        }
        assert!(formula > 0);
    }

    #[test]
    fn the_budget_is_the_smaller_of_the_cap_and_the_window_share() {
        let config = ToolkitConfig::default();
        assert_eq!(effective_budget(&config, 4096), 1228);
        assert_eq!(effective_budget(&config, 8192), 2048);
        assert_eq!(effective_budget(&config, 1_000_000), 2048);
    }

    #[test]
    fn costs_sum_the_specs_and_the_room_is_none_without_a_window() {
        let kit = Toolkit::<()>::named("git", "Read the repository")
            .unwrap()
            .tool(tool("log", "Show the log"))
            .tool(tool("diff", "Show a diff"));
        let config = ToolkitConfig::default();
        let base = ToolSet::<()>::new();
        let none = toolkit_costs(&base, std::slice::from_ref(&kit), &config, None, None);
        assert_eq!(none.len(), 1);
        assert_eq!(none[0].name, ToolkitName::new("git").unwrap());
        assert_eq!(none[0].room, None);
        let expected = spec_tokens(&tool("log", "Show the log").spec())
            + spec_tokens(&tool("diff", "Show a diff").spec());
        assert_eq!(none[0].tokens, expected);
        let known = toolkit_costs(&base, std::slice::from_ref(&kit), &config, Some(4096), None);
        assert!(known[0].room.is_some_and(|room| room < 1228));
        // the skill loader is a fixed cost too, so it takes room
        let with_skills = toolkit_costs(&base, &[kit], &config, Some(4096), Some("load_skill"));
        assert!(with_skills[0].room < known[0].room);
    }

    /// BP-M4: `room` is one shared figure. It is not reduced by the toolkits before it, so a caller that preloads
    /// several toolkits compares the sum of their `tokens` with it (the TUI does, D433).
    #[test]
    fn the_room_is_the_same_figure_for_every_toolkit() {
        let git = Toolkit::<()>::named("git", "Read the repository")
            .unwrap()
            .tool(tool("log", "Show the log"));
        let docs = Toolkit::<()>::named("docs", "Read the docs")
            .unwrap()
            .tool(tool("open", "Open a page"))
            .tool(tool("find", "Find a page"));
        let costs = toolkit_costs(
            &ToolSet::<()>::new(),
            &[git, docs],
            &ToolkitConfig::default(),
            Some(4096),
            None,
        );
        assert_eq!(costs.len(), 2);
        assert!(costs[0].room.is_some());
        assert_eq!(costs[0].room, costs[1].room);
        assert_ne!(costs[0].tokens, costs[1].tokens);
    }
}
