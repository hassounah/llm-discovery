//! The schema budget (D180, D262). Crate-private. A1 writes the per-toolkit cost and `toolkit_costs`; A2 adds the
//! per-turn counter chain and the load refusals.

use llm_discovery_client::ToolSpec;

use super::config::ToolkitConfig;
use super::load::{find_tools_spec, load_toolkit_spec};
use super::{Toolkit, ToolkitCost};
use crate::pool::ModelSlot;
use crate::skill::load_skill_spec;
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
}
