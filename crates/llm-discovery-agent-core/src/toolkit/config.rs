//! Toolkit options (TRD 3.3, D174-D190). Written in full in step 0: no later step owns it.

use serde::{Deserialize, Serialize};

use crate::context::SectionPriority;
use crate::ids::{ToolName, ToolkitName};

/// The most search results `find_tools` returns.
const MAX_SEARCH_RESULTS: u32 = 10;
/// The window share bounds, in percent.
const MIN_WINDOW_PERCENT: u8 = 5;
const MAX_WINDOW_PERCENT: u8 = 80;

/// When `find_tools` is offered (D183).
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::toolkit::SearchOffer;
///
/// assert_eq!(SearchOffer::default(), SearchOffer::Auto);
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SearchOffer {
    /// Offered when the catalogue has more entries than it can list (the default).
    #[default]
    Auto,
    /// Always offered.
    Always,
    /// Never offered.
    Never,
}

/// Toolkit options. Hand-written defaults; `{}` deserializes to them.
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::toolkit::ToolkitConfig;
///
/// let config: ToolkitConfig = serde_json::from_str("{}")?;
/// assert_eq!(config.loader_name.as_str(), "load_toolkit");
/// assert_eq!(config.max_loaded, 3);
/// assert_eq!(ToolkitConfig::new().with_search_results(99).search_results, 10);
/// # Ok::<(), serde_json::Error>(())
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ToolkitConfig {
    /// The name of the built-in tool that loads a toolkit: `load_toolkit`.
    pub loader_name: ToolName,
    /// The name of the built-in search tool: `find_tools`.
    pub search_name: ToolName,
    /// The cap kept between turns: 3 (D178).
    pub max_loaded: u32,
    /// The most loads in one turn: 4 (D187).
    pub max_loads_per_turn: u32,
    /// The most searches in one turn: 8 (D187).
    pub max_searches_per_turn: u32,
    /// When `find_tools` is offered: `Auto`.
    pub search: SearchOffer,
    /// The most results of one search: 5, clamped to 1 to 10.
    pub search_results: u32,
    /// The token budget of the toolkits section of the prompt: 512 (D182).
    pub catalogue_budget: u64,
    /// The token budget for all offered schemas: 2048 (D180).
    pub schema_budget: u64,
    /// The share of the context window the offered schemas may take: 30, clamped to 5 to 80.
    pub schema_window_percent: u8,
    /// Toolkits loaded at every turn start and never evicted.
    pub preload: Vec<ToolkitName>,
    /// The priority of the toolkits section: high.
    pub catalogue_priority: SectionPriority,
}

impl ToolkitConfig {
    /// The default options.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the loader tool's name.
    #[must_use]
    pub fn with_loader_name(mut self, name: ToolName) -> Self {
        self.loader_name = name;
        self
    }

    /// Sets the search tool's name.
    #[must_use]
    pub fn with_search_name(mut self, name: ToolName) -> Self {
        self.search_name = name;
        self
    }

    /// Sets the cap kept between turns.
    #[must_use]
    pub fn with_max_loaded(mut self, n: u32) -> Self {
        self.max_loaded = n;
        self
    }

    /// Sets the most loads in one turn.
    #[must_use]
    pub fn with_max_loads_per_turn(mut self, n: u32) -> Self {
        self.max_loads_per_turn = n;
        self
    }

    /// Sets the most searches in one turn.
    #[must_use]
    pub fn with_max_searches_per_turn(mut self, n: u32) -> Self {
        self.max_searches_per_turn = n;
        self
    }

    /// Sets when `find_tools` is offered.
    #[must_use]
    pub fn with_search(mut self, search: SearchOffer) -> Self {
        self.search = search;
        self
    }

    /// Sets the most results of one search, clamped to 1 to 10.
    #[must_use]
    pub fn with_search_results(mut self, n: u32) -> Self {
        self.search_results = n.clamp(1, MAX_SEARCH_RESULTS);
        self
    }

    /// Sets the token budget of the toolkits section.
    #[must_use]
    pub fn with_catalogue_budget(mut self, tokens: u64) -> Self {
        self.catalogue_budget = tokens;
        self
    }

    /// Sets the token budget for all offered schemas.
    #[must_use]
    pub fn with_schema_budget(mut self, tokens: u64) -> Self {
        self.schema_budget = tokens;
        self
    }

    /// Sets the window share for schemas, clamped to 5 to 80.
    #[must_use]
    pub fn with_schema_window_percent(mut self, percent: u8) -> Self {
        self.schema_window_percent = percent.clamp(MIN_WINDOW_PERCENT, MAX_WINDOW_PERCENT);
        self
    }

    /// Sets the toolkits loaded at every turn start.
    #[must_use]
    pub fn with_preload(mut self, names: Vec<ToolkitName>) -> Self {
        self.preload = names;
        self
    }

    /// Sets the priority of the toolkits section.
    #[must_use]
    pub fn with_catalogue_priority(mut self, priority: SectionPriority) -> Self {
        self.catalogue_priority = priority;
        self
    }

    /// `search_results` clamped to 1 to 10, for a value that was deserialized rather than built.
    #[must_use]
    pub fn effective_search_results(&self) -> u32 {
        self.search_results.clamp(1, MAX_SEARCH_RESULTS)
    }

    /// `schema_window_percent` clamped to 5 to 80, for a value that was deserialized rather than built.
    #[must_use]
    pub fn effective_schema_window_percent(&self) -> u8 {
        self.schema_window_percent
            .clamp(MIN_WINDOW_PERCENT, MAX_WINDOW_PERCENT)
    }
}

impl Default for ToolkitConfig {
    fn default() -> Self {
        Self {
            loader_name: ToolName::new("load_toolkit")
                .unwrap_or_else(|_| unreachable!("a constant valid name")),
            search_name: ToolName::new("find_tools")
                .unwrap_or_else(|_| unreachable!("a constant valid name")),
            max_loaded: 3,
            max_loads_per_turn: 4,
            max_searches_per_turn: 8,
            search: SearchOffer::Auto,
            search_results: 5,
            catalogue_budget: 512,
            schema_budget: 2048,
            schema_window_percent: 30,
            preload: Vec::new(),
            catalogue_priority: SectionPriority::High,
        }
    }
}

#[cfg(test)]
mod rows {
    use super::*;

    // K08: `{}` gives the defaults, a round trip is equal, and the clamps hold.
    #[test]
    fn k08_toolkit_config_defaults_round_trip_and_clamps() {
        let from_empty: ToolkitConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(from_empty, ToolkitConfig::default());
        assert_eq!(from_empty.loader_name.as_str(), "load_toolkit");
        assert_eq!(from_empty.search_name.as_str(), "find_tools");
        assert_eq!(
            (
                from_empty.max_loaded,
                from_empty.max_loads_per_turn,
                from_empty.max_searches_per_turn,
                from_empty.search_results,
                from_empty.catalogue_budget,
                from_empty.schema_budget,
                from_empty.schema_window_percent,
            ),
            (3, 4, 8, 5, 512, 2048, 30)
        );
        assert_eq!(from_empty.search, SearchOffer::Auto);
        assert_eq!(from_empty.catalogue_priority, SectionPriority::High);
        assert!(from_empty.preload.is_empty());

        let built = ToolkitConfig::new()
            .with_max_loaded(5)
            .with_search(SearchOffer::Never)
            .with_preload(vec![ToolkitName::new("fs").unwrap()]);
        let json = serde_json::to_string(&built).unwrap();
        assert_eq!(serde_json::from_str::<ToolkitConfig>(&json).unwrap(), built);

        let search_results = |n| ToolkitConfig::new().with_search_results(n).search_results;
        assert_eq!((search_results(0), search_results(99)), (1, 10));
        let percent = |n| {
            ToolkitConfig::new()
                .with_schema_window_percent(n)
                .schema_window_percent
        };
        assert_eq!((percent(0), percent(255)), (5, 80));

        // a deserialized value is clamped where it is used
        let wild: ToolkitConfig =
            serde_json::from_str(r#"{"search_results":0,"schema_window_percent":255}"#).unwrap();
        assert_eq!(wild.effective_search_results(), 1);
        assert_eq!(wild.effective_schema_window_percent(), 80);
    }

    #[test]
    fn k08_every_builder_sets_its_field() {
        let config = ToolkitConfig::new()
            .with_loader_name(ToolName::new("l").unwrap())
            .with_search_name(ToolName::new("s").unwrap())
            .with_max_loads_per_turn(1)
            .with_max_searches_per_turn(2)
            .with_catalogue_budget(3)
            .with_schema_budget(4)
            .with_catalogue_priority(SectionPriority::Medium);
        assert_eq!(config.loader_name.as_str(), "l");
        assert_eq!(config.search_name.as_str(), "s");
        assert_eq!(
            (
                config.max_loads_per_turn,
                config.max_searches_per_turn,
                config.catalogue_budget,
                config.schema_budget
            ),
            (1, 2, 3, 4)
        );
        assert_eq!(config.catalogue_priority, SectionPriority::Medium);
    }
}
