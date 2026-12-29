//! Toolkits: named groups of tools that the model loads on demand (TRD 3.2, 3.3, D171-D190).
//!
//! A toolkit is code, so it is trusted by construction; it has no `Serialize` or `Deserialize`. The machinery is
//! unconditional, and inert until [`AgentBuilder::toolkit`](crate::AgentBuilder::toolkit) is called.
//!
//! **String parameters (UX-L1).** A constructor that validates and can fail takes `&str` (`ToolkitName::new`
//! excepted, which keeps `impl Into<String>`). An infallible builder that stores text takes `impl Into<String>`.

use std::fmt;
use std::sync::Arc;

use llm_discovery::sanitize_multiline;
use serde::{Deserialize, Serialize};

use crate::ids::{NameError, ToolName, ToolkitName};
use crate::skill::{SkillName, has_bad_char};
use crate::tool::Tool;

pub(crate) mod budget;
pub(crate) mod catalogue;
mod config;
pub(crate) mod load;
pub(crate) mod search;
pub(crate) mod store;

pub use catalogue::{CatalogueHit, CatalogueItem, CatalogueKind, SearchError};
pub use config::{SearchOffer, ToolkitConfig};
pub use search::{CatalogueSearch, WordMatch};

#[cfg(test)]
mod build_rows;

/// The most tools in one toolkit.
pub const MAX_TOOLKIT_TOOLS: usize = 32;
/// The most toolkits in one agent.
pub const MAX_TOOLKITS: usize = 64;
/// The longest toolkit description, in bytes.
pub const MAX_TOOLKIT_DESCRIPTION_BYTES: usize = 200;
/// The most tags on one toolkit.
pub const MAX_TOOLKIT_TAGS: usize = 8;
/// The longest toolkit guide, in bytes.
pub const MAX_TOOLKIT_GUIDE_BYTES: usize = 1024;

/// A named group of tools that the model loads on demand. Code only: no `Serialize`, no `Deserialize` (D171).
/// `Debug` shows the name, the metadata and the tool names, never the tools.
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::Toolkit;
///
/// let kit = Toolkit::<()>::named("git", "Read the repository")?;
/// assert_eq!(kit.name().as_str(), "git");
/// assert!(Toolkit::<()>::named("Git", "bad name").is_err());
/// # Ok::<(), llm_discovery_agent_core::NameError>(())
/// ```
pub struct Toolkit<C = ()> {
    name: ToolkitName,
    description: String,
    tags: Vec<String>,
    guide: Option<String>,
    tools: Vec<Arc<dyn Tool<C>>>,
    load_approval: bool,
    requires_policy: bool,
    /// Called at every turn start with the session store's location; the fs toolkit protects its folder here.
    on_turn_start: Option<crate::agent::TurnStartHook>,
}

impl<C> Clone for Toolkit<C> {
    fn clone(&self) -> Self {
        Self {
            name: self.name.clone(),
            description: self.description.clone(),
            tags: self.tags.clone(),
            guide: self.guide.clone(),
            tools: self.tools.clone(),
            load_approval: self.load_approval,
            requires_policy: self.requires_policy,
            on_turn_start: self.on_turn_start.clone(),
        }
    }
}

impl<C> fmt::Debug for Toolkit<C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let tools: Vec<String> = self.tools.iter().map(|t| t.spec().name).collect();
        f.debug_struct("Toolkit")
            .field("name", &self.name)
            .field("description", &self.description)
            .field("tags", &self.tags)
            .field("guide_bytes", &self.guide.as_ref().map(String::len))
            .field("tools", &tools)
            .field("load_approval", &self.load_approval)
            .field("requires_policy", &self.requires_policy)
            .finish()
    }
}

impl<C: Send + Sync + 'static> Toolkit<C> {
    /// A toolkit with no tools yet.
    pub fn new(name: ToolkitName, description: impl Into<String>) -> Self {
        Self {
            name,
            description: description.into(),
            tags: Vec::new(),
            guide: None,
            tools: Vec::new(),
            load_approval: false,
            requires_policy: false,
            on_turn_start: None,
        }
    }

    /// Sets the hook `build()` installs for the agent: it runs at every turn start with the session store's
    /// location, and an error from it makes the toolkit refuse its work (P-SEC-M2). Crate-private: only the fs
    /// toolkit uses it.
    #[cfg_attr(not(feature = "fs-tools"), allow(dead_code))]
    #[must_use]
    pub(crate) fn with_turn_start(mut self, hook: crate::agent::TurnStartHook) -> Self {
        self.on_turn_start = Some(hook);
        self
    }

    /// The turn-start hook this toolkit carries, if any.
    pub(crate) fn turn_start_hook(&self) -> Option<crate::agent::TurnStartHook> {
        self.on_turn_start.clone()
    }

    /// `Toolkit::new(ToolkitName::new(name)?, description)` in one step (UX-M9). Every other limit is checked by
    /// [`validate`](Self::validate), which `AgentBuilder::build` runs, with a [`ToolkitError`] that names the
    /// toolkit and the limit.
    pub fn named(name: &str, description: impl Into<String>) -> Result<Self, NameError> {
        Ok(Self::new(ToolkitName::new(name)?, description))
    }

    /// Sets the tags a search matches.
    #[must_use]
    pub fn with_tags(mut self, tags: Vec<String>) -> Self {
        self.tags = tags;
        self
    }

    /// Sets the guide: usage text the model sees once the toolkit is loaded.
    #[must_use]
    pub fn with_guide(mut self, guide: impl Into<String>) -> Self {
        self.guide = Some(guide.into());
        self
    }

    /// Loading this toolkit asks the approver first (an approval floor on the loader call, D186). Approving
    /// records an `agent/toolkit/<name>` grant, and a restore needs a live one (OD-19, D270).
    #[must_use]
    pub fn with_load_approval(mut self, yes: bool) -> Self {
        self.load_approval = yes;
        self
    }

    /// `build()` fails unless the agent's policy reports `serves_toolkit(name)` (D255). The fs toolkit sets it,
    /// so registering it without `AllowListPolicy` is a build error rather than a quiet run without asks.
    #[must_use]
    pub fn with_requires_policy(mut self, yes: bool) -> Self {
        self.requires_policy = yes;
        self
    }

    /// Adds a tool. The name in its `spec()` must stay the same after `build()`: the build checks the names once,
    /// and the catalogue and the dispatcher rely on them.
    #[must_use]
    pub fn tool(self, tool: impl Tool<C> + 'static) -> Self {
        self.tool_arc(Arc::new(tool))
    }

    /// Adds a shared tool.
    #[must_use]
    pub fn tool_arc(mut self, tool: Arc<dyn Tool<C>>) -> Self {
        self.tools.push(tool);
        self
    }

    /// The name.
    #[must_use]
    pub fn name(&self) -> &ToolkitName {
        &self.name
    }

    /// The metadata a policy or a search sees.
    #[must_use]
    pub fn info(&self) -> ToolkitInfo {
        ToolkitInfo {
            name: self.name.clone(),
            description: self.description.clone(),
            tags: self.tags.clone(),
            tools: self
                .tools
                .iter()
                .filter_map(|t| ToolName::new(t.spec().name).ok())
                .collect(),
            guide: self.guide.clone(),
            load_approval: self.load_approval,
            requires_policy: self.requires_policy,
        }
    }

    /// The D173 limits: a one-line description of 1 to 200 bytes with no control or format character, at most 8
    /// tags of 1 to 32 lowercase letters, digits or `-`, a guide of at most 1024 bytes whose only control
    /// character is a newline, and 1 to 32 tools. `AgentBuilder::build` runs it too.
    ///
    /// # Errors
    ///
    /// The first limit broken, as a [`ToolkitError`] that names the toolkit and the field.
    ///
    /// # Example
    ///
    /// ```
    /// use llm_discovery_agent_core::{Toolkit, ToolkitError};
    ///
    /// // no tool yet: a toolkit holds 1 to 32
    /// let kit = Toolkit::<()>::named("git", "Read the repository")?;
    /// assert!(matches!(kit.validate(), Err(ToolkitError::ToolCount { .. })));
    /// # Ok::<(), llm_discovery_agent_core::NameError>(())
    /// ```
    pub fn validate(&self) -> Result<(), ToolkitError> {
        let name = || self.name.to_string();
        let description = self.description.len();
        if !(1..=MAX_TOOLKIT_DESCRIPTION_BYTES).contains(&description)
            || has_bad_char(&self.description)
        {
            return Err(ToolkitError::Description { name: name() });
        }
        let tag_ok = |tag: &String| {
            (1..=MAX_TAG_BYTES).contains(&tag.len())
                && tag
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
        };
        if self.tags.len() > MAX_TOOLKIT_TAGS || !self.tags.iter().all(tag_ok) {
            return Err(ToolkitError::Tags { name: name() });
        }
        if let Some(guide) = &self.guide
            && (guide.len() > MAX_TOOLKIT_GUIDE_BYTES || has_bad_guide_char(guide))
        {
            return Err(ToolkitError::Guide { name: name() });
        }
        if !(1..=MAX_TOOLKIT_TOOLS).contains(&self.tools.len()) {
            return Err(ToolkitError::ToolCount { name: name() });
        }
        Ok(())
    }

    /// The tools, in registration order.
    pub(crate) fn tools(&self) -> &[Arc<dyn Tool<C>>] {
        &self.tools
    }
}

/// The longest tag, in bytes.
const MAX_TAG_BYTES: usize = 32;

/// True when a guide holds a control character other than a newline, or a format character.
fn has_bad_guide_char(text: &str) -> bool {
    text.chars()
        .any(|c| c != '\n' && (c.is_control() || !has_visible_form(c)))
}

/// False for a character that `sanitize_multiline` removes (the format and separator classes).
fn has_visible_form(c: char) -> bool {
    let mut buffer = [0_u8; 4];
    !sanitize_multiline(c.encode_utf8(&mut buffer)).is_empty()
}

/// The metadata of a toolkit, for a policy or a search.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolkitInfo {
    /// The name.
    pub name: ToolkitName,
    /// One line, 1 to 200 bytes.
    pub description: String,
    /// Up to 8 tags.
    pub tags: Vec<String>,
    /// The tool names, in registration order.
    pub tools: Vec<ToolName>,
    /// The guide, when there is one.
    pub guide: Option<String>,
    /// Loading asks the approver first.
    pub load_approval: bool,
    /// `build()` needs a policy that serves this toolkit.
    pub requires_policy: bool,
}

/// Why a toolkit was refused.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ToolkitError {
    /// The name is not valid.
    #[error(transparent)]
    Name(#[from] NameError),
    /// The description breaks the rule.
    #[non_exhaustive]
    #[error(
        "toolkit '{name}': the description must be one line of 1 to 200 bytes with no control or format characters"
    )]
    Description {
        /// The toolkit.
        name: String,
    },
    /// The tags break the rule.
    #[non_exhaustive]
    #[error("toolkit '{name}': use at most 8 tags of 1 to 32 lowercase letters, digits or '-'")]
    Tags {
        /// The toolkit.
        name: String,
    },
    /// The guide breaks the rule.
    #[non_exhaustive]
    #[error(
        "toolkit '{name}': the guide must be at most 1024 bytes, with no control characters except newlines"
    )]
    Guide {
        /// The toolkit.
        name: String,
    },
    /// The toolkit holds no tool, or more than 32.
    #[non_exhaustive]
    #[error("toolkit '{name}' must hold 1 to 32 tools")]
    ToolCount {
        /// The toolkit.
        name: String,
    },
    /// A tool is registered twice.
    #[non_exhaustive]
    #[error(
        "the tool '{tool}' is registered twice ({first} and {second}); a tool belongs to one toolkit or to the base set"
    )]
    DuplicateTool {
        /// The tool.
        tool: String,
        /// The first place it was registered.
        first: String,
        /// The second place.
        second: String,
    },
    /// Two toolkits share a name.
    #[non_exhaustive]
    #[error("two toolkits are named '{name}'")]
    Duplicate {
        /// The name.
        name: String,
    },
    /// The toolkit needs a policy that serves it.
    #[non_exhaustive]
    #[error(
        "toolkit '{name}' needs its policy; use AgentBuilder::fs_tools(access), or wrap your policy in the toolkit's policy (for fs: fs_tools::AllowListPolicy::with_fallback)"
    )]
    PolicyMissing {
        /// The toolkit.
        name: String,
    },
}

/// One entry of the session's loaded set (D177). Data: it names a registered toolkit and grants nothing.
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::{LoadedToolkit, ToolkitName};
///
/// let entry = LoadedToolkit::new(ToolkitName::new("fs")?);
/// assert_eq!(entry.idle_turns, 0);
/// # Ok::<(), llm_discovery_agent_core::NameError>(())
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoadedToolkit {
    /// The toolkit.
    pub name: ToolkitName,
    /// Turns since the toolkit was last loaded or called; 0 means this turn.
    #[serde(default, deserialize_with = "clamped_idle_turns")]
    pub idle_turns: u32,
}

/// Reads `idle_turns` as a number of any size and clamps it to `u32::MAX`: a huge count is data from a file, and it
/// must not drop the entry.
fn clamped_idle_turns<'de, D>(deserializer: D) -> Result<u32, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let wide = u64::deserialize(deserializer)?;
    Ok(u32::try_from(wide).unwrap_or(u32::MAX))
}

impl LoadedToolkit {
    /// An entry loaded this turn.
    #[must_use]
    pub fn new(name: ToolkitName) -> Self {
        Self {
            name,
            idle_turns: 0,
        }
    }
}

/// How a toolkit came to be loaded.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum LoadVia {
    /// The model called the loader.
    Model,
    /// A loaded skill needs one of its tools (D185).
    #[non_exhaustive]
    Skill {
        /// The skill.
        skill: SkillName,
    },
    /// From the session's record, or the turn input's seed.
    Restored,
    /// `ToolkitConfig::preload`.
    Preload,
}

/// Why a toolkit left the loaded set at a turn boundary (D178).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnloadReason {
    /// The cap was reached and this was the least recently used.
    Evicted,
}

/// Why a saved toolkit was removed from the loaded set at restore (D270). For the app only, never the model.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolkitDropReason {
    /// No longer registered with this agent.
    Unregistered,
    /// `toolkit_visible` is false, or none of its tools is visible.
    Hidden,
    /// A `with_load_approval` toolkit with no live `agent/toolkit/<name>` grant (OD-19).
    NeedsApproval,
}

/// Why a saved toolkit is kept in the snapshot but not offered this turn (BE-M5, D261).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DormantReason {
    /// `RunOverrides.toolkits` narrowed it out of this turn.
    Narrowed,
    /// It does not fit this turn's schema budget (for example after a switch to a smaller model).
    OverBudget,
}

/// The schema cost of one toolkit for the agent's default slot (UX-H5, D257).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolkitCost {
    /// The toolkit.
    pub name: ToolkitName,
    /// Its specs, counted as the schema budget counts them.
    pub tokens: u64,
    /// The effective budget left after the base and meta tools, `None` when the window is not known. It is one
    /// figure shared by every toolkit, not reduced by the toolkits before it: a caller that preloads several
    /// compares the sum of their `tokens` with it.
    pub room: Option<u64>,
}

impl ToolkitCost {
    /// A cost.
    pub(crate) fn new(name: ToolkitName, tokens: u64, room: Option<u64>) -> Self {
        Self { name, tokens, room }
    }
}

#[cfg(test)]
mod rows {
    use super::*;
    use crate::ids::NameKind;

    // K01: the `ToolkitName` table.
    #[test]
    fn k01_toolkit_names() {
        for ok in ["fs", "git-2", "a_b", &"a".repeat(32)] {
            assert!(ToolkitName::new(ok).is_ok(), "{ok:?}");
        }
        let too_long = "a".repeat(33);
        for bad in ["Fs", "-a", "1a", too_long.as_str(), "a b", "\u{e9}", ""] {
            let error = ToolkitName::new(bad).unwrap_err();
            assert_eq!(error.kind, NameKind::Toolkit, "{bad:?}");
            assert!(serde_json::from_str::<ToolkitName>(&format!("{bad:?}")).is_err());
        }
        let name = ToolkitName::new("fs").unwrap();
        assert_eq!(name.to_string(), "fs");
        assert_eq!(serde_json::to_string(&name).unwrap(), "\"fs\"");
        assert_eq!(NameKind::Toolkit.to_string(), "toolkit");
    }

    // K04: a toolkit is code, not data.
    #[test]
    fn k04_a_toolkit_is_neither_serialize_nor_deserialize() {
        static_assertions::assert_not_impl_any!(Toolkit<()>: Serialize, serde::de::DeserializeOwned);
        static_assertions::assert_impl_all!(Toolkit<()>: Send, Sync, Clone);
    }

    // K10: a toolkit carries its turn-start hook through a clone, and has none unless one is set.
    #[test]
    fn k10_a_toolkit_carries_its_turn_start_hook() {
        let plain = Toolkit::<()>::named("git", "d").unwrap();
        assert!(plain.turn_start_hook().is_none());
        let hook: crate::agent::TurnStartHook = Arc::new(|_| Ok(()));
        let kit = plain.with_turn_start(hook);
        assert!(kit.turn_start_hook().is_some());
        assert!(kit.clone().turn_start_hook().is_some());
    }

    // K09: `named` builds from text.
    #[test]
    fn k09_named_builds_from_text() {
        let kit = Toolkit::<()>::named("git", "d").unwrap();
        assert_eq!(kit.name().as_str(), "git");
        assert_eq!(
            Toolkit::<()>::named("Git", "d").unwrap_err().kind,
            NameKind::Toolkit
        );
    }

    #[test]
    fn info_and_debug_show_metadata_and_never_the_tools() {
        let kit = Toolkit::<()>::named("git", "Read the repository")
            .unwrap()
            .with_tags(vec!["vcs".into()])
            .with_guide("use it")
            .with_load_approval(true)
            .with_requires_policy(true);
        let info = kit.info();
        assert_eq!(info.description, "Read the repository");
        assert_eq!(info.tags, ["vcs"]);
        assert_eq!(info.guide.as_deref(), Some("use it"));
        assert!(info.load_approval && info.requires_policy);
        assert!(info.tools.is_empty());
        assert!(format!("{kit:?}").contains("git"));
        assert_eq!(kit.clone().name(), kit.name());
    }

    #[test]
    fn loaded_toolkit_data_round_trips_and_decodes_without_idle_turns() {
        let entry: LoadedToolkit = serde_json::from_str(r#"{"name":"fs"}"#).unwrap();
        assert_eq!(entry, LoadedToolkit::new(ToolkitName::new("fs").unwrap()));
        let via = serde_json::to_string(&LoadVia::Preload).unwrap();
        assert_eq!(via, r#"{"type":"preload"}"#);
        assert_eq!(
            serde_json::to_string(&ToolkitDropReason::NeedsApproval).unwrap(),
            "\"needs_approval\""
        );
    }
}
