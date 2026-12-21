//! Skills (TRD 4.15, D66-D76, D95-D97): named instruction bundles with validated metadata, and trust that only
//! the app assigns.

mod catalogue;
mod load;
mod select;
mod set;

use std::fmt;
use std::sync::Arc;

use llm_discovery::sanitize_multiline;
use serde::{Deserialize, Serialize};

#[cfg(feature = "context")]
pub(crate) use catalogue::render_catalogue;
pub(crate) use catalogue::{
    SECTION as CATALOGUE_SECTION, add_entry, remove_entries, section_texts,
};
pub(crate) use load::{LoadSkillTool, SkillLoadGate, SkillRun, ToolkitLink, load_skill_spec};
pub(crate) use select::{Env as SelectEnv, entry_of, select as select_skills};
pub use select::{MatchTriggers, SelectAll};
pub use set::SkillSet;

use crate::agent::TurnContext;
use crate::context::SectionPriority;
use crate::error::echo;
use crate::ids::{BoxFuture, NameError, NameKind, ToolName};
use crate::run::TurnInput;

/// The most bytes a skill's description, triggers and body may hold together (Python's 64 KB file cap).
pub const MAX_SKILL_BYTES: usize = 65_536;

const MAX_NAME_BYTES: usize = 128;
const MAX_DESCRIPTION_BYTES: usize = 1024;
const MAX_UNTRUSTED_DESCRIPTION_BYTES: usize = 256;
const MAX_TRIGGERS: usize = 16;
const MAX_TRIGGER_BYTES: usize = 128;
const MAX_UNTRUSTED_TRIGGER_BYTES: usize = 64;
const NAME_RULE: &str =
    "start with a letter or digit, then use letters, digits, '_' and '-', at most 128 bytes";

/// The name of a skill: `^[A-Za-z0-9][A-Za-z0-9_-]*$`, at most 128 bytes.
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::SkillName;
///
/// assert!(SkillName::new("web-research").is_ok());
/// assert!(SkillName::new("-bad").is_err());
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct SkillName(String);

impl SkillName {
    /// Validates `name`.
    pub fn new(name: impl Into<String>) -> Result<Self, NameError> {
        let name = name.into();
        let bytes = name.as_bytes();
        let ok = !bytes.is_empty()
            && bytes.len() <= MAX_NAME_BYTES
            && bytes[0].is_ascii_alphanumeric()
            && bytes
                .iter()
                .all(|b| b.is_ascii_alphanumeric() || *b == b'_' || *b == b'-');
        if ok {
            Ok(Self(name))
        } else {
            Err(NameError::new(NameKind::Skill, &name, NAME_RULE))
        }
    }

    /// The name as text.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for SkillName {
    type Error = NameError;
    fn try_from(value: String) -> Result<Self, NameError> {
        Self::new(value)
    }
}

impl From<SkillName> for String {
    fn from(name: SkillName) -> String {
        name.0
    }
}

impl fmt::Display for SkillName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Whether a skill's content comes from the app itself. Set by the app, never by skill content; the default is
/// `Untrusted` (D95). Deliberately not deserializable: trust is never data.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SkillTrust {
    /// Content users or third parties can write.
    #[default]
    Untrusted,
    /// The app's own instructions.
    Trusted,
}

/// What a skill's description, triggers or body got wrong, and what to do about it. Names in `Display` are
/// sanitized and capped.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SkillError {
    /// The name broke its rule.
    #[error(transparent)]
    Name(#[from] NameError),
    /// The description is empty, too long or holds control characters.
    #[non_exhaustive]
    #[error(
        "skill '{name}': the description must be 1 to {limit} bytes with no control or format characters; shorten or clean it"
    )]
    Description {
        /// The skill.
        name: String,
        /// The limit for its trust level.
        limit: usize,
    },
    /// Too many triggers, or a bad trigger.
    #[non_exhaustive]
    #[error(
        "skill '{name}': use at most 16 triggers of 1 to {limit} bytes each, with no control or format characters"
    )]
    Triggers {
        /// The skill.
        name: String,
        /// The per-trigger limit for its trust level.
        limit: usize,
    },
    /// The skill is over its size limit.
    #[non_exhaustive]
    #[error(
        "skill '{name}' is {bytes} bytes; the limit is {limit}; shorten the body or split the skill"
    )]
    TooLarge {
        /// The skill.
        name: String,
        /// Its size.
        bytes: usize,
        /// The limit for its trust level.
        limit: usize,
    },
    /// Two skills share a name.
    #[non_exhaustive]
    #[error("two skills are named '{name}'; rename one of them")]
    Duplicate {
        /// The shared name.
        name: String,
    },
    /// A required tool is not registered.
    #[non_exhaustive]
    #[error(
        "skill '{name}' needs tool '{tool}', which is not registered; register the tool or remove it from the skill's tools"
    )]
    MissingTool {
        /// The skill.
        name: String,
        /// The missing tool.
        tool: String,
    },
    /// Sets of different trust cannot be merged.
    #[non_exhaustive]
    #[error(
        "skill sets with different trust cannot be merged; give both sets the same trust with `with_trust`"
    )]
    TrustMismatch,
    /// A skill source failed.
    #[non_exhaustive]
    #[error("the skill source failed: {reason}")]
    Source {
        /// What happened.
        reason: String,
    },
}

/// The kind of a [`SkillError`], with no free text: what `obs.rs` may log of a rejected skill.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SkillErrorCode {
    Name,
    Description,
    Triggers,
    TooLarge,
    Other,
}

impl SkillErrorCode {
    /// The fixed word for the log.
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Name => "name",
            Self::Description => "description",
            Self::Triggers => "triggers",
            Self::TooLarge => "too_large",
            Self::Other => "other",
        }
    }
}

impl SkillError {
    /// The kind of the error, with none of its text, for the log (D105).
    pub(crate) fn code(&self) -> SkillErrorCode {
        match self {
            Self::Name(_) => SkillErrorCode::Name,
            Self::Description { .. } => SkillErrorCode::Description,
            Self::Triggers { .. } => SkillErrorCode::Triggers,
            Self::TooLarge { .. } => SkillErrorCode::TooLarge,
            _ => SkillErrorCode::Other,
        }
    }

    fn description(name: &SkillName, limit: usize) -> Self {
        Self::Description {
            name: echo(name.as_str()),
            limit,
        }
    }

    fn triggers(name: &SkillName, limit: usize) -> Self {
        Self::Triggers {
            name: echo(name.as_str()),
            limit,
        }
    }

    /// A duplicate-name error for `name`.
    #[must_use]
    pub fn duplicate(name: &SkillName) -> Self {
        Self::Duplicate {
            name: echo(name.as_str()),
        }
    }

    /// A missing-tool error for `skill` needing `tool`.
    #[must_use]
    pub fn missing_tool(skill: &SkillName, tool: &str) -> Self {
        Self::MissingTool {
            name: echo(skill.as_str()),
            tool: echo(tool),
        }
    }

    /// A failed-source error; the reason is sanitized and capped.
    #[must_use]
    pub fn source(reason: &str) -> Self {
        Self::Source {
            reason: echo(reason),
        }
    }
}

/// True when `text` holds a `Cc`, `Cf`, `Zl` or `Zp` character, which a skill's metadata must not.
pub(crate) fn has_bad_char(text: &str) -> bool {
    let mut buffer = [0_u8; 4];
    text.chars()
        .any(|c| c.is_control() || sanitize_multiline(c.encode_utf8(&mut buffer)).is_empty())
}

/// A skill: validated metadata plus an instruction body. `Debug` shows the name, the metadata and the body's
/// length, never the body (D105).
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::{Skill, SkillName, SkillTrust, SkillConfig};
///
/// let skill = Skill::new(SkillName::new("forecast")?, "Answer weather questions", "Call `weather` once.")
///     .with_triggers(vec!["weather".into()])
///     .with_always_loaded(true);
/// skill.validate(SkillTrust::Trusted, &SkillConfig::default())?;
/// assert!(!format!("{skill:?}").contains("Call `weather`"));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[non_exhaustive]
#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "SkillDef")]
pub struct Skill {
    /// The name.
    pub name: SkillName,
    /// What the skill is for: 1 to 1024 bytes (untrusted: 256), no `Cc`, `Cf`, `Zl` or `Zp`.
    pub description: String,
    /// Words that make the skill relevant: at most 16, each 1 to 128 bytes (untrusted: 64).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub triggers: Vec<String>,
    /// Tools the skill needs.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub required_tools: Vec<ToolName>,
    /// The instructions.
    pub body: String,
    /// Whether a trusted skill's body goes straight into the system prompt.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub always_loaded: bool,
}

impl Skill {
    /// A skill. Validation happens later, in [`Skill::validate`] (D66).
    pub fn new(name: SkillName, description: impl Into<String>, body: impl Into<String>) -> Self {
        Self {
            name,
            description: description.into(),
            triggers: Vec::new(),
            required_tools: Vec::new(),
            body: body.into(),
            always_loaded: false,
        }
    }

    /// Sets the triggers.
    #[must_use]
    pub fn with_triggers(mut self, triggers: Vec<String>) -> Self {
        self.triggers = triggers;
        self
    }

    /// Sets the required tools.
    #[must_use]
    pub fn with_required_tools(mut self, tools: Vec<ToolName>) -> Self {
        self.required_tools = tools;
        self
    }

    /// Sets whether a trusted skill is always loaded.
    #[must_use]
    pub fn with_always_loaded(mut self, yes: bool) -> Self {
        self.always_loaded = yes;
        self
    }

    /// The bytes the description, triggers and body hold together.
    #[must_use]
    pub fn size_bytes(&self) -> usize {
        self.description.len()
            + self.triggers.iter().map(String::len).sum::<usize>()
            + self.body.len()
    }

    /// Checks the D66 limits and, for an untrusted skill, the lower D96 limits. Re-run when a source lists the
    /// skill (D67).
    pub fn validate(&self, trust: SkillTrust, config: &SkillConfig) -> Result<(), SkillError> {
        let untrusted = trust == SkillTrust::Untrusted;
        let description_limit = if untrusted {
            MAX_UNTRUSTED_DESCRIPTION_BYTES
        } else {
            MAX_DESCRIPTION_BYTES
        };
        if self.description.is_empty()
            || self.description.len() > description_limit
            || has_bad_char(&self.description)
        {
            return Err(SkillError::description(&self.name, description_limit));
        }
        let trigger_limit = if untrusted {
            MAX_UNTRUSTED_TRIGGER_BYTES
        } else {
            MAX_TRIGGER_BYTES
        };
        let triggers_ok = self.triggers.len() <= MAX_TRIGGERS
            && self
                .triggers
                .iter()
                .all(|t| !t.is_empty() && t.len() <= trigger_limit && !has_bad_char(t));
        if !triggers_ok {
            return Err(SkillError::triggers(&self.name, trigger_limit));
        }
        let size_limit = if untrusted {
            usize::try_from(config.untrusted_max_bytes)
                .unwrap_or(MAX_SKILL_BYTES)
                .min(MAX_SKILL_BYTES)
        } else {
            MAX_SKILL_BYTES
        };
        let bytes = self.size_bytes();
        if bytes > size_limit {
            return Err(SkillError::TooLarge {
                name: echo(self.name.as_str()),
                bytes,
                limit: size_limit,
            });
        }
        Ok(())
    }
}

impl fmt::Debug for Skill {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Skill")
            .field("name", &self.name)
            .field("description", &self.description)
            .field("triggers", &self.triggers)
            .field("required_tools", &self.required_tools)
            .field("always_loaded", &self.always_loaded)
            .field("body_bytes", &self.body.len())
            .finish()
    }
}

/// The wire shape of a [`Skill`]. It denies unknown keys, so a skill file that says `"trust": "trusted"` is
/// refused (D95).
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SkillDef {
    name: SkillName,
    description: String,
    #[serde(default)]
    triggers: Vec<String>,
    #[serde(default)]
    required_tools: Vec<ToolName>,
    body: String,
    #[serde(default)]
    always_loaded: bool,
}

impl TryFrom<SkillDef> for Skill {
    type Error = SkillError;

    /// Validates at the trusted limits; the stricter untrusted limits apply when the skill is listed.
    fn try_from(def: SkillDef) -> Result<Self, SkillError> {
        let skill = Self {
            name: def.name,
            description: def.description,
            triggers: def.triggers,
            required_tools: def.required_tools,
            body: def.body,
            always_loaded: def.always_loaded,
        };
        skill.validate(SkillTrust::Trusted, &SkillConfig::default())?;
        Ok(skill)
    }
}

/// A skill as a source lists it, with the trust the app assigned (D95). `new` is `Untrusted`.
///
/// # Example
///
/// ```
/// use std::sync::Arc;
/// use llm_discovery_agent_core::{ListedSkill, Skill, SkillName, SkillTrust};
///
/// let skill = Arc::new(Skill::new(SkillName::new("s")?, "d", "b"));
/// assert_eq!(ListedSkill::new(skill.clone()).trust, SkillTrust::Untrusted);
/// assert_eq!(ListedSkill::trusted(skill).trust, SkillTrust::Trusted);
/// # Ok::<(), llm_discovery_agent_core::NameError>(())
/// ```
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct ListedSkill {
    /// The skill.
    pub skill: Arc<Skill>,
    /// The trust the source assigned.
    pub trust: SkillTrust,
}

impl ListedSkill {
    /// An untrusted skill.
    #[must_use]
    pub fn new(skill: Arc<Skill>) -> Self {
        Self {
            skill,
            trust: SkillTrust::Untrusted,
        }
    }

    /// A trusted skill: the explicit opt-in.
    #[must_use]
    pub fn trusted(skill: Arc<Skill>) -> Self {
        Self {
            skill,
            trust: SkillTrust::Trusted,
        }
    }
}

/// Where skills come from. Listed once per turn (D67). The source is app code and assigns trust; content that
/// users can write must be listed as `Untrusted`.
pub trait SkillSource: Send + Sync {
    /// The skills for this turn.
    fn list(&self) -> BoxFuture<'_, Result<Vec<ListedSkill>, SkillError>>;
}

impl<T: SkillSource + ?Sized> SkillSource for Arc<T> {
    fn list(&self) -> BoxFuture<'_, Result<Vec<ListedSkill>, SkillError>> {
        (**self).list()
    }
}

/// Picks this run's skills from the policy-visible candidates, best first. Must return a subset (D68).
/// Relevance, not authorization: `ToolPolicy::skill_visible` decides what may be seen (D74).
pub trait SkillSelector<C = ()>: Send + Sync {
    /// The names to catalogue, best first.
    fn select<'a>(
        &'a self,
        candidates: &'a [ListedSkill],
        input: &'a TurnInput,
        cx: &'a TurnContext<C>,
    ) -> BoxFuture<'a, Vec<SkillName>>;
}

impl<C, T: SkillSelector<C> + ?Sized> SkillSelector<C> for Arc<T> {
    fn select<'a>(
        &'a self,
        candidates: &'a [ListedSkill],
        input: &'a TurnInput,
        cx: &'a TurnContext<C>,
    ) -> BoxFuture<'a, Vec<SkillName>> {
        (**self).select(candidates, input, cx)
    }
}

/// Skill options (D69-D72, D96). Hand-written defaults (D91).
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::{SkillConfig, ToolGating};
///
/// let config: SkillConfig = serde_json::from_str("{}")?;
/// assert_eq!(config.tool_name.as_str(), "load_skill");
/// assert_eq!(config.gating, ToolGating::Open);
/// # Ok::<(), serde_json::Error>(())
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SkillConfig {
    /// The name of the built-in tool that loads a skill: `load_skill`.
    pub tool_name: ToolName,
    /// The priority of the catalogue section: high.
    pub catalogue_priority: SectionPriority,
    /// The priority of an always-loaded body: high.
    pub always_priority: SectionPriority,
    /// The catalogue's token budget: 1024.
    pub catalogue_budget: u64,
    /// The most catalogue entries: 64.
    pub max_catalogue_entries: u32,
    /// Descriptions are cut to this many characters under pressure: 120.
    pub description_trim_chars: u32,
    /// The size cap of an untrusted skill: 16,384 bytes (D96).
    pub untrusted_max_bytes: u32,
    /// Which tools are offered: open.
    pub gating: ToolGating,
}

impl SkillConfig {
    /// The default options.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the loader tool's name.
    #[must_use]
    pub fn with_tool_name(mut self, name: ToolName) -> Self {
        self.tool_name = name;
        self
    }

    /// Sets the catalogue section priority.
    #[must_use]
    pub fn with_catalogue_priority(mut self, p: SectionPriority) -> Self {
        self.catalogue_priority = p;
        self
    }

    /// Sets the always-loaded section priority.
    #[must_use]
    pub fn with_always_priority(mut self, p: SectionPriority) -> Self {
        self.always_priority = p;
        self
    }

    /// Sets the catalogue's token budget.
    #[must_use]
    pub fn with_catalogue_budget(mut self, tokens: u64) -> Self {
        self.catalogue_budget = tokens;
        self
    }

    /// Sets the most catalogue entries.
    #[must_use]
    pub fn with_max_catalogue_entries(mut self, n: u32) -> Self {
        self.max_catalogue_entries = n;
        self
    }

    /// Sets the description trim length.
    #[must_use]
    pub fn with_description_trim_chars(mut self, n: u32) -> Self {
        self.description_trim_chars = n;
        self
    }

    /// Sets the untrusted size cap.
    #[must_use]
    pub fn with_untrusted_max_bytes(mut self, n: u32) -> Self {
        self.untrusted_max_bytes = n;
        self
    }

    /// Sets the gating mode.
    #[must_use]
    pub fn with_gating(mut self, g: ToolGating) -> Self {
        self.gating = g;
        self
    }
}

impl Default for SkillConfig {
    fn default() -> Self {
        Self {
            tool_name: ToolName::new("load_skill")
                .unwrap_or_else(|_| unreachable!("a constant valid name")),
            catalogue_priority: SectionPriority::High,
            always_priority: SectionPriority::High,
            catalogue_budget: 1024,
            max_catalogue_entries: 64,
            description_trim_chars: 120,
            untrusted_max_bytes: 16_384,
            gating: ToolGating::Open,
        }
    }
}

/// Which tools a step offers, given the skills (D72).
///
/// `SkillScoped` is focus, not authorization: any catalogued skill can be activated by the model, including by
/// an injected instruction. The boundary is what is catalogued (`ToolPolicy::skill_visible`) and
/// `ToolPolicy::check`, which every call still passes.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ToolGating {
    /// Every visible tool is offered (Python parity).
    #[default]
    Open,
    /// Only `base`, the loader and the active skills' tools are offered.
    #[non_exhaustive]
    SkillScoped {
        /// Tools that are always offered.
        base: Vec<ToolName>,
    },
}

impl ToolGating {
    /// Skill-scoped gating with these base tools.
    #[must_use]
    pub fn skill_scoped(base: Vec<ToolName>) -> Self {
        Self::SkillScoped { base }
    }
}

/// One line of the skill catalogue.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CatalogueEntry {
    /// The skill.
    pub name: SkillName,
    /// Its description.
    pub description: String,
    /// Its triggers.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub triggers: Vec<String>,
    /// Whether the entry is rendered inside the catalogue fence (D96).
    #[serde(default)]
    pub untrusted: bool,
}

impl CatalogueEntry {
    /// An entry with no triggers, trusted.
    pub fn new(name: SkillName, description: impl Into<String>) -> Self {
        Self {
            name,
            description: description.into(),
            triggers: Vec::new(),
            untrusted: false,
        }
    }

    /// Sets the triggers.
    #[must_use]
    pub fn with_triggers(mut self, triggers: Vec<String>) -> Self {
        self.triggers = triggers;
        self
    }

    /// Sets whether the entry is untrusted.
    #[must_use]
    pub fn with_untrusted(mut self, yes: bool) -> Self {
        self.untrusted = yes;
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn skill(description: &str, body: &str) -> Skill {
        Skill::new(SkillName::new("s").unwrap(), description, body)
    }

    fn cfg() -> SkillConfig {
        SkillConfig::default()
    }

    #[test]
    fn skill_name_regex_table() {
        let ok = [
            "a",
            "A",
            "0",
            "web-research",
            "a_b",
            "9lives",
            &"a".repeat(128),
        ];
        for name in ok {
            assert!(SkillName::new(name).is_ok(), "{name}");
        }
        let bad = [
            "",
            "-a",
            "_a",
            "a b",
            "a/b",
            "a.b",
            "\u{e9}",
            "a\n",
            &"a".repeat(129),
        ];
        for name in bad {
            let error = SkillName::new(name).unwrap_err();
            assert_eq!(error.kind, NameKind::Skill, "{name:?}");
            assert!(serde_json::from_value::<SkillName>(json!(name)).is_err());
        }
    }

    #[test]
    fn size_limit_is_exact() {
        let at = skill("d", &"x".repeat(MAX_SKILL_BYTES - 1));
        assert_eq!(at.size_bytes(), 65_536);
        assert!(at.validate(SkillTrust::Trusted, &cfg()).is_ok());
        let over = skill("d", &"x".repeat(MAX_SKILL_BYTES));
        assert_eq!(over.size_bytes(), 65_537);
        assert!(matches!(
            over.validate(SkillTrust::Trusted, &cfg()),
            Err(SkillError::TooLarge {
                bytes: 65_537,
                limit: 65_536,
                ..
            })
        ));
    }

    #[test]
    fn untrusted_size_cap_comes_from_config_and_is_at_most_the_max() {
        let body = "x".repeat(20_000);
        let s = skill("d", &body);
        assert!(matches!(
            s.validate(SkillTrust::Untrusted, &cfg()),
            Err(SkillError::TooLarge { limit: 16_384, .. })
        ));
        assert!(s.validate(SkillTrust::Trusted, &cfg()).is_ok());
        let loose = cfg().with_untrusted_max_bytes(u32::MAX);
        assert!(matches!(
            skill("d", &"x".repeat(70_000)).validate(SkillTrust::Untrusted, &loose),
            Err(SkillError::TooLarge { limit: 65_536, .. })
        ));
        assert!(s.validate(SkillTrust::Untrusted, &loose).is_ok());
    }

    #[test]
    fn description_limits() {
        for len in [1, 1024] {
            assert!(
                skill(&"d".repeat(len), "b")
                    .validate(SkillTrust::Trusted, &cfg())
                    .is_ok()
            );
        }
        assert!(matches!(
            skill("", "b").validate(SkillTrust::Trusted, &cfg()),
            Err(SkillError::Description { limit: 1024, .. })
        ));
        assert!(
            skill(&"d".repeat(1025), "b")
                .validate(SkillTrust::Trusted, &cfg())
                .is_err()
        );
        assert!(
            skill(&"d".repeat(256), "b")
                .validate(SkillTrust::Untrusted, &cfg())
                .is_ok()
        );
        assert!(matches!(
            skill(&"d".repeat(257), "b").validate(SkillTrust::Untrusted, &cfg()),
            Err(SkillError::Description { limit: 256, .. })
        ));
    }

    #[test]
    fn trigger_limits() {
        let with = |t: Vec<String>| skill("d", "b").with_triggers(t);
        assert!(
            with(vec!["t".into(); 16])
                .validate(SkillTrust::Trusted, &cfg())
                .is_ok()
        );
        assert!(
            with(vec!["t".into(); 17])
                .validate(SkillTrust::Trusted, &cfg())
                .is_err()
        );
        assert!(
            with(vec!["t".repeat(128)])
                .validate(SkillTrust::Trusted, &cfg())
                .is_ok()
        );
        assert!(
            with(vec!["t".repeat(129)])
                .validate(SkillTrust::Trusted, &cfg())
                .is_err()
        );
        assert!(
            with(vec![String::new()])
                .validate(SkillTrust::Trusted, &cfg())
                .is_err()
        );
        assert!(
            with(vec!["t".repeat(64)])
                .validate(SkillTrust::Untrusted, &cfg())
                .is_ok()
        );
        assert!(matches!(
            with(vec!["t".repeat(65)]).validate(SkillTrust::Untrusted, &cfg()),
            Err(SkillError::Triggers { limit: 64, .. })
        ));
    }

    #[test]
    fn control_and_format_characters_are_rejected_never_repaired() {
        let bad = [
            "a\nb",
            "a\u{202e}b",
            "a\u{1b}[31m",
            "a\u{2028}b",
            "a\u{2029}b",
            "a\u{200b}b",
            "a\0b",
            "a\tb",
        ];
        for text in bad {
            assert!(
                skill(text, "b")
                    .validate(SkillTrust::Trusted, &cfg())
                    .is_err(),
                "{text:?}"
            );
            assert!(
                skill("d", "b")
                    .with_triggers(vec![text.to_owned()])
                    .validate(SkillTrust::Trusted, &cfg())
                    .is_err(),
                "{text:?}"
            );
        }
        assert!(
            skill("fine \u{e9} \u{4e16}", "multi\nline body")
                .validate(SkillTrust::Trusted, &cfg())
                .is_ok()
        );
    }

    #[test]
    fn serde_rejects_bad_input_and_a_trust_key() {
        let good = json!({"name": "s", "description": "d", "body": "b"});
        assert!(serde_json::from_value::<Skill>(good.clone()).is_ok());
        let mut with_trust = good.clone();
        with_trust["trust"] = json!("trusted");
        assert!(serde_json::from_value::<Skill>(with_trust).is_err());
        let mut bad_name = good.clone();
        bad_name["name"] = json!("-x");
        assert!(serde_json::from_value::<Skill>(bad_name).is_err());
        let mut bad_desc = good.clone();
        bad_desc["description"] = json!("");
        assert!(serde_json::from_value::<Skill>(bad_desc).is_err());
        let mut bad_tool = good;
        bad_tool["required_tools"] = json!(["bad tool"]);
        assert!(serde_json::from_value::<Skill>(bad_tool).is_err());
    }

    #[test]
    fn skill_round_trips() {
        let s = Skill::new(SkillName::new("forecast").unwrap(), "Weather", "body")
            .with_triggers(vec!["weather".into()])
            .with_required_tools(vec![ToolName::new("weather").unwrap()])
            .with_always_loaded(true);
        let json = serde_json::to_value(&s).unwrap();
        assert_eq!(json["always_loaded"], true);
        assert_eq!(serde_json::from_value::<Skill>(json).unwrap(), s);
        let plain = serde_json::to_value(skill("d", "b")).unwrap();
        assert!(plain.get("triggers").is_none() && plain.get("always_loaded").is_none());
    }

    #[test]
    fn debug_never_shows_the_body() {
        let canary = "CANARY-BODY-TEXT";
        let s = skill("d", canary);
        let shown = format!("{s:?}");
        assert!(!shown.contains(canary));
        assert!(shown.contains("body_bytes"));
        let listed = format!("{:?}", ListedSkill::new(Arc::new(s)));
        assert!(!listed.contains(canary));
    }

    #[test]
    fn listed_skill_trust() {
        let s = Arc::new(skill("d", "b"));
        assert_eq!(ListedSkill::new(s.clone()).trust, SkillTrust::Untrusted);
        assert_eq!(ListedSkill::trusted(s).trust, SkillTrust::Trusted);
        assert_eq!(SkillTrust::default(), SkillTrust::Untrusted);
        assert_eq!(
            serde_json::to_string(&SkillTrust::Trusted).unwrap(),
            "\"trusted\""
        );
    }

    #[test]
    fn skill_config_defaults() {
        let c = SkillConfig::default();
        assert_eq!(c.tool_name.as_str(), "load_skill");
        assert_eq!(c.gating, ToolGating::Open);
        assert_eq!(c.untrusted_max_bytes, 16_384);
        assert_eq!(c.catalogue_budget, 1024);
        assert_eq!(c.description_trim_chars, 120);
        assert_eq!(c.max_catalogue_entries, 64);
        assert_eq!(c.catalogue_priority, SectionPriority::High);
        assert_eq!(c.always_priority, SectionPriority::High);
        assert_eq!(serde_json::from_str::<SkillConfig>("{}").unwrap(), c);
        let scoped = ToolGating::skill_scoped(vec![ToolName::new("t").unwrap()]);
        let json = serde_json::to_string(&scoped).unwrap();
        assert_eq!(serde_json::from_str::<ToolGating>(&json).unwrap(), scoped);
    }

    #[test]
    fn skill_error_display_snapshots() {
        let name = SkillName::new("team-notes").unwrap();
        let errors: Vec<String> = vec![
            SkillError::from(SkillName::new("-bad").unwrap_err()).to_string(),
            SkillError::description(&name, 1024).to_string(),
            SkillError::triggers(&name, 128).to_string(),
            SkillError::TooLarge {
                name: "team-notes".to_owned(),
                bytes: 70_000,
                limit: 65_536,
            }
            .to_string(),
            SkillError::duplicate(&name).to_string(),
            SkillError::missing_tool(&name, "weather").to_string(),
            SkillError::TrustMismatch.to_string(),
            SkillError::source("the database is down").to_string(),
        ];
        insta::assert_json_snapshot!("skill_error_display", errors);
    }

    #[test]
    fn skill_error_echoes_hostile_names_sanitized() {
        let hostile = format!("{}\u{1b}[31m\n\u{202e}", "n".repeat(200));
        let shown = SkillError::missing_tool(&SkillName::new("s").unwrap(), &hostile).to_string();
        assert!(!shown.contains('\u{1b}') && !shown.contains('\n') && !shown.contains('\u{202e}'));
        assert!(shown.len() < 250);
    }

    #[test]
    fn catalogue_entry_builders() {
        let e = CatalogueEntry::new(SkillName::new("s").unwrap(), "d")
            .with_triggers(vec!["t".into()])
            .with_untrusted(true);
        let json = serde_json::to_string(&e).unwrap();
        assert_eq!(serde_json::from_str::<CatalogueEntry>(&json).unwrap(), e);
    }
}
