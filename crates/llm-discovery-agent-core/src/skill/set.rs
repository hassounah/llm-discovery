//! `SkillSet`: in-memory skills sorted by name, with one trust level for the whole set (D67, D95).
//! `required_tools` and `validate_against` are the D97 build check.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::Arc;

use super::{ListedSkill, Skill, SkillConfig, SkillError, SkillName, SkillSource, SkillTrust};
use crate::ids::{BoxFuture, ToolName};
use crate::tool::ToolSet;

/// In-memory skills, sorted by name, with one trust level for the set. A new set is `Untrusted`. `Debug` shows
/// names and trust only.
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::{Skill, SkillName, SkillSet, SkillTrust};
///
/// let set = SkillSet::new()
///     .with_trust(SkillTrust::Trusted)
///     .with(Skill::new(SkillName::new("forecast")?, "Weather", "Call `weather`."))?;
/// assert_eq!(set.len(), 1);
/// assert_eq!(set.trust(), SkillTrust::Trusted);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Default)]
pub struct SkillSet {
    skills: BTreeMap<SkillName, Arc<Skill>>,
    trust: SkillTrust,
}

impl SkillSet {
    /// An empty, untrusted set.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the trust of the whole set. Set it before adding skills: `with` validates at the set's trust.
    #[must_use]
    pub fn with_trust(mut self, trust: SkillTrust) -> Self {
        self.trust = trust;
        self
    }

    /// Adds a skill after validating it at the set's trust. A repeated name is `Duplicate`.
    pub fn with(mut self, skill: Skill) -> Result<Self, SkillError> {
        skill.validate(self.trust, &SkillConfig::default())?;
        if self.skills.contains_key(&skill.name) {
            return Err(SkillError::duplicate(&skill.name));
        }
        self.skills.insert(skill.name.clone(), Arc::new(skill));
        Ok(self)
    }

    /// Adds every skill of `other`. Both sets must have the same trust; a repeated name is `Duplicate`.
    pub fn merge(mut self, other: SkillSet) -> Result<Self, SkillError> {
        if self.trust != other.trust {
            return Err(SkillError::TrustMismatch);
        }
        for (name, skill) in other.skills {
            if self.skills.contains_key(&name) {
                return Err(SkillError::duplicate(&name));
            }
            self.skills.insert(name, skill);
        }
        Ok(self)
    }

    /// The skill named `name`.
    #[must_use]
    pub fn get(&self, name: &SkillName) -> Option<&Arc<Skill>> {
        self.skills.get(name)
    }

    /// The skills in name order.
    pub fn iter(&self) -> impl Iterator<Item = &Arc<Skill>> {
        self.skills.values()
    }

    /// The number of skills.
    #[must_use]
    pub fn len(&self) -> usize {
        self.skills.len()
    }

    /// Whether the set is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.skills.is_empty()
    }

    /// The trust of the whole set.
    #[must_use]
    pub fn trust(&self) -> SkillTrust {
        self.trust
    }

    /// Every tool some skill of the set requires, once each, in name order (D97).
    #[must_use]
    pub fn required_tools(&self) -> Vec<ToolName> {
        let names: BTreeSet<&ToolName> = self
            .skills
            .values()
            .flat_map(|skill| skill.required_tools.iter())
            .collect();
        names.into_iter().cloned().collect()
    }

    /// Checks that every required tool is registered on `tools`, either directly or under a source prefix that
    /// is registered (D97). The tools of a source are only known at run time, so a name under a registered
    /// prefix passes here and is checked when the source lists.
    ///
    /// # Errors
    ///
    /// The first skill (in name order) with the first of its required tools that nothing provides.
    pub(crate) fn validate_against<C>(
        &self,
        tools: &ToolSet<C>,
        toolkit_tools: &std::collections::HashSet<String>,
    ) -> Result<(), (SkillName, ToolName)> {
        for skill in self.skills.values() {
            for tool in &skill.required_tools {
                // a tool of a registered toolkit counts: loading the skill loads the toolkit (D185)
                if !tools.provides(tool.as_str()) && !toolkit_tools.contains(tool.as_str()) {
                    return Err((skill.name.clone(), tool.clone()));
                }
            }
        }
        Ok(())
    }
}

impl fmt::Debug for SkillSet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SkillSet")
            .field(
                "names",
                &self
                    .skills
                    .keys()
                    .map(SkillName::as_str)
                    .collect::<Vec<_>>(),
            )
            .field("trust", &self.trust)
            .finish()
    }
}

impl SkillSource for SkillSet {
    fn list(&self) -> BoxFuture<'_, Result<Vec<ListedSkill>, SkillError>> {
        let listed = self
            .skills
            .values()
            .map(|skill| ListedSkill {
                skill: skill.clone(),
                trust: self.trust,
            })
            .collect();
        Box::pin(std::future::ready(Ok(listed)))
    }
}

#[cfg(test)]
mod tests {
    use llm_discovery_client::{ToolOutput, ToolSpec};

    use super::*;
    use crate::tool::FnTool;

    fn skill(name: &str) -> Skill {
        Skill::new(
            SkillName::new(name).unwrap(),
            "description",
            "BODY-CANARY-7731",
        )
    }

    #[test]
    fn a_new_set_is_untrusted_and_sorted() {
        let set = SkillSet::new()
            .with(skill("b"))
            .unwrap()
            .with(skill("a"))
            .unwrap();
        assert_eq!(set.trust(), SkillTrust::Untrusted);
        assert_eq!(
            set.iter().map(|s| s.name.as_str()).collect::<Vec<_>>(),
            ["a", "b"]
        );
        assert_eq!(set.len(), 2);
        assert!(!set.is_empty());
        assert!(set.get(&SkillName::new("a").unwrap()).is_some());
        assert!(set.get(&SkillName::new("z").unwrap()).is_none());
        assert!(SkillSet::new().is_empty());
    }

    #[test]
    fn duplicates_are_rejected() {
        let error = SkillSet::new()
            .with(skill("a"))
            .unwrap()
            .with(skill("a"))
            .unwrap_err();
        assert!(matches!(error, SkillError::Duplicate { ref name } if name == "a"));
    }

    #[test]
    fn with_validates_at_the_sets_trust() {
        let big = Skill::new(SkillName::new("big").unwrap(), "d", "x".repeat(20_000));
        assert!(SkillSet::new().with(big.clone()).is_err());
        assert!(
            SkillSet::new()
                .with_trust(SkillTrust::Trusted)
                .with(big)
                .is_ok()
        );
        assert!(
            SkillSet::new()
                .with(Skill::new(SkillName::new("s").unwrap(), "", "b"))
                .is_err()
        );
    }

    #[test]
    fn merge_works_for_equal_trust_and_rejects_the_rest() {
        let a = SkillSet::new().with(skill("a")).unwrap();
        let b = SkillSet::new().with(skill("b")).unwrap();
        assert_eq!(a.clone().merge(b).unwrap().len(), 2);
        let dup = SkillSet::new().with(skill("a")).unwrap();
        assert!(matches!(
            a.clone().merge(dup),
            Err(SkillError::Duplicate { .. })
        ));
        let trusted = SkillSet::new()
            .with_trust(SkillTrust::Trusted)
            .with(skill("t"))
            .unwrap();
        assert_eq!(a.merge(trusted).unwrap_err(), SkillError::TrustMismatch);
    }

    #[test]
    fn validate_against_names_the_first_missing_pair_in_skill_then_requirement_order() {
        let tool = |name: &str| {
            FnTool::<()>::new(
                ToolSpec::new(name, "d", serde_json::json!({"type": "object"})),
                |_: serde_json::Value, _cx| async { Ok(ToolOutput::text("ok")) },
            )
        };
        let needing = |name: &str, tools: &[&str]| {
            skill(name)
                .with_required_tools(tools.iter().map(|t| ToolName::new(*t).unwrap()).collect())
        };
        let set = SkillSet::new()
            .with(needing("b-skill", &["q"]))
            .unwrap()
            .with(needing("a-skill", &["z", "m"]))
            .unwrap();
        let only_m = ToolSet::<()>::new().with(tool("m"));
        let none = std::collections::HashSet::new();
        let (skill_name, tool_name) = set.validate_against(&only_m, &none).unwrap_err();
        assert_eq!((skill_name.as_str(), tool_name.as_str()), ("a-skill", "z"));
        let m_and_z = ToolSet::<()>::new().with(tool("m")).with(tool("z"));
        let (skill_name, tool_name) = set.validate_against(&m_and_z, &none).unwrap_err();
        assert_eq!((skill_name.as_str(), tool_name.as_str()), ("b-skill", "q"));
        // a tool of a registered toolkit counts as provided (K06)
        let kit_tools = std::collections::HashSet::from(["q".to_owned()]);
        assert!(set.validate_against(&m_and_z, &kit_tools).is_ok());
        let all = m_and_z.with(tool("q"));
        assert!(set.validate_against(&all, &none).is_ok());
    }

    #[test]
    fn debug_shows_names_and_trust_but_no_body() {
        let set = SkillSet::new().with(skill("a")).unwrap();
        let shown = format!("{set:?}");
        assert!(shown.contains("\"a\"") && shown.contains("Untrusted"));
        assert!(!shown.contains("BODY-CANARY-7731"));
    }

    #[tokio::test]
    async fn as_a_source_it_lists_with_the_sets_trust() {
        let set = SkillSet::new()
            .with_trust(SkillTrust::Trusted)
            .with(skill("a"))
            .unwrap();
        let listed = set.list().await.unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].trust, SkillTrust::Trusted);
        let shared: Arc<dyn SkillSource> = Arc::new(set);
        assert_eq!(shared.list().await.unwrap().len(), 1);
    }
}
