//! Policy, approval and hooks (TRD 4.9, D78, D79). Step 2.1 declares the data and the traits; the
//! approval flow in dispatch is step 2.3.

mod approval;
mod hook;

use std::sync::Arc;

pub use approval::{
    ApprovalConfig, ApprovalDecision, ApprovalRequest, Approver, ApproverFn, Decision, DenyReason,
    RepeatDenied,
};
pub use hook::{Checkpoint, Hook, HookAction};

use llm_discovery_client::{ToolCall, ToolSpec};
use serde::{Deserialize, Serialize};

use crate::agent::TurnContext;
use crate::ids::BoxFuture;
use crate::skill::{Skill, SkillTrust};
use crate::tool::ToolTraits;

/// What a policy says about one call. Ordered `Allow < Ask < Deny` (D78).
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::Verdict;
///
/// assert!(Verdict::Allow < Verdict::ask("write"));
/// assert!(Verdict::ask("write") < Verdict::deny("no"));
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Verdict {
    /// Run the call.
    Allow,
    /// Ask the approver first.
    #[non_exhaustive]
    Ask {
        /// Why.
        reason: String,
    },
    /// Refuse the call.
    #[non_exhaustive]
    Deny {
        /// Why.
        reason: String,
    },
}

impl Verdict {
    /// An `Ask`.
    #[must_use]
    pub fn ask(reason: impl Into<String>) -> Self {
        Self::Ask {
            reason: reason.into(),
        }
    }

    /// A `Deny`.
    #[must_use]
    pub fn deny(reason: impl Into<String>) -> Self {
        Self::Deny {
            reason: reason.into(),
        }
    }

    fn rank(&self) -> u8 {
        match self {
            Self::Allow => 0,
            Self::Ask { .. } => 1,
            Self::Deny { .. } => 2,
        }
    }

    /// The stricter of two verdicts; the first wins a tie.
    #[must_use]
    pub fn at_least(self, floor: Self) -> Self {
        if floor.rank() > self.rank() {
            floor
        } else {
            self
        }
    }
}

impl PartialOrd for Verdict {
    /// Orders by strictness. Two different verdicts of one kind (`ask("a")`, `ask("b")`) are unordered, so the
    /// ordering agrees with `==`.
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        match self.rank().cmp(&other.rank()) {
            std::cmp::Ordering::Equal if self != other => None,
            order => Some(order),
        }
    }
}

/// Decides what the model sees and may do.
pub trait ToolPolicy<C = ()>: Send + Sync {
    /// Whether the model is offered the tool this turn. Hidden tools are also refused at dispatch.
    fn visible(&self, spec: &ToolSpec, cx: &TurnContext<C>) -> bool {
        let _ = (spec, cx);
        true
    }

    /// The verdict for one call. For a tool marked `requires_approval`, the effective verdict is at least
    /// `Ask` (D78).
    fn check<'a>(
        &'a self,
        call: &'a ToolCall,
        spec: &'a ToolSpec,
        cx: &'a TurnContext<C>,
    ) -> BoxFuture<'a, Verdict>;

    /// Whether a skill may be catalogued this turn (D74). Its required tools must also pass `visible`.
    fn skill_visible(&self, skill: &Skill, trust: SkillTrust, cx: &TurnContext<C>) -> bool {
        let _ = (skill, trust, cx);
        true
    }

    /// Whether loading `skill` may unlock `tool` under `SkillScoped` gating (D96). Unlocking never skips
    /// `check` or approval.
    fn unlock_for_skill(
        &self,
        skill: &Skill,
        trust: SkillTrust,
        tool: &ToolSpec,
        traits: &ToolTraits,
        cx: &TurnContext<C>,
    ) -> bool {
        let _ = (skill, tool, traits, cx);
        trust == SkillTrust::Trusted
    }
}

impl<C, T: ToolPolicy<C> + ?Sized> ToolPolicy<C> for Arc<T> {
    fn visible(&self, spec: &ToolSpec, cx: &TurnContext<C>) -> bool {
        (**self).visible(spec, cx)
    }

    fn check<'a>(
        &'a self,
        call: &'a ToolCall,
        spec: &'a ToolSpec,
        cx: &'a TurnContext<C>,
    ) -> BoxFuture<'a, Verdict> {
        (**self).check(call, spec, cx)
    }

    fn skill_visible(&self, skill: &Skill, trust: SkillTrust, cx: &TurnContext<C>) -> bool {
        (**self).skill_visible(skill, trust, cx)
    }

    fn unlock_for_skill(
        &self,
        skill: &Skill,
        trust: SkillTrust,
        tool: &ToolSpec,
        traits: &ToolTraits,
        cx: &TurnContext<C>,
    ) -> bool {
        (**self).unlock_for_skill(skill, trust, tool, traits, cx)
    }
}

/// The default policy: every call is allowed (the approval floor of D78 still applies).
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::AllowAll;
///
/// let _policy = AllowAll;
/// ```
#[derive(Debug, Clone, Copy, Default)]
pub struct AllowAll;

impl<C> ToolPolicy<C> for AllowAll {
    fn check<'a>(
        &'a self,
        _call: &'a ToolCall,
        _spec: &'a ToolSpec,
        _cx: &'a TurnContext<C>,
    ) -> BoxFuture<'a, Verdict> {
        Box::pin(std::future::ready(Verdict::Allow))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::skill::ListedSkill;
    use crate::testing::{skill, turn_context};

    #[test]
    fn verdicts_are_ordered_allow_ask_deny() {
        assert!(Verdict::Allow < Verdict::ask("a"));
        assert!(Verdict::ask("a") < Verdict::deny("d"));
        assert!(Verdict::Allow < Verdict::deny("d"));
        // the ordering agrees with equality: two different asks are unordered, equal ones are equal
        assert_eq!(Verdict::ask("a").partial_cmp(&Verdict::ask("b")), None);
        assert_eq!(
            Verdict::ask("a").partial_cmp(&Verdict::ask("a")),
            Some(std::cmp::Ordering::Equal)
        );
        assert_eq!(Verdict::deny("a").partial_cmp(&Verdict::deny("b")), None);
        assert_eq!(
            Verdict::Allow.at_least(Verdict::ask("floor")),
            Verdict::ask("floor")
        );
        assert_eq!(
            Verdict::deny("d").at_least(Verdict::ask("floor")),
            Verdict::deny("d")
        );
        assert_eq!(
            Verdict::ask("mine").at_least(Verdict::ask("floor")),
            Verdict::ask("mine")
        );
    }

    #[test]
    fn verdicts_round_trip() {
        for verdict in [Verdict::Allow, Verdict::ask("why"), Verdict::deny("no")] {
            let json = serde_json::to_string(&verdict).unwrap();
            assert_eq!(serde_json::from_str::<Verdict>(&json).unwrap(), verdict);
        }
        assert_eq!(
            serde_json::to_string(&Verdict::ask("x")).unwrap(),
            r#"{"type":"ask","reason":"x"}"#
        );
    }

    #[tokio::test]
    async fn allow_all_allows_and_the_defaults_are_open() {
        let cx = turn_context(());
        let spec = ToolSpec::new("t", "d", serde_json::json!({"type": "object"}));
        let call = ToolCall::new("1", "t", serde_json::json!({}));
        let policy = AllowAll;
        assert_eq!(
            ToolPolicy::<()>::check(&policy, &call, &spec, &cx).await,
            Verdict::Allow
        );
        assert!(ToolPolicy::<()>::visible(&policy, &spec, &cx));
        let s: Skill = skill("s", "body");
        assert!(ToolPolicy::<()>::skill_visible(
            &policy,
            &s,
            SkillTrust::Untrusted,
            &cx
        ));
        let traits = ToolTraits::default();
        assert!(ToolPolicy::<()>::unlock_for_skill(
            &policy,
            &s,
            SkillTrust::Trusted,
            &spec,
            &traits,
            &cx
        ));
        assert!(!ToolPolicy::<()>::unlock_for_skill(
            &policy,
            &s,
            SkillTrust::Untrusted,
            &spec,
            &traits,
            &cx
        ));
        let listed = ListedSkill::new(std::sync::Arc::new(s.clone()));
        assert_eq!(listed.trust, SkillTrust::Untrusted);
    }

    #[tokio::test]
    async fn an_arc_policy_forwards_every_method() {
        let cx = turn_context(());
        let spec = ToolSpec::new("t", "d", serde_json::json!({"type": "object"}));
        let call = ToolCall::new("1", "t", serde_json::json!({}));
        let shared: Arc<dyn ToolPolicy<()>> = Arc::new(AllowAll);
        assert_eq!(shared.check(&call, &spec, &cx).await, Verdict::Allow);
        assert!(shared.visible(&spec, &cx));
        let s = skill("s", "body");
        assert!(shared.skill_visible(&s, SkillTrust::Trusted, &cx));
        assert!(shared.unlock_for_skill(
            &s,
            SkillTrust::Trusted,
            &spec,
            &ToolTraits::default(),
            &cx
        ));
    }
}
