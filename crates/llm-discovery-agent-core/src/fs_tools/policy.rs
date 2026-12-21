//! `AllowListPolicy` (TRD 4.3, 4.8): enforces the allowed folders for the fs tools; every other call goes to the
//! fallback. B4 writes `check` and the grant rules. Until then every fs call is denied.

use llm_discovery_client::{ToolCall, ToolSpec};

use super::NOT_IMPLEMENTED;
use super::access::FsAccess;
use crate::agent::TurnContext;
use crate::ids::{BoxFuture, ToolkitName};
use crate::policy::{AllowAll, Grant, ToolPolicy, Verdict};
use crate::skill::{Skill, SkillTrust};
use crate::tool::ToolTraits;
use crate::toolkit::ToolkitInfo;

/// The six tool names the policy decides for.
const FS_TOOLS: [&str; 6] = [
    "list_files",
    "find_files",
    "search_text",
    "read_file",
    "write_file",
    "edit_file",
];

/// Enforces the allowed folders for the fs tools; every other call goes to `fallback`.
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::fs_tools::{AllowListPolicy, FsAccess};
/// use llm_discovery_agent_core::fs_sandbox::{CanonicalDir, Sandbox};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let dir = std::env::temp_dir();
/// let access = FsAccess::new(Sandbox::builder(CanonicalDir::new(&dir)?).no_protected_dirs().build()?);
/// let _policy: AllowListPolicy = AllowListPolicy::new(access);
/// # Ok(())
/// # }
/// ```
pub struct AllowListPolicy<P = AllowAll> {
    access: FsAccess,
    fallback: P,
}

impl AllowListPolicy {
    /// A policy for `access`, with `AllowAll` as the fallback.
    #[must_use]
    pub fn new(access: FsAccess) -> Self {
        Self {
            access,
            fallback: AllowAll,
        }
    }
}

impl<P> AllowListPolicy<P> {
    /// Sends every call that is not an fs tool to `fallback`.
    #[must_use]
    pub fn with_fallback<Q>(self, fallback: Q) -> AllowListPolicy<Q> {
        AllowListPolicy {
            access: self.access,
            fallback,
        }
    }
}

impl<C: Send + Sync, P: ToolPolicy<C>> ToolPolicy<C> for AllowListPolicy<P> {
    fn visible(&self, spec: &ToolSpec, cx: &TurnContext<C>) -> bool {
        self.fallback.visible(spec, cx)
    }

    fn check<'a>(
        &'a self,
        call: &'a ToolCall,
        spec: &'a ToolSpec,
        cx: &'a TurnContext<C>,
    ) -> BoxFuture<'a, Verdict> {
        if FS_TOOLS.contains(&spec.name.as_str()) {
            // STUB(0008): B4 writes the check. Fail closed: every fs call is denied.
            let _ = (&self.access, call, cx);
            return Box::pin(async { Verdict::deny(NOT_IMPLEMENTED) });
        }
        self.fallback.check(call, spec, cx)
    }

    fn skill_visible(&self, skill: &Skill, trust: SkillTrust, cx: &TurnContext<C>) -> bool {
        self.fallback.skill_visible(skill, trust, cx)
    }

    fn unlock_for_skill(
        &self,
        skill: &Skill,
        trust: SkillTrust,
        tool: &ToolSpec,
        traits: &ToolTraits,
        cx: &TurnContext<C>,
    ) -> bool {
        self.fallback
            .unlock_for_skill(skill, trust, tool, traits, cx)
    }

    fn toolkit_visible(&self, toolkit: &ToolkitInfo, cx: &TurnContext<C>) -> bool {
        self.fallback.toolkit_visible(toolkit, cx)
    }

    fn load_for_skill(
        &self,
        skill: &Skill,
        trust: SkillTrust,
        toolkit: &ToolkitInfo,
        cx: &TurnContext<C>,
    ) -> bool {
        self.fallback.load_for_skill(skill, trust, toolkit, cx)
    }

    fn serves_toolkit(&self, name: &ToolkitName) -> bool {
        // STUB(0008): B4 answers true for "fs". Fail closed: false, so `PolicyMissing` fires.
        self.fallback.serves_toolkit(name)
    }

    fn accept_grant(&self, grant: &Grant) -> bool {
        // STUB(0008): B4 writes the D248 rule for owner "fs". Fail closed: an fs grant is refused.
        if grant.key().owner() == super::KEY_OWNER {
            return false;
        }
        self.fallback.accept_grant(grant)
    }
}
