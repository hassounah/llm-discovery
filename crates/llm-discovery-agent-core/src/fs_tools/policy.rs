//! `AllowListPolicy` (TRD 4.3, 4.8): enforces the allowed folders for the fs tools; every other call goes to the
//! fallback. The policy decides by the tool's name: a tool name is unique in an agent, so a second `read_file` is a
//! build error and cannot reach this policy as a different tool.

use llm_discovery_client::{ToolCall, ToolSpec};

use super::access::{FsAccess, STORE_UNPROTECTED};
use super::key::{
    TOOLKIT, acceptable, action_of, anchor_ask_applies, dir_components, dir_key, find_cover,
    is_invisible, wide_cover_ok,
};
use super::{edit, find, list, read, search_text, write};
use crate::agent::TurnContext;
use crate::fs_sandbox::{Access, Checked, SandboxError, Standing};
use crate::ids::{BoxFuture, ToolkitName};
use crate::policy::{
    AllowAll, AskDetail, Grant, GrantScope, Severity, Subject, SubjectAction, ToolPolicy, Verdict,
};
use crate::skill::{Skill, SkillTrust};
use crate::tool::{ToolTraits, decode_arguments};
use crate::toolkit::ToolkitInfo;

/// The verdict of a check that did not finish in time (S-M7, D251). A fixed, model-safe text.
const TIMED_OUT: &str = "the path could not be checked in time";
/// The longest part of the model's own path that a refusal repeats.
const ECHO_CHARS: usize = 200;

/// The six tools the policy decides for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FsTool {
    List,
    Find,
    Search,
    Read,
    Write,
    Edit,
}

impl FsTool {
    /// The tool called `name`, when it is one of the six.
    fn of(name: &str) -> Option<Self> {
        Some(match name {
            "list_files" => Self::List,
            "find_files" => Self::Find,
            "search_text" => Self::Search,
            "read_file" => Self::Read,
            "write_file" => Self::Write,
            "edit_file" => Self::Edit,
            _ => return None,
        })
    }

    /// What the tool needs: write and edit change the file (the edit checks once with its strongest need).
    fn need(self) -> Access {
        match self {
            Self::Write | Self::Edit => Access::ReadWrite,
            _ => Access::Read,
        }
    }

    /// Whether the tool changes a file.
    fn writes(self) -> bool {
        self.need() == Access::ReadWrite
    }

    /// The words of the ask: `<op> outside the allowed folders`.
    fn op(self) -> &'static str {
        match self {
            Self::List => "list",
            Self::Find => "find",
            Self::Search => "search",
            Self::Read => "read",
            Self::Write => "write",
            Self::Edit => "edit",
        }
    }

    /// The `path` argument, decoded with the tool's own type; `None` when the arguments do not decode (the tool
    /// then fails with its own precise text before any I/O).
    fn target(self, call: &ToolCall) -> Option<String> {
        const HERE: &str = ".";
        match self {
            Self::List => decode_arguments::<list::Args>(call)
                .ok()
                .map(|a| a.path.unwrap_or_else(|| HERE.to_owned())),
            Self::Find => decode_arguments::<find::Args>(call)
                .ok()
                .map(|a| a.path.unwrap_or_else(|| HERE.to_owned())),
            Self::Search => decode_arguments::<search_text::Args>(call)
                .ok()
                .map(|a| a.path.unwrap_or_else(|| HERE.to_owned())),
            Self::Read => decode_arguments::<read::Args>(call).ok().map(|a| a.path),
            Self::Write => decode_arguments::<write::Args>(call).ok().map(|a| a.path),
            Self::Edit => decode_arguments::<edit::Args>(call).ok().map(|a| a.path),
        }
    }
}

/// `input` as a refusal may repeat it: capped, with control characters as `?`.
fn echo(input: &str) -> String {
    input
        .chars()
        .take(ECHO_CHARS)
        .map(|c| {
            if c.is_control() || is_invisible(c) {
                '?'
            } else {
                c
            }
        })
        .collect()
}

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

    /// The sandbox check of one call, without a permit, raced against the turn's cancel and deadline and
    /// `check_timeout` (S-M7, D251, BE, S-H5, D249). The blocking closure finishes on its own.
    async fn checked<C: Send + Sync>(
        &self,
        tool: FsTool,
        path: String,
        cx: &TurnContext<C>,
    ) -> Result<Result<Checked, SandboxError>, Verdict> {
        let access = self.access.clone();
        let sandbox = access.sandbox();
        let need = tool.need();
        let work = tokio::task::spawn_blocking(move || {
            access.stall_check_hook();
            sandbox.check(&path, need)
        });
        let limit = self.access.limits().check_timeout;
        let turn_deadline = async {
            match cx.deadline() {
                Some(at) => tokio::time::sleep_until(at).await,
                None => std::future::pending().await,
            }
        };
        tokio::select! {
            done = work => done.map_err(|_| Verdict::deny(TIMED_OUT)),
            () = cx.cancel().cancelled() => Err(Verdict::deny(TIMED_OUT)),
            () = turn_deadline => Err(Verdict::deny(TIMED_OUT)),
            () = tokio::time::sleep(limit) => Err(Verdict::deny(TIMED_OUT)),
        }
    }

    /// The verdict for one fs call (TRD 4.8).
    async fn check_fs<C: Send + Sync>(
        &self,
        tool: FsTool,
        call: &ToolCall,
        cx: &TurnContext<C>,
    ) -> Verdict {
        if self.access.writes_refused() {
            return Verdict::deny(STORE_UNPROTECTED);
        }
        let Some(path) = tool.target(call) else {
            return Verdict::Allow;
        };
        let checked = match self.checked(tool, path.clone(), cx).await {
            Ok(result) => result,
            Err(verdict) => return verdict,
        };
        let checked = match checked {
            Ok(checked) => checked,
            Err(error) => return Verdict::deny(error.to_string()),
        };
        match checked.standing() {
            Standing::Allowed => {
                if self.access.ask_writes() && tool.writes() {
                    self.ask_or_grant(tool, &checked, cx, "write in an allowed folder")
                } else {
                    Verdict::Allow
                }
            }
            Standing::NeedsWrite => {
                self.ask_or_grant(tool, &checked, cx, "write to a read-only folder")
            }
            Standing::Outside => match checked.suggestion() {
                Some(suggestion) => Verdict::deny(format!(
                    "{}: refused, it is reached through a link; use \"{suggestion}\" instead.",
                    echo(&path)
                )),
                None => self.ask_or_grant(
                    tool,
                    &checked,
                    cx,
                    &format!("{} outside the allowed folders", tool.op()),
                ),
            },
            // a standing added later is refused, never allowed (D161)
            #[allow(unreachable_patterns)]
            _ => Verdict::deny("refused"),
        }
    }

    /// `Granted` when a live grant covers the call, else an `Ask` with the detail (TRD 4.8 steps 4 and 6).
    fn ask_or_grant<C: Send + Sync>(
        &self,
        tool: FsTool,
        checked: &Checked,
        cx: &TurnContext<C>,
        summary: &str,
    ) -> Verdict {
        let sandbox = self.access.sandbox();
        let action = action_of(tool.need());
        // the whole rule on this call's own dir, so a grant on an eligible ancestor never covers a never-always dir
        let wide_ok = wide_cover_ok(&sandbox, checked);
        let grants = cx.grants();
        if let Some(dir) = dir_components(checked.dir())
            && let Some(grant) = find_cover(&sandbox, grants.iter(), &dir, action, wide_ok)
        {
            return Verdict::granted(grant);
        }
        // an ask below the anchor names the anchor, so one approval covers the project (D317, TRD 7.2)
        let subject = if anchor_ask_applies(&self.access, &sandbox, checked, wide_ok) {
            Subject::path(checked.display(), action, dir_key(sandbox.anchor()))
                .with_covers(sandbox.anchor().display())
        } else {
            let subject = Subject::path(checked.display(), action, dir_key(checked.dir()));
            if checked.dir().display() == checked.display() {
                subject
            } else {
                subject.with_covers(checked.dir().display())
            }
        };
        let scopes: &[GrantScope] = if wide_ok {
            &[
                GrantScope::Once,
                GrantScope::Turn,
                GrantScope::Session,
                GrantScope::Always,
            ]
        } else {
            &[GrantScope::Once]
        };
        let severity = if action == SubjectAction::Write {
            Severity::High
        } else {
            Severity::Medium
        };
        let detail = AskDetail::single(summary, subject)
            .with_scopes(scopes)
            .with_severity(severity);
        Verdict::ask_with(format!("{} {}", tool.op(), checked.display()), detail)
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
        match FsTool::of(spec.name.as_str()) {
            Some(tool) => Box::pin(self.check_fs(tool, call, cx)),
            None => self.fallback.check(call, spec, cx),
        }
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
        name.as_str() == TOOLKIT || self.fallback.serves_toolkit(name)
    }

    fn accept_grant(&self, grant: &Grant) -> bool {
        if grant.key().owner() == super::KEY_OWNER {
            return acceptable(&self.access.sandbox(), grant);
        }
        self.fallback.accept_grant(grant)
    }
}

#[cfg(test)]
mod tests;
