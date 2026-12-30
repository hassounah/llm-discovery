//! `AllowListPolicy` (TRD 4.3, 4.8): enforces the allowed folders for the fs tools; every other call goes to the
//! fallback. The policy decides by the tool's name: a tool name is unique in an agent, so a second `read_file` is a
//! build error and cannot reach this policy as a different tool.

use llm_discovery_client::{ToolCall, ToolSpec};

use super::access::{FsAccess, STORE_UNPROTECTED};
use super::key::{
    MANAGE_TOOLKIT, MOVE_TOOL, TOOLKIT, acceptable, action_of, anchor_ask_applies, dir_components,
    dir_key, find_cover, guard_live, is_invisible, live_guard_paths, wide_cover_ok,
};
use super::manage::{AskLocation, ManageAskCase, summary};
use super::{delete, edit, find, list, move_file, read, search_text, write};
use crate::agent::TurnContext;
use crate::fs_sandbox::{
    Access, Checked, EntryKind, RenameOptions, SandboxError, SandboxErrorKind, Standing,
};
use crate::ids::{BoxFuture, ToolkitName};
use crate::policy::{
    AllowAll, AskDetail, Grant, GrantScope, Severity, Subject, SubjectAction, ToolPolicy, Verdict,
};
use crate::skill::{Skill, SkillTrust};
use crate::tool::{ToolTraits, decode_arguments};
use crate::toolkit::ToolkitInfo;

/// The verdict of a check that did not finish in time (S-M7, D251). A fixed, model-safe text.
const TIMED_OUT: &str = "the path could not be checked in time";
/// The verdict of a delete or a move when a folder that an approval stands for cannot be told (D441).
const REFUSED_GUARD: &str = "refused: the approved folders could not be checked";
/// The longest part of the model's own path that a refusal repeats.
const ECHO_CHARS: usize = 200;

/// The tools the policy decides for: the six, and `delete_file` and `move_file` when they are on (D432).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FsTool {
    List,
    Find,
    Search,
    Read,
    Write,
    Edit,
    Delete,
    Move,
}

impl FsTool {
    /// The tool called `name`. `delete_file` and `move_file` are claimed only with `manage` (D432): otherwise a
    /// tool of an app with one of those names reaches the app's own policy.
    fn of(name: &str, manage: bool) -> Option<Self> {
        Some(match name {
            "list_files" => Self::List,
            "find_files" => Self::Find,
            "search_text" => Self::Search,
            "read_file" => Self::Read,
            "write_file" => Self::Write,
            "edit_file" => Self::Edit,
            "delete_file" if manage => Self::Delete,
            "move_file" if manage => Self::Move,
            _ => return None,
        })
    }

    /// What the tool needs: write and edit change the file (the edit checks once with its strongest need); a
    /// delete and a move change the folder they are in.
    fn need(self) -> Access {
        match self {
            Self::Write | Self::Edit | Self::Delete | Self::Move => Access::ReadWrite,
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
            Self::Delete => "delete",
            Self::Move => "move",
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
            // the manage tools are decided by `check_manage`, which decodes the whole call
            Self::Delete => decode_arguments::<delete::Args>(call).ok().map(|a| a.path),
            Self::Move => decode_arguments::<move_file::Args>(call)
                .ok()
                .map(|a| a.from),
        }
    }
}

/// What the policy needs of a `delete_file` or `move_file` call, decoded with the tool's own `Args` (SP-H4).
#[derive(Debug, Clone)]
enum Manage {
    /// One path.
    Delete { path: String },
    /// Two paths and the two flags that change the check.
    Move {
        from: String,
        to: String,
        overwrite: bool,
        create_dirs: bool,
    },
}

impl Manage {
    /// The decoded call; `None` when the arguments do not decode. The policy then allows it, and the tool fails
    /// with its own precise text before any I/O, because it decodes with the same type.
    fn of(tool: FsTool, call: &ToolCall) -> Option<Self> {
        match tool {
            FsTool::Delete => decode_arguments::<delete::Args>(call)
                .ok()
                .map(|args| Self::Delete { path: args.path }),
            FsTool::Move => decode_arguments::<move_file::Args>(call)
                .ok()
                .map(|args| Self::Move {
                    from: args.from,
                    to: args.to,
                    overwrite: args.overwrite,
                    create_dirs: args.create_dirs,
                }),
            _ => None,
        }
    }
}

/// What the check of a manage call found: each side, and for a move whether only the letter case changes.
struct Sides {
    /// The sides in order, each with the model's input and the words that name it in a refusal.
    list: Vec<Side>,
    /// A move that changes only the case of a name.
    case_only: bool,
}

/// One checked side of a delete or a move.
struct Side {
    checked: Checked,
    /// `from "x"` or `to "x"` for a move, the echoed input for a delete.
    named: String,
}

/// Where the side that needs approval is, for the end of a summary (§6.3): both sides needing it is `Between`.
fn location_of(needing: &[&Side]) -> AskLocation {
    match needing {
        [] => AskLocation::Allowed,
        [only] => match only.checked.standing() {
            Standing::NeedsWrite => AskLocation::ReadOnly,
            Standing::Allowed => AskLocation::Allowed,
            _ => AskLocation::Outside,
        },
        _ => AskLocation::Between,
    }
}

/// The case of an ask (D436), from what the check saw of the source and, for a move, of the destination.
fn case_of(tool: FsTool, sides: &Sides, overwrite: bool) -> ManageAskCase {
    let kind = sides.list[0].checked.target_kind();
    if tool == FsTool::Delete {
        return match kind {
            Some(EntryKind::File) => ManageAskCase::DeleteFile,
            Some(EntryKind::Dir) => ManageAskCase::DeleteFolder,
            Some(EntryKind::Symlink) => ManageAskCase::DeleteLink,
            _ => ManageAskCase::DeleteUnknown,
        };
    }
    if sides.case_only {
        return ManageAskCase::CaseOnly;
    }
    match kind {
        Some(EntryKind::File)
            if overwrite && sides.list.get(1).is_some_and(|s| s.checked.target_exists()) =>
        {
            ManageAskCase::MoveFileReplacing
        }
        Some(EntryKind::File) => ManageAskCase::MoveFile,
        Some(EntryKind::Dir) => ManageAskCase::MoveFolder,
        Some(EntryKind::Symlink) => ManageAskCase::MoveLink,
        _ => ManageAskCase::MoveUnknown,
    }
}

/// `input` as a refusal names it: the echo for a delete, with the side for a move (D446).
fn named(side: Option<&str>, input: &str) -> String {
    match side {
        Some(side) => format!("{side} \"{}\"", echo(input)),
        None => echo(input),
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
        self.raced(work, cx).await
    }

    /// `work` raced against the turn's cancel and deadline and `check_timeout`: a verdict of `TIMED_OUT` when
    /// one of them wins. The blocking closure finishes on its own.
    async fn raced<T, C: Send + Sync>(
        &self,
        work: tokio::task::JoinHandle<T>,
        cx: &TurnContext<C>,
    ) -> Result<T, Verdict> {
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

    /// The check of a delete or a move (§6.1): `check_remove` or `check_move` in one blocking task, on the sandbox
    /// that also guards the folders of the live `fs/dir` grants (D441).
    async fn checked_manage<C: Send + Sync>(
        &self,
        manage: Manage,
        cx: &TurnContext<C>,
    ) -> Result<Result<Sides, String>, Verdict> {
        let access = self.access.clone();
        // An undecodable live folder means nothing is guarded for certain: refuse. The paths are only decoded
        // here; the file system is read on the blocking task, inside the race with the timeout.
        let Some(guarded) = live_guard_paths(&cx.grants()) else {
            return Err(Verdict::deny(REFUSED_GUARD));
        };
        let work = tokio::task::spawn_blocking(move || {
            access.stall_check_hook();
            let sandbox = guard_live(access.sandbox(), &guarded)?;
            Some(match manage {
                Manage::Delete { path } => sandbox
                    .check_remove(&path)
                    .map(|checked| Sides {
                        list: vec![Side {
                            named: named(None, &path),
                            checked,
                        }],
                        case_only: false,
                    })
                    .map_err(|error| error.to_string()),
                Manage::Move {
                    from,
                    to,
                    overwrite,
                    create_dirs,
                } => {
                    let options = RenameOptions::new()
                        .with_overwrite(overwrite)
                        .with_create_dirs(create_dirs);
                    let checked = sandbox.check_move(&from, &to, &options);
                    // D435: a taken destination carries the same hint here as at the tool
                    checked
                        .map(|moved| Sides {
                            case_only: moved.case_only(),
                            list: vec![
                                Side {
                                    named: named(Some("from"), &from),
                                    checked: moved.source().clone(),
                                },
                                Side {
                                    named: named(Some("to"), &to),
                                    checked: moved.destination().clone(),
                                },
                            ],
                        })
                        .map_err(|error| {
                            let mut text = error.to_string();
                            if error.kind() == SandboxErrorKind::AlreadyExists {
                                // PS-H3: the kind of a source outside every entry is not read before approval,
                                // so the hint cannot tell the model whether it exists or what it is
                                let from_known = sandbox
                                    .check_remove(&from)
                                    .is_ok_and(|checked| checked.entry().is_some());
                                text.push_str(&move_file::exists_hint(
                                    &sandbox, &from, from_known, &to, overwrite,
                                ));
                            }
                            text
                        })
                }
            })
        });
        match self.raced(work, cx).await? {
            Some(checked) => Ok(checked),
            None => Err(Verdict::deny(REFUSED_GUARD)),
        }
    }

    /// The verdict for a `delete_file` or `move_file` call (§6.1, D415-D418, D430, D440).
    async fn check_manage<C: Send + Sync>(
        &self,
        tool: FsTool,
        call: &ToolCall,
        cx: &TurnContext<C>,
    ) -> Verdict {
        if self.access.writes_refused() {
            return Verdict::deny(STORE_UNPROTECTED);
        }
        let Some(manage) = Manage::of(tool, call) else {
            return Verdict::Allow;
        };
        let overwrite = matches!(
            &manage,
            Manage::Move {
                overwrite: true,
                ..
            }
        );
        let sides = match self.checked_manage(manage, cx).await {
            Ok(Ok(sides)) => sides,
            Ok(Err(text)) => return Verdict::deny(text),
            Err(verdict) => return verdict,
        };
        // a path reached through a link is refused with the path to use instead, as for every other tool
        for side in &sides.list {
            if side.checked.standing() == Standing::Outside
                && let Some(suggestion) = side.checked.suggestion()
            {
                return Verdict::deny(format!(
                    "{}: refused, it is reached through a link; use \"{suggestion}\" instead.",
                    side.named
                ));
            }
        }
        let needing: Vec<&Side> = sides
            .list
            .iter()
            .filter(|side| side.checked.standing() != Standing::Allowed)
            .collect();
        if needing.is_empty() && !(self.access.ask_writes()) {
            return Verdict::Allow;
        }
        // D440: the sides that need approval are the ones outside a read+write entry. Under ask_writes every side
        // is asked about, as `write_file` asks inside an entry, so every side is looked at for a live grant and
        // may carry `covers`; a live grant for the outside side alone never answers the entry side.
        let covered: Vec<&Side> = if needing.is_empty() || self.access.ask_writes() {
            sides.list.iter().collect()
        } else {
            needing.clone()
        };
        let sandbox = self.access.sandbox();
        let action = SubjectAction::Write;
        let wide: Vec<bool> = covered
            .iter()
            .map(|side| wide_cover_ok(&sandbox, &side.checked))
            .collect();
        let dirs: Option<Vec<Vec<String>>> = covered
            .iter()
            .map(|side| dir_components(side.checked.dir()))
            .collect();
        let grants = cx.grants();
        if let Some(dirs) = &dirs {
            // D417: one live grant that covers every side; D430: a move's grant never covers a delete
            let found = grants
                .iter()
                .filter(|grant| tool != FsTool::Delete || grant.tool() != MOVE_TOOL)
                .filter(|grant| {
                    covered
                        .iter()
                        .zip(dirs)
                        .zip(&wide)
                        .all(|((_, dir), wide_ok)| {
                            find_cover(&sandbox, std::iter::once(*grant), dir, action, *wide_ok)
                                .is_some()
                        })
                })
                .max_by_key(|grant| (grant.scope(), grant.at_ms()));
            if let Some(grant) = found {
                return Verdict::granted(grant);
            }
        }
        Self::ask_manage(tool, &sides, &needing, overwrite, &wide, &covered)
    }

    /// The `Ask` of a delete or a move: both subjects in order (D415), the scopes of D416, the summary of D436.
    fn ask_manage(
        tool: FsTool,
        sides: &Sides,
        needing: &[&Side],
        overwrite: bool,
        wide: &[bool],
        covered: &[&Side],
    ) -> Verdict {
        let first = &sides.list[0].checked;
        let replacing = overwrite
            && sides
                .list
                .get(1)
                .is_some_and(|side| side.checked.target_exists());
        // D416: a delete is Once; a move offers Turn only for a file that replaces nothing, with every side that
        // needs approval able to carry a wide grant
        let turn = tool == FsTool::Move
            && first.target_kind() == Some(EntryKind::File)
            && !replacing
            && wide.iter().all(|ok| *ok);
        let scopes: &[GrantScope] = if turn {
            &[GrantScope::Once, GrantScope::Turn]
        } else {
            &[GrantScope::Once]
        };
        let subjects: Vec<Subject> = sides
            .list
            .iter()
            .map(|side| {
                let checked = &side.checked;
                let subject = Subject::path(
                    checked.display(),
                    SubjectAction::Write,
                    dir_key(checked.dir()),
                );
                let asked = covered.iter().any(|c| std::ptr::eq(*c, side));
                if turn && asked && checked.dir().display() != checked.display() {
                    subject.with_covers(checked.dir().display())
                } else {
                    subject
                }
            })
            .collect();
        let location = location_of(needing);
        let case = case_of(tool, sides, overwrite);
        let detail = AskDetail::many(summary(case, location), subjects)
            .with_scopes(scopes)
            .with_severity(Severity::High);
        let reason = match tool {
            FsTool::Delete => format!("delete \"{}\"", sides.list[0].checked.display()),
            _ => format!(
                "move \"{}\" to \"{}\"",
                sides.list[0].checked.display(),
                sides.list[1].checked.display()
            ),
        };
        Verdict::ask_with(reason, detail)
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
        if matches!(tool, FsTool::Delete | FsTool::Move) {
            return self.check_manage(tool, call, cx).await;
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
        match FsTool::of(spec.name.as_str(), self.access.delete_and_move()) {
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
        name.as_str() == TOOLKIT
            || (name.as_str() == MANAGE_TOOLKIT && self.access.delete_and_move())
            || self.fallback.serves_toolkit(name)
    }

    fn accept_grant(&self, grant: &Grant) -> bool {
        if grant.key().owner() == super::KEY_OWNER {
            return acceptable(&self.access.sandbox(), grant);
        }
        self.fallback.accept_grant(grant)
    }
}

#[cfg(test)]
mod manage_tests;
#[cfg(test)]
mod tests;
