//! The data of approvals, tool lines and the allowed-folders list (0009).
//!
//! Every text field is a [`SafeText`], so a value of these types is always safe to draw (D324). The module
//! has no dependency on the agent crate, so the pane's model builds without the `chat` feature.

use std::path::PathBuf;

use super::task::SafeText;

/// Which ask a prompt or an answer is about. The library's approval id, opaque to the TUI.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct AskId(pub String);

/// What a grant covers: reading, or reading and writing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GrantAction {
    /// Read only.
    Read,
    /// Read and write.
    Write,
}

/// How long an approval lasts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scope {
    /// This call only.
    Once,
    /// The rest of this turn.
    Turn,
    /// This session.
    Session,
    /// Saved, in every chat.
    Always,
}

impl Scope {
    /// The fixed label, the same words as the library's `GrantScope::label()`.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Once => "This call",
            Self::Turn => "Rest of this turn",
            Self::Session => "This session",
            Self::Always => "Always (saved)",
        }
    }
}

/// How serious an ask is, when the library says.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AskSeverity {
    /// The usual ask.
    Normal,
    /// A call that can do more harm: its details must be read before a wide approval.
    High,
}

/// The part a path plays in an ask (0012, D423). Only a move has a source and a destination.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SubjectRole {
    /// A path with no part: every file tool but `move_file`, and `delete_file`.
    #[default]
    Path,
    /// The source of a move.
    From,
    /// The destination of a move.
    To,
}

/// What kind of tool an ask is for (0012, D423): the other file tools, a delete, or a move.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AskKind {
    /// Any tool but the two below.
    #[default]
    Files,
    /// `delete_file`.
    Delete,
    /// `move_file`.
    Move,
}

/// Which prompt case a delete or a move is (D436). It mirrors the library's `ManageAskCase`, so that this model
/// stays free of the agent crate. A case that the library adds later maps to `None`, and the prompt falls back
/// to its generic headline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ManageCase {
    /// A delete of a file.
    DeleteFile,
    /// A delete of a folder.
    DeleteFolder,
    /// A delete of a symbolic link.
    DeleteLink,
    /// A delete where nothing is known yet.
    DeleteUnknown,
    /// A move of a file.
    MoveFile,
    /// A move of a file onto a file, replacing it.
    MoveFileReplacing,
    /// A move of a folder.
    MoveFolder,
    /// A move of a symbolic link.
    MoveLink,
    /// A move where nothing is known yet.
    MoveUnknown,
    /// A rename that changes only the letter case.
    CaseOnly,
}

/// One thing an ask is about: a folder or a file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubjectView {
    /// The part this path plays (a move's source or destination), or none.
    pub role: SubjectRole,
    /// What the call touches, with hidden characters shown.
    pub label: SafeText,
    /// What the call does to it.
    pub action: GrantAction,
    /// The folder an approval would cover, when it differs from the label.
    pub covers: Option<SafeText>,
    /// A line from the model or the file, shown under its own header only.
    pub untrusted: Option<SafeText>,
    /// The label was cut by the library, so only "this call" is offered.
    pub truncated: bool,
    /// The target changed since the ask was made.
    pub changed: bool,
}

/// An approval request, made safe to draw: no raw string reaches the view (D324).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AskView {
    /// The id to answer with.
    pub id: AskId,
    /// The id of the tool call this ask belongs to. The prompt closes when that call finishes.
    pub call_id: SafeText,
    /// The tool's name.
    pub tool: SafeText,
    /// The library's one-line summary.
    pub summary: SafeText,
    /// What the call touches.
    pub subjects: Vec<SubjectView>,
    /// The scopes the user may choose, in the library's order.
    pub scopes: Vec<Scope>,
    /// How serious the ask is, or `None` when the library gave none.
    pub severity: Option<AskSeverity>,
    /// The call's arguments, one top-level key per row.
    pub arguments: SafeText,
    /// The arguments were cut at the viewer's cap.
    pub over_cap: bool,
    /// Why only "This call" is offered, in the rule's words, when nothing wider can be granted (ID10).
    pub only_once_why: Option<SafeText>,
    /// A subject of the ask comes from an untrusted source (ID10).
    pub tainted: bool,
    /// Which kind of tool asks (0012, D423).
    pub kind: AskKind,
    /// The library's summary of a delete or a move, drawn as the `what:` row. `None` for the other tools.
    pub what: Option<SafeText>,
    /// The prompt case of a delete or a move, when the library's own summary says it (D436).
    pub case: Option<ManageCase>,
    /// A move's `overwrite` flag as the model sent it. A decode failure counts as on, which fails safe.
    pub overwrite: bool,
    /// A move's `create_dirs` flag as the model sent it. A decode failure counts as on, which fails safe.
    pub create_dirs: bool,
}

impl AskView {
    /// The scopes the prompt offers: the library's, in its order, except that a subject whose name was
    /// cut leaves only "This call" (H15).
    #[must_use]
    pub fn offered(&self) -> Vec<Scope> {
        if self.kind == AskKind::Delete || self.subjects.iter().any(|s| s.truncated) {
            // a delete is final, so it is asked each time (D416); a cut name leaves only "This call" too
            self.scopes
                .iter()
                .copied()
                .filter(|s| *s == Scope::Once)
                .collect()
        } else if self.kind == AskKind::Files {
            self.scopes.clone()
        } else {
            // A delete or a move never offers a session or a saved grant, whatever the library listed (D423).
            self.scopes
                .iter()
                .copied()
                .filter(|s| matches!(s, Scope::Once | Scope::Turn))
                .collect()
        }
    }

    /// Whether `scope` is offered.
    #[must_use]
    pub fn offers(&self, scope: Scope) -> bool {
        self.offered().contains(&scope)
    }
}

/// The user's answer to an ask.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AskAnswer {
    /// Approve, for this scope.
    Scope(Scope),
    /// Deny this call.
    Deny,
    /// Deny this call and stop the reply.
    DenyAndStop,
}

/// Why a call ran with no ask.
// Built only by the library's exchange, which this crate does not map yet (D345): the variants are drawn and
// tested, never made here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub enum AllowedBy {
    /// An allowed folder covers it.
    Folder,
    /// An earlier approval covers it.
    Grant(Scope),
}

/// Why a call was denied.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeniedBy {
    /// The user declined.
    Declined,
    /// Too many asks this turn.
    Limit,
    /// The model asked again after a deny.
    Repeat,
    /// Another reason, in the library's words.
    Other(SafeText),
}

/// How a tool call ended. Always built from the library's exchange, never from model text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolOutcome {
    /// It ran with no ask.
    Allowed(AllowedBy),
    /// It ran after the user approved.
    Approved(Scope),
    /// It was denied.
    Denied(DeniedBy),
    /// It was refused without an ask.
    Blocked(SafeText),
    /// It failed.
    Error(SafeText),
    /// It succeeded, with this many bytes of result.
    Ok {
        /// The size of the result.
        bytes: u64,
    },
    /// The reply stopped before it ended (D322).
    Stopped,
}

/// How long an allowed folder lasts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DirLifetime {
    /// Saved in `allowed-dirs.json`.
    Saved,
    /// Given on the command line, for this run.
    Run,
    /// An approval of this session.
    Session,
}

/// A note on a row of the folder list.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DirStatus {
    /// The folder is gone.
    Missing,
    /// The folder is not what it was when saved.
    Changed,
    /// Saved, and live at the next start.
    ActiveAtNextStart,
}

/// One row of the `/dirs` list: one canonical folder.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DirRow {
    /// The folder, with hidden characters shown.
    pub path: SafeText,
    /// The folder as the program holds it, never drawn: the edits of `/dirs` name it, so a folder whose
    /// display text is lossy, capped or escaped is still the one removed (ID29).
    pub raw: PathBuf,
    /// The widest mode any source gives it.
    pub mode: GrantAction,
    /// The widest lifetime.
    pub lifetime: DirLifetime,
    /// Notes on the row.
    pub status: Vec<DirStatus>,
}

/// What a staged edit does to a folder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DirChange {
    /// Remove the folder.
    Remove,
    /// Set the folder's mode.
    SetMode(GrantAction),
}

/// One staged edit of the `/dirs` list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DirEdit {
    /// The canonical folder.
    pub path: PathBuf,
    /// What to do to it.
    pub change: DirChange,
}

/// A grant on an ancestor of an edited folder that the edit also removes (PU-C1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AncestorGrant {
    /// The folder the grant is on.
    pub folder: SafeText,
    /// The edited folder it covers.
    pub covers: SafeText,
    /// How long the grant lasts.
    pub lifetime: DirLifetime,
    /// What the grant allows.
    pub action: GrantAction,
}

/// Why file tools are off.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OffReason {
    /// The model's card does not report tool support.
    NotReported,
    /// `--no-tools`.
    Flag,
    /// The schema did not fit the context window.
    Window {
        /// The tokens the tool schemas need.
        tokens: usize,
    },
    /// There is no folder to anchor on.
    CwdUnreadable,
    /// The backend has no tools at all. Draws nothing.
    NoBackend,
    /// The user turned them off with `/tools` (D376).
    ByUser,
}

/// Whether the chat has file tools.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolsState {
    /// On, with this many allowed folders.
    On {
        /// The number of folders.
        folders: usize,
        /// `false` when the model's window held only the `fs` toolkit, so `fs_manage` (delete and move) is
        /// catalogued but not preloaded (D433). `true` otherwise, also when delete and move are not offered.
        manage: bool,
    },
    /// On because the user turned them on with `/tools`; the card does not report them (D368).
    OnByUser {
        /// The number of folders.
        folders: usize,
        /// As for [`On`](Self::On).
        manage: bool,
    },
    /// Off, for this reason.
    Off(OffReason),
}

/// What `/tools` did (D368).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolsToggle {
    /// The file tools are now on for the model.
    TurnedOn,
    /// The file tools are on again for a model whose card reports them (after the user turned them off).
    TurnedOnAgain,
    /// The file tools are now off for the model.
    TurnedOff,
    /// Nothing changed.
    Refused(ToggleRefusal),
}

/// Why `/tools` changed nothing (D371).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToggleRefusal {
    /// There is no toolkit to offer, for this reason.
    NoTools(OffReason),
    /// The schema does not fit the model's context window.
    Window {
        /// The tokens the tool schemas need.
        tokens: usize,
    },
}

#[cfg(all(test, feature = "chat"))]
mod tests {
    use llm_discovery_agent::GrantScope;

    use super::*;

    #[test]
    fn scope_labels_are_the_librarys() {
        let pairs = [
            (Scope::Once, GrantScope::Once),
            (Scope::Turn, GrantScope::Turn),
            (Scope::Session, GrantScope::Session),
            (Scope::Always, GrantScope::Always),
        ];
        for (ours, theirs) in pairs {
            assert_eq!(ours.label(), theirs.label());
        }
    }
}
