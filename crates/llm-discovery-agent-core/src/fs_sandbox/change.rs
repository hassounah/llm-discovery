//! The pure rules of a delete or a move (0012): no I/O, so every rule has a table test. The front half and the
//! two platform bodies call them; nothing here reads the file system, so the file compiles on every platform.
//!
//! - [`Guards`] and [`contains_protected`]: the ContainsProtected rule (D408, D441).
//! - [`pair_rule`]: the lexical pair rules `SamePath` and `IntoItself` (D407).
//! - [`case_only`]: the case-only rename (D406).
//! - [`rename_errno`] and [`unlink_errno`]: what an errno of `renameat` or `unlinkat` means (D434, D443).
//! - [`io_kind_map`]: what a `std::io::ErrorKind` means on the portable path.
//! - [`deny_diff`]: the comparator of the folder-move scan (D409, D438).

use std::io;

use super::EntryKind;
use super::deny::{self, DenyHits, KindSet};
use super::error::{DenyKind, SandboxErrorKind};

/// The component lists that a delete or a move never touches, nor their ancestors (D408), each folded with the
/// deny fold. The caller builds it from every protected dir (the lexical and the canonical form), every entry, the
/// dir of every grant, every guarded dir, home and the anchor.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[cfg_attr(not(test), expect(dead_code, reason = "wired by P1a.1"))]
pub(super) struct Guards {
    forms: Vec<Vec<String>>,
}

impl Guards {
    /// The guards of `forms`, a list of component lists. The components are folded here.
    #[cfg_attr(not(test), expect(dead_code, reason = "wired by P1a.1"))]
    pub(super) fn new<I, F, S>(forms: I) -> Self
    where
        I: IntoIterator<Item = F>,
        F: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        Self {
            forms: forms
                .into_iter()
                .map(|form| {
                    form.into_iter()
                        .map(|c| deny::deny_fold(c.as_ref()))
                        .collect()
                })
                .collect(),
        }
    }
}

/// Whether `path` (a list of components) equals, or is an ancestor of, a guard (D408). Components are compared
/// under the deny fold on every platform, so it also catches case variants on a case-sensitive volume. The root
/// (an empty path) is an ancestor of every guard, and no guard at all means nothing is protected.
#[cfg_attr(not(test), expect(dead_code, reason = "wired by P1a.1"))]
pub(super) fn contains_protected(path: &[&str], guards: &Guards) -> bool {
    let folded: Vec<String> = path.iter().map(|c| deny::deny_fold(c)).collect();
    guards.forms.iter().any(|guard| guard.starts_with(&folded))
}

/// The lexical rule for the two paths of a move (D407): the same path is `SamePath`, and a `to` strictly below
/// `from` is `IntoItself`. Both lists are the whole anchored component lists, compared under the deny fold.
///
/// The caller decides the case-only rename (D406, [`case_only`]) **first**: a case-only change that the deny fold
/// also equates is not `SamePath`. This function never reads the file system, so it does not know.
#[cfg_attr(not(test), expect(dead_code, reason = "wired by P1a.2"))]
pub(super) fn pair_rule(from: &[&str], to: &[&str]) -> Option<SandboxErrorKind> {
    let from: Vec<String> = from.iter().map(|c| deny::deny_fold(c)).collect();
    let to: Vec<String> = to.iter().map(|c| deny::deny_fold(c)).collect();
    if from == to {
        Some(SandboxErrorKind::SamePath)
    } else if to.len() > from.len() && to.starts_with(&from) {
        Some(SandboxErrorKind::IntoItself)
    } else {
        None
    }
}

/// Whether a move is a case-only rename (D406): the two names are equal under the fold, they name the same file
/// system object (`from_id == to_id`, read with `statat` of both names), and the object is a folder or has exactly
/// one name. Then the volume is case-insensitive, the two names are one directory entry, and a plain rename
/// cannot replace anything else. An unknown link count (`None`, Windows) counts as "several", so two hard links
/// are never taken for one entry.
#[cfg_attr(not(test), expect(dead_code, reason = "wired by P1a.2"))]
pub(super) fn case_only<I: PartialEq>(
    from_id: I,
    to_id: I,
    kind: EntryKind,
    nlink: Option<u64>,
    fold_equal: bool,
) -> bool {
    fold_equal && from_id == to_id && (kind == EntryKind::Dir || nlink == Some(1))
}

/// What the move does after a `renameat` or `linkat` errno (D434).
#[cfg(unix)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(test), expect(dead_code, reason = "wired by P1c.2"))]
pub(super) enum RenameFail {
    /// The move fails with this kind.
    Kind(SandboxErrorKind),
    /// The move fails with an `Io` error of this kind.
    Io(io::ErrorKind),
    /// The strategy is not supported here: the next one is tried.
    Fallback,
}

/// What the caller knows about the failing rename.
#[cfg(unix)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(test), expect(dead_code, reason = "wired by P1c.2"))]
pub(super) struct RenameCtx {
    /// The real path of `to`'s parent is `from`'s real path or below it (already read by `check_real_path`).
    pub(super) into_itself: bool,
    /// The source is a file and the failing step is the link of the `LinkUnlink` route.
    pub(super) file_link_route: bool,
}

/// The meaning of an errno of the rename strategies (D434):
///
/// - `EXDEV` is `CrossDevice`.
/// - `EINVAL` is `IntoItself` when `to`'s parent is at or below `from`; only otherwise is it "the flag is not
///   supported", and the next strategy is tried.
/// - `EPERM` falls back only on the file `LinkUnlink` route; otherwise it is `Io(PermissionDenied)` (a sticky,
///   immutable or append-only entry), never a downgrade to a weaker strategy.
/// - `EEXIST` and `ENOTEMPTY` are `AlreadyExists`.
/// - `ENOTDIR` and `EISDIR` are `NotReplaced`.
/// - Anything else, `EBUSY` included, is an `Io` error of its own kind.
#[cfg(unix)]
#[cfg_attr(not(test), expect(dead_code, reason = "wired by P1c.2"))]
pub(super) fn rename_errno(errno: rustix::io::Errno, ctx: RenameCtx) -> RenameFail {
    use rustix::io::Errno;
    match errno {
        Errno::XDEV => RenameFail::Kind(SandboxErrorKind::CrossDevice),
        Errno::INVAL if ctx.into_itself => RenameFail::Kind(SandboxErrorKind::IntoItself),
        Errno::INVAL => RenameFail::Fallback,
        Errno::PERM if ctx.file_link_route => RenameFail::Fallback,
        Errno::PERM => RenameFail::Io(io::ErrorKind::PermissionDenied),
        Errno::EXIST | Errno::NOTEMPTY => RenameFail::Kind(SandboxErrorKind::AlreadyExists),
        Errno::NOTDIR | Errno::ISDIR => RenameFail::Kind(SandboxErrorKind::NotReplaced),
        other => RenameFail::Io(io::Error::from(other).kind()),
    }
}

/// What a delete does after an `unlinkat` errno (D443).
#[cfg(unix)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(test), expect(dead_code, reason = "wired by P1b"))]
pub(super) enum UnlinkFail {
    /// The delete fails with this kind.
    Kind(SandboxErrorKind),
    /// The delete fails with an `Io` error of this kind.
    Io(io::ErrorKind),
}

/// The meaning of an errno of `unlinkat` (D443). `ENOTEMPTY` and `EEXIST` are `NotEmpty`. `EISDIR`, `ENOTDIR` and
/// `EPERM` mean that the call used the wrong flag or that the entry is protected: when a second `statat` shows a
/// different kind (`kind_after`; `None` when the name is gone) the entry changed under the call, which is
/// `Changed`; when the kind is the same it is `Io(PermissionDenied)`. Anything else is an `Io` error of its own
/// kind.
#[cfg(unix)]
#[cfg_attr(not(test), expect(dead_code, reason = "wired by P1b"))]
pub(super) fn unlink_errno(
    errno: rustix::io::Errno,
    kind_before: EntryKind,
    kind_after: Option<EntryKind>,
) -> UnlinkFail {
    use rustix::io::Errno;
    match errno {
        Errno::NOTEMPTY | Errno::EXIST => UnlinkFail::Kind(SandboxErrorKind::NotEmpty),
        Errno::ISDIR | Errno::NOTDIR | Errno::PERM => {
            if kind_after == Some(kind_before) {
                UnlinkFail::Io(io::ErrorKind::PermissionDenied)
            } else {
                UnlinkFail::Kind(SandboxErrorKind::Changed)
            }
        }
        other => UnlinkFail::Io(io::Error::from(other).kind()),
    }
}

/// The kinds that a `std::io::ErrorKind` has of its own, for the portable path (compiled on every platform):
/// `CrossesDevices` is `CrossDevice` and `DirectoryNotEmpty` is `NotEmpty`. Every other kind is an `Io` error.
#[cfg_attr(not(test), expect(dead_code, reason = "wired by P2.1"))]
pub(super) fn io_kind_map(kind: io::ErrorKind) -> Option<SandboxErrorKind> {
    match kind {
        io::ErrorKind::CrossesDevices => Some(SandboxErrorKind::CrossDevice),
        io::ErrorKind::DirectoryNotEmpty => Some(SandboxErrorKind::NotEmpty),
        _ => None,
    }
}

/// The comparator of the folder-move scan (D409, D438): the strongest kind among those that the old and the new
/// path do not both hit, in `evaluate`'s order, or `None` when the verdicts are equal. `path` and `last` are
/// compared apart, so a `Final` hit that is on both sides cannot hide a prefix-form difference.
#[cfg_attr(not(test), expect(dead_code, reason = "wired by P0.4 commit 3"))]
pub(super) fn deny_diff(old: DenyHits, new: DenyHits) -> Option<DenyKind> {
    let mut diff = KindSet::empty();
    for set in [
        old.path.symmetric_difference(new.path),
        old.last.symmetric_difference(new.last),
    ] {
        if let Some(kind) = set.strongest() {
            diff.insert(kind);
        }
    }
    diff.strongest()
}
