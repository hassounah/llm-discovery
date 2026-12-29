//! The unix delete and move (0012): `remove` and `rename` on pinned parent fds. `remove` is here (P1b); the
//! body of `rename` lands in P1c and fails closed with `Internal` until then (P0.2).
//!
//! **Remove order (D141, D156).** The front half has already run (`Want::Remove`: shape, syntax, deny, D408 and
//! the reserved names), so this file gets the pinned base and the permit. Then: pin the base, open the parent
//! beneath it, check the file system and the real path of the parent, `statat` the name without following it,
//! check the stop flag, `unlinkat`, and fsync the parent. Nothing is resolved by path after the pin.
//!
//! **R12 (the window).** Between the `statat` and the `unlinkat` the name can be swapped for another of the same
//! parent. The kernel decides what `unlinkat` removes, so the flag is chosen from the kind that was seen: a name
//! that became a link is removed as a link (a link is never followed), a folder that became a file is `Changed`
//! (D443), and a file that became a non-empty folder is `Changed` too. The window cannot remove anything outside
//! the parent that was checked.
//!
//! **R13 (the window of a move).** The source is `statat`'ed once for its kind and the checks (D409 scan, D413),
//! and again immediately before the commit; any other identity or kind is `Changed` and nothing moves. After
//! the commit the destination is looked at: if it is not the object that was seen, it is renamed back with
//! `NOREPLACE` (best effort) and the call is `Changed`. What stays is the few syscalls between the second look
//! and the rename: a swap there moves the swapped object, which is put back at once; a plain overwrite has already
//! replaced the old destination file by then.

use std::io;
use std::os::fd::{AsFd, BorrowedFd, OwnedFd};
use std::sync::atomic::Ordering;

use rustix::fs::{AtFlags, FileType, Mode};
use rustix::io::Errno;

use super::canonical::{CanonicalDir, counter};
use super::change::{self, Guards, RenameCtx, RenameFail, UnlinkFail};
use super::display;
use super::error::{MoveSide, Op, SandboxError, SandboxErrorKind};
use super::lexical::MoveJob;
use super::permit::Rest;
use super::unix::{self, Commit, Fail};
use super::unix_scan::{self, ScanJob};
use super::{
    CommitKind, EntryKind, Expect, RemoveOptions, RemoveReport, RenameOptions, RenameReport,
};

/// Deletes the file, link or empty folder `rest` below `base` (D400). The caller has run the front half.
pub(super) fn remove(
    base: &CanonicalDir,
    rest: &Rest,
    options: &RemoveOptions,
    guards: &Guards,
) -> Result<RemoveReport, SandboxError> {
    counter::bump("remove");
    let input = rest.components().join("/");
    remove_inner(base, rest, options, guards, &input).map_err(|fail| fail.error(rest.op(), &input))
}

/// The kind of an entry from the mode of its `lstat`.
fn kind_of(mode: rustix::fs::RawMode) -> EntryKind {
    match FileType::from_raw_mode(mode) {
        FileType::RegularFile => EntryKind::File,
        FileType::Directory => EntryKind::Dir,
        FileType::Symlink => EntryKind::Symlink,
        _ => EntryKind::Other,
    }
}

fn remove_inner(
    base: &CanonicalDir,
    rest: &Rest,
    options: &RemoveOptions,
    guards: &Guards,
    input: &str,
) -> Result<RemoveReport, Fail> {
    let pinned = unix::pin(base)?;
    let (parent, name) = unix::open_parent(pinned.as_fd(), rest.components())?;
    unix::check_filesystem(&parent)?;
    let parents = &rest.components()[..rest.components().len() - 1];
    unix::check_real_path(&parent, base, parents, Some(name), rest)?;
    // D408 on the real path, as a move does: a spelling that got past the lexical front half is caught here.
    check_guarded(&parent, name, guards)?;
    let stat = match rustix::fs::statat(&parent, name, AtFlags::SYMLINK_NOFOLLOW) {
        Ok(stat) => stat,
        Err(Errno::NOENT) => return Err(Fail::Kind(SandboxErrorKind::NotFound)),
        Err(errno) => return Err(errno.into()),
    };
    let kind = kind_of(stat.st_mode);
    match kind {
        // A pipe, socket or device is never opened, and never removed (D400).
        EntryKind::Other => return Err(Fail::Kind(SandboxErrorKind::NotRegular)),
        EntryKind::File | EntryKind::Dir | EntryKind::Symlink => {
            // D413: a name the euid does not own is `NotOwned`, a link included (its `lstat` owner is the link's);
            // a file without the owner write bit is refused (B-H1), though `unlinkat` itself would not care.
            if stat.st_uid != rustix::process::geteuid().as_raw() {
                return Err(Fail::Kind(SandboxErrorKind::NotOwned));
            }
            if kind == EntryKind::File
                && !Mode::from_bits_truncate(stat.st_mode).contains(Mode::WUSR)
            {
                return Err(Fail::Io(io::Error::from(io::ErrorKind::PermissionDenied)));
            }
        }
    }
    #[cfg(test)]
    unix::fire(unix::Point::BeforeUnlink, name);
    // D431: the last look at the flag before the commit syscall. After `unlinkat` the flag is ignored.
    if options
        .stop
        .as_ref()
        .is_some_and(|stop| stop.load(Ordering::SeqCst))
    {
        return Err(Fail::Kind(SandboxErrorKind::Stopped));
    }
    let flags = if kind == EntryKind::Dir {
        AtFlags::REMOVEDIR
    } else {
        AtFlags::empty()
    };
    if let Err(errno) = rustix::fs::unlinkat(&parent, name, flags) {
        let after = match rustix::fs::statat(&parent, name, AtFlags::SYMLINK_NOFOLLOW) {
            Ok(stat) => Some(kind_of(stat.st_mode)),
            Err(_) => None,
        };
        return Err(match change::unlink_errno(errno, kind, after) {
            UnlinkFail::Kind(kind) => Fail::Kind(kind),
            UnlinkFail::Io(io::ErrorKind::NotFound) => Fail::Kind(SandboxErrorKind::NotFound),
            UnlinkFail::Io(kind) => Fail::Io(io::Error::from(kind)),
        });
    }
    // D421: the name is gone, so nothing from here on is an error. A volume that cannot sync a folder leaves the
    // delete as durable as the platform can confirm; any other failure says "deleted, durability unknown".
    let durable = match unix::sync_dir(&parent) {
        Ok(()) => true,
        Err(errno) => unix::fsync_is_best_effort(errno),
    };
    // `st_nlink` is `u64` on Linux and narrower elsewhere.
    #[allow(clippy::useless_conversion)]
    let link_count = (kind != EntryKind::Dir).then_some(u64::from(stat.st_nlink));
    Ok(RemoveReport {
        kind,
        size: if kind == EntryKind::File {
            u64::try_from(stat.st_size).unwrap_or(0)
        } else {
            0
        },
        link_count,
        base: base.clone(),
        relative_display: display::escape_capped(input),
        durable,
    })
}

/// Why a commit could not be made.
#[derive(Debug)]
pub(super) enum CommitFail {
    /// The target appeared while the commit was prepared.
    Exists,
    /// An operating-system error.
    Errno(Errno),
    /// An operating-system error from looking at the destination.
    AtDestination(Errno),
    /// A move that is refused with this kind (D434).
    Kind(SandboxErrorKind),
    /// A move that fails with an `Io` error of this kind (D434).
    Io(io::ErrorKind),
}

/// What the move knows about its source when the commit starts.
#[derive(Debug, Clone, Copy)]
pub(super) struct MoveCtx {
    /// The real path of `to`'s parent is the source's real path or below it (D434: `EINVAL` then means
    /// `IntoItself`).
    pub(super) into_itself: bool,
    /// `(dev, ino)` of the source, whatever its kind, from `statat(NOFOLLOW)`. The name is looked at again right
    /// before the commit and the destination right after it: a different identity or kind is `Changed` (R13).
    pub(super) source_id: (i128, i128),
    /// The kind of the source at that stat.
    pub(super) source_kind: EntryKind,
    /// Whether the `LinkUnlink` route may be used: only for a regular file (D402, SP-L1).
    pub(super) link_allowed: bool,
}

/// Who commits: a write of a new file, or a move (D402).
#[derive(Debug, Clone, Copy)]
pub(super) enum Route<'a> {
    /// `write_file`: the source is its own temp file, and one dir holds both names.
    Write,
    /// `rename`: two dirs, and the facts of the source.
    Move(&'a MoveCtx),
}

/// How a commit went.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Committed {
    /// The strategy that committed.
    pub(super) strategy: Commit,
    /// The source name could not be unlinked after the link (D402): the file has both names.
    pub(super) both_names_left: bool,
}

impl From<Commit> for CommitKind {
    fn from(strategy: Commit) -> Self {
        match strategy {
            Commit::NoReplace => CommitKind::NoReplace,
            Commit::LinkUnlink => CommitKind::LinkUnlink,
            Commit::StatRename => CommitKind::StatRename,
        }
    }
}

/// The identity of a stat, for comparing a name with the source that was seen.
fn identity(stat: &rustix::fs::Stat) -> (i128, i128) {
    (i128::from(stat.st_dev), i128::from(stat.st_ino))
}

/// Commits `from` (in `from_dir`) as the new name `to` (in `to_dir`), never replacing anything (S-M1, D158,
/// D402): `NOREPLACE`, then link and unlink, then a look and a rename. A strategy that is not usable here falls
/// to the next; a test can force one. The write passes one dir for both names.
pub(super) fn commit_chain(
    from_dir: BorrowedFd<'_>,
    from: &str,
    to_dir: BorrowedFd<'_>,
    to: &str,
    route: Route<'_>,
) -> Result<Committed, CommitFail> {
    match route {
        Route::Write => commit_write(from_dir, from, to_dir, to).map(|strategy| Committed {
            strategy,
            both_names_left: false,
        }),
        Route::Move(ctx) => commit_move(from_dir, from, to_dir, to, ctx),
    }
}

/// What a failed step of a move does next.
enum Step {
    /// The strategy is not supported here: try the next.
    Fallback,
    /// The commit fails.
    Fail(CommitFail),
}

/// The step after an errno of a move (D434), through the pure map.
fn step(errno: Errno, ctx: RenameCtx) -> Step {
    match change::rename_errno(errno, ctx) {
        RenameFail::Kind(kind) => Step::Fail(CommitFail::Kind(kind)),
        RenameFail::Io(kind) => Step::Fail(CommitFail::Io(kind)),
        RenameFail::Fallback => Step::Fallback,
    }
}

/// The move commit (D402, D434): `NOREPLACE`, then link and unlink for a regular file, then a look and a plain
/// rename. `EINVAL` is resolved before any fallback, and `EPERM` falls back only from the link of a file.
fn commit_move(
    from_dir: BorrowedFd<'_>,
    from: &str,
    to_dir: BorrowedFd<'_>,
    to: &str,
    ctx: &MoveCtx,
) -> Result<Committed, CommitFail> {
    // R13: the name is the object that was seen, right before the commit...
    if !is_source(from_dir, from, ctx) {
        return Err(CommitFail::Kind(SandboxErrorKind::Changed));
    }
    #[cfg(test)]
    unix::fire(unix::Point::BeforeCommit, from);
    let committed = commit_move_chain(from_dir, from, to_dir, to, ctx)?;
    // ...and the destination is that object right after it. The LinkUnlink route has its own check, which runs
    // before the old name is unlinked. A swap in the few syscalls between the look and the rename moves the
    // swapped object; it is put back where it was (best effort) and the call is `Changed`.
    if committed.strategy != Commit::LinkUnlink && !is_source(to_dir, to, ctx) {
        undo_move(from_dir, from, to_dir, to);
        return Err(CommitFail::Kind(SandboxErrorKind::Changed));
    }
    Ok(committed)
}

/// The strategies of the move, in order (the body of [`commit_move`] after the look at the source).
fn commit_move_chain(
    from_dir: BorrowedFd<'_>,
    from: &str,
    to_dir: BorrowedFd<'_>,
    to: &str,
    ctx: &MoveCtx,
) -> Result<Committed, CommitFail> {
    let forced = unix::forced_commit();
    let mut strategy = forced.unwrap_or(Commit::NoReplace);
    let rename_ctx = |file_link_route| RenameCtx {
        into_itself: ctx.into_itself,
        file_link_route,
    };
    loop {
        let may_fall = forced.is_none();
        #[cfg(test)]
        unix::record_commit(strategy);
        let done = |both_names_left| {
            Ok(Committed {
                strategy,
                both_names_left,
            })
        };
        match strategy {
            Commit::NoReplace => match unix::rename_noreplace_at(from_dir, from, to_dir, to) {
                Ok(()) => return done(false),
                Err(errno) => match step(errno, rename_ctx(false)) {
                    Step::Fallback if may_fall => {
                        // A link needs a regular file: a folder or a link goes straight to the look and rename.
                        strategy = if ctx.link_allowed {
                            Commit::LinkUnlink
                        } else {
                            Commit::StatRename
                        };
                    }
                    Step::Fallback => return Err(CommitFail::Errno(errno)),
                    Step::Fail(failed) => return Err(failed),
                },
            },
            Commit::LinkUnlink => {
                if !ctx.link_allowed {
                    return Err(CommitFail::Kind(SandboxErrorKind::Internal));
                }
                let source = ctx.source_id;
                match rustix::fs::linkat(from_dir, from, to_dir, to, AtFlags::empty()) {
                    Ok(()) => {
                        // The new name must be the file that was seen (SP-L1): a source swapped for a link
                        // would be linked as the link itself, and its name here is not what was approved.
                        match rustix::fs::statat(to_dir, to, AtFlags::SYMLINK_NOFOLLOW) {
                            Ok(stat) if identity(&stat) == source => {}
                            _ => {
                                let _ = rustix::fs::unlinkat(to_dir, to, AtFlags::empty());
                                return Err(CommitFail::Kind(SandboxErrorKind::Changed));
                            }
                        }
                        // The data is committed. Unlink the old name, once more if that fails (D402).
                        let left = rustix::fs::unlinkat(from_dir, from, AtFlags::empty()).is_err()
                            && rustix::fs::unlinkat(from_dir, from, AtFlags::empty()).is_err();
                        return done(left);
                    }
                    Err(errno) if may_fall && unix::link_unsupported(errno) => {
                        strategy = Commit::StatRename;
                    }
                    Err(errno) => match step(errno, rename_ctx(true)) {
                        Step::Fallback if may_fall => strategy = Commit::StatRename,
                        Step::Fallback => return Err(CommitFail::Errno(errno)),
                        Step::Fail(failed) => return Err(failed),
                    },
                }
            }
            Commit::StatRename => {
                match rustix::fs::statat(to_dir, to, AtFlags::SYMLINK_NOFOLLOW) {
                    Ok(_) => return Err(CommitFail::Kind(SandboxErrorKind::AlreadyExists)),
                    Err(Errno::NOENT) => {}
                    Err(errno) => return Err(CommitFail::AtDestination(errno)),
                }
                return match rustix::fs::renameat(from_dir, from, to_dir, to) {
                    Ok(()) => done(false),
                    Err(errno) => match step(errno, rename_ctx(false)) {
                        Step::Fallback => Err(CommitFail::Errno(errno)),
                        Step::Fail(failed) => Err(failed),
                    },
                };
            }
        }
    }
}

/// The write commit, unchanged by the move of `commit_new` (P1c.1 commit 1).
fn commit_write(
    from_dir: BorrowedFd<'_>,
    from: &str,
    to_dir: BorrowedFd<'_>,
    to: &str,
) -> Result<Commit, CommitFail> {
    let forced = unix::forced_commit();
    let mut strategy = forced.unwrap_or(Commit::NoReplace);
    loop {
        let may_fall = forced.is_none();
        #[cfg(test)]
        unix::record_commit(strategy);
        match strategy {
            Commit::NoReplace => match unix::rename_noreplace_at(from_dir, from, to_dir, to) {
                Ok(()) => return Ok(strategy),
                Err(Errno::EXIST) => return Err(CommitFail::Exists),
                Err(errno) if may_fall && unix::noreplace_unsupported(errno) => {
                    strategy = Commit::LinkUnlink;
                }
                Err(errno) => return Err(CommitFail::Errno(errno)),
            },
            Commit::LinkUnlink => {
                match rustix::fs::linkat(from_dir, from, to_dir, to, AtFlags::empty()) {
                    Ok(()) => {
                        // The data is committed. Unlink the old name, once more if that fails; a name that
                        // stays is hidden by `is_temp_name` and leaves the target with two links, which a
                        // later write refuses (documented).
                        if rustix::fs::unlinkat(from_dir, from, AtFlags::empty()).is_err() {
                            let _ = rustix::fs::unlinkat(from_dir, from, AtFlags::empty());
                        }
                        return Ok(strategy);
                    }
                    Err(Errno::EXIST) => return Err(CommitFail::Exists),
                    Err(errno) if may_fall && unix::link_unsupported(errno) => {
                        strategy = Commit::StatRename;
                    }
                    Err(errno) => return Err(CommitFail::Errno(errno)),
                }
            }
            Commit::StatRename => {
                match rustix::fs::statat(to_dir, to, AtFlags::SYMLINK_NOFOLLOW) {
                    Ok(_) => return Err(CommitFail::Exists),
                    Err(Errno::NOENT) => {}
                    Err(errno) => return Err(CommitFail::AtDestination(errno)),
                }
                return rustix::fs::renameat(from_dir, from, to_dir, to)
                    .map(|()| strategy)
                    .map_err(CommitFail::Errno);
            }
        }
    }
}

/// A failure of the move: the side it is about and what failed, or an error that is already complete.
enum Failed {
    On(MoveSide, Fail),
    Error(SandboxError),
}

/// Renames the source to the destination of `job` on two pinned parent fds (D401 to D409, D442 to D446). The
/// caller has run the front half of both sides. A folder source is scanned first (D409, `unix_scan`).
pub(super) fn rename(
    job: &MoveJob<'_>,
    options: &RenameOptions,
) -> Result<RenameReport, SandboxError> {
    counter::bump("rename");
    rename_inner(job, options).map_err(|failed| match failed {
        Failed::Error(error) => error,
        Failed::On(side, fail) => {
            let input = match side {
                MoveSide::From => job.from_input,
                MoveSide::To => job.to_input,
            };
            let error = fail
                .error(Op::Move, input)
                .with_op(Op::Move)
                .with_side(side);
            if error.kind() == SandboxErrorKind::ReplacedByOther {
                error.with_from(job.from_input)
            } else {
                error
            }
        }
    })
}

/// `(dev, ino)` of an open dir.
fn dir_identity(fd: &impl AsFd) -> Result<(i128, i128), Fail> {
    Ok(identity(&rustix::fs::fstat(fd)?))
}

/// D408 on the real path of a parent plus the name: a move never takes a guarded dir or an ancestor of one, whatever
/// the spelling that got here. A real path that cannot be read passes, as in `check_real_path`.
fn check_guarded(parent: &OwnedFd, name: &str, guards: &Guards) -> Result<(), Fail> {
    #[cfg(test)]
    if unix::ancestor_rule_off() {
        return Ok(());
    }
    let Some(real) = unix::real_path_of(parent) else {
        return Ok(());
    };
    let Some(text) = real.to_str() else {
        return Ok(());
    };
    let mut parts: Vec<&str> = text.split('/').filter(|c| !c.is_empty()).collect();
    parts.push(name);
    if change::contains_protected(&parts, guards) {
        Err(Fail::Kind(SandboxErrorKind::ContainsProtected))
    } else {
        Ok(())
    }
}

/// Whether the real path of the destination parent is the source or below it, for the `EINVAL` of a folder
/// rename (D434).
fn is_below(to_parent: &OwnedFd, from_parent: &OwnedFd, from_name: &str) -> bool {
    match (
        unix::real_path_of(to_parent),
        unix::real_path_of(from_parent),
    ) {
        (Some(to), Some(from)) => to.starts_with(from.join(from_name)),
        _ => false,
    }
}

/// A plain `renameat`, for a confirmed overwrite and a case-only change, with its errno resolved (D434).
fn plain_rename(
    from_parent: &OwnedFd,
    from: &str,
    to_parent: &OwnedFd,
    to: &str,
    into_itself: bool,
) -> Result<(), Fail> {
    rustix::fs::renameat(from_parent, from, to_parent, to).map_err(|errno| {
        let ctx = RenameCtx {
            into_itself,
            file_link_route: false,
        };
        match change::rename_errno(errno, ctx) {
            RenameFail::Kind(kind) => Fail::Kind(kind),
            RenameFail::Io(kind) => Fail::Io(io::Error::from(kind)),
            RenameFail::Fallback => Fail::from(errno),
        }
    })
}

/// A plain rename with the source checked before it and the destination after it, for a confirmed overwrite and a
/// case-only change (the other routes do the same inside `commit_chain`). A destination that is not the source
/// after a case-only change is put back; after an overwrite (`replaces`) the old file is already gone and
/// nothing can restore it, so the miss is told as it is and nothing is moved again.
fn plain_checked(
    from_parent: &OwnedFd,
    from: &str,
    to_parent: &OwnedFd,
    to: &str,
    ctx: &MoveCtx,
    replaces: bool,
) -> Result<(), Failed> {
    let changed = || Failed::On(MoveSide::From, Fail::Kind(SandboxErrorKind::Changed));
    if !is_source(from_parent.as_fd(), from, ctx) {
        return Err(changed());
    }
    #[cfg(test)]
    unix::fire(unix::Point::BeforeCommit, from);
    plain_rename(from_parent, from, to_parent, to, ctx.into_itself)
        .map_err(|fail| Failed::On(MoveSide::To, fail))?;
    if is_source(to_parent.as_fd(), to, ctx) {
        Ok(())
    } else if replaces {
        Err(Failed::On(
            MoveSide::To,
            Fail::Kind(SandboxErrorKind::ReplacedByOther),
        ))
    } else {
        undo_move(from_parent.as_fd(), from, to_parent.as_fd(), to);
        Err(changed())
    }
}

/// Whether `name` in `dir` is still the object that was seen (identity and kind, not following a link). A
/// `statat` error is "no" (fail closed).
fn is_source(dir: BorrowedFd<'_>, name: &str, ctx: &MoveCtx) -> bool {
    matches!(
        unix::stat_name(dir, name.as_bytes()),
        Ok(stat) if identity(&stat) == ctx.source_id && kind_of(stat.st_mode) == ctx.source_kind
    )
}

/// Best effort after a commit that moved something other than what was seen: put it back under its old name,
/// without replacing anything. What a plain rename replaced at the destination is gone (R13).
fn undo_move(from_dir: BorrowedFd<'_>, from: &str, to_dir: BorrowedFd<'_>, to: &str) {
    let _ = unix::rename_noreplace_at(to_dir, to, from_dir, from);
}

/// The side of a commit failure, for the rows.
#[cfg(test)]
pub(super) fn commit_side(failed: CommitFail) -> MoveSide {
    match commit_failed(failed) {
        Failed::On(side, _) => side,
        Failed::Error(_) => MoveSide::From,
    }
}

/// The side that a commit failure is about: the destination for what is there or what it is under, the source
/// for what changed under the call.
fn commit_failed(failed: CommitFail) -> Failed {
    match failed {
        CommitFail::Exists => Failed::On(MoveSide::To, Fail::Kind(SandboxErrorKind::AlreadyExists)),
        // A full or read-only destination, or a failed look at it, is about the destination.
        CommitFail::AtDestination(errno)
        | CommitFail::Errno(errno @ (Errno::NOSPC | Errno::DQUOT | Errno::ROFS)) => {
            Failed::On(MoveSide::To, Fail::from(errno))
        }
        CommitFail::Errno(errno) => Failed::On(MoveSide::From, Fail::from(errno)),
        CommitFail::Kind(
            kind @ (SandboxErrorKind::IntoItself
            | SandboxErrorKind::AlreadyExists
            | SandboxErrorKind::NotReplaced
            | SandboxErrorKind::CrossDevice),
        ) => Failed::On(MoveSide::To, Fail::Kind(kind)),
        CommitFail::Kind(kind) => Failed::On(MoveSide::From, Fail::Kind(kind)),
        CommitFail::Io(
            kind @ (io::ErrorKind::StorageFull
            | io::ErrorKind::QuotaExceeded
            | io::ErrorKind::ReadOnlyFilesystem),
        ) => Failed::On(MoveSide::To, Fail::Io(io::Error::from(kind))),
        CommitFail::Io(kind) => Failed::On(MoveSide::From, Fail::Io(io::Error::from(kind))),
    }
}

#[allow(clippy::too_many_lines)]
fn rename_inner(job: &MoveJob<'_>, options: &RenameOptions) -> Result<RenameReport, Failed> {
    let src = |fail: Fail| Failed::On(MoveSide::From, fail);
    let dst = |fail: Fail| Failed::On(MoveSide::To, fail);
    let (from_rest, to_rest) = (job.from.rest.components(), job.to.rest.components());
    // 2. Pin both bases.
    let from_pin = unix::pin(&job.from.base).map_err(src)?;
    let to_pin = unix::pin(&job.to.base).map_err(dst)?;
    // 3. Open both parents; the destination's missing levels are made only when asked (D158 rules, D402).
    let (from_parent, from_name) = unix::open_parent(from_pin.as_fd(), from_rest).map_err(src)?;
    let (to_parent, to_name, created_dirs) = if options.create_dirs {
        unix::create_parent(to_pin.as_fd(), to_rest, job.to.grant_new_dirs, &Expect::Any)
            .map_err(dst)?
    } else {
        let (fd, name) = unix::open_parent(to_pin.as_fd(), to_rest).map_err(dst)?;
        (fd, name, 0)
    };
    // 4. The file system and the real path of both parents: deny, `Alias`, and D408 again.
    unix::check_filesystem(&from_parent).map_err(src)?;
    unix::check_filesystem(&to_parent).map_err(dst)?;
    let below = |rest: &[String]| rest[..rest.len() - 1].to_vec();
    unix::check_real_path(
        &from_parent,
        &job.from.base,
        &below(from_rest),
        Some(from_name),
        &job.from.rest,
    )
    .map_err(src)?;
    unix::check_real_path(
        &to_parent,
        &job.to.base,
        &below(to_rest),
        Some(to_name),
        &job.to.rest,
    )
    .map_err(dst)?;
    check_guarded(&from_parent, from_name, &job.guards).map_err(src)?;
    check_guarded(&to_parent, to_name, &job.guards).map_err(dst)?;
    // 5. What the two names are: the kind, D413, the case-only decision (D406) and the overwrite checks.
    let from_stat = match rustix::fs::statat(&from_parent, from_name, AtFlags::SYMLINK_NOFOLLOW) {
        Ok(stat) => stat,
        Err(Errno::NOENT) => return Err(src(Fail::Kind(SandboxErrorKind::NotFound))),
        Err(errno) => return Err(src(errno.into())),
    };
    let from_kind = kind_of(from_stat.st_mode);
    if from_kind == EntryKind::Other {
        return Err(src(Fail::Kind(SandboxErrorKind::NotRegular)));
    }
    let euid = rustix::process::geteuid().as_raw();
    if from_stat.st_uid != euid {
        return Err(src(Fail::Kind(SandboxErrorKind::NotOwned)));
    }
    let to_stat = match rustix::fs::statat(&to_parent, to_name, AtFlags::SYMLINK_NOFOLLOW) {
        Ok(stat) => Some(stat),
        Err(Errno::NOENT) => None,
        Err(errno) => return Err(dst(errno.into())),
    };
    // `st_nlink` is `u64` on Linux and narrower elsewhere.
    #[allow(clippy::useless_conversion)]
    let from_links = u64::from(from_stat.st_nlink);
    let mut case_only = false;
    let mut replaced = None;
    let mut restamp = None;
    if let Some(to_stat) = &to_stat {
        let same = identity(&from_stat) == identity(to_stat);
        let one_parent =
            dir_identity(&from_parent).map_err(src)? == dir_identity(&to_parent).map_err(dst)?;
        if job.fold_equal && same {
            // Two names of one object under one parent: a case-only rename on a case-insensitive volume when
            // the object is a folder or has one name, and `SamePath` for two hard links (D406, D412).
            if one_parent
                && change::case_only(
                    identity(&from_stat),
                    identity(to_stat),
                    from_kind,
                    Some(from_links),
                    true,
                )
            {
                case_only = true;
            } else {
                return Err(dst(Fail::Kind(SandboxErrorKind::SamePath)));
            }
        }
        if !case_only {
            let to_kind = kind_of(to_stat.st_mode);
            if !options.overwrite {
                return Err(dst(Fail::Kind(SandboxErrorKind::AlreadyExists)));
            }
            // A folder or a link at the destination is never replaced (D403, D404), and a folder source
            // never replaces anything, whatever `overwrite` says.
            if to_kind != EntryKind::File {
                return Err(dst(Fail::Kind(SandboxErrorKind::NotReplaced)));
            }
            if from_kind == EntryKind::Dir {
                return Err(dst(Fail::Kind(SandboxErrorKind::AlreadyExists)));
            }
            #[allow(clippy::useless_conversion)]
            let to_links = u64::from(to_stat.st_nlink);
            unix::check_target(to_stat.st_uid, euid, to_links, FileType::RegularFile)
                .map_err(|kind| dst(Fail::Kind(kind)))?;
            if !Mode::from_bits_truncate(to_stat.st_mode).contains(Mode::WUSR) {
                return Err(dst(Fail::Io(io::Error::from(
                    io::ErrorKind::PermissionDenied,
                ))));
            }
            replaced = Some(u64::try_from(to_stat.st_size).unwrap_or(0));
            restamp = Some(unix::stamp(to_stat));
        }
    }
    // 6. A folder source: the depth-bounded deny-diff scan (D409).
    if from_kind == EntryKind::Dir {
        let prefix = |base: &CanonicalDir, rest: &[String]| -> Vec<String> {
            base.components()
                .into_iter()
                .map(str::to_owned)
                .chain(rest.iter().cloned())
                .collect()
        };
        let scan = ScanJob {
            parent: from_parent.as_fd(),
            name: from_name,
            input: job.from_input,
            old_prefix: prefix(&job.from.base, from_rest),
            new_prefix: prefix(&job.to.base, to_rest),
            protected: job.from.rest.protected(),
        };
        unix_scan::scan_tree(&scan, options).map_err(|mut error| {
            if error.input.is_none() {
                error = error
                    .with_input(job.from_input)
                    .with_op(Op::Move)
                    .with_side(MoveSide::From);
            }
            Failed::Error(error)
        })?;
    }
    // 7. The stop check right before the commit (D431). After the commit syscall the flag is ignored.
    #[cfg(test)]
    unix::fire(unix::Point::BeforeRename, from_name);
    if options
        .stop
        .as_ref()
        .is_some_and(|stop| stop.load(Ordering::SeqCst))
    {
        return Err(src(Fail::Kind(SandboxErrorKind::Stopped)));
    }
    // 8. The commit (D402, D442, D445). What was seen of the source is checked again right before it and the
    // destination is checked right after it (R13), so a name swapped in between is `Changed`, never moved
    // unscanned.
    let ctx = MoveCtx {
        into_itself: from_kind == EntryKind::Dir && is_below(&to_parent, &from_parent, from_name),
        source_id: identity(&from_stat),
        source_kind: from_kind,
        link_allowed: from_kind == EntryKind::File,
    };
    let (commit, both_names_left) = if case_only {
        plain_checked(&from_parent, from_name, &to_parent, to_name, &ctx, false)?;
        (CommitKind::CaseOnly, false)
    } else if let Some(want) = restamp {
        // A confirmed overwrite of a regular file: the name must still be the file that was checked (D403).
        match rustix::fs::statat(&to_parent, to_name, AtFlags::SYMLINK_NOFOLLOW) {
            Ok(stat) if unix::stamp(&stat) == want => {}
            Ok(_) | Err(Errno::NOENT) => return Err(dst(Fail::Kind(SandboxErrorKind::Changed))),
            Err(errno) => return Err(dst(errno.into())),
        }
        plain_checked(&from_parent, from_name, &to_parent, to_name, &ctx, true)?;
        (CommitKind::Replace, false)
    } else {
        let done = commit_chain(
            from_parent.as_fd(),
            from_name,
            to_parent.as_fd(),
            to_name,
            Route::Move(&ctx),
        )
        .map_err(commit_failed)?;
        (CommitKind::from(done.strategy), done.both_names_left)
    };
    // 9. Both parents are synced, best effort; two names left, or either sync failing, is not durable (D421).
    let synced =
        |result: Result<(), Errno>| result.map_or_else(unix::fsync_is_best_effort, |()| true);
    let from_synced = synced(unix::sync_dir(&from_parent));
    let to_synced = synced(unix::sync_dir(&to_parent));
    let shown = |rest: &[String]| display::escape_capped(&rest.join("/"));
    Ok(RenameReport {
        kind: from_kind,
        replaced,
        case_only,
        created_dirs,
        link_count: (from_kind != EntryKind::Dir).then_some(from_links),
        from_base: job.from.base.clone(),
        from_display: shown(from_rest),
        to_base: job.to.base.clone(),
        to_display: shown(to_rest),
        commit,
        both_names_left,
        durable: from_synced && to_synced && !both_names_left,
    })
}
