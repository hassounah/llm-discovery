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

use std::io;
use std::os::fd::{AsFd, BorrowedFd};
use std::sync::atomic::Ordering;

use rustix::fs::{AtFlags, FileType, Mode};
use rustix::io::Errno;

use super::canonical::{CanonicalDir, counter};
use super::change::{self, UnlinkFail};
use super::display;
use super::error::{SandboxError, SandboxErrorKind};
use super::permit::Rest;
use super::unix::{self, Commit, Fail};
use super::{EntryKind, RemoveOptions, RemoveReport, RenameOptions, RenameReport};

/// Deletes the file, link or empty folder `rest` below `base` (D400). The caller has run the front half.
pub(super) fn remove(
    base: &CanonicalDir,
    rest: &Rest,
    options: &RemoveOptions,
) -> Result<RemoveReport, SandboxError> {
    counter::bump("remove");
    let input = rest.components().join("/");
    remove_inner(base, rest, options, &input).map_err(|fail| fail.error(rest.op(), &input))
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
    input: &str,
) -> Result<RemoveReport, Fail> {
    let pinned = unix::pin(base)?;
    let (parent, name) = unix::open_parent(pinned.as_fd(), rest.components())?;
    unix::check_filesystem(&parent)?;
    let parents = &rest.components()[..rest.components().len() - 1];
    unix::check_real_path(&parent, base, parents, Some(name), rest)?;
    let stat = match rustix::fs::statat(&parent, name, AtFlags::SYMLINK_NOFOLLOW) {
        Ok(stat) => stat,
        Err(Errno::NOENT) => return Err(Fail::Kind(SandboxErrorKind::NotFound)),
        Err(errno) => return Err(errno.into()),
    };
    let kind = kind_of(stat.st_mode);
    match kind {
        // A pipe, socket or device is never opened, and never removed (D400).
        EntryKind::Other => return Err(Fail::Kind(SandboxErrorKind::NotRegular)),
        EntryKind::File | EntryKind::Dir => {
            // D413: a name the euid does not own is `NotOwned`; a file without the owner write bit is refused
            // (B-H1), though `unlinkat` itself would not care.
            if stat.st_uid != rustix::process::geteuid().as_raw() {
                return Err(Fail::Kind(SandboxErrorKind::NotOwned));
            }
            if kind == EntryKind::File
                && !Mode::from_bits_truncate(stat.st_mode).contains(Mode::WUSR)
            {
                return Err(Fail::Io(io::Error::from(io::ErrorKind::PermissionDenied)));
            }
        }
        EntryKind::Symlink => {}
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
}

/// Who commits: the write of a new file (a temp name in the target's own dir), P1c.1 commit 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Route {
    /// `write_file`: the source is its own temp file, and one dir holds both names.
    Write,
}

/// Commits `from` (in `from_dir`) as the new name `to` (in `to_dir`), never replacing anything (S-M1, D158,
/// D402): `NOREPLACE`, then link and unlink, then a look and a rename. A strategy that is not usable here falls
/// to the next; a test can force one. The write passes one dir for both names.
pub(super) fn commit_chain(
    from_dir: BorrowedFd<'_>,
    from: &str,
    to_dir: BorrowedFd<'_>,
    to: &str,
    route: Route,
) -> Result<(), CommitFail> {
    let Route::Write = route;
    let forced = unix::forced_commit();
    let mut strategy = forced.unwrap_or(Commit::NoReplace);
    loop {
        let may_fall = forced.is_none();
        #[cfg(test)]
        unix::record_commit(strategy);
        match strategy {
            Commit::NoReplace => match unix::rename_noreplace_at(from_dir, from, to_dir, to) {
                Ok(()) => return Ok(()),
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
                        return Ok(());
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
                    Err(errno) => return Err(CommitFail::Errno(errno)),
                }
                return rustix::fs::renameat(from_dir, from, to_dir, to).map_err(CommitFail::Errno);
            }
        }
    }
}

/// Renames `from` to `to`. A stub until P1c.2.
pub(super) fn rename(
    from: &str,
    to: &str,
    options: &RenameOptions,
) -> Result<RenameReport, SandboxError> {
    let _ = (from, to, options);
    Err(SandboxError::path(SandboxErrorKind::Internal))
}
