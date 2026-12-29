//! The unix depth-bounded deny-diff scan of a folder move (0012, D409), on held fds.
//!
//! **Walk (D409, D444).** The source folder is opened `RDONLY | DIRECTORY | NOFOLLOW` from its pinned parent. The
//! walk then goes down on held fds, one per level (at most `D + 3` with the two parents and the source), and
//! every entry up to depth `D` goes through [`scan_core::visit`](super::scan_core::visit), which compares the deny
//! kinds of the old and the new path. Nothing deeper than `D` is looked at (R14), and a link is judged by its
//! name and never followed.
//!
//! **Accounting.** Every entry that is visited counts against the cap, in a fixed order (names sorted bytewise),
//! and the cap trips on entry `cap + 1`. The stop flag is polled once per directory and every 256 entries
//! (D431). After the walk the source's name is looked at again: it must still be the folder that was walked
//! (`Changed`).

use std::os::fd::{AsFd, BorrowedFd, OwnedFd};
use std::sync::atomic::Ordering;

use rustix::fs::{AtFlags, FileType, Mode, OFlags};
use rustix::io::Errno;

use super::deny::ProtectedSet;
use super::error::{MoveSide, Op, SandboxError, SandboxErrorKind};
use super::scan_core::{ScanCtx, Visit, visit};
use super::unix::{self, Fail};
use super::{MAX_MOVE_TREE_ENTRIES, RenameOptions};

/// The stop flag is polled every this many entries, besides once per directory (D431).
const POLL_EVERY: usize = 256;

/// What the scan needs of a folder move, taken from the front half and the pinned source parent.
#[derive(Debug)]
pub(super) struct ScanJob<'a> {
    /// The source's parent, open. The scan opens the folder itself from it with `RDONLY | DIRECTORY | NOFOLLOW`.
    pub(super) parent: BorrowedFd<'a>,
    /// The folder's name in `parent`.
    pub(super) name: &'a str,
    /// The model's text of the source, for the errors.
    pub(super) input: &'a str,
    /// The components of the folder's real path: the base plus the source's rest. Every `old_full` of the scan
    /// is this plus the relative path.
    pub(super) old_prefix: Vec<String>,
    /// The components of the folder's new path: the destination's base plus its rest.
    pub(super) new_prefix: Vec<String>,
    /// The protected dirs of the sandbox, for `deny::hits` and `deny::scan_depth`.
    pub(super) protected: &'a ProtectedSet,
}

/// The state of one walk.
struct Walk<'a> {
    ctx: ScanCtx<'a>,
    options: &'a RenameOptions,
    cap: usize,
    seen: usize,
    rel: Vec<String>,
}

impl Walk<'_> {
    /// `Stopped` when the flag is set.
    fn poll(&self) -> Result<(), Fail> {
        if self
            .options
            .stop
            .as_ref()
            .is_some_and(|stop| stop.load(Ordering::SeqCst))
        {
            Err(Fail::Kind(SandboxErrorKind::Stopped))
        } else {
            Ok(())
        }
    }

    /// Judges and walks the entries of `dir`, whose device is `dev`. Its own depth is `self.rel.len()`.
    fn dir(&mut self, dir: BorrowedFd<'_>, dev: i128) -> Result<(), Fail> {
        self.poll()?;
        // At most as many names as the cap still allows, and one more to trip it.
        let room = self.cap.saturating_sub(self.seen).saturating_add(1);
        let mut names = read_names(dir, room)?;
        names.sort_unstable();
        for bytes in names {
            self.seen += 1;
            if self.seen > self.cap {
                return Err(Fail::Kind(SandboxErrorKind::TreeTooLarge));
            }
            if self.seen.is_multiple_of(POLL_EVERY) {
                self.poll()?;
            }
            #[cfg(test)]
            unix::fire(unix::Point::ScanEntry, &String::from_utf8_lossy(&bytes));
            // Inside `D` a name must be text: a deny rule cannot be applied to bytes (D409 step 3).
            let Ok(name) = String::from_utf8(bytes) else {
                return Err(Fail::Kind(SandboxErrorKind::NonUtf8));
            };
            let stat = match rustix::fs::statat(dir, name.as_str(), AtFlags::SYMLINK_NOFOLLOW) {
                Ok(stat) => stat,
                // Gone since it was listed: nothing there to move.
                Err(Errno::NOENT) => continue,
                Err(errno) => return Err(errno.into()),
            };
            self.rel.push(name);
            let result = self.entry(dir, dev, &stat);
            self.rel.pop();
            result?;
        }
        Ok(())
    }

    /// Judges the entry `self.rel` (the last component is its name in `dir`) and walks into it when it is a
    /// folder above `D`.
    fn entry(
        &mut self,
        dir: BorrowedFd<'_>,
        dev: i128,
        stat: &rustix::fs::Stat,
    ) -> Result<(), Fail> {
        let parts: Vec<&str> = self.rel.iter().map(String::as_str).collect();
        let step = visit(&self.ctx, &parts, parts.len()).map_err(Fail::Kind)?;
        let is_dir = FileType::from_raw_mode(stat.st_mode) == FileType::Directory;
        if !is_dir {
            return Ok(());
        }
        if unix::is_other_mount(dev, i128::from(stat.st_dev)) {
            return Err(Fail::Kind(SandboxErrorKind::MountBoundary));
        }
        if step != Visit::Descend {
            return Ok(());
        }
        let name = self.rel.last().map(String::as_str).unwrap_or_default();
        let child = match rustix::fs::openat(
            dir,
            name,
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
            Mode::empty(),
        ) {
            Ok(fd) => fd,
            // A link or a file took the name since it was looked at.
            Err(Errno::LOOP | Errno::NOTDIR | Errno::NOENT) => {
                return Err(Fail::Kind(SandboxErrorKind::Changed));
            }
            Err(errno) => return Err(errno.into()),
        };
        let opened = rustix::fs::fstat(&child)?;
        if identity(&opened) != identity(stat) {
            return Err(Fail::Kind(SandboxErrorKind::Changed));
        }
        self.dir(child.as_fd(), i128::from(opened.st_dev))
    }
}

/// `(dev, ino)` of a stat.
fn identity(stat: &rustix::fs::Stat) -> (i128, i128) {
    (i128::from(stat.st_dev), i128::from(stat.st_ino))
}

/// The names of `dir` as bytes, `.` and `..` left out, at most `limit` of them. The reader is closed before the
/// caller walks into a child, so the walk holds one fd per level.
fn read_names(dir: BorrowedFd<'_>, limit: usize) -> Result<Vec<Vec<u8>>, Fail> {
    let reader = rustix::fs::Dir::read_from(dir)?;
    let mut names = Vec::new();
    for item in reader {
        let item = item?;
        let bytes = item.file_name().to_bytes();
        if bytes == b"." || bytes == b".." {
            continue;
        }
        if names.len() >= limit {
            break;
        }
        names.push(bytes.to_vec());
    }
    Ok(names)
}

/// Walks the source folder to the bounded depth and compares the deny verdicts of the old and the new path of
/// every entry (D409). An error names the source side of the move.
pub(super) fn scan_tree(job: &ScanJob<'_>, options: &RenameOptions) -> Result<(), SandboxError> {
    walk(job, options).map_err(|fail| {
        fail.error(Op::Move, job.input)
            .with_op(Op::Move)
            .with_side(MoveSide::From)
    })
}

fn walk(job: &ScanJob<'_>, options: &RenameOptions) -> Result<(), Fail> {
    let source: OwnedFd = match rustix::fs::openat(
        job.parent,
        job.name,
        OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::empty(),
    ) {
        Ok(fd) => fd,
        // It was a folder when `rename` looked at it.
        Err(Errno::LOOP | Errno::NOTDIR | Errno::NOENT) => {
            return Err(Fail::Kind(SandboxErrorKind::Changed));
        }
        Err(errno) => return Err(errno.into()),
    };
    let opened = rustix::fs::fstat(&source)?;
    let old: Vec<&str> = job.old_prefix.iter().map(String::as_str).collect();
    let new: Vec<&str> = job.new_prefix.iter().map(String::as_str).collect();
    let mut state = Walk {
        ctx: ScanCtx::new(&old, &new, job.protected),
        options,
        cap: options.max_tree_entries.unwrap_or(MAX_MOVE_TREE_ENTRIES),
        seen: 0,
        rel: Vec::new(),
    };
    state.dir(source.as_fd(), i128::from(opened.st_dev))?;
    #[cfg(test)]
    unix::fire(unix::Point::AfterScan, job.name);
    // The name must still be the folder that was walked.
    match rustix::fs::statat(job.parent, job.name, AtFlags::SYMLINK_NOFOLLOW) {
        Ok(now) if identity(&now) == identity(&opened) => Ok(()),
        Ok(_) | Err(Errno::NOENT) => Err(Fail::Kind(SandboxErrorKind::Changed)),
        Err(errno) => Err(errno.into()),
    }
}
