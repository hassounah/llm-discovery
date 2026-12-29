//! Apple targets: the post-open real path from `getpath`, the `f_fstypename` check, and the `renameat_with`
//! flag. Kept minimal; everything else is shared unix code that Linux compiles too. Owner of the body: step 4
//! (step 5 adds the rename flag).

use std::ffi::OsString;
use std::io;
use std::os::fd::{BorrowedFd, OwnedFd};
use std::os::unix::ffi::OsStringExt;
use std::path::PathBuf;

use rustix::fs::{OFlags, RenameFlags};
use rustix::io::Errno;

use super::unix::Beneath;

/// Renames `from` below `from_dir` to `to` below `to_dir` (`RENAME_EXCL`), and fails with `EEXIST` when `to`
/// exists (S-M1, D158, D402). The two dirs are one for a write.
pub(super) fn rename_noreplace_at(
    from_dir: BorrowedFd<'_>,
    from: &str,
    to_dir: BorrowedFd<'_>,
    to: &str,
) -> Result<(), Errno> {
    rustix::fs::renameat_with(from_dir, from, to_dir, to, RenameFlags::NOREPLACE)
}

/// An intermediate directory of a walk is opened `RDONLY`: macOS has no `O_PATH`, and a `0711` directory
/// therefore gives `Io(permission denied)` there (documented; H71 is Linux only).
pub(super) const INTERMEDIATE: OFlags = OFlags::empty();

/// macOS has no `openat2`: every open walks.
pub(super) fn open_beneath(_dir: BorrowedFd<'_>, _rel: &str, _flags: OFlags) -> Beneath {
    Beneath::Walk
}

/// Whether `name` is a device or automount file system that is never readable.
pub(super) fn is_special_name(name: &str) -> bool {
    matches!(name, "devfs" | "autofs")
}

/// Whether `fd` is on a device or automount file system (`f_fstypename` of `devfs` or `autofs`).
pub(super) fn is_special_fs(fd: BorrowedFd<'_>) -> io::Result<bool> {
    let stat = rustix::fs::fstatfs(fd)?;
    let bytes: Vec<u8> = stat
        .f_fstypename
        .iter()
        .take_while(|c| **c != 0)
        .map(|c| u8::from_ne_bytes(c.to_ne_bytes()))
        .collect();
    Ok(is_special_name(&String::from_utf8_lossy(&bytes)))
}

/// The real path of the open file `fd`, from `getpath`. `None` when it cannot be read: on unix that passes.
pub(super) fn real_path(fd: &OwnedFd) -> Option<PathBuf> {
    let path = rustix::fs::getpath(fd).ok()?;
    Some(PathBuf::from(OsString::from_vec(path.into_bytes())))
}
