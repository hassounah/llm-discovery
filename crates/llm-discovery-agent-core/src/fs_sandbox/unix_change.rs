//! The unix delete and move (0012): `remove` and `rename` on pinned parent fds. The bodies land in P1b (remove)
//! and P1c (rename); until then both fail closed with `Internal` (P0.2).

use super::error::{SandboxError, SandboxErrorKind};
use super::{RemoveOptions, RemoveReport, RenameOptions, RenameReport};

/// Deletes a file, a link or an empty folder. A stub until P1b.
pub(super) fn remove(path: &str, options: &RemoveOptions) -> Result<RemoveReport, SandboxError> {
    let _ = (path, options);
    Err(SandboxError::path(SandboxErrorKind::Internal))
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
