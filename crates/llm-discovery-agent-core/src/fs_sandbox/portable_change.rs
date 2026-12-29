//! The portable (Windows best-effort) delete and move (0012), written on `std::fs` so that it also runs in the unit
//! tests on unix. The bodies land in P2; until then every call fails closed with `Internal` (P0.2).

use super::error::{SandboxError, SandboxErrorKind};
use super::{RemoveOptions, RemoveReport, RenameOptions, RenameReport};

/// Deletes a file, a link or an empty folder. A stub until P2.1.
pub(super) fn remove(path: &str, options: &RemoveOptions) -> Result<RemoveReport, SandboxError> {
    let _ = (path, options);
    Err(SandboxError::path(SandboxErrorKind::Internal))
}

/// Renames `from` to `to`. A stub until P2.2.
pub(super) fn rename(
    from: &str,
    to: &str,
    options: &RenameOptions,
) -> Result<RenameReport, SandboxError> {
    let _ = (from, to, options);
    Err(SandboxError::path(SandboxErrorKind::Internal))
}

/// The portable deny-diff scan of a folder move. A stub until P2.3.
#[cfg_attr(not(test), expect(dead_code, reason = "called by P2.2"))]
pub(super) fn scan_tree(options: &RenameOptions) -> Result<(), SandboxError> {
    let _ = options;
    Err(SandboxError::path(SandboxErrorKind::Internal))
}
