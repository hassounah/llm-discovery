//! The unix depth-bounded deny-diff scan of a folder move (D409), on held fds. The body lands in P1d (dev-2); until
//! then `scan_tree` fails closed with `Internal` (P0.2).

use super::RenameOptions;
use super::error::{SandboxError, SandboxErrorKind};

/// Walks the source folder to the bounded depth and compares the deny verdicts of the old and the new path of
/// every entry. A stub until P1d; it is called by P1c.2's rename.
#[cfg_attr(not(test), expect(dead_code, reason = "called by P1c.2"))]
pub(super) fn scan_tree(options: &RenameOptions) -> Result<(), SandboxError> {
    let _ = options;
    Err(SandboxError::path(SandboxErrorKind::Internal))
}
