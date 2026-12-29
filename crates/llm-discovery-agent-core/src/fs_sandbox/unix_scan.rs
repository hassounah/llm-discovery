//! The unix depth-bounded deny-diff scan of a folder move (D409), on held fds. The body lands in P1d (dev-2); until
//! then `scan_tree` fails closed with `Internal` (P0.2), which is the fail-closed folder guard of `rename`
//! (P1c.2).

use std::os::fd::BorrowedFd;

use super::RenameOptions;
use super::deny::ProtectedSet;
use super::error::{SandboxError, SandboxErrorKind};

/// What the scan needs of a folder move, taken from the front half and the pinned source parent.
#[derive(Debug)]
#[expect(
    dead_code,
    reason = "the fields are read by the scan body of P1d, which removes this"
)]
pub(super) struct ScanJob<'a> {
    /// The source's parent, open. The scan opens the folder itself from it with `RDONLY | DIRECTORY | NOFOLLOW`.
    pub(super) parent: BorrowedFd<'a>,
    /// The folder's name in `parent`.
    pub(super) name: &'a str,
    /// The components of the folder's real path: the base plus the source's rest. Every `old_full` of the scan
    /// is this plus the relative path.
    pub(super) old_prefix: Vec<String>,
    /// The components of the folder's new path: the destination's base plus its rest.
    pub(super) new_prefix: Vec<String>,
    /// The protected dirs of the sandbox, for `deny::hits` and `deny::scan_depth`.
    pub(super) protected: &'a ProtectedSet,
}

/// Walks the source folder to the bounded depth and compares the deny verdicts of the old and the new path of
/// every entry. A stub until P1d; it is called by `rename`, so a folder move fails closed until then.
pub(super) fn scan_tree(job: &ScanJob<'_>, options: &RenameOptions) -> Result<(), SandboxError> {
    let _ = (job, options);
    Err(SandboxError::path(SandboxErrorKind::Internal))
}
