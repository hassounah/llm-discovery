//! The unix resolver (D141, D142, D143, D144): the fd walk, the final open, the atomic write and the listing.
//!
//! Every path-based open here is `NOFOLLOW` and `CLOEXEC`, and no path string is resolved again once the pinned
//! dir is open. A resolver takes a `&Rest`, so it cannot run before the deny check. Owners of the bodies:
//! step 4 (`resolve`), step 5 (`write`) and step 6 (`entries`, `open_child`).

use super::canonical::{CanonicalDir, counter};
use super::error::{SandboxError, SandboxErrorKind};
use super::permit::Rest;
use super::{How, Listing, Resolved, SandboxDir, WriteOptions, WriteReport};

/// An open directory: its fd, and the `st_dev` that a listing child is compared with.
#[derive(Debug)]
pub(super) struct DirHandle {
    _stub: (), // STUB(step 4): an `OwnedFd` and the `st_dev`.
}

/// Resolves `rest` below the pinned `base` on held fds, and opens what `how` asks for.
pub(super) fn resolve(
    base: &CanonicalDir,
    rest: &Rest,
    how: How,
) -> Result<Resolved, SandboxError> {
    counter::bump("resolve");
    let _ = (base, rest, how);
    Err(SandboxError::path(SandboxErrorKind::Unimplemented)) // STUB(step 4)
}

/// Writes `contents` to `rest` below `base` as an atomic create-or-replace. `grant_new_dirs` bounds the new
/// levels a `Target` grant allows.
pub(super) fn write(
    base: &CanonicalDir,
    rest: &Rest,
    contents: &[u8],
    options: &WriteOptions,
    grant_new_dirs: Option<usize>,
) -> Result<WriteReport, SandboxError> {
    counter::bump("write");
    let _ = (base, rest, contents, options, grant_new_dirs);
    Err(SandboxError::path(SandboxErrorKind::Unimplemented)) // STUB(step 5)
}

/// The listing of `dir`: names sorted bytewise, the first `limit` kept, then lstat'ed (D162).
pub(super) fn entries(dir: &SandboxDir, limit: usize) -> Result<Listing, SandboxError> {
    counter::bump("entries");
    let _ = (dir, limit);
    Err(SandboxError::path(SandboxErrorKind::Unimplemented)) // STUB(step 6)
}

/// Opens the child `name` of `dir`, as a directory or a file according to `how` (`Dir` or `Read`).
pub(super) fn open_child(dir: &SandboxDir, name: &str, how: How) -> Result<Resolved, SandboxError> {
    counter::bump("open_child");
    let _ = (dir, name, how);
    Err(SandboxError::path(SandboxErrorKind::Unimplemented)) // STUB(step 6)
}
