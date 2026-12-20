//! The Windows best-effort resolver (D146, D169): the same seams as `unix.rs`, on paths.
//!
//! Windows has no fd walk, so every component is checked with `symlink_metadata`, and the real path after the
//! open is mandatory. It is compiled only where `unix` is not set. Owner of the bodies: step 7.

use std::path::PathBuf;

use super::canonical::{CanonicalDir, counter};
use super::error::{SandboxError, SandboxErrorKind};
use super::permit::Rest;
use super::{How, Listing, Resolved, SandboxDir, WriteOptions, WriteReport};

/// An open directory: its path (Windows holds no fd for a walk).
#[derive(Debug)]
pub(super) struct DirHandle {
    _stub: Option<PathBuf>, // STUB(step 7): the verbatim path and its creation time.
}

/// Resolves `rest` below `base`, and opens what `how` asks for.
pub(super) fn resolve(
    base: &CanonicalDir,
    rest: &Rest,
    how: How,
) -> Result<Resolved, SandboxError> {
    counter::bump("resolve");
    let _ = (base, rest, how);
    Err(SandboxError::path(SandboxErrorKind::Unimplemented)) // STUB(step 7)
}

/// Writes `contents` to `rest` below `base` as a create-or-replace. `grant_new_dirs` bounds the new levels a
/// `Target` grant allows.
pub(super) fn write(
    base: &CanonicalDir,
    rest: &Rest,
    contents: &[u8],
    options: &WriteOptions,
    grant_new_dirs: Option<usize>,
) -> Result<WriteReport, SandboxError> {
    counter::bump("write");
    let _ = (base, rest, contents, options, grant_new_dirs);
    Err(SandboxError::path(SandboxErrorKind::Unimplemented)) // STUB(step 7)
}

/// The listing of `dir`: names sorted, the first `limit` kept, then lstat'ed.
pub(super) fn entries(dir: &SandboxDir, limit: usize) -> Result<Listing, SandboxError> {
    counter::bump("entries");
    let _ = (dir, limit);
    Err(SandboxError::path(SandboxErrorKind::Unimplemented)) // STUB(step 7)
}

/// Opens the child `name` of `dir`, as a directory or a file according to `how` (`Dir` or `Read`).
pub(super) fn open_child(dir: &SandboxDir, name: &str, how: How) -> Result<Resolved, SandboxError> {
    counter::bump("open_child");
    let _ = (dir, name, how);
    Err(SandboxError::path(SandboxErrorKind::Unimplemented)) // STUB(step 7)
}
