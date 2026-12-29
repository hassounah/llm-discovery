//! The portable (Windows best-effort) delete and move (0012), written on `std::fs` so that it also runs in the unit
//! tests on unix. `remove` is here (P2.1); the bodies of `rename` and the scan land in P2.2 and P2.3 and fail
//! closed with `Internal` until then (P0.2).
//!
//! **Remove order (D400, D413, D439, D431).** The front half has already run. Then: pin the base, walk the
//! parents with `symlink_metadata` per component, pin the parent by its creation time, read the real path back
//! (deny and `Alias`), read the target with `symlink_metadata`, check the stop flag, and remove. Every step after
//! the pin resolves a path again, so this is best effort (the documented windows of TRD 5.3); the pins make a
//! swap visible, they cannot make it impossible.

use std::fs::{self, Metadata};
use std::io;
use std::sync::atomic::Ordering;

use super::canonical::{CanonicalDir, counter};
use super::change;
use super::display;
use super::error::{SandboxError, SandboxErrorKind};
use super::permit::Rest;
use super::portable::{self, Fail};
use super::{EntryKind, Expect, RemoveOptions, RemoveReport, RenameOptions, RenameReport};

/// `FILE_ATTRIBUTE_DIRECTORY`: set on a real folder, and on a folder symlink or junction.
const DIRECTORY: u32 = 0x10;

/// `dwFileAttributes` of `meta`, through the one reader of the delete and the move. A test can make it return a
/// placeholder's attributes (SP-M2); in a production build it is a plain read.
fn attributes_of(meta: &Metadata) -> u32 {
    #[cfg(test)]
    if let Some(forced) = portable::hooks::attributes_override() {
        return forced;
    }
    portable::attributes(meta)
}

/// What the name is, for the delete. A link or junction is `Symlink`; any other reparse point is refused.
fn kind_of(meta: &Metadata) -> Result<EntryKind, Fail> {
    let attributes = attributes_of(meta);
    if let Some(kind) = portable::classify(attributes, meta.file_type().is_symlink()) {
        if kind != SandboxErrorKind::Symlink {
            return Err(Fail::Kind(kind));
        }
        return Ok(EntryKind::Symlink);
    }
    if meta.is_dir() {
        Ok(EntryKind::Dir)
    } else if meta.is_file() {
        Ok(EntryKind::File)
    } else {
        Ok(EntryKind::Other)
    }
}

/// What an `io::Error` of a removal is: `NotFound` and the kinds of `change::io_kind_map` are refusals of their
/// own, everything else is an `Io` error.
fn removal_failed(source: io::Error) -> Fail {
    if source.kind() == io::ErrorKind::NotFound {
        return Fail::Kind(SandboxErrorKind::NotFound);
    }
    match change::io_kind_map(source.kind()) {
        Some(kind) => Fail::Kind(kind),
        None => Fail::Io(source),
    }
}

/// D439: a file with the READONLY attribute is `Io(PermissionDenied)`, because `remove_file` removes it anyway.
fn refuse_read_only(meta: &Metadata) -> Result<(), Fail> {
    if meta.permissions().readonly() {
        Err(Fail::Io(io::Error::from(io::ErrorKind::PermissionDenied)))
    } else {
        Ok(())
    }
}

/// Deletes a file, a link or an empty folder: `rest` is the permit below `base`, after the front half (D400).
pub(super) fn remove(
    base: &CanonicalDir,
    rest: &Rest,
    options: &RemoveOptions,
) -> Result<RemoveReport, SandboxError> {
    counter::bump("remove");
    let input = rest.components().join("/");
    remove_inner(base, rest, options, &input).map_err(|fail| fail.error(rest.op(), &input))
}

fn remove_inner(
    base: &CanonicalDir,
    rest: &Rest,
    options: &RemoveOptions,
    input: &str,
) -> Result<RemoveReport, Fail> {
    portable::pin(base)?;
    let below = rest.components();
    let (parent, name, _made) =
        portable::open_parent(base.path(), below, false, None, Expect::Any)?;
    let parents = &below[..below.len() - 1];
    // The parent is pinned by its creation time, then its real path is read back: deny and `Alias`.
    let handle = portable::dir_handle(parent.clone(), parents.to_vec(), rest.protected_arc())?;
    portable::check_real(
        &parent,
        &portable::expected(base, parents),
        Some(name),
        rest.op(),
        rest.protected(),
    )?;
    let target = parent.join(name);
    let meta = portable::lstat(&target)?;
    let kind = kind_of(&meta)?;
    let is_folder = meta.is_dir() || attributes_of(&meta) & DIRECTORY != 0;
    match kind {
        // A pipe, a socket or a device is never removed (D400).
        EntryKind::Other => return Err(Fail::Kind(SandboxErrorKind::NotRegular)),
        EntryKind::File => refuse_read_only(&meta)?,
        EntryKind::Dir | EntryKind::Symlink => {}
    }
    // The parent is still the folder that was checked, right before the op.
    portable::recheck_dir(&handle)?;
    // D431: the last look at the flag before the commit. After the op the flag is ignored.
    if options
        .stop
        .as_ref()
        .is_some_and(|stop| stop.load(Ordering::SeqCst))
    {
        return Err(Fail::Kind(SandboxErrorKind::Stopped));
    }
    let removed = if is_folder {
        fs::remove_dir(&target)
    } else {
        fs::remove_file(&target)
    };
    removed.map_err(removal_failed)?;
    Ok(RemoveReport {
        kind,
        size: if kind == EntryKind::File {
            meta.len()
        } else {
            0
        },
        link_count: None,
        base: base.clone(),
        relative_display: display::escape_capped(input),
        durable: portable::WINDOWS_DURABLE,
    })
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
