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
use std::path::Path;
use std::sync::atomic::Ordering;

use super::canonical::{self, CanonicalDir, counter};
use super::change::{self, Guards};
use super::deny::ProtectedSet;
use super::display;
use super::error::{MoveSide, Op, SandboxError, SandboxErrorKind};
use super::lexical::MoveJob;
use super::permit::Rest;
use super::portable::{self, Fail};
use super::scan_core::{ScanCtx, Visit, visit};
use super::{
    CommitKind, EntryKind, Expect, MAX_MOVE_TREE_ENTRIES, RemoveOptions, RemoveReport,
    RenameOptions, RenameReport,
};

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
    guards: &Guards,
) -> Result<RemoveReport, SandboxError> {
    counter::bump("remove");
    let input = rest.components().join("/");
    remove_inner(base, rest, options, guards, &input).map_err(|fail| fail.error(rest.op(), &input))
}

fn remove_inner(
    base: &CanonicalDir,
    rest: &Rest,
    options: &RemoveOptions,
    guards: &Guards,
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
    // D408 on the real path, as a move does.
    check_guarded(&parent, name, guards)?;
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

/// A failure of the move: the side it is about and what failed, or an error that is already complete.
enum Failed {
    On(MoveSide, Fail),
    Error(SandboxError),
}

/// The real components of `path`, read back, or `None` when it cannot be read.
fn real_parts(path: &Path) -> Option<Vec<String>> {
    let real = fs::canonicalize(path).ok()?;
    Some(
        canonical::split_components(real.to_str()?)
            .into_iter()
            .map(str::to_owned)
            .collect(),
    )
}

/// D408 on the real path of a parent plus the name: a move never takes a guarded dir or an ancestor of one,
/// whatever the spelling that got here. A real path that cannot be read passes, as in `check_real`.
fn check_guarded(parent: &Path, name: &str, guards: &Guards) -> Result<(), Fail> {
    #[cfg(all(test, unix))]
    if super::unix::ancestor_rule_off() {
        return Ok(());
    }
    let Some(parts) = real_parts(parent) else {
        return Ok(());
    };
    let mut full: Vec<&str> = parts.iter().map(String::as_str).collect();
    full.push(name);
    if change::contains_protected(&full, guards) {
        Err(Fail::Kind(SandboxErrorKind::ContainsProtected))
    } else {
        Ok(())
    }
}

/// What a failed `fs::rename` or `hard_link` is: the kinds of `change::io_kind_map` are refusals of their own,
/// everything else is an `Io` error.
fn commit_failed(source: io::Error) -> Fail {
    match change::io_kind_map(source.kind()) {
        Some(kind) => Fail::Kind(kind),
        None => Fail::Io(source),
    }
}

/// Renames the source to the destination of `job` (D402 to D409, D422, D439, D442 to D446). The caller has run
/// the front half of both sides. Everything after the two pins resolves a path again, so this is best effort
/// (TRD 5.3).
pub(super) fn rename(
    job: &MoveJob<'_>,
    options: &RenameOptions,
) -> Result<RenameReport, SandboxError> {
    counter::bump("rename");
    rename_inner(job, options).map_err(|failed| match failed {
        Failed::Error(error) => error,
        Failed::On(side, fail) => {
            let input = match side {
                MoveSide::From => job.from_input,
                MoveSide::To => job.to_input,
            };
            fail.error(Op::Move, input)
                .with_op(Op::Move)
                .with_side(side)
        }
    })
}

/// Looks at the source once more before the commit: it must be the kind and the entry that `rename` checked, or
/// `Changed` (D422: a path walk, so a window stays; this narrows it).
fn recheck_source(path: &Path, seen: &Metadata, kind: EntryKind) -> Result<(), Fail> {
    let changed = Fail::Kind(SandboxErrorKind::Changed);
    match fs::symlink_metadata(path) {
        Ok(now) if kind_of(&now).ok() == Some(kind) && identity_of(&now) == identity_of(seen) => {
            Ok(())
        }
        Ok(_) => Err(changed),
        Err(source) if source.kind() == io::ErrorKind::NotFound => Err(changed),
        Err(source) => Err(Fail::Io(source)),
    }
}

/// What a rename leaves as it was, taken from the source before the commit.
#[derive(Debug, Clone, Copy)]
struct Seen {
    kind: EntryKind,
    len: u64,
    written: i128,
}

impl Seen {
    fn of(meta: &Metadata, kind: EntryKind) -> Self {
        Self {
            kind,
            len: meta.len(),
            written: portable::last_write(meta),
        }
    }
}

/// After a rename that replaced nothing: the new name must be the entry that was seen at the old one. If another
/// entry was moved (the source was swapped in the window), it is moved back where that is possible, and the call
/// is `Changed`.
///
/// It compares the kind, and for a file the size and the last-write time. It does not compare the creation time:
/// NTFS file-name tunneling gives a file that takes a name deleted or replaced in the same folder in the last
/// seconds the old file's creation time, so that time says nothing here after a rename (a delete and then a move
/// to the same name is common). A move that replaced a file is never confirmed or undone: the destination is
/// already gone, so a move back would lose it.
fn confirm_moved(from: &Path, to: &Path, seen: Seen) -> Result<(), Fail> {
    #[cfg(test)]
    portable::hooks::scan_point(portable::hooks::ScanPoint::Committed, &to.to_string_lossy());
    let same = fs::symlink_metadata(to).is_ok_and(|now| {
        kind_of(&now).ok() == Some(seen.kind)
            && (seen.kind != EntryKind::File
                || (now.len() == seen.len && portable::last_write(&now) == seen.written))
    });
    if same {
        return Ok(());
    }
    if fs::symlink_metadata(from).is_err() {
        let _ = fs::rename(to, from);
    }
    Err(Fail::Kind(SandboxErrorKind::Changed))
}

/// The identity of a name that a move compares: its creation time (the platform has no file index that this
/// crate may read, S-L3).
fn identity_of(meta: &Metadata) -> u64 {
    portable::creation(meta)
}

#[allow(clippy::too_many_lines)]
fn rename_inner(job: &MoveJob<'_>, options: &RenameOptions) -> Result<RenameReport, Failed> {
    let src = |fail: Fail| Failed::On(MoveSide::From, fail);
    let dst = |fail: Fail| Failed::On(MoveSide::To, fail);
    let (from_rest, to_rest) = (job.from.rest.components(), job.to.rest.components());
    // 1. Pin both bases.
    portable::pin(&job.from.base).map_err(src)?;
    portable::pin(&job.to.base).map_err(dst)?;
    // 2. Walk both parents; the destination's missing levels are made only when asked.
    let (from_parent, from_name, _) =
        portable::open_parent(job.from.base.path(), from_rest, false, None, Expect::Any)
            .map_err(src)?;
    let (to_parent, to_name, created_dirs) = portable::open_parent(
        job.to.base.path(),
        to_rest,
        options.create_dirs,
        job.to.grant_new_dirs,
        Expect::Any,
    )
    .map_err(dst)?;
    // 3. Pin each parent by its creation time, read the real path back (deny, `Alias`), then D408 again.
    let below = |rest: &[String]| rest[..rest.len() - 1].to_vec();
    let from_handle = portable::dir_handle(
        from_parent.clone(),
        below(from_rest),
        job.from.rest.protected_arc(),
    )
    .map_err(src)?;
    let to_handle = portable::dir_handle(
        to_parent.clone(),
        below(to_rest),
        job.to.rest.protected_arc(),
    )
    .map_err(dst)?;
    portable::check_real(
        &from_parent,
        &portable::expected(&job.from.base, &below(from_rest)),
        Some(from_name),
        job.from.rest.op(),
        job.from.rest.protected(),
    )
    .map_err(src)?;
    portable::check_real(
        &to_parent,
        &portable::expected(&job.to.base, &below(to_rest)),
        Some(to_name),
        job.to.rest.op(),
        job.to.rest.protected(),
    )
    .map_err(dst)?;
    check_guarded(&from_parent, from_name, &job.guards).map_err(src)?;
    check_guarded(&to_parent, to_name, &job.guards).map_err(dst)?;
    // 4. What the two names are: the kind, the case-only decision (D406) and the overwrite checks (D403, D404).
    let from_path = from_parent.join(from_name);
    let to_path = to_parent.join(to_name);
    let from_meta = portable::lstat(&from_path).map_err(src)?;
    let from_kind = kind_of(&from_meta).map_err(src)?;
    if from_kind == EntryKind::Other {
        return Err(src(Fail::Kind(SandboxErrorKind::NotRegular)));
    }
    let to_meta = match fs::symlink_metadata(&to_path) {
        Ok(meta) => Some(meta),
        Err(source) if source.kind() == io::ErrorKind::NotFound => None,
        Err(source) => return Err(dst(Fail::Io(source))),
    };
    let mut case_only = false;
    let mut replaced = None;
    let mut restamp = None;
    if let Some(to_meta) = &to_meta {
        let same = identity_of(&from_meta) == identity_of(to_meta);
        let one_parent = real_parts(&from_parent).is_some_and(|from| {
            real_parts(&to_parent).is_some_and(|to| {
                portable::real_matches(
                    &from.iter().map(String::as_str).collect::<Vec<_>>(),
                    &to.iter().map(String::as_str).collect::<Vec<_>>(),
                    true,
                )
            })
        });
        if job.fold_equal && same {
            // Two names of one object under one parent: a case-only rename when the object is a folder (a
            // file's link count is unknown here, so it counts as several, D406); otherwise `SamePath`.
            if one_parent
                && change::case_only(
                    identity_of(&from_meta),
                    identity_of(to_meta),
                    from_kind,
                    None,
                    true,
                )
            {
                case_only = true;
            } else {
                return Err(dst(Fail::Kind(SandboxErrorKind::SamePath)));
            }
        }
        if !case_only {
            let to_kind = kind_of(to_meta).map_err(dst)?;
            if !options.overwrite {
                return Err(dst(Fail::Kind(SandboxErrorKind::AlreadyExists)));
            }
            // A folder or a link at the destination is never replaced, and a folder source never replaces
            // anything, whatever `overwrite` says.
            if to_kind != EntryKind::File {
                return Err(dst(Fail::Kind(SandboxErrorKind::NotReplaced)));
            }
            if from_kind == EntryKind::Dir {
                return Err(dst(Fail::Kind(SandboxErrorKind::AlreadyExists)));
            }
            // D439: a read-only file is not replaced.
            refuse_read_only(to_meta).map_err(dst)?;
            replaced = Some(to_meta.len());
            restamp = Some(portable::stamp(to_meta));
        }
    }
    // 5. A folder source: the depth-bounded deny-diff scan (D409).
    if from_kind == EntryKind::Dir {
        let prefix = |base: &CanonicalDir, rest: &[String]| -> Vec<String> {
            base.components()
                .into_iter()
                .map(str::to_owned)
                .chain(rest.iter().cloned())
                .collect()
        };
        let scan = ScanJob {
            path: &from_path,
            seen: identity_of(&from_meta),
            input: job.from_input,
            old_prefix: prefix(&job.from.base, from_rest),
            new_prefix: prefix(&job.to.base, to_rest),
            protected: job.from.rest.protected(),
        };
        scan_tree(&scan, options).map_err(Failed::Error)?;
    }
    // 6. Both parents are still the folders that were checked, then the stop check right before the commit
    // (D431). After the commit call the flag is ignored.
    portable::recheck_dir(&from_handle).map_err(src)?;
    portable::recheck_dir(&to_handle).map_err(dst)?;
    // The source is looked at once more: it must still be the entry that was checked (best effort, D422).
    #[cfg(test)]
    portable::hooks::scan_point(
        portable::hooks::ScanPoint::SourceRecheck,
        &from_path.to_string_lossy(),
    );
    recheck_source(&from_path, &from_meta, from_kind).map_err(src)?;
    if options
        .stop
        .as_ref()
        .is_some_and(|stop| stop.load(Ordering::SeqCst))
    {
        return Err(src(Fail::Kind(SandboxErrorKind::Stopped)));
    }
    #[cfg(test)]
    portable::hooks::scan_point(
        portable::hooks::ScanPoint::Commit,
        &from_path.to_string_lossy(),
    );
    // 7. The commit (D402, D442, D445).
    let (commit, both_names_left) = if case_only {
        fs::rename(&from_path, &to_path).map_err(|e| dst(commit_failed(e)))?;
        confirm_moved(&from_path, &to_path, Seen::of(&from_meta, from_kind)).map_err(src)?;
        (CommitKind::CaseOnly, false)
    } else if let Some(want) = restamp {
        // A confirmed overwrite of a regular file: the name must still be the file that was checked (D403).
        match portable::lstat(&to_path) {
            Ok(now) if portable::stamp(&now) == want => {}
            Ok(_) | Err(Fail::Kind(SandboxErrorKind::NotFound)) => {
                return Err(dst(Fail::Kind(SandboxErrorKind::Changed)));
            }
            Err(fail) => return Err(dst(fail)),
        }
        // The destination is replaced by this call. The move is reported as it happened: it is neither confirmed
        // nor moved back, because the old file at `to` could not be brought back.
        fs::rename(&from_path, &to_path).map_err(|e| dst(commit_failed(e)))?;
        (CommitKind::Replace, false)
    } else {
        commit_new_name(
            &from_path,
            &to_path,
            from_kind,
            identity_of(&from_meta),
            Seen::of(&from_meta, from_kind),
        )?
    };
    // 8. Windows has no parent sync to confirm; two names left is not durable (D421).
    let shown = |rest: &[String]| display::escape_capped(&rest.join("/"));
    Ok(RenameReport {
        kind: from_kind,
        replaced,
        case_only,
        created_dirs,
        link_count: None,
        from_base: job.from.base.clone(),
        from_display: shown(from_rest),
        to_base: job.to.base.clone(),
        to_display: shown(to_rest),
        commit,
        both_names_left,
        durable: portable::WINDOWS_DURABLE && !both_names_left,
    })
}

/// The commit of a name that is not there (D402, S-L1, D442): a file is hard-linked and the old name removed, with
/// a check that the new name is the file that was seen; a folder or a link, and a volume with no hard links, take
/// "must be missing, then rename". Returns the strategy and whether both names are left.
fn commit_new_name(
    from: &Path,
    to: &Path,
    kind: EntryKind,
    seen: u64,
    stat: Seen,
) -> Result<(CommitKind, bool), Failed> {
    let src = |fail: Fail| Failed::On(MoveSide::From, fail);
    let dst = |fail: Fail| Failed::On(MoveSide::To, fail);
    let stat_rename = || -> Result<(CommitKind, bool), Failed> {
        match fs::symlink_metadata(to) {
            Ok(_) => return Err(dst(Fail::Kind(SandboxErrorKind::AlreadyExists))),
            Err(source) if source.kind() == io::ErrorKind::NotFound => {}
            Err(source) => return Err(dst(Fail::Io(source))),
        }
        fs::rename(from, to).map_err(|e| dst(commit_failed(e)))?;
        confirm_moved(from, to, stat).map_err(src)?;
        Ok((CommitKind::StatRename, false))
    };
    if kind != EntryKind::File {
        return stat_rename();
    }
    #[cfg(test)]
    portable::hooks::before_commit(from);
    match portable::link(from, to) {
        Ok(()) => {
            // The new name must be the file that was seen (S-L1): a source swapped for a link would be linked
            // as something else, and its name here is not what was approved.
            let same = fs::symlink_metadata(to).is_ok_and(|meta| {
                portable::classify(portable::attributes(&meta), meta.file_type().is_symlink())
                    .is_none()
                    && meta.is_file()
                    && identity_of(&meta) == seen
            });
            if !same {
                let _ = fs::remove_file(to);
                return Err(src(Fail::Kind(SandboxErrorKind::Changed)));
            }
            // The data is committed. Remove the old name, once more if that fails (a sharing violation is
            // common with a file open in an editor): then the file has both names (S-L8).
            let left = fs::remove_file(from).is_err() && fs::remove_file(from).is_err();
            Ok((CommitKind::LinkUnlink, left))
        }
        Err(source) if source.kind() == io::ErrorKind::AlreadyExists => {
            Err(dst(Fail::Kind(SandboxErrorKind::AlreadyExists)))
        }
        Err(source) if portable::link_unsupported(&source) => stat_rename(),
        Err(source) => Err(dst(commit_failed(source))),
    }
}

/// The stop flag is polled every this many entries, besides once per directory (D431).
const POLL_EVERY: usize = 256;

/// What the portable scan needs of a folder move.
#[derive(Debug)]
pub(super) struct ScanJob<'a> {
    /// The source folder, below its checked parent.
    pub(super) path: &'a Path,
    /// The identity (creation time) the source had when `rename` looked at it.
    pub(super) seen: u64,
    /// The model's text of the source, for the errors.
    pub(super) input: &'a str,
    /// The components of the folder's real path: the base plus the source's rest.
    pub(super) old_prefix: Vec<String>,
    /// The components of the folder's new path: the destination's base plus its rest.
    pub(super) new_prefix: Vec<String>,
    /// The protected dirs of the sandbox.
    pub(super) protected: &'a ProtectedSet,
}

/// The state of one walk.
struct Walk<'a> {
    ctx: ScanCtx<'a>,
    options: &'a RenameOptions,
    cap: usize,
    visited: usize,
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

    /// Judges and walks the entries of the folder `path`, whose identity must still be `created`. Its own depth
    /// is `self.rel.len()`.
    fn dir(&mut self, path: &Path, created: u64) -> Result<(), Fail> {
        self.poll()?;
        let meta = portable::lstat(path).map_err(|_| Fail::Kind(SandboxErrorKind::Changed))?;
        if !is_plain_dir(&meta) || identity_of(&meta) != created {
            return Err(Fail::Kind(SandboxErrorKind::Changed));
        }
        // At most as many names as the cap still allows, and one more to trip it.
        let room = self.cap.saturating_sub(self.visited).saturating_add(1);
        let mut names = Vec::new();
        for item in fs::read_dir(path)? {
            if names.len() >= room {
                break;
            }
            names.push(item?.file_name());
        }
        names.sort_by(|a, b| a.as_encoded_bytes().cmp(b.as_encoded_bytes()));
        for os_name in names {
            self.visited += 1;
            if self.visited > self.cap {
                return Err(Fail::Kind(SandboxErrorKind::TreeTooLarge));
            }
            if self.visited.is_multiple_of(POLL_EVERY) {
                self.poll()?;
            }
            #[cfg(test)]
            portable::hooks::scan_point(
                portable::hooks::ScanPoint::Entry,
                &os_name.to_string_lossy(),
            );
            // Inside `D` a name must be text: a deny rule cannot be applied to anything else (D409 step 3).
            let Some(name) = os_name.to_str().map(str::to_owned) else {
                return Err(Fail::Kind(SandboxErrorKind::NonUtf8));
            };
            let child = path.join(&os_name);
            let meta = match fs::symlink_metadata(&child) {
                Ok(meta) => meta,
                // Gone since it was listed: nothing there to move.
                Err(source) if source.kind() == io::ErrorKind::NotFound => continue,
                Err(source) => return Err(Fail::Io(source)),
            };
            self.rel.push(name);
            let result = self.entry(&child, &meta);
            self.rel.pop();
            result?;
        }
        Ok(())
    }

    /// Judges the entry `self.rel` and walks into it when it is a folder above `D`. A link, a junction, a mount
    /// point and any other reparse point are judged by name and never followed.
    fn entry(&mut self, child: &Path, meta: &Metadata) -> Result<(), Fail> {
        let parts: Vec<&str> = self.rel.iter().map(String::as_str).collect();
        let step = visit(&self.ctx, &parts, parts.len()).map_err(Fail::Kind)?;
        if step != Visit::Descend || !meta.is_dir() && !meta.file_type().is_symlink() {
            return Ok(());
        }
        // A link or a junction is judged by name and left; any other reparse point (a placeholder, a dedup
        // folder) hides children that cannot be judged, so the move is refused (it must not fail open).
        let name = self.rel.last().map_or("", String::as_str);
        match portable::classify(entry_attributes(meta, name), meta.file_type().is_symlink()) {
            None if meta.is_dir() => self.dir(child, identity_of(meta)),
            None | Some(SandboxErrorKind::Symlink) => Ok(()),
            Some(kind) => Err(Fail::Kind(kind)),
        }
    }
}

/// The attributes of the entry called `name` that the walk reads: `attributes_of`, except that a test can force
/// them for one name.
fn entry_attributes(meta: &Metadata, name: &str) -> u32 {
    #[cfg(test)]
    if let Some(forced) = portable::hooks::attributes_of_name(std::ffi::OsStr::new(name)) {
        return forced;
    }
    #[cfg(not(test))]
    let _ = name;
    attributes_of(meta)
}

/// Whether `meta` is a real folder: not a link, a junction or another reparse point (so a volume mount point is a
/// leaf: it is never followed, and it moves as the reparse point it is).
fn is_plain_dir(meta: &Metadata) -> bool {
    meta.is_dir()
        && portable::classify(attributes_of(meta), meta.file_type().is_symlink()).is_none()
}

/// Walks the source folder to the bounded depth and compares the deny verdicts of the old and the new path of
/// every entry (D409), through the same `scan_core::visit` as the unix walker. An error names the source side of
/// the move.
///
/// **Mounts (D145, R14).** A volume mounted in a folder is a reparse point, which this walk never follows, so
/// `MountBoundary` does not apply here: a rename of the folder moves the mount point as the reparse point it is,
/// and the volume stays where it was.
pub(super) fn scan_tree(job: &ScanJob<'_>, options: &RenameOptions) -> Result<(), SandboxError> {
    walk(job, options).map_err(|fail| {
        fail.error(Op::Move, job.input)
            .with_op(Op::Move)
            .with_side(MoveSide::From)
    })
}

fn walk(job: &ScanJob<'_>, options: &RenameOptions) -> Result<(), Fail> {
    let old: Vec<&str> = job.old_prefix.iter().map(String::as_str).collect();
    let new: Vec<&str> = job.new_prefix.iter().map(String::as_str).collect();
    let mut state = Walk {
        ctx: ScanCtx::new(&old, &new, job.protected),
        options,
        cap: options.max_tree_entries.unwrap_or(MAX_MOVE_TREE_ENTRIES),
        visited: 0,
        rel: Vec::new(),
    };
    state.dir(job.path, job.seen)?;
    #[cfg(test)]
    portable::hooks::scan_point(
        portable::hooks::ScanPoint::After,
        &job.path.to_string_lossy(),
    );
    // The name must still be the folder that was walked.
    match fs::symlink_metadata(job.path) {
        Ok(now) if is_plain_dir(&now) && identity_of(&now) == job.seen => Ok(()),
        Ok(_) => Err(Fail::Kind(SandboxErrorKind::Changed)),
        Err(source) if source.kind() == io::ErrorKind::NotFound => {
            Err(Fail::Kind(SandboxErrorKind::Changed))
        }
        Err(source) => Err(Fail::Io(source)),
    }
}
