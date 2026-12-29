//! The Windows best-effort resolver (D146, D169): the same seams as `unix.rs`, on paths.
//!
//! Windows has no fd walk that this crate can use without `unsafe`, so the resolver checks every component with
//! `symlink_metadata`, opens by path, and then reads the real path back with `fs::canonicalize`. That read-back is
//! **mandatory** here (on unix it is defence in depth): the deny set runs on the real components first, then the
//! real path must equal the base plus the rest under the fold (`Alias`).
//!
//! **8.3 short names (D160).** The first line is lexical: `syntax` refuses every 8.3 shape (`CREDEN~1.JSO`) as
//! `ShortName` on every platform, before the file system is touched (H66). The post-open check is the second
//! line, for any alias the lexical rule misses: the real (long) name is read back, so a short name of a secret
//! is `Denied(Secret)` there, and any other mismatch is `Alias`.
//!
//! **What is refused.** A symlink or junction is `Symlink`. Every other reparse point, a OneDrive or other cloud
//! placeholder, a dedup file, is `ReparsePoint`: the owner decided to refuse all of them (D169, OD-3). A user
//! whose `Documents` or `Desktop` folder is redirected into OneDrive sees `ReparsePoint` and has to move the
//! file into an allowed folder.
//!
//! **Documented windows (S-L6).** There are two gaps that the platform leaves open and this file cannot close.
//! Between the component check and the open, a link can replace a component (reads and writes). And
//! `fs::rename` resolves both of its paths again: a junction swapped in after the post-open check can send the
//! committed file **outside the entry**. Using either needs a second, hostile, local process; the model has no
//! tool that makes links. When the volume has no hard links (`Unsupported`, `ERROR_INVALID_FUNCTION`,
//! `ERROR_NOT_SUPPORTED`; any other `hard_link` error is an error) the write of a new file falls back to a stat
//! and a rename: a target created in that window is replaced, and `Created` is reported. Two more windows:
//! with `Expect::Unchanged` the re-check and the rename are not atomic, and a fallback rename reports
//! `Overwrote` for a target that vanished in between. If the temp name cannot be removed after the link, the data
//! keeps a second name (`.<name>.<hex>.tmp`, hidden by `is_temp_name`).
//!
//! **Not available:** the owner and link-count checks, `fstatfs` (`SpecialFilesystem`), mount detection
//! (`other_mount` is always false) and the `fsync` of the parent dir (Windows has no equivalent; the file itself
//! is synced). The identity of a directory or a file is its creation time, which any writer
//! can set (S-L3).
//!
//! **Testing.** The resolver is written on `std::fs` only, with the two Windows-only attribute reads behind
//! `cfg(windows)`, so its unit tests also run on unix (`cfg(test)`). Only the thin `cfg(not(unix))` wrappers
//! that build a `Resolved` are Windows-only. Owner of the bodies: step 7.

use std::collections::hash_map::RandomState;
use std::fs::{self, File, Metadata, OpenOptions};
use std::hash::BuildHasher;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use super::canonical::{CanonicalDir, counter, probe, split_components};
use super::deny::{self, ProtectedSet};
use super::display;
use super::error::{Op, SandboxError, SandboxErrorKind};
use super::fold;
use super::lexical;
use super::permit::Rest;
use super::{
    DirEntry, EntryKind, Expect, FileStamp, How, Listing, MAX_DIR_NAMES, MAX_NEW_DIRS,
    WriteOptions, WriteOutcome, WriteReport, is_temp_name,
};
#[cfg(not(unix))]
use super::{Resolved, SandboxDir, SandboxFile};

/// `FILE_ATTRIBUTE_REPARSE_POINT`.
const REPARSE_POINT: u32 = 0x400;

/// The longest stem of a temp name: the whole name is `.` + stem + `.` + 16 hex + `.tmp`, at most 255 bytes.
const MAX_TEMP_STEM: usize = 233;

/// How many temp names a write tries before it gives up.
const TEMP_TRIES: usize = 8;

/// Why a resolver step failed: a refusal, or an operating-system error.
#[derive(Debug)]
pub(super) enum Fail {
    /// A refusal of this kind.
    Kind(SandboxErrorKind),
    /// An operating-system error.
    Io(io::Error),
    /// An operating-system error of a step with its own verb (`create folder`), not the caller's.
    IoAt(Op, io::Error),
}

impl Fail {
    /// The error for the model, echoing `input`.
    pub(super) fn error(self, op: Op, input: &str) -> SandboxError {
        match self {
            Fail::Kind(kind) => SandboxError::input(kind, input),
            Fail::Io(source) => SandboxError::io(op, input, source),
            Fail::IoAt(own, source) => SandboxError::io(own, input, source),
        }
    }
}

impl From<io::Error> for Fail {
    fn from(source: io::Error) -> Self {
        Fail::Io(source)
    }
}

/// An open directory: its path and creation time (Windows holds no fd for a walk), the names below the entry,
/// and the protected set that a child is denied against.
#[derive(Debug)]
pub(super) struct DirHandle {
    pub(super) path: PathBuf,
    created: u64,
    /// The real names below the entry, not folded.
    pub(super) below: Vec<String>,
    protected: Arc<ProtectedSet>,
}

/// What the resolver opened.
#[derive(Debug)]
pub(super) enum Opened {
    File {
        file: File,
        stamp: FileStamp,
        size: u64,
    },
    Dir(DirHandle),
    #[cfg(test)]
    Parent(DirHandle),
}

/// What a write did, before it is wrapped in a `WriteReport`.
struct Written {
    outcome: WriteOutcome,
    size: u64,
    created_dirs: usize,
}

/// One positional read of `file` at `offset`. On Windows it is `seek_read`, which also moves the file position;
/// where this module is built for its tests on unix it is `pread`.
#[cfg(windows)]
pub(super) fn read_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    std::os::windows::fs::FileExt::seek_read(file, buf, offset)
}

/// One positional read of `file` at `offset` (built only for the unit tests of this module on unix).
#[cfg(not(windows))]
pub(super) fn read_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    std::os::unix::fs::FileExt::read_at(file, buf, offset)
}

/// Whether a committed write is durable on Windows: the temp file's `sync_all` succeeded before the rename (a
/// failure there is an error and nothing is committed), and there is no parent sync to confirm (B-H2).
pub(super) const WINDOWS_DURABLE: bool = true;

/// The kind a pure attribute check gives (H73): a symlink or junction is `Symlink`, any other reparse point is
/// `ReparsePoint`, and anything else is `None`. `is_symlink` is `file_type().is_symlink()`.
pub(super) fn classify(attributes: u32, is_symlink: bool) -> Option<SandboxErrorKind> {
    if is_symlink {
        Some(SandboxErrorKind::Symlink)
    } else if attributes & REPARSE_POINT != 0 {
        Some(SandboxErrorKind::ReparsePoint)
    } else {
        None
    }
}

/// `dwFileAttributes` of `meta`; unix has none.
#[cfg(windows)]
pub(super) fn attributes(meta: &Metadata) -> u32 {
    std::os::windows::fs::MetadataExt::file_attributes(meta)
}

/// `dwFileAttributes` of `meta`; unix has none.
#[cfg(not(windows))]
pub(super) fn attributes(_meta: &Metadata) -> u32 {
    0
}

/// The creation time of `meta` (on unix, which only the tests use, the inode number stands in).
#[cfg(windows)]
pub(super) fn creation(meta: &Metadata) -> u64 {
    std::os::windows::fs::MetadataExt::creation_time(meta)
}

/// The creation time of `meta` (on unix, which only the tests use, the inode number stands in).
#[cfg(not(windows))]
pub(super) fn creation(meta: &Metadata) -> u64 {
    std::os::unix::fs::MetadataExt::ino(meta)
}

/// The last-write time of `meta`.
#[cfg(windows)]
pub(super) fn last_write(meta: &Metadata) -> i128 {
    i128::from(std::os::windows::fs::MetadataExt::last_write_time(meta))
}

/// The last-write time of `meta`.
#[cfg(not(windows))]
pub(super) fn last_write(meta: &Metadata) -> i128 {
    meta.modified()
        .ok()
        .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |since| i128::try_from(since.as_nanos()).unwrap_or(0))
}

/// What a file looked like: `(creation, last-write, size)`.
pub(super) fn stamp(meta: &Metadata) -> FileStamp {
    FileStamp::from_parts([
        i128::from(creation(meta)),
        last_write(meta),
        i128::from(meta.len()),
        0,
        0,
    ])
}

/// Whether `name` is one plain component. `shape` and `syntax` already remove everything else; a path is built
/// with `push`, which would take a drive, a root or `..` as more than a name, so this checks again (CR-3 N1).
pub(super) fn valid_component(name: &str) -> bool {
    let bad_everywhere =
        name.is_empty() || name == "." || name == ".." || name.contains(['/', '\0']);
    let bad_on_windows = cfg!(windows) && name.contains(['\\', ':']);
    !(bad_everywhere || bad_on_windows)
}

/// A bug in the caller, never the model's fault: a component that is not one plain name.
fn check_components(components: &[String]) -> Result<(), Fail> {
    if components.iter().all(|c| valid_component(c)) {
        Ok(())
    } else {
        Err(Fail::Kind(SandboxErrorKind::Internal))
    }
}

/// `symlink_metadata` of `path`, with a missing path as `NotFound`.
pub(super) fn lstat(path: &Path) -> Result<Metadata, Fail> {
    match fs::symlink_metadata(path) {
        Ok(meta) => Ok(meta),
        Err(source) if source.kind() == io::ErrorKind::NotFound => {
            Err(Fail::Kind(SandboxErrorKind::NotFound))
        }
        Err(source) => Err(Fail::Io(source)),
    }
}

/// Refuses a link (`Symlink`) or any other reparse point (`ReparsePoint`).
fn refuse_link(meta: &Metadata) -> Result<(), Fail> {
    match classify(attributes(meta), meta.file_type().is_symlink()) {
        Some(kind) => Err(Fail::Kind(kind)),
        None => Ok(()),
    }
}

/// Checks that the base dir is still the one that was recorded: not a link, a directory, with the same
/// identity (D141, on paths).
pub(super) fn pin(base: &CanonicalDir) -> Result<(), Fail> {
    counter::bump("pin");
    let changed = Fail::Kind(SandboxErrorKind::RootChanged);
    let meta = match fs::symlink_metadata(base.path()) {
        Ok(meta) => meta,
        Err(source) if source.kind() == io::ErrorKind::NotFound => return Err(changed),
        Err(source) => return Err(Fail::Io(source)),
    };
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return Err(changed);
    }
    match probe::open_dir_identity(base.path()) {
        Ok(id) if id == base.id() => Ok(()),
        Ok(_) => Err(changed),
        Err(source)
            if matches!(
                source.kind(),
                io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
            ) =>
        {
            Err(changed)
        }
        Err(source) => Err(Fail::Io(source)),
    }
}

/// Checks that an open dir is still the one that was recorded.
pub(super) fn recheck_dir(handle: &DirHandle) -> Result<(), Fail> {
    let changed = Fail::Kind(SandboxErrorKind::RootChanged);
    let meta = match fs::symlink_metadata(&handle.path) {
        Ok(meta) => meta,
        Err(source) if source.kind() == io::ErrorKind::NotFound => return Err(changed),
        Err(source) => return Err(Fail::Io(source)),
    };
    if meta.file_type().is_symlink()
        || attributes(&meta) & REPARSE_POINT != 0
        || !meta.is_dir()
        || creation(&meta) != handle.created
    {
        return Err(changed);
    }
    Ok(())
}

/// Walks `components` below `start`: each one must exist, be a dir, and not be a link or reparse point.
fn walk_dirs(start: &Path, components: &[String]) -> Result<PathBuf, Fail> {
    counter::bump("walk_dirs");
    check_components(components)?;
    let mut path = start.to_path_buf();
    for name in components {
        path.push(name);
        let meta = lstat(&path)?;
        refuse_link(&meta)?;
        if !meta.is_dir() {
            return Err(Fail::Kind(SandboxErrorKind::NotADirectory));
        }
    }
    Ok(path)
}

/// The bounds on new folders (PS-L2): past `MAX_NEW_DIRS` is `TooManyNewDirs`, past what a `Target` grant
/// allows is `Changed`.
fn check_new_dirs(count: usize, grant_new_dirs: Option<usize>) -> Result<(), Fail> {
    if count > MAX_NEW_DIRS {
        return Err(Fail::Kind(SandboxErrorKind::TooManyNewDirs));
    }
    if grant_new_dirs.is_some_and(|allowed| count > allowed) {
        return Err(Fail::Kind(SandboxErrorKind::Changed));
    }
    Ok(())
}

/// Walks the parents of the write target `rest` below `start`, creating the missing levels when `create_dirs`
/// is set. Returns the parent, the target's name and the number of folders made. Nothing is rolled back (S-L7).
/// With `Expect::Unchanged` a missing level is `Changed` before any folder is made: a file below a level that
/// did not exist cannot match a stamp, so making the folders first would only leave them behind.
pub(super) fn open_parent<'r>(
    start: &Path,
    rest: &'r [String],
    create_dirs: bool,
    grant_new_dirs: Option<usize>,
    expect: Expect,
) -> Result<(PathBuf, &'r str, usize), Fail> {
    counter::bump("walk_parent");
    let Some((name, parents)) = rest.split_last() else {
        return Err(Fail::Kind(SandboxErrorKind::NotRegular));
    };
    check_components(rest)?;
    let mut path = start.to_path_buf();
    let mut made = 0_usize;
    for (index, part) in parents.iter().enumerate() {
        path.push(part);
        match fs::symlink_metadata(&path) {
            Ok(meta) => {
                refuse_link(&meta)?;
                if !meta.is_dir() {
                    return Err(Fail::Kind(SandboxErrorKind::NotADirectory));
                }
            }
            Err(source) if source.kind() == io::ErrorKind::NotFound => {
                if !create_dirs {
                    return Err(Fail::Kind(SandboxErrorKind::NotFound));
                }
                if matches!(expect, Expect::Unchanged(_)) {
                    return Err(Fail::Kind(SandboxErrorKind::Changed));
                }
                // The levels that are still missing, counted before the first create.
                check_new_dirs(made + (parents.len() - index), grant_new_dirs)?;
                match fs::create_dir(&path) {
                    Ok(()) => {
                        made += 1;
                        check_new_dirs(made, grant_new_dirs)?;
                    }
                    Err(source) if source.kind() == io::ErrorKind::AlreadyExists => {}
                    Err(source) => return Err(Fail::IoAt(Op::CreateFolder, source)),
                }
                // Whoever made it, it must be a plain dir now.
                let meta = lstat(&path)?;
                refuse_link(&meta)?;
                if !meta.is_dir() {
                    return Err(Fail::Kind(SandboxErrorKind::NotADirectory));
                }
            }
            Err(source) => return Err(Fail::Io(source)),
        }
    }
    Ok((path, name.as_str(), made))
}

/// `base` components, then `below`.
pub(super) fn expected<'a>(base: &'a CanonicalDir, below: &'a [String]) -> Vec<&'a str> {
    let mut parts = base.components();
    parts.extend(below.iter().map(String::as_str));
    parts
}

/// Whether the real path `real` is `expected`, component by component, under the fold when `fold_names` is set.
/// A pure function.
pub(super) fn real_matches(real: &[&str], expected: &[&str], fold_names: bool) -> bool {
    let same = |a: &str, b: &str| {
        if fold_names {
            fold::fold(a) == fold::fold(b)
        } else {
            a == b
        }
    };
    real.len() == expected.len() && real.iter().zip(expected).all(|(r, e)| same(r, e))
}

/// The post-open check (D154, mandatory here): read the real path of `path`, run the deny set on it (with
/// `tail`, the name of a write target, appended) **before** anything else (S-L5), then require that it equals
/// `expected` (`Alias`).
pub(super) fn check_real(
    path: &Path,
    expected: &[&str],
    tail: Option<&str>,
    op: Op,
    protected: &ProtectedSet,
) -> Result<(), Fail> {
    let real = match fs::canonicalize(path) {
        Ok(real) => real,
        Err(source) if source.kind() == io::ErrorKind::NotFound => {
            return Err(Fail::Kind(SandboxErrorKind::NotFound));
        }
        Err(source) => return Err(Fail::Io(source)),
    };
    let Some(text) = real.to_str() else {
        return Err(Fail::Kind(SandboxErrorKind::Alias));
    };
    let parts = split_components(text);
    let mut full = parts.clone();
    full.extend(tail);
    if let Some(kind) = deny::evaluate(&full, op, protected) {
        return Err(Fail::Kind(SandboxErrorKind::Denied(kind)));
    }
    if !real_matches(&parts, expected, fold::allow_side()) {
        return Err(Fail::Kind(SandboxErrorKind::Alias));
    }
    Ok(())
}

/// Opens the regular file at `path` (whose parents are already checked) for reading.
fn open_regular(path: &Path) -> Result<(File, Metadata), Fail> {
    let meta = lstat(path)?;
    refuse_link(&meta)?;
    if !meta.is_file() {
        return Err(Fail::Kind(SandboxErrorKind::NotRegular));
    }
    let file = match File::open(path) {
        Ok(file) => file,
        Err(source) if source.kind() == io::ErrorKind::NotFound => {
            return Err(Fail::Kind(SandboxErrorKind::NotFound));
        }
        Err(source) => return Err(Fail::Io(source)),
    };
    // What was opened, not what was looked at: a placeholder swapped in between is still refused.
    let opened = file.metadata()?;
    if let Some(kind) = classify(attributes(&opened), false) {
        return Err(Fail::Kind(kind));
    }
    if !opened.is_file() {
        return Err(Fail::Kind(SandboxErrorKind::NotRegular));
    }
    Ok((file, opened))
}

/// The handle of the directory `path`, with the identity it has now.
pub(super) fn dir_handle(
    path: PathBuf,
    below: Vec<String>,
    protected: Arc<ProtectedSet>,
) -> Result<DirHandle, Fail> {
    let meta = lstat(&path)?;
    refuse_link(&meta)?;
    if !meta.is_dir() {
        return Err(Fail::Kind(SandboxErrorKind::NotADirectory));
    }
    Ok(DirHandle {
        created: creation(&meta),
        path,
        below,
        protected,
    })
}

/// Opens a file for reading at `path` and makes it an `Opened::File`.
fn finish_file(path: &Path) -> Result<Opened, Fail> {
    let (file, meta) = open_regular(path)?;
    Ok(Opened::File {
        file,
        stamp: stamp(&meta),
        size: meta.len(),
    })
}

/// Resolves `rest` below the pinned `base`, and opens what `how` asks for.
pub(super) fn open(base: &CanonicalDir, rest: &Rest, how: How) -> Result<Opened, Fail> {
    pin(base)?;
    let below = rest.components();
    let protected = rest.protected();
    match how {
        How::Read => {
            let Some((name, parents)) = below.split_last() else {
                return Err(Fail::Kind(SandboxErrorKind::NotRegular));
            };
            check_components(below)?;
            let parent = walk_dirs(base.path(), parents)?;
            let path = parent.join(name);
            let opened = finish_file(&path)?;
            check_real(&path, &expected(base, below), None, rest.op(), protected)?;
            Ok(opened)
        }
        How::Dir => {
            let path = walk_dirs(base.path(), below)?;
            let handle = dir_handle(path, below.to_vec(), rest.protected_arc())?;
            check_real(
                &handle.path,
                &expected(base, below),
                None,
                rest.op(),
                protected,
            )?;
            Ok(Opened::Dir(handle))
        }
        #[cfg(test)]
        How::WriteParent {
            create_dirs,
            grant_new_dirs,
        } => {
            let (parent, name, _made) =
                open_parent(base.path(), below, create_dirs, grant_new_dirs, Expect::Any)?;
            let parents = &below[..below.len() - 1];
            check_real(
                &parent,
                &expected(base, parents),
                Some(name),
                rest.op(),
                protected,
            )?;
            let handle = dir_handle(parent, parents.to_vec(), rest.protected_arc())?;
            Ok(Opened::Parent(handle))
        }
    }
}

/// A fresh 64-bit token for a temp name: the clock, a counter and the standard library's random hash keys. It
/// is not a secret.
fn fresh() -> u64 {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| u64::try_from(since.as_nanos()).unwrap_or(0));
    let salt = nanos ^ COUNTER.fetch_add(1, Ordering::Relaxed).rotate_left(40);
    RandomState::new().hash_one(salt)
}

/// The temp name of a write to `name`: `.<stem>.<16 hex>.tmp`, the stem cut so that the whole name fits.
pub(super) fn temp_name(name: &str, token: u64) -> String {
    let mut end = name.len().min(MAX_TEMP_STEM);
    while !name.is_char_boundary(end) {
        end -= 1;
    }
    format!(".{}.{token:016x}.tmp", &name[..end])
}

/// Creates a temp file next to the target, with a name that did not exist. Up to [`TEMP_TRIES`] tries.
fn create_temp(parent: &Path, name: &str) -> Result<(PathBuf, File), Fail> {
    for _ in 0..TEMP_TRIES {
        let path = parent.join(temp_name(name, fresh()));
        match OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(file) => return Ok((path, file)),
            Err(source) if source.kind() == io::ErrorKind::AlreadyExists => {}
            Err(source) => return Err(Fail::Io(source)),
        }
    }
    Err(Fail::Io(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "no free temporary name",
    )))
}

/// What a target that appeared during the write is called.
fn appeared(expect: Expect) -> Fail {
    Fail::Kind(if expect == Expect::Absent {
        SandboxErrorKind::AlreadyExists
    } else {
        SandboxErrorKind::Changed
    })
}

/// Whether a failed `hard_link` means "this volume cannot link" (FAT, exFAT, a share): `Unsupported`, or the
/// Windows codes `ERROR_INVALID_FUNCTION` (1) and `ERROR_NOT_SUPPORTED` (50). Every other error, a permission
/// or a sharing violation or an invalid name, is not a missing feature and is not allowed to widen the race.
pub(super) fn link_unsupported(source: &io::Error) -> bool {
    source.kind() == io::ErrorKind::Unsupported
        || (cfg!(windows) && matches!(source.raw_os_error(), Some(1 | 50)))
}

/// Commits a new target: `hard_link` fails when the target exists, so the commit is atomic; then the temp
/// file goes. A volume with no hard links gets a stat and a rename, and the race is documented. If the temp
/// name cannot be removed after the link, the data has a second name (`.<name>.<hex>.tmp`) until someone
/// deletes it; the write still succeeded.
fn commit_new(tmp: &Path, target: &Path, expect: Expect) -> Result<(), Fail> {
    match link(tmp, target) {
        Ok(()) => {
            // Best effort: a temp file left behind is hidden by `is_temp_name`.
            let _ = fs::remove_file(tmp);
            Ok(())
        }
        Err(source) if source.kind() == io::ErrorKind::AlreadyExists => Err(appeared(expect)),
        Err(source) if !link_unsupported(&source) => Err(Fail::Io(source)),
        Err(_no_hard_links) => match fs::symlink_metadata(target) {
            Ok(_) => Err(appeared(expect)),
            Err(source) if source.kind() == io::ErrorKind::NotFound => {
                fs::rename(tmp, target)?;
                Ok(())
            }
            Err(source) => Err(Fail::Io(source)),
        },
    }
}

/// `fs::hard_link`, or a test's refusal of it.
pub(super) fn link(tmp: &Path, target: &Path) -> io::Result<()> {
    #[cfg(test)]
    if let Some(kind) = hooks::NO_HARD_LINKS.with(std::cell::Cell::get) {
        return Err(io::Error::from(kind));
    }
    fs::hard_link(tmp, target)
}

/// How far past the replaced file's last-write time the new file's is put at least.
const LAST_WRITE_STEP: Duration = Duration::from_millis(1);

/// Makes the last-write time of `file` (the temp file, about to replace `old`) later than that of `old`, by at
/// least [`LAST_WRITE_STEP`]. The stamp is `(creation, last-write, size)`. On NTFS a replacement of the same
/// size can keep the creation time (file-name tunneling) and fall in the same clock tick as the file it replaces,
/// so without this an `Expect::Unchanged` taken before the write would match the file after it. A write of this
/// sandbox now always changes the stamp, whatever the clock does. An outside writer that keeps the size and
/// lands in the same tick still can not be told apart (documented residual). Best effort: a file system that
/// refuses the call or rounds the time (FAT) keeps the plain stamp.
fn advance_last_write(file: &File, old: &Metadata) {
    let Ok(old_time) = old.modified() else {
        return;
    };
    let floor = old_time + LAST_WRITE_STEP;
    let Ok(new_time) = file.metadata().and_then(|meta| meta.modified()) else {
        return;
    };
    if new_time < floor {
        let _ = file.set_modified(floor);
    }
}

/// The part of a write after the temp file exists: data, the `Unchanged` re-check, then the commit.
///
/// Overwrite policy (B-H1, S-L2): unix refuses to replace a file that its owner cannot write, and keeps its
/// group. Windows has neither. A rename onto a file with the READONLY attribute may fail with an access error
/// (which reaches the caller as `Io`) or may not, and the replacement is a new file that carries the ACL of its
/// folder, not the old file's ACL. That is documented as a Windows limit (D1).
fn fill_and_commit(
    mut file: File,
    tmp: &Path,
    target: &Path,
    contents: &[u8],
    expect: Expect,
    existing: Option<&Metadata>,
) -> Result<WriteOutcome, Fail> {
    file.write_all(contents)?;
    file.sync_all()?;
    if let Some(old) = existing {
        advance_last_write(&file, old);
    }
    drop(file);
    #[cfg(test)]
    hooks::before_recheck(target);
    if let Expect::Unchanged(wanted) = expect {
        let now = lstat(target).map_err(|_| Fail::Kind(SandboxErrorKind::Changed))?;
        if stamp(&now) != wanted {
            return Err(Fail::Kind(SandboxErrorKind::Changed));
        }
    }
    #[cfg(test)]
    hooks::before_commit(target);
    match existing {
        Some(old) => {
            fs::rename(tmp, target)?;
            Ok(WriteOutcome::Overwrote {
                old_size: old.len(),
            })
        }
        None => {
            commit_new(tmp, target, expect)?;
            Ok(WriteOutcome::Created)
        }
    }
}

/// The write itself, in the order of TRD 3.13 as far as Windows has the calls.
fn write_core(
    base: &CanonicalDir,
    rest: &Rest,
    contents: &[u8],
    options: &WriteOptions,
    grant_new_dirs: Option<usize>,
) -> Result<Written, Fail> {
    pin(base)?;
    let below = rest.components();
    let (parent, name, created_dirs) = open_parent(
        base.path(),
        below,
        options.create_dirs,
        grant_new_dirs,
        options.expect,
    )?;
    let parents = &below[..below.len() - 1];
    check_real(
        &parent,
        &expected(base, parents),
        Some(name),
        rest.op(),
        rest.protected(),
    )?;
    let target = parent.join(name);
    let existing = match fs::symlink_metadata(&target) {
        Ok(meta) => {
            refuse_link(&meta)?;
            if !meta.is_file() {
                return Err(Fail::Kind(SandboxErrorKind::NotRegular));
            }
            Some(meta)
        }
        Err(source) if source.kind() == io::ErrorKind::NotFound => None,
        Err(source) => return Err(Fail::Io(source)),
    };
    match (options.expect, existing.as_ref()) {
        (Expect::Absent, Some(_)) => return Err(Fail::Kind(SandboxErrorKind::AlreadyExists)),
        (Expect::Unchanged(_), None) => return Err(Fail::Kind(SandboxErrorKind::Changed)),
        (Expect::Unchanged(wanted), Some(meta)) if stamp(meta) != wanted => {
            return Err(Fail::Kind(SandboxErrorKind::Changed));
        }
        _ => {}
    }
    let (tmp, file) = create_temp(&parent, name)?;
    let outcome = fill_and_commit(
        file,
        &tmp,
        &target,
        contents,
        options.expect,
        existing.as_ref(),
    );
    if outcome.is_err() {
        // Best effort: a crash can leave a temp file too, and `is_temp_name` hides it.
        let _ = fs::remove_file(&tmp);
    }
    Ok(Written {
        outcome: outcome?,
        size: u64::try_from(contents.len()).unwrap_or(u64::MAX),
        created_dirs,
    })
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
    let input = rest.components().join("/");
    let written = write_core(base, rest, contents, options, grant_new_dirs)
        .map_err(|fail| fail.error(rest.op(), &input))?;
    Ok(WriteReport {
        outcome: written.outcome,
        size: written.size,
        created_dirs: written.created_dirs,
        base: base.clone(),
        relative_display: display::escape_capped(&input),
        durable: WINDOWS_DURABLE,
        executable: false,
    })
}

/// What a listed name is, from its `symlink_metadata`. A reparse point that is not a link is `Other`.
fn entry_kind(meta: &Metadata) -> EntryKind {
    match classify(attributes(meta), meta.file_type().is_symlink()) {
        Some(SandboxErrorKind::Symlink) => EntryKind::Symlink,
        Some(_) => EntryKind::Other,
        None if meta.is_dir() => EntryKind::Dir,
        None if meta.is_file() => EntryKind::File,
        None => EntryKind::Other,
    }
}

/// The listing of `handle`: names sorted bytewise, the first `limit` kept, then `symlink_metadata` of each
/// (D162). `full` is the folded entry and rest, for the deny rule of each name (S-H1).
pub(super) fn list(handle: &DirHandle, full: &[String], limit: usize) -> Result<Listing, Fail> {
    recheck_dir(handle)?;
    let mut names = Vec::new();
    let mut truncated = false;
    for item in fs::read_dir(&handle.path)? {
        if names.len() >= MAX_DIR_NAMES {
            truncated = true;
            break;
        }
        names.push(item?.file_name());
    }
    names.sort_by(|a, b| a.as_encoded_bytes().cmp(b.as_encoded_bytes()));
    if names.len() > limit {
        names.truncate(limit);
        truncated = true;
    }
    let mut entries = Vec::with_capacity(names.len());
    for os_name in names {
        // Gone since the read: not listed. Any other error of this one name keeps the name, as `Other` with no
        // size, marked unreadable: it never fails the listing (B-M6).
        let meta = match fs::symlink_metadata(handle.path.join(&os_name)) {
            Ok(meta) => Some(meta),
            Err(source) if source.kind() == io::ErrorKind::NotFound => continue,
            Err(_) => None,
        };
        let lossy = os_name.to_string_lossy();
        let mut path: Vec<&str> = full.iter().map(String::as_str).collect();
        path.push(&lossy);
        let name = os_name.to_str().map(str::to_owned);
        let kind = meta.as_ref().map_or(EntryKind::Other, entry_kind);
        entries.push(DirEntry {
            display_name: display::escape_capped(&lossy),
            size: match &meta {
                Some(meta) if kind == EntryKind::File => meta.len(),
                _ => 0,
            },
            denied: deny::evaluate(&path, Op::Read, &handle.protected),
            other_mount: false,
            is_temp: name.as_deref().is_some_and(is_temp_name),
            unreadable: meta.is_none(),
            name,
            kind,
        });
    }
    Ok(Listing { entries, truncated })
}

/// The child `name` of `handle` as a file or a directory, according to `how`. `entry` is the dir the handle
/// resolved in, for the equality of the real path. The dir is re-checked first (one `symlink_metadata` of the dir
/// itself), then the deny rule runs, and the child is not looked at before the deny.
pub(super) fn child(
    handle: &DirHandle,
    full: &[String],
    entry: &CanonicalDir,
    name: &str,
    how: How,
) -> Result<Opened, Fail> {
    if !valid_component(name) {
        return Err(Fail::Kind(SandboxErrorKind::Internal));
    }
    let op = match how {
        How::Read => Op::Read,
        How::Dir => Op::Open,
        #[cfg(test)]
        How::WriteParent { .. } => return Err(Fail::Kind(SandboxErrorKind::Internal)),
    };
    recheck_dir(handle)?;
    // The name is checked as one plain component and denied by the one mint site, as on unix (N2).
    lexical::mint_child(full, name, op, Arc::clone(&handle.protected))
        .map_err(|error| Fail::Kind(error.kind()))?;
    // Counted only once the name has passed the deny: a refused name leaves the counter at zero (H39c).
    counter::bump("open_child");
    let path = handle.path.join(name);
    let mut below = handle.below.clone();
    below.push(name.to_owned());
    match how {
        How::Read => {
            let opened = finish_file(&path)?;
            check_real(&path, &expected(entry, &below), None, op, &handle.protected)?;
            Ok(opened)
        }
        _ => {
            let child = dir_handle(path, below, Arc::clone(&handle.protected))?;
            check_real(
                &child.path,
                &expected(entry, &child.below),
                None,
                op,
                &handle.protected,
            )?;
            Ok(Opened::Dir(child))
        }
    }
}

/// The `SandboxDir` of an opened directory.
#[cfg(not(unix))]
fn sandbox_dir(
    handle: DirHandle,
    entry: &CanonicalDir,
    full: Vec<String>,
    input: &str,
) -> SandboxDir {
    let depth = handle.below.len();
    SandboxDir {
        handle,
        base: entry.clone(),
        relative_display: display::escape_capped(input),
        full,
        depth,
    }
}

/// Resolves `rest` below `base`, and opens what `how` asks for.
#[cfg(not(unix))]
pub(super) fn resolve(
    base: &CanonicalDir,
    rest: &Rest,
    how: How,
) -> Result<Resolved, SandboxError> {
    counter::bump("resolve");
    let input = rest.components().join("/");
    let opened = open(base, rest, how).map_err(|fail| fail.error(rest.op(), &input))?;
    Ok(match opened {
        Opened::File { file, stamp, size } => {
            Resolved::File(SandboxFile::new(file, stamp, size, base.clone(), input))
        }
        Opened::Dir(handle) => {
            let full = base
                .components()
                .into_iter()
                .map(fold::fold)
                .chain(rest.components().iter().map(|c| fold::fold(c)))
                .collect();
            Resolved::Dir(sandbox_dir(handle, base, full, &input))
        }
        #[cfg(test)]
        Opened::Parent(_) => Resolved::Parent,
    })
}

/// The listing of `dir`: names sorted, the first `limit` kept, then lstat'ed.
#[cfg(not(unix))]
pub(super) fn entries(dir: &SandboxDir, limit: usize) -> Result<Listing, SandboxError> {
    counter::bump("entries");
    list(&dir.handle, &dir.full, limit)
        .map_err(|fail| fail.error(Op::List, &dir.handle.below.join("/")))
}

/// Opens the child `name` of `dir`, as a directory or a file according to `how` (`Dir` or `Read`).
#[cfg(not(unix))]
pub(super) fn open_child(dir: &SandboxDir, name: &str, how: How) -> Result<Resolved, SandboxError> {
    // The name is checked and denied first, and its error is returned as it is (as on unix): model input never
    // reaches the `Internal` guard of `child`, which only a caller inside the crate can trip.
    let op = match how {
        How::Read => Op::Read,
        How::Dir => Op::Open,
        #[cfg(test)]
        How::WriteParent { .. } => return Err(SandboxError::path(SandboxErrorKind::Internal)),
    };
    lexical::mint_child(&dir.full, name, op, Arc::clone(&dir.handle.protected))?;
    let mut parts = dir.handle.below.clone();
    parts.push(name.to_owned());
    let input = parts.join("/");
    let opened = child(&dir.handle, &dir.full, &dir.base, name, how)
        .map_err(|fail| fail.error(Op::Open, &input))?;
    match opened {
        Opened::File { file, stamp, size } => Ok(Resolved::File(SandboxFile::new(
            file,
            stamp,
            size,
            dir.base.clone(),
            input,
        ))),
        Opened::Dir(handle) => {
            let mut full = dir.full.clone();
            full.push(fold::fold(name));
            Ok(Resolved::Dir(sandbox_dir(handle, &dir.base, full, &input)))
        }
        #[cfg(test)]
        Opened::Parent(_) => Err(SandboxError::path(SandboxErrorKind::Internal)),
    }
}

/// Test hooks. They are thread-local and never touch a process-wide latch.
#[cfg(test)]
pub(super) mod hooks {
    use std::cell::{Cell, RefCell};
    use std::path::Path;
    use std::rc::Rc;

    type Hook = Rc<dyn Fn(&Path)>;

    thread_local! {
        pub(super) static NO_HARD_LINKS: Cell<Option<std::io::ErrorKind>> = const { Cell::new(None) };
        static BEFORE_COMMIT: RefCell<Option<Hook>> = const { RefCell::new(None) };
        static BEFORE_RECHECK: RefCell<Option<Hook>> = const { RefCell::new(None) };
    }

    /// Makes `hard_link` fail until it is dropped: as on a volume without hard links (`on`), or with any other
    /// error kind (`failing`).
    pub(in super::super) struct NoHardLinks;

    impl NoHardLinks {
        pub(in super::super) fn on() -> Self {
            Self::failing(std::io::ErrorKind::Unsupported)
        }

        pub(in super::super) fn failing(kind: std::io::ErrorKind) -> Self {
            NO_HARD_LINKS.with(|flag| flag.set(Some(kind)));
            NoHardLinks
        }
    }

    impl Drop for NoHardLinks {
        fn drop(&mut self) {
            NO_HARD_LINKS.with(|flag| flag.set(None));
        }
    }

    /// Runs `hook` with the target path after the data is synced and before the `Unchanged` re-check, until it
    /// is dropped.
    pub(in super::super) struct BeforeRecheck;

    impl BeforeRecheck {
        pub(in super::super) fn set(hook: impl Fn(&Path) + 'static) -> Self {
            BEFORE_RECHECK.with(|slot| *slot.borrow_mut() = Some(Rc::new(hook)));
            BeforeRecheck
        }
    }

    impl Drop for BeforeRecheck {
        fn drop(&mut self) {
            BEFORE_RECHECK.with(|slot| *slot.borrow_mut() = None);
        }
    }

    /// Calls the re-check hook, if one is set.
    pub(super) fn before_recheck(target: &Path) {
        let hook = BEFORE_RECHECK.with(|slot| slot.borrow().clone());
        if let Some(hook) = hook {
            hook(target);
        }
    }

    /// Runs `hook` with the target path just before the commit (the H61b race point), until it is dropped.
    pub(in super::super) struct BeforeCommit;

    impl BeforeCommit {
        pub(in super::super) fn set(hook: impl Fn(&Path) + 'static) -> Self {
            BEFORE_COMMIT.with(|slot| *slot.borrow_mut() = Some(Rc::new(hook)));
            BeforeCommit
        }
    }

    impl Drop for BeforeCommit {
        fn drop(&mut self) {
            BEFORE_COMMIT.with(|slot| *slot.borrow_mut() = None);
        }
    }

    thread_local! {
        static ATTRIBUTES: Cell<Option<u32>> = const { Cell::new(None) };
    }

    /// Makes the attribute reader of the delete and the move return `attributes` for every name, until it is
    /// dropped: a placeholder (a OneDrive or dedup reparse point) on a platform that has none (SP-M2).
    pub(in super::super) struct Attributes;

    impl Attributes {
        pub(in super::super) fn set(attributes: u32) -> Self {
            ATTRIBUTES.with(|slot| slot.set(Some(attributes)));
            Attributes
        }
    }

    impl Drop for Attributes {
        fn drop(&mut self) {
            ATTRIBUTES.with(|slot| slot.set(None));
        }
    }

    /// The override of the attribute reader, if one is set.
    pub(in super::super) fn attributes_override() -> Option<u32> {
        ATTRIBUTES.with(Cell::get)
    }

    thread_local! {
        static ATTRIBUTES_OF: RefCell<Option<(String, u32)>> = const { RefCell::new(None) };
    }

    /// Makes the walk of a folder move read `attributes` for the entries called `name`, until it is dropped: one
    /// entry that is a reparse point that is not a link, with the rest of the tree as it is.
    pub(in super::super) struct AttributesOf;

    impl AttributesOf {
        pub(in super::super) fn set(name: &str, attributes: u32) -> Self {
            ATTRIBUTES_OF.with(|slot| *slot.borrow_mut() = Some((name.to_owned(), attributes)));
            AttributesOf
        }
    }

    impl Drop for AttributesOf {
        fn drop(&mut self) {
            ATTRIBUTES_OF.with(|slot| *slot.borrow_mut() = None);
        }
    }

    /// The forced attributes of the entry called `name`, if one is set.
    pub(in super::super) fn attributes_of_name(name: &std::ffi::OsStr) -> Option<u32> {
        ATTRIBUTES_OF.with(|slot| {
            slot.borrow()
                .as_ref()
                .filter(|(wanted, _)| std::ffi::OsStr::new(wanted) == name)
                .map(|(_, attributes)| *attributes)
        })
    }

    /// Where in the scan of a folder move a test hook runs.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(in super::super) enum ScanPoint {
        /// Once for every entry the scan visits. The hook gets the entry's name.
        Entry,
        /// After the walk, before the identity recheck. The hook gets the source's path.
        After,
        /// In `rename`, before the source is looked at once more for the commit. The hook gets its path.
        SourceRecheck,
        /// In `rename`, after that look and the stop check, right before the commit. The hook gets the
        /// source's path.
        Commit,
        /// In `rename`, right after a rename call returned. The hook gets the new name's path.
        Committed,
    }

    type ScanHookFn = Rc<dyn Fn(ScanPoint, &str)>;

    thread_local! {
        static SCAN_HOOK: RefCell<Option<ScanHookFn>> = const { RefCell::new(None) };
    }

    /// Runs `hook` at every [`ScanPoint`] of a portable scan on this thread, until it is dropped.
    pub(in super::super) struct ScanHook;

    impl ScanHook {
        pub(in super::super) fn set(hook: impl Fn(ScanPoint, &str) + 'static) -> Self {
            SCAN_HOOK.with(|slot| *slot.borrow_mut() = Some(Rc::new(hook)));
            ScanHook
        }
    }

    impl Drop for ScanHook {
        fn drop(&mut self) {
            SCAN_HOOK.with(|slot| *slot.borrow_mut() = None);
        }
    }

    /// Calls the scan hook, if one is set.
    pub(in super::super) fn scan_point(point: ScanPoint, name: &str) {
        let hook = SCAN_HOOK.with(|slot| slot.borrow().clone());
        if let Some(hook) = hook {
            hook(point, name);
        }
    }

    /// Calls the hook, if one is set.
    pub(in super::super) fn before_commit(target: &Path) {
        let hook = BEFORE_COMMIT.with(|slot| slot.borrow().clone());
        if let Some(hook) = hook {
            hook(target);
        }
    }
}
