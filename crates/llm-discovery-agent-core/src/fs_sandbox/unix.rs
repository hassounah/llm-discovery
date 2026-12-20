//! The unix resolver (D141, D142, D143, D144): the fd walk, the final open, the atomic write and the listing.
//!
//! Every path-based open here is `NOFOLLOW` and `CLOEXEC`, and no path string is resolved again once the pinned
//! dir is open. A resolver takes a `&Rest`, so it cannot run before the deny check. Owners of the bodies:
//! step 4 (`resolve`), step 5 (`write`) and step 6 (`entries`, `open_child`).
//!
//! **How a path is opened (D141).** The base dir is reopened by path and must still have the identity recorded
//! for it. Below it, Linux and Android make one `openat2` call with `BENEATH | NO_SYMLINKS | NO_MAGICLINKS`;
//! every other case, and a blocked `openat2`, walks the components with one `openat` each, never following a
//! link. The two give the same answers (H63). There is no path-based fallback.
//!
//! **After the open (D142, D154).** The type is checked (`NotRegular`), then the file system
//! (`SpecialFilesystem`), then the real path read back from the fd must equal the base plus the rest under the
//! fold (`Alias`), and the deny set runs on it again (`Denied`). A real path that cannot be read passes: the fd
//! walk is the authority.

use std::io;
use std::os::fd::{AsFd, BorrowedFd, OwnedFd};

use rustix::fs::{AtFlags, FileType, Mode, OFlags};
use rustix::io::Errno;

use super::canonical::{CanonicalDir, DirId, counter};
use super::deny;
use super::display;
use super::error::{Op, SandboxError, SandboxErrorKind};
use super::fold;
use super::permit::Rest;
use super::{
    FileStamp, How, Listing, Resolved, SandboxDir, SandboxFile, WriteOptions, WriteReport,
};

#[cfg(target_vendor = "apple")]
use super::apple as sys;
#[cfg(any(target_os = "linux", target_os = "android"))]
use super::linux as sys;
#[cfg(not(any(target_os = "linux", target_os = "android", target_vendor = "apple")))]
use other as sys;

/// The flags of every directory open: no link is followed.
const DIR: OFlags = OFlags::DIRECTORY
    .union(OFlags::NOFOLLOW)
    .union(OFlags::CLOEXEC);

/// The flags of the final open of a file for reading. `NONBLOCK` and `NOCTTY` keep a FIFO or a terminal from
/// hanging or capturing the process before the type check.
const FILE: OFlags = OFlags::NOFOLLOW
    .union(OFlags::NONBLOCK)
    .union(OFlags::NOCTTY)
    .union(OFlags::CLOEXEC);

/// Why a resolver step failed: a refusal, or an operating-system error.
#[derive(Debug)]
pub(super) enum Fail {
    /// A refusal of this kind.
    Kind(SandboxErrorKind),
    /// An operating-system error.
    Io(io::Error),
}

impl Fail {
    /// The error for the model, echoing `input`.
    fn error(self, op: Op, input: &str) -> SandboxError {
        match self {
            Fail::Kind(kind) => SandboxError::input(kind, input),
            Fail::Io(source) => SandboxError::io(op, input, source),
        }
    }
}

impl From<Errno> for Fail {
    fn from(errno: Errno) -> Self {
        Fail::Io(io::Error::from(errno))
    }
}

/// The result of one `openat2` attempt.
#[derive(Debug)]
pub(super) enum Beneath {
    /// The file is open.
    Opened(OwnedFd),
    /// `openat2` cannot answer here: walk the components instead.
    Walk,
    /// The open failed with this answer.
    Failed(Fail),
}

/// An open directory: its fd, and the `st_dev` that a listing child is compared with.
#[derive(Debug)]
pub(super) struct DirHandle {
    fd: OwnedFd,
    dev: i128,
}

impl DirHandle {
    /// Wraps an open directory `fd`, reading its `st_dev`.
    fn new(fd: OwnedFd) -> Result<Self, Fail> {
        let stat = rustix::fs::fstat(&fd)?;
        Ok(Self {
            fd,
            dev: i128::from(stat.st_dev),
        })
    }

    /// The directory's fd.
    pub(super) fn fd(&self) -> BorrowedFd<'_> {
        self.fd.as_fd()
    }

    /// The device the directory is on.
    pub(super) fn dev(&self) -> i128 {
        self.dev
    }
}

#[cfg(test)]
thread_local! {
    static FORCE_WALK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Makes every open on this thread walk instead of calling `openat2`, until it is dropped. It never touches the
/// process-wide latch (B-M7).
#[cfg(test)]
pub(super) struct ForceWalk;

#[cfg(test)]
impl ForceWalk {
    pub(super) fn on() -> Self {
        FORCE_WALK.with(|flag| flag.set(true));
        ForceWalk
    }
}

#[cfg(test)]
impl Drop for ForceWalk {
    fn drop(&mut self) {
        FORCE_WALK.with(|flag| flag.set(false));
    }
}

/// One `openat2` attempt on `rel` below `dir`, or `Walk` when this platform, the latch or a test says so.
fn beneath(dir: BorrowedFd<'_>, rel: &str, flags: OFlags) -> Beneath {
    #[cfg(test)]
    if FORCE_WALK.with(std::cell::Cell::get) {
        return Beneath::Walk;
    }
    sys::open_beneath(dir, rel, flags)
}

/// Reopens the base dir by its path and checks its identity (D141 item 1). A dir that is gone, replaced, or
/// replaced by a link is `RootChanged`.
fn pin(base: &CanonicalDir) -> Result<OwnedFd, Fail> {
    counter::bump("pin");
    let fd = match rustix::fs::open(base.path(), OFlags::RDONLY | DIR, Mode::empty()) {
        Ok(fd) => fd,
        Err(Errno::LOOP | Errno::MLINK | Errno::NOTDIR | Errno::NOENT) => {
            return Err(Fail::Kind(SandboxErrorKind::RootChanged));
        }
        Err(errno) => return Err(errno.into()),
    };
    match DirId::from_fd(&fd) {
        Ok(id) if id == base.id() => Ok(fd),
        Ok(_) => Err(Fail::Kind(SandboxErrorKind::RootChanged)),
        Err(source) => Err(Fail::Io(source)),
    }
}

/// What an `ENOTDIR` from opening `name` below `dir` means: a link (an `O_PATH` or `DIRECTORY` open of a link
/// reports `ENOTDIR`), or a file.
fn classify_not_a_dir(dir: BorrowedFd<'_>, name: &str) -> Fail {
    match rustix::fs::statat(dir, name, AtFlags::SYMLINK_NOFOLLOW) {
        Ok(stat) if FileType::from_raw_mode(stat.st_mode) == FileType::Symlink => {
            Fail::Kind(SandboxErrorKind::Symlink)
        }
        Ok(_) => Fail::Kind(SandboxErrorKind::NotADirectory),
        Err(Errno::NOENT) => Fail::Kind(SandboxErrorKind::NotFound),
        Err(errno) => errno.into(),
    }
}

/// Whether `name` is one plain component: not empty, not `.` or `..`, and without `/` or NUL. `shape` and
/// `syntax` already remove these; the walk checks again, because `openat(dir, "..")` would leave the base
/// and the two resolvers must answer alike.
fn valid_component(name: &str) -> bool {
    !name.is_empty() && name != "." && name != ".." && !name.contains(['/', '\0'])
}

/// A bug in the caller, never the model's fault: a component that is not one plain name.
fn check_components(components: &[String]) -> Result<(), Fail> {
    if components.iter().all(|c| valid_component(c)) {
        Ok(())
    } else {
        Err(Fail::Kind(SandboxErrorKind::Internal))
    }
}

/// Opens the directory `name` below `dir`, without following a link. `extra` is `PATH` (Linux intermediates)
/// or nothing.
fn open_component(dir: BorrowedFd<'_>, name: &str, extra: OFlags) -> Result<OwnedFd, Fail> {
    match rustix::fs::openat(dir, name, extra | OFlags::RDONLY | DIR, Mode::empty()) {
        Ok(fd) => Ok(fd),
        Err(Errno::LOOP | Errno::MLINK) => Err(Fail::Kind(SandboxErrorKind::Symlink)),
        Err(Errno::NOTDIR) => Err(classify_not_a_dir(dir, name)),
        Err(Errno::NOENT) => Err(Fail::Kind(SandboxErrorKind::NotFound)),
        Err(errno) => Err(errno.into()),
    }
}

/// Walks `components` below `start`, one `openat` each. Intermediates are `O_PATH` on Linux; the last dir is
/// always `RDONLY` when `last_full` is set, because an `O_PATH` fd can be neither fsynced nor listed.
fn walk_dirs(
    start: BorrowedFd<'_>,
    components: &[String],
    last_full: bool,
) -> Result<OwnedFd, Fail> {
    check_components(components)?;
    let mut current: Option<OwnedFd> = None;
    for (index, name) in components.iter().enumerate() {
        let full = last_full && index + 1 == components.len();
        let extra = if full {
            OFlags::empty()
        } else {
            sys::INTERMEDIATE
        };
        let dir = current.as_ref().map_or(start, AsFd::as_fd);
        let next = open_component(dir, name, extra)?;
        current = Some(next);
    }
    match current {
        Some(fd) => Ok(fd),
        // No component: the start dir itself, reopened so that the caller owns an fd.
        None => open_component(start, ".", OFlags::empty()),
    }
}

/// The walk for a read: every dir but the last component, then the final `RDONLY|NOFOLLOW|NONBLOCK` open.
pub(super) fn walk_read(start: BorrowedFd<'_>, rest: &[String]) -> Result<OwnedFd, Fail> {
    counter::bump("walk_read");
    let Some((name, parents)) = rest.split_last() else {
        return Err(Fail::Kind(SandboxErrorKind::NotRegular));
    };
    check_components(rest)?;
    let parent = walk_dirs(start, parents, false)?;
    match rustix::fs::openat(&parent, name.as_str(), OFlags::RDONLY | FILE, Mode::empty()) {
        Ok(fd) => Ok(fd),
        Err(Errno::LOOP | Errno::MLINK) => Err(Fail::Kind(SandboxErrorKind::Symlink)),
        // A socket cannot be opened for reading.
        Err(Errno::NXIO) => Err(Fail::Kind(SandboxErrorKind::NotRegular)),
        Err(Errno::NOTDIR) => Err(classify_not_a_dir(parent.as_fd(), name)),
        Err(Errno::NOENT) => Err(Fail::Kind(SandboxErrorKind::NotFound)),
        Err(errno) => Err(errno.into()),
    }
}

/// The walk for a directory: every component, the last one `RDONLY`.
pub(super) fn walk_dir(start: BorrowedFd<'_>, rest: &[String]) -> Result<OwnedFd, Fail> {
    counter::bump("walk_dir");
    walk_dirs(start, rest, true)
}

/// The walk for the parent of a write target: every component but the last, the parent `RDONLY`. Returns the
/// parent and the target's name.
pub(super) fn walk_parent<'r>(
    start: BorrowedFd<'_>,
    rest: &'r [String],
) -> Result<(OwnedFd, &'r str), Fail> {
    counter::bump("walk_parent");
    let Some((name, parents)) = rest.split_last() else {
        return Err(Fail::Kind(SandboxErrorKind::NotRegular));
    };
    check_components(rest)?;
    Ok((walk_dirs(start, parents, true)?, name.as_str()))
}

/// Opens the regular file `rest` below `start` for reading: one `openat2` call, or the walk.
///
/// An `ENOTDIR` from `openat2` is classified by the walk: opening a link with `DIRECTORY` reports `ENOTDIR`,
/// and the walk tells that apart from a file with `statat(SYMLINK_NOFOLLOW)`, so both resolvers answer alike
/// (H63).
fn open_read(start: BorrowedFd<'_>, rest: &[String]) -> Result<OwnedFd, Fail> {
    if rest.is_empty() {
        // A target with no file name (D159); `openat2` would say `ENOENT` for the empty path.
        return Err(Fail::Kind(SandboxErrorKind::NotRegular));
    }
    check_components(rest)?;
    match beneath(start, &rest.join("/"), OFlags::RDONLY | FILE) {
        Beneath::Opened(fd) => Ok(fd),
        Beneath::Failed(Fail::Kind(SandboxErrorKind::NotADirectory)) | Beneath::Walk => {
            walk_read(start, rest)
        }
        Beneath::Failed(fail) => Err(fail),
    }
}

/// Opens the directory `rest` below `start`: one `openat2` call, or the walk. No component gives the start dir.
/// An `ENOTDIR` is classified by the walk, as in [`open_read`].
fn open_dir(start: BorrowedFd<'_>, rest: &[String]) -> Result<OwnedFd, Fail> {
    if rest.is_empty() {
        return walk_dirs(start, rest, true);
    }
    check_components(rest)?;
    match beneath(start, &rest.join("/"), OFlags::RDONLY | DIR) {
        Beneath::Opened(fd) => Ok(fd),
        Beneath::Failed(Fail::Kind(SandboxErrorKind::NotADirectory)) | Beneath::Walk => {
            walk_dir(start, rest)
        }
        Beneath::Failed(fail) => Err(fail),
    }
}

/// Opens the parent dir of the write target `rest` below `start`, and returns it with the target's name. A
/// target at the top of `start` has `start` itself (reopened) as its parent.
fn open_parent<'r>(start: BorrowedFd<'_>, rest: &'r [String]) -> Result<(OwnedFd, &'r str), Fail> {
    let Some((name, parents)) = rest.split_last() else {
        return Err(Fail::Kind(SandboxErrorKind::NotRegular));
    };
    check_components(rest)?;
    if parents.is_empty() {
        return Ok((walk_dirs(start, parents, true)?, name.as_str()));
    }
    match beneath(start, &parents.join("/"), OFlags::RDONLY | DIR) {
        Beneath::Opened(fd) => Ok((fd, name.as_str())),
        Beneath::Failed(Fail::Kind(SandboxErrorKind::NotADirectory)) | Beneath::Walk => {
            walk_parent(start, rest)
        }
        Beneath::Failed(fail) => Err(fail),
    }
}

/// Whether the real path `real` of an opened file is `base` plus `below`, component by component, under the
/// fold when `fold_names` is set (the platform's allow side, D138). A pure function (H80).
pub(super) fn real_matches(
    real: &[&str],
    base: &[&str],
    below: &[String],
    fold_names: bool,
) -> bool {
    let same = |a: &str, b: &str| {
        if fold_names {
            fold::fold(a) == fold::fold(b)
        } else {
            a == b
        }
    };
    real.len() == base.len() + below.len()
        && real
            .iter()
            .zip(base.iter().copied().chain(below.iter().map(String::as_str)))
            .all(|(r, expected)| same(r, expected))
}

#[cfg(test)]
thread_local! {
    static REAL_PATH: std::cell::RefCell<Option<Option<std::path::PathBuf>>> =
        const { std::cell::RefCell::new(None) };
}

/// Makes the real path read back from every fd on this thread `path` (`None`: unreadable), until it is dropped.
#[cfg(test)]
pub(super) struct RealPathOverride;

#[cfg(test)]
impl RealPathOverride {
    pub(super) fn set(path: Option<std::path::PathBuf>) -> Self {
        REAL_PATH.with(|slot| *slot.borrow_mut() = Some(path));
        RealPathOverride
    }
}

#[cfg(test)]
impl Drop for RealPathOverride {
    fn drop(&mut self) {
        REAL_PATH.with(|slot| *slot.borrow_mut() = None);
    }
}

/// The real path of `fd`, or what a test set.
fn real_path_of(fd: &OwnedFd) -> Option<std::path::PathBuf> {
    #[cfg(test)]
    if let Some(forced) = REAL_PATH.with(|slot| slot.borrow().clone()) {
        return forced;
    }
    sys::real_path(fd)
}

/// The post-open real path check (D154): the equality with the base plus `below` first (`Alias`), then the deny
/// set on the real components (with `tail`, the name of a write target, appended). A real path that cannot be
/// read passes.
fn check_real_path(
    fd: &OwnedFd,
    base: &CanonicalDir,
    below: &[String],
    tail: Option<&str>,
    rest: &Rest,
) -> Result<(), Fail> {
    let Some(real) = real_path_of(fd) else {
        return Ok(());
    };
    let Some(text) = real.to_str() else {
        return Err(Fail::Kind(SandboxErrorKind::Alias));
    };
    let real_parts: Vec<&str> = text.split('/').filter(|c| !c.is_empty()).collect();
    if !real_matches(&real_parts, &base.components(), below, fold::allow_side()) {
        // A file unlinked after the open reads back as `<path> (deleted)`: it is gone, not an alias.
        let kind = if text.ends_with(" (deleted)") {
            SandboxErrorKind::NotFound
        } else {
            SandboxErrorKind::Alias
        };
        return Err(Fail::Kind(kind));
    }
    let mut full = real_parts;
    full.extend(tail);
    match deny::evaluate(&full, rest.op(), rest.protected()) {
        Some(kind) => Err(Fail::Kind(SandboxErrorKind::Denied(kind))),
        None => Ok(()),
    }
}

/// The file system check (D142): a kernel or device file system is `SpecialFilesystem`.
fn check_filesystem(fd: &OwnedFd) -> Result<(), Fail> {
    match sys::is_special_fs(fd.as_fd()) {
        Ok(false) => Ok(()),
        Ok(true) => Err(Fail::Kind(SandboxErrorKind::SpecialFilesystem)),
        Err(source) => Err(Fail::Io(source)),
    }
}

/// What a file looked like at open: `(dev, ino, size, mtime ns, ctime ns)`.
fn stamp(stat: &rustix::fs::Stat) -> FileStamp {
    let nanos = |secs: i128, nsec: i128| secs * 1_000_000_000 + nsec;
    FileStamp::from_parts([
        i128::from(stat.st_dev),
        i128::from(stat.st_ino),
        i128::from(stat.st_size),
        nanos(i128::from(stat.st_mtime), i128::from(stat.st_mtime_nsec)),
        nanos(i128::from(stat.st_ctime), i128::from(stat.st_ctime_nsec)),
    ])
}

/// The checks after the final open of a file, then the `SandboxFile`.
fn finish_file(
    fd: OwnedFd,
    base: &CanonicalDir,
    rest: &Rest,
    input: &str,
) -> Result<Resolved, Fail> {
    // The type first (D142): a device on a device file system is `NotRegular`, whichever file system it is on.
    let stat = rustix::fs::fstat(&fd)?;
    if FileType::from_raw_mode(stat.st_mode) != FileType::RegularFile {
        return Err(Fail::Kind(SandboxErrorKind::NotRegular));
    }
    check_filesystem(&fd)?;
    check_real_path(&fd, base, rest.components(), None, rest)?;
    // The open was `NONBLOCK` only to keep a FIFO from hanging; the file the caller reads is a regular one.
    let flags = rustix::fs::fcntl_getfl(&fd)?;
    rustix::fs::fcntl_setfl(&fd, flags - OFlags::NONBLOCK)?;
    let size = u64::try_from(stat.st_size).unwrap_or(0);
    Ok(Resolved::File(SandboxFile::new(
        std::fs::File::from(fd),
        stamp(&stat),
        size,
        base.clone(),
        input.to_owned(),
    )))
}

/// The checks after the open of a directory, then the `SandboxDir`.
fn finish_dir(
    fd: OwnedFd,
    base: &CanonicalDir,
    rest: &Rest,
    input: &str,
) -> Result<Resolved, Fail> {
    check_filesystem(&fd)?;
    check_real_path(&fd, base, rest.components(), None, rest)?;
    let full: Vec<String> = base
        .components()
        .into_iter()
        .map(fold::fold)
        .chain(rest.components().iter().map(|c| fold::fold(c)))
        .collect();
    Ok(Resolved::Dir(SandboxDir {
        handle: DirHandle::new(fd)?,
        entry: base.clone(),
        relative: display::escape_capped(input),
        full,
        depth: rest.components().len(),
    }))
}

/// Resolves `rest` below the pinned `base` on held fds, and opens what `how` asks for.
pub(super) fn resolve(
    base: &CanonicalDir,
    rest: &Rest,
    how: How,
) -> Result<Resolved, SandboxError> {
    counter::bump("resolve");
    let input = rest.components().join("/");
    let fail = |f: Fail| f.error(rest.op(), &input);
    let pinned = pin(base).map_err(fail)?;
    match how {
        How::Read => {
            let fd = open_read(pinned.as_fd(), rest.components()).map_err(fail)?;
            finish_file(fd, base, rest, &input).map_err(fail)
        }
        How::Dir => {
            let fd = if rest.components().is_empty() {
                pinned
            } else {
                open_dir(pinned.as_fd(), rest.components()).map_err(fail)?
            };
            finish_dir(fd, base, rest, &input).map_err(fail)
        }
        How::WriteParent { create_dirs, .. } => {
            if create_dirs {
                // STUB(step 5): the walk that creates the missing levels, and both bounds.
                return Err(SandboxError::path(SandboxErrorKind::Unimplemented));
            }
            let (fd, name) = open_parent(pinned.as_fd(), rest.components()).map_err(fail)?;
            let parents = &rest.components()[..rest.components().len() - 1];
            check_filesystem(&fd).map_err(fail)?;
            check_real_path(&fd, base, parents, Some(name), rest).map_err(fail)?;
            Ok(Resolved::Parent(DirHandle::new(fd).map_err(fail)?))
        }
    }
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

/// The platform layer of a unix that is neither Linux, Android nor an Apple target: every open walks, there is
/// no real path, and no file system is refused. Not a supported target; it only keeps the crate compiling.
#[cfg(not(any(target_os = "linux", target_os = "android", target_vendor = "apple")))]
mod other {
    use std::io;
    use std::os::fd::{BorrowedFd, OwnedFd};
    use std::path::PathBuf;

    use rustix::fs::OFlags;

    use super::Beneath;

    pub(super) const INTERMEDIATE: OFlags = OFlags::empty();

    pub(super) fn open_beneath(_dir: BorrowedFd<'_>, _rel: &str, _flags: OFlags) -> Beneath {
        Beneath::Walk
    }

    pub(super) fn is_special_fs(_fd: BorrowedFd<'_>) -> io::Result<bool> {
        Ok(false)
    }

    pub(super) fn real_path(_fd: &OwnedFd) -> Option<PathBuf> {
        None
    }
}
