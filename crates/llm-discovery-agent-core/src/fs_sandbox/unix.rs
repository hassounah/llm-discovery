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

use std::hash::{BuildHasher, RandomState};
use std::io::{self, Write};
use std::os::fd::{AsFd, BorrowedFd, OwnedFd};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use rustix::fs::{AtFlags, FileType, Mode, OFlags};
use rustix::io::Errno;

use super::canonical::{CanonicalDir, DirId, counter};
use super::deny;
use super::deny::ProtectedSet;
use super::display;
use super::error::{Op, SandboxError, SandboxErrorKind};
use super::fold;
use super::lexical;
use super::permit::Rest;
use super::{
    DirEntry, EntryKind, Expect, FileStamp, How, Listing, MAX_COMPONENT_BYTES, MAX_DIR_NAMES,
    MAX_NEW_DIRS, Resolved, SandboxDir, SandboxFile, WriteOptions, WriteOutcome, WriteReport,
    is_temp_name,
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
    /// An operating-system error of a different operation than the caller's (a folder that could not be created
    /// inside a write).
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

impl From<Errno> for Fail {
    fn from(errno: Errno) -> Self {
        Fail::Io(io::Error::from(errno))
    }
}

/// The result of one `openat2` attempt.
#[derive(Debug)]
pub(super) enum Beneath {
    /// The file is open.
    #[cfg_attr(
        target_vendor = "apple",
        allow(dead_code, reason = "only `openat2` on Linux answers")
    )]
    Opened(OwnedFd),
    /// `openat2` cannot answer here: walk the components instead.
    Walk,
    /// The open failed with this answer.
    #[cfg_attr(
        target_vendor = "apple",
        allow(dead_code, reason = "only `openat2` on Linux answers")
    )]
    Failed(Fail),
}

/// An open directory: its fd, and the `st_dev` that a listing child is compared with.
#[derive(Debug)]
pub(super) struct DirHandle {
    fd: OwnedFd,
    dev: i128,
    /// The real names below the entry, not folded: a child's real path must equal the entry plus these plus its
    /// name.
    below: Vec<String>,
    /// The protected dirs that a child is denied against.
    protected: Arc<ProtectedSet>,
}

impl DirHandle {
    /// Wraps an open directory `fd`, reading its `st_dev`.
    fn new(fd: OwnedFd, below: Vec<String>, protected: Arc<ProtectedSet>) -> Result<Self, Fail> {
        let stat = rustix::fs::fstat(&fd)?;
        Ok(Self {
            fd,
            dev: i128::from(stat.st_dev),
            below,
            protected,
        })
    }

    /// The same handle with another recorded device, to test the mount boundary.
    #[cfg(test)]
    pub(super) fn with_dev(mut self, dev: i128) -> Self {
        self.dev = dev;
        self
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
pub(super) fn pin(base: &CanonicalDir) -> Result<OwnedFd, Fail> {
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

/// Whether an errno of opening a file for reading can mean "this is a socket or another special file": Linux
/// says `ENXIO` for a socket, macOS says `EOPNOTSUPP` (`ENOTSUP`).
pub(super) fn open_refused_for_type(errno: Errno) -> bool {
    [Errno::NXIO, Errno::NOTSUP, Errno::OPNOTSUPP].contains(&errno)
}

/// The type of `name` before the final open of a file (D206): a socket, pipe, device or folder is `NotRegular`
/// with **no `open`**, because opening a device can have effects of its own. A link, a missing name and a
/// regular file go on to the open, which stays the authority (`O_NOFOLLOW`, then `fstat`); a window between
/// this look and the open remains, and the open's own check covers it.
fn refuse_unless_openable(parent: BorrowedFd<'_>, name: &str) -> Result<(), Fail> {
    match rustix::fs::statat(parent, name, AtFlags::SYMLINK_NOFOLLOW) {
        Ok(stat) => match FileType::from_raw_mode(stat.st_mode) {
            FileType::RegularFile | FileType::Symlink => Ok(()),
            _ => Err(Fail::Kind(SandboxErrorKind::NotRegular)),
        },
        Err(_) => Ok(()),
    }
}

// The final opens of a file that this thread made, for the H87 row.
#[cfg(test)]
thread_local! {
    static FINAL_OPENS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Takes and resets the count of final file opens on this thread.
#[cfg(test)]
pub(super) fn take_final_opens() -> usize {
    FINAL_OPENS.with(|count| count.replace(0))
}

/// Counts a final open (tests only).
fn note_final_open() {
    #[cfg(test)]
    FINAL_OPENS.with(|count| count.set(count.get() + 1));
}

/// What an open that failed with a type-like errno means: the name is looked at without following a link, and
/// a socket, pipe or device is `NotRegular`; anything else is the operating-system error as it was.
fn classify_unopenable(dir: BorrowedFd<'_>, name: &str, errno: Errno) -> Fail {
    match rustix::fs::statat(dir, name, AtFlags::SYMLINK_NOFOLLOW) {
        Ok(stat) if FileType::from_raw_mode(stat.st_mode) != FileType::RegularFile => {
            Fail::Kind(SandboxErrorKind::NotRegular)
        }
        _ => errno.into(),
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
    open_final_file(parent.as_fd(), name)
}

/// The final open of a file for reading: `name` below `parent`, `RDONLY|NOFOLLOW|NONBLOCK|NOCTTY`.
fn open_final_file(parent: BorrowedFd<'_>, name: &str) -> Result<OwnedFd, Fail> {
    refuse_unless_openable(parent, name)?;
    note_final_open();
    match rustix::fs::openat(parent, name, OFlags::RDONLY | FILE, Mode::empty()) {
        Ok(fd) => Ok(fd),
        Err(Errno::LOOP | Errno::MLINK) => Err(Fail::Kind(SandboxErrorKind::Symlink)),
        Err(errno) if open_refused_for_type(errno) => Err(classify_unopenable(parent, name, errno)),
        Err(Errno::NOTDIR) => Err(classify_not_a_dir(parent, name)),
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

/// Opens the regular file `rest` below `start` for reading: its parent by one `openat2` call or the walk, then
/// the final open.
///
/// An `ENOTDIR` from `openat2` is classified by the walk: opening a link with `DIRECTORY` reports `ENOTDIR`,
/// and the walk tells that apart from a file with `statat(SYMLINK_NOFOLLOW)`, so both resolvers answer alike
/// (H63).
fn open_read(start: BorrowedFd<'_>, rest: &[String]) -> Result<OwnedFd, Fail> {
    if rest.is_empty() {
        // A target with no file name (D159); `openat2` would say `ENOENT` for the empty path.
        return Err(Fail::Kind(SandboxErrorKind::NotRegular));
    }
    // The parent first (one `openat2` or the walk), then the type of the name and the final open on the parent
    // fd (D206): a pipe, socket or device is refused from `statat`, and is never opened.
    check_components(rest)?;
    let Some((name, parents)) = rest.split_last() else {
        return Err(Fail::Kind(SandboxErrorKind::NotRegular));
    };
    if parents.is_empty() {
        return walk_read(start, rest);
    }
    match beneath(start, &parents.join("/"), OFlags::RDONLY | DIR) {
        Beneath::Opened(parent) => open_final_file(parent.as_fd(), name),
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
pub(super) fn open_parent<'r>(
    start: BorrowedFd<'_>,
    rest: &'r [String],
) -> Result<(OwnedFd, &'r str), Fail> {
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
pub(super) fn real_path_of(fd: &OwnedFd) -> Option<std::path::PathBuf> {
    #[cfg(test)]
    if let Some(forced) = REAL_PATH.with(|slot| slot.borrow().clone()) {
        return forced;
    }
    sys::real_path(fd)
}

/// The post-open real path check (D154): the equality with the base plus `below` first (`Alias`), then the deny
/// set on the real components (with `tail`, the name of a write target, appended). A real path that cannot be
/// read passes.
pub(super) fn check_real_path(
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
pub(super) fn check_filesystem(fd: &impl AsFd) -> Result<(), Fail> {
    #[cfg(test)]
    if FORCE_SPECIAL.with(std::cell::Cell::get) {
        return Err(Fail::Kind(SandboxErrorKind::SpecialFilesystem));
    }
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
    below: &[String],
    rest: &Rest,
    input: &str,
) -> Result<Resolved, Fail> {
    // The type first (D142): a device on a device file system is `NotRegular`, whichever file system it is on.
    let stat = rustix::fs::fstat(&fd)?;
    if FileType::from_raw_mode(stat.st_mode) != FileType::RegularFile {
        return Err(Fail::Kind(SandboxErrorKind::NotRegular));
    }
    check_filesystem(&fd)?;
    check_real_path(&fd, base, below, None, rest)?;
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
    below: &[String],
    rest: &Rest,
    input: &str,
) -> Result<Resolved, Fail> {
    check_filesystem(&fd)?;
    check_real_path(&fd, base, below, None, rest)?;
    let full: Vec<String> = base
        .components()
        .into_iter()
        .map(fold::fold)
        .chain(below.iter().map(|c| fold::fold(c)))
        .collect();
    Ok(Resolved::Dir(SandboxDir {
        handle: DirHandle::new(fd, below.to_vec(), rest.protected_arc())?,
        base: base.clone(),
        relative_display: display::escape_capped(input),
        full,
        depth: below.len(),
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
            finish_file(fd, base, rest.components(), rest, &input).map_err(fail)
        }
        How::Dir => {
            let fd = if rest.components().is_empty() {
                pinned
            } else {
                open_dir(pinned.as_fd(), rest.components()).map_err(fail)?
            };
            finish_dir(fd, base, rest.components(), rest, &input).map_err(fail)
        }
        #[cfg(test)]
        How::WriteParent {
            create_dirs,
            grant_new_dirs,
        } => {
            let (fd, _name, _created) = open_write_parent(
                pinned.as_fd(),
                base,
                rest,
                create_dirs,
                grant_new_dirs,
                &Expect::Any,
            )
            .map_err(fail)?;
            let parents = rest.components()[..rest.components().len() - 1].to_vec();
            DirHandle::new(fd, parents, rest.protected_arc()).map_err(fail)?;
            Ok(Resolved::Parent)
        }
    }
}

/// A point of the write where a test can run code (H47b, H48b, H61b).
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Point {
    /// After a `mkdirat` made a level, before it is opened. The hook gets the level's name.
    AfterMkdir,
    /// After the data is synced, before `Expect::Unchanged` is checked again. The hook gets the target's name.
    AfterSync,
    /// After the data is synced and `Expect` re-checked, before the commit. The hook gets the target's name.
    BeforeCommit,
    /// In a listing, after the names are read and before the first is stat'ed. The hook gets an empty name.
    AfterNames,
    /// In `remove`, after the stat and before the stop check and `unlinkat`, so a hook can swap the name or set
    /// the stop flag. The hook gets the name.
    BeforeUnlink,
    /// In `rename`, after the scan and the stop check, right before the commit. The hook gets the source's name.
    #[expect(dead_code, reason = "fired by P1c.2")]
    BeforeRename,
    /// In `rename` of a folder, after the scan walked the subtree, before the identity recheck. The hook gets
    /// the source's name.
    #[expect(dead_code, reason = "fired by P1d")]
    AfterScan,
    /// In the scan, once for every entry it visits (for the rows that act after N entries). The hook gets the
    /// entry's name.
    #[expect(dead_code, reason = "fired by P1d")]
    ScanEntry,
}

#[cfg(test)]
type Hook = Box<dyn FnMut(Point, &str)>;

#[cfg(test)]
thread_local! {
    static HOOK: std::cell::RefCell<Option<Hook>> = const { std::cell::RefCell::new(None) };
    static FORCE_COMMIT: std::cell::Cell<Option<Commit>> = const { std::cell::Cell::new(None) };
    static FORCE_SPECIAL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static FORCE_CHOWN_PERM: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static FORCE_DIR_SYNC: std::cell::Cell<Option<Errno>> = const { std::cell::Cell::new(None) };
    static DIR_SYNCS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static FORCE_STAT_ERR: std::cell::RefCell<Option<(Vec<u8>, Errno)>> =
        const { std::cell::RefCell::new(None) };
    static LAST_COMMIT: std::cell::Cell<Option<Commit>> = const { std::cell::Cell::new(None) };
}

/// The commit strategy that the last new-file commit on this thread ended with (the proof that a forced strategy
/// was the one that ran).
#[cfg(test)]
pub(super) fn last_commit() -> Option<Commit> {
    LAST_COMMIT.with(std::cell::Cell::get)
}

/// Makes every file system check on this thread say `SpecialFilesystem`, until it is dropped (M2).
#[cfg(test)]
pub(super) struct ForceSpecial;

#[cfg(test)]
impl ForceSpecial {
    pub(super) fn on() -> Self {
        FORCE_SPECIAL.with(|flag| flag.set(true));
        ForceSpecial
    }
}

#[cfg(test)]
impl Drop for ForceSpecial {
    fn drop(&mut self) {
        FORCE_SPECIAL.with(|flag| flag.set(false));
    }
}

/// Runs `hook` at every [`Point`] of a write on this thread, until it is dropped.
#[cfg(test)]
pub(super) struct RaceHook;

#[cfg(test)]
impl RaceHook {
    pub(super) fn on(hook: impl FnMut(Point, &str) + 'static) -> Self {
        HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
        RaceHook
    }
}

#[cfg(test)]
impl Drop for RaceHook {
    fn drop(&mut self) {
        HOOK.with(|slot| *slot.borrow_mut() = None);
    }
}

/// Runs the test hook, if there is one.
#[cfg(test)]
pub(super) fn fire(point: Point, name: &str) {
    HOOK.with(|slot| {
        if let Some(hook) = slot.borrow_mut().as_mut() {
            hook(point, name);
        }
    });
}

/// How a new target is committed (PS-H4 item 2), in the order they are tried.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Commit {
    /// `renameat` with `NOREPLACE`.
    NoReplace,
    /// `linkat` the temp file to the target, then unlink the temp file.
    LinkUnlink,
    /// Look for the target, then `renameat`: a race window that is documented.
    StatRename,
}

/// Forces one commit strategy on this thread, with no fallback to the next, until it is dropped. It never
/// touches the `openat2` latch.
#[cfg(test)]
pub(super) struct ForceCommit;

#[cfg(test)]
impl ForceCommit {
    pub(super) fn on(commit: Commit) -> Self {
        FORCE_COMMIT.with(|slot| slot.set(Some(commit)));
        ForceCommit
    }
}

#[cfg(test)]
impl Drop for ForceCommit {
    fn drop(&mut self) {
        FORCE_COMMIT.with(|slot| slot.set(None));
    }
}

#[cfg(test)]
fn forced_commit() -> Option<Commit> {
    FORCE_COMMIT.with(std::cell::Cell::get)
}

#[cfg(not(test))]
fn forced_commit() -> Option<Commit> {
    None
}

/// Why a new target could not be committed.
#[derive(Debug)]
enum CommitFail {
    /// The target appeared while the temp file was written.
    Exists,
    /// An operating-system error.
    Errno(Errno),
}

/// Which bound a count of new folders breaks: `MAX_NEW_DIRS` is `TooManyNewDirs`, a grant's `new_dirs` is
/// `Changed` (D158, OD-5).
pub(super) fn over_bound(total: usize, grant: Option<usize>) -> Option<SandboxErrorKind> {
    if total > MAX_NEW_DIRS {
        Some(SandboxErrorKind::TooManyNewDirs)
    } else if grant.is_some_and(|allowed| total > allowed) {
        Some(SandboxErrorKind::Changed)
    } else {
        None
    }
}

/// The checks on an existing write target (H53b): it must be a regular file, owned by the effective user, with
/// one hard link.
pub(super) fn check_target(
    uid: u32,
    euid: u32,
    nlink: u64,
    kind: FileType,
) -> Result<(), SandboxErrorKind> {
    if kind != FileType::RegularFile {
        Err(SandboxErrorKind::NotRegular)
    } else if uid != euid {
        Err(SandboxErrorKind::NotOwned)
    } else if nlink != 1 {
        Err(SandboxErrorKind::MultipleLinks)
    } else {
        Ok(())
    }
}

/// Walks the parents of a write target below `start` and makes the missing ones, one `mkdirat` each (D158).
/// The bounds are checked at each missing level against what was made so far plus what is still missing, so a
/// folder that appears or vanishes during the walk cannot push the count past either bound. Nothing made is
/// rolled back (S-L7). Returns the parent, the target's name and the folders made.
pub(super) fn create_parent<'r>(
    start: BorrowedFd<'_>,
    rest: &'r [String],
    grant_new_dirs: Option<usize>,
    expect: &Expect,
) -> Result<(OwnedFd, &'r str, usize), Fail> {
    let Some((name, parents)) = rest.split_last() else {
        return Err(Fail::Kind(SandboxErrorKind::NotRegular));
    };
    check_components(rest)?;
    let mut current: Option<OwnedFd> = None;
    let mut created = 0;
    for (index, component) in parents.iter().enumerate() {
        let dir = current.as_ref().map_or(start, AsFd::as_fd);
        let extra = if index + 1 == parents.len() {
            OFlags::empty()
        } else {
            sys::INTERMEDIATE
        };
        let next = match open_component(dir, component, extra) {
            Ok(fd) => fd,
            Err(Fail::Kind(SandboxErrorKind::NotFound)) => {
                // A file that must be unchanged cannot sit below a level that is missing: refuse before any
                // folder is made, so a model cannot leave stray folders this way (M3).
                if matches!(expect, Expect::Unchanged(_)) {
                    return Err(Fail::Kind(SandboxErrorKind::Changed));
                }
                let missing = parents.len() - index;
                if let Some(kind) = over_bound(created + missing, grant_new_dirs) {
                    return Err(Fail::Kind(kind));
                }
                // Never make a folder on a kernel or device file system (S-H4, M2).
                check_filesystem(&dir)?;
                match rustix::fs::mkdirat(dir, component.as_str(), Mode::from_bits_truncate(0o777))
                {
                    Ok(()) => {
                        created += 1;
                        // The new folder's entry is in `dir`: sync it, so that a crash after the file is
                        // committed cannot lose the folder that holds it (B-M5). A volume that cannot sync a
                        // folder is no failure; a real error here is before the commit, so it is an `Err`.
                        match reopen_and_sync(dir) {
                            Ok(()) => {}
                            Err(errno) if fsync_is_best_effort(errno) => {}
                            Err(errno) => return Err(Fail::IoAt(Op::CreateFolder, errno.into())),
                        }
                    }
                    Err(Errno::EXIST) => {}
                    Err(errno) => return Err(Fail::IoAt(Op::CreateFolder, io::Error::from(errno))),
                }
                #[cfg(test)]
                fire(Point::AfterMkdir, component);
                open_component(dir, component, extra)?
            }
            Err(other) => return Err(other),
        };
        current = Some(next);
    }
    let parent = match current {
        Some(fd) => fd,
        None => walk_dirs(start, parents, true)?,
    };
    Ok((parent, name.as_str(), created))
}

/// Opens the parent of the write target `rest` below `start` (making the missing levels when `create_dirs`),
/// then runs the file system check and the post-open real path check on it. Returns the parent, the target's
/// name and the folders made.
fn open_write_parent<'r>(
    start: BorrowedFd<'_>,
    base: &CanonicalDir,
    rest: &'r Rest,
    create_dirs: bool,
    grant_new_dirs: Option<usize>,
    expect: &Expect,
) -> Result<(OwnedFd, &'r str, usize), Fail> {
    let components = rest.components();
    let (fd, name, created) = if create_dirs {
        create_parent(start, components, grant_new_dirs, expect)?
    } else {
        let (fd, name) = open_parent(start, components)?;
        (fd, name, 0)
    };
    let parents = &components[..components.len() - 1];
    check_filesystem(&fd)?;
    check_real_path(&fd, base, parents, Some(name), rest)?;
    Ok((fd, name, created))
}

/// A temp-file name for `name`: `.<name'>.<16 hex>.tmp`, at most `MAX_COMPONENT_BYTES` (`is_temp_name` knows
/// it). `name'` is `name`, cut at a character boundary when it is too long.
#[cfg(test)]
pub(super) fn temp_name(name: &str) -> String {
    temp_name_cut(name, MAX_COMPONENT_BYTES - TEMP_OVERHEAD)
}

/// The dot, the dot, 16 hex digits and `.tmp`.
const TEMP_OVERHEAD: usize = 1 + 1 + 16 + 4;

/// The stem kept when a file system's name limit is below the default (N1): the temp name is then at most 38
/// bytes, and still has the `.<name'>.<16 hex>.tmp` form that `is_temp_name` knows.
const SHORT_STEM: usize = 16;

/// [`temp_name`] with `name'` cut to at most `max_stem` bytes.
fn temp_name_cut(name: &str, max_stem: usize) -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| u64::try_from(since.as_nanos()).unwrap_or(0));
    let salt = nanos ^ COUNTER.fetch_add(1, Ordering::Relaxed).rotate_left(40);
    let token = RandomState::new().hash_one(salt);
    let mut keep = name.len().min(max_stem);
    while !name.is_char_boundary(keep) {
        keep -= 1;
    }
    format!(".{}.{token:016x}.tmp", &name[..keep])
}

#[cfg(test)]
thread_local! {
    static NAME_MAX: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// Makes a name longer than `limit` bytes fail with `ENAMETOOLONG` in the temp open on this thread, as on a file
/// system with a small name limit (N1), until it is dropped.
#[cfg(test)]
pub(super) struct ForceNameMax;

#[cfg(test)]
impl ForceNameMax {
    pub(super) fn on(limit: usize) -> Self {
        NAME_MAX.with(|slot| slot.set(Some(limit)));
        ForceNameMax
    }
}

#[cfg(test)]
impl Drop for ForceNameMax {
    fn drop(&mut self) {
        NAME_MAX.with(|slot| slot.set(None));
    }
}

#[cfg(test)]
thread_local! {
    static NO_ANCESTOR_RULE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Turns off the rule that a folder move cannot go into its own subtree, on this thread, until it is dropped, so
/// that the kernel's own `EINVAL` can be reached (dm10).
#[cfg(test)]
#[expect(dead_code, reason = "used by dm10 in P1c.2")]
pub(super) struct ForceNoAncestorRule;

#[cfg(test)]
#[expect(dead_code, reason = "used by dm10 in P1c.2")]
impl ForceNoAncestorRule {
    pub(super) fn on() -> Self {
        NO_ANCESTOR_RULE.with(|flag| flag.set(true));
        ForceNoAncestorRule
    }
}

#[cfg(test)]
impl Drop for ForceNoAncestorRule {
    fn drop(&mut self) {
        NO_ANCESTOR_RULE.with(|flag| flag.set(false));
    }
}

/// Whether a test turned the ancestor rule off on this thread.
#[cfg(test)]
#[expect(dead_code, reason = "read by P1c.2")]
pub(super) fn ancestor_rule_off() -> bool {
    NO_ANCESTOR_RULE.with(std::cell::Cell::get)
}

/// `openat` of the temp file, or `ENAMETOOLONG` when a test says the name is over the limit.
fn open_temp(parent: &OwnedFd, temp: &str, flags: OFlags, mode: Mode) -> Result<OwnedFd, Errno> {
    #[cfg(test)]
    if NAME_MAX
        .with(std::cell::Cell::get)
        .is_some_and(|limit| temp.len() > limit)
    {
        return Err(Errno::NAMETOOLONG);
    }
    rustix::fs::openat(parent, temp, flags, mode)
}

/// Creates the temp file for `name` in `parent`, with `mode` (the umask applies), trying up to 8 names. On a
/// file system whose name limit is below the name's own length plus the temp suffix (`ENAMETOOLONG`), the stem
/// is cut short once and the open tried again (N1).
fn create_temp(parent: &OwnedFd, name: &str, mode: Mode) -> Result<(OwnedFd, String), Fail> {
    let flags = OFlags::WRONLY | OFlags::CREATE | OFlags::EXCL | OFlags::NOFOLLOW | OFlags::CLOEXEC;
    let mut stem = MAX_COMPONENT_BYTES - TEMP_OVERHEAD;
    for _ in 0..8 {
        let temp = temp_name_cut(name, stem);
        match open_temp(parent, temp.as_str(), flags, mode) {
            Ok(fd) => return Ok((fd, temp)),
            Err(Errno::EXIST) => {}
            Err(Errno::NAMETOOLONG) if stem > SHORT_STEM => stem = SHORT_STEM,
            Err(errno) => return Err(errno.into()),
        }
    }
    Err(Errno::EXIST.into())
}

/// Opens the existing target `name` of a write, or `None` when it is not there (D143 step 3).
// `st_nlink` is a `u64` on Linux and narrower on Apple targets, so the conversion is needed there.
#[allow(clippy::useless_conversion)]
fn open_target(parent: &OwnedFd, name: &str) -> Result<Option<(OwnedFd, rustix::fs::Stat)>, Fail> {
    refuse_unless_openable(parent.as_fd(), name)?;
    note_final_open();
    let fd = match rustix::fs::openat(parent, name, OFlags::RDONLY | FILE, Mode::empty()) {
        Ok(fd) => fd,
        Err(Errno::NOENT) => return Ok(None),
        Err(Errno::LOOP | Errno::MLINK) => return Err(Fail::Kind(SandboxErrorKind::Symlink)),
        Err(errno) if open_refused_for_type(errno) => {
            return Err(classify_unopenable(parent.as_fd(), name, errno));
        }
        Err(errno) => return Err(errno.into()),
    };
    let stat = rustix::fs::fstat(&fd)?;
    check_target(
        stat.st_uid,
        rustix::process::geteuid().as_raw(),
        u64::from(stat.st_nlink),
        FileType::from_raw_mode(stat.st_mode),
    )
    .map_err(Fail::Kind)?;
    Ok(Some((fd, stat)))
}

/// `Expect` against the target as opened: `Absent` refuses an existing file, `Unchanged` a missing or different
/// one.
fn check_expect(expect: &Expect, target: Option<&rustix::fs::Stat>) -> Result<(), Fail> {
    match (expect, target) {
        (Expect::Absent, Some(_)) => Err(Fail::Kind(SandboxErrorKind::AlreadyExists)),
        (Expect::Unchanged(want), Some(stat)) if stamp(stat) == *want => Ok(()),
        (Expect::Unchanged(_), _) => Err(Fail::Kind(SandboxErrorKind::Changed)),
        _ => Ok(()),
    }
}

/// `Expect::Unchanged` again, after the data is synced: the held fd and the name must both still have the
/// stamp. A window of a few syscalls remains; this is documented.
pub(super) fn recheck_unchanged(
    parent: &OwnedFd,
    name: &str,
    held: &OwnedFd,
    want: &FileStamp,
) -> Result<(), Fail> {
    let changed = || Fail::Kind(SandboxErrorKind::Changed);
    if stamp(&rustix::fs::fstat(held)?) != *want {
        return Err(changed());
    }
    match rustix::fs::statat(parent, name, AtFlags::SYMLINK_NOFOLLOW) {
        Ok(stat) if stamp(&stat) == *want => Ok(()),
        Ok(_) | Err(Errno::NOENT) => Err(changed()),
        Err(errno) => Err(errno.into()),
    }
}

/// Commits the temp file `temp` as the new target `name` (S-M1, D158): `NOREPLACE`, then link and unlink, then
/// a look and a rename. A strategy that is not usable here falls to the next; a test can force one.
fn commit_new(parent: &OwnedFd, temp: &str, name: &str) -> Result<(), CommitFail> {
    let forced = forced_commit();
    let mut strategy = forced.unwrap_or(Commit::NoReplace);
    loop {
        let may_fall = forced.is_none();
        #[cfg(test)]
        LAST_COMMIT.with(|slot| slot.set(Some(strategy)));
        match strategy {
            Commit::NoReplace => match sys::rename_noreplace(parent.as_fd(), temp, name) {
                Ok(()) => return Ok(()),
                Err(Errno::EXIST) => return Err(CommitFail::Exists),
                Err(errno) if may_fall && noreplace_unsupported(errno) => {
                    strategy = Commit::LinkUnlink;
                }
                Err(errno) => return Err(CommitFail::Errno(errno)),
            },
            Commit::LinkUnlink => {
                match rustix::fs::linkat(parent, temp, parent, name, AtFlags::empty()) {
                    Ok(()) => {
                        // The data is committed. Unlink the temp name, once more if that fails; a name that
                        // stays is hidden by `is_temp_name` and leaves the target with two links, which a
                        // later write refuses (documented).
                        if rustix::fs::unlinkat(parent, temp, AtFlags::empty()).is_err() {
                            let _ = rustix::fs::unlinkat(parent, temp, AtFlags::empty());
                        }
                        return Ok(());
                    }
                    Err(Errno::EXIST) => return Err(CommitFail::Exists),
                    Err(errno) if may_fall && link_unsupported(errno) => {
                        strategy = Commit::StatRename;
                    }
                    Err(errno) => return Err(CommitFail::Errno(errno)),
                }
            }
            Commit::StatRename => {
                match rustix::fs::statat(parent, name, AtFlags::SYMLINK_NOFOLLOW) {
                    Ok(_) => return Err(CommitFail::Exists),
                    Err(Errno::NOENT) => {}
                    Err(errno) => return Err(CommitFail::Errno(errno)),
                }
                return rustix::fs::renameat(parent, temp, parent, name).map_err(CommitFail::Errno);
            }
        }
    }
}

/// Whether an `fsync` of the parent after a committed write is ignored: the volume cannot sync a directory.
pub(super) fn fsync_is_best_effort(errno: Errno) -> bool {
    [Errno::INVAL, Errno::NOTSUP, Errno::OPNOTSUPP, Errno::ROFS].contains(&errno)
}

/// Whether a failed `NOREPLACE` rename means "not supported here": the chain goes on to `linkat`. `ENOTSUP` is
/// what macOS says for a volume without `RENAME_EXCL` (FAT, exFAT, SMB, some FUSE).
pub(super) fn noreplace_unsupported(errno: Errno) -> bool {
    [
        Errno::INVAL,
        Errno::NOSYS,
        Errno::PERM,
        Errno::NOTSUP,
        Errno::OPNOTSUPP,
    ]
    .contains(&errno)
}

/// Whether a failed `linkat` means "this volume cannot link" (FAT, exFAT): the chain goes on to the rename.
pub(super) fn link_unsupported(errno: Errno) -> bool {
    [
        Errno::PERM,
        Errno::NOSYS,
        Errno::NOTSUP,
        Errno::OPNOTSUPP,
        Errno::MLINK,
    ]
    .contains(&errno)
}

/// What one write works on.
#[derive(Clone, Copy)]
struct Job<'a> {
    parent: &'a OwnedFd,
    name: &'a str,
    temp: &'a str,
    expect: &'a Expect,
    /// The existing target, still open.
    held: Option<&'a OwnedFd>,
}

/// Gives the temp file the group of the file it replaces, and returns the mode to set on it. A user who is not a
/// member of that group gets `EPERM`: the file then keeps the group that it was made with, and the group bits
/// are cleared, so the replacement never gives a group that it did not have more access than the old file gave
/// (S-L2). The mode is never widened.
fn keep_group(
    temp: &OwnedFd,
    gid: u32,
    mode: rustix::fs::RawMode,
) -> Result<rustix::fs::RawMode, Fail> {
    match chown_group(temp, gid) {
        Ok(()) => Ok(mode),
        Err(Errno::PERM) => Ok(mode & !0o070),
        Err(errno) => Err(errno.into()),
    }
}

/// `fchown(temp, None, Some(gid))`; a test can make it say `EPERM`.
fn chown_group(temp: &OwnedFd, gid: u32) -> Result<(), Errno> {
    #[cfg(test)]
    if FORCE_CHOWN_PERM.with(std::cell::Cell::get) {
        return Err(Errno::PERM);
    }
    rustix::fs::fchown(temp, None, Some(rustix::fs::Gid::from_raw(gid)))
}

/// Makes the group change of every write on this thread fail with `EPERM`, until it is dropped (S-L2).
#[cfg(test)]
pub(super) struct ForceChownPerm;

#[cfg(test)]
impl ForceChownPerm {
    pub(super) fn on() -> Self {
        FORCE_CHOWN_PERM.with(|flag| flag.set(true));
        ForceChownPerm
    }
}

#[cfg(test)]
impl Drop for ForceChownPerm {
    fn drop(&mut self) {
        FORCE_CHOWN_PERM.with(|flag| flag.set(false));
    }
}

/// Fills the temp file, re-checks `Expect`, and commits it. The caller removes the temp file on an error.
fn fill_and_commit(
    job: &Job<'_>,
    temp_fd: OwnedFd,
    contents: &[u8],
    old_perms: Option<(rustix::fs::RawMode, u32)>,
) -> Result<(), Fail> {
    let Job {
        parent,
        name,
        temp,
        expect,
        held,
    } = *job;
    if let Some((mode, gid)) = old_perms {
        // The group first, then the mode, so that the mode is the last word (a `chown` can clear bits), and both
        // before the data and the fsync, so that they are durable with it (B-H3, S-L2).
        let mode = keep_group(&temp_fd, gid, mode)?;
        rustix::fs::fchmod(&temp_fd, Mode::from_bits_truncate(mode))?;
    }
    let mut file = std::fs::File::from(temp_fd);
    file.write_all(contents).map_err(Fail::Io)?;
    file.sync_all().map_err(Fail::Io)?;
    #[cfg(test)]
    fire(Point::AfterSync, name);
    if let (Expect::Unchanged(want), Some(held)) = (expect, held) {
        recheck_unchanged(parent, name, held, want)?;
    }
    #[cfg(test)]
    fire(Point::BeforeCommit, name);
    if held.is_some() {
        return rustix::fs::renameat(parent, temp, parent, name).map_err(Fail::from);
    }
    commit_new(parent, temp, name).map_err(|failed| match failed {
        // No `Created` is ever reported for a file that was replaced (S-M1).
        CommitFail::Exists if matches!(expect, Expect::Absent) => {
            Fail::Kind(SandboxErrorKind::AlreadyExists)
        }
        CommitFail::Exists => Fail::Kind(SandboxErrorKind::Changed),
        CommitFail::Errno(errno) => Fail::from(errno),
    })
}

/// The write of `contents` as the file `name` of `parent` (D143 steps 3 to 8).
fn write_target(
    parent: &OwnedFd,
    name: &str,
    contents: &[u8],
    expect: &Expect,
) -> Result<(WriteOutcome, bool, bool), Fail> {
    let target = open_target(parent, name)?;
    check_expect(expect, target.as_ref().map(|(_, stat)| stat))?;
    // A file that its owner cannot write is not replaced: the rename would not care, but the owner asked for it
    // to be read-only (B-H1). It is `Io(PermissionDenied)`, as a write to it would be.
    if target
        .as_ref()
        .is_some_and(|(_, stat)| stat.st_mode & 0o200 == 0)
    {
        return Err(Errno::ACCESS.into());
    }
    let old = target.as_ref().map(|(_, stat)| {
        (
            stat.st_mode & 0o7777 & !0o6000,
            u64::try_from(stat.st_size).unwrap_or(0),
            stat.st_gid,
        )
    });
    let temp_mode = if old.is_some() { 0o600 } else { 0o666 };
    let (temp_fd, temp) = create_temp(parent, name, Mode::from_bits_truncate(temp_mode))?;
    let held = target.as_ref().map(|(fd, _)| fd);
    let job = Job {
        parent,
        name,
        temp: &temp,
        expect,
        held,
    };
    let done = fill_and_commit(
        &job,
        temp_fd,
        contents,
        old.map(|(mode, _, gid)| (mode, gid)),
    );
    if let Err(failed) = done {
        // Best effort (D143 step 8): a crash can still leave a temp file, which `is_temp_name` hides.
        let _ = rustix::fs::unlinkat(parent, temp.as_str(), AtFlags::empty());
        return Err(failed);
    }
    // The file is in place, so nothing from here on is an error (B-H2). A parent that cannot be synced because
    // the volume has no folder sync (some network and FUSE volumes, a read-only mount) leaves the write as
    // durable as the platform can confirm; any other error means "written, durability unknown": the report says
    // `durable: false` and the caller decides.
    let durable = match sync_dir(parent) {
        Ok(()) => true,
        Err(errno) => fsync_is_best_effort(errno),
    };
    let outcome = match old {
        None => WriteOutcome::Created,
        Some((_, old_size, _)) => WriteOutcome::Overwrote { old_size },
    };
    // the replaced file's execute bits are kept by the commit (`old` mode), and reported (D206)
    let executable = old.is_some_and(|(mode, _, _)| mode & 0o111 != 0);
    Ok((outcome, durable, executable))
}

/// `fsync` of a folder; a test can make it fail with a chosen errno (B-H2).
pub(super) fn sync_dir(dir: impl AsFd) -> Result<(), Errno> {
    #[cfg(test)]
    {
        DIR_SYNCS.with(|count| count.set(count.get() + 1));
        if let Some(errno) = FORCE_DIR_SYNC.with(std::cell::Cell::get) {
            return Err(errno);
        }
    }
    rustix::fs::fsync(dir)
}

/// Syncs the folder `dir`, which may be an `O_PATH` fd that `fsync` refuses: it is opened again for reading
/// first. A folder that the user may write and search but not read (mode `0o300`) cannot be opened for that:
/// there is nothing to sync through, which is not an error (it was not one before folders were synced); only
/// the `fsync` itself can fail.
fn reopen_and_sync(dir: BorrowedFd<'_>) -> Result<(), Errno> {
    let fresh = match rustix::fs::openat(dir, ".", OFlags::RDONLY | DIR, Mode::empty()) {
        Ok(fresh) => fresh,
        Err(Errno::ACCESS | Errno::PERM) => return Ok(()),
        Err(errno) => return Err(errno),
    };
    sync_dir(&fresh)
}

/// How many folder syncs this thread has asked for since the last call (B-M5 counts them).
#[cfg(test)]
pub(super) fn take_dir_syncs() -> usize {
    DIR_SYNCS.with(|count| count.replace(0))
}

/// Makes every folder sync on this thread fail with `errno`, until it is dropped (B-H2).
#[cfg(test)]
pub(super) struct ForceDirSync;

#[cfg(test)]
impl ForceDirSync {
    pub(super) fn on(errno: Errno) -> Self {
        FORCE_DIR_SYNC.with(|slot| slot.set(Some(errno)));
        ForceDirSync
    }
}

#[cfg(test)]
impl Drop for ForceDirSync {
    fn drop(&mut self) {
        FORCE_DIR_SYNC.with(|slot| slot.set(None));
    }
}

/// Writes `contents` to `rest` below `base` as an atomic create-or-replace. `grant_new_dirs` bounds the new
/// levels a `Target` grant allows. A failed `fsync` of the parent after the rename is not an error: the report
/// says `durable: false` (B-H2).
pub(super) fn write(
    base: &CanonicalDir,
    rest: &Rest,
    contents: &[u8],
    options: &WriteOptions,
    grant_new_dirs: Option<usize>,
) -> Result<WriteReport, SandboxError> {
    counter::bump("write");
    let input = rest.components().join("/");
    let fail = |f: Fail| f.error(rest.op(), &input);
    let pinned = pin(base).map_err(fail)?;
    let (parent, name, created_dirs) = open_write_parent(
        pinned.as_fd(),
        base,
        rest,
        options.create_dirs,
        grant_new_dirs,
        &options.expect,
    )
    .map_err(fail)?;
    let (outcome, durable, executable) =
        write_target(&parent, name, contents, &options.expect).map_err(fail)?;
    Ok(WriteReport {
        executable,
        outcome,
        size: u64::try_from(contents.len()).unwrap_or(u64::MAX),
        created_dirs,
        base: base.clone(),
        relative_display: display::escape_capped(&input),
        durable,
    })
}

/// Whether a child on device `child` is on another mounted file system than its dir on device `dir` (D145).
/// A pure predicate (H64).
pub(super) fn is_other_mount(dir: i128, child: i128) -> bool {
    dir != child
}

/// What a listed name is, from the mode of its `lstat`.
fn entry_kind(mode: rustix::fs::RawMode) -> EntryKind {
    match FileType::from_raw_mode(mode) {
        FileType::RegularFile => EntryKind::File,
        FileType::Directory => EntryKind::Dir,
        FileType::Symlink => EntryKind::Symlink,
        _ => EntryKind::Other,
    }
}

/// The names of `dir`, as bytes, up to `MAX_DIR_NAMES`; and whether there were more. `.` and `..` are left out.
fn read_names(dir: &SandboxDir) -> Result<(Vec<Vec<u8>>, bool), Fail> {
    // `read_from` reads through a new descriptor, so the held fd keeps its own offset.
    let reader = rustix::fs::Dir::read_from(dir.handle.fd())?;
    let mut names = Vec::new();
    let mut truncated = false;
    for item in reader {
        let item = item?;
        let bytes = item.file_name().to_bytes();
        if bytes == b"." || bytes == b".." {
            continue;
        }
        if names.len() >= MAX_DIR_NAMES {
            truncated = true;
            break;
        }
        names.push(bytes.to_vec());
    }
    Ok((names, truncated))
}

/// One positional read of `file` at `offset`: no cursor is read or moved (`pread`).
pub(super) fn read_at(file: &std::fs::File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    std::os::unix::fs::FileExt::read_at(file, buf, offset)
}

/// The `lstat` of one listed name; a test can make it fail for a chosen name (B-M6).
fn stat_name(dir: BorrowedFd<'_>, name: &[u8]) -> Result<rustix::fs::Stat, Errno> {
    #[cfg(test)]
    if let Some((victim, errno)) = FORCE_STAT_ERR.with(|slot| slot.borrow().clone())
        && victim == name
    {
        return Err(errno);
    }
    rustix::fs::statat(dir, name, AtFlags::SYMLINK_NOFOLLOW)
}

/// Makes the `lstat` of the listed name `name` fail with `errno` on this thread, until it is dropped (B-M6).
#[cfg(test)]
pub(super) struct ForceStatErr;

#[cfg(test)]
impl ForceStatErr {
    pub(super) fn on(name: &[u8], errno: Errno) -> Self {
        FORCE_STAT_ERR.with(|slot| *slot.borrow_mut() = Some((name.to_vec(), errno)));
        ForceStatErr
    }
}

#[cfg(test)]
impl Drop for ForceStatErr {
    fn drop(&mut self) {
        FORCE_STAT_ERR.with(|slot| *slot.borrow_mut() = None);
    }
}

/// The listing of `dir`: names sorted bytewise, the first `limit` kept, then lstat'ed (D162). The `lstat` cost
/// is bounded by `limit`, and a name that is gone by then is left out. The order is deterministic only when the
/// read cap (`MAX_DIR_NAMES`) did not cut the names: above it the kept names are an arbitrary subset (readdir
/// order). A failing `statat` other than `ENOENT` (for example `EACCES`) keeps the name, as `Other` with size 0
/// and marked unreadable (B-M6): only an error of the dir itself, when its names are read, fails the listing. When
/// the real path is unavailable the real-path deny is skipped (CR-4).
fn list(dir: &SandboxDir, limit: usize) -> Result<Listing, Fail> {
    let (mut names, mut truncated) = read_names(dir)?;
    names.sort_unstable();
    if names.len() > limit {
        names.truncate(limit);
        truncated = true;
    }
    #[cfg(test)]
    fire(Point::AfterNames, "");
    let mut entries = Vec::with_capacity(names.len());
    for bytes in names {
        // A name that is gone is left out. Any other error of this one name keeps the name, as `Other` with no
        // size, and marks it unreadable: it never fails the listing (B-M6). The error of the dir itself did
        // fail earlier, when its names were read.
        let stat = match stat_name(dir.handle.fd(), bytes.as_slice()) {
            Ok(stat) => Some(stat),
            Err(Errno::NOENT) => continue,
            Err(_) => None,
        };
        let lossy = String::from_utf8_lossy(&bytes).into_owned();
        let name = String::from_utf8(bytes).ok();
        let mut path: Vec<&str> = dir.full.iter().map(String::as_str).collect();
        path.push(&lossy);
        let kind = stat
            .as_ref()
            .map_or(EntryKind::Other, |stat| entry_kind(stat.st_mode));
        entries.push(DirEntry {
            display_name: display::escape_capped(&lossy),
            size: match &stat {
                Some(stat) if kind == EntryKind::File => u64::try_from(stat.st_size).unwrap_or(0),
                _ => 0,
            },
            // The rule a read would hit, on the full path (S-H1).
            denied: deny::evaluate(&path, Op::Read, &dir.handle.protected),
            other_mount: stat
                .as_ref()
                .is_some_and(|stat| is_other_mount(dir.handle.dev(), i128::from(stat.st_dev))),
            is_temp: name.as_deref().is_some_and(is_temp_name),
            unreadable: stat.is_none(),
            name,
            kind,
        });
    }
    Ok(Listing { entries, truncated })
}

/// The listing of `dir`: names sorted bytewise, the first `limit` kept, then lstat'ed (D162).
pub(super) fn entries(dir: &SandboxDir, limit: usize) -> Result<Listing, SandboxError> {
    counter::bump("entries");
    list(dir, limit).map_err(|fail| fail.error(Op::List, &dir.handle.below.join("/")))
}

/// Opens the child `name` of `dir` on the held fd: the file or the directory, with no link followed, on the
/// same device as `dir`, and then the checks of any open.
fn open_child_fd(
    dir: &SandboxDir,
    name: &str,
    how: How,
    rest: &Rest,
    input: &str,
) -> Result<Resolved, Fail> {
    let mut below = dir.handle.below.clone();
    below.push(name.to_owned());
    let fd = match how {
        How::Read => open_final_file(dir.handle.fd(), name)?,
        How::Dir => open_component(dir.handle.fd(), name, OFlags::empty())?,
        #[cfg(test)]
        How::WriteParent { .. } => return Err(Fail::Kind(SandboxErrorKind::Internal)),
    };
    // A child on another mounted file system is not opened (D145). The dir's own path may cross one.
    let stat = rustix::fs::fstat(&fd)?;
    if is_other_mount(dir.handle.dev(), i128::from(stat.st_dev)) {
        return Err(Fail::Kind(SandboxErrorKind::MountBoundary));
    }
    match how {
        How::Read => finish_file(fd, &dir.base, &below, rest, input),
        _ => finish_dir(fd, &dir.base, &below, rest, input),
    }
}

/// Opens the child `name` of `dir`, as a directory or a file according to `how` (`Dir` or `Read`). The name
/// passes `check_child`, and the deny runs on the dir's full components plus the name, before any open, in
/// `lexical::mint_child`, the only place a permit is made (N2). The permit that opening needs carries the op, so
/// a write through a dir must mint again with a write op.
pub(super) fn open_child(dir: &SandboxDir, name: &str, how: How) -> Result<Resolved, SandboxError> {
    let op = match how {
        How::Read => Op::Read,
        How::Dir => Op::Open,
        #[cfg(test)]
        How::WriteParent { .. } => Op::Open,
    };
    let rest = lexical::mint_child(&dir.full, name, op, Arc::clone(&dir.handle.protected))?;
    // Counted only once the name is allowed: a refused name never reaches the resolver (H39c).
    counter::bump("open_child");
    let input = dir
        .handle
        .below
        .iter()
        .map(String::as_str)
        .chain([name])
        .collect::<Vec<_>>()
        .join("/");
    open_child_fd(dir, name, how, &rest, &input).map_err(|fail| fail.error(op, &input))
}

/// The platform layer of a unix that is neither Linux, Android nor an Apple target: every open walks, there is
/// no real path, and no file system is refused. Not a supported target; it only keeps the crate compiling.
#[cfg(not(any(target_os = "linux", target_os = "android", target_vendor = "apple")))]
mod other {
    use std::io;
    use std::os::fd::{BorrowedFd, OwnedFd};
    use std::path::PathBuf;

    use rustix::fs::OFlags;
    use rustix::io::Errno;

    use super::Beneath;

    pub(super) const INTERMEDIATE: OFlags = OFlags::empty();

    pub(super) fn open_beneath(_dir: BorrowedFd<'_>, _rel: &str, _flags: OFlags) -> Beneath {
        Beneath::Walk
    }

    pub(super) fn is_special_fs(_fd: BorrowedFd<'_>) -> io::Result<bool> {
        Ok(false)
    }

    pub(super) fn rename_noreplace(
        _dir: BorrowedFd<'_>,
        _from: &str,
        _to: &str,
    ) -> Result<(), Errno> {
        Err(Errno::NOSYS)
    }

    pub(super) fn real_path(_fd: &OwnedFd) -> Option<PathBuf> {
        None
    }
}
