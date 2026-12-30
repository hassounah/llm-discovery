//! The canonical form of a directory (D153, D154, TRD section 3.9): `CanonicalDir`, its identity, the `probe`
//! layer and the test counters.
//!
//! **`CanonicalDir::new`** canonicalizes the path, requires UTF-8, opens the result (unix: `RDONLY | DIRECTORY |
//! NOFOLLOW | CLOEXEC`) and takes the identity from that fd with `fstat` (S-L4). On Windows the identity is the
//! creation time of the verbatim path, and `\\?\` stays in [`CanonicalDir::path`] but is stripped for display
//! and comparison.
//!
//! **`probe`** is the one place the policy side touches the file system. Every call records its path argument
//! under `cfg(test)`, so a test can assert that no probed path derives from a denied input (H39b). The names
//! avoid `canonicalize(` so that the source scan matches only direct calls.
//!
//! **`counter`** counts resolver entries under `cfg(test)`, so a test can assert that a denied input reached
//! none (H39c).

use std::fmt;
use std::hash::{Hash, Hasher};
use std::io;
#[cfg(not(unix))]
use std::os::windows::fs::MetadataExt;
use std::path::{Path, PathBuf};

#[cfg(unix)]
use rustix::fs::{Mode, OFlags};

use super::EntryKind;
use super::build_error::SandboxBuildError;
use super::display;
use super::error::{Op, SandboxError, SandboxErrorKind};
use super::fold;

/// The identity of a directory: `(dev, ino)` on unix, the creation time on Windows. Never serialised.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct DirId {
    #[cfg(unix)]
    dev: i128,
    #[cfg(unix)]
    ino: i128,
    #[cfg(not(unix))]
    created: u64,
    /// A hash of the verbatim path the identity was read at. `creation_time` alone is not an identity: two
    /// dirs made within the clock's tick (about 15 ms) share it, so the path tells them apart. A dir replaced
    /// at the same path still has a new creation time (S-L3 documents the residual case).
    #[cfg(not(unix))]
    path_hash: u64,
}

impl DirId {
    /// The identity of the open directory `fd`, from `fstat`.
    #[cfg(unix)]
    pub(super) fn from_fd(fd: impl std::os::fd::AsFd) -> io::Result<Self> {
        let stat = rustix::fs::fstat(fd)?;
        Ok(Self {
            dev: i128::from(stat.st_dev),
            ino: i128::from(stat.st_ino),
        })
    }
}

/// A canonical, UTF-8 directory with its identity, taken from an fd (D153, S-L4).
///
/// `Eq` and `Hash` compare the folded path only, never the identity: use
/// [`same_identity`](Self::same_identity) for that (B-M4).
#[derive(Debug, Clone)]
pub struct CanonicalDir {
    open: PathBuf,
    display: String,
    key: String,
    id: DirId,
    unusual: bool,
    elided: bool,
}

impl CanonicalDir {
    /// Canonicalizes `path`, opens the result without following links and takes its identity from the open
    /// fd (unix), or from its creation time (Windows).
    ///
    /// # Errors
    ///
    /// `NonUtf8` when the canonical path is not valid UTF-8, `NotADirectory` when it is not a directory, and
    /// `Io` when it cannot be canonicalized or opened.
    pub fn new(path: impl AsRef<Path>) -> Result<Self, SandboxBuildError> {
        let path = path.as_ref();
        Self::open(path).map_err(|error| SandboxBuildError::from_open(path, &error))
    }

    /// [`new`](Self::new) for the model path: the error is a [`SandboxError`], which never holds the path.
    pub(super) fn open(path: &Path) -> Result<Self, SandboxError> {
        let real =
            probe::real_path(path).map_err(|e| SandboxError::construction_io(Op::Open, e))?;
        let Some(text) = real.to_str() else {
            return Err(SandboxError::construction(SandboxErrorKind::NonUtf8));
        };
        let shown = strip_verbatim(text).to_owned();
        let id = probe::open_dir_identity(&real).map_err(|e| {
            if e.kind() == io::ErrorKind::NotADirectory {
                SandboxError::construction(SandboxErrorKind::NotADirectory)
            } else {
                SandboxError::construction_io(Op::Open, e)
            }
        })?;
        let key = if fold::allow_side() {
            fold::fold(&shown)
        } else {
            shown.clone()
        };
        Ok(Self {
            unusual: display::has_unusual(&shown),
            elided: display::is_elided(&shown),
            display: display::escape_capped(&shown),
            key,
            id,
            open: real,
        })
    }

    /// The form std can open (Windows keeps `\\?\`).
    pub fn path(&self) -> &Path {
        &self.open
    }

    /// The display form: `\\?\` stripped, control, format, line-separator and invisible characters escaped,
    /// capped at `MAX_DISPLAY_BYTES` (D153).
    pub fn display(&self) -> &str {
        &self.display
    }

    /// Whether `other` has the identity recorded for this dir: `(dev, ino)` on unix, the creation time on
    /// Windows.
    pub fn same_identity(&self, other: &CanonicalDir) -> bool {
        self.id == other.id
    }

    /// Whether the real name holds a character that [`display`](Self::display) had to escape. Such a dir is never
    /// `always_eligible`.
    pub fn has_unusual_chars(&self) -> bool {
        self.unusual
    }

    /// Whether [`display`](Self::display) had to cut the middle out of a long path. Such a dir is never
    /// `always_eligible`: what a person reads is not the whole path (UX-M2).
    pub(super) fn is_elided(&self) -> bool {
        self.elided
    }

    /// The identity, for the resolvers.
    pub(super) fn id(&self) -> DirId {
        self.id
    }

    /// The components of the path, without the verbatim prefix.
    pub(super) fn components(&self) -> Vec<&str> {
        split_components(self.open.to_str().unwrap_or(""))
    }
}

/// The lexical facts of an absolute path, with no I/O: its shown text (verbatim prefix stripped), whether the
/// name holds an unusual character and whether its display would be elided. `None` for a relative path, a
/// non-UTF-8 path, and a path with a `.` or `..` component: such a path names no canonical dir.
pub(super) fn lexical_facts(path: &Path) -> Option<(String, bool, bool)> {
    if !path.is_absolute() {
        return None;
    }
    let text = path.to_str()?;
    let shown = strip_verbatim(text);
    if split_components(text)
        .iter()
        .any(|c| *c == "." || *c == "..")
    {
        return None;
    }
    Some((
        shown.to_owned(),
        display::has_unusual(shown),
        display::is_elided(shown),
    ))
}

/// The components of an absolute path text, without the verbatim prefix and without empty parts. On unix only
/// `/` separates, because `\` is a legal name character there.
pub(super) fn split_components(path: &str) -> Vec<&str> {
    let shown = strip_verbatim(path);
    let separators: &[char] = if cfg!(windows) { &['/', '\\'] } else { &['/'] };
    shown.split(separators).filter(|c| !c.is_empty()).collect()
}

/// Whether `component` is a Windows drive: one ASCII letter and a colon.
pub(super) fn is_drive(component: &str) -> bool {
    let mut chars = component.chars();
    matches!(
        (chars.next(), chars.next(), chars.next()),
        (Some(letter), Some(':'), None) if letter.is_ascii_alphabetic()
    )
}

/// The path of a component list: `/a/b` on unix, `C:\a\b` on Windows (the first component is the drive). An
/// empty list is the root of the platform on unix, and `\` on Windows.
pub(super) fn join_components<S: AsRef<str>>(components: &[S]) -> PathBuf {
    let mut path = PathBuf::new();
    if cfg!(windows) {
        let mut parts = components.iter();
        match parts.next() {
            Some(drive) if is_drive(drive.as_ref()) => {
                path.push(format!("{}\\", drive.as_ref()));
                path.extend(parts.map(|c| c.as_ref()));
            }
            // A canonical form with no drive is a UNC share (`server`, `share`, ...), whose verbatim
            // form is `\\?\UNC\server\share\...`. It is never a path relative to the current dir (N1).
            Some(server) => {
                let mut text = format!(r"\\?\UNC\{}", server.as_ref());
                for part in parts {
                    text.push('\\');
                    text.push_str(part.as_ref());
                }
                path.push(text);
            }
            None => path.push("\\"),
        }
    } else {
        path.push("/");
        path.extend(components.iter().map(|c| c.as_ref()));
    }
    path
}

/// The text of a component list for display: `/a/b` on unix, `C:\a\b` on Windows.
pub(super) fn join_text<S: AsRef<str>>(components: &[S]) -> String {
    let separator = if cfg!(windows) { "\\" } else { "/" };
    let body = components
        .iter()
        .map(AsRef::as_ref)
        .collect::<Vec<_>>()
        .join(separator);
    if cfg!(windows) {
        body
    } else {
        format!("/{body}")
    }
}

/// Removes `\\?\` (and turns `\\?\UNC\` into `\\`) from a Windows verbatim path. Other paths are unchanged.
fn strip_verbatim(path: &str) -> &str {
    if cfg!(windows) {
        if let Some(rest) = path.strip_prefix(r"\\?\UNC\") {
            // `\\server\share`: the caller prints `\\` itself; here the tail is enough to compare.
            return rest;
        }
        if let Some(rest) = path.strip_prefix(r"\\?\") {
            return rest;
        }
    }
    path
}

impl PartialEq for CanonicalDir {
    fn eq(&self, other: &Self) -> bool {
        self.key == other.key
    }
}

impl Eq for CanonicalDir {}

impl Hash for CanonicalDir {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.key.hash(state);
    }
}

impl fmt::Display for CanonicalDir {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.display)
    }
}

/// The file-system calls of the policy side. Each one records its path argument under `cfg(test)`.
pub(super) mod probe {
    use super::*;

    /// Which probe was called, for the test log.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(in super::super) enum Call {
        LstatKind,
        LstatFacts,
        RealPath,
        OpenDirIdentity,
    }

    #[cfg(test)]
    thread_local! {
        static CALLS: std::cell::RefCell<Vec<(Call, PathBuf)>> = const { std::cell::RefCell::new(Vec::new()) };
    }

    /// Logs one call (tests only).
    fn record(call: Call, path: &Path) {
        #[cfg(test)]
        CALLS.with(|calls| calls.borrow_mut().push((call, path.to_path_buf())));
        #[cfg(not(test))]
        let _ = (call, path);
    }

    /// The probes this thread made since the last [`clear`], in order, with the path argument of each.
    #[cfg(test)]
    pub(in super::super) fn calls() -> Vec<(Call, PathBuf)> {
        CALLS.with(|calls| calls.borrow().clone())
    }

    /// Forgets the probes of this thread.
    #[cfg(test)]
    pub(in super::super) fn clear() {
        CALLS.with(|calls| calls.borrow_mut().clear());
    }

    /// `lstat` of `path`: what it is, without following a final link.
    pub(in super::super) fn lstat_kind(path: &Path) -> io::Result<EntryKind> {
        record(Call::LstatKind, path);
        let kind = std::fs::symlink_metadata(path)?.file_type();
        Ok(if kind.is_symlink() {
            EntryKind::Symlink
        } else if kind.is_dir() {
            EntryKind::Dir
        } else if kind.is_file() {
            EntryKind::File
        } else {
            EntryKind::Other
        })
    }

    /// What `lstat` says about a name, for `check_remove` and `check_move`.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(in super::super) struct Facts {
        /// What the name is.
        pub(in super::super) kind: EntryKind,
        /// The identity of the object: `(dev, ino)` on unix; on Windows `(0, hash of the real path)`, which two
        /// case variants of one name share on a case-insensitive volume (best effort, D406).
        pub(in super::super) id: (u64, u64),
        /// The number of names of the object; `None` where it is not read (Windows).
        pub(in super::super) nlink: Option<u64>,
    }

    /// `lstat` of `path` with identity and link count, without following a final link.
    pub(in super::super) fn lstat_facts(path: &Path) -> io::Result<Facts> {
        record(Call::LstatFacts, path);
        let meta = std::fs::symlink_metadata(path)?;
        let file_type = meta.file_type();
        let kind = if file_type.is_symlink() {
            EntryKind::Symlink
        } else if file_type.is_dir() {
            EntryKind::Dir
        } else if file_type.is_file() {
            EntryKind::File
        } else {
            EntryKind::Other
        };
        #[cfg(unix)]
        let (id, nlink) = {
            use std::os::unix::fs::MetadataExt;
            ((meta.dev(), meta.ino()), Some(meta.nlink()))
        };
        #[cfg(not(unix))]
        let (id, nlink) = {
            let mut hasher = std::hash::DefaultHasher::new();
            std::fs::canonicalize(path)
                .unwrap_or_else(|_| path.to_path_buf())
                .hash(&mut hasher);
            ((0, hasher.finish()), None)
        };
        Ok(Facts { kind, id, nlink })
    }

    /// The real path of `path`, following links.
    pub(in super::super) fn real_path(path: &Path) -> io::Result<PathBuf> {
        record(Call::RealPath, path);
        std::fs::canonicalize(path)
    }

    /// Opens the directory `path` without following links, and returns its identity. The error kind is
    /// `NotADirectory` when `path` is not a directory.
    pub(in super::super) fn open_dir_identity(path: &Path) -> io::Result<DirId> {
        record(Call::OpenDirIdentity, path);
        #[cfg(unix)]
        {
            let fd = rustix::fs::open(
                path,
                OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
                Mode::empty(),
            )?;
            DirId::from_fd(&fd)
        }
        #[cfg(not(unix))]
        {
            let meta = std::fs::metadata(path)?;
            if !meta.is_dir() {
                return Err(io::Error::from(io::ErrorKind::NotADirectory));
            }
            let mut hasher = std::hash::DefaultHasher::new();
            path.hash(&mut hasher);
            Ok(DirId {
                created: meta.creation_time(),
                path_hash: hasher.finish(),
            })
        }
    }
}

/// The resolver entry counter (H39c): a thread-local count of the times a resolver, the pinned-dir reopen, a
/// walk, the write entry or a `SandboxDir::open_*` was entered. A denied input must leave it at zero.
#[cfg(test)]
pub(super) mod counter {
    use std::cell::{Cell, RefCell};

    thread_local! {
        static COUNT: Cell<usize> = const { Cell::new(0) };
        static SITES: RefCell<Vec<&'static str>> = const { RefCell::new(Vec::new()) };
    }

    /// Records one entry at `site`.
    pub(in super::super) fn bump(site: &'static str) {
        COUNT.with(|count| count.set(count.get() + 1));
        SITES.with(|sites| sites.borrow_mut().push(site));
    }

    /// The entries of this thread since the last [`reset`].
    pub(in super::super) fn count() -> usize {
        COUNT.with(Cell::get)
    }

    /// The sites of those entries, in order.
    pub(in super::super) fn sites() -> Vec<&'static str> {
        SITES.with(|sites| sites.borrow().clone())
    }

    /// Sets the count to zero.
    pub(in super::super) fn reset() {
        COUNT.with(|count| count.set(0));
        SITES.with(|sites| sites.borrow_mut().clear());
    }
}

/// A no-op twin of the test counter, so a resolver can call [`bump`] unconditionally.
#[cfg(not(test))]
pub(super) mod counter {
    /// Does nothing outside tests.
    pub(in super::super) fn bump(_site: &'static str) {}
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    #[cfg(all(unix, not(target_vendor = "apple")))]
    use std::ffi::OsStr;
    #[cfg(all(unix, not(target_vendor = "apple")))]
    use std::os::unix::ffi::OsStrExt;
    #[cfg(unix)]
    use std::os::unix::fs::MetadataExt;

    use tempfile::TempDir;

    use super::super::build_error::SandboxBuildErrorKind;
    use super::*;

    fn tmp() -> (TempDir, PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        let real = std::fs::canonicalize(dir.path()).unwrap();
        (dir, real)
    }

    #[test]
    fn a_dir_is_canonical_with_its_display_and_identity() {
        let (_guard, real) = tmp();
        let dir = CanonicalDir::new(&real).unwrap();
        assert_eq!(dir.path(), real);
        // The display form has no `\\?\` prefix; `path()` keeps it.
        assert_eq!(dir.display(), strip_verbatim(real.to_str().unwrap()));
        assert_eq!(dir.to_string(), dir.display());
        assert!(!dir.has_unusual_chars());
        assert!(dir.same_identity(&dir.clone()));
    }

    #[cfg(unix)]
    #[test]
    fn the_identity_comes_from_the_opened_fd() {
        let (_guard, real) = tmp();
        let dir = CanonicalDir::new(&real).unwrap();
        let meta = std::fs::metadata(&real).unwrap();
        assert_eq!(dir.id().dev, i128::from(meta.dev()));
        assert_eq!(dir.id().ino, i128::from(meta.ino()));
        let fd = rustix::fs::open(
            &real,
            rustix::fs::OFlags::RDONLY
                | rustix::fs::OFlags::DIRECTORY
                | rustix::fs::OFlags::CLOEXEC,
            rustix::fs::Mode::empty(),
        )
        .unwrap();
        assert_eq!(DirId::from_fd(&fd).unwrap(), dir.id());
    }

    #[cfg(unix)]
    #[test]
    fn a_link_is_followed_to_its_canonical_target() {
        let (_guard, real) = tmp();
        std::fs::create_dir(real.join("target")).unwrap();
        std::os::unix::fs::symlink(real.join("target"), real.join("link")).unwrap();
        let via_link = CanonicalDir::new(real.join("link")).unwrap();
        let direct = CanonicalDir::new(real.join("target")).unwrap();
        assert_eq!(via_link, direct);
        assert!(via_link.same_identity(&direct));
        assert_eq!(via_link.path(), real.join("target"));
    }

    #[test]
    fn two_dirs_differ_in_identity_and_in_path() {
        let (_guard, real) = tmp();
        std::fs::create_dir(real.join("a")).unwrap();
        std::fs::create_dir(real.join("b")).unwrap();
        let a = CanonicalDir::new(real.join("a")).unwrap();
        let b = CanonicalDir::new(real.join("b")).unwrap();
        assert_ne!(a, b);
        assert!(!a.same_identity(&b));
    }

    #[test]
    fn eq_and_hash_use_the_path_not_the_identity() {
        let (_guard, real) = tmp();
        std::fs::create_dir(real.join("a")).unwrap();
        let first = CanonicalDir::new(real.join("a")).unwrap();
        let mut second = first.clone();
        // A different identity under the same path still compares equal (B-M4).
        #[cfg(unix)]
        {
            second.id.ino += 1;
        }
        #[cfg(not(unix))]
        {
            second.id.created += 1;
        }
        assert_eq!(first, second);
        assert!(!first.same_identity(&second));
        let set: HashSet<CanonicalDir> = [first, second].into_iter().collect();
        assert_eq!(set.len(), 1);
    }

    #[test]
    fn a_missing_dir_is_an_io_build_error_that_names_the_path() {
        let (_guard, real) = tmp();
        let missing = real.join("missing");
        let error = CanonicalDir::new(&missing).unwrap_err();
        assert_eq!(error.kind(), SandboxBuildErrorKind::Io);
        assert_eq!(error.io_kind(), Some(io::ErrorKind::NotFound));
        assert_eq!(error.path(), Some(missing.as_path()));
        assert!(
            std::error::Error::source(&error).is_some(),
            "the OS error stays as the source"
        );
        assert!(error.to_string().contains("missing"), "{error}");
        // The model path says nothing of the path.
        let inner = CanonicalDir::open(&missing).unwrap_err();
        assert_eq!(inner.kind(), SandboxErrorKind::Io);
        assert!(inner.input.is_none());
    }

    #[test]
    fn a_file_is_not_a_directory() {
        let (_guard, real) = tmp();
        std::fs::write(real.join("f"), b"x").unwrap();
        let error = CanonicalDir::new(real.join("f")).unwrap_err();
        assert_eq!(error.kind(), SandboxBuildErrorKind::NotADirectory);
        assert!(error.to_string().contains("not a directory"), "{error}");
    }

    // APFS refuses a non-UTF-8 name at create (`EILSEQ`), so there is no such dir to canonicalize there.
    #[cfg(all(unix, not(target_vendor = "apple")))]
    #[test]
    fn a_non_utf8_canonical_path_is_refused() {
        let (_guard, real) = tmp();
        let bad = real.join(OsStr::from_bytes(b"caf\xe9"));
        std::fs::create_dir(&bad).unwrap();
        let error = CanonicalDir::new(&bad).unwrap_err();
        assert_eq!(error.kind(), SandboxBuildErrorKind::NonUtf8);
        let inner = CanonicalDir::open(&bad).unwrap_err();
        assert_eq!(inner.kind(), SandboxErrorKind::NonUtf8);
        assert!(inner.input.is_none());
    }

    #[cfg(unix)]
    #[test]
    fn a_dir_with_a_hidden_character_is_unusual_and_shown_escaped() {
        let (_guard, real) = tmp();
        std::fs::create_dir(real.join("a\u{200b}b")).unwrap();
        let dir = CanonicalDir::new(real.join("a\u{200b}b")).unwrap();
        assert!(dir.has_unusual_chars());
        assert!(dir.display().ends_with("a\\u{200B}b"), "{dir}");
        assert!(!dir.display().contains('\u{200b}'));
        // The real path is kept for opening.
        assert!(dir.path().to_str().unwrap().contains('\u{200b}'));
    }

    #[cfg(unix)]
    #[test]
    fn a_backslash_in_a_name_is_unusual_on_unix() {
        let (_guard, real) = tmp();
        std::fs::create_dir(real.join("a\\b")).unwrap();
        let dir = CanonicalDir::new(real.join("a\\b")).unwrap();
        assert!(dir.has_unusual_chars());
        assert!(dir.display().ends_with("a\\\\b"), "{dir}");
    }

    #[test]
    fn a_long_name_is_capped_in_the_display_only() {
        let (_guard, real) = tmp();
        let long = real.join("d".repeat(200)).join("e".repeat(200));
        std::fs::create_dir_all(&long).unwrap();
        let dir = CanonicalDir::new(&long).unwrap();
        assert!(dir.display().len() <= super::super::MAX_DISPLAY_BYTES);
        assert_eq!(dir.path(), long);
    }

    #[test]
    fn the_components_of_a_dir_lead_to_its_root() {
        let (_guard, real) = tmp();
        let dir = CanonicalDir::new(&real).unwrap();
        let components = dir.components();
        assert_eq!(
            components.last().copied(),
            real.file_name().and_then(|n| n.to_str())
        );
    }

    #[test]
    fn the_probe_layer_records_the_path_of_each_call() {
        let (_guard, real) = tmp();
        probe::clear();
        let _ = probe::lstat_kind(&real.join("nothing"));
        let _ = probe::real_path(&real);
        let _ = probe::open_dir_identity(&real);
        let calls = probe::calls();
        assert_eq!(calls.len(), 3);
        assert_eq!(calls[0], (probe::Call::LstatKind, real.join("nothing")));
        assert_eq!(calls[1], (probe::Call::RealPath, real.clone()));
        assert_eq!(calls[2], (probe::Call::OpenDirIdentity, real));
        probe::clear();
        assert!(probe::calls().is_empty());
    }

    #[test]
    fn the_probe_kinds_match_what_is_on_disk() {
        let (_guard, real) = tmp();
        std::fs::write(real.join("f"), b"x").unwrap();
        std::fs::create_dir(real.join("d")).unwrap();
        assert_eq!(probe::lstat_kind(&real.join("f")).unwrap(), EntryKind::File);
        assert_eq!(probe::lstat_kind(&real.join("d")).unwrap(), EntryKind::Dir);
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(real.join("d"), real.join("l")).unwrap();
            assert_eq!(
                probe::lstat_kind(&real.join("l")).unwrap(),
                EntryKind::Symlink
            );
        }
        assert_eq!(
            probe::lstat_kind(&real.join("none")).unwrap_err().kind(),
            io::ErrorKind::NotFound
        );
    }

    #[test]
    fn the_resolver_counter_counts_and_resets() {
        counter::reset();
        assert_eq!(counter::count(), 0);
        counter::bump("resolve");
        counter::bump("walk");
        assert_eq!(counter::count(), 2);
        assert_eq!(counter::sites(), ["resolve", "walk"]);
        counter::reset();
        assert_eq!(counter::count(), 0);
        assert!(counter::sites().is_empty());
    }

    #[test]
    fn the_counter_is_per_thread() {
        counter::reset();
        counter::bump("here");
        std::thread::spawn(|| assert_eq!(counter::count(), 0))
            .join()
            .unwrap();
        assert_eq!(counter::count(), 1);
    }

    #[test]
    fn a_drive_is_one_letter_and_a_colon() {
        for drive in ["C:", "z:", "a:"] {
            assert!(is_drive(drive), "{drive}");
        }
        for other in ["", "C", "C:x", "CC:", "1:", ":", "server", "C:\\"] {
            assert!(!is_drive(other), "{other}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn join_components_builds_a_rooted_path_on_unix() {
        assert_eq!(join_components::<&str>(&[]), PathBuf::from("/"));
        assert_eq!(join_components(&["a", "b"]), PathBuf::from("/a/b"));
        assert_eq!(join_text(&["a", "b"]), "/a/b");
    }

    #[cfg(windows)]
    #[test]
    fn join_components_never_makes_a_path_relative_to_the_current_drive() {
        // N1: a drive is `C:\`, a UNC form is verbatim, and nothing is drive-relative or cwd-relative.
        assert_eq!(join_components(&["C:", "a"]), PathBuf::from(r"C:\a"));
        assert_eq!(join_components(&["C:"]), PathBuf::from(r"C:\"));
        assert_eq!(
            join_components(&["server", "share", "x"]),
            PathBuf::from(r"\\?\UNC\server\share\x")
        );
        assert!(join_components(&["server", "share"]).is_absolute());
    }
}
