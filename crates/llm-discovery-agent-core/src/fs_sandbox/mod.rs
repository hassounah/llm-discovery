#![doc = include_str!("../../docs/fs-sandbox.md")]
#![warn(missing_docs)]
#![allow(dead_code, unused_imports)] // B1 stubs: removed in step 9

use std::fmt;
use std::io::Read;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

mod canonical;
mod deny;
mod display;
mod error;
mod fold;
mod grant;
mod lexical;
mod message;
mod permit;
mod shape;
mod syntax;

#[cfg(target_vendor = "apple")]
mod apple;
#[cfg(any(target_os = "linux", target_os = "android"))]
mod linux;
#[cfg(not(unix))]
mod portable;
#[cfg(unix)]
mod unix;

#[cfg(test)]
mod tests;

#[cfg(not(unix))]
use portable as platform;
#[cfg(unix)]
use unix as platform;

pub use canonical::CanonicalDir;
pub use error::{DenyKind, SandboxError, SandboxErrorKind};
pub use grant::{Grant, GrantScope};

use canonical::{DirId, counter};
use error::Op;
use permit::Rest;

/// The longest path a model may give, in bytes.
pub const MAX_PATH_BYTES: usize = 4096;
/// The longest single component, in bytes.
pub const MAX_COMPONENT_BYTES: usize = 255;
/// The most components in a path.
pub const MAX_COMPONENTS: usize = 64;
/// The most new folders a single write may create.
pub const MAX_NEW_DIRS: usize = 8;
/// The most entries a [`Sandbox`] holds.
pub const MAX_ENTRIES: usize = 256;
/// Names [`SandboxDir::entries`] reads before sorting; past it the listing is truncated (D162).
pub const MAX_DIR_NAMES: usize = 100_000;
/// Display strings are capped at this many bytes, middle-elided (D153).
pub const MAX_DISPLAY_BYTES: usize = 256;

/// What a caller may do in a folder.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Access {
    /// Read files and list folders.
    Read,
    /// Read, write and create.
    ReadWrite,
}

impl Access {
    /// Whether an entry with this access allows a call that needs `need`.
    pub fn covers(self, need: Access) -> bool {
        match (self, need) {
            (Access::ReadWrite, _) | (Access::Read, Access::Read) => true,
            (Access::Read, Access::ReadWrite) => false,
        }
    }

    /// A stable name: `read` or `read_write`.
    pub fn as_str(self) -> &'static str {
        match self {
            Access::Read => "read",
            Access::ReadWrite => "read_write",
        }
    }
}

/// An allowed folder: a canonical directory and the access it gives. This is the only word for one in the API.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AllowedEntry {
    dir: CanonicalDir,
    access: Access,
}

impl AllowedEntry {
    /// An entry for `dir` with `access`.
    pub fn new(dir: CanonicalDir, access: Access) -> Self {
        Self { dir, access }
    }

    /// The folder.
    pub fn dir(&self) -> &CanonicalDir {
        &self.dir
    }

    /// What the entry allows.
    pub fn access(&self) -> Access {
        self.access
    }
}

/// One protected dir (D154): the lexical form, and the canonical form of its nearest existing ancestor plus
/// the missing tail. `complete` is false while the dir does not exist, so the canonical form is recomputed.
#[derive(Debug, Clone)]
struct Protected {
    lexical: String,
    canonical: String,
    complete: bool,
}

/// The shared, immutable state of a [`Sandbox`] and its clones.
#[derive(Debug, Clone)]
struct Inner {
    /// Tells a grant which sandbox minted it (PS-L4). Derived sandboxes (`with_entry`) keep it.
    id: u64,
    anchor: CanonicalDir,
    /// At most `MAX_ENTRIES`, longest first.
    entries: Vec<AllowedEntry>,
    grants: Vec<Grant>,
    protected: Vec<Protected>,
    home: Option<CanonicalDir>,
}

/// The next sandbox id.
fn next_sandbox_id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// Checks a model's path against allowed folders and a fixed deny set, then opens it on held file
/// descriptors. Cheap to clone.
#[derive(Debug, Clone)]
pub struct Sandbox {
    inner: Arc<Inner>,
}

/// Builds a [`Sandbox`].
#[derive(Debug)]
pub struct SandboxBuilder {
    anchor: CanonicalDir,
    entries: Vec<AllowedEntry>,
    protect: Vec<PathBuf>,
    no_protected: bool,
    home: Option<PathBuf>,
}

impl Sandbox {
    /// Starts a builder whose relative paths join `anchor`, the launch dir. The anchor need not be an entry.
    pub fn builder(anchor: CanonicalDir) -> SandboxBuilder {
        SandboxBuilder {
            anchor,
            entries: Vec::new(),
            protect: Vec::new(),
            no_protected: false,
            home: None,
        }
    }

    /// Shortcut: the anchor and the only entry are `dir`, `home` is defaulted, and there are no protected
    /// dirs. An app with its own config or session dirs must use the builder and `protect` them (D166).
    ///
    /// # Errors
    ///
    /// The errors of [`CanonicalDir::new`] and of [`SandboxBuilder::build`].
    pub fn for_dir(
        dir: impl AsRef<std::path::Path>,
        access: Access,
    ) -> Result<Sandbox, SandboxError> {
        let _ = (dir.as_ref(), access);
        Err(SandboxError::construction(SandboxErrorKind::Unimplemented)) // STUB(step 3)
    }

    /// The dir that relative paths join.
    pub fn anchor(&self) -> &CanonicalDir {
        &self.inner.anchor
    }

    /// The entries, longest dir first.
    pub fn entries(&self) -> &[AllowedEntry] {
        &self.inner.entries
    }

    /// Adds `entry`. A replacement for an entry with the same dir keeps the old identity, and fails with
    /// `RootChanged` if the identities differ (D170).
    ///
    /// # Errors
    ///
    /// `Denied` for a dir in or under a deny dir; `TooManyEntries` past [`MAX_ENTRIES`].
    pub fn with_entry(&self, entry: AllowedEntry) -> Result<Sandbox, SandboxError> {
        let _ = entry;
        Err(SandboxError::construction(SandboxErrorKind::Unimplemented)) // STUB(step 3)
    }

    /// A sandbox without the entry for `dir`.
    pub fn without_entry(&self, dir: &CanonicalDir) -> Sandbox {
        let _ = dir;
        self.clone() // STUB(step 3)
    }

    /// A sandbox that also honours `grant` (D152). Cheap: one `Arc` clone plus a small vec. A grant belongs to
    /// the sandbox, or its clones, that minted it (PS-L4).
    pub fn with_grant(&self, grant: &Grant) -> Sandbox {
        let mut inner = (*self.inner).clone();
        inner.grants.push(grant.clone());
        Sandbox {
            inner: Arc::new(inner),
        }
    }

    /// False for `/` and drive roots, home and its ancestors, any dir in or under a system, protected, secret
    /// or auto-run rule, and any dir with unusual characters.
    pub fn always_eligible(&self, dir: &CanonicalDir) -> bool {
        let _ = dir;
        false // STUB(step 3): fails closed
    }

    /// Policy side. **Blocking:** call it through `spawn_blocking`. Lexical steps 1 to 6 run first with no
    /// I/O; then an lstat walk below a matched entry, or a canonicalize of the prefix for an outside path.
    ///
    /// # Errors
    ///
    /// A [`SandboxError`] for a bad shape or syntax, a deny hit, or a link below an entry.
    pub fn check(&self, path: &str, need: Access) -> Result<Checked, SandboxError> {
        let _ = (path, need);
        Err(SandboxError::path(SandboxErrorKind::Unimplemented)) // STUB(step 3)
    }

    /// Tool side. Steps 1 to 6 lexical, then the fd steps. Needs `Read`.
    ///
    /// # Errors
    ///
    /// A [`SandboxError`] when the path is refused or cannot be opened.
    pub fn open_file(&self, path: &str) -> Result<SandboxFile, SandboxError> {
        let _ = path;
        Err(SandboxError::path(SandboxErrorKind::Unimplemented)) // STUB(step 8)
    }

    /// Tool side. A directory handle for listing (zero components below the entry are allowed). Needs `Read`.
    ///
    /// # Errors
    ///
    /// A [`SandboxError`] when the path is refused or cannot be opened.
    pub fn open_dir(&self, path: &str) -> Result<SandboxDir, SandboxError> {
        let _ = path;
        Err(SandboxError::path(SandboxErrorKind::Unimplemented)) // STUB(step 8)
    }

    /// Tool side. An atomic create-or-replace. Needs `ReadWrite`.
    ///
    /// # Errors
    ///
    /// A [`SandboxError`] when the path is refused, `Expect` fails, or the write fails.
    pub fn write_file(
        &self,
        path: &str,
        contents: &[u8],
        options: &WriteOptions,
    ) -> Result<WriteReport, SandboxError> {
        let _ = (path, contents, options);
        Err(SandboxError::path(SandboxErrorKind::Unimplemented)) // STUB(step 8)
    }
}

impl SandboxBuilder {
    /// Adds an entry.
    #[must_use]
    pub fn entry(mut self, entry: AllowedEntry) -> Self {
        self.entries.push(entry);
        self
    }

    /// An app dir that is hard-denied for every access. Must be absolute; need not exist. Canonicalized at
    /// `build` as nearest existing ancestor plus tail, and again on each operation while the dir is missing
    /// (D154).
    #[must_use]
    pub fn protect(mut self, dir: impl Into<PathBuf>) -> Self {
        self.protect.push(dir.into());
        self
    }

    /// Says on purpose that this app has no protected dirs. `build` fails unless `protect` or this was called.
    #[must_use]
    pub fn no_protected_dirs(mut self) -> Self {
        self.no_protected = true;
        self
    }

    /// Overrides the default home (`std::env::home_dir`, canonicalized; D155).
    #[must_use]
    pub fn home(mut self, dir: impl Into<PathBuf>) -> Self {
        self.home = Some(dir.into());
        self
    }

    /// Builds the sandbox.
    ///
    /// # Errors
    ///
    /// `ProtectionUnset` when neither `protect` nor `no_protected_dirs` was called; then the errors of
    /// [`Sandbox::with_entry`] for each entry.
    pub fn build(self) -> Result<Sandbox, SandboxError> {
        Err(SandboxError::construction(SandboxErrorKind::Unimplemented)) // STUB(step 3)
    }
}

/// Whether `name` is a temp-file name of `write_file` (`.<name>.<16 hex>.tmp`). Listings hide these.
pub fn is_temp_name(name: &str) -> bool {
    let Some(inner) = name
        .strip_prefix('.')
        .and_then(|rest| rest.strip_suffix(".tmp"))
    else {
        return false;
    };
    let Some((stem, hex)) = inner.rsplit_once('.') else {
        return false;
    };
    !stem.is_empty()
        && hex.len() == 16
        && hex
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// Where a checked path stands. **A wildcard arm on this enum must map to Ask or Deny, never to Allow**
/// (D161).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Standing {
    /// Inside an entry whose access covers the need.
    Allowed,
    /// Inside a `Read` entry (the longest match), and the need is `ReadWrite`.
    NeedsWrite,
    /// In no entry. `dir` and `display` are in canonical form.
    Outside,
}

/// The policy-side result. Informational: the tool checks again. Not `Serialize`, because it holds an
/// identity.
#[derive(Debug, Clone)]
pub struct Checked {
    standing: Standing,
    need: Access,
    entry: Option<AllowedEntry>,
    dir: CanonicalDir,
    display: String,
    created_dirs: usize,
    target_exists: bool,
    always_eligible: bool,
    suggestion: Option<String>,
    /// The folded anchored input, for a `Target` grant.
    lexical: Vec<String>,
    /// The components below `dir` that the target needs.
    canonical_rest: Vec<String>,
    /// The id of the sandbox that checked it.
    owner: u64,
}

impl Checked {
    /// Where the path stands.
    pub fn standing(&self) -> Standing {
        self.standing
    }

    /// The access the call needs.
    pub fn need(&self) -> Access {
        self.need
    }

    /// The entry the path is in, for `Allowed` and `NeedsWrite`.
    pub fn entry(&self) -> Option<&AllowedEntry> {
        self.entry.as_ref()
    }

    /// The covering dir: canonical, with identity (D153).
    pub fn dir(&self) -> &CanonicalDir {
        &self.dir
    }

    /// The target for a prompt, escaped and capped.
    pub fn display(&self) -> &str {
        &self.display
    }

    /// The levels `create_dirs` would make (0 when the parent exists).
    pub fn created_dirs(&self) -> usize {
        self.created_dirs
    }

    /// Whether the target existed at check time (racy; for "create" versus "overwrite").
    pub fn target_exists(&self) -> bool {
        self.target_exists
    }

    /// `Sandbox::always_eligible(dir)`, and also false when `created_dirs() > 0` (D152).
    pub fn always_eligible(&self) -> bool {
        self.always_eligible
    }

    /// For an outside path whose canonical target lies inside an entry: the entry-relative path the model may
    /// use instead. It is safe to name, because it is inside an entry (Q-1).
    pub fn suggestion(&self) -> Option<&str> {
        self.suggestion.as_deref()
    }

    /// "Once": scope `Target`, bound to this exact target and the `created_dirs()` new levels (OD-5).
    pub fn grant_once(&self) -> Grant {
        grant::once(self)
    }

    /// "Always" or "for this turn": scope `Dir` on `dir()`. `None` when not `always_eligible` (OD-5).
    pub fn grant_dir(&self) -> Option<Grant> {
        grant::dir(self)
    }
}

/// What a resolver is asked to open (PB-H2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum How {
    /// A regular file for reading.
    Read,
    /// A directory for listing.
    Dir,
    /// The parent dir of a write target. `MAX_NEW_DIRS` is checked inside the resolver, which picks
    /// `TooManyNewDirs` or `Changed`.
    WriteParent {
        create_dirs: bool,
        grant_new_dirs: Option<usize>,
    },
}

/// What a resolver returns.
#[derive(Debug)]
enum Resolved {
    File(SandboxFile),
    Dir(SandboxDir),
    Parent(platform::DirHandle),
}

/// A file opened on a held fd, for reading.
#[derive(Debug)]
pub struct SandboxFile {
    file: std::fs::File,
    stamp: FileStamp,
    size: u64,
    entry: CanonicalDir,
    /// Relative to `entry`, `/` separators, escaped.
    relative: String,
    /// The same, unescaped, for error text (which escapes it once).
    raw_relative: String,
}

impl SandboxFile {
    /// Wraps an open file. `raw_relative` is the unescaped relative path.
    fn new(
        file: std::fs::File,
        stamp: FileStamp,
        size: u64,
        entry: CanonicalDir,
        raw_relative: String,
    ) -> Self {
        Self {
            file,
            stamp,
            size,
            entry,
            relative: display::escape_capped(&raw_relative),
            raw_relative,
        }
    }

    /// The entry or grant dir the path resolved in.
    pub fn entry(&self) -> &CanonicalDir {
        &self.entry
    }

    /// Relative to [`entry`](Self::entry), `/` separators, escaped.
    pub fn relative(&self) -> &str {
        &self.relative
    }

    /// `st_size` at open; a hint only.
    pub fn size(&self) -> u64 {
        self.size
    }

    /// The stamp taken at open, for `Expect::Unchanged`.
    pub fn stamp(&self) -> FileStamp {
        self.stamp
    }

    /// Reads at most `cap.saturating_add(1)` bytes; `truncated` when the file holds more than `cap` (B-L2).
    ///
    /// # Errors
    ///
    /// `Io` when the read fails.
    pub fn read_capped(&mut self, cap: usize) -> Result<CappedRead, SandboxError> {
        let limit = u64::try_from(cap.saturating_add(1)).unwrap_or(u64::MAX);
        let mut bytes = Vec::new();
        (&mut self.file)
            .take(limit)
            .read_to_end(&mut bytes)
            .map_err(|e| SandboxError::io(Op::Read, &self.raw_relative, e))?;
        let truncated = bytes.len() > cap;
        bytes.truncate(cap);
        Ok(CappedRead { bytes, truncated })
    }
}

/// The result of [`SandboxFile::read_capped`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CappedRead {
    /// At most `cap` bytes.
    pub bytes: Vec<u8>,
    /// Whether the file held more than `cap` bytes.
    pub truncated: bool,
}

/// What a file looked like at open: unix `(dev, ino, size, mtime ns, ctime ns)`, Windows `(creation,
/// last-write, size)`. Opaque (B-H4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FileStamp {
    /// Five slots; a platform fills the ones it has and zeroes the rest.
    parts: [i128; 5],
}

impl FileStamp {
    /// A stamp from the platform's `parts`.
    fn from_parts(parts: [i128; 5]) -> Self {
        Self { parts }
    }
}

/// A directory opened on a held fd, for listing and for opening its children.
#[derive(Debug)]
pub struct SandboxDir {
    handle: platform::DirHandle,
    entry: CanonicalDir,
    /// Relative to `entry`, `/` separators, escaped.
    relative: String,
    /// The full folded components, entry first, for the deny check on a child.
    full: Vec<String>,
    depth: usize,
}

impl SandboxDir {
    /// The entry or grant dir the path resolved in.
    pub fn entry(&self) -> &CanonicalDir {
        &self.entry
    }

    /// Relative to [`entry`](Self::entry), `/` separators, escaped. Empty for the entry itself.
    pub fn relative(&self) -> &str {
        &self.relative
    }

    /// The number of components below the entry.
    pub fn depth(&self) -> usize {
        self.depth
    }

    /// Names sorted bytewise, the first `limit` kept, then lstat'ed (D162).
    ///
    /// # Errors
    ///
    /// `Io` when the directory cannot be read.
    pub fn entries(&self, limit: usize) -> Result<Listing, SandboxError> {
        let _ = limit;
        Err(SandboxError::path(SandboxErrorKind::Unimplemented)) // STUB(step 8)
    }

    /// Opens the child directory `name`.
    ///
    /// # Errors
    ///
    /// A [`SandboxError`] when `name` is refused or cannot be opened.
    pub fn open_dir(&self, name: &str) -> Result<SandboxDir, SandboxError> {
        let _ = name;
        Err(SandboxError::path(SandboxErrorKind::Unimplemented)) // STUB(step 8)
    }

    /// Opens the child file `name`.
    ///
    /// # Errors
    ///
    /// A [`SandboxError`] when `name` is refused or cannot be opened.
    pub fn open_file(&self, name: &str) -> Result<SandboxFile, SandboxError> {
        let _ = name;
        Err(SandboxError::path(SandboxErrorKind::Unimplemented)) // STUB(step 8)
    }
}

/// The names in a directory, sorted and bounded.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct Listing {
    /// At most `limit` entries, in bytewise name order.
    pub entries: Vec<DirEntry>,
    /// Whether names were left out, by `limit` or by [`MAX_DIR_NAMES`].
    pub truncated: bool,
}

/// One name in a listing.
#[derive(Debug, Clone)]
pub struct DirEntry {
    name: Option<String>,
    display_name: String,
    kind: EntryKind,
    size: u64,
    denied: Option<DenyKind>,
    other_mount: bool,
    is_temp: bool,
}

impl DirEntry {
    /// `None` for a non-UTF-8 name, which cannot be addressed.
    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    /// Lossy and escaped (D153).
    pub fn display_name(&self) -> &str {
        &self.display_name
    }

    /// What the name is, from lstat.
    pub fn kind(&self) -> EntryKind {
        self.kind
    }

    /// From lstat; 0 for non-files.
    pub fn size(&self) -> u64 {
        self.size
    }

    /// The deny rule a read would hit, evaluated on the full path (S-H1).
    pub fn denied(&self) -> Option<DenyKind> {
        self.denied
    }

    /// Whether the name is on another mounted file system.
    pub fn other_mount(&self) -> bool {
        self.other_mount
    }

    /// `is_temp_name(name)`.
    pub fn is_temp(&self) -> bool {
        self.is_temp
    }
}

/// What a listed name is, from lstat.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EntryKind {
    /// A regular file.
    File,
    /// A directory.
    Dir,
    /// A symbolic link. Never followed.
    Symlink,
    /// A pipe, socket, device or anything else.
    Other,
}

/// Options of [`Sandbox::write_file`].
#[non_exhaustive]
#[derive(Debug, Clone, Default)]
pub struct WriteOptions {
    create_dirs: bool,
    expect: Expect,
}

impl WriteOptions {
    /// The defaults: no new folders, `Expect::Any`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether missing folders on the way are created (at most [`MAX_NEW_DIRS`], and what a grant allows).
    #[must_use]
    pub fn with_create_dirs(mut self, on: bool) -> Self {
        self.create_dirs = on;
        self
    }

    /// What the target must look like for the write to go ahead.
    #[must_use]
    pub fn with_expect(mut self, expect: Expect) -> Self {
        self.expect = expect;
        self
    }
}

/// What the target of a write must look like.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Expect {
    /// Anything: create, or replace.
    #[default]
    Any,
    /// The target must not exist.
    Absent,
    /// The target must still have this stamp (from [`SandboxFile::stamp`]), else `Changed`.
    Unchanged(FileStamp),
}

/// What a write did.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WriteReport {
    /// Whether the file was created or replaced.
    pub outcome: WriteOutcome,
    /// The bytes written.
    pub size: u64,
    /// The folders that were created on the way.
    pub created_dirs: usize,
    /// The entry or grant dir the path resolved in.
    pub entry: CanonicalDir,
    /// Relative to `entry`, `/` separators, escaped.
    pub relative: String,
}

/// Whether a write created the file or replaced it.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WriteOutcome {
    /// The file did not exist.
    Created,
    /// The file existed and was replaced.
    #[non_exhaustive]
    Overwrote {
        /// The size of the file that was replaced.
        old_size: u64,
    },
}
