//! The app's config directory and `allowed-dirs.json`, the saved "Always" folders (0009, D286, D308, D337).
//!
//! The file is **not trusted**: it is read through an `O_NOFOLLOW` handle and checked (a regular file, owned
//! by the effective user, not writable by group or others, at most 64 KiB). Anything wrong turns the store
//! read-only for the run, and the file is never overwritten then.
//!
//! - **Where.** `<platform config dir>/llm-discovery/allowed-dirs.json`: `$XDG_CONFIG_HOME` (only if
//!   absolute) or `~/.config` (unix), `~/Library/Application Support` (macOS), `%APPDATA%` (Windows).
//! - **Format.** `{"version":1,"entries":[{"path":"/x","mode":"read_write","added":1,"source":"prompt"}]}`.
//!   Unknown fields, at the top level and in each entry, and entries this build does not understand, are
//!   kept verbatim on every rewrite.
//! - **Write.** One op per call, applied to the file as it is *now*, under an advisory lock file that is
//!   never removed. A 0600 tempfile is synced, then renamed over the file. The directory is created lazily,
//!   mode 0700, at the first write.
//! - **Eligibility is not checked here.** The hub applies `wide_grant_refusal`.

use std::ffi::OsString;
use std::fs::{self, File, OpenOptions, TryLockError};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
#[cfg(test)]
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{Map, Value, json};
use tempfile::Builder;

#[cfg(all(unix, test))]
use std::os::unix::fs::PermissionsExt;
#[cfg(unix)]
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt};

use crate::cache::Platform;
use crate::chat::StoreError;
use crate::chat::ask::GrantAction;

/// The directory name under the platform config directory.
const APP_DIR: &str = "llm-discovery";
/// The store's file name.
pub const FILE: &str = "allowed-dirs.json";
/// The lock file's name. It is never removed, on purpose (B-L8).
pub const LOCK_FILE: &str = "allowed-dirs.json.lock";
/// The only format version this build reads and writes.
const VERSION: u64 = 1;
/// The largest file read or written.
pub const MAX_BYTES: u64 = 64 * 1024;
/// How many entries are used.
pub const MAX_ENTRIES: usize = 64;
/// The longest path kept, in bytes.
pub const MAX_PATH_BYTES: usize = 4096;
/// How long a write waits for the lock before it gives up.
const LOCK_WAIT: Duration = Duration::from_secs(2);
/// How often a waiting write tries the lock again.
const LOCK_POLL: Duration = Duration::from_millis(10);

/// The config directory for `platform`, read through `var` (an environment lookup). Creates nothing.
/// `$XDG_CONFIG_HOME` counts only when absolute, so the directory never depends on the working folder.
#[must_use]
pub fn dir_for(platform: Platform, var: impl Fn(&str) -> Option<OsString>) -> Option<PathBuf> {
    let absolute = |name: &str| var(name).map(PathBuf::from).filter(|p| p.is_absolute());
    let base = match platform {
        Platform::Unix => {
            absolute("XDG_CONFIG_HOME").or_else(|| absolute("HOME").map(|h| h.join(".config")))
        }
        Platform::MacOs => absolute("HOME").map(|h| h.join("Library").join("Application Support")),
        Platform::Windows => absolute("APPDATA"),
    };
    base.map(|b| b.join(APP_DIR))
}

/// The user's config directory for this program, if the platform has one.
#[must_use]
pub fn default_dir() -> Option<PathBuf> {
    dir_for(Platform::current(), |name| std::env::var_os(name))
}

/// Whether the store can be written this run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StoreMode {
    /// Saved folders can change.
    Writable,
    /// They cannot, for this reason (a note for `/dirs`, never a path).
    ReadOnly(String),
}

/// One saved folder.
///
/// Two entries are equal when their path and mode are: `raw` is only the file's own row, kept so that a
/// `Restore` can put the row back as it was.
#[derive(Debug, Clone)]
pub struct StoredEntry {
    /// The absolute folder, as saved.
    pub path: PathBuf,
    /// What the saved grant allows.
    pub mode: GrantAction,
    /// The row as the file held it, with its index, when this entry came out of an op's `previous` (M1).
    pub(crate) raw: Option<(usize, Value)>,
}

impl PartialEq for StoredEntry {
    fn eq(&self, other: &Self) -> bool {
        self.path == other.path && self.mode == other.mode
    }
}

impl Eq for StoredEntry {}

/// What a saved row is on disk now, for `/dirs` and the hub (C07).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RowState {
    /// The folder exists and is already in canonical form: this is the live path.
    Active(PathBuf),
    /// The folder is gone, or is not a folder.
    Missing,
    /// The folder exists but its canonical form differs from the saved path (a link moved, a rename):
    /// the row stays inactive until it is added again.
    Changed,
}

/// `path` without a Windows verbatim prefix: `\\?\D:\x` is `D:\x` and `\\?\UNC\srv\share` is `\\srv\share`. Any
/// other path, and every path on another platform, is returned as it is.
fn without_verbatim(path: &Path) -> PathBuf {
    match path.to_str().filter(|_| cfg!(windows)) {
        Some(text) => PathBuf::from(verbatim_stripped(text)),
        None => path.to_path_buf(),
    }
}

/// The text rule of [`without_verbatim`], with no platform test so a row can run it anywhere.
fn verbatim_stripped(text: &str) -> String {
    match text.strip_prefix(r"\\?\UNC\") {
        Some(rest) => format!(r"\\{rest}"),
        None => text.strip_prefix(r"\\?\").unwrap_or(text).to_owned(),
    }
}

impl StoredEntry {
    /// Looks the saved folder up on disk. Blocking: call it only inside `spawn_blocking`.
    #[must_use]
    pub fn state(&self) -> RowState {
        match fs::canonicalize(&self.path) {
            Ok(canonical) if !canonical.is_dir() => RowState::Missing,
            // on Windows `canonicalize` gives `\\?\D:\x` and a row is saved as `D:\x`: one folder
            Ok(canonical) if without_verbatim(&canonical) == without_verbatim(&self.path) => {
                RowState::Active(without_verbatim(&canonical))
            }
            Ok(_) => RowState::Changed,
            Err(_) => RowState::Missing,
        }
    }
}

/// One change to the store, applied to the freshly read file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StoreOp {
    /// Add `path`, or widen its mode (the widest wins).
    Upsert {
        /// The folder.
        path: PathBuf,
        /// The mode to save.
        mode: GrantAction,
    },
    /// Remove `path`.
    Remove {
        /// The folder.
        path: PathBuf,
    },
    /// Set `path`'s mode, wider or narrower.
    SetMode {
        /// The folder.
        path: PathBuf,
        /// The mode to save.
        mode: GrantAction,
    },
    /// Put a row back as it was (PS-H4): `previous` of `None` removes it.
    Restore {
        /// The folder.
        path: PathBuf,
        /// The row before the op that is being undone.
        previous: Option<StoredEntry>,
    },
}

/// What one `apply` did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Applied {
    /// Whether the file was written. `false` when the caller's `abandoned` flag was set first.
    pub persisted: bool,
    /// Whether this call changed the file on disk. `false` for an op that changed nothing (it is still
    /// `persisted`) and for an abandoned one. A compensating undo must run only for an op that wrote: undoing
    /// one that wrote nothing could erase another process's change (security L2).
    pub wrote: bool,
    /// The row for that path before the op, for a compensating `Restore`.
    pub previous: Option<StoredEntry>,
}

/// Test hooks (C05, C10, L03g, T20b-ii). Empty outside tests.
#[derive(Clone, Default)]
pub struct Hooks {
    /// Runs after the tempfile is synced and before it is renamed into place.
    #[cfg(test)]
    pub before_persist: Option<std::sync::Arc<dyn Fn() + Send + Sync>>,
    /// Runs once the lock is held, before the file is read.
    #[cfg(test)]
    pub in_lock: Option<std::sync::Arc<dyn Fn() + Send + Sync>>,
    /// Stands in for the effective user id in the owner checks.
    #[cfg(test)]
    pub euid: Option<u32>,
    /// How many times the tempfile was synced.
    #[cfg(test)]
    pub synced: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

/// The saved folders, and what the file allows this run.
pub struct AllowStore {
    dir: PathBuf,
    entries: Vec<StoredEntry>,
    mode: StoreMode,
    #[cfg(test)]
    hooks: Hooks,
    /// An apply that is set to fail: how many applies are left before it, and with what.
    #[cfg(test)]
    fail: Mutex<Option<(usize, StoreError)>>,
}

// The paths of the rows stay out of any log (D353): only counts are shown.
impl std::fmt::Debug for AllowStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AllowStore")
            .field("entries", &self.entries.len())
            .field("writable", &(self.mode == StoreMode::Writable))
            .finish_non_exhaustive()
    }
}

/// Why a document could not be used.
enum DocError {
    /// Too big, not JSON, or no usable `version`.
    Corrupt,
    /// A `version` newer than this build knows.
    Newer,
}

/// The file as JSON: everything is kept, so a rewrite loses nothing.
struct Doc {
    entries: Vec<Value>,
    extra: Map<String, Value>,
}

impl Doc {
    fn empty() -> Self {
        Self {
            entries: Vec::new(),
            extra: Map::new(),
        }
    }

    fn parse(bytes: &[u8]) -> Result<Self, DocError> {
        if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > MAX_BYTES {
            return Err(DocError::Corrupt);
        }
        let Ok(Value::Object(mut top)) = serde_json::from_slice::<Value>(bytes) else {
            return Err(DocError::Corrupt);
        };
        match top.remove("version").and_then(|v| v.as_u64()) {
            Some(VERSION) => {}
            Some(v) if v > VERSION => return Err(DocError::Newer),
            _ => return Err(DocError::Corrupt),
        }
        let entries = match top.remove("entries") {
            None => Vec::new(),
            Some(Value::Array(items)) => items,
            Some(_) => return Err(DocError::Corrupt),
        };
        Ok(Self {
            entries,
            extra: top,
        })
    }

    fn to_bytes(&self) -> Result<Vec<u8>, StoreError> {
        let mut top = self.extra.clone();
        top.insert("version".to_owned(), json!(VERSION));
        top.insert("entries".to_owned(), Value::Array(self.entries.clone()));
        let bytes = serde_json::to_vec(&Value::Object(top)).map_err(|_| StoreError::Io)?;
        if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > MAX_BYTES {
            return Err(StoreError::Io);
        }
        Ok(bytes)
    }

    /// The rows this build understands, at most [`MAX_ENTRIES`], one per path with the widest mode.
    fn valid(&self) -> Vec<StoredEntry> {
        let mut out: Vec<StoredEntry> = Vec::new();
        for entry in self.entries.iter().filter_map(parse_entry) {
            if let Some(seen) = out.iter_mut().find(|e| e.path == entry.path) {
                seen.mode = widest(seen.mode, entry.mode);
            } else if out.len() < MAX_ENTRIES {
                out.push(entry);
            }
        }
        out
    }

    /// The indices of the understood rows for `path`.
    fn rows_for(&self, path: &Path) -> Vec<usize> {
        self.entries
            .iter()
            .enumerate()
            .filter(|(_, v)| parse_entry(v).is_some_and(|e| e.path == path))
            .map(|(i, _)| i)
            .collect()
    }

    fn set_mode_at(&mut self, at: usize, mode: GrantAction) {
        if let Some(Value::Object(row)) = self.entries.get_mut(at) {
            row.insert("mode".to_owned(), json!(mode_str(mode)));
        }
    }
}

fn mode_str(mode: GrantAction) -> &'static str {
    match mode {
        GrantAction::Read => "read",
        GrantAction::Write => "read_write",
    }
}

fn widest(a: GrantAction, b: GrantAction) -> GrantAction {
    if a == GrantAction::Write || b == GrantAction::Write {
        GrantAction::Write
    } else {
        GrantAction::Read
    }
}

/// A row this build understands: an absolute path of at most 4096 bytes and a known mode.
fn parse_entry(value: &Value) -> Option<StoredEntry> {
    let row = value.as_object()?;
    let path = PathBuf::from(row.get("path")?.as_str()?);
    if path_refused(&path).is_some() {
        return None;
    }
    let mode = match row.get("mode")?.as_str()? {
        "read" => GrantAction::Read,
        "read_write" => GrantAction::Write,
        _ => return None,
    };
    Some(StoredEntry {
        path,
        mode,
        raw: None,
    })
}

/// `Some` when `path` could not be read back from the file: not absolute, or over [`MAX_PATH_BYTES`] (L3).
fn path_refused(path: &Path) -> Option<StoreError> {
    (!path.is_absolute() || path.as_os_str().len() > MAX_PATH_BYTES).then_some(StoreError::Io)
}

fn new_row(path: &Path, mode: GrantAction, source: &str) -> Result<Value, StoreError> {
    let text = path.to_str().ok_or(StoreError::Io)?;
    let added = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    Ok(json!({"path": text, "mode": mode_str(mode), "added": added, "source": source}))
}

#[cfg(unix)]
fn real_euid() -> u32 {
    rustix::process::geteuid().as_raw()
}

#[cfg(not(unix))]
fn real_euid() -> u32 {
    0
}

/// Whether `uid` and `mode` are fine for a file or directory of ours: owned by `euid` and not writable by
/// group or others. Always true where there are no such bits (Windows).
#[cfg(unix)]
#[must_use]
fn owner_and_mode_ok(uid: u32, mode: u32, euid: u32) -> bool {
    uid == euid && mode & 0o022 == 0
}

#[cfg(unix)]
fn meta_ok(meta: &fs::Metadata, euid: u32) -> bool {
    owner_and_mode_ok(meta.uid(), meta.mode(), euid)
}

#[cfg(not(unix))]
fn meta_ok(_meta: &fs::Metadata, _euid: u32) -> bool {
    true
}

/// The directory's state: `Ok(true)` when it is there and safe, `Ok(false)` when it is absent.
fn check_dir(dir: &Path, euid: u32) -> Result<bool, StoreError> {
    match fs::symlink_metadata(dir) {
        Ok(meta) if meta.file_type().is_dir() && meta_ok(&meta, euid) => Ok(true),
        Ok(_) => Err(StoreError::Unsafe),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(_) => Err(StoreError::Io),
    }
}

/// The `open` flags as the `i32` that `custom_flags` takes. A value that does not fit is an error: flags that
/// were dropped could mean a symlink is followed (L5).
#[cfg(unix)]
fn open_flags(bits: u32) -> std::io::Result<i32> {
    i32::try_from(bits).map_err(|_| std::io::Error::other("open flags do not fit"))
}

/// Opens `path` without following a symlink and without waiting on a pipe: a FIFO at the store's path would
/// otherwise block the open before any check runs (L4). The handle is checked as a regular file afterwards.
fn open_nofollow(path: &Path, write: bool, create: bool) -> std::io::Result<File> {
    let mut options = OpenOptions::new();
    options.read(true).write(write).create(create);
    #[cfg(unix)]
    {
        options.mode(0o600);
        options.custom_flags(open_flags(
            (rustix::fs::OFlags::NOFOLLOW | rustix::fs::OFlags::NONBLOCK).bits(),
        )?);
    }
    #[cfg(not(unix))]
    if fs::symlink_metadata(path).is_ok_and(|m| !m.file_type().is_file()) {
        return Err(std::io::Error::other("not a regular file"));
    }
    options.open(path)
}

/// A refused open: a symlink fails with ELOOP under `O_NOFOLLOW`, which is "unsafe", not an I/O fault.
fn open_error(e: &std::io::Error) -> StoreError {
    #[cfg(unix)]
    if rustix::io::Errno::from_io_error(e) == Some(rustix::io::Errno::LOOP) {
        return StoreError::Unsafe;
    }
    let _ = e;
    StoreError::Io
}

/// Reads the store file through a checked handle. `Ok(None)` is "there is no file".
fn read_checked(path: &Path, euid: u32) -> Result<Option<Vec<u8>>, StoreError> {
    let mut file = match open_nofollow(path, false, false) {
        Ok(file) => file,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(open_error(&e)),
    };
    let meta = file.metadata().map_err(|_| StoreError::Io)?;
    if !meta.is_file() || !meta_ok(&meta, euid) {
        return Err(StoreError::Unsafe);
    }
    let mut bytes = Vec::new();
    Read::take(&mut file, MAX_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| StoreError::Io)?;
    Ok(Some(bytes))
}

/// The directory for a write: made at the first write and checked every time. Only the leaf is ours, so only
/// the leaf is made 0700, and it is made so at creation: no chmod runs afterwards, because one would follow a
/// symlink swapped in after the check (L6). Missing parents get the default mode.
fn ensure_dir(dir: &Path, euid: u32) -> Result<(), StoreError> {
    if check_dir(dir, euid)? {
        return Ok(());
    }
    #[cfg(unix)]
    {
        if let Some(parent) = dir.parent() {
            fs::create_dir_all(parent).map_err(|_| StoreError::Io)?;
        }
        match fs::DirBuilder::new().mode(0o700).create(dir) {
            Ok(()) => {}
            // another copy made it first: the check below decides whether it is safe
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(_) => return Err(StoreError::Io),
        }
        check_dir(dir, euid)?;
    }
    #[cfg(not(unix))]
    {
        // The profile's ACLs protect the directory on Windows.
        fs::create_dir_all(dir).map_err(|_| StoreError::Io)?;
        check_dir(dir, euid)?;
    }
    Ok(())
}

impl AllowStore {
    /// Reads the store in `dir`, failing closed. Never fails: anything wrong gives an empty, read-only
    /// store with the reason.
    #[must_use]
    pub fn load(dir: &Path) -> Self {
        Self::load_with(dir, real_euid(), Hooks::default())
    }

    fn load_with(dir: &Path, euid: u32, _hooks: Hooks) -> Self {
        #[cfg(test)]
        let euid = _hooks.euid.unwrap_or(euid);
        let (entries, mode) = match Self::read_all(dir, euid) {
            Ok(entries) => (entries, StoreMode::Writable),
            Err(why) => (Vec::new(), StoreMode::ReadOnly(why)),
        };
        Self {
            dir: dir.to_path_buf(),
            entries,
            mode,
            #[cfg(test)]
            hooks: _hooks,
            #[cfg(test)]
            fail: Mutex::new(None),
        }
    }

    /// Makes the `n`th `apply` from now (1 is the next one) fail with `why`, before it touches anything. For
    /// the hub's rows, which need one failing op among several (ID17).
    #[cfg(test)]
    pub(crate) fn fail_nth_apply(&self, n: usize, why: StoreError) {
        *self
            .fail
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some((n, why));
    }

    /// Takes one step of the planned failure; `Some` when this apply is the one to fail.
    #[cfg(test)]
    fn planned_failure(&self) -> Option<StoreError> {
        let mut plan = self
            .fail
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match plan.take() {
            Some((n, why)) if n <= 1 => Some(why),
            Some((n, why)) => {
                *plan = Some((n - 1, why));
                None
            }
            None => None,
        }
    }

    fn read_all(dir: &Path, euid: u32) -> Result<Vec<StoredEntry>, String> {
        let reason = |e: StoreError| e.reason().to_owned();
        if !check_dir(dir, euid).map_err(reason)? {
            return Ok(Vec::new());
        }
        let Some(bytes) = read_checked(&dir.join(FILE), euid).map_err(reason)? else {
            return Ok(Vec::new());
        };
        // A zero-length file that passed the checks is an interrupted write: it counts as absent (B-M7).
        if bytes.is_empty() {
            return Ok(Vec::new());
        }
        match Doc::parse(&bytes) {
            Ok(doc) => Ok(doc.valid()),
            Err(DocError::Newer) => Err("from a newer version of this app".to_owned()),
            Err(DocError::Corrupt) => Err(reason(StoreError::Corrupt)),
        }
    }

    /// Applies one op to the freshly read file, under the file lock. Blocking: call it only inside
    /// `spawn_blocking`. When `abandoned` is set before the write, nothing is written and `persisted`
    /// is `false`.
    ///
    /// # Errors
    ///
    /// A [`StoreError`] when the store is read-only, locked, unsafe or cannot be written.
    pub fn apply(&self, op: StoreOp, abandoned: &AtomicBool) -> Result<Applied, StoreError> {
        #[cfg(test)]
        if let Some(why) = self.planned_failure() {
            return Err(why);
        }
        if matches!(self.mode, StoreMode::ReadOnly(_)) {
            return Err(StoreError::ReadOnly);
        }
        let euid = self.euid();
        ensure_dir(&self.dir, euid)?;
        let _lock = self.lock(euid)?;
        #[cfg(test)]
        if let Some(hook) = &self.hooks.in_lock {
            hook();
        }
        let path = self.dir.join(FILE);
        let mut doc = match read_checked(&path, euid)? {
            None => Doc::empty(),
            Some(bytes) if bytes.is_empty() => Doc::empty(),
            // a file that became a newer version since the load is read-only, like one that was newer at load
            Some(bytes) => Doc::parse(&bytes).map_err(|why| match why {
                DocError::Newer => StoreError::ReadOnly,
                DocError::Corrupt => StoreError::Corrupt,
            })?,
        };
        let rows_before = doc.entries.clone();
        let previous = change(&mut doc, op)?;
        // An op that changes nothing writes nothing (N8). The row is as the caller wants it, so this is
        // `persisted`: a caller treats `persisted: false` as "abandoned".
        if doc.entries == rows_before {
            return Ok(Applied {
                persisted: true,
                wrote: false,
                previous,
            });
        }
        let bytes = doc.to_bytes()?;
        // A tempfile is created 0600 and removed when dropped, so a failure leaves nothing behind.
        let mut temp = Builder::new()
            .prefix(".allowed-dirs.")
            .suffix(".tmp")
            .tempfile_in(&self.dir)
            .map_err(|_| StoreError::Io)?;
        temp.write_all(&bytes).map_err(|_| StoreError::Io)?;
        temp.flush().map_err(|_| StoreError::Io)?;
        temp.as_file().sync_all().map_err(|_| StoreError::Io)?;
        #[cfg(test)]
        {
            self.hooks
                .synced
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if let Some(hook) = &self.hooks.before_persist {
                hook();
            }
        }
        if abandoned.load(Ordering::SeqCst) {
            return Ok(Applied {
                persisted: false,
                wrote: false,
                previous,
            });
        }
        temp.persist(&path).map_err(|_| StoreError::Io)?;
        // Best effort: the rename is already done.
        #[cfg(unix)]
        if let Ok(dir) = File::open(&self.dir) {
            let _ = dir.sync_all();
        }
        Ok(Applied {
            persisted: true,
            wrote: true,
            previous,
        })
    }

    /// Takes the lock file, which is opened without following a symlink and checked like the store file.
    fn lock(&self, euid: u32) -> Result<File, StoreError> {
        let file =
            open_nofollow(&self.dir.join(LOCK_FILE), true, true).map_err(|e| open_error(&e))?;
        let meta = file.metadata().map_err(|_| StoreError::Io)?;
        if !meta.is_file() || !meta_ok(&meta, euid) {
            return Err(StoreError::Unsafe);
        }
        let deadline = Instant::now() + LOCK_WAIT;
        loop {
            match file.try_lock() {
                Ok(()) => return Ok(file),
                Err(TryLockError::WouldBlock) => {
                    if Instant::now() >= deadline {
                        return Err(StoreError::Locked);
                    }
                    thread::sleep(LOCK_POLL);
                }
                Err(TryLockError::Error(_)) => return Err(StoreError::Io),
            }
        }
    }

    fn euid(&self) -> u32 {
        #[cfg(test)]
        if let Some(euid) = self.hooks.euid {
            return euid;
        }
        real_euid()
    }

    /// The saved rows that were valid at load.
    #[must_use]
    pub fn entries(&self) -> &[StoredEntry] {
        &self.entries
    }

    /// Whether the store can be changed this run.
    #[must_use]
    pub fn mode(&self) -> &StoreMode {
        &self.mode
    }
}

/// Applies `op` to `doc`. Returns the row for the op's path as it was before.
fn change(doc: &mut Doc, op: StoreOp) -> Result<Option<StoredEntry>, StoreError> {
    match op {
        StoreOp::Upsert { path, mode } => {
            if let Some(why) = path_refused(&path) {
                return Err(why);
            }
            let previous = previous_of(doc, &path);
            let rows = doc.rows_for(&path);
            if rows.is_empty() {
                if doc.valid().len() >= MAX_ENTRIES {
                    return Err(StoreError::Io);
                }
                doc.entries.push(new_row(&path, mode, "prompt")?);
            } else {
                for at in rows {
                    let now = previous.as_ref().map_or(mode, |p| widest(p.mode, mode));
                    doc.set_mode_at(at, now);
                }
            }
            Ok(previous)
        }
        StoreOp::Remove { path } => {
            let previous = previous_of(doc, &path);
            let gone = doc.rows_for(&path);
            let mut at = 0;
            doc.entries.retain(|_| {
                let keep = !gone.contains(&at);
                at += 1;
                keep
            });
            Ok(previous)
        }
        StoreOp::SetMode { path, mode } => {
            let previous = previous_of(doc, &path);
            for at in doc.rows_for(&path) {
                doc.set_mode_at(at, mode);
            }
            Ok(previous)
        }
        StoreOp::Restore { path, previous } => {
            if let Some(why) = previous.as_ref().and_then(|row| path_refused(&row.path)) {
                return Err(why);
            }
            let before = previous_of(doc, &path);
            let gone = doc.rows_for(&path);
            let mut at = 0;
            doc.entries.retain(|_| {
                let keep = !gone.contains(&at);
                at += 1;
                keep
            });
            if let Some(row) = previous {
                match row.raw {
                    // the row as the file had it, at its place, with the mode the caller wants now (M1)
                    Some((index, mut value)) => {
                        if let Value::Object(fields) = &mut value {
                            fields.insert("mode".to_owned(), json!(mode_str(row.mode)));
                        }
                        let index = index.min(doc.entries.len());
                        doc.entries.insert(index, value);
                    }
                    None => doc.entries.push(new_row(&row.path, row.mode, "restore")?),
                }
            }
            Ok(before)
        }
    }
}

/// The row for `path` as the file holds it now, read from every row (not only the first 64), so an op on a row
/// past the cap still has a `previous` to restore (M2). Duplicate rows give the widest mode, as the reader sees
/// them; the first one is kept whole.
fn previous_of(doc: &Doc, path: &Path) -> Option<StoredEntry> {
    let mut found: Option<StoredEntry> = None;
    for (index, value) in doc.entries.iter().enumerate() {
        let Some(entry) = parse_entry(value).filter(|e| e.path == path) else {
            continue;
        };
        match &mut found {
            Some(first) => first.mode = widest(first.mode, entry.mode),
            None => {
                found = Some(StoredEntry {
                    raw: Some((index, value.clone())),
                    ..entry
                });
            }
        }
    }
    found
}

#[cfg(test)]
mod rows {
    #[cfg(unix)]
    use std::os::unix::fs::symlink;
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;
    #[cfg(target_os = "linux")]
    use std::sync::mpsc;

    use super::*;

    /// A temp folder the way the app wants its own: the temp default follows the umask (0775 here), so
    /// the mode is set to 0700.
    fn store_dir() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        #[cfg(unix)]
        fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o700)).unwrap();
        dir
    }

    fn file_of(dir: &Path) -> PathBuf {
        dir.join(FILE)
    }

    fn write_file(dir: &Path, text: &str) {
        let path = file_of(dir);
        fs::write(&path, text).unwrap();
        #[cfg(unix)]
        fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
    }

    /// A fixture path. The rows write paths Unix-style (`/a`); on Windows such a path is not absolute and the
    /// store rightly refuses it, so it gets a drive there. A relative path stays as it is.
    fn p(path: &str) -> String {
        if cfg!(windows) && path.starts_with('/') {
            format!("C:{path}")
        } else {
            path.to_owned()
        }
    }

    fn x(path: &str) -> PathBuf {
        PathBuf::from(p(path))
    }

    /// A store file with one row, with its path made absolute for the platform.
    fn one_row(path: &str, mode: &str) -> String {
        json!({"version": 1, "entries": [{"path": p(path), "mode": mode}]}).to_string()
    }

    fn entry(path: &str, mode: GrantAction) -> StoredEntry {
        StoredEntry {
            path: x(path),
            mode,
            raw: None,
        }
    }

    fn apply(store: &AllowStore, op: StoreOp) -> Result<Applied, StoreError> {
        store.apply(op, &AtomicBool::new(false))
    }

    fn remove(store: &AllowStore, path: &str) -> Result<Applied, StoreError> {
        apply(store, StoreOp::Remove { path: x(path) })
    }

    fn upsert(store: &AllowStore, path: &str, mode: GrantAction) -> Result<Applied, StoreError> {
        store.apply(
            StoreOp::Upsert {
                path: x(path),
                mode,
            },
            &AtomicBool::new(false),
        )
    }

    fn json_of(dir: &Path) -> Value {
        serde_json::from_slice(&fs::read(file_of(dir)).unwrap()).unwrap()
    }

    fn is_read_only(store: &AllowStore) -> bool {
        matches!(store.mode(), StoreMode::ReadOnly(_))
    }

    #[test]
    fn c01_dir_for_each_platform_and_creates_nothing() {
        let env = |pairs: &'static [(&'static str, &'static str)]| {
            move |name: &str| {
                pairs
                    .iter()
                    .find(|(k, _)| *k == name)
                    .map(|(_, v)| OsString::from(p(v)))
            }
        };
        assert_eq!(
            dir_for(
                Platform::Unix,
                env(&[("XDG_CONFIG_HOME", "/c"), ("HOME", "/h")])
            ),
            Some(x("/c/llm-discovery"))
        );
        assert_eq!(
            dir_for(
                Platform::Unix,
                env(&[("XDG_CONFIG_HOME", "rel"), ("HOME", "/h")])
            ),
            Some(x("/h/.config/llm-discovery"))
        );
        assert_eq!(dir_for(Platform::Unix, env(&[("HOME", "rel")])), None);
        assert_eq!(
            dir_for(Platform::MacOs, env(&[("HOME", "/h")])),
            Some(x("/h/Library/Application Support/llm-discovery"))
        );
        assert_eq!(
            dir_for(Platform::Windows, env(&[("APPDATA", "/a")])),
            Some(x("/a/llm-discovery"))
        );
        let tmp = store_dir();
        let missing = tmp.path().join("never");
        let store = AllowStore::load(&missing);
        assert!(store.entries().is_empty());
        assert!(!missing.exists(), "load creates nothing");
    }

    #[test]
    fn c02_round_trip_keeps_unknown_fields() {
        let tmp = store_dir();
        write_file(
            tmp.path(),
            &json!({"version": 1, "future": {"a": 1}, "entries": [
                {"path": p("/a"), "mode": "read", "note": "keep"},
            ]})
            .to_string(),
        );
        let store = AllowStore::load(tmp.path());
        assert_eq!(store.entries().len(), 1);
        assert!(upsert(&store, "/b", GrantAction::Write).unwrap().persisted);
        let doc = json_of(tmp.path());
        assert_eq!(doc["future"], json!({"a": 1}));
        assert_eq!(doc["entries"][0]["note"], "keep");
        assert_eq!(doc["entries"][1]["mode"], "read_write");
        let again = AllowStore::load(tmp.path());
        assert_eq!(again.entries().len(), 2);
    }

    #[test]
    fn c03_a_newer_version_is_read_only_and_untouched() {
        let tmp = store_dir();
        let text = r#"{"version":2,"entries":[]}"#;
        write_file(tmp.path(), text);
        let store = AllowStore::load(tmp.path());
        assert_eq!(
            store.mode(),
            &StoreMode::ReadOnly("from a newer version of this app".to_owned())
        );
        assert_eq!(
            upsert(&store, "/b", GrantAction::Read).unwrap_err(),
            StoreError::ReadOnly
        );
        assert_eq!(fs::read_to_string(file_of(tmp.path())).unwrap(), text);
    }

    #[test]
    fn c04_a_bad_file_is_read_only_and_never_overwritten() {
        let big = format!(
            r#"{{"version":1,"entries":[],"pad":"{}"}}"#,
            "x".repeat(70_000)
        );
        for text in ["not json", r#"{"entries":[]}"#, big.as_str(), "[1]"] {
            let tmp = store_dir();
            write_file(tmp.path(), text);
            let store = AllowStore::load(tmp.path());
            assert!(is_read_only(&store), "{text:.20}");
            assert!(upsert(&store, "/b", GrantAction::Read).is_err());
            assert_eq!(fs::read_to_string(file_of(tmp.path())).unwrap(), text);
        }
    }

    #[cfg(unix)]
    #[test]
    fn c05_unsafe_files_and_dirs_are_not_used() {
        // Group-writable file.
        let tmp = store_dir();
        write_file(
            tmp.path(),
            r#"{"version":1,"entries":[{"path":"/a","mode":"read"}]}"#,
        );
        fs::set_permissions(file_of(tmp.path()), fs::Permissions::from_mode(0o620)).unwrap();
        let store = AllowStore::load(tmp.path());
        assert!(is_read_only(&store) && store.entries().is_empty());
        // Wrong owner, through the check function and the seam.
        assert!(!owner_and_mode_ok(1000, 0o600, 1001));
        assert!(owner_and_mode_ok(1000, 0o600, 1000));
        let tmp = store_dir();
        write_file(tmp.path(), r#"{"version":1,"entries":[]}"#);
        let hooks = Hooks {
            euid: Some(real_euid().wrapping_add(1)),
            ..Hooks::default()
        };
        let store = AllowStore::load_with(tmp.path(), real_euid(), hooks);
        assert!(is_read_only(&store));
        // A symlinked file.
        let tmp = store_dir();
        let real = tmp.path().join("real.json");
        fs::write(&real, r#"{"version":1,"entries":[]}"#).unwrap();
        fs::set_permissions(&real, fs::Permissions::from_mode(0o600)).unwrap();
        symlink(&real, file_of(tmp.path())).unwrap();
        assert!(is_read_only(&AllowStore::load(tmp.path())));
        // A symlinked directory.
        let tmp = store_dir();
        let target = tmp.path().join("target");
        fs::create_dir(&target).unwrap();
        let link = tmp.path().join("link");
        symlink(&target, &link).unwrap();
        assert!(is_read_only(&AllowStore::load(&link)));
        // A group-writable directory.
        let tmp = store_dir();
        fs::set_permissions(tmp.path(), fs::Permissions::from_mode(0o770)).unwrap();
        assert!(is_read_only(&AllowStore::load(tmp.path())));
        // A symlinked lock file refuses the write and leaves the file alone.
        let tmp = store_dir();
        let store = AllowStore::load(tmp.path());
        let elsewhere = tmp.path().join("elsewhere");
        fs::write(&elsewhere, "").unwrap();
        symlink(&elsewhere, tmp.path().join(LOCK_FILE)).unwrap();
        assert_eq!(
            upsert(&store, "/b", GrantAction::Read).unwrap_err(),
            StoreError::Unsafe
        );
        assert!(!file_of(tmp.path()).exists());
    }

    #[test]
    fn c06_bad_rows_are_skipped_and_kept_verbatim() {
        let tmp = store_dir();
        let long = p(&format!("/{}", "a".repeat(5000)));
        let text = json!({"version": 1, "entries": [
            {"path": "relative", "mode": "read"},
            {"path": p("/ok"), "mode": "execute"},
            {"path": long, "mode": "read"},
            {"path": p("/good"), "mode": "read_write"},
        ]})
        .to_string();
        write_file(tmp.path(), &text);
        let store = AllowStore::load(tmp.path());
        assert_eq!(store.entries(), [entry("/good", GrantAction::Write)]);
        upsert(&store, "/more", GrantAction::Read).unwrap();
        let doc = json_of(tmp.path());
        assert_eq!(doc["entries"].as_array().unwrap().len(), 5);
        assert_eq!(doc["entries"][0]["path"], "relative");
        assert_eq!(doc["entries"][1]["mode"], "execute");
    }

    #[test]
    fn c07_missing_and_changed_rows_are_inactive() {
        let tmp = store_dir();
        // the plain form: a row is saved as `D:\x`, and `state()` gives that, not the verbatim `\\?\D:\x`
        let real = without_verbatim(&fs::canonicalize(tmp.path()).unwrap());
        let live = entry(real.to_str().unwrap(), GrantAction::Read);
        assert_eq!(live.state(), RowState::Active(real.clone()));
        let gone = entry(real.join("nope").to_str().unwrap(), GrantAction::Read);
        assert_eq!(gone.state(), RowState::Missing);
        #[cfg(unix)]
        {
            let target = real.join("target");
            fs::create_dir(&target).unwrap();
            let link = real.join("link");
            std::os::unix::fs::symlink(&target, &link).unwrap();
            let moved = entry(link.to_str().unwrap(), GrantAction::Read);
            assert_eq!(moved.state(), RowState::Changed);
        }
    }

    #[test]
    fn c08_at_most_64_rows_and_duplicates_take_the_widest() {
        let tmp = store_dir();
        let mut rows: Vec<Value> = (0..65)
            .map(|i| json!({"path": p(&format!("/d{i}")), "mode": "read"}))
            .collect();
        rows.push(json!({"path": p("/d0"), "mode": "read_write"}));
        write_file(
            tmp.path(),
            &json!({"version": 1, "entries": rows}).to_string(),
        );
        let store = AllowStore::load(tmp.path());
        assert_eq!(store.entries().len(), 64);
        assert_eq!(store.entries()[0].mode, GrantAction::Write);
        // A 65th distinct folder is refused, an existing one can still change.
        assert!(upsert(&store, "/new", GrantAction::Read).is_err());
        assert!(upsert(&store, "/d1", GrantAction::Write).is_ok());
    }

    #[test]
    fn c09_single_op_writes_do_not_resurrect_rows() {
        let tmp = store_dir();
        let a = AllowStore::load(tmp.path());
        let b = AllowStore::load(tmp.path());
        upsert(&a, "/x", GrantAction::Read).unwrap();
        upsert(&b, "/y", GrantAction::Read).unwrap();
        let paths = |dir: &Path| {
            AllowStore::load(dir)
                .entries()
                .iter()
                .map(|e| e.path.clone())
                .collect::<Vec<_>>()
        };
        assert_eq!(paths(tmp.path()), [x("/x"), x("/y")]);
        a.apply(StoreOp::Remove { path: x("/x") }, &AtomicBool::new(false))
            .unwrap();
        upsert(&b, "/z", GrantAction::Read).unwrap();
        assert_eq!(paths(tmp.path()), [x("/y"), x("/z")], "/x stays removed");
    }

    #[test]
    fn c10_abandoned_skips_persist_and_the_hooks_see_the_sync() {
        let tmp = store_dir();
        let text = one_row("/a", "read");
        let text = text.as_str();
        write_file(tmp.path(), text);
        let synced = Arc::new(AtomicUsize::new(0));
        let seen = Arc::new(AtomicUsize::new(99));
        let hooks = Hooks {
            before_persist: Some({
                let (synced, seen) = (synced.clone(), seen.clone());
                Arc::new(move || seen.store(synced.load(Ordering::SeqCst), Ordering::SeqCst))
            }),
            synced: synced.clone(),
            ..Hooks::default()
        };
        let store = AllowStore::load_with(tmp.path(), real_euid(), hooks);
        let abandoned = AtomicBool::new(true);
        let done = store
            .apply(
                StoreOp::Upsert {
                    path: x("/a"),
                    mode: GrantAction::Write,
                },
                &abandoned,
            )
            .unwrap();
        assert!(!done.persisted && !done.wrote);
        assert_eq!(done.previous, Some(entry("/a", GrantAction::Read)));
        assert_eq!(
            seen.load(Ordering::SeqCst),
            1,
            "sync_all ran before persist"
        );
        assert_eq!(fs::read_to_string(file_of(tmp.path())).unwrap(), text);
        let stray = fs::read_dir(tmp.path())
            .unwrap()
            .filter_map(Result::ok)
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .count();
        assert_eq!(stray, 0, "no tempfile is left");
        // A new row has no previous.
        let fresh = upsert(&store, "/new", GrantAction::Read).unwrap();
        assert!(fresh.persisted && fresh.previous.is_none());
    }

    #[test]
    fn c11_a_zero_length_file_is_absent_if_it_passes_the_checks() {
        let tmp = store_dir();
        write_file(tmp.path(), "");
        let store = AllowStore::load(tmp.path());
        assert_eq!(store.mode(), &StoreMode::Writable);
        assert!(upsert(&store, "/a", GrantAction::Read).unwrap().persisted);
        #[cfg(unix)]
        {
            let tmp = store_dir();
            write_file(tmp.path(), "");
            fs::set_permissions(file_of(tmp.path()), fs::Permissions::from_mode(0o666)).unwrap();
            assert!(is_read_only(&AllowStore::load(tmp.path())));
        }
    }

    #[cfg(unix)]
    #[test]
    fn c12_private_modes_and_a_lazy_dir() {
        let tmp = store_dir();
        let dir = tmp.path().join("made").join("llm-discovery");
        let store = AllowStore::load(&dir);
        assert!(!dir.exists());
        upsert(&store, "/a", GrantAction::Read).unwrap();
        let mode = |p: &Path| fs::metadata(p).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode(&dir), 0o700);
        assert_eq!(mode(&dir.join(FILE)), 0o600);
        assert_eq!(mode(&dir.join(LOCK_FILE)), 0o600);
        // Too big to write: refused with no stray tempfile.
        let many = "a".repeat(4000);
        let store = AllowStore::load(&dir);
        let mut failed = false;
        for i in 0..32 {
            let path = format!("/{i}/{many}");
            if upsert(&store, &path, GrantAction::Read).is_err() {
                failed = true;
                break;
            }
        }
        assert!(failed, "the 64 KiB cap stops a write");
        let stray = fs::read_dir(&dir)
            .unwrap()
            .filter_map(Result::ok)
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .count();
        assert_eq!(stray, 0);
    }

    #[test]
    fn c13_a_held_lock_fails_the_op_after_the_wait() {
        let tmp = store_dir();
        let store = AllowStore::load(tmp.path());
        upsert(&store, "/a", GrantAction::Read).unwrap();
        let before = fs::read(file_of(tmp.path())).unwrap();
        let held = open_nofollow(&tmp.path().join(LOCK_FILE), true, true).unwrap();
        held.try_lock().unwrap();
        let started = Instant::now();
        assert_eq!(
            upsert(&store, "/b", GrantAction::Read).unwrap_err(),
            StoreError::Locked
        );
        assert!(started.elapsed() >= LOCK_WAIT);
        assert_eq!(fs::read(file_of(tmp.path())).unwrap(), before);
    }

    #[test]
    fn restore_puts_a_row_back_or_removes_it() {
        let tmp = store_dir();
        let store = AllowStore::load(tmp.path());
        upsert(&store, "/a", GrantAction::Read).unwrap();
        let widened = upsert(&store, "/a", GrantAction::Write).unwrap();
        store
            .apply(
                StoreOp::Restore {
                    path: x("/a"),
                    previous: widened.previous,
                },
                &AtomicBool::new(false),
            )
            .unwrap();
        assert_eq!(
            AllowStore::load(tmp.path()).entries()[0].mode,
            GrantAction::Read
        );
        store
            .apply(
                StoreOp::Restore {
                    path: x("/a"),
                    previous: None,
                },
                &AtomicBool::new(false),
            )
            .unwrap();
        assert!(AllowStore::load(tmp.path()).entries().is_empty());
    }

    /// A row saved as `D:\x` is the folder `canonicalize` calls `\\?\D:\x` (CI fix): the verbatim prefix is taken
    /// off a drive path and a UNC path, and nothing else changes.
    #[test]
    fn a_verbatim_prefix_is_taken_off_a_drive_and_a_unc_path() {
        assert_eq!(verbatim_stripped(r"\\?\D:\a\b"), r"D:\a\b");
        assert_eq!(verbatim_stripped(r"\\?\UNC\srv\share"), r"\\srv\share");
        assert_eq!(verbatim_stripped(r"D:\a\b"), r"D:\a\b");
        assert_eq!(verbatim_stripped("/home/u"), "/home/u");
    }

    #[test]
    fn set_mode_changes_the_mode_either_way() {
        let tmp = store_dir();
        let store = AllowStore::load(tmp.path());
        upsert(&store, "/a", GrantAction::Write).unwrap();
        store
            .apply(
                StoreOp::SetMode {
                    path: x("/a"),
                    mode: GrantAction::Read,
                },
                &AtomicBool::new(false),
            )
            .unwrap();
        assert_eq!(
            AllowStore::load(tmp.path()).entries()[0].mode,
            GrantAction::Read
        );
    }

    /// M1: a `Restore` puts the file's own row back at its index, unknown fields and all, with the mode asked.
    #[test]
    fn fx_m1_restore_puts_the_raw_row_back_at_its_index() {
        let tmp = store_dir();
        let row_a =
            json!({"path": p("/a"), "mode": "read", "note": "keep", "added": 5, "source": "cli"});
        let row_w = json!({"path": p("/w"), "mode": "read_write", "note": "wide"});
        let text = json!({"version": 1, "entries": [
            row_a, {"path": p("/b"), "mode": "read"}, row_w,
        ]})
        .to_string();
        write_file(tmp.path(), &text);
        let store = AllowStore::load(tmp.path());

        let removed = remove(&store, "/a").unwrap();
        assert_eq!(json_of(tmp.path())["entries"].as_array().unwrap().len(), 2);
        apply(
            &store,
            StoreOp::Restore {
                path: x("/a"),
                previous: removed.previous,
            },
        )
        .unwrap();
        let doc = json_of(tmp.path());
        assert_eq!(doc["entries"][0], row_a, "the row as it was, at its index");
        assert_eq!(doc["entries"][1]["path"], p("/b"));

        // a clamped restore keeps the row's other fields and takes the mode it is given
        let removed = remove(&store, "/w").unwrap();
        let clamped = StoredEntry {
            mode: GrantAction::Read,
            ..removed.previous.unwrap()
        };
        apply(
            &store,
            StoreOp::Restore {
                path: x("/w"),
                previous: Some(clamped),
            },
        )
        .unwrap();
        let doc = json_of(tmp.path());
        assert_eq!(doc["entries"][2]["note"], "wide");
        assert_eq!(doc["entries"][2]["mode"], "read");
    }

    /// M2: a row past the 64th still has a `previous`, so a compensating restore puts it back.
    #[test]
    fn fx_m2_a_row_past_the_cap_has_a_previous() {
        let tmp = store_dir();
        let rows: Vec<Value> = (0..70)
            .map(|i| json!({"path": p(&format!("/d{i}")), "mode": "read"}))
            .collect();
        write_file(
            tmp.path(),
            &json!({"version": 1, "entries": rows}).to_string(),
        );
        let store = AllowStore::load(tmp.path());
        assert_eq!(store.entries().len(), 64);
        let widened = upsert(&store, "/d68", GrantAction::Write).unwrap();
        assert_eq!(widened.previous, Some(entry("/d68", GrantAction::Read)));
        let removed = remove(&store, "/d69").unwrap();
        assert_eq!(removed.previous, Some(entry("/d69", GrantAction::Read)));
        assert_eq!(json_of(tmp.path())["entries"].as_array().unwrap().len(), 69);
        apply(
            &store,
            StoreOp::Restore {
                path: x("/d69"),
                previous: removed.previous,
            },
        )
        .unwrap();
        let doc = json_of(tmp.path());
        assert_eq!(doc["entries"].as_array().unwrap().len(), 70);
        assert_eq!(doc["entries"][69]["path"], p("/d69"));
    }

    /// L3: a path the reader would skip is refused on the way in, and the file stays as it was.
    #[test]
    fn fx_l3_a_path_that_cannot_be_read_back_is_refused() {
        let tmp = store_dir();
        let text = one_row("/a", "read");
        let text = text.as_str();
        write_file(tmp.path(), text);
        let store = AllowStore::load(tmp.path());
        let long = format!("/{}", "a".repeat(MAX_PATH_BYTES));
        for bad in ["relative/dir", long.as_str()] {
            assert_eq!(
                upsert(&store, bad, GrantAction::Read).unwrap_err(),
                StoreError::Io
            );
            let op = StoreOp::Restore {
                path: x("/a"),
                previous: Some(entry(bad, GrantAction::Read)),
            };
            assert_eq!(apply(&store, op).unwrap_err(), StoreError::Io);
        }
        assert_eq!(fs::read_to_string(file_of(tmp.path())).unwrap(), text);
    }

    /// L4: a pipe at the store's path, or at the lock's, is refused at once and never waited on.
    // `mknodat` is not in rustix on macOS, so the pipe is made on Linux only.
    #[cfg(target_os = "linux")]
    #[test]
    fn fx_l4_a_fifo_is_refused_not_waited_on() {
        let make = |path: PathBuf| {
            rustix::fs::mknodat(
                rustix::fs::CWD,
                path,
                rustix::fs::FileType::Fifo,
                rustix::fs::Mode::RUSR | rustix::fs::Mode::WUSR,
                0,
            )
            .unwrap();
        };
        let tmp = store_dir();
        make(file_of(tmp.path()));
        let (tx, rx) = mpsc::channel();
        let dir = tmp.path().to_path_buf();
        thread::spawn(move || {
            let store = AllowStore::load(&dir);
            let _ = tx.send(is_read_only(&store));
        });
        assert_eq!(rx.recv_timeout(Duration::from_secs(10)), Ok(true));

        let tmp = store_dir();
        let store = AllowStore::load(tmp.path());
        make(tmp.path().join(LOCK_FILE));
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let _ = tx.send(upsert(&store, "/a", GrantAction::Read).map(|_| ()));
        });
        assert_eq!(
            rx.recv_timeout(Duration::from_secs(10)),
            Ok(Err(StoreError::Unsafe))
        );
    }

    /// L5: flags that do not fit an `i32` are an error, never "no flags".
    #[cfg(unix)]
    #[test]
    fn fx_l5_open_flags_that_do_not_fit_are_an_error() {
        assert!(open_flags(u32::MAX).is_err());
        let wanted = (rustix::fs::OFlags::NOFOLLOW | rustix::fs::OFlags::NONBLOCK).bits();
        assert_eq!(open_flags(wanted).unwrap(), i32::try_from(wanted).unwrap());
    }

    /// L6: only the leaf folder is made private, at its creation; the parents it needed keep the default mode.
    #[cfg(unix)]
    #[test]
    fn fx_l6_only_the_leaf_is_private() {
        let tmp = store_dir();
        let mode = |p: &Path| fs::metadata(p).unwrap().permissions().mode() & 0o777;
        let probe = tmp.path().join("probe");
        fs::create_dir(&probe).unwrap();
        let default_mode = mode(&probe);
        let parent = tmp.path().join("p1").join("p2");
        let dir = parent.join("llm-discovery");
        let store = AllowStore::load(&dir);
        upsert(&store, "/a", GrantAction::Read).unwrap();
        assert_eq!(mode(&dir), 0o700);
        assert_eq!(mode(&parent), default_mode);
        assert_eq!(mode(&tmp.path().join("p1")), default_mode);
    }

    /// L7: a file that turned into a newer version after the load is read-only, and is left alone.
    #[test]
    fn fx_l7_a_file_that_became_newer_is_read_only() {
        let tmp = store_dir();
        write_file(tmp.path(), r#"{"version":1,"entries":[]}"#);
        let store = AllowStore::load(tmp.path());
        let newer = r#"{"version":2,"entries":[]}"#;
        write_file(tmp.path(), newer);
        assert_eq!(
            upsert(&store, "/a", GrantAction::Read).unwrap_err(),
            StoreError::ReadOnly
        );
        assert_eq!(fs::read_to_string(file_of(tmp.path())).unwrap(), newer);
    }

    /// N8: an op that changes nothing writes nothing and still says `persisted`.
    #[test]
    fn fx_n8_an_op_that_changes_nothing_writes_nothing() {
        let tmp = store_dir();
        let synced = Arc::new(AtomicUsize::new(0));
        let hooks = Hooks {
            synced: synced.clone(),
            ..Hooks::default()
        };
        let store = AllowStore::load_with(tmp.path(), real_euid(), hooks);
        let writes = || synced.load(Ordering::SeqCst);
        let gone = remove(&store, "/nope").unwrap();
        assert!(gone.persisted && gone.previous.is_none());
        assert!(!gone.wrote, "nothing was written, so nothing may be undone");
        assert!(!file_of(tmp.path()).exists(), "no file is made for nothing");
        assert_eq!(writes(), 0);
        assert!(upsert(&store, "/a", GrantAction::Write).unwrap().wrote);
        assert_eq!(writes(), 1);
        let repeat = upsert(&store, "/a", GrantAction::Write).unwrap();
        assert!(
            repeat.persisted && !repeat.wrote,
            "the same row again is no write"
        );
        assert_eq!(writes(), 1);
        let same = upsert(&store, "/a", GrantAction::Read).unwrap();
        assert!(same.persisted);
        assert_eq!(same.previous, Some(entry("/a", GrantAction::Write)));
        apply(
            &store,
            StoreOp::SetMode {
                path: x("/a"),
                mode: GrantAction::Write,
            },
        )
        .unwrap();
        remove(&store, "/zzz").unwrap();
        apply(
            &store,
            StoreOp::Restore {
                path: x("/a"),
                previous: same.previous,
            },
        )
        .unwrap();
        assert_eq!(writes(), 1, "none of these wrote");
        assert_eq!(json_of(tmp.path())["entries"][0]["mode"], "read_write");
    }

    /// The hook the hub's rows use: the `n`th apply fails with the chosen error and nothing else is touched.
    #[test]
    fn fx_hook_the_nth_apply_fails_with_the_chosen_error() {
        let tmp = store_dir();
        let store = AllowStore::load(tmp.path());
        store.fail_nth_apply(2, StoreError::Locked);
        upsert(&store, "/a", GrantAction::Read).unwrap();
        assert_eq!(
            upsert(&store, "/b", GrantAction::Read).unwrap_err(),
            StoreError::Locked
        );
        upsert(&store, "/c", GrantAction::Read).unwrap();
        let paths: Vec<PathBuf> = AllowStore::load(tmp.path())
            .entries()
            .iter()
            .map(|e| e.path.clone())
            .collect();
        assert_eq!(paths, [x("/a"), x("/c")]);
    }

    #[cfg(unix)]
    #[test]
    fn h10_a_symlinked_store_file_is_not_used() {
        let tmp = store_dir();
        let real = tmp.path().join("real.json");
        fs::write(
            &real,
            r#"{"version":1,"entries":[{"path":"/a","mode":"read"}]}"#,
        )
        .unwrap();
        fs::set_permissions(&real, fs::Permissions::from_mode(0o600)).unwrap();
        std::os::unix::fs::symlink(&real, file_of(tmp.path())).unwrap();
        let store = AllowStore::load(tmp.path());
        assert!(store.entries().is_empty() && is_read_only(&store));
    }

    #[test]
    fn h12_unknown_version_and_corrupt_files_are_never_overwritten() {
        for text in [r#"{"version":9,"entries":[]}"#, "{{{"] {
            let tmp = store_dir();
            write_file(tmp.path(), text);
            let store = AllowStore::load(tmp.path());
            let err = upsert(&store, "/a", GrantAction::Write).unwrap_err();
            assert_eq!(err, StoreError::ReadOnly);
            assert_eq!(fs::read_to_string(file_of(tmp.path())).unwrap(), text);
        }
    }
}
