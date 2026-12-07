//! The hint cache (plan step 4.4, TRD 3.7).
//!
//! After a scan the TUI remembers which endpoints it found, in `last-scan.json` under the user's
//! cache directory. The next run shows them as cached rows and, when the Hints capability is on,
//! offers them to the scan as `cached_hints`. A cached hint never receives a credential; if the sweep
//! also finds the same endpoint open, the sweep's result (with the normal credential rules) is used.
//!
//! The file is **not trusted** when it is read back: another user, or another program, could have
//! put anything there.
//!
//! - **Where.** `<platform cache dir>/llm-discovery/last-scan.json`: `$XDG_CACHE_HOME` or
//!   `~/.cache` (unix), `~/Library/Caches` (macOS), `%LOCALAPPDATA%` (Windows); absolute paths only.
//! - **Write.** A temporary file in the same directory (created `0600`), then an atomic rename.
//!   A symlink named `last-scan.json` is replaced, never written through.
//! - **Directory (unix).** After it is created, it must be a real directory (not a symlink) owned by
//!   the effective user. It is then set to `0700`. Anything else disables the cache for this run,
//!   with a [`Notice`]. On Windows the profile ACLs are relied on, which the README documents.
//! - **Read.** The file is opened without following a symlink and checked through the open handle:
//!   a regular file, owned by the effective user, not writable by group or others, at most 1 MiB.
//! - **Content.** Version 1 only. Each entry is validated on its own; one bad entry does not cost
//!   the others. An origin must parse as a [`Hint`] (so it has no userinfo, query or fragment), an
//!   unknown provider is dropped from the entry, at most 64 model ids of at most 512 bytes are
//!   kept after sanitizing, entries older than 30 days or dated in the future are dropped, and at
//!   most 256 entries are kept.
//! - **No credentials.** An entry is an origin, a provider id, a time and model ids. There is no
//!   field that could carry a credential, and an origin with userinfo does not parse.

use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

use llm_discovery::{Hint, ProviderId};
use serde::{Deserialize, Serialize};
use tempfile::Builder;

#[cfg(unix)]
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt};

#[cfg(test)]
mod tests;

/// The cache file's name.
pub const FILE: &str = "last-scan.json";
/// The file the clipboard fallback writes (plan 4.4). `--clear-cache` removes it as well.
pub const COPIED: &str = "last-copied.json";
/// The only format version this build reads and writes.
const VERSION: u32 = 1;
/// The largest cache file read or written.
pub const MAX_BYTES: u64 = 1024 * 1024;
/// How many entries are kept.
pub const MAX_ENTRIES: usize = 256;
/// How many model ids are kept per entry.
pub const MAX_MODEL_IDS: usize = 64;
/// The longest model id kept, in bytes.
pub const MAX_ID_BYTES: usize = 512;
/// How long an entry is kept, in seconds (30 days).
pub const RETENTION_SECS: u64 = 30 * 24 * 60 * 60;
/// How far into the future an entry's time may be before it is dropped, in seconds. A clock that
/// is a little off is fine; a date years away is not.
const FUTURE_SLACK_SECS: u64 = 24 * 60 * 60;

/// One remembered endpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CacheEntry {
    /// The endpoint origin and, when known, its provider.
    pub hint: Hint,
    /// When it was last confirmed, in seconds since the Unix epoch.
    pub last_seen_unix: u64,
    /// The model ids it served, sanitized, for display.
    pub model_ids: Vec<String>,
}

/// Why the cache is not in use, or why part of it was ignored. Shown once, in the footer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Notice {
    /// No cache directory could be worked out (no home directory).
    NoDirectory,
    /// The directory could not be created or is not safe to use.
    UnsafeDirectory(String),
    /// The file was not read: it is not a plain file of ours, or is too big or unreadable.
    UnsafeFile(String),
    /// The file is not valid JSON or has an unknown version.
    Ignored(String),
}

/// What loading found.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Loaded {
    /// The valid, current entries, newest first.
    pub entries: Vec<CacheEntry>,
    /// Something worth telling the user, if the file was refused or ignored.
    pub notice: Option<Notice>,
}

/// A checked cache directory.
#[derive(Debug, Clone)]
pub struct Cache {
    dir: PathBuf,
}

#[derive(Serialize, Deserialize)]
struct FileRepr {
    version: u32,
    entries: Vec<serde_json::Value>,
}

#[derive(Serialize, Deserialize)]
struct EntryRepr {
    origin: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    provider: Option<String>,
    last_seen: u64,
    #[serde(default)]
    model_ids: Vec<String>,
}

/// The directory name under the platform cache directory.
const APP_DIR: &str = "llm-discovery";

/// Which platform's convention to follow.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Platform {
    /// `$XDG_CACHE_HOME` or `$HOME/.cache`.
    Unix,
    /// `$HOME/Library/Caches`.
    MacOs,
    /// `%LOCALAPPDATA%`.
    Windows,
}

impl Platform {
    /// The platform this program was built for.
    #[must_use]
    pub const fn current() -> Self {
        if cfg!(target_os = "macos") {
            Self::MacOs
        } else if cfg!(windows) {
            Self::Windows
        } else {
            Self::Unix
        }
    }
}

/// The cache directory for `platform`, read through `var` (an environment lookup). A relative path
/// is never used: the cache would then depend on the working directory.
#[must_use]
pub fn dir_for(platform: Platform, var: impl Fn(&str) -> Option<OsString>) -> Option<PathBuf> {
    let absolute = |name: &str| var(name).map(PathBuf::from).filter(|p| p.is_absolute());
    let base = match platform {
        Platform::Unix => {
            absolute("XDG_CACHE_HOME").or_else(|| absolute("HOME").map(|h| h.join(".cache")))
        }
        Platform::MacOs => absolute("HOME").map(|h| h.join("Library").join("Caches")),
        Platform::Windows => absolute("LOCALAPPDATA"),
    };
    base.map(|b| b.join(APP_DIR))
}

/// The user's cache directory for this program, if the platform has one.
#[must_use]
pub fn default_dir() -> Option<PathBuf> {
    dir_for(Platform::current(), |name| std::env::var_os(name))
}

/// The effective user id.
#[cfg(unix)]
fn euid() -> u32 {
    rustix::process::geteuid().as_raw()
}

impl Cache {
    /// Creates `dir` if needed and checks it is safe to use (see the module docs).
    ///
    /// # Errors
    ///
    /// Returns [`Notice::UnsafeDirectory`] when the directory cannot be made, is a symlink or not a
    /// directory, belongs to someone else, or cannot be set to `0700`.
    pub fn open(dir: &Path) -> Result<Self, Notice> {
        let unsafe_dir = |why: String| Notice::UnsafeDirectory(why);
        #[cfg(unix)]
        {
            fs::DirBuilder::new()
                .recursive(true)
                .mode(0o700)
                .create(dir)
                .map_err(|e| unsafe_dir(format!("cannot create it: {e}")))?;
            let meta = fs::symlink_metadata(dir)
                .map_err(|e| unsafe_dir(format!("cannot inspect it: {e}")))?;
            if !meta.file_type().is_dir() {
                return Err(unsafe_dir("it is not a real directory".to_owned()));
            }
            if meta.uid() != euid() {
                return Err(unsafe_dir("it belongs to another user".to_owned()));
            }
            fs::set_permissions(dir, fs::Permissions::from_mode(0o700))
                .map_err(|e| unsafe_dir(format!("cannot restrict it to its owner: {e}")))?;
        }
        #[cfg(not(unix))]
        {
            // The profile's ACLs protect the directory on Windows.
            fs::create_dir_all(dir).map_err(|e| unsafe_dir(format!("cannot create it: {e}")))?;
            let meta = fs::symlink_metadata(dir)
                .map_err(|e| unsafe_dir(format!("cannot inspect it: {e}")))?;
            if !meta.file_type().is_dir() {
                return Err(unsafe_dir("it is not a real directory".to_owned()));
            }
        }
        Ok(Self {
            dir: dir.to_path_buf(),
        })
    }

    /// The cache directory.
    #[cfg(test)]
    #[must_use]
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// The path of the cache file.
    #[must_use]
    pub fn path(&self) -> PathBuf {
        self.dir.join(FILE)
    }

    /// Reads and validates the cache at time `now_unix`. Never fails: anything wrong is reported in
    /// [`Loaded::notice`] and the entries that are valid are still returned.
    #[must_use]
    pub fn load(&self, now_unix: u64) -> Loaded {
        let bytes = match read_checked(&self.path()) {
            Ok(Some(bytes)) => bytes,
            Ok(None) => return Loaded::default(),
            Err(why) => {
                return Loaded {
                    entries: Vec::new(),
                    notice: Some(Notice::UnsafeFile(why)),
                };
            }
        };
        parse(&bytes, now_unix)
    }

    /// Writes `entries` (already merged and trimmed by [`merge`], so newest first), atomically.
    ///
    /// The oldest entries are dropped until the file fits in [`MAX_BYTES`].
    ///
    /// # Errors
    ///
    /// Returns the I/O error when the temporary file cannot be written or renamed.
    pub fn save(&self, entries: &[CacheEntry]) -> io::Result<()> {
        let mut keep = entries.len().min(MAX_ENTRIES);
        let bytes = loop {
            let repr = FileRepr {
                version: VERSION,
                entries: entries
                    .iter()
                    .take(keep)
                    .map(|e| serde_json::to_value(entry_repr(e)))
                    .collect::<Result<_, _>>()?,
            };
            let bytes = serde_json::to_vec(&repr)?;
            if u64::try_from(bytes.len()).unwrap_or(u64::MAX) <= MAX_BYTES || keep == 0 {
                break bytes;
            }
            keep = keep.saturating_sub(keep.div_ceil(4));
        };
        self.write_private(FILE, &bytes).map(|_| ())
    }

    /// Writes `bytes` to `name` in the cache directory: a temporary file (mode `0600` on unix),
    /// then an atomic rename, so a symlink at `name` is replaced and never written through.
    /// Returns the path written.
    ///
    /// # Errors
    ///
    /// Returns the I/O error when the temporary file cannot be written or renamed.
    pub fn write_private(&self, name: &str, bytes: &[u8]) -> io::Result<PathBuf> {
        // `tempfile` creates the file with mode 0600 on unix.
        let mut file = Builder::new()
            .prefix(".llm-discovery.")
            .suffix(".tmp")
            .tempfile_in(&self.dir)?;
        file.write_all(bytes)?;
        file.flush()?;
        let path = self.dir.join(name);
        file.persist(&path).map_err(|e| e.error)?;
        Ok(path)
    }
}

fn entry_repr(e: &CacheEntry) -> EntryRepr {
    EntryRepr {
        origin: e.hint.origin().as_str().to_owned(),
        provider: e.hint.provider().map(ToString::to_string),
        last_seen: e.last_seen_unix,
        model_ids: e.model_ids.clone(),
    }
}

/// Opens `path` without following a symlink and reads it, after checking the open handle.
///
/// `Ok(None)` is "there is no file". `Err` carries the reason the file was refused.
fn read_checked(path: &Path) -> Result<Option<Vec<u8>>, String> {
    let mut options = fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    options.custom_flags(i32::try_from(rustix::fs::OFlags::NOFOLLOW.bits()).unwrap_or(0));
    #[cfg(not(unix))]
    if fs::symlink_metadata(path).is_ok_and(|m| !m.file_type().is_file()) {
        return Err("it is not a regular file".to_owned());
    }
    let mut file: File = match options.open(path) {
        Ok(file) => file,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        // A symlink fails with ELOOP under O_NOFOLLOW.
        Err(e) => return Err(format!("cannot open it ({e})")),
    };
    let meta = file
        .metadata()
        .map_err(|e| format!("cannot inspect it ({e})"))?;
    if !meta.is_file() {
        return Err("it is not a regular file".to_owned());
    }
    #[cfg(unix)]
    {
        if meta.uid() != euid() {
            return Err("it belongs to another user".to_owned());
        }
        if meta.mode() & 0o022 != 0 {
            return Err("it is writable by other users".to_owned());
        }
    }
    if meta.len() > MAX_BYTES {
        return Err("it is larger than 1 MiB".to_owned());
    }
    let mut bytes = Vec::new();
    // One byte past the limit shows a file that grew after the check.
    (&mut file)
        .take(MAX_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| format!("cannot read it ({e})"))?;
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > MAX_BYTES {
        return Err("it is larger than 1 MiB".to_owned());
    }
    Ok(Some(bytes))
}

/// Validates the bytes of a cache file.
fn parse(bytes: &[u8], now_unix: u64) -> Loaded {
    let Ok(file) = serde_json::from_slice::<FileRepr>(bytes) else {
        return Loaded {
            entries: Vec::new(),
            notice: Some(Notice::Ignored("it is not a valid cache file".to_owned())),
        };
    };
    if file.version != VERSION {
        return Loaded {
            entries: Vec::new(),
            notice: Some(Notice::Ignored(format!(
                "it has format version {}, and this build reads version {VERSION}",
                file.version
            ))),
        };
    }
    let entries = file
        .entries
        .into_iter()
        .filter_map(|v| validate(v, now_unix))
        .collect();
    Loaded {
        entries: finish(entries),
        notice: None,
    }
}

/// Checks one entry. `None` when it is not usable.
fn validate(value: serde_json::Value, now_unix: u64) -> Option<CacheEntry> {
    let repr: EntryRepr = serde_json::from_value(value).ok()?;
    if repr.last_seen > now_unix.saturating_add(FUTURE_SLACK_SECS)
        || repr.last_seen < now_unix.saturating_sub(RETENTION_SECS)
    {
        return None;
    }
    // An unknown provider is dropped, and the entry stays: the origin is what matters.
    let provider = repr
        .provider
        .and_then(|p| p.parse::<ProviderId>().ok())
        .filter(|p| ProviderId::builtin_ids().contains(p));
    let hint = serde_json::from_value::<Hint>(serde_json::json!({
        "origin": repr.origin,
        "provider": provider,
    }))
    .ok()?;
    Some(CacheEntry {
        hint,
        last_seen_unix: repr.last_seen,
        model_ids: clean_ids(repr.model_ids),
    })
}

/// Sanitizes model ids and applies the per-entry limits.
fn clean_ids(ids: Vec<String>) -> Vec<String> {
    ids.into_iter()
        .map(|id| crate::view::render_safe(&id).trim().to_owned())
        .filter(|id| !id.is_empty() && id.len() <= MAX_ID_BYTES)
        .take(MAX_MODEL_IDS)
        .collect()
}

/// Newest first, one entry per origin (the newest), at most [`MAX_ENTRIES`].
fn finish(mut entries: Vec<CacheEntry>) -> Vec<CacheEntry> {
    entries.sort_by_key(|e| std::cmp::Reverse(e.last_seen_unix));
    let mut seen = std::collections::HashSet::new();
    entries.retain(|e| seen.insert(e.hint.origin().clone()));
    entries.truncate(MAX_ENTRIES);
    entries
}

/// The entries to save after a scan: what this scan `confirmed`, plus the `previous` entries it did
/// not see again that are still inside the retention period.
///
/// A confirmed endpoint replaces the previous entry for the same origin.
#[must_use]
pub fn merge(
    previous: Vec<CacheEntry>,
    confirmed: Vec<CacheEntry>,
    now_unix: u64,
) -> Vec<CacheEntry> {
    let mut all = confirmed;
    all.extend(
        previous
            .into_iter()
            .filter(|e| e.last_seen_unix >= now_unix.saturating_sub(RETENTION_SECS)),
    );
    finish(all)
}

/// Removes the cache file and the last-copied file from `dir`. A file that is not there is fine.
///
/// A symlink with either name is removed itself, never followed.
///
/// # Errors
///
/// Returns the first I/O error other than "not found".
pub fn clear(dir: &Path) -> io::Result<()> {
    let mut first_error = None;
    for name in [FILE, COPIED] {
        match fs::remove_file(dir.join(name)) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => {
                first_error.get_or_insert(e);
            }
        }
    }
    first_error.map_or(Ok(()), Err)
}
