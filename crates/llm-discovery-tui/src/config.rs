//! The app's config directory and `allowed-dirs.json`, the saved "Always" folders (0009, D286, D308, D337).
//!
//! STUB(0009): step 0 freezes the signatures. B1 replaces `load` and `apply`. Until then the store is
//! empty and read-only, and every write fails, so nothing is ever saved.

#![allow(dead_code)] // STUB(0009): used from A2; remove at B1

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

use crate::cache::Platform;
use crate::chat::StoreError;
use crate::chat::ask::GrantAction;

/// The directory name under the platform config directory.
const APP_DIR: &str = "llm-discovery";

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
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredEntry {
    /// The canonical, absolute folder.
    pub path: PathBuf,
    /// What the saved grant allows.
    pub mode: GrantAction,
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
    /// The row for that path before the op, for a compensating `Restore`.
    pub previous: Option<StoredEntry>,
}

/// The saved folders, and what the file allows this run.
#[derive(Debug)]
pub struct AllowStore {
    entries: Vec<StoredEntry>,
    mode: StoreMode,
}

impl AllowStore {
    /// Reads the store in `dir`, failing closed (TRD §3.7). STUB(0009): empty and read-only.
    #[must_use]
    pub fn load(_dir: &Path) -> Self {
        Self {
            entries: Vec::new(),
            mode: StoreMode::ReadOnly("not loaded".to_owned()),
        }
    }

    /// Applies one op to the freshly read file, under the file lock. Blocking: call it only inside
    /// `spawn_blocking`. When `abandoned` is set before the write, nothing is written and `persisted`
    /// is `false`. STUB(0009): always fails.
    ///
    /// # Errors
    ///
    /// A [`StoreError`] when the store is read-only, locked, unsafe or cannot be written.
    pub fn apply(&self, _op: StoreOp, _abandoned: &AtomicBool) -> Result<Applied, StoreError> {
        Err(StoreError::Unavailable)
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
