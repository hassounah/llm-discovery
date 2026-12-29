//! The file tools of the chat pane (0009): one [`ToolsHub`] per process, the approver and the grant sink the
//! agent calls, and the book of open asks (TRD §3.2, §3.3, §3.6).
//!
//! - **The hub** owns the live sandbox (one anchor, the allowed folders), the saved-folders store and the op
//!   lock. The op lock is a `std::sync::Mutex` that is taken **only inside `spawn_blocking` closures**: the
//!   save's blocking step and its tail alike, because other holders keep it across file I/O (PS-M5, G3). It is
//!   never held across an `.await`.
//! - **The approver** parks an ask in the [`AskBook`] and waits for the user's answer. It never times out.
//! - **The sink** saves an "Always" folder grant cancel-safely: a dropped save leaves no live entry (D325).

#[cfg(test)]
use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use llm_discovery_agent::fs_sandbox::{
    Access, AllowedEntry, CanonicalDir, Sandbox, SandboxBuildError,
};
use llm_discovery_agent::fs_tools::{FsAccess, entry_of, wide_grant_eligible, wide_grant_refusal};
use llm_discovery_agent::{
    ApprovalDecision, ApprovalRequest, Approver, BoxFuture, Grant, GrantScope, GrantSink,
    GrantSinkError, SinkContext, TurnContext,
};
use tokio::sync::oneshot;
use tokio::task::JoinHandle;

use super::ask::{
    AskAnswer, DirChange, DirEdit, DirLifetime, DirRow, DirStatus, GrantAction, Scope,
};
use super::copy;
use super::task::SafeText;
use super::{ApplyResult, DirsSnapshot, StoreError};
use crate::config::{AllowStore, RowState, StoreOp, StoredEntry};

/// The most allowed folders the hub holds live.
const MAX_ROWS: usize = 64;
/// The most answers that may arrive before their ask is parked (B-M2).
const MAX_EARLY_ANSWERS: usize = 4;

// The reasons a save is refused live in `copy` (they go to the library's `GrantNotSaved` warning, so they
// hold no path).
use super::copy::{
    NO_CONFIG_DIR, SAVE_CHANGED, SAVE_EDITED, SAVE_FAILED, SAVE_NOT_A_FOLDER, SAVE_NOT_ELIGIBLE,
    SAVE_TOO_MANY,
};

/// Locks `mutex`, ignoring poison: a panic in one holder must not stop every later save (B-L7).
fn locked<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The form of a folder the hub's rows, the store and the tombstones use: the display form, so a Windows verbatim
/// `\\?\D:\x` (what `CanonicalDir::path` holds) is `D:\x` (G3d).
fn shown_path(dir: &CanonicalDir) -> PathBuf {
    PathBuf::from(dir.display())
}

/// Whether `dir` is the folder a row or an edit names. A row holds the display form, so it is compared to both
/// forms: on Windows `\\?\D:\x` and `D:\x` are one folder (G3d).
fn is_folder(dir: &CanonicalDir, path: &Path) -> bool {
    dir.path() == path || Path::new(dir.display()) == path
}

/// Whether the folder `path` is `dir` or below it, in either form of `dir`.
fn is_below(path: &Path, dir: &CanonicalDir) -> bool {
    path.starts_with(dir.path()) || path.starts_with(dir.display())
}

const fn access_of(mode: GrantAction) -> Access {
    match mode {
        GrantAction::Read => Access::Read,
        GrantAction::Write => Access::ReadWrite,
    }
}

const fn mode_of(access: Access) -> GrantAction {
    match access {
        Access::ReadWrite => GrantAction::Write,
        // `Access` may grow; an access this build does not know is read-only (the narrower)
        _ => GrantAction::Read,
    }
}

/// The wider of two modes.
const fn widest(a: GrantAction, b: GrantAction) -> GrantAction {
    if matches!(a, GrantAction::Write) || matches!(b, GrantAction::Write) {
        GrantAction::Write
    } else {
        GrantAction::Read
    }
}

/// Whether two folders are the same, or one is below the other, component by component. Related folders share
/// a tombstone (D355).
#[must_use]
pub fn related(a: &Path, b: &Path) -> bool {
    a.starts_with(b) || b.starts_with(a)
}

/// Where a row of the hub came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowSource {
    /// `--allow-dir` or `--allow-dir-read-only`: a floor for this run.
    Cli,
    /// `allowed-dirs.json`.
    Saved,
}

/// What a row is on disk and to the rule, for `/dirs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowStatus {
    /// Live: the sandbox allows it.
    Active,
    /// The folder is gone, or is not a folder.
    Missing,
    /// The folder's canonical form is not the saved path.
    Changed,
    /// The folder cannot carry a wide grant, or there are too many rows.
    Refused,
}

/// One allowed folder the hub knows, live or not.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HubRow {
    /// The folder, canonical when `status` is `Active`.
    pub path: PathBuf,
    /// What it allows.
    pub mode: GrantAction,
    /// Where it came from.
    pub source: RowSource,
    /// Whether it is live.
    pub status: RowStatus,
}

/// What `/dirs` took from a folder in this run (D355).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TombKind {
    /// Removed: no access of any kind may come back through a save.
    Removed,
    /// Lowered to read-only: a `read_write` save is refused, a `read` save goes through.
    Downgraded,
}

#[derive(Debug, Clone)]
struct Tombstone {
    path: PathBuf,
    epoch: u64,
    kind: TombKind,
}

/// The state the op lock guards.
#[derive(Debug, Default)]
struct HubState {
    rows: Vec<HubRow>,
    tombstones: Vec<Tombstone>,
    notes: Vec<String>,
}

impl HubState {
    /// Whether a tombstone newer than `start` is related to `folder` and refuses `access` (D355).
    fn refuses(&self, folder: &Path, access: Access, start: u64) -> bool {
        self.tombstones.iter().any(|t| {
            t.epoch > start
                && related(&t.path, folder)
                && match t.kind {
                    TombKind::Removed => true,
                    TombKind::Downgraded => access == Access::ReadWrite,
                }
        })
    }

    /// The row to put back for `folder` after a save that is being undone: what `/dirs` did since the save
    /// started wins over the row as it was (ID14). A removal of the folder, or of a folder above it, leaves no
    /// row; a downgrade of a related folder leaves the row read-only; otherwise the row as it was.
    fn restore_target(
        &self,
        folder: &Path,
        previous: Option<StoredEntry>,
        start: u64,
    ) -> Option<StoredEntry> {
        let newer = || self.tombstones.iter().filter(|t| t.epoch > start);
        if newer().any(|t| t.kind == TombKind::Removed && folder.starts_with(&t.path)) {
            return None;
        }
        if newer().any(|t| t.kind == TombKind::Downgraded && related(&t.path, folder)) {
            return previous.map(|row| StoredEntry {
                mode: GrantAction::Read,
                ..row
            });
        }
        previous
    }

    fn row_mut(&mut self, path: &Path) -> Option<&mut HubRow> {
        self.rows.iter_mut().find(|r| r.path == path)
    }
}

/// `--allow-dir` and `--allow-dir-read-only`, after `main.rs` canonicalised and checked them (D338).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CliDirs {
    /// One row per canonical folder, in the order given, with the widest mode.
    pub rows: Vec<(PathBuf, GrantAction)>,
    /// One note for each folder given more than once ([`copy::merge_note_for`]).
    pub merged: Vec<String>,
}

#[cfg(test)]
thread_local! {
    /// Runs once on the building thread between the gate and the sandbox loop of [`ToolsHub::build`], so a
    /// test can remove a folder at the one moment the build cannot see it coming.
    static BEFORE_SANDBOX: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
}

#[cfg(test)]
fn run_before_sandbox() {
    if let Some(hook) = BEFORE_SANDBOX.with(|h| h.borrow_mut().take()) {
        hook();
    }
}

#[cfg(test)]
thread_local! {
    /// Runs once inside [`ToolsHub::fence_now`], with the op lock held, after the tombstones are written and
    /// before the epoch is published: the moment a save can read the old epoch (ID27).
    static BEFORE_EPOCH_STORE: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
}

#[cfg(test)]
fn run_before_epoch_store() {
    if let Some(hook) = BEFORE_EPOCH_STORE.with(|h| h.borrow_mut().take()) {
        hook();
    }
}

/// What the hub is built from. [`HubInput::from_env`] fills the folders from the environment.
#[derive(Debug, Clone)]
pub struct HubInput {
    /// The working folder; it becomes the anchor.
    pub cwd: PathBuf,
    /// The command line's folders.
    pub cli: CliDirs,
    /// The home folder, or `None` for the sandbox's own default.
    pub home: Option<PathBuf>,
    /// The config folder (it holds `allowed-dirs.json`), protected from every tool.
    pub config_dir: Option<PathBuf>,
    /// The cache folder, protected from every tool.
    pub cache_dir: Option<PathBuf>,
}

impl HubInput {
    /// The input for this process: the platform's config and cache folders and the user's home.
    #[must_use]
    pub fn from_env(cwd: PathBuf, cli: CliDirs) -> Self {
        Self {
            cwd,
            cli,
            home: std::env::home_dir(),
            config_dir: crate::config::default_dir(),
            cache_dir: crate::cache::default_dir(),
        }
    }
}

/// The ticket of a fence: it ends when the epoch is bumped and the tombstones are written.
pub type FenceFuture = JoinHandle<()>;

/// The one hub of a process: the live sandbox, the saved folders and the state of a `/dirs` apply.
pub struct ToolsHub {
    access: FsAccess,
    anchor: CanonicalDir,
    store: Option<AllowStore>,
    /// The op epoch. Read without the lock when a save starts; written under it.
    epoch: AtomicU64,
    state: Mutex<HubState>,
    applying: Arc<AtomicBool>,
    /// The edits of applies whose live part is not confirmed (G3b, G3c): added when an apply step starts, emptied
    /// when a live part has carried out all of them. Not empty at rest means a lost step: no conversation gets
    /// turns with file tools until an apply carries them out, or a restart. A short lock, never held across I/O.
    pending: Mutex<Vec<DirEdit>>,
    /// How many times the live part of an apply panics, after its change and before it is confirmed.
    #[cfg(test)]
    live_panics: std::sync::atomic::AtomicUsize,
    /// Whether the first-run note has been taken in this process.
    first_run: AtomicBool,
    #[cfg(test)]
    compensations: Mutex<Vec<JoinHandle<()>>>,
    #[cfg(test)]
    after_store: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
    /// Runs inside the blocking step, after the store write and before the abandon re-check.
    #[cfg(test)]
    after_apply: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
}

impl std::fmt::Debug for ToolsHub {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ToolsHub")
            .field("applying", &self.applying())
            .finish_non_exhaustive()
    }
}

/// The sandbox that `main.rs` validates the command line against and the hub is built from (PS-L4): the hub's
/// home, and the config and cache folders protected whether or not they exist yet.
///
/// # Errors
///
/// The sandbox builder's.
pub fn validation_sandbox(
    anchor: CanonicalDir,
    home: Option<PathBuf>,
    config_dir: Option<PathBuf>,
    cache_dir: Option<PathBuf>,
) -> Result<Sandbox, SandboxBuildError> {
    let mut builder = Sandbox::builder(anchor);
    if let Some(home) = home {
        builder = builder.home(home);
    }
    for dir in [config_dir, cache_dir].into_iter().flatten() {
        builder = builder.protect(dir);
    }
    builder.build()
}

/// The flag that gave a folder, as the user typed it, for the error that names it.
const fn flag_of(mode: GrantAction) -> &'static str {
    match mode {
        GrantAction::Read => "--allow-dir-read-only",
        GrantAction::Write => "--allow-dir",
    }
}

/// Checks the command line's folders and returns them canonical (D338, PS-L4). `sandbox` is
/// [`validation_sandbox`]. The first folder that cannot be used gives the text for stderr.
///
/// # Errors
///
/// The user-facing text for a folder that is missing, is a file, or cannot be allowed whole.
pub fn validate_cli_dirs(
    sandbox: &Sandbox,
    read_write: &[PathBuf],
    read_only: &[PathBuf],
) -> Result<CliDirs, String> {
    let mut out = CliDirs::default();
    let all = read_write
        .iter()
        .map(|p| (p, GrantAction::Write))
        .chain(read_only.iter().map(|p| (p, GrantAction::Read)));
    for (arg, mode) in all {
        let typed = SafeText::line(&arg.to_string_lossy());
        let flag = flag_of(mode);
        let canonical = match fs::canonicalize(arg) {
            Ok(path) => path,
            Err(_) => return Err(copy::cli_missing_for(flag, typed.as_str())),
        };
        let dir = match CanonicalDir::new(&canonical) {
            Ok(dir) => dir,
            Err(_) if !canonical.is_dir() => {
                return Err(copy::cli_not_a_folder_for(flag, typed.as_str()));
            }
            Err(_) => return Err(copy::cli_missing_for(flag, typed.as_str())),
        };
        if let Some(why) = wide_grant_refusal(sandbox, dir.path()) {
            return Err(copy::cli_refused_for(flag, typed.as_str(), &why));
        }
        let path = PathBuf::from(dir.display());
        if let Some(seen) = out.rows.iter_mut().find(|(p, _)| *p == path) {
            seen.1 = widest(seen.1, mode);
            let note = copy::merge_note_for(SafeText::path(&path.to_string_lossy()).as_str());
            if !out.merged.contains(&note) {
                out.merged.push(note);
            }
        } else {
            out.rows.push((path, mode));
        }
    }
    Ok(out)
}

/// [`validate_cli_dirs`] against the folders `input` names (its `cli` is not read). With no flag it does
/// nothing. With an unreadable working folder the first flag's folder stands in as the anchor.
///
/// # Errors
///
/// See [`validate_cli_dirs`]; also when no folder can anchor the check.
pub fn validate_with(
    input: &HubInput,
    read_write: &[PathBuf],
    read_only: &[PathBuf],
) -> Result<CliDirs, String> {
    let Some(first) = read_write.first().or_else(|| read_only.first()) else {
        return Ok(CliDirs::default());
    };
    let flag = flag_of(if read_write.is_empty() {
        GrantAction::Read
    } else {
        GrantAction::Write
    });
    let missing = || copy::cli_missing_for(flag, SafeText::line(&first.to_string_lossy()).as_str());
    let anchor = CanonicalDir::new(&input.cwd)
        .or_else(|_| CanonicalDir::new(first))
        .map_err(|_| missing())?;
    let sandbox = validation_sandbox(
        anchor,
        input.home.clone(),
        input.config_dir.clone(),
        input.cache_dir.clone(),
    )
    .map_err(|_| missing())?;
    validate_cli_dirs(&sandbox, read_write, read_only)
}

/// The allow flags of this process, checked against its own home, config and cache folders (D338).
///
/// # Errors
///
/// See [`validate_with`].
pub fn validate_flags(
    cwd: &Path,
    read_write: &[PathBuf],
    read_only: &[PathBuf],
) -> Result<CliDirs, String> {
    validate_with(
        &HubInput::from_env(cwd.to_path_buf(), CliDirs::default()),
        read_write,
        read_only,
    )
}

impl ToolsHub {
    /// Builds the hub, or `None` when tools are off for the whole process: there is no anchor (the working
    /// folder cannot be read and no folder can stand in, D310) or the sandbox cannot be built.
    #[must_use]
    pub fn build(input: HubInput) -> Option<Arc<ToolsHub>> {
        let HubInput {
            cwd,
            cli,
            home,
            config_dir,
            cache_dir,
        } = input;
        let store = config_dir.as_deref().map(AllowStore::load);
        let mut notes = cli.merged.clone();
        if store.is_none() {
            notes.push(NO_CONFIG_DIR.to_owned());
        }
        let cwd_dir = CanonicalDir::new(&cwd).ok();

        // the saved rows as they are on disk now (blocking, but this runs once before the terminal is busy)
        let saved: Vec<(StoredEntry, RowState)> = store
            .as_ref()
            .map(|s| s.entries().iter().map(|e| (e.clone(), e.state())).collect())
            .unwrap_or_default();

        // any folder will do to ask the rule: it does not depend on the anchor
        let probe = cwd_dir.clone().or_else(|| {
            cli.rows
                .iter()
                .map(|(p, _)| p.clone())
                .chain(saved.iter().filter_map(|(_, state)| match state {
                    RowState::Active(p) => Some(p.clone()),
                    _ => None,
                }))
                .find_map(|p| CanonicalDir::new(p).ok())
        })?;
        let gate =
            validation_sandbox(probe, home.clone(), config_dir.clone(), cache_dir.clone()).ok()?;

        let mut rows: Vec<HubRow> = Vec::new();
        let mut add = |path: PathBuf, mode: GrantAction, source: RowSource, status: RowStatus| {
            if let Some(seen) = rows.iter_mut().find(|r| r.path == path) {
                seen.mode = widest(seen.mode, mode);
                if seen.status != RowStatus::Active && status == RowStatus::Active {
                    seen.status = RowStatus::Active;
                }
                return;
            }
            rows.push(HubRow {
                path,
                mode,
                source,
                status,
            });
        };
        // the folders that passed the gate: the sandbox gets these exact values, never a second resolution
        let mut gated: HashMap<PathBuf, CanonicalDir> = HashMap::new();
        for (path, mode) in &cli.rows {
            let status = match CanonicalDir::new(path) {
                Ok(dir) if !is_folder(&dir, path) => RowStatus::Changed,
                Ok(dir) if wide_grant_refusal(&gate, dir.path()).is_none() => {
                    gated.insert(path.clone(), dir);
                    RowStatus::Active
                }
                Ok(_) => RowStatus::Refused,
                Err(_) => RowStatus::Missing,
            };
            add(path.clone(), *mode, RowSource::Cli, status);
        }
        for (entry, state) in &saved {
            let (path, status) = match state {
                RowState::Active(p) => match CanonicalDir::new(p) {
                    Ok(dir) if !is_folder(&dir, p) => (p.clone(), RowStatus::Changed),
                    Ok(dir) if wide_grant_refusal(&gate, dir.path()).is_none() => {
                        gated.insert(p.clone(), dir);
                        (p.clone(), RowStatus::Active)
                    }
                    _ => (p.clone(), RowStatus::Refused),
                },
                RowState::Missing => (entry.path.clone(), RowStatus::Missing),
                RowState::Changed => (entry.path.clone(), RowStatus::Changed),
            };
            add(path, entry.mode, RowSource::Saved, status);
        }
        // at most 64 live rows; the rest wait as refused
        let mut live = 0_usize;
        for row in &mut rows {
            if row.status == RowStatus::Active {
                live += 1;
                if live > MAX_ROWS {
                    row.status = RowStatus::Refused;
                }
            }
        }

        // the anchor: the working folder, never an entry (D309); else the first live folder (D310)
        let anchor = cwd_dir.or_else(|| {
            rows.iter()
                .filter(|r| r.status == RowStatus::Active)
                .find_map(|r| CanonicalDir::new(&r.path).ok())
        })?;
        #[cfg(test)]
        run_before_sandbox();
        let mut sandbox = validation_sandbox(anchor.clone(), home, config_dir, cache_dir).ok()?;
        for row in rows.iter_mut().filter(|r| r.status == RowStatus::Active) {
            // The folder that passed the gate is the one added, and only while the path still resolves to it: a
            // folder swapped for a link since the gate is never added (ID20). One that vanished is skipped and
            // shown as missing; the rest stay on.
            let verdict = match (gated.get(&row.path), CanonicalDir::new(&row.path)) {
                (Some(gate_dir), Ok(now)) if now == *gate_dir => sandbox
                    .with_entry(AllowedEntry::new(gate_dir.clone(), access_of(row.mode)))
                    .map_err(|_| RowStatus::Missing),
                (_, Ok(_)) => Err(RowStatus::Changed),
                (_, Err(_)) => Err(RowStatus::Missing),
            };
            match verdict {
                Ok(built) => sandbox = built,
                Err(status) => row.status = status,
            }
        }
        let access = FsAccess::new(sandbox).with_anchor_asks(true);
        Some(Arc::new(ToolsHub {
            access,
            anchor,
            store,
            epoch: AtomicU64::new(0),
            state: Mutex::new(HubState {
                rows,
                tombstones: Vec::new(),
                notes,
            }),
            applying: Arc::new(AtomicBool::new(false)),
            pending: Mutex::new(Vec::new()),
            #[cfg(test)]
            live_panics: std::sync::atomic::AtomicUsize::new(0),
            first_run: AtomicBool::new(false),
            #[cfg(test)]
            compensations: Mutex::new(Vec::new()),
            #[cfg(test)]
            after_store: Mutex::new(None),
            #[cfg(test)]
            after_apply: Mutex::new(None),
        }))
    }

    /// The shared file-tools access.
    #[must_use]
    pub fn access(&self) -> &FsAccess {
        &self.access
    }

    /// The same hub with delete and move offered, for rows that build agents. The production line opts in at
    /// P4.6; until then a row builds its access like this. It needs the only handle to the hub.
    #[cfg(test)]
    #[must_use]
    pub fn opted_in(mut self: Arc<Self>) -> Arc<Self> {
        // a row that is not the hub's only holder is a bug in the row
        let hub = Arc::get_mut(&mut self).unwrap();
        hub.access = hub.access.clone().with_delete_and_move(true);
        self
    }

    /// The anchor: the working folder, or the folder that stood in for it.
    #[cfg(test)]
    #[must_use]
    pub fn anchor(&self) -> &CanonicalDir {
        &self.anchor
    }

    /// The saved folders' store, or `None` when there is no config folder.
    #[cfg(test)]
    #[must_use]
    pub fn store(&self) -> Option<&AllowStore> {
        self.store.as_ref()
    }

    /// Whether a `/dirs` apply is running. No turn starts while it is (D352).
    #[must_use]
    pub fn applying(&self) -> bool {
        self.applying.load(Ordering::Acquire)
    }

    /// Takes the right to run one apply, or `None` while another guard is held (PS-M1).
    #[must_use]
    pub fn begin_apply(&self) -> Option<ApplyGuard> {
        self.applying
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .ok()
            .map(|_| ApplyGuard {
                flag: Arc::clone(&self.applying),
            })
    }

    /// The op epoch now.
    #[must_use]
    pub fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::SeqCst)
    }

    /// How many folders are live. Reads the sandbox's own short lock, never the op lock, so the loop thread can
    /// call it while a store write is slow (PB-Q3).
    #[must_use]
    pub fn live_folders(&self) -> usize {
        self.access.sandbox().entries().len()
    }

    /// The first-run note (PU-H3, D332), once per process, when no folder is allowed yet. Whether the working
    /// folder can be allowed whole changes the words.
    #[must_use]
    pub fn first_run_note(&self) -> Option<String> {
        let sandbox = self.access.sandbox();
        if !sandbox.entries().is_empty() || self.first_run.swap(true, Ordering::AcqRel) {
            return None;
        }
        let refusal = wide_grant_refusal(&sandbox, self.anchor.path());
        Some(copy::first_run_note(refusal.as_ref()))
    }

    /// The rows of `/dirs`, looked up on disk now. Blocking: call it only inside `spawn_blocking`.
    #[must_use]
    pub fn dirs_snapshot(&self) -> DirsSnapshot {
        let rows = locked(&self.state)
            .rows
            .iter()
            .map(|row| {
                let status = match row.status {
                    RowStatus::Active => match CanonicalDir::new(&row.path) {
                        Ok(dir) if is_folder(&dir, &row.path) => Vec::new(),
                        Ok(_) => vec![DirStatus::Changed],
                        Err(_) => vec![DirStatus::Missing],
                    },
                    RowStatus::Missing => vec![DirStatus::Missing],
                    // not live: the folder is not what it was, or cannot carry the grant
                    RowStatus::Changed | RowStatus::Refused => vec![DirStatus::Changed],
                };
                DirRow {
                    raw: row.path.clone(),
                    path: SafeText::path(&row.path.to_string_lossy()),
                    mode: row.mode,
                    lifetime: match row.source {
                        RowSource::Cli => DirLifetime::Run,
                        RowSource::Saved => DirLifetime::Saved,
                    },
                    status,
                }
            })
            .collect();
        let read_only = match &self.store {
            Some(store) => match store.mode() {
                crate::config::StoreMode::ReadOnly(why) => Some(why.clone()),
                crate::config::StoreMode::Writable => None,
            },
            None => Some(NO_CONFIG_DIR.to_owned()),
        };
        let cwd_refusal = wide_grant_refusal(&self.access.sandbox(), self.anchor.path())
            .map(|why| why.describe());
        DirsSnapshot {
            rows,
            read_only,
            cwd_refusal,
            load_failed: false,
        }
    }

    /// Steps 6 and 7 of a `/dirs` apply (D352): the live change first, under the op lock and with no store
    /// involved, so a removal always takes effect for this run; then one store op per saved row. The fence
    /// (step 1) has already written the tombstones. Blocking: call it only inside `spawn_blocking`.
    #[must_use]
    pub fn apply_blocking(&self, edits: &[DirEdit]) -> ApplyResult {
        // the op lock stays held across the store ops, as before
        let mut state = locked(&self.state);
        // an earlier lost apply's edits are carried out too, store ops included (G3c)
        let edits = self.effective_edits(edits);
        let edits = edits.as_slice();
        let live = self.apply_live(&mut state, edits);
        let LiveApply {
            removed,
            downgraded,
            still_covered,
            mut store_failed,
            live_failed,
        } = live;
        let mut store = Ok(());
        if let Some(file) = &self.store {
            // every edit gets its store op, whatever this hub's rows say: the file is read fresh under its lock, so
            // a row this run did not load (another copy saved it, or a command-line folder was approved Always) is
            // found, and an absent path changes nothing (ID17). A failed op does not stop the rest, except a
            // failure that will repeat for every remaining edit (a held lock, an unsafe or corrupt file): then
            // the rest are not tried, and are listed as failed with the same reason (G3, backend M1). Without
            // this, 64 edits against a held lock file would keep the op lock for about 128 s.
            let mut repeats = false;
            for edit in edits {
                let shown = SafeText::path(&edit.path.to_string_lossy());
                if repeats {
                    if !store_failed.contains(&shown) {
                        store_failed.push(shown);
                    }
                    continue;
                }
                let op = match edit.change {
                    DirChange::Remove => StoreOp::Remove {
                        path: edit.path.clone(),
                    },
                    DirChange::SetMode(mode) => StoreOp::SetMode {
                        path: edit.path.clone(),
                        mode,
                    },
                };
                if let Err(why) = file.apply(op, &AtomicBool::new(false)) {
                    // the first failure is the one the note names; every failed folder is listed
                    store = store.and(Err(why));
                    repeats = matches!(
                        why,
                        StoreError::Locked | StoreError::Unsafe | StoreError::Corrupt
                    );
                    if !store_failed.contains(&shown) {
                        store_failed.push(shown);
                    }
                }
            }
        }
        if live_failed {
            store = store.and(Err(StoreError::Io));
        }
        ApplyResult {
            removed,
            downgraded,
            still_covered,
            store,
            store_failed,
            outcome_unknown: false,
        }
    }

    /// Makes the live part of the next `times` applies panic after its change (tests).
    #[cfg(test)]
    pub fn lose_live_part(&self, times: usize) {
        self.live_panics.store(times, Ordering::SeqCst);
    }

    /// Whether the last apply may not have reached the live hub (a lost step), so a folder the user removed may
    /// still be live. No turn starts with file tools until a later apply confirms the live part, or the app
    /// restarts (G3b).
    #[must_use]
    pub fn live_unconfirmed(&self) -> bool {
        !locked(&self.pending).is_empty()
    }

    /// Records the edits of an apply whose live part is not confirmed. Called when the apply step starts; the
    /// live part empties the list when it has run, so a step that is lost in between leaves its edits here, and
    /// every later apply carries them out too (G3c). An edit for a path that is already pending replaces it.
    pub fn mark_live_unconfirmed(&self, edits: &[DirEdit]) {
        let mut pending = locked(&self.pending);
        *pending = merged_edits(&pending, edits);
    }

    /// The edits to carry out now: the unconfirmed ones first, then `edits`; the newer one wins for a path.
    fn effective_edits(&self, edits: &[DirEdit]) -> Vec<DirEdit> {
        merged_edits(&locked(&self.pending), edits)
    }

    /// The retry after a lost apply step (G3b): the live part again, with no store I/O (removing an entry and
    /// lowering a mode are idempotent). When it runs, the live hub is as the user staged it, so the result is
    /// reported as usual, with the store marked unknown: every folder is listed as not confirmed there.
    /// Blocking: call it only inside `spawn_blocking`.
    #[must_use]
    pub fn retry_apply(&self, edits: &[DirEdit]) -> ApplyResult {
        let edits = self.effective_edits(edits);
        let edits = edits.as_slice();
        let live = self.apply_live(&mut locked(&self.state), edits);
        let mut store_failed = live.store_failed;
        for edit in edits {
            let shown = SafeText::path(&edit.path.to_string_lossy());
            if !store_failed.contains(&shown) {
                store_failed.push(shown);
            }
        }
        ApplyResult {
            removed: live.removed,
            downgraded: live.downgraded,
            still_covered: live.still_covered,
            store: Err(StoreError::Io),
            store_failed,
            outcome_unknown: false,
        }
    }

    /// The live part of an apply, under the op lock and with no store I/O. `edits` must be the effective list
    /// (the pending edits and the new ones). It empties the pending list when all of them are done. Idempotent.
    fn apply_live(&self, state: &mut HubState, edits: &[DirEdit]) -> LiveApply {
        let mut removed = Vec::new();
        let mut downgraded = Vec::new();
        let mut still_covered = Vec::new();
        let mut live_failed = false;
        let mut store_failed: Vec<SafeText> = Vec::new();
        for edit in edits {
            let shown = SafeText::path(&edit.path.to_string_lossy());
            let live = self
                .access
                .sandbox()
                .entries()
                .iter()
                .find(|e| is_folder(e.dir(), &edit.path))
                .map(|e| e.dir().clone());
            match edit.change {
                DirChange::Remove => {
                    if let Some(dir) = &live {
                        self.access.remove_entry(dir);
                    }
                    state.rows.retain(|r| r.path != edit.path);
                    if let Some(wider) = self
                        .access
                        .sandbox()
                        .entries()
                        .iter()
                        .find(|e| is_below(&edit.path, e.dir()))
                    {
                        still_covered.push((shown.clone(), SafeText::path(wider.dir().display())));
                    }
                    removed.push(shown);
                }
                DirChange::SetMode(mode) => {
                    if let Some(dir) = live {
                        // the same folder, so the identity check of the sandbox passes
                        if self
                            .access
                            .add_entry(AllowedEntry::new(dir, access_of(mode)))
                            .is_err()
                        {
                            // fail closed: the sandbox keeps its old mode, so the row keeps it too, and the
                            // apply reports a failure
                            live_failed = true;
                            store_failed.push(shown);
                            continue;
                        }
                    }
                    if let Some(row) = state.row_mut(&edit.path) {
                        row.mode = mode;
                    }
                    if mode == GrantAction::Read {
                        downgraded.push(shown);
                    }
                }
            }
        }
        #[cfg(test)]
        if self
            .live_panics
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1))
            .is_ok()
        {
            panic!("test: the live part was lost after its change"); // copy-exempt
        }
        // the live part is done: a removal holds for this run
        // every pending edit was in `edits`: all are done
        locked(&self.pending).clear();
        LiveApply {
            removed,
            downgraded,
            still_covered,
            store_failed,
            live_failed,
        }
    }

    /// A copy of the hub's rows, live or not. Takes the op lock: call it only inside `spawn_blocking`.
    #[cfg(test)]
    #[must_use]
    pub fn rows(&self) -> Vec<HubRow> {
        locked(&self.state).rows.clone()
    }

    /// The notes the hub holds (a merged folder, a note about the store) and clears them. Takes the op lock:
    /// call it only inside `spawn_blocking`.
    #[must_use]
    pub fn take_notes(&self) -> Vec<String> {
        std::mem::take(&mut locked(&self.state).notes)
    }

    /// Bumps the op epoch and writes a tombstone for every edit, in a `spawn_blocking` (D326, D351). The caller
    /// awaits it before it revokes anything, so a save that started earlier is refused from here on.
    #[must_use]
    pub fn fence(self: &Arc<Self>, edits: Vec<DirEdit>) -> FenceFuture {
        let hub = Arc::clone(self);
        tokio::task::spawn_blocking(move || hub.fence_now(&edits))
    }

    /// The fence itself, under the op lock.
    fn fence_now(&self, edits: &[DirEdit]) {
        let mut state = locked(&self.state);
        // The tombstones are written first and the epoch is published last, so a save that read the old epoch
        // while this ran is older than every tombstone it must honour (ID27).
        let epoch = self.epoch.load(Ordering::SeqCst) + 1;
        for edit in edits {
            let kind = match edit.change {
                DirChange::Remove => TombKind::Removed,
                DirChange::SetMode(GrantAction::Read) => TombKind::Downgraded,
                // an upgrade takes nothing away
                DirChange::SetMode(GrantAction::Write) => continue,
            };
            state.tombstones.push(Tombstone {
                path: edit.path.clone(),
                epoch,
                kind,
            });
        }
        #[cfg(test)]
        run_before_epoch_store();
        self.epoch.store(epoch, Ordering::SeqCst);
    }

    /// Saves an "Always" folder grant. See [`TuiSink`].
    async fn save_always(self: Arc<Self>, grant: Grant) -> Result<(), GrantSinkError> {
        let Some((path, access)) = entry_of(&grant) else {
            return Err(GrantSinkError::new(SAVE_NOT_A_FOLDER));
        };
        let start = self.epoch();
        let abandoned = Arc::new(AtomicBool::new(false));
        // a drop of this future, at any await, tells the blocking step not to persist
        let _abandon = AbandonOnDrop(Arc::clone(&abandoned));
        let hub = Arc::clone(&self);
        let flag = Arc::clone(&abandoned);
        let saved =
            tokio::task::spawn_blocking(move || hub.save_blocking(&path, access, start, &flag))
                .await
                .map_err(|_| GrantSinkError::new(SAVE_FAILED))?
                .map_err(SaveError::into_sink)?;
        #[cfg(test)]
        {
            let hook = locked(&self.after_store).clone();
            if let Some(hook) = hook {
                hook();
            }
        }
        // The tail takes the op lock too, which other holders keep across file I/O and a 2 s lock poll, so it
        // runs in `spawn_blocking` as well (G3, backend M2): a runtime worker never waits on it. `saved` goes
        // with it: if the closure is dropped unrun (the pool is closed), the guard puts the row back. The
        // check and the live change stay in one critical section under the op lock, so the tail is still
        // atomic against the fence. A save dropped while the tail waits is abandoned: no live entry is added.
        let hub = Arc::clone(&self);
        let flag = Arc::clone(&abandoned);
        tokio::task::spawn_blocking(move || hub.save_tail(saved, start, &flag))
            .await
            .map_err(|_| GrantSinkError::new(SAVE_FAILED))?
            .map_err(SaveError::into_sink)
    }

    /// The blocking part of a save, under the op lock (TRD §3.6 step 2).
    fn save_blocking(
        self: &Arc<Self>,
        path: &Path,
        access: Access,
        start: u64,
        abandoned: &AtomicBool,
    ) -> Result<Saved, SaveError> {
        let mut state = locked(&self.state);
        let canonical = CanonicalDir::new(path).map_err(|_| SaveError::Changed)?;
        if Path::new(canonical.display()) != path {
            return Err(SaveError::Changed);
        }
        if !wide_grant_eligible(&self.access.sandbox(), canonical.path()) {
            return Err(SaveError::NotEligible);
        }
        let folder = shown_path(&canonical);
        if state.refuses(&folder, access, start) {
            return Err(SaveError::Edited);
        }
        let store = self
            .store
            .as_ref()
            .ok_or(SaveError::Store(StoreError::Unavailable))?;
        let applied = store
            .apply(
                StoreOp::Upsert {
                    path: folder.clone(),
                    mode: mode_of(access),
                },
                abandoned,
            )
            .map_err(SaveError::Store)?;
        #[cfg(test)]
        {
            let hook = locked(&self.after_apply).clone();
            if let Some(hook) = hook {
                hook();
            }
        }
        // the future was dropped after the row was written: put the row back here, still under the lock
        if applied.wrote && abandoned.load(Ordering::SeqCst) {
            self.undo(&mut state, folder, applied.previous, start);
            return Err(SaveError::Store(StoreError::Abandoned));
        }
        drop(state);
        Ok(Saved {
            hub: Arc::clone(self),
            canonical,
            access,
            persisted: applied.persisted,
            wrote: applied.wrote,
            previous: applied.previous,
            start,
            armed: true,
        })
    }

    /// The tail of a save: re-check, add the live entry, return (TRD §3.6 step 3). Takes the op lock: call it only
    /// inside `spawn_blocking`. `abandoned` is the save future's flag. It is read after the lock is taken, in the
    /// same critical section as the live change, so a future dropped while this waited for the lock adds no entry
    /// and its stored row is put back (G3, backend M2).
    fn save_tail(
        self: &Arc<Self>,
        mut saved: Saved,
        start: u64,
        abandoned: &AtomicBool,
    ) -> Result<(), SaveError> {
        // from here the tail answers for the row itself
        saved.armed = false;
        let mut state = locked(&self.state);
        let folder = shown_path(&saved.canonical);
        let refused = if !saved.persisted || abandoned.load(Ordering::SeqCst) {
            Some(SaveError::Store(StoreError::Abandoned))
        } else if state.refuses(&folder, saved.access, start) {
            Some(SaveError::Edited)
        } else {
            let merged = state
                .rows
                .iter()
                .find(|r| r.path == folder && r.status == RowStatus::Active)
                .map_or(mode_of(saved.access), |r| {
                    widest(r.mode, mode_of(saved.access))
                });
            match self.access.add_entry(AllowedEntry::new(
                saved.canonical.clone(),
                access_of(merged),
            )) {
                Ok(()) => {
                    if let Some(row) = state.row_mut(&folder) {
                        row.mode = merged;
                        row.status = RowStatus::Active;
                    } else {
                        state.rows.push(HubRow {
                            path: folder.clone(),
                            mode: merged,
                            source: RowSource::Saved,
                            status: RowStatus::Active,
                        });
                    }
                    None
                }
                Err(_) => Some(SaveError::TooMany),
            }
        };
        // `compensate` may run its undo inline (a closed pool drops the closure), and that takes the op lock
        drop(state);
        match refused {
            None => Ok(()),
            Some(why) => {
                // an op that wrote nothing is never undone: it could erase another process's change
                if saved.wrote {
                    self.compensate(folder, saved.previous.take(), start);
                }
                Err(why)
            }
        }
    }

    /// Puts the saved row back, in a `spawn_blocking` the save does not wait for (PS-H4). `start` is the save's
    /// epoch: what `/dirs` did since then is honoured ([`HubState::restore_target`]).
    ///
    /// Never call it with `self.state` held: if the pool is closed the undo runs inline, on the caller's thread,
    /// and takes the op lock, which is a `std` mutex and would deadlock.
    fn compensate(self: &Arc<Self>, folder: PathBuf, previous: Option<StoredEntry>, start: u64) {
        let mut undo = Undo {
            hub: Arc::clone(self),
            folder,
            previous,
            start,
            armed: true,
        };
        // if the runtime shuts down before this runs, the closure is dropped and so is `undo`, which runs inline
        let handle = tokio::task::spawn_blocking(move || undo.run());
        #[cfg(test)]
        locked(&self.compensations).push(handle);
        #[cfg(not(test))]
        drop(handle);
    }

    /// The store op that undoes a save, under the op lock. If it fails the hub keeps a note: the row is saved and
    /// will be live at the next start.
    fn undo(
        &self,
        state: &mut HubState,
        folder: PathBuf,
        previous: Option<StoredEntry>,
        start: u64,
    ) {
        let previous = state.restore_target(&folder, previous, start);
        let undone = self.store.as_ref().is_some_and(|store| {
            store
                .apply(
                    StoreOp::Restore {
                        path: folder.clone(),
                        previous,
                    },
                    &AtomicBool::new(false),
                )
                .is_ok()
        });
        if !undone {
            let shown = SafeText::path(&folder.to_string_lossy());
            state.notes.push(format!(
                "{} ({})",
                shown.as_str(),
                copy::status_tag(DirStatus::ActiveAtNextStart)
            ));
        }
    }
}

/// `older` then `newer`, one edit per path: the newer one wins.
fn merged_edits(older: &[DirEdit], newer: &[DirEdit]) -> Vec<DirEdit> {
    older
        .iter()
        .filter(|old| !newer.iter().any(|new| new.path == old.path))
        .chain(newer)
        .cloned()
        .collect()
}

/// What the live part of an apply did, before any store op.
struct LiveApply {
    removed: Vec<SafeText>,
    downgraded: Vec<SafeText>,
    still_covered: Vec<(SafeText, SafeText)>,
    /// Folders whose live change failed.
    store_failed: Vec<SafeText>,
    live_failed: bool,
}

/// What the blocking part of a save leaves for the tail. If it is dropped before the tail takes it, the row it
/// wrote is put back (ID14): a dropped save leaves no saved row behind.
struct Saved {
    hub: Arc<ToolsHub>,
    canonical: CanonicalDir,
    access: Access,
    persisted: bool,
    /// The op changed the file: only then is there anything to put back (security L2).
    wrote: bool,
    previous: Option<StoredEntry>,
    start: u64,
    armed: bool,
}

impl Drop for Saved {
    fn drop(&mut self) {
        if !(self.armed && self.wrote) {
            return;
        }
        let folder = shown_path(&self.canonical);
        let previous = self.previous.take();
        if tokio::runtime::Handle::try_current().is_ok() {
            self.hub.compensate(folder, previous, self.start);
        } else {
            // no runtime to hand the work to (a drop outside the app's runtime): the guard runs it here
            drop(Undo {
                hub: Arc::clone(&self.hub),
                folder,
                previous,
                start: self.start,
                armed: true,
            });
        }
    }
}

/// An undo that is owed: it runs once, either by [`Undo::run`] or, if that never happens (the closure that owns
/// it is dropped unrun when the runtime shuts down), when the guard drops (ID14).
struct Undo {
    hub: Arc<ToolsHub>,
    folder: PathBuf,
    previous: Option<StoredEntry>,
    start: u64,
    armed: bool,
}

impl Undo {
    fn run(&mut self) {
        if !std::mem::replace(&mut self.armed, false) {
            return;
        }
        let mut state = locked(&self.hub.state);
        self.hub.undo(
            &mut state,
            std::mem::take(&mut self.folder),
            self.previous.take(),
            self.start,
        );
    }
}

impl Drop for Undo {
    fn drop(&mut self) {
        self.run();
    }
}

/// Why a save was refused.
#[derive(Debug)]
enum SaveError {
    /// The folder is no longer what was approved.
    Changed,
    /// The folder cannot carry a wide grant.
    NotEligible,
    /// `/dirs` took access away from a related folder while the save waited.
    Edited,
    /// The live sandbox could not hold one more folder.
    TooMany,
    /// The store said no.
    Store(StoreError),
}

impl SaveError {
    fn into_sink(self) -> GrantSinkError {
        GrantSinkError::new(match self {
            Self::Changed => SAVE_CHANGED,
            Self::NotEligible => SAVE_NOT_ELIGIBLE,
            Self::Edited => SAVE_EDITED,
            Self::TooMany => SAVE_TOO_MANY,
            Self::Store(why) => why.reason(),
        })
    }
}

/// Sets the flag when it drops: the future that holds it was cancelled or ended.
struct AbandonOnDrop(Arc<AtomicBool>);

impl Drop for AbandonOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

/// Holds the `applying` flag. Dropping it clears the flag, on every path (PB-H5).
#[derive(Debug)]
pub struct ApplyGuard {
    flag: Arc<AtomicBool>,
}

impl Drop for ApplyGuard {
    fn drop(&mut self) {
        self.flag.store(false, Ordering::Release);
    }
}

/// One place an ask can be.
#[derive(Debug)]
enum Slot {
    /// The approver is waiting for the answer.
    Waiting(oneshot::Sender<AskAnswer>),
    /// The answer came first.
    Answered(AskAnswer),
}

#[derive(Debug, Default)]
struct BookState {
    slots: HashMap<String, Slot>,
    /// The ids of the `Answered` slots, oldest first.
    early: VecDeque<String>,
    closed: bool,
    /// Counts the runs that reopened the book (ID26).
    generation: u64,
}

/// What `decide` finds in the book.
enum Parked {
    Closed,
    Answered(AskAnswer),
    Waiting(oneshot::Receiver<AskAnswer>),
}

#[cfg(test)]
impl Parked {
    fn is_waiting(&self) -> bool {
        matches!(self, Self::Waiting(_))
    }
}

/// The asks that are waiting for an answer, and the answers that came early (D323).
#[derive(Debug, Default)]
pub struct AskBook {
    state: Mutex<BookState>,
}

impl AskBook {
    /// An open, empty book.
    #[must_use]
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Clears the book and opens it, at the start of a turn. The number it returns names this run (ID26).
    pub fn reopen(&self) -> u64 {
        let mut state = locked(&self.state);
        state.slots.clear();
        state.early.clear();
        state.closed = false;
        state.generation += 1;
        state.generation
    }

    /// Clears the book and keeps it as it is, open or closed, at the end of the run `generation`. A later run
    /// has reopened the book since when the numbers differ, and its asks are left alone (ID26).
    pub fn clear(&self, generation: u64) {
        let mut state = locked(&self.state);
        if state.generation != generation {
            return;
        }
        state.slots.clear();
        state.early.clear();
    }

    /// Closes the book: every waiting ask is denied at once and every later ask is denied before it parks.
    pub fn close(&self) {
        let mut state = locked(&self.state);
        state.closed = true;
        state.slots.clear();
        state.early.clear();
    }

    /// Gives `answer` to the ask `id`. A waiting ask gets it; with no ask yet it is kept, at most 4, the
    /// oldest going first; a closed book ignores it.
    pub fn answer(&self, id: &str, answer: AskAnswer) {
        let mut state = locked(&self.state);
        if state.closed {
            return;
        }
        match state.slots.remove(id) {
            Some(Slot::Waiting(tx)) => {
                let _ = tx.send(answer);
            }
            Some(Slot::Answered(_)) | None => {
                state.early.retain(|e| e != id);
                state.slots.insert(id.to_owned(), Slot::Answered(answer));
                state.early.push_back(id.to_owned());
                while state.early.len() > MAX_EARLY_ANSWERS {
                    if let Some(old) = state.early.pop_front() {
                        state.slots.remove(&old);
                    }
                }
            }
        }
    }

    /// The step `decide` takes, in its body and before the future exists (B-M2).
    fn park(&self, id: &str) -> Parked {
        let mut state = locked(&self.state);
        if state.closed {
            return Parked::Closed;
        }
        if let Some(Slot::Answered(answer)) = state.slots.remove(id) {
            state.early.retain(|e| e != id);
            return Parked::Answered(answer);
        }
        let (tx, rx) = oneshot::channel();
        state.slots.insert(id.to_owned(), Slot::Waiting(tx));
        Parked::Waiting(rx)
    }

    /// Removes a waiting slot: the ask was dropped before it was answered.
    fn forget(&self, id: &str) {
        let mut state = locked(&self.state);
        if matches!(state.slots.get(id), Some(Slot::Waiting(_))) {
            state.slots.remove(id);
        }
    }

    /// Whether the book is closed.
    #[cfg(test)]
    #[must_use]
    pub fn is_closed(&self) -> bool {
        locked(&self.state).closed
    }

    /// How many slots the book holds.
    #[cfg(test)]
    #[must_use]
    pub fn len(&self) -> usize {
        locked(&self.state).slots.len()
    }

    /// Whether the book holds nothing.
    #[cfg(test)]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Removes the ask's slot when the `decide` future is dropped.
struct ForgetOnDrop {
    book: Arc<AskBook>,
    id: String,
}

impl Drop for ForgetOnDrop {
    fn drop(&mut self) {
        self.book.forget(&self.id);
    }
}

/// The library's decision for the user's answer (TRD §3.3).
#[must_use]
pub fn decision_of(answer: AskAnswer) -> ApprovalDecision {
    match answer {
        AskAnswer::Scope(Scope::Once) => ApprovalDecision::approve(),
        AskAnswer::Scope(Scope::Turn) => ApprovalDecision::approve_for(GrantScope::Turn),
        AskAnswer::Scope(Scope::Session) => ApprovalDecision::approve_for(GrantScope::Session),
        AskAnswer::Scope(Scope::Always) => ApprovalDecision::approve_for(GrantScope::Always),
        AskAnswer::Deny | AskAnswer::DenyAndStop => ApprovalDecision::deny(copy::DENY_DECLINED),
    }
}

/// Answers every approval from the pane.
#[derive(Debug, Clone)]
pub struct TuiApprover {
    book: Arc<AskBook>,
}

impl TuiApprover {
    /// An approver over `book`.
    #[must_use]
    pub fn new(book: Arc<AskBook>) -> Self {
        Self { book }
    }
}

impl Approver for TuiApprover {
    fn decide<'a>(
        &'a self,
        request: ApprovalRequest,
        _cx: &'a TurnContext<()>,
    ) -> BoxFuture<'a, ApprovalDecision> {
        let id = request.approval_id.as_str().to_owned();
        // parked here, before the future exists: once the library has this call, an answer finds the slot
        match self.book.park(&id) {
            Parked::Closed => Box::pin(async { ApprovalDecision::deny(copy::DENY_CLOSED) }),
            Parked::Answered(answer) => Box::pin(async move { decision_of(answer) }),
            Parked::Waiting(rx) => {
                let guard = ForgetOnDrop {
                    book: Arc::clone(&self.book),
                    id,
                };
                Box::pin(async move {
                    let answer = rx.await;
                    drop(guard);
                    match answer {
                        Ok(answer) => decision_of(answer),
                        Err(_) => ApprovalDecision::deny(copy::DENY_CLOSED),
                    }
                })
            }
        }
    }
}

/// Saves the Session and Always grants the user made (D325).
#[derive(Debug, Clone)]
pub struct TuiSink {
    hub: Arc<ToolsHub>,
}

impl TuiSink {
    /// A sink over `hub`.
    #[must_use]
    pub fn new(hub: Arc<ToolsHub>) -> Self {
        Self { hub }
    }
}

impl TuiSink {
    /// What `save` does, without the library's context (which only the library can make).
    pub async fn save_grant(&self, grant: Grant) -> Result<(), GrantSinkError> {
        match grant.scope() {
            // a Session grant lives in the library's own set; nothing is written
            GrantScope::Session => Ok(()),
            GrantScope::Always => Arc::clone(&self.hub).save_always(grant).await,
            // the library calls the sink for neither; refuse rather than keep what was not asked
            _ => Err(GrantSinkError::new(SAVE_NOT_A_FOLDER)),
        }
    }
}

impl GrantSink for TuiSink {
    fn save<'a>(
        &'a self,
        grant: &'a Grant,
        _cx: &'a SinkContext,
    ) -> BoxFuture<'a, Result<(), GrantSinkError>> {
        Box::pin(self.save_grant(grant.clone()))
    }

    fn revoke<'a>(
        &'a self,
        grant: &'a Grant,
        _cx: &'a SinkContext,
    ) -> BoxFuture<'a, Result<(), GrantSinkError>> {
        Box::pin(self.revoke_grant(grant))
    }
}

impl TuiSink {
    /// What `revoke` does: nothing. A revoke never changes the file or the live entries (D289).
    #[allow(clippy::unused_async)] // the trait's future shape
    pub async fn revoke_grant(&self, _grant: &Grant) -> Result<(), GrantSinkError> {
        Ok(())
    }
}

#[cfg(test)]
mod tests;
