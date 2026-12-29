//! `FsAccess` and `FsLimits` (TRD 4.3): the shared state of the file tools. B4 writes the protection; the
//! sandbox, the permits and the limits are plain state.

use std::collections::HashSet;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use tokio::sync::Semaphore;

use super::delete::DeleteFile;
use super::edit::EditFile;
use super::find::FindFiles;
use super::key::{MANAGE_TOOLKIT, TOOLKIT};
use super::list::ListFiles;
use super::move_file::MoveFile;
use super::policy::AllowListPolicy;
use super::read::ReadFile;
use super::search_text::SearchText;
use super::write::WriteFile;
use crate::fs_sandbox::{
    AllowedEntry, CanonicalDir, MAX_MOVE_TREE_ENTRIES, Sandbox, SandboxBuildError,
};
use crate::ids::ToolkitName;
use crate::toolkit::Toolkit;

/// The toolkit's one-line description (63 bytes).
pub(super) const DESCRIPTION: &str =
    "List, find, read, search and edit files in the allowed folders.";
/// The toolkit's tags: the D173 maximum of eight.
pub(super) const TAGS: [&str; 8] = [
    "files", "folder", "find", "read", "write", "edit", "grep", "code",
];
/// The description of the toolkit `fs_manage` (TRD 4.1): at most 200 bytes.
pub(super) const MANAGE_DESCRIPTION: &str =
    "Delete, move or rename files and folders in the allowed folders.";
/// The tags of the toolkit `fs_manage`.
pub(super) const MANAGE_TAGS: [&str; 6] = ["delete", "remove", "move", "rename", "files", "folder"];
/// The guide of the toolkit `fs_manage`.
pub(super) const MANAGE_GUIDE: &str = "These tools follow the same folder rules as the file tools. A folder is deleted only when it is empty. A move never replaces anything unless overwrite is true, and then only a file.";

/// What the tools may spend (TRD 4.3). Every field is a limit, never a promise.
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::fs_tools::FsLimits;
///
/// let limits = FsLimits::new().with_max_concurrent(2);
/// assert_eq!(limits.max_concurrent, 2);
/// assert_eq!(limits.list_max_visited, 20_000);
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FsLimits {
    /// Tool runs at once (the policy takes no permit, D249): 4.
    pub max_concurrent: usize,
    /// Entries `list_files` visits: 20,000.
    pub list_max_visited: usize,
    /// Open folder handles in one `list_files` call (S-H6, D250): 64.
    pub max_open_dirs: usize,
    /// Entries `find_files` visits (D228): 50,000.
    pub find_max_visited: usize,
    /// Files `search_text` reads: 5,000.
    pub search_text_max_files: usize,
    /// The largest file `search_text` reads: 2 MiB.
    pub search_text_max_file_bytes: u64,
    /// Bytes one `search_text` call reads: 64 MiB.
    pub search_text_max_total_bytes: u64,
    /// Time one call spends matching a regex, checked between windows (D249): 8 s.
    pub regex_time_budget: Duration,
    /// The most bytes `read_file` reads: 8 MiB.
    pub read_max_bytes: usize,
    /// The largest `write_file` content: 256 KiB.
    pub write_max_bytes: u64,
    /// The largest file `edit_file` reads, and the largest result (BE-L1): 2 MiB.
    pub edit_max_file_bytes: u64,
    /// The most bytes of output, under the library's cap of 12,000 with room for the fence: 11,000.
    pub output_bytes: usize,
    /// The time `Sandbox::check` may take in the policy (S-M7, D251): 10 s.
    pub check_timeout: Duration,
    /// The most entries the scan of a folder `move_file` visits below the source (D409, D444): 10,000. The tools
    /// always pass it on, so it wins over the sandbox's own default,
    /// [`MAX_MOVE_TREE_ENTRIES`](crate::fs_sandbox::MAX_MOVE_TREE_ENTRIES), which has the same value.
    pub move_max_tree_entries: usize,
}

impl Default for FsLimits {
    fn default() -> Self {
        Self {
            max_concurrent: 4,
            list_max_visited: 20_000,
            max_open_dirs: 64,
            find_max_visited: 50_000,
            search_text_max_files: 5_000,
            search_text_max_file_bytes: 2 << 20,
            search_text_max_total_bytes: 64 << 20,
            regex_time_budget: Duration::from_secs(8),
            read_max_bytes: 8 << 20,
            write_max_bytes: 256 << 10,
            edit_max_file_bytes: 2 << 20,
            output_bytes: 11_000,
            check_timeout: Duration::from_secs(10),
            move_max_tree_entries: MAX_MOVE_TREE_ENTRIES,
        }
    }
}

impl FsLimits {
    /// The defaults.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets `max_concurrent`.
    #[must_use]
    pub fn with_max_concurrent(mut self, v: usize) -> Self {
        self.max_concurrent = v;
        self
    }

    /// Sets `list_max_visited`.
    #[must_use]
    pub fn with_list_max_visited(mut self, v: usize) -> Self {
        self.list_max_visited = v;
        self
    }

    /// Sets `max_open_dirs`.
    #[must_use]
    pub fn with_max_open_dirs(mut self, v: usize) -> Self {
        self.max_open_dirs = v;
        self
    }

    /// Sets `find_max_visited`.
    #[must_use]
    pub fn with_find_max_visited(mut self, v: usize) -> Self {
        self.find_max_visited = v;
        self
    }

    /// Sets `search_text_max_files`.
    #[must_use]
    pub fn with_search_text_max_files(mut self, v: usize) -> Self {
        self.search_text_max_files = v;
        self
    }

    /// Sets `search_text_max_file_bytes`.
    #[must_use]
    pub fn with_search_text_max_file_bytes(mut self, v: u64) -> Self {
        self.search_text_max_file_bytes = v;
        self
    }

    /// Sets `search_text_max_total_bytes`.
    #[must_use]
    pub fn with_search_text_max_total_bytes(mut self, v: u64) -> Self {
        self.search_text_max_total_bytes = v;
        self
    }

    /// Sets `regex_time_budget`.
    #[must_use]
    pub fn with_regex_time_budget(mut self, v: Duration) -> Self {
        self.regex_time_budget = v;
        self
    }

    /// Sets `read_max_bytes`.
    #[must_use]
    pub fn with_read_max_bytes(mut self, v: usize) -> Self {
        self.read_max_bytes = v;
        self
    }

    /// Sets `write_max_bytes`.
    #[must_use]
    pub fn with_write_max_bytes(mut self, v: u64) -> Self {
        self.write_max_bytes = v;
        self
    }

    /// Sets `edit_max_file_bytes`.
    #[must_use]
    pub fn with_edit_max_file_bytes(mut self, v: u64) -> Self {
        self.edit_max_file_bytes = v;
        self
    }

    /// Sets `output_bytes`.
    #[must_use]
    pub fn with_output_bytes(mut self, v: usize) -> Self {
        self.output_bytes = v;
        self
    }

    /// Sets `check_timeout`.
    #[must_use]
    pub fn with_check_timeout(mut self, v: Duration) -> Self {
        self.check_timeout = v;
        self
    }

    /// Sets `move_max_tree_entries`.
    #[must_use]
    pub fn with_move_max_tree_entries(mut self, v: usize) -> Self {
        self.move_max_tree_entries = v;
        self
    }
}

/// The text of a call refused, reads included, because the session store could not be protected (A27). It names
/// no path.
pub(super) const STORE_UNPROTECTED: &str = "refused: the session store could not be protected";
/// What the turn-start hook says when it cannot protect a location.
const PROTECT_FAILED: &str = "the session store could not be protected";

/// Which session-store locations the install has dealt with.
#[derive(Default, Clone)]
struct Locations {
    /// Protected already: the next turn on the same store costs one set lookup.
    protected: HashSet<PathBuf>,
    /// Could not be protected: every write is refused while any is left.
    failed: HashSet<PathBuf>,
}

/// The state behind an [`FsAccess`].
struct Inner {
    sandbox: Mutex<Sandbox>,
    limits: FsLimits,
    ask_writes: bool,
    /// Name the anchor in an ask on a child of it (D317; default false).
    anchor_asks: bool,
    permits: Arc<Semaphore>,
    locations: Mutex<Locations>,
    /// Set once the obs warning `fs_store_unprotected` was logged.
    warned: AtomicBool,
    /// A hook for the unit rows: `protect` fails (A27).
    #[cfg(test)]
    fail_protect: AtomicBool,
    /// A hook for the unit rows: the policy's `Sandbox::check` blocks for this many milliseconds (A23).
    #[cfg(test)]
    stall_check_ms: std::sync::atomic::AtomicU64,
    /// Whether the toolkit `fs_manage` (`delete_file` and `move_file`) is on (D399).
    delete_and_move: bool,
    /// A hook for the unit rows: what the blocking closure of `delete_file` and `move_file` runs first, on its own
    /// worker thread (SP-H1).
    #[cfg(test)]
    worker_hook: Mutex<Option<WorkerHook>>,
}

/// What a test installs on the worker thread of a delete or a move: it runs on that thread when the closure
/// starts, and what it returns (a `RaceHook` guard, for example) is held until the closure ends.
#[cfg(test)]
pub(crate) type WorkerHook = Arc<dyn Fn() -> Box<dyn std::any::Any> + Send + Sync>;

/// What a worker thread holds while a test hook is installed on it; nothing outside the unit rows.
#[must_use]
pub(super) struct WorkerHookGuard {
    #[cfg(test)]
    _installed: Option<Box<dyn std::any::Any>>,
}

/// The shared state of the file tools: the sandbox, the concurrency permits and the limits. Cheap to clone; one
/// per conversation (or per app). Hand the same `FsAccess` to the toolkit and the policy. Approvals and grants
/// are agent-core's (see [`GrantScope`](crate::GrantScope)): there is no approve call here.
#[derive(Clone)]
pub struct FsAccess {
    inner: Arc<Inner>,
}

impl fmt::Debug for FsAccess {
    /// Counts only, never paths.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FsAccess")
            .field("entries", &self.sandbox().entries().len())
            .field("ask_writes", &self.inner.ask_writes)
            .field("anchor_asks", &self.inner.anchor_asks)
            .field("max_concurrent", &self.inner.limits.max_concurrent)
            .finish()
    }
}

impl FsAccess {
    fn with_inner(
        sandbox: Sandbox,
        limits: FsLimits,
        ask_writes: bool,
        anchor_asks: bool,
        delete_and_move: bool,
        locations: Locations,
        warned: bool,
    ) -> Self {
        let permits = Arc::new(Semaphore::new(limits.max_concurrent.max(1)));
        Self {
            inner: Arc::new(Inner {
                sandbox: Mutex::new(sandbox),
                limits,
                ask_writes,
                anchor_asks,
                delete_and_move,
                permits,
                locations: Mutex::new(locations),
                warned: AtomicBool::new(warned),
                #[cfg(test)]
                fail_protect: AtomicBool::new(false),
                #[cfg(test)]
                stall_check_ms: std::sync::atomic::AtomicU64::new(0),
                #[cfg(test)]
                worker_hook: Mutex::new(None),
            }),
        }
    }

    /// `sandbox` with its grants dropped (`without_grants`).
    #[must_use]
    pub fn new(sandbox: Sandbox) -> Self {
        Self::with_inner(
            sandbox.without_grants(),
            FsLimits::default(),
            false,
            false,
            false,
            Locations::default(),
            false,
        )
    }

    /// The protection state a rebuilt access keeps: the locations dealt with and whether the warning was logged.
    fn carried(&self) -> (Locations, bool) {
        let seen = self
            .inner
            .locations
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        (seen, self.inner.warned.load(Ordering::Relaxed))
    }

    /// Sets the limits. What was protected, and what failed, carries over.
    #[must_use]
    pub fn with_limits(self, limits: FsLimits) -> Self {
        let (seen, warned) = self.carried();
        Self::with_inner(
            self.sandbox(),
            limits,
            self.inner.ask_writes,
            self.inner.anchor_asks,
            self.inner.delete_and_move,
            seen,
            warned,
        )
    }

    /// Ask before every write, even inside `read_write` entries (D210; default false). An approval switch, so it
    /// lives here and not in `FsLimits` (UX-M8).
    #[must_use]
    pub fn with_ask_writes(self, yes: bool) -> Self {
        let (seen, warned) = self.carried();
        Self::with_inner(
            self.sandbox(),
            self.inner.limits.clone(),
            yes,
            self.inner.anchor_asks,
            self.inner.delete_and_move,
            seen,
            warned,
        )
    }

    /// Name the anchor (the working folder) in an ask for a call on a folder below it, so one approval can cover
    /// the whole project (D317; default false).
    #[must_use]
    pub fn with_anchor_asks(self, yes: bool) -> Self {
        let (seen, warned) = self.carried();
        Self::with_inner(
            self.sandbox(),
            self.inner.limits.clone(),
            self.inner.ask_writes,
            yes,
            self.inner.delete_and_move,
            seen,
            warned,
        )
    }

    /// Whether [`with_anchor_asks`](Self::with_anchor_asks) is on.
    #[must_use]
    pub fn anchor_asks(&self) -> bool {
        self.inner.anchor_asks
    }

    /// Adds `delete_file` and `move_file` (toolkit `fs_manage`): `AgentBuilder::fs_tools` also registers
    /// `fs_manage`, and the policy claims the two names. Default `false`, so an app that does not call this sees no
    /// change. Both tools are writes: every call goes through the policy, which asks for a path outside the
    /// allowed folders. A delete or move is asked outside a read+write folder, unless an earlier "this turn", "this
    /// session" or "always" answer to a write or edit covers the folder; it is never asked inside a read+write
    /// folder unless [`with_ask_writes(true)`](Self::with_ask_writes) is on. A move's "this turn" never covers a
    /// delete.
    ///
    /// ```
    /// # #[cfg(unix)] {
    /// use llm_discovery_agent_core::fs_sandbox::{Access, Sandbox};
    /// use llm_discovery_agent_core::fs_tools::FsAccess;
    ///
    /// let tmp = tempfile::tempdir()?;
    /// let sandbox = Sandbox::for_dir(tmp.path(), Access::ReadWrite)?;
    /// let access = FsAccess::new(sandbox);
    /// assert!(!access.delete_and_move());
    /// let access = access.with_delete_and_move(true);
    /// assert!(access.delete_and_move());
    /// // `AgentBuilder::fs_tools(access)` now registers `fs_manage` next to `fs`.
    /// # }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn with_delete_and_move(self, yes: bool) -> Self {
        let (seen, warned) = self.carried();
        Self::with_inner(
            self.sandbox(),
            self.inner.limits.clone(),
            self.inner.ask_writes,
            self.inner.anchor_asks,
            yes,
            seen,
            warned,
        )
    }

    /// Whether [`with_delete_and_move`](Self::with_delete_and_move) is on.
    #[must_use]
    pub fn delete_and_move(&self) -> bool {
        self.inner.delete_and_move
    }

    /// A snapshot of the current sandbox (entries as of now, no grants).
    #[must_use]
    pub fn sandbox(&self) -> Sandbox {
        self.inner
            .sandbox
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Adds an allowed folder to the live sandbox.
    pub fn add_entry(&self, entry: AllowedEntry) -> Result<(), SandboxBuildError> {
        let mut sandbox = self
            .inner
            .sandbox
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        *sandbox = sandbox.with_entry(entry)?;
        Ok(())
    }

    /// Removes an allowed folder from the live sandbox.
    pub fn remove_entry(&self, dir: &CanonicalDir) {
        let mut sandbox = self
            .inner
            .sandbox
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        *sandbox = sandbox.without_entry(dir);
    }

    /// Adds `dir` to the sandbox's protected set (`SandboxBuilder::protect`): every fs tool is denied in it,
    /// whatever the entries and grants. Idempotent. `AgentBuilder::fs_tools` calls it for the session store (D255);
    /// an app with a custom store calls it itself.
    ///
    /// The set accumulates: the live sandbox is read, extended and put back under one lock, so two stores, or a
    /// store and a concurrent `add_entry`, never undo each other.
    ///
    /// # Errors
    ///
    /// The errors of `SandboxBuilder::protect`: a relative path, a `..`, a root, a path that is not UTF-8 or that
    /// cannot be resolved.
    pub fn protect(&self, dir: &Path) -> Result<(), SandboxBuildError> {
        #[cfg(test)]
        if self.inner.fail_protect.load(Ordering::Relaxed) {
            return self.unprotectable();
        }
        let mut sandbox = self
            .inner
            .sandbox
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        *sandbox = sandbox.with_protected(dir)?;
        Ok(())
    }

    /// The refusal the `fail_protect` hook returns. The sandbox's constructors for the error are private, so it is
    /// made by building a sandbox that cannot be built: a relative protect path (`NotAbsolute`).
    #[cfg(test)]
    fn unprotectable(&self) -> Result<(), SandboxBuildError> {
        let anchor = self.sandbox().anchor().clone();
        Sandbox::builder(anchor)
            .protect("not-absolute")
            .build()
            .map(|_| ())
    }

    /// The turn-start hook `AgentBuilder::fs_tools` installs (D255, P-SEC-M2): protects the session store's
    /// location, which costs one set lookup for a store seen before. With no location it logs the obs warning
    /// `fs_store_unprotected` once. A location that cannot be protected is reported as an error, and every write
    /// is refused until a later turn protects it (fail closed).
    pub(crate) fn turn_start_hook(&self) -> crate::agent::TurnStartHook {
        let access = self.clone();
        Arc::new(move |location| access.on_turn_start(location))
    }

    /// The body of the hook.
    fn on_turn_start(&self, location: Option<&Path>) -> Result<(), crate::agent::FsProtectError> {
        let Some(location) = location else {
            self.warn_unprotected();
            return Ok(());
        };
        if self.seen().protected.contains(location) {
            return Ok(());
        }
        // The blocking protect runs with no lock held.
        let done = self.protect(location);
        let mut seen = self.seen();
        match done {
            Ok(()) => {
                seen.failed.remove(location);
                seen.protected.insert(location.to_path_buf());
                Ok(())
            }
            Err(_) => {
                seen.failed.insert(location.to_path_buf());
                drop(seen);
                self.warn_unprotected();
                Err(crate::agent::FsProtectError(PROTECT_FAILED))
            }
        }
    }

    /// The locations state, locked.
    fn seen(&self) -> std::sync::MutexGuard<'_, Locations> {
        self.inner
            .locations
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// Logs `fs_store_unprotected` once per access.
    fn warn_unprotected(&self) {
        if !self.inner.warned.swap(true, Ordering::Relaxed) {
            crate::obs::fs_store_unprotected();
        }
    }

    /// Whether every write is refused because a session store could not be protected.
    pub(crate) fn writes_refused(&self) -> bool {
        !self
            .inner
            .locations
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .failed
            .is_empty()
    }

    /// Makes `protect` fail (or work again), for the unit rows (A27).
    #[cfg(test)]
    pub(crate) fn fail_protect_for_test(&self, on: bool) {
        self.inner.fail_protect.store(on, Ordering::Relaxed);
    }

    /// Makes the policy's `Sandbox::check` block for `ms` milliseconds, for the unit rows (A23).
    #[cfg(test)]
    pub(crate) fn stall_check_for_test(&self, ms: u64) {
        self.inner.stall_check_ms.store(ms, Ordering::Relaxed);
    }

    /// Blocks as the A23 hook says; no-op outside the unit rows.
    pub(super) fn stall_check_hook(&self) {
        #[cfg(test)]
        {
            let ms = self.inner.stall_check_ms.load(Ordering::Relaxed);
            if ms > 0 {
                std::thread::sleep(Duration::from_millis(ms));
            }
        }
    }

    /// The toolkit `fs` with the six tools (`with_requires_policy(true)`). Generic over the agent's context.
    #[must_use]
    #[allow(clippy::expect_used)] // TOOLKIT is a fixed, valid name; a test pins it.
    pub fn toolkit<C: Send + Sync + 'static>(&self) -> Toolkit<C> {
        let name = ToolkitName::new(TOOLKIT).expect("the fs toolkit name is valid");
        let guide = super::guide(self.sandbox().anchor().display());
        Toolkit::new(name, DESCRIPTION)
            .with_tags(TAGS.iter().map(|t| (*t).to_owned()).collect())
            .with_guide(guide)
            .with_requires_policy(true)
            .with_turn_start(self.turn_start_hook())
            .tool(ListFiles::new(self.clone()))
            .tool(FindFiles::new(self.clone()))
            .tool(SearchText::new(self.clone()))
            .tool(ReadFile::new(self.clone()))
            .tool(WriteFile::new(self.clone()))
            .tool(EditFile::new(self.clone()))
    }

    /// The toolkit `fs_manage` with `delete_file` and `move_file` (`with_requires_policy(true)`, the same turn-start
    /// hook as `fs`). It is built whatever [`delete_and_move`](Self::delete_and_move) says: the flag decides
    /// whether `AgentBuilder::fs_tools` registers it and whether the policy serves it.
    #[must_use]
    #[allow(clippy::expect_used)] // MANAGE_TOOLKIT is a fixed, valid name; a test pins it.
    pub fn manage_toolkit<C: Send + Sync + 'static>(&self) -> Toolkit<C> {
        let name = ToolkitName::new(MANAGE_TOOLKIT).expect("the fs_manage toolkit name is valid");
        Toolkit::new(name, MANAGE_DESCRIPTION)
            .with_tags(MANAGE_TAGS.iter().map(|t| (*t).to_owned()).collect())
            .with_guide(MANAGE_GUIDE)
            .with_requires_policy(true)
            .with_turn_start(self.turn_start_hook())
            .tool(DeleteFile::new(self.clone()))
            .tool(MoveFile::new(self.clone()))
    }

    /// Installs the test hook of the worker thread, if a test set one. The blocking closure of `delete_file` and
    /// `move_file` calls this first and holds the guard to its end, so a race hook (a `RaceHook`, for example) lives
    /// on the thread that does the work. Nothing outside the unit rows installs one (SP-H1).
    pub(super) fn worker_hook(&self) -> WorkerHookGuard {
        #[cfg(test)]
        {
            let hook = self
                .inner
                .worker_hook
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clone();
            WorkerHookGuard {
                _installed: hook.map(|hook| hook()),
            }
        }
        #[cfg(not(test))]
        WorkerHookGuard {}
    }

    /// Sets what [`worker_hook`](Self::worker_hook) runs on the worker thread of the next delete or move, for the
    /// unit rows (dt11, dt15). It is test-only and never a feature (SP-M2).
    #[cfg(test)]
    pub(crate) fn set_worker_hook_for_test(
        &self,
        hook: impl Fn() -> Box<dyn std::any::Any> + Send + Sync + 'static,
    ) {
        *self
            .inner
            .worker_hook
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(Arc::new(hook));
    }

    /// The allow-list policy for these tools; other tools go to `AllowAll`.
    #[must_use]
    pub fn policy(&self) -> AllowListPolicy {
        AllowListPolicy::new(self.clone())
    }

    /// The limits.
    pub(crate) fn limits(&self) -> &FsLimits {
        &self.inner.limits
    }

    /// Whether every write asks.
    pub(crate) fn ask_writes(&self) -> bool {
        self.inner.ask_writes
    }

    /// The permits that bound concurrent tool runs.
    pub(crate) fn permits(&self) -> &Arc<Semaphore> {
        &self.inner.permits
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    mod rows {
        use super::*;

        #[test]
        fn a01_limits_defaults() {
            let limits = FsLimits::new();
            assert_eq!(limits.max_concurrent, 4);
            assert_eq!(limits.write_max_bytes, 256 * 1024);
            assert_eq!(limits.output_bytes, 11_000);
            assert_eq!(limits.with_output_bytes(5).output_bytes, 5);
        }

        /// AN12: `with_limits` and `with_ask_writes` keep `anchor_asks`, and `Debug` shows it and no path.
        #[test]
        fn an12_the_builders_keep_anchor_asks_and_debug_shows_no_path() {
            let tmp = tempfile::tempdir().unwrap();
            let sandbox = Sandbox::for_dir(tmp.path(), crate::fs_sandbox::Access::Read).unwrap();
            let plain = FsAccess::new(sandbox);
            assert!(!plain.anchor_asks());
            let on = plain.with_anchor_asks(true);
            assert!(on.anchor_asks());
            assert!(on.clone().with_limits(FsLimits::new()).anchor_asks());
            assert!(on.clone().with_ask_writes(true).anchor_asks());
            assert!(!on.clone().with_anchor_asks(false).anchor_asks());
            let shown = format!("{on:?}");
            assert!(shown.contains("anchor_asks: true"), "{shown}");
            assert!(!shown.contains(tmp.path().to_str().unwrap()), "{shown}");
        }

        #[test]
        fn a02_toolkit_name_and_tags_are_valid() {
            assert!(ToolkitName::new(TOOLKIT).is_ok());
            assert_eq!(TAGS.len(), 8);
            assert_eq!(DESCRIPTION.len(), 63);
        }
    }
}
