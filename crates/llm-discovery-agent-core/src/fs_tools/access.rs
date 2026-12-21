//! `FsAccess` and `FsLimits` (TRD 4.3): the shared state of the file tools. B4 writes the protection; the
//! sandbox, the permits and the limits are plain state.

use std::fmt;
use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use tokio::sync::Semaphore;

use super::edit::EditFile;
use super::find::FindFiles;
use super::key::TOOLKIT;
use super::list::ListFiles;
use super::policy::AllowListPolicy;
use super::read::ReadFile;
use super::search_text::SearchText;
use super::write::WriteFile;
use crate::fs_sandbox::{AllowedEntry, CanonicalDir, Sandbox, SandboxBuildError};
use crate::ids::ToolkitName;
use crate::toolkit::Toolkit;

/// The toolkit's one-line description (63 bytes).
const DESCRIPTION: &str = "List, find, read, search and edit files in the allowed folders.";
/// The toolkit's tags: the D173 maximum of eight.
const TAGS: [&str; 8] = [
    "files", "folder", "find", "read", "write", "edit", "grep", "code",
];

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
}

/// The state behind an [`FsAccess`].
struct Inner {
    sandbox: Mutex<Sandbox>,
    limits: FsLimits,
    ask_writes: bool,
    permits: Arc<Semaphore>,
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
            .field("max_concurrent", &self.inner.limits.max_concurrent)
            .finish()
    }
}

impl FsAccess {
    fn with_inner(sandbox: Sandbox, limits: FsLimits, ask_writes: bool) -> Self {
        let permits = Arc::new(Semaphore::new(limits.max_concurrent.max(1)));
        Self {
            inner: Arc::new(Inner {
                sandbox: Mutex::new(sandbox),
                limits,
                ask_writes,
                permits,
            }),
        }
    }

    /// `sandbox` with its grants dropped (`without_grants`).
    #[must_use]
    pub fn new(sandbox: Sandbox) -> Self {
        Self::with_inner(sandbox.without_grants(), FsLimits::default(), false)
    }

    /// Sets the limits.
    #[must_use]
    pub fn with_limits(self, limits: FsLimits) -> Self {
        Self::with_inner(self.sandbox(), limits, self.inner.ask_writes)
    }

    /// Ask before every write, even inside `read_write` entries (D210; default false). An approval switch, so it
    /// lives here and not in `FsLimits` (UX-M8).
    #[must_use]
    pub fn with_ask_writes(self, yes: bool) -> Self {
        Self::with_inner(self.sandbox(), self.inner.limits.clone(), yes)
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
    pub fn protect(&self, dir: &Path) -> Result<(), SandboxBuildError> {
        // STUB(0008): B4 writes the protection. Fail closed: refuse, so a half-landed B4 never fails open (P-SEC-M2).
        // The sandbox's own constructors for this error are private to `fs_sandbox`, so the refusal is made by
        // building a sandbox that cannot be built: a relative protect path (`NotAbsolute`).
        let _ = dir;
        let anchor = self.sandbox().anchor().clone();
        match Sandbox::builder(anchor).protect("not-implemented").build() {
            Err(error) => Err(error),
            // Unreachable: a relative protect path is always refused. Refuse again, by an unresolvable folder.
            Ok(_) => CanonicalDir::new(Path::new("")).map(|_| ()),
        }
    }

    /// The toolkit `fs` with the six tools (`with_requires_policy(true)`). Generic over the agent's context.
    #[must_use]
    #[allow(clippy::expect_used)] // TOOLKIT is a fixed, valid name; a test pins it.
    pub fn toolkit<C: Send + Sync + 'static>(&self) -> Toolkit<C> {
        let name = ToolkitName::new(TOOLKIT).expect("the fs toolkit name is valid");
        let guide = format!(
            "Your working directory is {}. Paths may be relative to it or absolute. \"~\", \"..\" and symbolic links \
             are refused. Files outside the allowed folders need the user's approval, which the tool asks for. \
             Secrets, build and start-up files, and this app's settings are always refused: tell the user instead \
             of trying another path. Read a file before you edit it.",
            self.sandbox().anchor().display()
        );
        Toolkit::new(name, DESCRIPTION)
            .with_tags(TAGS.iter().map(|t| (*t).to_owned()).collect())
            .with_guide(guide)
            .with_requires_policy(true)
            .tool(ListFiles::new(self.clone()))
            .tool(FindFiles::new(self.clone()))
            .tool(SearchText::new(self.clone()))
            .tool(ReadFile::new(self.clone()))
            .tool(WriteFile::new(self.clone()))
            .tool(EditFile::new(self.clone()))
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

        #[test]
        fn a03_protect_stub_fails_closed() {
            let dir = std::env::temp_dir();
            let sandbox = Sandbox::builder(CanonicalDir::new(&dir).unwrap())
                .no_protected_dirs()
                .build()
                .unwrap();
            assert!(FsAccess::new(sandbox).protect(&dir).is_err());
        }

        #[test]
        fn a02_toolkit_name_and_tags_are_valid() {
            assert!(ToolkitName::new(TOOLKIT).is_ok());
            assert_eq!(TAGS.len(), 8);
            assert_eq!(DESCRIPTION.len(), 63);
        }
    }
}
