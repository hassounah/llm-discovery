#![doc = include_str!("../../docs/fs-sandbox.md")]
#![warn(missing_docs)]

use std::io::Read;
#[cfg(unix)]
use std::os::unix::fs::MetadataExt;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

mod build_error;
mod canonical;
mod change;
mod deny;
mod display;
mod error;
mod fold;
mod grant;
mod lexical;
mod message;
mod permit;
mod scan_core;
mod shape;
mod syntax;

#[cfg(target_vendor = "apple")]
mod apple;
#[cfg(any(target_os = "linux", target_os = "android"))]
mod linux;
// On unix the Windows resolver is compiled for its unit tests only: it is written on `std::fs`, so they run there.
#[cfg(any(not(unix), test))]
#[cfg_attr(
    unix,
    allow(
        dead_code,
        reason = "on unix only the unit tests use the portable resolver"
    )
)]
mod portable;
// The delete and move of the portable resolver, with the same reason for the dead code on unix.
#[cfg(any(not(unix), test))]
#[cfg_attr(
    unix,
    allow(
        dead_code,
        reason = "on unix only the unit tests use the portable resolver"
    )
)]
mod portable_change;
#[cfg(unix)]
mod unix;
#[cfg(unix)]
mod unix_change;
#[cfg(unix)]
mod unix_scan;

#[cfg(test)]
mod tests;

#[cfg(not(unix))]
use portable as platform;
#[cfg(unix)]
use unix as platform;
// The delete and move live in their own files, with the same split: the unix build never sees portable code.
#[cfg(not(unix))]
use portable_change as platform_change;
#[cfg(unix)]
use unix_change as platform_change;

pub use build_error::{SandboxBuildError, SandboxBuildErrorKind};
pub use canonical::CanonicalDir;
pub use error::{DenyKind, ErrorClass, SandboxError, SandboxErrorKind};
pub use grant::{Grant, GrantScope};

use error::Op;
use lexical::Want;

/// The comparison form of a name (D138), for the glob of the fs tools: the same fold as the sandbox's own.
#[cfg(feature = "fs-tools")]
pub(crate) fn fold_name(name: &str) -> String {
    fold::fold(name)
}

/// Whether names are compared folded on this platform (macOS and Windows), as the sandbox does for entries.
#[cfg(feature = "fs-tools")]
pub(crate) fn names_fold() -> bool {
    fold::allow_side()
}

/// Whether `text` holds a control, format, separator or invisible character: what the sandbox escapes.
#[cfg(feature = "fs-tools")]
pub(crate) fn has_hidden_char(text: &str) -> bool {
    text.chars().any(display::is_hidden)
}

/// Test hooks for the walkers of `fs_tools` (P-SEC-M4): what the resolver entered and how often `open_dir` ran,
/// on this thread.
#[cfg(all(test, feature = "fs-tools"))]
pub(crate) mod hooks {
    use std::cell::Cell;

    thread_local! {
        static OPEN_DIRS: Cell<usize> = const { Cell::new(0) };
    }

    /// Counts one `SandboxDir::open_dir` call.
    pub(super) fn note_open_dir() {
        OPEN_DIRS.with(|count| count.set(count.get() + 1));
    }

    /// The `SandboxDir::open_dir` calls of this thread since [`reset`].
    pub(crate) fn open_dir_calls() -> usize {
        OPEN_DIRS.with(Cell::get)
    }

    /// The resolver entries of this thread since [`reset`], by site: `resolve` is a path open (D196).
    pub(crate) fn resolver_sites() -> Vec<&'static str> {
        super::canonical::counter::sites()
    }

    /// Zeroes both counters.
    pub(crate) fn reset() {
        OPEN_DIRS.with(|count| count.set(0));
        super::canonical::counter::reset();
    }

    /// Where in a delete or a move a test hook runs (dt11, dt15).
    #[cfg(unix)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(crate) enum At {
        /// In `remove`, after the stat and before the stop check and the unlink.
        BeforeUnlink,
        /// In `rename`, after the scan and the stop check, right before the commit.
        BeforeRename,
        /// In `rename` of a folder, after the scan walked the subtree.
        AfterScan,
    }

    /// What [`on`] returns: the hook runs on this thread until it is dropped.
    #[cfg(unix)]
    #[must_use]
    pub(crate) struct Installed(super::unix::RaceHook);

    /// Runs `hook` on this thread each time a delete or a move reaches `at`, until the result is dropped. A test
    /// installs it from `FsAccess::set_worker_hook_for_test`, so it runs on the worker thread (SP-H1).
    #[cfg(unix)]
    pub(crate) fn on(at: At, mut hook: impl FnMut() + 'static) -> Installed {
        use super::unix::{Point, RaceHook};
        Installed(RaceHook::on(move |point, _| {
            let wanted = match at {
                At::BeforeUnlink => Point::BeforeUnlink,
                At::BeforeRename => Point::BeforeRename,
                At::AfterScan => Point::AfterScan,
            };
            if point == wanted {
                hook();
            }
        }))
    }
}

/// The longest path a model may give, in bytes.
pub const MAX_PATH_BYTES: usize = 4096;
/// The longest single component, in bytes.
pub const MAX_COMPONENT_BYTES: usize = 255;
/// The most components in a path.
pub const MAX_COMPONENTS: usize = 64;
/// The most new folders a single write may create.
pub const MAX_NEW_DIRS: usize = 8;
/// The most bytes one [`Sandbox::write_file`] takes unless [`WriteOptions::with_max_bytes`] says otherwise:
/// 16 MiB. A larger write is refused as `TooLarge` before any folder or temp file is made (B-M4).
pub const MAX_WRITE_BYTES: u64 = 16 * 1024 * 1024;
/// The most entries a [`Sandbox`] holds.
pub const MAX_ENTRIES: usize = 256;
/// The most grants a [`Sandbox`] holds at once. A long session that grants "once" many times reaches it unless the
/// app calls [`Sandbox::without_grants`] at the end of each turn.
pub const MAX_GRANTS: usize = 256;
/// Names [`SandboxDir::entries`] reads before sorting; past it the listing is truncated (D162).
pub const MAX_DIR_NAMES: usize = 100_000;
/// Display strings are capped at this many bytes, middle-elided (D153).
pub const MAX_DISPLAY_BYTES: usize = 256;
/// The most entries the scan of a folder move visits below the source before it refuses with
/// [`TreeTooLarge`](SandboxErrorKind::TreeTooLarge) (D409, D444). A backstop: it bounds the work of one move.
///
/// The cap has three names, and one precedence:
///
/// 1. [`RenameOptions::with_max_tree_entries`]: when it is set, it wins.
/// 2. Without it, a direct caller of [`Sandbox::rename`] gets this constant.
/// 3. The fs tools always set it, from `FsLimits::move_max_tree_entries`, whose default is this constant.
///
/// The cap counts every entry the scan visits below the source (files, folders, links and others), not the
/// source itself. It trips on entry `cap + 1`: with a cap of 3, three entries pass and four fail.
pub const MAX_MOVE_TREE_ENTRIES: usize = 10_000;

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

/// `"read"` and `"read_write"` are the only names of an [`Access`] (D203).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ParseAccessError;

impl std::fmt::Display for ParseAccessError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("expected \"read\" or \"read_write\"")
    }
}

impl std::error::Error for ParseAccessError {}

impl std::str::FromStr for Access {
    type Err = ParseAccessError;

    /// Accepts exactly `read` and `read_write`, the names of [`Access::as_str`] and of the serde form.
    ///
    /// ```
    /// use llm_discovery_agent_core::fs_sandbox::Access;
    ///
    /// assert_eq!("read_write".parse::<Access>(), Ok(Access::ReadWrite));
    /// assert!("Read".parse::<Access>().is_err());
    /// ```
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        match text {
            "read" => Ok(Access::Read),
            "read_write" => Ok(Access::ReadWrite),
            _ => Err(ParseAccessError),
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
    /// Its components, `.` and empty parts dropped.
    lexical: Vec<String>,
    /// The canonical form at `build`: the canonical nearest existing ancestor plus the missing tail.
    canonical: Vec<String>,
    /// Whether the whole path existed at `build`.
    complete: bool,
}

/// One app dir for the protected set: the rule of [`SandboxBuilder::protect`], used by `build` and by
/// [`Sandbox::with_protected`].
fn protect_one(raw: &std::path::Path) -> Result<Protected, SandboxBuildError> {
    let text = raw
        .to_str()
        .ok_or_else(|| SandboxBuildError::new(SandboxBuildErrorKind::NonUtf8, Some(raw)))?;
    let lexical: Vec<String> = canonical::split_components(text)
        .into_iter()
        .filter(|c| *c != ".")
        .map(str::to_owned)
        .collect();
    // `protect` takes an absolute path with no `..`: a `..` could name a dir that the lexical
    // form does not.
    if !raw.is_absolute() {
        return Err(SandboxBuildError::new(
            SandboxBuildErrorKind::NotAbsolute,
            Some(raw),
        ));
    }
    if lexical.iter().any(|c| c == "..") {
        return Err(SandboxBuildError::new(
            SandboxBuildErrorKind::ParentComponent,
            Some(raw),
        ));
    }
    // A root, or a path no prefix of which can be resolved, would protect nothing; failing the build
    // is better than a silent hole (L1).
    // On Windows the root of a drive is `C:` and nothing more.
    if lexical.is_empty()
        || (cfg!(windows) && lexical.len() == 1 && canonical::is_drive(&lexical[0]))
    {
        return Err(SandboxBuildError::new(
            SandboxBuildErrorKind::ProtectRoot,
            Some(raw),
        ));
    }
    let (canonical, complete) = canonical_form(&lexical).ok_or_else(|| {
        SandboxBuildError::new(SandboxBuildErrorKind::ProtectUnresolvable, Some(raw))
    })?;
    Ok(Protected {
        lexical,
        canonical,
        complete,
    })
}

/// The canonical form of the absolute path `lexical` (components): the canonical nearest existing ancestor
/// plus the missing tail, and whether nothing was missing. `None` when no prefix canonicalizes or the form is
/// not UTF-8. It reads the file system only through `probe`, and only for paths the app named.
fn canonical_form(lexical: &[String]) -> Option<(Vec<String>, bool)> {
    for end in (0..=lexical.len()).rev() {
        if let Ok(real) = canonical::probe::real_path(&canonical::join_components(&lexical[..end]))
        {
            let mut form: Vec<String> = canonical::split_components(real.to_str()?)
                .into_iter()
                .map(str::to_owned)
                .collect();
            form.extend(lexical[end..].iter().cloned());
            return Some((form, end == lexical.len()));
        }
    }
    None
}

/// Whether the components `comps` (a dir) are the root of the platform: `/` on unix, a drive on Windows.
fn is_root(comps: &[&str], windows: bool) -> bool {
    comps.len() <= usize::from(windows)
}

/// Why a dir cannot be offered as "always" by the lexical rule (0009 C1). Crate-private and free of `cfg`: the
/// sandbox compiles without the fs tools, which map it to their own `WideRefusal`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LexicalRefusal {
    /// `/` or a drive root.
    Root,
    /// Home itself.
    Home,
    /// A strict ancestor of home.
    AboveHome,
    /// No known home, and the dir is too shallow to tell.
    UnknownHome,
    /// `~/bin`, or below it.
    HomeBin,
    /// In or under a protected, system, secret or auto-run dir.
    Protected,
    /// Unusual characters, or a display cut for length.
    UnusualName,
    /// Not a canonical absolute path.
    #[cfg_attr(not(feature = "fs-tools"), allow(dead_code))]
    NotCanonical,
}

/// The `bin` dir under home as a list of forms for the deny set: a write there puts a program on the user's PATH,
/// so it is an auto-run dir (S-M2). No home gives no form.
fn home_bin(home: Option<&CanonicalDir>) -> Vec<Vec<String>> {
    home.map(|home| {
        let mut form: Vec<String> = home.components().into_iter().map(str::to_owned).collect();
        form.push("bin".to_owned());
        form
    })
    .into_iter()
    .collect()
}

/// Whether a dir may be offered as "always" (the pure part of `always_eligible`): not a root, not home or an
/// ancestor of home, not in or under a system, secret or auto-run dir rule. Protected dirs and unusual names
/// are the caller's check. `windows` selects the root rule of the Windows flavour.
fn eligible_components(comps: &[&str], home: Option<&[&str]>, windows: bool) -> bool {
    if is_root(comps, windows) || deny::is_dir_never_eligible(comps) {
        return false;
    }
    let folded: Vec<String> = comps.iter().map(|c| fold::fold(c)).collect();
    if let Some(home) = home {
        let home: Vec<String> = home.iter().map(|c| fold::fold(c)).collect();
        // The dir is home, or an ancestor of it.
        if home.starts_with(&folded) {
            return false;
        }
    }
    true
}

/// The shared, immutable state of a [`Sandbox`] and its clones.
#[derive(Debug, Clone)]
struct Inner {
    /// Tells a grant which sandbox minted it (PS-L4). Derived sandboxes (`with_entry`) keep it.
    id: u64,
    anchor: CanonicalDir,
    /// At most `MAX_ENTRIES`, longest first. The three vectors are shared slices, so a derived sandbox that does
    /// not change one of them clones a pointer, not the elements.
    entries: Arc<[AllowedEntry]>,
    /// At most `MAX_GRANTS`, with no equal pair.
    grants: Arc<[Grant]>,
    protected: Arc<[Protected]>,
    /// The folded forms of `protected`, built once at `build` and shared with every permit.
    protected_set: Arc<deny::ProtectedSet>,
    home: Option<CanonicalDir>,
    /// Dirs that a move or a delete never touches, nor their ancestors (D408, D441). Set by
    /// [`Sandbox::with_guarded`]; it grants nothing.
    guarded: Arc<[CanonicalDir]>,
    /// The component lists of dirs guarded by path ([`Sandbox::with_guarded_paths`]): the lexical form and, when
    /// some prefix of it resolves, the form with that prefix resolved. A dir that no longer exists still guards
    /// its ancestors and itself.
    guarded_forms: Arc<[Vec<String>]>,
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
    ) -> Result<Sandbox, SandboxBuildError> {
        let dir = CanonicalDir::new(dir)?;
        Sandbox::builder(dir.clone())
            .entry(AllowedEntry::new(dir, access))
            .no_protected_dirs()
            .build()
    }

    /// The protected dirs as the deny check sees them: the lexical form, the canonical form from `build`, and,
    /// while the dir did not exist at `build`, a canonical form recomputed now (D154). The recomputation reads
    /// the file system, but only along paths the app named with `protect`, never along the model's input.
    fn protected_set(&self) -> Arc<deny::ProtectedSet> {
        if self.inner.protected.iter().all(|p| p.complete) {
            return Arc::clone(&self.inner.protected_set);
        }
        let mut forms: Vec<Vec<String>> = Vec::new();
        for protected in self.inner.protected.iter() {
            forms.push(protected.lexical.clone());
            forms.push(protected.canonical.clone());
            if !protected.complete
                && let Some((now, _)) = canonical_form(&protected.lexical)
            {
                forms.push(now);
            }
        }
        Arc::new(deny::ProtectedSet::new(forms).with_auto_run(home_bin(self.inner.home.as_ref())))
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
    /// `EntryReplaced` if the identities differ (D170).
    ///
    /// # Errors
    ///
    /// `EntryDenied` for a dir in or under a deny dir; `TooManyEntries` past [`MAX_ENTRIES`].
    pub fn with_entry(&self, entry: AllowedEntry) -> Result<Sandbox, SandboxBuildError> {
        let at = || Some(entry.dir().path());
        if let Some(kind) = deny::evaluate_dir(&entry.dir().components(), &self.protected_set()) {
            return Err(SandboxBuildError::new(
                SandboxBuildErrorKind::EntryDenied(kind),
                at(),
            ));
        }
        let mut entries = self.inner.entries.to_vec();
        match entries.iter().position(|e| e.dir() == entry.dir()) {
            Some(index) => {
                // A replacement keeps the identity recorded first (D170).
                let old = &entries[index];
                if !old.dir().same_identity(entry.dir()) {
                    return Err(SandboxBuildError::new(
                        SandboxBuildErrorKind::EntryReplaced,
                        at(),
                    ));
                }
                entries[index] = AllowedEntry::new(old.dir().clone(), entry.access());
            }
            None => {
                if entries.len() >= MAX_ENTRIES {
                    return Err(SandboxBuildError::new(
                        SandboxBuildErrorKind::TooManyEntries,
                        at(),
                    ));
                }
                entries.push(entry);
            }
        }
        // Longest dir first, so that the first match is the longest; the sort is stable.
        entries.sort_by_key(|e| std::cmp::Reverse(e.dir().components().len()));
        Ok(self.derived(|inner| inner.entries = Arc::from(entries)))
    }

    /// A sandbox without the entry for `dir`, and without the grants whose dir is `dir` or lies under it: a
    /// revoked folder leaves no grant behind that still opens it (UX-H4).
    #[must_use]
    pub fn without_entry(&self, dir: &CanonicalDir) -> Sandbox {
        let under = dir.components();
        self.derived(|inner| {
            inner.entries = inner
                .entries
                .iter()
                .filter(|e| e.dir() != dir)
                .cloned()
                .collect();
            inner.grants = inner
                .grants
                .iter()
                .filter(|grant| {
                    let comps: Vec<String> = grant
                        .dir()
                        .components()
                        .into_iter()
                        .map(str::to_owned)
                        .collect();
                    !lexical::is_prefix(&under, &comps)
                })
                .cloned()
                .collect();
        })
    }

    /// A copy of this sandbox with `change` applied. It keeps the id, so the grants stay valid. The vectors are
    /// shared slices, so this clones a few pointers and the small fields, not the entries, grants or protected
    /// dirs.
    fn derived(&self, change: impl FnOnce(&mut Inner)) -> Sandbox {
        let mut inner = (*self.inner).clone();
        change(&mut inner);
        Sandbox {
            inner: Arc::new(inner),
        }
    }

    /// A sandbox that also honours `grant` (D152). The grant must come from this sandbox or one of its clones
    /// or derived sandboxes (PS-L4). An equal grant that is already held is not added twice.
    ///
    /// The cost is a copy of the grant list (at most [`MAX_GRANTS`]) and of a few pointers; the entries and the
    /// protected dirs are shared.
    ///
    /// # Errors
    ///
    /// `ForeignGrant` when another sandbox minted `grant`, and `TooManyGrants` past [`MAX_GRANTS`].
    pub fn with_grant(&self, grant: &Grant) -> Result<Sandbox, SandboxBuildError> {
        let at = || Some(grant.dir().path());
        if grant.owner != self.inner.id {
            // No path: the grant of another sandbox is not an input that this sandbox's app chose, and its dir
            // has no part in this error.
            return Err(SandboxBuildError::new(
                SandboxBuildErrorKind::ForeignGrant,
                None,
            ));
        }
        if self.inner.grants.iter().any(|held| held.same_as(grant)) {
            return Ok(self.clone());
        }
        if self.inner.grants.len() >= MAX_GRANTS {
            return Err(SandboxBuildError::new(
                SandboxBuildErrorKind::TooManyGrants,
                at(),
            ));
        }
        let mut grants = self.inner.grants.to_vec();
        grants.push(grant.clone());
        Ok(self.derived(|inner| inner.grants = Arc::from(grants)))
    }

    /// A derived sandbox with one more protected dir (D255), by the rule of [`SandboxBuilder::protect`]: an
    /// absolute path with no `..`, not a root. It keeps every earlier protection, the fixed denies, the entries and
    /// the grants; this sandbox is unchanged. Reading, writing and listing under `dir` are then denied. The
    /// session store's directory is protected this way after build.
    ///
    /// # Errors
    ///
    /// The errors of `protect` at `build`: `NotAbsolute`, `ParentComponent`, `ProtectRoot`, `NonUtf8` and
    /// `ProtectUnresolvable`.
    pub fn with_protected(&self, dir: &std::path::Path) -> Result<Sandbox, SandboxBuildError> {
        let added = protect_one(dir)?;
        let mut protected = self.inner.protected.to_vec();
        // the same dir twice adds nothing: repeated calls must not grow the set
        if !protected
            .iter()
            .any(|p| p.lexical == added.lexical && p.canonical == added.canonical)
        {
            protected.push(added);
        }
        let set = Arc::new(
            deny::ProtectedSet::new(
                protected
                    .iter()
                    .flat_map(|p| [p.lexical.clone(), p.canonical.clone()]),
            )
            .with_auto_run(home_bin(self.inner.home.as_ref())),
        );
        Ok(self.derived(|inner| {
            inner.protected = Arc::from(protected);
            inner.protected_set = set;
        }))
    }

    /// A sandbox with none of the grants of this one: the end of a turn, or a "forget what I allowed".
    #[must_use]
    pub fn without_grants(&self) -> Sandbox {
        self.derived(|inner| inner.grants = Arc::from(Vec::new()))
    }

    /// This sandbox, also refusing (D408) moves and deletes of `dirs` and of their ancestors, as
    /// [`ContainsProtected`](SandboxErrorKind::ContainsProtected). It grants nothing and does not change reads or
    /// writes (D441). The dirs are added to any guarded before, and the entries, the working folder (the anchor)
    /// and home are always guarded, with no call.
    #[must_use]
    pub fn with_guarded<I: IntoIterator<Item = CanonicalDir>>(self, dirs: I) -> Sandbox {
        let mut guarded = self.inner.guarded.to_vec();
        for dir in dirs {
            if !guarded.contains(&dir) {
                guarded.push(dir);
            }
        }
        self.derived(|inner| inner.guarded = Arc::from(guarded))
    }

    /// [`with_guarded`](Self::with_guarded) for dirs known by path only, failing closed (D441, D408): each path
    /// guards its lexical form and, where a prefix of it resolves now, the resolved form too, so a dir that was
    /// removed or cannot be read still guards its ancestors and itself. It reads the file system (one resolution
    /// per path), so a caller on an async task runs it on a blocking one. `None` when a path is not text.
    #[cfg(feature = "fs-tools")]
    pub(crate) fn with_guarded_paths(self, paths: &[std::path::PathBuf]) -> Option<Sandbox> {
        let mut forms = self.inner.guarded_forms.to_vec();
        for path in paths {
            let lexical: Vec<String> = canonical::split_components(path.to_str()?)
                .into_iter()
                .map(str::to_owned)
                .collect();
            if let Some((resolved, _)) = canonical_form(&lexical)
                && !forms.contains(&resolved)
            {
                forms.push(resolved);
            }
            if !forms.contains(&lexical) {
                forms.push(lexical);
            }
        }
        Some(self.derived(|inner| inner.guarded_forms = Arc::from(forms)))
    }

    /// The canonical home dir the eligibility rules use, if one is known (for the fs policy's never-always list).
    #[cfg(feature = "fs-tools")]
    pub(crate) fn home_path(&self) -> Option<std::path::PathBuf> {
        self.inner
            .home
            .as_ref()
            .map(|home| home.path().to_path_buf())
    }

    /// False for `/` and drive roots, home and its ancestors, any dir in or under a system, protected, secret
    /// or auto-run rule, any dir with unusual characters, and any dir whose shown form is cut because the path
    /// is long (a person could not tell which dir it is, UX-M2).
    pub fn always_eligible(&self, dir: &CanonicalDir) -> bool {
        self.eligible_lexical(&dir.components(), dir.has_unusual_chars(), dir.is_elided())
    }

    /// [`always_eligible`](Self::always_eligible) for a canonical absolute **path**, with no I/O (D248): the
    /// same rules (unusual characters, an elided display, the root, home and its ancestors, `~/bin`, the unknown
    /// home rule, the protected set), applied to the text. A seeded grant has a path, not an open dir. A
    /// relative path, a non-UTF-8 path, and a path with a `.` or `..` component give `false`, since they name
    /// no canonical dir. The caller passes the canonical form; a path that is not canonical (a link) is judged
    /// as written.
    pub fn path_always_eligible(&self, dir: &std::path::Path) -> bool {
        let Some((shown, unusual, elided)) = canonical::lexical_facts(dir) else {
            return false;
        };
        self.eligible_lexical(&canonical::split_components(&shown), unusual, elided)
    }

    /// The one rule behind [`always_eligible`](Self::always_eligible) and
    /// [`path_always_eligible`](Self::path_always_eligible), so that the two never drift.
    fn eligible_lexical(&self, comps: &[&str], unusual: bool, elided: bool) -> bool {
        self.refusal_lexical(comps, unusual, elided).is_none()
    }

    /// Why [`eligible_lexical`](Self::eligible_lexical) says no, or `None` when it says yes. The same rule in the
    /// same order, with the reason of the first check that fails. It reads the static helpers
    /// (`is_root`, `deny::is_dir_never_eligible`) and the frozen `eligible_components` is left as it was.
    pub(crate) fn refusal_lexical(
        &self,
        comps: &[&str],
        unusual: bool,
        elided: bool,
    ) -> Option<LexicalRefusal> {
        if unusual || elided {
            return Some(LexicalRefusal::UnusualName);
        }
        let comps = comps.to_vec();
        let home = self.inner.home.as_ref().map(CanonicalDir::components);
        // The frozen helper decides; the reason is read off the same facts, in the helper's own order.
        if !eligible_components(&comps, home.as_deref(), cfg!(windows)) {
            if is_root(&comps, cfg!(windows)) {
                return Some(LexicalRefusal::Root);
            }
            if deny::is_dir_never_eligible(&comps) {
                return Some(LexicalRefusal::Protected);
            }
            if let Some(home) = home.as_deref() {
                let folded: Vec<String> = comps.iter().map(|c| fold::fold(c)).collect();
                let home: Vec<String> = home.iter().map(|c| fold::fold(c)).collect();
                // The dir is home, or an ancestor of it.
                if home.starts_with(&folded) {
                    return Some(if home.len() == folded.len() {
                        LexicalRefusal::Home
                    } else {
                        LexicalRefusal::AboveHome
                    });
                }
            }
            // The helper refused for a reason this function does not know: fail closed.
            return Some(LexicalRefusal::Protected);
        }
        // `~/bin` is on the user's PATH: a file written there runs the next time the user types its name, so it
        // is never offered as "always" (S-M2). `.local/bin` is an auto-run dir rule, checked below.
        if let Some(home) = &home {
            let bin = [home.as_slice(), &["bin"]].concat();
            if comps.len() >= bin.len()
                && comps
                    .iter()
                    .zip(&bin)
                    .all(|(have, want)| lexical::same_name(have, want))
            {
                return Some(LexicalRefusal::HomeBin);
            }
        }
        // With no known home (the default one could not be found), fail closed: a dir that shallow could be
        // home or one of its ancestors (`/home`, `/Users`, `C:\Users\name`).
        if home.is_none() && comps.len() <= 2 + usize::from(cfg!(windows)) {
            return Some(LexicalRefusal::UnknownHome);
        }
        // In or under a protected dir is never eligible; the dir rules above are the static ones.
        deny::evaluate_dir(&comps, &self.protected_set()).map(|_| LexicalRefusal::Protected)
    }

    /// [`refusal_lexical`](Self::refusal_lexical) for a canonical absolute **path**: the reason
    /// [`path_always_eligible`](Self::path_always_eligible) says no.
    #[cfg(feature = "fs-tools")]
    pub(crate) fn path_refusal(&self, dir: &std::path::Path) -> Option<LexicalRefusal> {
        let Some((shown, unusual, elided)) = canonical::lexical_facts(dir) else {
            return Some(LexicalRefusal::NotCanonical);
        };
        self.refusal_lexical(&canonical::split_components(&shown), unusual, elided)
    }

    /// Tool side. Steps 1 to 6 lexical, then the fd steps. Needs `Read`.
    ///
    /// # Errors
    ///
    /// A [`SandboxError`] when the path is refused or cannot be opened.
    pub fn open_file(&self, path: &str) -> Result<SandboxFile, SandboxError> {
        // The front half mints the permit (shape, syntax, deny, entry or grant), then the resolver opens it on
        // fds below the pinned dir, and checks the real path again.
        let front = self.front(path, Want::File)?;
        match platform::resolve(&front.base, &front.rest, How::Read)? {
            Resolved::File(file) => Ok(file),
            _ => Err(SandboxError::path(SandboxErrorKind::Internal)),
        }
    }

    /// Tool side. A directory handle for listing (zero components below the entry are allowed). Needs `Read`.
    ///
    /// # Errors
    ///
    /// A [`SandboxError`] when the path is refused or cannot be opened.
    pub fn open_dir(&self, path: &str) -> Result<SandboxDir, SandboxError> {
        let front = self.front(path, Want::Dir)?;
        match platform::resolve(&front.base, &front.rest, How::Dir)? {
            Resolved::Dir(dir) => Ok(dir),
            _ => Err(SandboxError::path(SandboxErrorKind::Internal)),
        }
    }

    /// Tool side. An atomic create-or-replace. Needs `ReadWrite`.
    ///
    /// # Errors
    ///
    /// A [`SandboxError`] when the path is refused, `contents` is over the write limit (`TooLarge`, checked
    /// before anything is created; [`MAX_WRITE_BYTES`] unless [`WriteOptions::with_max_bytes`] says otherwise),
    /// `Expect` fails, or the write fails.
    pub fn write_file(
        &self,
        path: &str,
        contents: &[u8],
        options: &WriteOptions,
    ) -> Result<WriteReport, SandboxError> {
        let front = self.front(path, Want::Write)?;
        let cap = options.max_bytes.unwrap_or(MAX_WRITE_BYTES);
        if u64::try_from(contents.len()).unwrap_or(u64::MAX) > cap {
            return Err(SandboxError::input(SandboxErrorKind::TooLarge, path));
        }
        platform::write(
            &front.base,
            &front.rest,
            contents,
            options,
            front.grant_new_dirs,
        )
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
    pub fn build(self) -> Result<Sandbox, SandboxBuildError> {
        if self.protect.is_empty() && !self.no_protected {
            return Err(SandboxBuildError::new(
                SandboxBuildErrorKind::ProtectionUnset,
                None,
            ));
        }
        let mut protected = Vec::new();
        for raw in self.protect {
            protected.push(protect_one(&raw)?);
        }
        let home = match self.home {
            Some(dir) => Some(CanonicalDir::new(dir)?),
            None => std::env::home_dir().and_then(|dir| CanonicalDir::new(dir).ok()),
        };
        let protected_set = Arc::new(
            deny::ProtectedSet::new(
                protected
                    .iter()
                    .flat_map(|p| [p.lexical.clone(), p.canonical.clone()]),
            )
            .with_auto_run(home_bin(home.as_ref())),
        );
        let mut sandbox = Sandbox {
            inner: Arc::new(Inner {
                id: next_sandbox_id(),
                anchor: self.anchor,
                entries: Arc::from(Vec::new()),
                grants: Arc::from(Vec::new()),
                protected: Arc::from(protected),
                protected_set,
                home,
                guarded: Arc::from(Vec::new()),
                guarded_forms: Arc::from(Vec::new()),
            }),
        };
        for entry in self.entries {
            sandbox = sandbox.with_entry(entry)?;
        }
        Ok(sandbox)
    }
}

/// The `f6ad1b2` eligibility rule, copied token for token (0009 C1, D348, PS-H3), so that WR01 compares the
/// refactored rule with the one that shipped. It calls only the frozen helpers (`eligible_components` and what it
/// reads), never `refusal_lexical`. Delete it once 0.1.4 is published. Only the unix rows use it.
#[cfg(all(test, unix))]
impl Sandbox {
    /// The `f6ad1b2` body of `path_always_eligible`, calling the legacy rule.
    pub(crate) fn legacy_path_always_eligible(&self, dir: &std::path::Path) -> bool {
        let Some((shown, unusual, elided)) = canonical::lexical_facts(dir) else {
            return false;
        };
        self.legacy_eligible_lexical(&canonical::split_components(&shown), unusual, elided)
    }

    /// The `f6ad1b2` body of `eligible_lexical`.
    pub(crate) fn legacy_eligible_lexical(
        &self,
        comps: &[&str],
        unusual: bool,
        elided: bool,
    ) -> bool {
        if unusual || elided {
            return false;
        }
        let comps = comps.to_vec();
        let home = self.inner.home.as_ref().map(CanonicalDir::components);
        if !eligible_components(&comps, home.as_deref(), cfg!(windows)) {
            return false;
        }
        // `~/bin` is on the user's PATH: a file written there runs the next time the user types its name, so it
        // is never offered as "always" (S-M2). `.local/bin` is an auto-run dir rule, checked below.
        if let Some(home) = &home {
            let bin = [home.as_slice(), &["bin"]].concat();
            if comps.len() >= bin.len()
                && comps
                    .iter()
                    .zip(&bin)
                    .all(|(have, want)| lexical::same_name(have, want))
            {
                return false;
            }
        }
        // With no known home (the default one could not be found), fail closed: a dir that shallow could be
        // home or one of its ancestors (`/home`, `/Users`, `C:\Users\name`).
        if home.is_none() && comps.len() <= 2 + usize::from(cfg!(windows)) {
            return false;
        }
        // In or under a protected dir is never eligible; the dir rules above are the static ones.
        deny::evaluate_dir(&comps, &self.protected_set()).is_none()
    }

    /// The same sandbox with no known home, for the rows that need the unknown-home rule.
    pub(crate) fn without_home(&self) -> Sandbox {
        self.derived(|inner| inner.home = None)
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
    /// What the target is, from lstat at check time.
    target_kind: Option<EntryKind>,
    /// Which check built it: its once grant matches only the same kind of call.
    op: grant::GrantOp,
}

impl Checked {
    /// What the target is, from lstat at check time (racy; a hint for the prompt). `None` when it is missing.
    ///
    /// [`Sandbox::check_remove`] and [`Sandbox::check_move`] set it. [`Sandbox::check`] sets it only from the lstat
    /// its below-entry walk already makes, so `check` gains no syscall; for a path outside every entry it is
    /// `None` (B-M7).
    pub fn target_kind(&self) -> Option<EntryKind> {
        self.target_kind
    }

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
    ///
    /// Inside an entry it is the path relative to the entry; outside, it is the canonical absolute target, so
    /// a person sees where the file really is.
    ///
    /// ```
    /// # #[cfg(unix)] {
    /// use llm_discovery_agent_core::fs_sandbox::{Access, Sandbox};
    ///
    /// let tmp = tempfile::tempdir()?;
    /// std::fs::create_dir(tmp.path().join("src"))?;
    /// let sandbox = Sandbox::for_dir(tmp.path(), Access::Read)?;
    /// let checked = sandbox.check("./src/lib.rs", Access::Read)?;
    /// assert_eq!(checked.display(), "src/lib.rs");
    /// # }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// A link in the prefix of a path outside every entry shows the canonical target, not the name the model
    /// used:
    ///
    /// ```
    /// # #[cfg(unix)] {
    /// use llm_discovery_agent_core::fs_sandbox::{Access, Sandbox, Standing};
    ///
    /// let tmp = tempfile::tempdir()?;
    /// let root = tmp.path().join("root");
    /// let other = tmp.path().join("other");
    /// std::fs::create_dir(&root)?;
    /// std::fs::create_dir(&other)?;
    /// std::os::unix::fs::symlink(&other, tmp.path().join("alias"))?;
    /// let sandbox = Sandbox::for_dir(&root, Access::Read)?;
    /// let input = tmp.path().join("alias").join("notes.txt");
    /// let checked = sandbox.check(input.to_str().unwrap(), Access::Read)?;
    /// assert_eq!(checked.standing(), Standing::Outside);
    /// let real = std::fs::canonicalize(&other)?.join("notes.txt");
    /// assert_eq!(checked.display(), real.to_str().unwrap());
    /// # }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// A hidden character in a name is shown as an escape, never raw:
    ///
    /// ```
    /// # #[cfg(unix)] {
    /// use llm_discovery_agent_core::fs_sandbox::{Access, Sandbox};
    ///
    /// let tmp = tempfile::tempdir()?;
    /// let other = tmp.path().join("other");
    /// std::fs::create_dir(&other)?;
    /// std::fs::create_dir(tmp.path().join("root"))?;
    /// let odd = other.join("a\u{202e}b");
    /// std::fs::write(&odd, b"x")?;
    /// std::os::unix::fs::symlink(&odd, tmp.path().join("l"))?;
    /// let sandbox = Sandbox::for_dir(tmp.path().join("root"), Access::Read)?;
    /// let checked = sandbox.check(tmp.path().join("l").to_str().unwrap(), Access::Read)?;
    /// assert!(checked.display().ends_with("a\\u{202E}b"));
    /// assert!(!checked.display().contains('\u{202e}'));
    /// # }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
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

    /// `Sandbox::always_eligible(dir)`, and also false when `created_dirs() > 0` (D152), when the target is not
    /// directly in [`dir`](Self::dir) (a fallback to an ancestor of an unreadable dir would cover more than the
    /// target, UX-M3), and when [`display`](Self::display) is cut because it is long (UX-M2).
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

/// The policy-side result of [`Sandbox::check_move`]: both halves of a move, checked. Informational: the tool
/// checks again.
#[derive(Debug, Clone)]
pub struct CheckedMove {
    from: Checked,
    to: Checked,
    case_only: bool,
}

impl CheckedMove {
    /// Built by `check_move`.
    pub(crate) fn new(from: Checked, to: Checked, case_only: bool) -> Self {
        Self {
            from,
            to,
            case_only,
        }
    }

    /// The source of the move. Its `need` is `ReadWrite`.
    pub fn source(&self) -> &Checked {
        &self.from
    }

    /// The destination of the move. [`Checked::target_exists`] is false for a case-only rename.
    pub fn destination(&self) -> &Checked {
        &self.to
    }

    /// Whether the two names differ only in letter case and name the same file on a case-folding file system
    /// (D406).
    pub fn case_only(&self) -> bool {
        self.case_only
    }
}

/// Options of [`Sandbox::rename`].
#[non_exhaustive]
#[derive(Debug, Clone, Default)]
pub struct RenameOptions {
    overwrite: bool,
    create_dirs: bool,
    max_tree_entries: Option<usize>,
    stop: Option<Arc<AtomicBool>>,
}

impl RenameOptions {
    /// No overwrite, no new folders, the default cap, no stop flag.
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether an existing file at the destination is replaced. A folder or a link there is never replaced
    /// ([`NotReplaced`](SandboxErrorKind::NotReplaced)).
    #[must_use]
    pub fn with_overwrite(mut self, on: bool) -> Self {
        self.overwrite = on;
        self
    }

    /// Whether missing folders above the destination are made, as in [`WriteOptions::with_create_dirs`]. The new
    /// levels are made before the source is looked at, so a later failure (a missing source, a refused scan, a
    /// stop) leaves them behind; they are empty and the report of a failed move does not list them.
    #[must_use]
    pub fn with_create_dirs(mut self, on: bool) -> Self {
        self.create_dirs = on;
        self
    }

    /// The most entries the scan of a folder move visits. `Some(n)` wins; without this call a direct caller gets
    /// [`MAX_MOVE_TREE_ENTRIES`], which documents the three names of the cap and their precedence (D444).
    #[must_use]
    pub fn with_max_tree_entries(mut self, max: usize) -> Self {
        self.max_tree_entries = Some(max);
        self
    }

    /// A flag the scan polls and the call checks right before the commit. A set flag is
    /// [`Stopped`](SandboxErrorKind::Stopped) and nothing has moved (D431). Without this call there is no
    /// cancellation.
    #[must_use]
    pub fn with_stop(mut self, stop: Arc<AtomicBool>) -> Self {
        self.stop = Some(stop);
        self
    }
}

/// Options of [`Sandbox::remove`].
#[non_exhaustive]
#[derive(Debug, Clone, Default)]
pub struct RemoveOptions {
    stop: Option<Arc<AtomicBool>>,
}

impl RemoveOptions {
    /// No stop flag.
    pub fn new() -> Self {
        Self::default()
    }

    /// A flag that the call checks right before the delete. A set flag is
    /// [`Stopped`](SandboxErrorKind::Stopped) and nothing was deleted (D431). Without this call there is no
    /// cancellation.
    #[must_use]
    pub fn with_stop(mut self, stop: Arc<AtomicBool>) -> Self {
        self.stop = Some(stop);
        self
    }
}

/// Which commit strategy a move used (D445).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommitKind {
    /// A rename that fails if the destination exists (`renameat2` `RENAME_NOREPLACE`, or `renamex_np`
    /// `RENAME_EXCL`).
    NoReplace,
    /// A hard link to the destination, then an unlink of the source (a file system with no no-replace rename).
    LinkUnlink,
    /// A check that the destination is absent, then a plain rename (a file system with neither).
    StatRename,
    /// A plain rename over an existing file, which the call confirmed first.
    Replace,
    /// A plain rename of a case-only change.
    CaseOnly,
}

/// What [`Sandbox::remove`] deleted.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoveReport {
    /// A file, a folder (empty) or a link.
    pub kind: EntryKind,
    /// `st_size` of a file, else 0.
    pub size: u64,
    /// The number of names the file had before the delete; `None` on Windows.
    pub link_count: Option<u64>,
    /// The entry or grant dir the path was below.
    pub base: CanonicalDir,
    /// The path below `base`, escaped, `/` separators.
    pub relative_display: String,
    /// Whether the delete reached stable storage (the fsync of the parent worked).
    pub durable: bool,
}

/// What [`Sandbox::rename`] moved.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenameReport {
    /// What was moved.
    pub kind: EntryKind,
    /// The old size of the file that an overwrite replaced.
    pub replaced: Option<u64>,
    /// Whether the move changed only the letter case of the name.
    pub case_only: bool,
    /// The folders `create_dirs` made.
    pub created_dirs: usize,
    /// The number of names the file had before the move; `None` on Windows.
    pub link_count: Option<u64>,
    /// The entry or grant dir the source was below.
    pub from_base: CanonicalDir,
    /// The source below `from_base`, escaped, `/` separators.
    pub from_display: String,
    /// The entry or grant dir the destination is below.
    pub to_base: CanonicalDir,
    /// The destination below `to_base`, escaped, `/` separators.
    pub to_display: String,
    /// Which strategy committed the move.
    pub commit: CommitKind,
    /// Whether the old name could not be removed after a link: the file then has both names (D402).
    pub both_names_left: bool,
    /// False when either fsync failed, or both names are left (D421).
    pub durable: bool,
}

impl Sandbox {
    /// Policy side, blocking (call it through `spawn_blocking`). The parent of `path` is resolved as
    /// [`check`](Self::check) resolves a dir, and the name itself is lstat'ed and never followed (D414). Needs
    /// `ReadWrite`. It only decides: it asks no one, and the caller owns the approval.
    ///
    /// # Errors
    ///
    /// A [`SandboxError`] when the path is refused.
    pub fn check_remove(&self, path: &str) -> Result<Checked, SandboxError> {
        self.check_remove_impl(path)
    }

    /// Policy side, blocking. Both halves as [`check_remove`](Self::check_remove) (the destination may be
    /// missing), plus the lexical rules of D407 and D408 and the case-only detection (D406). It does **not** walk
    /// a folder's subtree (D409), and it asks no one: the caller owns the approval.
    ///
    /// ```
    /// # #[cfg(unix)] {
    /// use llm_discovery_agent_core::fs_sandbox::{Access, RenameOptions, Sandbox, SandboxErrorKind};
    ///
    /// let tmp = tempfile::tempdir()?;
    /// std::fs::write(tmp.path().join("a.txt"), b"x")?;
    /// let sandbox = Sandbox::for_dir(tmp.path(), Access::ReadWrite)?;
    /// let checked = sandbox.check_move("a.txt", "b.txt", &RenameOptions::new())?;
    /// assert!(!checked.case_only());
    /// assert!(!checked.destination().target_exists());
    /// let error = sandbox
    ///     .check_move("a.txt", "a.txt", &RenameOptions::new())
    ///     .unwrap_err();
    /// assert_eq!(error.kind(), SandboxErrorKind::SamePath);
    /// # }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// A [`SandboxError`] when either path is refused; its text names the side (`from "<input>": ` or
    /// `to "<input>": `).
    pub fn check_move(
        &self,
        from: &str,
        to: &str,
        options: &RenameOptions,
    ) -> Result<CheckedMove, SandboxError> {
        self.check_move_impl(from, to, options)
    }

    /// Tool side. Deletes a file, a symbolic link (the link only) or an empty folder, below a pinned parent fd
    /// (D400). Needs `ReadWrite`.
    ///
    /// This asks no one: a library caller that calls it directly, not through the tools, owns the approval.
    /// Without [`RemoveOptions::with_stop`] there is no cancellation (D431).
    ///
    /// ```
    /// # #[cfg(unix)] {
    /// use llm_discovery_agent_core::fs_sandbox::{Access, RemoveOptions, Sandbox, SandboxErrorKind};
    ///
    /// let tmp = tempfile::tempdir()?;
    /// std::fs::write(tmp.path().join("old.txt"), b"x")?;
    /// let sandbox = Sandbox::for_dir(tmp.path(), Access::ReadWrite)?;
    /// let report = sandbox.remove("old.txt", &RemoveOptions::new())?;
    /// assert_eq!(report.size, 1);
    /// assert!(!tmp.path().join("old.txt").exists());
    /// // A name that is not there is `NotFound`.
    /// let error = sandbox.remove("old.txt", &RemoveOptions::new()).unwrap_err();
    /// assert_eq!(error.kind(), SandboxErrorKind::NotFound);
    /// # }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// A [`SandboxError`]: a refused path, `NotEmpty` for a folder with something in it, `Changed`, `Stopped`,
    /// or `Io`.
    pub fn remove(
        &self,
        path: &str,
        options: &RemoveOptions,
    ) -> Result<RemoveReport, SandboxError> {
        let front = self.front(path, Want::Remove)?;
        platform_change::remove(&front.base, &front.rest, options, &front.guards)
            .map_err(|error| error.with_input(path).with_op(Op::Delete))
    }

    /// Tool side. Renames `from` to `to` on two pinned parent fds (D402 to D409). Needs `ReadWrite` on both.
    ///
    /// This asks no one: a library caller that calls it directly, not through the tools, owns the approval.
    /// Without [`RenameOptions::with_stop`] there is no cancellation (D431).
    ///
    /// ```
    /// # #[cfg(unix)] {
    /// use llm_discovery_agent_core::fs_sandbox::{Access, RenameOptions, Sandbox, SandboxErrorKind};
    ///
    /// let tmp = tempfile::tempdir()?;
    /// std::fs::write(tmp.path().join("a.txt"), b"x")?;
    /// let sandbox = Sandbox::for_dir(tmp.path(), Access::ReadWrite)?;
    /// let report = sandbox.rename("a.txt", "b.txt", &RenameOptions::new())?;
    /// assert_eq!(report.to_display, "b.txt");
    /// assert!(tmp.path().join("b.txt").exists() && !tmp.path().join("a.txt").exists());
    ///
    /// // A name that is not there is refused, and the text names the side.
    /// let error = sandbox
    ///     .rename("missing.txt", "c.txt", &RenameOptions::new())
    ///     .unwrap_err();
    /// assert_eq!(error.kind(), SandboxErrorKind::NotFound);
    ///
    /// // A folder moves after its top levels are checked, so that the move cannot change what is protected.
    /// std::fs::create_dir(tmp.path().join("d"))?;
    /// let report = sandbox.rename("d", "e", &RenameOptions::new())?;
    /// assert_eq!(report.kind, llm_discovery_agent_core::fs_sandbox::EntryKind::Dir);
    /// assert!(tmp.path().join("e").is_dir() && !tmp.path().join("d").exists());
    /// # }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// A [`SandboxError`]: a refused path (its text names the side), `AlreadyExists`, `NotReplaced`,
    /// `CrossDevice`, `IntoItself`, `HoldsDenied`, `TreeTooLarge`, `Changed`, `Stopped`, or `Io`.
    pub fn rename(
        &self,
        from: &str,
        to: &str,
        options: &RenameOptions,
    ) -> Result<RenameReport, SandboxError> {
        let job = self.front_move(from, to)?;
        platform_change::rename(&job, options)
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
    /// `TooManyNewDirs` or `Changed`. Only the resolver tests ask for it: `write` walks to the parent itself.
    #[cfg(test)]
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
    #[cfg(test)]
    Parent,
}

/// A file opened on a held fd, for reading.
#[derive(Debug)]
pub struct SandboxFile {
    file: std::fs::File,
    stamp: FileStamp,
    size: u64,
    base: CanonicalDir,
    /// Relative to `base`, `/` separators, escaped.
    relative_display: String,
    /// The same, unescaped, for error text (which escapes it once).
    raw_relative: String,
}

impl SandboxFile {
    /// Wraps an open file. `raw_relative` is the unescaped relative path.
    fn new(
        file: std::fs::File,
        stamp: FileStamp,
        size: u64,
        base: CanonicalDir,
        raw_relative: String,
    ) -> Self {
        Self {
            file,
            stamp,
            size,
            base,
            relative_display: display::escape_capped(&raw_relative),
            raw_relative,
        }
    }

    /// The entry or grant dir the path resolved in.
    pub fn base(&self) -> &CanonicalDir {
        &self.base
    }

    /// Relative to [`base`](Self::base), `/` separators, escaped.
    pub fn relative_display(&self) -> &str {
        &self.relative_display
    }

    /// `st_size` at open; a hint only.
    pub fn size(&self) -> u64 {
        self.size
    }

    /// How many hard links the file has now, or `None` where the platform does not say (Windows). A read of a
    /// file with more than one link is allowed (pnpm and other stores use them); this lets the caller tell the
    /// user (D207).
    pub fn link_count(&self) -> Option<u64> {
        #[cfg(unix)]
        {
            self.file.metadata().ok().map(|meta| meta.nlink())
        }
        #[cfg(not(unix))]
        {
            None
        }
    }

    /// The stamp taken at open, for `Expect::Unchanged`.
    pub fn stamp(&self) -> FileStamp {
        self.stamp
    }

    /// Reads at most `cap.saturating_add(1)` bytes; `truncated` when the file holds more than `cap` (B-L2).
    ///
    /// This reads from, and moves, the position of the file: a second call goes on where the first stopped. To
    /// read a part of the file at an offset, whatever was read before, use [`read_range`](Self::read_range).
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

    /// Reads at most `len` bytes starting at byte `offset` of the file (UX-M10). `truncated` is true when the
    /// file holds more after the range. A range that starts past the end gives no bytes, and one that crosses
    /// the end gives what is there; neither is an error.
    ///
    /// The offset is absolute: the result does not depend on an earlier [`read_capped`](Self::read_capped) or
    /// `read_range`. On unix a read of a range does not move the position that `read_capped` uses; on Windows it
    /// does (`seek_read`), so do not mix the two on one file there without an offset of your own.
    ///
    /// # Errors
    ///
    /// `Io` when the read fails.
    pub fn read_range(&self, offset: u64, len: usize) -> Result<CappedRead, SandboxError> {
        // One byte more than asked tells whether the file goes on.
        let want = len.saturating_add(1);
        let mut bytes = Vec::new();
        let mut at = offset;
        while bytes.len() < want {
            let mut chunk = vec![0; (want - bytes.len()).min(READ_RANGE_CHUNK)];
            match platform::read_at(&self.file, &mut chunk, at) {
                Ok(0) => break,
                Ok(read) => {
                    bytes.extend_from_slice(&chunk[..read]);
                    at = at.saturating_add(u64::try_from(read).unwrap_or(u64::MAX));
                }
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
                Err(error) => {
                    return Err(SandboxError::io(Op::Read, &self.raw_relative, error));
                }
            }
        }
        let truncated = bytes.len() > len;
        bytes.truncate(len);
        Ok(CappedRead { bytes, truncated })
    }
}

/// The most that one positional read asks for, so that a huge `len` does not allocate at once.
const READ_RANGE_CHUNK: usize = 64 * 1024;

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
    base: CanonicalDir,
    /// Relative to `base`, `/` separators, escaped.
    relative_display: String,
    /// The full folded components, base first, for the deny check on a child.
    full: Vec<String>,
    depth: usize,
}

impl SandboxDir {
    /// The entry or grant dir the path resolved in.
    pub fn base(&self) -> &CanonicalDir {
        &self.base
    }

    /// Relative to [`base`](Self::base), `/` separators, escaped. Empty for the base itself.
    pub fn relative_display(&self) -> &str {
        &self.relative_display
    }

    /// The number of components below the base.
    pub fn depth(&self) -> usize {
        self.depth
    }

    /// Names sorted bytewise, the first `limit` kept, then lstat'ed (D162).
    ///
    /// # Errors
    ///
    /// `Io` when the directory cannot be read.
    pub fn entries(&self, limit: usize) -> Result<Listing, SandboxError> {
        platform::entries(self, limit)
    }

    /// Opens the child directory `name`.
    ///
    /// # Errors
    ///
    /// A [`SandboxError`] when `name` is refused or cannot be opened, and `TooManyComponents` when the child
    /// would be deeper than [`MAX_COMPONENTS`] below the base (D205). A walker also caps its own depth.
    pub fn open_dir(&self, name: &str) -> Result<SandboxDir, SandboxError> {
        #[cfg(all(test, feature = "fs-tools"))]
        hooks::note_open_dir();
        if self.depth + 1 > MAX_COMPONENTS {
            return Err(SandboxError::input(
                SandboxErrorKind::TooManyComponents,
                name,
            ));
        }
        match platform::open_child(self, name, How::Dir)? {
            Resolved::Dir(dir) => Ok(dir),
            _ => Err(SandboxError::path(SandboxErrorKind::Internal)),
        }
    }

    /// Opens the child file `name`.
    ///
    /// # Errors
    ///
    /// A [`SandboxError`] when `name` is refused or cannot be opened.
    pub fn open_file(&self, name: &str) -> Result<SandboxFile, SandboxError> {
        match platform::open_child(self, name, How::Read)? {
            Resolved::File(file) => Ok(file),
            _ => Err(SandboxError::path(SandboxErrorKind::Internal)),
        }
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
    unreadable: bool,
}

impl DirEntry {
    /// `None` for a non-UTF-8 name, which cannot be addressed.
    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    /// Lossy and escaped (D153).
    pub fn display(&self) -> &str {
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

    /// Whether the name could not be looked at (the `lstat` of this one name failed for a reason other than
    /// "gone": permission, an I/O error). The name is kept, with [`EntryKind::Other`] and size 0, so one bad
    /// name never fails the whole listing (B-M6).
    pub fn unreadable(&self) -> bool {
        self.unreadable
    }

    /// Whether a model-facing tool should show this name. It is `false` for a name that a read would deny, a
    /// temp name of this sandbox, a symlink and a non-UTF-8 name (which cannot be addressed), and `true` for
    /// the rest, including a name on [`other_mount`](Self::other_mount) and an [`unreadable`](Self::unreadable)
    /// one, which the tool marks (UX-M5).
    pub fn offer_to_model(&self) -> bool {
        self.denied.is_none()
            && !self.is_temp
            && self.kind != EntryKind::Symlink
            && self.name.is_some()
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
    max_bytes: Option<u64>,
}

impl WriteOptions {
    /// The defaults: no new folders, `Expect::Any`, at most [`MAX_WRITE_BYTES`].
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

    /// The most bytes the write may hold, instead of [`MAX_WRITE_BYTES`]. A larger `contents` is refused as
    /// `TooLarge` before any folder or temp file is made.
    #[must_use]
    pub fn with_max_bytes(mut self, max: u64) -> Self {
        self.max_bytes = Some(max);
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
    pub base: CanonicalDir,
    /// Relative to `base`, `/` separators, escaped.
    pub relative_display: String,
    /// Whether the write reached stable storage as far as the platform can confirm. The file is in place
    /// either way. `false` means a flush failed after the file was committed (the parent folder could not be
    /// synced on unix), so the new content may not survive a crash. It is not an error and nothing was rolled
    /// back. On a volume that cannot sync a folder at all (some network and FUSE file systems) the file's own
    /// sync is all there is to confirm, and `durable` is `true`. On Windows it means the file's `sync_all`
    /// succeeded; there is no parent sync.
    pub durable: bool,
    /// Whether the replaced file had an execute bit, which the new file keeps (D206). `false` for a created file
    /// and on Windows.
    pub executable: bool,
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
