//! The two walkers (TRD 4.4.1, 4.7, D196, D227, D250): breadth-first for `list_files`, sorted depth-first for
//! `find_files` and `search_text`. Both run on held [`SandboxDir`]s only: a child is opened with
//! [`SandboxDir::open_dir`], so the child checks, the deny rules and the mount stop of `fs_sandbox` apply on every
//! level, and no path string is ever opened below the root (G06).
//!
//! The walkers are synchronous: a tool runs one on the blocking pool and asks `cancel` before every entry. They
//! only decide what is visited and what is shown; the tools decide how it is printed.
//!
//! Rules both modes share:
//! - every name the listing returns counts as one visit, shown or not, so the visit cap bounds the work;
//! - a denied name and a temp name of the sandbox are never shown, and a denied dir is never descended;
//! - a link is shown and never followed, a non-UTF-8 name is shown (lossy) and never descended, and a dir on
//!   another file system is shown and never descended;
//! - a dir that cannot be opened or read is counted and skipped.

use std::collections::VecDeque;

use super::glob::Glob;
use crate::fs_sandbox::{DirEntry, EntryKind, SandboxDir};

/// What a callback says after an item.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Flow {
    /// Go on.
    Continue,
    /// Stop now: the tool has what it wants (the `limit` is reached, the output is full).
    Stop,
}

/// Why a walk ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum End {
    /// Every reachable name was visited.
    #[default]
    Complete,
    /// The callback said [`Flow::Stop`].
    Stopped,
    /// The visit cap was reached, or a folder had more names than the budget or `MAX_DIR_NAMES` left.
    VisitCap,
    /// `cancel` said so.
    Cancelled,
}

/// What a walk did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(super) struct Summary {
    /// Why it ended.
    pub(super) end: End,
    /// Names visited, shown or not.
    pub(super) visited: usize,
    /// Folders that could not be listed or opened.
    pub(super) unreadable: usize,
    /// Names that are not valid UTF-8 (shown lossy, never opened).
    pub(super) non_utf8: usize,
    /// Folders at the depth cap that were not opened.
    pub(super) depth_capped: usize,
    /// Breadth-first only: a folder was not opened because `max_open_dirs` handles were held.
    pub(super) too_many_open: bool,
    /// The most dir handles held at once, the root included.
    pub(super) peak_open: usize,
}

/// One name the walker shows.
#[derive(Debug)]
pub(super) struct Item<'a> {
    /// The folder that holds it, open: a tool opens a file with `parent.open_file(name)`.
    pub(super) parent: &'a SandboxDir,
    /// The entry as listed (kind, size, marks).
    pub(super) entry: &'a DirEntry,
    /// The path below the root, `/` separated, with the real names: what a glob matches. A name that is not
    /// UTF-8 is its lossy display.
    pub(super) rel: &'a str,
    /// The same, with every name escaped for output.
    pub(super) shown: &'a str,
}

impl Item<'_> {
    /// What the name is.
    pub(super) fn kind(&self) -> EntryKind {
        self.entry.kind()
    }

    /// The name to open, `None` when it is not valid UTF-8.
    pub(super) fn name(&self) -> Option<&str> {
        self.entry.name()
    }
}

/// The settings of the sorted depth-first walk (`find_files`, `search_text`).
#[derive(Debug, Clone, Copy)]
pub(super) struct DepthFirst<'g> {
    /// Folder levels: a name at this depth is shown, and its folder is not opened. At most this many dir handles
    /// are open at once, the root included.
    pub(super) max_depth: usize,
    /// Names visited.
    pub(super) max_visited: usize,
    /// A glob whose leading plain parts keep the walk out of folders that cannot hold a match (F53).
    /// `find_files` and `search_text` pass one. A glob without `/` has no leading parts and prunes nothing, so
    /// the files searched and the answer do not change; only the names visited drop (D388).
    pub(super) prune: Option<&'g Glob>,
}

/// The settings of the breadth-first walk (`list_files`).
#[derive(Debug, Clone, Copy)]
pub(super) struct BreadthFirst {
    /// Folder levels shown.
    pub(super) max_depth: usize,
    /// Names visited.
    pub(super) max_visited: usize,
    /// Dir handles held at once (S-H6, D250). A folder that would pass it is shown and not opened.
    pub(super) max_open_dirs: usize,
}

/// Walks `root` sorted depth-first, pre-order: a folder is shown, then everything in it, then its next sibling.
/// Each folder's names are in the bytewise order of `SandboxDir::entries`, so the same tree gives the same walk and
/// a stop at `limit` is a clean prefix.
pub(super) fn depth_first(
    root: &SandboxDir,
    config: &DepthFirst<'_>,
    cancel: &dyn Fn() -> bool,
    on_item: &mut dyn FnMut(&Item<'_>) -> Flow,
) -> Summary {
    let mut walker = Walker::new(config.max_visited, cancel, on_item);
    walker.dive(root, "", "", 0, config);
    walker.sum
}

/// Walks `root` breadth-first: all names of a folder, then the folders one level down, in the order they were
/// found. At most `max_open_dirs` handles are held: past that, the folders of the level that is open are shown
/// and not opened, and the summary says so.
pub(super) fn breadth_first(
    root: &SandboxDir,
    config: &BreadthFirst,
    cancel: &dyn Fn() -> bool,
    on_item: &mut dyn FnMut(&Item<'_>) -> Flow,
) -> Summary {
    let mut walker = Walker::new(config.max_visited, cancel, on_item);
    let mut queue: VecDeque<Pending> = VecDeque::new();
    let mut go = walker.level(root, "", "", 0, config, &mut queue);
    while go {
        let Some(next) = queue.pop_front() else {
            break;
        };
        go = walker.level(
            &next.dir,
            &next.rel,
            &next.shown,
            next.depth,
            config,
            &mut queue,
        );
    }
    walker.sum
}

/// A folder that was opened and waits for its turn.
struct Pending {
    dir: SandboxDir,
    rel: String,
    shown: String,
    depth: usize,
}

/// What `visit` decided.
enum Step {
    /// End the walk: the summary has the reason.
    Stop,
    /// Go to the next name.
    Next,
    /// A folder to open, with its `rel` and `shown`.
    Descend(String, String),
}

struct Walker<'a> {
    max_visited: usize,
    cancel: &'a dyn Fn() -> bool,
    on_item: &'a mut dyn FnMut(&Item<'_>) -> Flow,
    sum: Summary,
    open: usize,
}

impl<'a> Walker<'a> {
    fn new(
        max_visited: usize,
        cancel: &'a dyn Fn() -> bool,
        on_item: &'a mut dyn FnMut(&Item<'_>) -> Flow,
    ) -> Self {
        #[cfg(test)]
        hooks::reset();
        Self {
            max_visited,
            cancel,
            on_item,
            sum: Summary::default(),
            open: 0,
        }
    }

    /// Lists `dir`, at most the budget that is left (but one name, so a cap is seen).
    fn list(&mut self, dir: &SandboxDir) -> Option<crate::fs_sandbox::Listing> {
        let left = self.max_visited.saturating_sub(self.sum.visited).max(1);
        match dir.entries(left) {
            Ok(listing) => Some(listing),
            Err(_) => {
                self.sum.unreadable += 1;
                None
            }
        }
    }

    /// One name: cancel, the cap, the count, the hidden names, the callback.
    fn visit(&mut self, parent: &SandboxDir, entry: &DirEntry, rel: &str, shown: &str) -> Step {
        if (self.cancel)() {
            self.sum.end = End::Cancelled;
            return Step::Stop;
        }
        if self.sum.visited >= self.max_visited {
            self.sum.end = End::VisitCap;
            return Step::Stop;
        }
        self.sum.visited += 1;
        #[cfg(test)]
        hooks::note_visit();
        // Hidden names count as visited and are never shown, nor descended (`!offer_to_model()` minus the marked
        // links and non-UTF-8 names).
        if entry.is_temp() || entry.denied().is_some() {
            return Step::Next;
        }
        if entry.name().is_none() {
            self.sum.non_utf8 += 1;
        }
        let part = entry.name().unwrap_or_else(|| entry.display());
        let child_rel = join(rel, part);
        let child_shown = join(shown, entry.display());
        let item = Item {
            parent,
            entry,
            rel: &child_rel,
            shown: &child_shown,
        };
        if (self.on_item)(&item) == Flow::Stop {
            self.sum.end = End::Stopped;
            return Step::Stop;
        }
        let descends =
            entry.kind() == EntryKind::Dir && entry.name().is_some() && !entry.other_mount();
        if descends {
            Step::Descend(child_rel, child_shown)
        } else {
            Step::Next
        }
    }

    /// The depth-first body for one folder. Returns `false` when the walk is over.
    fn dive(
        &mut self,
        dir: &SandboxDir,
        rel: &str,
        shown: &str,
        depth: usize,
        config: &DepthFirst<'_>,
    ) -> bool {
        self.open += 1;
        self.sum.peak_open = self.sum.peak_open.max(self.open);
        let go = self.dive_inner(dir, rel, shown, depth, config);
        self.open -= 1;
        go
    }

    fn dive_inner(
        &mut self,
        dir: &SandboxDir,
        rel: &str,
        shown: &str,
        depth: usize,
        config: &DepthFirst<'_>,
    ) -> bool {
        let Some(listing) = self.list(dir) else {
            return true;
        };
        for entry in &listing.entries {
            match self.visit(dir, entry, rel, shown) {
                Step::Stop => return false,
                Step::Next => {}
                Step::Descend(child_rel, child_shown) => {
                    if depth + 1 >= config.max_depth {
                        self.sum.depth_capped += 1;
                        continue;
                    }
                    if config
                        .prune
                        .is_some_and(|glob| !glob.may_match_under(&child_rel))
                    {
                        continue;
                    }
                    let Some(name) = entry.name() else {
                        continue;
                    };
                    match dir.open_dir(name) {
                        Ok(child) => {
                            if !self.dive(&child, &child_rel, &child_shown, depth + 1, config) {
                                return false;
                            }
                        }
                        Err(_) => self.sum.unreadable += 1,
                    }
                }
            }
        }
        if listing.truncated {
            self.sum.end = End::VisitCap;
            return false;
        }
        true
    }

    /// The breadth-first body for one folder: shows its names and opens the folders below, up to the handle cap.
    fn level(
        &mut self,
        dir: &SandboxDir,
        rel: &str,
        shown: &str,
        depth: usize,
        config: &BreadthFirst,
        queue: &mut VecDeque<Pending>,
    ) -> bool {
        // Held now: the root (the caller keeps it open for the whole walk), this folder when it is not the root,
        // and every folder that waits.
        let base = if depth == 0 { 1 } else { 2 };
        self.sum.peak_open = self.sum.peak_open.max(queue.len() + base);
        let Some(listing) = self.list(dir) else {
            return true;
        };
        for entry in &listing.entries {
            match self.visit(dir, entry, rel, shown) {
                Step::Stop => return false,
                Step::Next => {}
                Step::Descend(child_rel, child_shown) => {
                    if depth + 1 >= config.max_depth {
                        self.sum.depth_capped += 1;
                        continue;
                    }
                    // Those held now, and the one to open.
                    if queue.len() + base + 1 > config.max_open_dirs {
                        self.sum.too_many_open = true;
                        continue;
                    }
                    let Some(name) = entry.name() else {
                        continue;
                    };
                    match dir.open_dir(name) {
                        Ok(child) => {
                            queue.push_back(Pending {
                                dir: child,
                                rel: child_rel,
                                shown: child_shown,
                                depth: depth + 1,
                            });
                            self.sum.peak_open = self.sum.peak_open.max(queue.len() + base);
                        }
                        Err(_) => self.sum.unreadable += 1,
                    }
                }
            }
        }
        if listing.truncated {
            self.sum.end = End::VisitCap;
            return false;
        }
        true
    }
}

/// `base` and `part` as one relative path.
fn join(base: &str, part: &str) -> String {
    if base.is_empty() {
        part.to_owned()
    } else {
        format!("{base}/{part}")
    }
}

/// Test hooks (P-SEC-M4): the visits of this thread. The `open_dir` calls and the resolver entries are in
/// `fs_sandbox::hooks`.
#[cfg(test)]
pub(super) mod hooks {
    use std::cell::Cell;

    thread_local! {
        static VISITS: Cell<usize> = const { Cell::new(0) };
    }

    /// Counts one visit.
    pub(super) fn note_visit() {
        VISITS.with(|count| count.set(count.get() + 1));
    }

    /// The visits of this thread since the walk began (each walk resets the count).
    pub(crate) fn visits() -> usize {
        VISITS.with(Cell::get)
    }

    /// Zeroes the count, and the `fs_sandbox` counters with it, so a row sees one walk.
    pub(super) fn reset() {
        VISITS.with(|count| count.set(0));
        crate::fs_sandbox::hooks::reset();
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    #[cfg(target_os = "linux")]
    use std::ffi::OsStr;
    use std::fs;
    #[cfg(target_os = "linux")]
    use std::os::unix::ffi::OsStrExt;
    #[cfg(unix)]
    use std::os::unix::fs::PermissionsExt;

    use tempfile::TempDir;

    use super::*;
    use crate::fs_sandbox::{Access, Sandbox};

    /// A temp tree and a read sandbox over it.
    struct Tree {
        _tmp: TempDir,
        root: std::path::PathBuf,
        sandbox: Sandbox,
    }

    impl Tree {
        fn new() -> Self {
            let tmp = tempfile::tempdir().unwrap();
            let root = crate::fs_tools::fixture::canonical(tmp.path()).join("root");
            fs::create_dir(&root).unwrap();
            let sandbox = Sandbox::for_dir(&root, Access::Read).unwrap();
            Self {
                _tmp: tmp,
                root,
                sandbox,
            }
        }

        fn file(&self, rel: &str) {
            let path = self.root.join(rel);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, b"x").unwrap();
        }

        fn dir(&self, rel: &str) {
            fs::create_dir_all(self.root.join(rel)).unwrap();
        }

        fn open(&self) -> SandboxDir {
            self.sandbox.open_dir(self.root.to_str().unwrap()).unwrap()
        }
    }

    fn collect(
        run: impl FnOnce(&mut dyn FnMut(&Item<'_>) -> Flow) -> Summary,
    ) -> (Vec<String>, Summary) {
        let seen = RefCell::new(Vec::new());
        let summary = run(&mut |item| {
            seen.borrow_mut().push(item.rel.to_owned());
            Flow::Continue
        });
        (seen.into_inner(), summary)
    }

    fn dfs(max_depth: usize, max_visited: usize) -> DepthFirst<'static> {
        DepthFirst {
            max_depth,
            max_visited,
            prune: None,
        }
    }

    fn bfs(max_depth: usize, max_visited: usize, max_open_dirs: usize) -> BreadthFirst {
        BreadthFirst {
            max_depth,
            max_visited,
            max_open_dirs,
        }
    }

    fn live() -> bool {
        false
    }

    mod rows {
        use super::*;

        #[test]
        fn g06_the_walkers_use_only_open_dir_below_the_root() {
            let tree = Tree::new();
            for rel in ["a/b/c/f", "a/g", "d/e/f", "z"] {
                tree.file(rel);
            }
            let root = tree.open();
            crate::fs_sandbox::hooks::reset();
            let config = dfs(8, 1000);
            let (seen, summary) = collect(|on| depth_first(&root, &config, &live, on));
            // Pre-order, sorted: a folder, then what is in it.
            assert_eq!(
                seen,
                [
                    "a", "a/b", "a/b/c", "a/b/c/f", "a/g", "d", "d/e", "d/e/f", "z"
                ]
            );
            assert_eq!(summary.end, End::Complete);
            // 5 folders below the root were opened, each by `open_dir`, and no path was opened after the root.
            assert_eq!(crate::fs_sandbox::hooks::open_dir_calls(), 5);
            // Only the handle-based entries: a listing and a child. A path open is `resolve` (or a `pin`).
            let by_handle =
                |sites: &[&str]| sites.iter().all(|s| ["entries", "open_child"].contains(s));
            let sites = crate::fs_sandbox::hooks::resolver_sites();
            assert!(
                sites.contains(&"open_child") && by_handle(&sites),
                "{sites:?}"
            );
            // The same for the breadth-first walk.
            let config = bfs(8, 1000, 64);
            let (seen, summary) = collect(|on| breadth_first(&root, &config, &live, on));
            assert_eq!(
                seen,
                [
                    "a", "d", "z", "a/b", "a/g", "d/e", "a/b/c", "d/e/f", "a/b/c/f"
                ]
            );
            assert_eq!(summary.end, End::Complete);
            assert_eq!(crate::fs_sandbox::hooks::open_dir_calls(), 5);
            let sites = crate::fs_sandbox::hooks::resolver_sites();
            assert!(by_handle(&sites), "{sites:?}");
        }
    }

    #[test]
    fn hidden_names_count_as_visited_and_are_never_shown_or_descended() {
        let tree = Tree::new();
        tree.file("ok/f");
        tree.file(".ssh/id_rsa");
        tree.file(".x.0123456789abcdef.tmp");
        tree.file("visible");
        let root = tree.open();
        let (seen, summary) = collect(|on| depth_first(&root, &dfs(8, 100), &live, on));
        assert_eq!(seen, ["ok", "ok/f", "visible"]);
        // ok, ok/f, .ssh, the temp name and visible: all visited; the .ssh dir was not opened.
        assert_eq!(summary.visited, 5);
        assert_eq!(summary.end, End::Complete);
    }

    #[cfg(unix)]
    #[test]
    fn a_link_is_shown_and_never_followed() {
        let tree = Tree::new();
        tree.file("real/f");
        std::os::unix::fs::symlink(tree.root.join("real"), tree.root.join("loop")).unwrap();
        std::os::unix::fs::symlink("..", tree.root.join("real/up")).unwrap();
        let root = tree.open();
        let kinds = RefCell::new(Vec::new());
        let summary = depth_first(&root, &dfs(8, 100), &live, &mut |item| {
            kinds.borrow_mut().push((item.rel.to_owned(), item.kind()));
            Flow::Continue
        });
        assert_eq!(
            kinds.into_inner(),
            [
                ("loop".to_owned(), EntryKind::Symlink),
                ("real".to_owned(), EntryKind::Dir),
                ("real/f".to_owned(), EntryKind::File),
                ("real/up".to_owned(), EntryKind::Symlink),
            ]
        );
        assert_eq!(summary.end, End::Complete);
    }

    // APFS refuses a non-UTF-8 name at create (`EILSEQ`), so only Linux can make one.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_name_that_is_not_utf8_is_shown_lossy_counted_and_not_opened() {
        let tree = Tree::new();
        let odd = tree.root.join(OsStr::from_bytes(b"d\xff"));
        fs::create_dir(&odd).unwrap();
        fs::write(odd.join("inside"), b"x").unwrap();
        tree.file("plain");
        let root = tree.open();
        let (seen, summary) = collect(|on| depth_first(&root, &dfs(8, 100), &live, on));
        assert_eq!(seen.len(), 2, "{seen:?}");
        assert!(seen[0].contains('\u{fffd}'), "{seen:?}");
        assert_eq!(seen[1], "plain");
        assert_eq!(summary.non_utf8, 1);
    }

    #[test]
    fn a_name_that_starts_with_a_tilde_is_walked_and_opened() {
        let tree = Tree::new();
        tree.file("~$doc.docx");
        tree.file("~dir/inner");
        let root = tree.open();
        let (seen, _) = collect(|on| depth_first(&root, &dfs(8, 100), &live, on));
        assert_eq!(seen, ["~$doc.docx", "~dir", "~dir/inner"]);
    }

    #[test]
    fn the_visit_cap_stops_the_walk_and_the_order_is_a_clean_prefix() {
        let tree = Tree::new();
        for i in 0..20 {
            tree.file(&format!("d{i:02}/f"));
        }
        let root = tree.open();
        let (all, _) = collect(|on| depth_first(&root, &dfs(8, 1000), &live, on));
        let (some, summary) = collect(|on| depth_first(&root, &dfs(8, 7), &live, on));
        assert_eq!(summary.visited, 7);
        assert_eq!(summary.end, End::VisitCap);
        assert_eq!(some, all[..7]);
        // A folder with more names than the budget is cut by the listing.
        let wide = Tree::new();
        for i in 0..30 {
            wide.file(&format!("f{i:02}"));
        }
        let (some, summary) = collect(|on| depth_first(&wide.open(), &dfs(8, 10), &live, on));
        assert_eq!(some.len(), 10);
        assert_eq!(summary.end, End::VisitCap);
        let (_, exact) = collect(|on| depth_first(&wide.open(), &dfs(8, 30), &live, on));
        assert_eq!(exact.end, End::Complete);
    }

    #[test]
    fn the_depth_cap_leaves_folders_closed_and_holds_at_most_max_depth_handles() {
        let tree = Tree::new();
        let deep = (1..=40).map(|_| "d").collect::<Vec<_>>().join("/");
        tree.file(&format!("{deep}/f"));
        tree.dir("side/one");
        tree.dir("side/two");
        let root = tree.open();
        for max_depth in [1, 4, 16, 32] {
            let (seen, summary) =
                collect(|on| depth_first(&root, &dfs(max_depth, 10_000), &live, on));
            assert!(
                seen.iter().all(|rel| rel.split('/').count() <= max_depth),
                "{max_depth}"
            );
            assert!(
                summary.peak_open <= max_depth,
                "{max_depth}: {}",
                summary.peak_open
            );
            assert!(summary.depth_capped >= 1, "{max_depth}");
            assert_eq!(summary.end, End::Complete);
        }
    }

    #[test]
    fn a_literal_prefix_prunes_folders_without_changing_the_matches() {
        let tree = Tree::new();
        tree.file("vendor/a/x");
        tree.file("vendor/b/y");
        tree.file("node_modules/p/x");
        tree.file("node_modules/q/z");
        let root = tree.open();
        let glob = Glob::parse_with("vendor/**/x", false).unwrap();
        let matches = |prune: Option<&Glob>| {
            let config = DepthFirst {
                max_depth: 8,
                max_visited: 1000,
                prune,
            };
            let found = RefCell::new(Vec::new());
            let summary = depth_first(&root, &config, &live, &mut |item| {
                if glob.is_match(item.rel) {
                    found.borrow_mut().push(item.rel.to_owned());
                }
                Flow::Continue
            });
            (found.into_inner(), summary.visited)
        };
        let (plain, plain_visits) = matches(None);
        let (pruned, pruned_visits) = matches(Some(&glob));
        assert_eq!(plain, ["vendor/a/x"]);
        assert_eq!(pruned, plain);
        assert!(
            pruned_visits < plain_visits,
            "{pruned_visits} vs {plain_visits}"
        );
    }

    #[test]
    fn the_callback_can_stop_the_walk_and_cancel_ends_it_within_one_entry() {
        let tree = Tree::new();
        for i in 0..10 {
            tree.file(&format!("f{i}"));
        }
        let root = tree.open();
        let shown = RefCell::new(0);
        let summary = depth_first(&root, &dfs(8, 100), &live, &mut |_| {
            *shown.borrow_mut() += 1;
            if *shown.borrow() == 4 {
                Flow::Stop
            } else {
                Flow::Continue
            }
        });
        assert_eq!(
            (summary.end, summary.visited, hooks::visits()),
            (End::Stopped, 4, 4)
        );
        // Cancel after the third question.
        let asked = RefCell::new(0);
        let cancel = || {
            *asked.borrow_mut() += 1;
            *asked.borrow() > 3
        };
        let (seen, summary) = collect(|on| breadth_first(&root, &bfs(8, 100, 64), &cancel, on));
        assert_eq!(summary.end, End::Cancelled);
        assert_eq!(seen.len(), 3);
    }

    #[test]
    fn the_breadth_first_walk_stops_opening_folders_at_the_handle_cap() {
        let tree = Tree::new();
        for i in 0..10 {
            tree.file(&format!("d{i}/f"));
        }
        let root = tree.open();
        let (seen, summary) = collect(|on| breadth_first(&root, &bfs(8, 1000, 4), &live, on));
        assert!(summary.too_many_open);
        assert!(summary.peak_open <= 4, "{}", summary.peak_open);
        // All ten folders are shown; only the first three (root + 3 queued = 4 held... one is being read) opened.
        assert_eq!(seen.iter().filter(|rel| !rel.contains('/')).count(), 10);
        assert!(seen.iter().filter(|rel| rel.contains('/')).count() < 10);
        // With room, nothing is left closed.
        let (_, summary) = collect(|on| breadth_first(&root, &bfs(8, 1000, 64), &live, on));
        assert!(!summary.too_many_open);
    }

    #[test]
    fn the_handle_cap_counts_the_root_and_the_folder_being_read_in_a_nested_tree() {
        let tree = Tree::new();
        for i in 0..6 {
            tree.file(&format!("a/b{i}/f"));
        }
        let root = tree.open();
        let (seen, summary) = collect(|on| breadth_first(&root, &bfs(8, 1000, 4), &live, on));
        // The root, `a` being read, and two of its children waiting make four; the third child is shown only.
        assert_eq!(summary.peak_open, 4);
        assert!(summary.too_many_open);
        assert_eq!(
            seen.iter()
                .filter(|rel| rel.matches('/').count() == 2)
                .count(),
            2
        );
        for cap in 3..=6 {
            let (_, summary) = collect(|on| breadth_first(&root, &bfs(8, 1000, cap), &live, on));
            assert!(summary.peak_open <= cap, "{cap}: {}", summary.peak_open);
        }
    }

    #[test]
    fn the_breadth_first_depth_is_the_folder_levels_shown() {
        let tree = Tree::new();
        tree.file("a/b/c/f");
        let root = tree.open();
        let (seen, summary) = collect(|on| breadth_first(&root, &bfs(2, 100, 64), &live, on));
        assert_eq!(seen, ["a", "a/b"]);
        assert_eq!(summary.depth_capped, 1);
    }

    #[cfg(unix)]
    #[test]
    fn an_unreadable_folder_is_counted_and_skipped() {
        let tree = Tree::new();
        tree.file("locked/f");
        tree.file("open/f");
        let locked = tree.root.join("locked");
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o000)).unwrap();
        // A superuser reads it anyway; the row is about the ordinary case.
        let readable = fs::read_dir(&locked).is_ok();
        let root = tree.open();
        let (seen, summary) = collect(|on| depth_first(&root, &dfs(8, 100), &live, on));
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o755)).unwrap();
        if readable {
            return;
        }
        assert_eq!(seen, ["locked", "open", "open/f"]);
        assert_eq!(summary.unreadable, 1);
        assert_eq!(summary.end, End::Complete);
    }

    #[test]
    fn the_walk_of_an_empty_folder_is_complete() {
        let tree = Tree::new();
        let (seen, summary) = collect(|on| depth_first(&tree.open(), &dfs(8, 0), &live, on));
        assert!(seen.is_empty());
        assert_eq!(summary.end, End::Complete);
    }
}
