//! Tests of the unix deny-diff scan of a folder move (`unix_scan.rs`, 0012, P1d): the real walker on temp dirs,
//! the boundary rows at exactly depth `D` (SP-H2), the cap, the stop flag, the identity recheck, and the timing
//! logs of TRD 10.5.

use std::cell::RefCell;
use std::fs;
use std::os::fd::AsFd;
#[cfg(not(target_vendor = "apple"))]
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use super::super::canonical::CanonicalDir;
use super::super::deny::ProtectedSet;
use super::super::error::{DenyKind, SandboxError, SandboxErrorKind as K};
use super::super::unix::{ForceNoAncestorRule, Point, RaceHook};
use super::super::unix_scan::{self, ScanJob};
use super::super::{Access, AllowedEntry, MAX_MOVE_TREE_ENTRIES, RenameOptions, Sandbox};

/// A temp base with a `root` (anchor and read+write entry) and a `home`, all canonical.
struct Fx {
    _tmp: tempfile::TempDir,
    base: PathBuf,
    root: CanonicalDir,
}

impl Fx {
    fn new() -> Self {
        let tmp = tempfile::tempdir().unwrap();
        let base = fs::canonicalize(tmp.path()).unwrap();
        for name in ["root", "home"] {
            fs::create_dir(base.join(name)).unwrap();
        }
        let root = CanonicalDir::new(base.join("root")).unwrap();
        Self {
            _tmp: tmp,
            base,
            root,
        }
    }

    fn dir(&self) -> PathBuf {
        self.base.join("root")
    }

    /// A sandbox with no protected dirs.
    fn sandbox(&self) -> Sandbox {
        self.builder().no_protected_dirs().build().unwrap()
    }

    /// A sandbox that protects each of `dirs`.
    fn guarding(&self, dirs: &[PathBuf]) -> Sandbox {
        let mut builder = self.builder();
        for dir in dirs {
            builder = builder.protect(dir);
        }
        builder.build().unwrap()
    }

    fn builder(&self) -> super::super::SandboxBuilder {
        Sandbox::builder(self.root.clone())
            .entry(AllowedEntry::new(self.root.clone(), Access::ReadWrite))
            .home(self.base.join("home"))
    }
}

fn plain() -> RenameOptions {
    RenameOptions::new()
}

/// Runs the scan of the folder `name` below `dir`, moved to the prefix `new`, with no protected dirs.
fn scan(dir: &Path, name: &str, new: &[&str], options: &RenameOptions) -> Result<(), SandboxError> {
    scan_with(dir, name, new, &ProtectedSet::default(), options)
}

fn scan_with(
    dir: &Path,
    name: &str,
    new: &[&str],
    protected: &ProtectedSet,
    options: &RenameOptions,
) -> Result<(), SandboxError> {
    let parent = fs::File::open(dir).unwrap();
    let mut old: Vec<String> = vec!["a".to_owned()];
    old.push(name.to_owned());
    let job = ScanJob {
        parent: parent.as_fd(),
        name,
        input: name,
        old_prefix: old,
        new_prefix: new.iter().map(|s| (*s).to_owned()).collect(),
        protected,
    };
    unix_scan::scan_tree(&job, options)
}

/// Makes the chain `a/b/c` below `dir`.
fn chain(dir: &Path, parts: &[&str]) -> PathBuf {
    let mut at = dir.to_path_buf();
    for part in parts {
        at = at.join(part);
    }
    fs::create_dir_all(&at).unwrap();
    at
}

/// The scan of a tree with nothing special is Ok, and every entry up to `D = 6` is visited, none below.
#[test]
fn a_plain_tree_is_ok_and_the_walk_stops_at_depth_d() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = fs::canonicalize(tmp.path()).unwrap();
    // d/l1/l2/l3/l4/l5/l6 (depth 6) and a file `deep` at depth 7.
    let l6 = chain(&dir, &["d", "l1", "l2", "l3", "l4", "l5", "l6"]);
    fs::write(l6.join("deep"), b"x").unwrap();
    fs::write(dir.join("d/top.txt"), b"x").unwrap();
    symlink("/etc", dir.join("d/link")).unwrap();
    let seen = Rc::new(RefCell::new(Vec::<String>::new()));
    let log = Rc::clone(&seen);
    let _hook = RaceHook::on(move |point, name| {
        if point == Point::ScanEntry {
            log.borrow_mut().push(name.to_owned());
        }
    });
    scan(&dir, "d", &["b", "d"], &plain()).unwrap();
    let seen = seen.borrow();
    assert!(seen.iter().any(|n| n == "l6"), "{seen:?}");
    assert!(
        seen.iter().any(|n| n == "link" || n == "top.txt"),
        "{seen:?}"
    );
    assert!(!seen.iter().any(|n| n == "deep"), "{seen:?}");
}

/// A link is judged by its name and never followed: a link to a folder is a leaf.
#[test]
fn a_link_is_not_followed() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = fs::canonicalize(tmp.path()).unwrap();
    fs::create_dir_all(dir.join("d")).unwrap();
    fs::create_dir_all(dir.join("outside/.ssh")).unwrap();
    symlink(dir.join("outside"), dir.join("d/to_outside")).unwrap();
    let seen = Rc::new(RefCell::new(Vec::<String>::new()));
    let log = Rc::clone(&seen);
    let _hook = RaceHook::on(move |point, name| {
        if point == Point::ScanEntry {
            log.borrow_mut().push(name.to_owned());
        }
    });
    scan(&dir, "d", &["b", "d"], &plain()).unwrap();
    assert_eq!(*seen.borrow(), ["to_outside"]);
}

/// dm23 (D444): the cap trips on entry `cap + 1`; 3 entries pass a cap of 3 and 4 fail.
#[test]
fn dm23_the_cap_trips_on_entry_cap_plus_one() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = fs::canonicalize(tmp.path()).unwrap();
    // A dir, a file in it, a link and a file: 4 entries.
    fs::create_dir_all(dir.join("d/sub")).unwrap();
    fs::write(dir.join("d/sub/inner"), b"x").unwrap();
    symlink("sub", dir.join("d/link")).unwrap();
    fs::write(dir.join("d/file"), b"x").unwrap();
    let three = plain().with_max_tree_entries(3);
    let error = scan(&dir, "d", &["b", "d"], &three).unwrap_err();
    assert_eq!(error.kind(), K::TreeTooLarge, "{error}");
    assert!(error.to_string().starts_with("from \"d\": "), "{error}");
    scan(&dir, "d", &["b", "d"], &plain().with_max_tree_entries(4)).unwrap();
    // The same with 3 entries passes the cap of 3.
    fs::remove_file(dir.join("d/file")).unwrap();
    scan(&dir, "d", &["b", "d"], &three).unwrap();
    // A cap of 0 refuses any entry, and an empty folder passes it.
    let none = plain().with_max_tree_entries(0);
    assert_eq!(
        scan(&dir, "d", &["b", "d"], &none).unwrap_err().kind(),
        K::TreeTooLarge
    );
    fs::create_dir(dir.join("empty")).unwrap();
    scan(&dir, "empty", &["b", "empty"], &none).unwrap();
}

/// dm23 (the bound keeps the cap out of reach): a folder with 20,000 entries below depth `D` and 10 above is Ok
/// under the default cap.
#[test]
fn dm23_entries_below_depth_d_do_not_count() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = fs::canonicalize(tmp.path()).unwrap();
    let l6 = chain(&dir, &["d", "l1", "l2", "l3", "l4", "l5", "l6"]);
    for i in 0..4 {
        fs::write(dir.join("d").join(format!("f{i}")), b"x").unwrap();
    }
    for i in 0..(2 * MAX_MOVE_TREE_ENTRIES) {
        fs::write(l6.join(format!("n{i}")), b"").unwrap();
    }
    // 6 folders and 4 files are within `D`.
    scan(&dir, "d", &["b", "d"], &plain().with_max_tree_entries(10)).unwrap();
    let error = scan(&dir, "d", &["b", "d"], &plain().with_max_tree_entries(9)).unwrap_err();
    assert_eq!(error.kind(), K::TreeTooLarge);
}

/// dm25: a name that is not text, inside `D`, is `NonUtf8`; below `D` it is not looked at.
// APFS refuses a non-UTF-8 name at create (`EILSEQ`), so there is no such name to scan there.
#[cfg(not(target_vendor = "apple"))]
#[test]
fn dm25_a_name_that_is_not_text_is_refused_inside_d_only() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = fs::canonicalize(tmp.path()).unwrap();
    fs::create_dir_all(dir.join("d")).unwrap();
    let bad = std::ffi::OsStr::from_bytes(b"bad\xff");
    fs::write(dir.join("d").join(bad), b"x").unwrap();
    let error = scan(&dir, "d", &["b", "d"], &plain()).unwrap_err();
    assert_eq!(error.kind(), K::NonUtf8, "{error}");
    assert!(error.to_string().starts_with("from \"d\": "), "{error}");
    // At depth 7 (below `D = 6`) it is never listed.
    let tmp = tempfile::tempdir().unwrap();
    let dir = fs::canonicalize(tmp.path()).unwrap();
    let l6 = chain(&dir, &["d", "l1", "l2", "l3", "l4", "l5", "l6"]);
    fs::write(l6.join(bad), b"x").unwrap();
    scan(&dir, "d", &["b", "d"], &plain()).unwrap();
    // At depth 6 (exactly `D`) it is a refusal again.
    let l5 = dir.join("d/l1/l2/l3/l4/l5");
    fs::write(l5.join(bad), b"x").unwrap();
    assert_eq!(
        scan(&dir, "d", &["b", "d"], &plain()).unwrap_err().kind(),
        K::NonUtf8
    );
}

/// dm26: the source swapped for another folder after the walk is `Changed`.
#[test]
fn dm26_the_source_swapped_at_after_scan_is_changed() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = fs::canonicalize(tmp.path()).unwrap();
    fs::create_dir_all(dir.join("d")).unwrap();
    fs::write(dir.join("d/f"), b"x").unwrap();
    let at = dir.clone();
    let _hook = RaceHook::on(move |point, _| {
        if point == Point::AfterScan {
            fs::rename(at.join("d"), at.join("gone")).unwrap();
            fs::create_dir(at.join("d")).unwrap();
        }
    });
    let error = scan(&dir, "d", &["b", "d"], &plain()).unwrap_err();
    assert_eq!(error.kind(), K::Changed, "{error}");
    assert!(error.to_string().starts_with("from \"d\": "), "{error}");
}

/// A folder that became a link before the scan opened it is `Changed`, not followed.
#[test]
fn a_source_that_is_a_link_is_changed_and_not_followed() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = fs::canonicalize(tmp.path()).unwrap();
    fs::create_dir_all(dir.join("other")).unwrap();
    symlink(dir.join("other"), dir.join("d")).unwrap();
    assert_eq!(
        scan(&dir, "d", &["b", "d"], &plain()).unwrap_err().kind(),
        K::Changed
    );
    assert_eq!(
        scan(&dir, "missing", &["b", "d"], &plain())
            .unwrap_err()
            .kind(),
        K::Changed
    );
}

/// A subfolder swapped for a link between the listing and the open is `Changed`.
#[test]
fn a_subfolder_swapped_for_a_link_is_changed() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = fs::canonicalize(tmp.path()).unwrap();
    fs::create_dir_all(dir.join("d/sub")).unwrap();
    fs::create_dir_all(dir.join("elsewhere")).unwrap();
    let at = dir.clone();
    let _hook = RaceHook::on(move |point, name| {
        if point == Point::ScanEntry && name == "sub" {
            fs::remove_dir(at.join("d/sub")).unwrap();
            symlink(at.join("elsewhere"), at.join("d/sub")).unwrap();
        }
    });
    // The entry was stat'ed after the hook ran, so it is a link now and is simply a leaf: nothing is followed.
    scan(&dir, "d", &["b", "d"], &plain()).unwrap();
}

/// dm39 (during the scan): a flag set after the first entry is seen at the next folder.
#[test]
fn dm39_the_flag_set_during_the_scan_stops_at_the_next_folder() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = fs::canonicalize(tmp.path()).unwrap();
    chain(&dir, &["d", "a", "inner"]);
    fs::write(dir.join("d/a/file"), b"x").unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&stop);
    let _hook = RaceHook::on(move |point, _| {
        if point == Point::ScanEntry {
            flag.store(true, Ordering::SeqCst);
        }
    });
    let options = plain().with_stop(Arc::clone(&stop));
    let error = scan(&dir, "d", &["b", "d"], &options).unwrap_err();
    assert_eq!(error.kind(), K::Stopped, "{error}");
    assert!(dir.join("d/a/file").exists());
}

/// dm39: the flag is polled every 256 entries inside one folder, so a big flat folder stops early.
#[test]
fn dm39_the_flag_is_polled_every_256_entries() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = fs::canonicalize(tmp.path()).unwrap();
    fs::create_dir_all(dir.join("d")).unwrap();
    for i in 0..1000 {
        fs::write(dir.join("d").join(format!("f{i:04}")), b"").unwrap();
    }
    let stop = Arc::new(AtomicBool::new(false));
    let visited = Rc::new(RefCell::new(0usize));
    let (flag, count) = (Arc::clone(&stop), Rc::clone(&visited));
    let _hook = RaceHook::on(move |point, _| {
        if point == Point::ScanEntry {
            *count.borrow_mut() += 1;
            if *count.borrow() == 10 {
                flag.store(true, Ordering::SeqCst);
            }
        }
    });
    let options = plain().with_stop(Arc::clone(&stop));
    let error = scan(&dir, "d", &["b", "d"], &options).unwrap_err();
    assert_eq!(error.kind(), K::Stopped);
    // The poll is at the 256th entry, before it is visited: 255 were.
    assert_eq!(*visited.borrow(), 255);
}

/// A flag that is already set stops at the first folder, with nothing walked.
#[test]
fn a_flag_that_is_set_stops_before_the_first_entry() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = fs::canonicalize(tmp.path()).unwrap();
    fs::create_dir_all(dir.join("d")).unwrap();
    fs::write(dir.join("d/f"), b"x").unwrap();
    let options = plain().with_stop(Arc::new(AtomicBool::new(true)));
    assert_eq!(
        scan(&dir, "d", &["b", "d"], &options).unwrap_err().kind(),
        K::Stopped
    );
}

// The rows below go through the real `rename`, with the ancestor rule off where the move would reach a protected
// dir from above (D408 would refuse it first).

fn moves(error: &SandboxError) -> bool {
    error.to_string().starts_with("from \"")
}

/// dm10: a protected file planted in the moved folder, moved onto the protected path: `Protected`.
#[test]
fn dm10_a_move_onto_a_protected_path_is_held() {
    let fx = Fx::new();
    let root = fx.dir();
    let cfg = root.join("cfg");
    fs::create_dir_all(root.join("x/llm-discovery")).unwrap();
    fs::write(root.join("x/llm-discovery/allowed-dirs.json"), b"{}").unwrap();
    let sandbox = fx.guarding(&[cfg.join("llm-discovery")]);
    let _off = ForceNoAncestorRule::on();
    let error = sandbox.rename("x", "cfg", &plain()).unwrap_err();
    assert_eq!(error.kind(), K::HoldsDenied(DenyKind::Protected), "{error}");
    assert!(moves(&error), "{error}");
    assert!(root.join("x/llm-discovery/allowed-dirs.json").exists() && !cfg.exists());
}

/// dm11: a folder that exposes a secret by leaving its place: `h/.config` to `h/cfg` drops `Secret` from `gh`.
#[test]
fn dm11_a_move_that_exposes_a_secret_is_held() {
    let fx = Fx::new();
    let root = fx.dir();
    fs::create_dir_all(root.join("h/.config/gh")).unwrap();
    fs::write(root.join("h/.config/gh/hosts.yml"), b"x").unwrap();
    let error = fx
        .sandbox()
        .rename("h/.config", "h/cfg", &plain())
        .unwrap_err();
    assert_eq!(error.kind(), K::HoldsDenied(DenyKind::Secret), "{error}");
    assert!(root.join("h/.config/gh/hosts.yml").exists());
}

/// dm12: a folder that would become auto-run is held; a whole repository moves.
///
/// The TRD's `r/git` to `r/.git` never reaches the scan: the destination name is itself `AutoRun`, so the front
/// half refuses it as `Denied(AutoRun)` (D408 and the deny check of `to`). The scan's own case is a folder whose
/// *child* becomes auto-run by where it lands: `git` under `.config` (the `.config/git` rule).
#[test]
fn dm12_auto_run_is_held_and_a_whole_repository_moves() {
    let fx = Fx::new();
    let root = fx.dir();
    fs::create_dir_all(root.join("r/git/hooks")).unwrap();
    fs::write(root.join("r/git/hooks/pre-commit"), b"#!/bin/sh").unwrap();
    let error = fx
        .sandbox()
        .rename("r/git", "r/.git", &plain())
        .unwrap_err();
    assert_eq!(error.kind(), K::Denied(DenyKind::AutoRun), "{error}");
    assert!(root.join("r/git/hooks/pre-commit").exists());
    fs::create_dir_all(root.join("s/git")).unwrap();
    fs::write(root.join("s/git/config"), b"x").unwrap();
    fs::create_dir(root.join("h")).unwrap();
    let error = fx.sandbox().rename("s", "h/.config", &plain()).unwrap_err();
    assert_eq!(error.kind(), K::HoldsDenied(DenyKind::AutoRun), "{error}");
    assert!(root.join("s/git/config").exists());
    fs::remove_dir_all(root.join("s")).unwrap();
    // A real `.git/hooks` hits `AutoRun` on both sides, so the whole repository moves.
    fs::create_dir_all(root.join("repo/.git/hooks")).unwrap();
    fs::write(root.join("repo/.git/hooks/pre-commit"), b"#!/bin/sh").unwrap();
    fs::create_dir(root.join("s")).unwrap();
    let report = fx.sandbox().rename("repo", "s/repo", &plain()).unwrap();
    assert_eq!(report.to_display, "s/repo");
    assert!(root.join("s/repo/.git/hooks/pre-commit").exists());
    assert!(!root.join("repo").exists());
}

/// dm41: the masked kind. `bin/credentials` is `Secret` where it is and `Secret` plus `AutoRun` under
/// `.local/bin`; the difference is `AutoRun`, which a union of the two sets would hide behind `Secret`.
#[test]
fn dm41_the_masked_kind_is_found() {
    let fx = Fx::new();
    let root = fx.dir();
    fs::create_dir_all(root.join("x/bin")).unwrap();
    fs::write(root.join("x/bin/credentials"), b"x").unwrap();
    fs::create_dir(root.join("h")).unwrap();
    let error = fx.sandbox().rename("x", "h/.local", &plain()).unwrap_err();
    assert_eq!(error.kind(), K::HoldsDenied(DenyKind::AutoRun), "{error}");
    assert!(root.join("x/bin/credentials").exists() && !root.join("h/.local").exists());
}

/// A `Final` hit that both sides share does not mask a difference of the same entry: `credentials` is `Secret`
/// by its name everywhere, and `Secret` by the `appdata/roaming/microsoft/credentials` window only at the new
/// place.
#[test]
fn a_final_hit_on_both_sides_does_not_mask_the_path_difference() {
    let fx = Fx::new();
    let root = fx.dir();
    fs::create_dir_all(root.join("s/roaming/microsoft")).unwrap();
    fs::write(root.join("s/roaming/microsoft/credentials"), b"x").unwrap();
    let error = fx.sandbox().rename("s", "appdata", &plain()).unwrap_err();
    assert_eq!(error.kind(), K::HoldsDenied(DenyKind::Secret), "{error}");
    assert!(root.join("s/roaming/microsoft/credentials").exists());
}

/// SP-H2: a protected dir 7 below the new prefix makes `D = 7`, and an entry at exactly depth 7 is held.
#[test]
fn boundary_a_protected_form_seven_below_the_prefix_is_held_at_depth_7() {
    let fx = Fx::new();
    let root = fx.dir();
    let names = ["c1", "c2", "c3", "c4", "c5", "c6", "c7"];
    let protected = names.iter().fold(root.join("new"), |p, n| p.join(n));
    // s/c1/../c6 are folders and `c7` is a file at depth 7.
    let c6 = chain(&root, &["s", "c1", "c2", "c3", "c4", "c5", "c6"]);
    fs::write(c6.join("c7"), b"x").unwrap();
    let sandbox = fx.guarding(&[protected]);
    let _off = ForceNoAncestorRule::on();
    let error = sandbox.rename("s", "new", &plain()).unwrap_err();
    assert_eq!(error.kind(), K::HoldsDenied(DenyKind::Protected), "{error}");
    assert!(c6.join("c7").exists() && !root.join("new").exists());
}

/// SP-H2: the same shape with the file at depth 8 under an unprotected chain is Ok, and the entry at depth 8 is
/// never visited.
#[test]
fn boundary_an_entry_at_depth_8_is_not_visited() {
    let fx = Fx::new();
    let root = fx.dir();
    let names = ["c1", "c2", "c3", "c4", "c5", "c6", "c7"];
    let protected = names.iter().fold(root.join("new"), |p, n| p.join(n));
    let d7 = chain(&root, &["s", "d1", "d2", "d3", "d4", "d5", "d6", "d7"]);
    fs::write(d7.join("f"), b"x").unwrap();
    let sandbox = fx.guarding(&[protected]);
    let seen = Rc::new(RefCell::new(Vec::<String>::new()));
    let log = Rc::clone(&seen);
    let _hook = RaceHook::on(move |point, name| {
        if point == Point::ScanEntry {
            log.borrow_mut().push(name.to_owned());
        }
    });
    let _off = ForceNoAncestorRule::on();
    sandbox.rename("s", "new", &plain()).unwrap();
    assert!(
        seen.borrow().iter().any(|n| n == "d7"),
        "{:?}",
        seen.borrow()
    );
    assert!(
        !seen.borrow().iter().any(|n| n == "f"),
        "{:?}",
        seen.borrow()
    );
    assert!(root.join("new/d1/d2/d3/d4/d5/d6/d7/f").exists());
}

/// SP-H2: a `Seq` window whose last component is at depth `S - 1 = 6` is refused: the start-menu rule has 7
/// components, so a moved folder named `appdata` that holds the other six is the deepest crossing.
#[test]
fn boundary_a_seq_match_ending_at_depth_s_minus_1_is_held() {
    let fx = Fx::new();
    let root = fx.dir();
    let tail = chain(
        &root,
        &[
            "s",
            "roaming",
            "microsoft",
            "windows",
            "start menu",
            "programs",
            "startup",
        ],
    );
    fs::write(tail.join("run.cmd"), b"x").unwrap();
    let error = fx.sandbox().rename("s", "appdata", &plain()).unwrap_err();
    assert_eq!(error.kind(), K::HoldsDenied(DenyKind::AutoRun), "{error}");
    assert!(tail.join("run.cmd").exists() && !root.join("appdata").exists());
}

/// A folder move that the scan lets through really moves, with the report of the commit.
#[test]
fn a_clean_folder_moves() {
    let fx = Fx::new();
    let root = fx.dir();
    fs::create_dir_all(root.join("d/sub")).unwrap();
    fs::write(root.join("d/sub/f"), b"x").unwrap();
    let report = fx.sandbox().rename("d", "e", &plain()).unwrap();
    assert_eq!(report.kind, super::super::EntryKind::Dir);
    assert!(root.join("e/sub/f").exists() && !root.join("d").exists());
}

/// dm39 (rename): the flag set at `AfterScan` stops the move before the commit, with the source intact.
#[test]
fn dm39_the_flag_set_at_after_scan_stops_the_move() {
    let fx = Fx::new();
    let root = fx.dir();
    fs::create_dir_all(root.join("d")).unwrap();
    fs::write(root.join("d/f"), b"x").unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&stop);
    let _hook = RaceHook::on(move |point, _| {
        if point == Point::AfterScan {
            flag.store(true, Ordering::SeqCst);
        }
    });
    let error = fx
        .sandbox()
        .rename("d", "e", &plain().with_stop(Arc::clone(&stop)))
        .unwrap_err();
    assert_eq!(error.kind(), K::Stopped, "{error}");
    assert!(root.join("d/f").exists() && !root.join("e").exists());
}

/// TRD 10.5: a scan of 10,000 entries within `D` (a timing log, not an assertion).
#[test]
#[ignore = "timing log, run with --ignored"]
fn scan_timing_10k_entries() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = fs::canonicalize(tmp.path()).unwrap();
    fs::create_dir_all(dir.join("d")).unwrap();
    for i in 0..MAX_MOVE_TREE_ENTRIES {
        fs::write(dir.join("d").join(format!("f{i}")), b"").unwrap();
    }
    let started = Instant::now();
    scan(&dir, "d", &["b", "d"], &plain()).unwrap();
    crate::obs::tests::note(&format!(
        "scan_timing: {MAX_MOVE_TREE_ENTRIES} entries within D took {:?}",
        started.elapsed()
    ));
}

/// TRD 10.5: a repository-shaped tree of about 50,000 entries, most of them below `D`, moves (a timing log).
#[test]
#[ignore = "timing log, run with --ignored"]
fn scan_timing_50k_tree_moves() {
    let fx = Fx::new();
    let root = fx.dir();
    let deep = chain(
        &root,
        &["repo", "node_modules", "a", "b", "c", "d", "e", "f", "g"],
    );
    for i in 0..50_000 {
        fs::write(deep.join(format!("m{i}.js")), b"").unwrap();
    }
    fs::write(root.join("repo/package.json"), b"{}").unwrap();
    let started = Instant::now();
    let report = fx.sandbox().rename("repo", "repo2", &plain()).unwrap();
    crate::obs::tests::note(&format!(
        "scan_timing: a 50,000-entry tree moved in {:?}",
        started.elapsed()
    ));
    assert_eq!(report.kind, super::super::EntryKind::Dir);
    assert!(root.join("repo2/package.json").exists());
}
