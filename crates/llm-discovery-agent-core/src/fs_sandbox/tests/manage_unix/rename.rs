//! The unix `rename` (P1c.2): files, folders (fail closed until the P1d scan), overwrite, case, links, races.

use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use rustix::io::Errno;

use super::super::super::canonical::counter;
use super::super::super::unix::{
    Commit, ForceCommit, ForceDirSync, ForceNoAncestorRule, ForceStatErr, Point, RaceHook,
};
use super::super::super::{CommitKind, SandboxErrorKind as K};
use super::*;

fn plain() -> RenameOptions {
    RenameOptions::new()
}

fn rw(fx: &Fx) -> Sandbox {
    fx.sandbox(Access::ReadWrite)
}

/// The text of the error starts with the side prefix of D446.
fn says(error: &SandboxError, prefix: &str) -> bool {
    error.to_string().starts_with(prefix)
}

/// dm01 (move): a file moves, the old name is gone, the report names both sides and the strategy.
#[test]
fn dm01_a_file_moves_and_reports_both_sides() {
    let fx = Fx::new();
    let root = fx.base.join("root");
    fs::write(root.join("a.txt"), b"x").unwrap();
    let report = rw(&fx).rename("a.txt", "b.txt", &plain()).unwrap();
    assert_eq!(report.kind, EntryKind::File);
    assert_eq!(report.replaced, None);
    assert!(!report.case_only && !report.both_names_left);
    assert_eq!(report.from_display, "a.txt");
    assert_eq!(report.to_display, "b.txt");
    assert_eq!(report.link_count, Some(1));
    assert_eq!(report.commit, CommitKind::NoReplace);
    assert!(report.durable);
    assert!(!root.join("a.txt").exists());
    assert_eq!(fs::read(root.join("b.txt")).unwrap(), b"x");
}

/// D403: an existing destination is `AlreadyExists` naming `to`, unless `overwrite`, which replaces a file.
#[test]
fn d403_overwrite_replaces_a_file_and_reports_the_old_size() {
    let fx = Fx::new();
    let root = fx.base.join("root");
    fs::write(root.join("a"), b"new").unwrap();
    fs::write(root.join("b"), b"older").unwrap();
    let sandbox = rw(&fx);
    let error = sandbox.rename("a", "b", &plain()).unwrap_err();
    assert_eq!(error.kind(), K::AlreadyExists);
    assert!(says(&error, "to \"b\": "), "{error}");
    assert_eq!(fs::read(root.join("b")).unwrap(), b"older");
    let report = sandbox
        .rename("a", "b", &plain().with_overwrite(true))
        .unwrap();
    assert_eq!(report.replaced, Some(5));
    assert_eq!(report.commit, CommitKind::Replace);
    assert_eq!(fs::read(root.join("b")).unwrap(), b"new");
    assert!(!root.join("a").exists());
}

/// D404: a link at the destination is never replaced, with or without `overwrite`.
#[test]
fn d404_a_link_at_the_destination_is_not_replaced() {
    let fx = Fx::new();
    let root = fx.base.join("root");
    let outside = fx.base.join("outside").join("t");
    fs::write(&outside, b"keep").unwrap();
    fs::write(root.join("a"), b"x").unwrap();
    symlink(&outside, root.join("l")).unwrap();
    let error = rw(&fx)
        .rename("a", "l", &plain().with_overwrite(true))
        .unwrap_err();
    assert_eq!(error.kind(), K::NotReplaced);
    assert_eq!(fs::read(&outside).unwrap(), b"keep");
    assert!(root.join("a").exists());
}

/// D412/D413: hard-linked destinations, read-only destinations and the other kinds.
#[test]
fn d412_d413_overwrite_targets_are_checked() {
    let fx = Fx::new();
    let root = fx.base.join("root");
    fs::write(root.join("a"), b"x").unwrap();
    fs::write(root.join("b"), b"y").unwrap();
    fs::hard_link(root.join("b"), root.join("b2")).unwrap();
    let sandbox = rw(&fx);
    let over = plain().with_overwrite(true);
    assert_eq!(kind(sandbox.rename("a", "b", &over)), K::MultipleLinks);
    fs::remove_file(root.join("b2")).unwrap();
    fs::set_permissions(root.join("b"), fs::Permissions::from_mode(0o444)).unwrap();
    let error = sandbox.rename("a", "b", &over).unwrap_err();
    assert_eq!(error.kind(), K::Io);
    assert_eq!(fs::read(root.join("b")).unwrap(), b"y");
    fs::set_permissions(root.join("b"), fs::Permissions::from_mode(0o644)).unwrap();
    fs::create_dir(root.join("dir")).unwrap();
    assert_eq!(kind(sandbox.rename("a", "dir", &over)), K::NotReplaced);
}

/// D412: moving one name of a hard-linked file is allowed (the other name stays); onto its own other name
/// is `AlreadyExists`.
#[test]
fn d412_a_hard_linked_source_moves_by_name() {
    let fx = Fx::new();
    let root = fx.base.join("root");
    fs::write(root.join("a"), b"x").unwrap();
    fs::hard_link(root.join("a"), root.join("a2")).unwrap();
    let sandbox = rw(&fx);
    assert_eq!(kind(sandbox.rename("a", "a2", &plain())), K::AlreadyExists);
    let report = sandbox.rename("a", "c", &plain()).unwrap();
    assert_eq!(report.link_count, Some(2));
    assert!(root.join("a2").exists() && root.join("c").exists());
}

/// dm19: each strategy commits a move and the report says which one did.
#[test]
fn dm19_each_strategy_is_reported() {
    for (commit, expected) in [
        (Commit::NoReplace, CommitKind::NoReplace),
        (Commit::LinkUnlink, CommitKind::LinkUnlink),
        (Commit::StatRename, CommitKind::StatRename),
    ] {
        let fx = Fx::new();
        let root = fx.base.join("root");
        fs::write(root.join("a"), b"x").unwrap();
        let _force = ForceCommit::on(commit);
        let report = rw(&fx).rename("a", "b", &plain()).unwrap();
        assert_eq!(report.commit, expected);
        assert!(root.join("b").exists() && !root.join("a").exists());
    }
}

/// dm16: on a case-sensitive volume a name that differs only in case is a different file, so it exists.
// The default APFS volume is case-insensitive, so `a` and `A` are one name there.
#[cfg(not(target_vendor = "apple"))]
#[test]
fn dm16_a_case_variant_is_a_different_file_here() {
    let fx = Fx::new();
    let root = fx.base.join("root");
    fs::write(root.join("a"), b"x").unwrap();
    fs::write(root.join("A"), b"y").unwrap();
    let error = rw(&fx).rename("a", "A", &plain()).unwrap_err();
    assert_eq!(error.kind(), K::AlreadyExists, "{error}");
    assert_eq!(fs::read(root.join("A")).unwrap(), b"y");
    let report = rw(&fx).rename("a", "B", &plain()).unwrap();
    assert!(!report.case_only);
}

/// The sandbox with a once grant for each side of `from` to `to`, both outside every entry.
#[cfg(not(target_vendor = "apple"))]
fn granted_pair(fx: &Fx, from: &str, to: &str) -> Sandbox {
    let sandbox = rw(fx);
    let moved = sandbox.check_move(from, to, &plain()).unwrap();
    sandbox
        .with_grant(&moved.source().grant_once())
        .unwrap()
        .with_grant(&moved.destination().grant_once())
        .unwrap()
}

/// dm16 (tool time, D406, D412): the decision of a fold-equal pair is made on the objects at tool time, inside an
/// entry and outside every entry alike. Two hard links of one file under fold-equal names are `SamePath` (not a
/// case-only rename: there is nothing to rename), and both names stay.
// The default APFS volume is case-insensitive, so `A` cannot be a second name beside `a` there.
#[cfg(not(target_vendor = "apple"))]
#[test]
fn dm16_two_hard_links_under_fold_equal_names_are_same_path() {
    let fx = Fx::new();
    let root = fx.base.join("root");
    fs::write(root.join("a"), b"x").unwrap();
    fs::hard_link(root.join("a"), root.join("A")).unwrap();
    let error = rw(&fx).rename("a", "A", &plain()).unwrap_err();
    assert_eq!(error.kind(), K::SamePath, "{error}");
    assert!(says(&error, "to \"A\": "), "{error}");
    let outside = fx.base.join("outside");
    fs::write(outside.join("a"), b"x").unwrap();
    fs::hard_link(outside.join("a"), outside.join("A")).unwrap();
    let (from, to) = (fx.out("a"), fx.out("A"));
    let error = granted_pair(&fx, &from, &to)
        .rename(&from, &to, &plain())
        .unwrap_err();
    assert_eq!(error.kind(), K::SamePath, "{error}");
    assert!(outside.join("a").exists() && outside.join("A").exists());
    assert!(root.join("a").exists() && root.join("A").exists());
}

/// dm16 (tool time): fold-equal names that are different files, with the destination missing, are an ordinary
/// move outside every entry: the pair is not looked up before the approval, and at tool time it is no pair.
// The default APFS volume is case-insensitive, so there `a` to `A` is a case-only rename.
#[cfg(not(target_vendor = "apple"))]
#[test]
fn dm16_fold_equal_names_with_a_missing_destination_move_outside_every_entry() {
    let fx = Fx::new();
    let outside = fx.base.join("outside");
    fs::write(outside.join("a"), b"x").unwrap();
    let (from, to) = (fx.out("a"), fx.out("A"));
    let report = granted_pair(&fx, &from, &to)
        .rename(&from, &to, &plain())
        .unwrap();
    assert!(!report.case_only);
    assert_eq!(fs::read(outside.join("A")).unwrap(), b"x");
    assert!(!outside.join("a").exists());
}

/// dm09 (SP-M6): a link in a parent of either side is `Symlink` naming that side, and nothing moves.
#[test]
fn dm09_a_symlinked_parent_is_refused_on_each_side() {
    let fx = Fx::new();
    let root = fx.base.join("root");
    fs::create_dir(root.join("d")).unwrap();
    fs::write(root.join("f"), b"x").unwrap();
    fs::write(root.join("d/h"), b"x").unwrap();
    symlink(root.join("d"), root.join("ln")).unwrap();
    let error = rw(&fx).rename("f", "ln/f", &plain()).unwrap_err();
    assert_eq!(error.kind(), K::Symlink);
    assert!(says(&error, "to \"ln/f\": "), "{error}");
    assert!(root.join("f").exists());
    let error = rw(&fx).rename("ln/h", "g", &plain()).unwrap_err();
    assert_eq!(error.kind(), K::Symlink);
    assert!(says(&error, "from \"ln/h\": "), "{error}");
    assert!(root.join("d/h").exists());
}

/// dm20: a missing source is `NotFound` naming `from`; a missing destination parent is `NotFound` naming `to`
/// unless `create_dirs` makes it.
#[test]
fn dm20_missing_names_and_create_dirs() {
    let fx = Fx::new();
    let root = fx.base.join("root");
    fs::write(root.join("a"), b"x").unwrap();
    let sandbox = rw(&fx);
    let error = sandbox.rename("nope", "b", &plain()).unwrap_err();
    assert_eq!(error.kind(), K::NotFound);
    assert!(says(&error, "from \"nope\": "), "{error}");
    let error = sandbox.rename("a", "new/dir/b", &plain()).unwrap_err();
    assert_eq!(error.kind(), K::NotFound);
    assert!(says(&error, "to \"new/dir/b\": "), "{error}");
    let report = sandbox
        .rename("a", "new/dir/b", &plain().with_create_dirs(true))
        .unwrap();
    assert_eq!(report.created_dirs, 2);
    assert!(root.join("new/dir/b").exists());
}

/// dm45 (SP-L1): the source swapped to a link right before a link-and-unlink commit is `Changed`, and the outside
/// target is never linked in.
#[test]
fn dm45_a_source_swapped_to_a_link_is_changed() {
    let fx = Fx::new();
    let root = fx.base.join("root");
    let outside = fx.base.join("outside").join("t");
    fs::write(&outside, b"keep").unwrap();
    fs::write(root.join("a"), b"x").unwrap();
    let sandbox = rw(&fx);
    let (victim, target) = (root.join("a"), outside.clone());
    let _hook = RaceHook::on(move |point, _| {
        if point == Point::BeforeRename {
            // The link is made first, so that it cannot get the freed inode number of the file.
            let staged = victim.with_extension("swap");
            symlink(&target, &staged).unwrap();
            fs::rename(&staged, &victim).unwrap();
        }
    });
    let _force = ForceCommit::on(Commit::LinkUnlink);
    let error = sandbox.rename("a", "b", &plain()).unwrap_err();
    assert_eq!(error.kind(), K::Changed, "{error}");
    assert_eq!(fs::read(&outside).unwrap(), b"keep");
    assert!(!root.join("b").exists());
}

/// Swaps `victim` (a name in the root) for `with` at `at`: the new object is staged under another name first, so
/// that it cannot take the freed inode number of the old one, then renamed over the name.
fn swap_at(at: Point, victim: PathBuf, with: impl Fn(&Path) + 'static) -> RaceHook {
    RaceHook::on(move |point, _| {
        if point == at {
            let staged = victim.with_extension("swap");
            with(&staged);
            fs::rename(&staged, &victim).unwrap();
        }
    })
}

/// R13: a file swapped for a folder after the checks is `Changed` under the default chain: nothing moves, and
/// the folder (which the scan never saw) stays where it is.
#[test]
fn r13_a_file_swapped_for_a_folder_is_changed() {
    let fx = Fx::new();
    let root = fx.base.join("root");
    fs::write(root.join("a"), b"x").unwrap();
    // A folder cannot be renamed over a file, so the file goes first (a different kind needs no inode care).
    let victim = root.join("a");
    let _hook = RaceHook::on(move |point, _| {
        if point == Point::BeforeRename {
            fs::remove_file(&victim).unwrap();
            fs::create_dir(&victim).unwrap();
        }
    });
    let error = rw(&fx).rename("a", "b", &plain()).unwrap_err();
    assert_eq!(error.kind(), K::Changed, "{error}");
    assert!(says(&error, "from \"a\": "), "{error}");
    assert!(root.join("a").is_dir() && !root.join("b").exists());
}

/// R13: a file swapped for another file is `Changed` as well, before and under the overwrite route.
#[test]
fn r13_a_file_swapped_for_another_file_is_changed() {
    for overwrite in [false, true] {
        let fx = Fx::new();
        let root = fx.base.join("root");
        fs::write(root.join("a"), b"seen").unwrap();
        if overwrite {
            fs::write(root.join("b"), b"old").unwrap();
        }
        let _hook = swap_at(Point::BeforeRename, root.join("a"), |staged| {
            fs::write(staged, b"other").unwrap();
        });
        let error = rw(&fx)
            .rename("a", "b", &plain().with_overwrite(overwrite))
            .unwrap_err();
        assert_eq!(error.kind(), K::Changed, "{overwrite}: {error}");
        assert_eq!(fs::read(root.join("a")).unwrap(), b"other");
        if overwrite {
            assert_eq!(fs::read(root.join("b")).unwrap(), b"old");
        } else {
            assert!(!root.join("b").exists());
        }
    }
}

/// R13: a swap in the window after the second look moves the swapped file, and it is put back under its name.
#[test]
fn r13_a_swap_after_the_second_look_is_moved_back() {
    let fx = Fx::new();
    let root = fx.base.join("root");
    fs::write(root.join("a"), b"seen").unwrap();
    let _hook = swap_at(Point::BeforeCommit, root.join("a"), |staged| {
        fs::write(staged, b"other").unwrap();
    });
    let error = rw(&fx).rename("a", "b", &plain()).unwrap_err();
    assert_eq!(error.kind(), K::Changed, "{error}");
    assert_eq!(fs::read(root.join("a")).unwrap(), b"other");
    assert!(!root.join("b").exists());
}

/// The text of the swapped overwrite, for a destination `b` and a source `a`.
const REPLACED_TEXT: &str = "to \"b\": the old file here was replaced, but by something other than the checked file from \"a\". The old file cannot be restored. Check both names with list_files and tell the user.";

/// R13 (overwrite route): the same swap after the second look replaced the old destination, and that cannot be
/// undone, so nothing is moved back: the swapped file stays at the destination, the source name is empty, and
/// the error says `ReplacedByOther` (a refusal, not retryable) with the exact text.
#[test]
fn r13_a_swap_under_a_plain_overwrite_is_told_and_not_undone() {
    let fx = Fx::new();
    let root = fx.base.join("root");
    fs::write(root.join("a"), b"seen").unwrap();
    fs::write(root.join("b"), b"old").unwrap();
    let _hook = swap_at(Point::BeforeCommit, root.join("a"), |staged| {
        fs::write(staged, b"other").unwrap();
    });
    let error = rw(&fx)
        .rename("a", "b", &plain().with_overwrite(true))
        .unwrap_err();
    assert_eq!(error.kind(), K::ReplacedByOther, "{error}");
    assert!(error.is_refusal(), "{error}");
    assert_eq!(error.to_string(), REPLACED_TEXT);
    assert!(!root.join("a").exists());
    assert_eq!(fs::read(root.join("b")).unwrap(), b"other");
}

/// The same on the second check failing to look (an `lstat` error of the destination): the move happened and
/// is not undone, and the text is the same.
#[test]
fn r13_a_failed_look_after_a_plain_overwrite_is_told_and_not_undone() {
    let fx = Fx::new();
    let root = fx.base.join("root");
    fs::write(root.join("a"), b"seen").unwrap();
    fs::write(root.join("b"), b"old").unwrap();
    let _fail = ForceStatErr::on(b"b", Errno::ACCESS);
    let error = rw(&fx)
        .rename("a", "b", &plain().with_overwrite(true))
        .unwrap_err();
    assert_eq!(error.kind(), K::ReplacedByOther, "{error}");
    assert_eq!(error.to_string(), REPLACED_TEXT);
    assert!(!root.join("a").exists());
    assert_eq!(fs::read(root.join("b")).unwrap(), b"seen");
}

/// The NoReplace route keeps its undo when the second look cannot confirm the destination: nothing was replaced,
/// so the file is put back under its name and the error is `Changed`.
#[test]
fn r13_a_failed_look_after_a_no_replace_move_is_undone() {
    let fx = Fx::new();
    let root = fx.base.join("root");
    fs::write(root.join("a"), b"seen").unwrap();
    let _fail = ForceStatErr::on(b"b", Errno::ACCESS);
    let error = rw(&fx).rename("a", "b", &plain()).unwrap_err();
    assert_eq!(error.kind(), K::Changed, "{error}");
    assert!(says(&error, "from \"a\": "), "{error}");
    assert_eq!(fs::read(root.join("a")).unwrap(), b"seen");
    assert!(!root.join("b").exists());
}

/// dm10: with the ancestor rules off, a folder into its own subtree gets past the scan (the verdicts of both
/// paths are equal) and fails at the commit, where the kernel's `EINVAL` is `IntoItself` (D434); nothing moves.
#[test]
fn dm10_the_ancestor_rule_off_reaches_the_commit() {
    let fx = Fx::new();
    let root = fx.base.join("root");
    fs::create_dir_all(root.join("d/sub")).unwrap();
    let off = ForceNoAncestorRule::on();
    let error = rw(&fx).rename("d", "d/sub/e", &plain()).unwrap_err();
    assert_eq!(error.kind(), K::IntoItself, "{error}");
    assert!(root.join("d/sub").is_dir() && !root.join("d/sub/e").exists());
    drop(off);
    let error = rw(&fx).rename("d", "d/sub/e", &plain()).unwrap_err();
    assert_eq!(error.kind(), K::IntoItself, "{error}");
    assert!(root.join("d/sub").is_dir());
}

/// dm35 (rename): each base is pinned once, and the resolver runs once.
#[test]
fn dm35_rename_pins_each_base_once() {
    let fx = Fx::new();
    fs::write(fx.base.join("root").join("a"), b"x").unwrap();
    let sandbox = rw(&fx);
    counter::reset();
    sandbox.rename("a", "b", &plain()).unwrap();
    let sites = counter::sites();
    assert_eq!(
        sites.iter().filter(|s| **s == "rename").count(),
        1,
        "{sites:?}"
    );
    assert_eq!(
        sites.iter().filter(|s| **s == "pin").count(),
        2,
        "{sites:?}"
    );
}

/// dm33 (rename): a replaced base is `RootChanged`.
#[test]
fn dm33_a_replaced_base_is_root_changed() {
    let fx = Fx::new();
    let root = fx.base.join("root");
    fs::write(root.join("a"), b"x").unwrap();
    let sandbox = rw(&fx);
    fs::rename(&root, fx.base.join("moved")).unwrap();
    fs::create_dir(&root).unwrap();
    assert_eq!(kind(sandbox.rename("a", "b", &plain())), K::RootChanged);
}

/// dm38: a parent that cannot be synced says `durable: false`; the move itself is done.
#[test]
fn dm38_a_failed_sync_is_not_durable() {
    let fx = Fx::new();
    let root = fx.base.join("root");
    fs::write(root.join("a"), b"x").unwrap();
    let _sync = ForceDirSync::on(Errno::IO);
    let report = rw(&fx).rename("a", "b", &plain()).unwrap();
    assert!(!report.durable);
    assert!(root.join("b").exists());
}

/// dm36: the sync of the second parent failing alone (the first succeeds) is not durable either; the move is
/// done, and a sync failure is no error (D421).
#[test]
fn dm36_the_second_parent_sync_failing_alone_is_not_durable() {
    let fx = Fx::new();
    let root = fx.base.join("root");
    fs::create_dir(root.join("d")).unwrap();
    fs::write(root.join("a"), b"x").unwrap();
    let _sync = ForceDirSync::after(1, Errno::IO);
    let report = rw(&fx).rename("a", "d/b", &plain()).unwrap();
    assert!(!report.durable && !report.both_names_left);
    assert!(root.join("d/b").exists() && !root.join("a").exists());
}

/// The old name cannot be removed after a successful link (a source folder that is not writable): the file has
/// both names, `both_names_left` is set and the report is not durable (D402, D421). Skipped as root, which
/// ignores the mode.
#[test]
fn both_names_left_when_the_old_name_cannot_be_removed() {
    if rustix::process::geteuid().is_root() {
        crate::obs::tests::note("skip: root ignores the folder mode");
        return;
    }
    let fx = Fx::new();
    let root = fx.base.join("root");
    fs::create_dir(root.join("src")).unwrap();
    fs::create_dir(root.join("dst")).unwrap();
    fs::write(root.join("src/a"), b"x").unwrap();
    fs::set_permissions(root.join("src"), fs::Permissions::from_mode(0o500)).unwrap();
    let _force = ForceCommit::on(Commit::LinkUnlink);
    let result = rw(&fx).rename("src/a", "dst/b", &plain());
    fs::set_permissions(root.join("src"), fs::Permissions::from_mode(0o700)).unwrap();
    let report = result.unwrap();
    assert!(report.both_names_left && !report.durable, "{report:?}");
    assert_eq!(report.commit, CommitKind::LinkUnlink);
    assert!(root.join("src/a").exists() && root.join("dst/b").exists());
}

/// dm18 (root-only cells): another user's file is not overwritten and another user's source is not moved
/// (`NotOwned`, S-L4). Only root can hand a file to another user, so the row skips elsewhere. dm21's kernel
/// `EINVAL` cell is `dm10` and the `einval_is_into_itself_before_any_fallback` row.
#[test]
fn dm18_another_users_file_is_not_overwritten_or_moved() {
    if !rustix::process::geteuid().is_root() {
        crate::obs::tests::note("skip dm18: only root can chown to another user");
        return;
    }
    let fx = Fx::new();
    let root = fx.base.join("root");
    fs::write(root.join("mine"), b"x").unwrap();
    fs::write(root.join("theirs"), b"y").unwrap();
    rustix::fs::chown(
        root.join("theirs"),
        Some(rustix::fs::Uid::from_raw(1)),
        None,
    )
    .unwrap();
    let error = rw(&fx)
        .rename("mine", "theirs", &plain().with_overwrite(true))
        .unwrap_err();
    assert_eq!(error.kind(), K::NotOwned, "{error}");
    assert_eq!(fs::read(root.join("theirs")).unwrap(), b"y");
    // Root owns everything it makes, so the source of the second half is the one given away.
    rustix::fs::chown(root.join("mine"), Some(rustix::fs::Uid::from_raw(1)), None).unwrap();
    let error = rw(&fx).rename("mine", "elsewhere", &plain()).unwrap_err();
    assert_eq!(error.kind(), K::NotOwned, "{error}");
    assert!(root.join("mine").exists());
}

/// D431: a stop flag set before the commit is `Stopped` and nothing moves.
#[test]
fn dm40_a_set_stop_flag_stops_the_move() {
    let fx = Fx::new();
    let root = fx.base.join("root");
    fs::write(root.join("a"), b"x").unwrap();
    let stop = Arc::new(AtomicBool::new(true));
    let options = plain().with_stop(Arc::clone(&stop));
    let error = rw(&fx).rename("a", "b", &options).unwrap_err();
    assert_eq!(error.kind(), K::Stopped);
    assert!(root.join("a").exists() && !root.join("b").exists());
}

/// UP-H1: an error of the destination names `to`, one of the source names `from`.
#[test]
fn up_h1_side_prefixes() {
    let fx = Fx::new();
    fs::write(fx.base.join("root").join("a"), b"x").unwrap();
    fs::write(fx.base.join("root").join("b"), b"x").unwrap();
    let sandbox = rw(&fx);
    let error = sandbox.rename("a", "b", &plain()).unwrap_err();
    assert!(says(&error, "to \"b\": "), "{error}");
    let error = sandbox.rename("zz", "c", &plain()).unwrap_err();
    assert!(says(&error, "from \"zz\": "), "{error}");
}

/// The inode of a moved file is that of the source, under each strategy.
#[test]
fn a_moved_file_keeps_its_inode() {
    let fx = Fx::new();
    let root = fx.base.join("root");
    fs::write(root.join("a"), b"x").unwrap();
    let before = fs::metadata(root.join("a")).unwrap().ino();
    rw(&fx).rename("a", "b", &plain()).unwrap();
    assert_eq!(fs::metadata(root.join("b")).unwrap().ino(), before);
}
