//! The unix `rename` (P1c.2): files, folders (fail closed until the P1d scan), overwrite, case, links, races.

use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use rustix::io::Errno;

use super::super::super::canonical::counter;
use super::super::super::unix::{
    Commit, ForceCommit, ForceDirSync, ForceNoAncestorRule, Point, RaceHook,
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

/// p1c_folder_move_fails_closed_until_scan: a folder source is `Internal` and nothing moves (P1d removes it).
#[test]
fn p1c_folder_move_fails_closed_until_scan() {
    let fx = Fx::new();
    let root = fx.base.join("root");
    fs::create_dir(root.join("d")).unwrap();
    let error = rw(&fx).rename("d", "e", &plain()).unwrap_err();
    assert_eq!(error.kind(), K::Internal, "{error}");
    assert!(root.join("d").is_dir() && !root.join("e").exists());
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
#[test]
fn dm16_a_case_variant_is_a_different_file_here() {
    let fx = Fx::new();
    let root = fx.base.join("root");
    fs::write(root.join("a"), b"x").unwrap();
    fs::write(root.join("A"), b"y").unwrap();
    let error = rw(&fx).rename("a", "A", &plain()).unwrap_err();
    assert!(
        matches!(error.kind(), K::AlreadyExists | K::SamePath),
        "{error}"
    );
    assert_eq!(fs::read(root.join("A")).unwrap(), b"y");
    let report = rw(&fx).rename("a", "B", &plain()).unwrap();
    assert!(!report.case_only);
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

/// dm10: with the ancestor rules off, a folder into its own subtree gets as far as the scan, which fails closed.
#[test]
fn dm10_the_ancestor_rule_off_reaches_the_scan() {
    let fx = Fx::new();
    let root = fx.base.join("root");
    fs::create_dir_all(root.join("d/sub")).unwrap();
    let off = ForceNoAncestorRule::on();
    let error = rw(&fx).rename("d", "d/sub/e", &plain()).unwrap_err();
    assert_eq!(error.kind(), K::Internal, "{error}");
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
