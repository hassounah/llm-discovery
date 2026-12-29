//! Table tests of the pure rules in `change.rs` (0012, P0.3): the pure halves of dm09, dm13, dm14, dm15, dm21
//! and dm44.

use std::io;

use super::super::EntryKind;
use super::super::change::{
    Guards, case_only, contains_protected, deny_diff, io_kind_map, pair_rule,
};
use super::super::deny::{DenyHits, KindSet};
use super::super::error::{DenyKind, SandboxErrorKind as K};

fn set(kinds: &[DenyKind]) -> KindSet {
    let mut set = KindSet::empty();
    for kind in kinds {
        set.insert(*kind);
    }
    set
}

fn hits(path: &[DenyKind], last: &[DenyKind]) -> DenyHits {
    DenyHits {
        path: set(path),
        last: set(last),
    }
}

fn parts(path: &str) -> Vec<&str> {
    path.split('/').filter(|c| !c.is_empty()).collect()
}

// dm09 (pure half): the ContainsProtected rule.

fn guards() -> Guards {
    Guards::new([
        parts("home/u/proj"),
        parts("home/u"),
        parts("home/u/.config/llm-discovery"),
        parts("srv/data/Out"),
    ])
}

#[test]
fn a_guard_and_its_ancestors_are_protected() {
    let guards = guards();
    for path in [
        "home/u/proj",
        "home/u",
        "home",
        "home/u/.config/llm-discovery",
        "home/u/.config",
        "srv/data/Out",
        "srv/data",
        "srv",
    ] {
        assert!(contains_protected(&parts(path), &guards), "{path}");
    }
}

#[test]
fn a_child_or_a_sibling_of_a_guard_is_not_protected() {
    let guards = guards();
    for path in [
        "home/u/proj/src",
        "home/u/other",
        "home/v",
        "srv/data/in",
        "srv/data/Out/sub",
        "tmp",
    ] {
        assert!(!contains_protected(&parts(path), &guards), "{path}");
    }
}

#[test]
fn the_root_is_an_ancestor_of_every_guard() {
    assert!(contains_protected(&[], &guards()));
    assert!(!contains_protected(&[], &Guards::default()));
}

#[test]
fn no_guard_protects_nothing() {
    assert!(!contains_protected(&parts("home/u"), &Guards::default()));
}

/// The comparison is the deny fold on every platform: case, Unicode form, and trailing dots and spaces.
#[test]
fn guards_compare_under_the_deny_fold() {
    let guards = guards();
    for path in [
        "HOME/U/PROJ",
        "home/u/Proj.",
        "home/u/proj ",
        "Srv/DATA/out",
        "home/U/.CONFIG",
    ] {
        assert!(contains_protected(&parts(path), &guards), "{path}");
    }
    let accented = Guards::new([["caf\u{e9}"]]);
    assert!(contains_protected(&["cafe\u{301}"], &accented));
}

// dm13 (pure half): the pair rules.

#[test]
fn the_same_path_is_refused() {
    assert_eq!(
        pair_rule(&parts("a/b/c"), &parts("a/b/c")),
        Some(K::SamePath)
    );
    // The deny fold equates these, so they are one path.
    assert_eq!(
        pair_rule(&parts("a/report.pdf"), &parts("a/report.pdf ")),
        Some(K::SamePath)
    );
    assert_eq!(
        pair_rule(&parts("a/Report.PDF"), &parts("a/report.pdf")),
        Some(K::SamePath)
    );
}

#[test]
fn a_destination_below_the_source_is_into_itself() {
    assert_eq!(
        pair_rule(&parts("a/b"), &parts("a/b/c")),
        Some(K::IntoItself)
    );
    assert_eq!(
        pair_rule(&parts("a/b"), &parts("a/B/c/d")),
        Some(K::IntoItself)
    );
}

#[test]
fn other_pairs_pass_the_lexical_rules() {
    for (from, to) in [
        ("a/b", "a/c"),
        ("a/b/c", "a/b"),
        ("a/b", "a/bc"),
        ("a/b", "x/b"),
        ("a/b/c", "d"),
    ] {
        assert_eq!(pair_rule(&parts(from), &parts(to)), None, "{from} {to}");
    }
}

// dm14 (pure half): the case-only rename.

#[test]
fn a_case_only_rename_needs_one_identity_and_one_name() {
    // The same identity, equal under the fold: a folder, or a file with one name.
    assert!(case_only(7, 7, EntryKind::Dir, Some(5), true));
    assert!(case_only(7, 7, EntryKind::File, Some(1), true));
    assert!(case_only(7, 7, EntryKind::Symlink, Some(1), true));
    // Two hard links in one parent look the same and are not one entry.
    assert!(!case_only(7, 7, EntryKind::File, Some(2), true));
    // An unknown link count (Windows) fails closed for a file, and not for a folder.
    assert!(!case_only(7, 7, EntryKind::File, None, true));
    assert!(case_only(7, 7, EntryKind::Dir, None, true));
    // Different identities: a case-sensitive volume, an ordinary move.
    assert!(!case_only(7, 8, EntryKind::File, Some(1), true));
    // The names are not equal under the fold.
    assert!(!case_only(7, 7, EntryKind::File, Some(1), false));
}

// dm15 (pure half): the errno maps of the rename.

#[cfg(unix)]
mod errno {
    use rustix::io::Errno;

    use super::super::super::change::{
        RenameCtx, RenameFail, UnlinkFail, rename_errno, unlink_errno,
    };
    use super::*;

    fn ctx(into_itself: bool, file_link_route: bool) -> RenameCtx {
        RenameCtx {
            into_itself,
            file_link_route,
        }
    }

    #[test]
    fn rename_errnos_map_as_d434_says() {
        let plain = ctx(false, false);
        assert_eq!(
            rename_errno(Errno::XDEV, plain),
            RenameFail::Kind(K::CrossDevice)
        );
        assert_eq!(
            rename_errno(Errno::EXIST, plain),
            RenameFail::Kind(K::AlreadyExists)
        );
        assert_eq!(
            rename_errno(Errno::NOTEMPTY, plain),
            RenameFail::Kind(K::AlreadyExists)
        );
        assert_eq!(
            rename_errno(Errno::NOTDIR, plain),
            RenameFail::Kind(K::NotReplaced)
        );
        assert_eq!(
            rename_errno(Errno::ISDIR, plain),
            RenameFail::Kind(K::NotReplaced)
        );
        assert_eq!(
            rename_errno(Errno::BUSY, plain),
            RenameFail::Io(io::Error::from(Errno::BUSY).kind())
        );
        assert_eq!(
            rename_errno(Errno::NOENT, plain),
            RenameFail::Io(io::ErrorKind::NotFound)
        );
    }

    #[test]
    fn einval_is_into_itself_first_and_unsupported_only_otherwise() {
        assert_eq!(
            rename_errno(Errno::INVAL, ctx(true, false)),
            RenameFail::Kind(K::IntoItself)
        );
        // Into itself wins over the link route.
        assert_eq!(
            rename_errno(Errno::INVAL, ctx(true, true)),
            RenameFail::Kind(K::IntoItself)
        );
        assert_eq!(
            rename_errno(Errno::INVAL, ctx(false, false)),
            RenameFail::Fallback
        );
    }

    #[test]
    fn a_missing_call_falls_back() {
        for errno in [Errno::NOSYS, Errno::NOTSUP, Errno::OPNOTSUPP] {
            for plain in [ctx(false, false), ctx(true, false), ctx(false, true)] {
                assert_eq!(
                    rename_errno(errno, plain),
                    RenameFail::Fallback,
                    "{errno:?}"
                );
            }
        }
    }

    #[test]
    fn eperm_falls_back_only_on_the_file_link_route() {
        assert_eq!(
            rename_errno(Errno::PERM, ctx(false, true)),
            RenameFail::Fallback
        );
        assert_eq!(
            rename_errno(Errno::PERM, ctx(false, false)),
            RenameFail::Io(io::ErrorKind::PermissionDenied)
        );
    }

    // dm21 (pure half): the errno map of the delete.

    #[test]
    fn unlink_errnos_map_as_d443_says() {
        use EntryKind::{Dir, File};
        for errno in [Errno::NOTEMPTY, Errno::EXIST] {
            assert_eq!(
                unlink_errno(errno, Dir, Some(Dir)),
                UnlinkFail::Kind(K::NotEmpty)
            );
        }
        // The wrong-flag errnos: a changed kind is `Changed`, the same kind is a permission problem.
        for errno in [Errno::ISDIR, Errno::NOTDIR, Errno::PERM] {
            assert_eq!(
                unlink_errno(errno, File, Some(Dir)),
                UnlinkFail::Kind(K::Changed),
                "{errno:?}"
            );
            assert_eq!(
                unlink_errno(errno, File, None),
                UnlinkFail::Kind(K::Changed),
                "{errno:?}"
            );
            assert_eq!(
                unlink_errno(errno, File, Some(File)),
                UnlinkFail::Io(io::ErrorKind::PermissionDenied),
                "{errno:?}"
            );
        }
        assert_eq!(
            unlink_errno(Errno::ACCESS, File, Some(File)),
            UnlinkFail::Io(io::ErrorKind::PermissionDenied)
        );
        assert_eq!(
            unlink_errno(Errno::BUSY, File, Some(File)),
            UnlinkFail::Io(io::Error::from(Errno::BUSY).kind())
        );
    }
}

#[test]
fn io_kinds_with_a_kind_of_their_own() {
    assert_eq!(
        io_kind_map(io::ErrorKind::CrossesDevices),
        Some(K::CrossDevice)
    );
    assert_eq!(
        io_kind_map(io::ErrorKind::DirectoryNotEmpty),
        Some(K::NotEmpty)
    );
    for kind in [
        io::ErrorKind::PermissionDenied,
        io::ErrorKind::NotFound,
        io::ErrorKind::AlreadyExists,
        io::ErrorKind::Other,
    ] {
        assert_eq!(io_kind_map(kind), None, "{kind:?}");
    }
}

// dm44 (pure half): the comparator.

#[test]
fn equal_verdicts_have_no_difference() {
    let same = hits(&[DenyKind::AutoRun], &[DenyKind::Secret]);
    assert_eq!(deny_diff(same, same), None);
    assert_eq!(deny_diff(DenyHits::default(), DenyHits::default()), None);
}

#[test]
fn the_difference_is_the_strongest_kind_in_evaluates_order() {
    let none = DenyHits::default();
    assert_eq!(
        deny_diff(none, hits(&[DenyKind::AutoRun], &[])),
        Some(DenyKind::AutoRun)
    );
    // `SystemDir`, then `Protected`, then `Secret`, then `AutoRun`.
    let all = [
        DenyKind::AutoRun,
        DenyKind::Secret,
        DenyKind::Protected,
        DenyKind::SystemDir,
    ];
    for (at, strongest) in all.iter().enumerate() {
        assert_eq!(
            deny_diff(hits(&all[..=at], &[]), none),
            Some(*strongest),
            "{strongest:?}"
        );
        // The same when the kinds come from the `Final` rules, or from both sets.
        assert_eq!(deny_diff(hits(&[], &all[..=at]), none), Some(*strongest));
    }
    assert_eq!(
        deny_diff(hits(&[DenyKind::AutoRun], &[DenyKind::SystemDir]), none),
        Some(DenyKind::SystemDir)
    );
    // The difference is symmetric: a kind only on the old side, or only on the new side.
    let secret = hits(&[DenyKind::Secret], &[]);
    assert_eq!(deny_diff(secret, none), Some(DenyKind::Secret));
    assert_eq!(deny_diff(none, secret), Some(DenyKind::Secret));
}

/// A `Final` hit on both sides cannot mask a prefix-form difference: the two sets are compared apart.
#[test]
fn a_final_hit_does_not_mask_a_path_difference() {
    let old = hits(&[], &[DenyKind::Secret]);
    let new = hits(&[DenyKind::Protected], &[DenyKind::Secret]);
    assert_eq!(deny_diff(old, new), Some(DenyKind::Protected));
    // And the other way round: a difference in `last` shows although `path` is equal.
    let old = hits(&[DenyKind::AutoRun], &[]);
    let new = hits(&[DenyKind::AutoRun], &[DenyKind::Secret]);
    assert_eq!(deny_diff(old, new), Some(DenyKind::Secret));
}

/// A kind on one side in `path` and on the other in `last` is a difference in both sets.
#[test]
fn a_kind_that_moves_between_path_and_last_is_a_difference() {
    let old = hits(&[DenyKind::Secret], &[]);
    let new = hits(&[], &[DenyKind::Secret]);
    assert_eq!(deny_diff(old, new), Some(DenyKind::Secret));
}
