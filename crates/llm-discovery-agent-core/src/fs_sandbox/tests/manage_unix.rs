//! Tests of the unix delete and move (`unix_change.rs`, 0012, P1). The seam row comes first: every stub fails
//! closed, and the row is rewritten as each body lands.

use std::fs;
use std::os::unix::fs::symlink;
use std::path::PathBuf;

use rustix::io::Errno;

use super::super::canonical::{CanonicalDir, probe};
use super::super::change::Guards;
use super::super::error::{DenyKind, Op, SandboxErrorKind};
use super::super::permit::Rest;
use super::super::unix::ForceEuid;
use super::super::unix_change;
use super::super::{
    Access, AllowedEntry, EntryKind, RemoveOptions, RenameOptions, Sandbox, SandboxError, Standing,
};

/// A base with a `root` (anchor and entry), an `outside` and a `home`, all canonical.
struct Fx {
    _tmp: tempfile::TempDir,
    base: PathBuf,
    root: CanonicalDir,
}

impl Fx {
    fn new() -> Self {
        let tmp = tempfile::tempdir().unwrap();
        let base = fs::canonicalize(tmp.path()).unwrap();
        for name in ["root", "outside", "home"] {
            fs::create_dir(base.join(name)).unwrap();
        }
        let root = CanonicalDir::new(base.join("root")).unwrap();
        Self {
            _tmp: tmp,
            base,
            root,
        }
    }

    fn builder(&self, access: Access) -> super::super::SandboxBuilder {
        Sandbox::builder(self.root.clone())
            .entry(AllowedEntry::new(self.root.clone(), access))
            .home(self.base.join("home"))
    }

    fn sandbox(&self, access: Access) -> Sandbox {
        self.builder(access).no_protected_dirs().build().unwrap()
    }

    /// An absolute input below `outside`.
    fn out(&self, rel: &str) -> String {
        self.base
            .join("outside")
            .join(rel)
            .to_str()
            .unwrap()
            .to_owned()
    }
}

fn kind<T: std::fmt::Debug>(result: Result<T, SandboxError>) -> SandboxErrorKind {
    result.unwrap_err().kind()
}

/// D414: a remove below an entry resolves the parent and lstats the name. A file is `Allowed` with its kind; a
/// folder and a link are valid targets that are never offered a dir grant; a missing name is `NotFound`; a read
/// entry gives `NeedsWrite`; a link in the middle is `Symlink`.
#[test]
fn p1a2_check_remove_below_an_entry() {
    let fx = Fx::new();
    let root = fx.base.join("root");
    fs::create_dir_all(root.join("d")).unwrap();
    fs::write(root.join("d").join("f"), b"x").unwrap();
    fs::create_dir(root.join("sub")).unwrap();
    symlink(root.join("d"), root.join("l")).unwrap();
    let sandbox = fx.sandbox(Access::ReadWrite);

    let file = sandbox.check_remove("d/f").unwrap();
    assert_eq!(file.standing(), Standing::Allowed);
    assert_eq!(file.target_kind(), Some(EntryKind::File));
    assert!(file.target_exists());
    assert_eq!(file.display(), "d/f");
    assert_eq!(file.dir().path(), root.join("d"));
    assert_eq!(file.canonical_rest, ["f"]);
    assert!(file.always_eligible());
    assert!(file.grant_dir().is_some());

    let folder = sandbox.check_remove("sub").unwrap();
    assert_eq!(folder.target_kind(), Some(EntryKind::Dir));
    assert!(!folder.always_eligible());
    assert!(folder.grant_dir().is_none());

    let link = sandbox.check_remove("l").unwrap();
    assert_eq!(link.target_kind(), Some(EntryKind::Symlink));
    assert!(link.grant_dir().is_none());

    assert_eq!(
        kind(sandbox.check_remove("d/nope")),
        SandboxErrorKind::NotFound
    );
    assert_eq!(
        kind(sandbox.check_remove("nope/f")),
        SandboxErrorKind::NotFound
    );
    assert_eq!(kind(sandbox.check_remove("l/f")), SandboxErrorKind::Symlink);
    assert_eq!(
        kind(sandbox.check_remove("d/f/x")),
        SandboxErrorKind::NotADirectory
    );

    let read = fx.sandbox(Access::Read);
    assert_eq!(
        read.check_remove("d/f").unwrap().standing(),
        Standing::NeedsWrite
    );
}

/// dm34, dp10: outside, the canonical parent plus the raw name is shown, never a link's target, and no state is
/// refused (a missing source, an existing destination).
#[test]
fn dm34_outside_paths_show_the_canonical_parent_and_refuse_no_state() {
    let fx = Fx::new();
    let outside = fx.base.join("outside");
    fs::write(outside.join("target"), b"t").unwrap();
    symlink(outside.join("target"), outside.join("l")).unwrap();
    fs::write(outside.join("a"), b"a").unwrap();
    fs::write(outside.join("b"), b"b").unwrap();
    fs::create_dir(outside.join("dir")).unwrap();
    let sandbox = fx.sandbox(Access::ReadWrite);

    let link = sandbox.check_remove(&fx.out("l")).unwrap();
    assert_eq!(link.standing(), Standing::Outside);
    assert_eq!(link.target_kind(), Some(EntryKind::Symlink));
    assert_eq!(link.display(), outside.join("l").to_str().unwrap());
    assert!(!link.display().contains("target"));
    assert!(link.grant_dir().is_none());

    assert!(sandbox.check_remove(&fx.out("missing")).is_ok());
    let moved = sandbox
        .check_move(&fx.out("a"), &fx.out("b"), &RenameOptions::new())
        .unwrap();
    assert_eq!(moved.destination().standing(), Standing::Outside);
    assert!(moved.destination().target_exists());
    let onto_dir = sandbox
        .check_move(
            &fx.out("a"),
            &fx.out("dir"),
            &RenameOptions::new().with_overwrite(true),
        )
        .unwrap();
    assert!(onto_dir.destination().target_exists());
    assert!(
        sandbox
            .check_move(&fx.out("missing"), &fx.out("b"), &RenameOptions::new())
            .is_ok()
    );
}

/// dp09: inside an entry the three state refusals are denied before any prompt, with the side named.
#[test]
fn dp09_state_refusals_below_an_entry_name_their_side() {
    let fx = Fx::new();
    let root = fx.base.join("root");
    fs::write(root.join("a"), b"a").unwrap();
    fs::write(root.join("b"), b"b").unwrap();
    fs::create_dir(root.join("d")).unwrap();
    symlink(root.join("a"), root.join("l")).unwrap();
    let sandbox = fx.sandbox(Access::ReadWrite);
    let plain = RenameOptions::new();
    let over = RenameOptions::new().with_overwrite(true);

    let error = sandbox.check_move("nope", "c", &plain).unwrap_err();
    assert_eq!(error.kind(), SandboxErrorKind::NotFound);
    assert!(error.to_string().starts_with("from \"nope\": "), "{error}");

    let error = sandbox.check_move("a", "b", &plain).unwrap_err();
    assert_eq!(error.kind(), SandboxErrorKind::AlreadyExists);
    assert!(error.to_string().starts_with("to \"b\": "), "{error}");

    for target in ["d", "l"] {
        assert_eq!(
            kind(sandbox.check_move("a", target, &over)),
            SandboxErrorKind::NotReplaced,
            "{target}"
        );
        assert_eq!(
            kind(sandbox.check_move("a", target, &plain)),
            SandboxErrorKind::AlreadyExists,
            "{target}"
        );
    }
    assert!(sandbox.check_move("a", "b", &over).is_ok());
    assert!(sandbox.check_move("a", "c", &plain).is_ok());
}

/// dm21 (lexical): the same path, the same path with a trailing space (`deny_fold`), and a destination below
/// the source. The error names the destination side.
#[test]
fn dm21_the_pair_rules_name_the_destination() {
    let fx = Fx::new();
    let root = fx.base.join("root");
    fs::create_dir(root.join("d")).unwrap();
    fs::write(root.join("a"), b"a").unwrap();
    let sandbox = fx.sandbox(Access::ReadWrite);
    let plain = RenameOptions::new();
    for (from, to, expected) in [
        ("a", "a", SandboxErrorKind::SamePath),
        ("a", "a ", SandboxErrorKind::SamePath),
        ("d", "d/sub", SandboxErrorKind::IntoItself),
        ("d", "d/sub/deeper", SandboxErrorKind::IntoItself),
    ] {
        let error = sandbox.check_move(from, to, &plain).unwrap_err();
        assert_eq!(error.kind(), expected, "{from} {to}");
        assert!(
            error.to_string().starts_with(&format!("to \"{to}\": ")),
            "{error}"
        );
    }
}

/// PS-H3 (fix of P1a.2): case variants outside every entry give the same answer in every state of the disk, and
/// the pair is never looked up (no `LstatFacts` probe): the identity decision waits for tool time.
// The default APFS volume is case-insensitive, so `A.txt` cannot be a second name beside `a.txt` there.
#[cfg(not(target_vendor = "apple"))]
#[test]
fn ps_h3_case_variants_outside_an_entry_leak_no_state() {
    let fx = Fx::new();
    let outside = fx.base.join("outside");
    let sandbox = fx.sandbox(Access::ReadWrite);
    let (from, to) = (fx.out("a.txt"), fx.out("A.txt"));
    let facts_probes = || {
        probe::calls()
            .iter()
            .filter(|(call, _)| *call == probe::Call::LstatFacts)
            .count()
    };
    // The two names are each lstat'ed once, for `target_kind` (D414); a pair lookup would add more.
    for state in ["both missing", "one present", "two hard links"] {
        match state {
            "one present" => fs::write(outside.join("a.txt"), b"a").unwrap(),
            "two hard links" => {
                fs::hard_link(outside.join("a.txt"), outside.join("A.txt")).unwrap();
            }
            _ => {}
        }
        probe::clear();
        let moved = sandbox
            .check_move(&from, &to, &RenameOptions::new())
            .unwrap();
        assert!(!moved.case_only(), "{state}");
        assert_eq!(moved.source().standing(), Standing::Outside, "{state}");
        assert_eq!(facts_probes(), 2, "{state}");
    }
    // The parent missing: the same answer, and no name is looked at.
    let (from, to) = (fx.out("gone/a.txt"), fx.out("gone/A.txt"));
    probe::clear();
    let moved = sandbox
        .check_move(&from, &to, &RenameOptions::new())
        .unwrap();
    assert!(!moved.case_only());
    assert_eq!(facts_probes(), 0);
    // The same input twice stays a lexical `SamePath`.
    assert_eq!(
        kind(sandbox.check_move(&from, &from, &RenameOptions::new())),
        SandboxErrorKind::SamePath
    );
}

/// A once grant is bound to the kind of check that minted it: an approval to write `link` (which `check`
/// resolves to its target) does not let `remove("link")` run, and an approval to delete does not let a write
/// through. The matching kind still works.
#[test]
fn a_target_grant_is_bound_to_the_op_that_minted_it() {
    use super::super::lexical::Want;

    let fx = Fx::new();
    let outside = fx.base.join("outside");
    fs::write(outside.join("target"), b"keep").unwrap();
    symlink(outside.join("target"), outside.join("link")).unwrap();
    fs::write(outside.join("plain"), b"p").unwrap();
    let sandbox = fx.sandbox(Access::ReadWrite);
    let (link, plain) = (fx.out("link"), fx.out("plain"));

    // A write approval for the link name, which `check` resolves to the target.
    let write_grant = sandbox
        .check(&link, Access::ReadWrite)
        .unwrap()
        .grant_once();
    let granted = sandbox.with_grant(&write_grant).unwrap();
    assert!(granted.front(&link, Want::Write).is_ok());
    assert_eq!(
        kind(granted.front(&link, Want::Remove)),
        SandboxErrorKind::NotAllowed
    );
    assert_eq!(
        kind(granted.remove(&link, &RemoveOptions::new())),
        SandboxErrorKind::NotAllowed
    );
    assert_eq!(fs::read(outside.join("target")).unwrap(), b"keep");
    assert!(fs::symlink_metadata(outside.join("link")).is_ok());

    // A delete approval does not authorize a write, and works for a delete.
    let remove_grant = sandbox.check_remove(&plain).unwrap().grant_once();
    let granted = sandbox.with_grant(&remove_grant).unwrap();
    assert_eq!(
        kind(granted.front(&plain, Want::Write)),
        SandboxErrorKind::NotAllowed
    );
    assert_eq!(
        kind(granted.front(&plain, Want::File)),
        SandboxErrorKind::NotAllowed
    );
    assert!(granted.front(&plain, Want::Remove).is_ok());
    granted.remove(&plain, &RemoveOptions::new()).unwrap();
    assert!(!outside.join("plain").exists());

    // The delete approval of the link name removes the link, and never its target.
    let link_grant = sandbox.check_remove(&link).unwrap().grant_once();
    let granted = sandbox.with_grant(&link_grant).unwrap();
    let report = granted.remove(&link, &RemoveOptions::new()).unwrap();
    assert_eq!(report.kind, EntryKind::Symlink);
    assert_eq!(fs::read(outside.join("target")).unwrap(), b"keep");

    // The move halves are their own kinds too (P1c.2 adds the rename rows).
    fs::write(outside.join("m"), b"m").unwrap();
    let moved = sandbox
        .check_move(&fx.out("m"), &fx.out("n"), &RenameOptions::new())
        .unwrap();
    let from_grant = sandbox.with_grant(&moved.source().grant_once()).unwrap();
    assert!(from_grant.front(&fx.out("m"), Want::MoveFrom).is_ok());
    for want in [Want::Remove, Want::Write, Want::MoveTo] {
        assert_eq!(
            kind(from_grant.front(&fx.out("m"), want)),
            SandboxErrorKind::NotAllowed,
            "{want:?}"
        );
    }
    let to_grant = sandbox
        .with_grant(&moved.destination().grant_once())
        .unwrap();
    assert!(to_grant.front(&fx.out("n"), Want::MoveTo).is_ok());
    assert_eq!(
        kind(to_grant.front(&fx.out("n"), Want::MoveFrom)),
        SandboxErrorKind::NotAllowed
    );
}

/// dm16 (the check half): names that differ in case only. Where the volume is case-sensitive they are two
/// files, so the move is an ordinary one (`AlreadyExists` when `to` exists); two hard links of one file are
/// one object with two names, which is not a case-only rename.
// The default APFS volume is case-insensitive, so there `a.txt` to `A.txt` is a case-only rename.
#[cfg(not(target_vendor = "apple"))]
#[test]
fn dm16_case_variants_are_decided_by_identity() {
    let fx = Fx::new();
    let root = fx.base.join("root");
    fs::write(root.join("a.txt"), b"a").unwrap();
    let sandbox = fx.sandbox(Access::ReadWrite);
    let plain = RenameOptions::new();

    let moved = sandbox.check_move("a.txt", "A.txt", &plain).unwrap();
    assert!(!moved.case_only());
    assert!(!moved.destination().target_exists());

    fs::write(root.join("A.txt"), b"other").unwrap();
    assert_eq!(
        kind(sandbox.check_move("a.txt", "A.txt", &plain)),
        SandboxErrorKind::AlreadyExists
    );
    fs::remove_file(root.join("A.txt")).unwrap();
    fs::hard_link(root.join("a.txt"), root.join("A.txt")).unwrap();
    assert_eq!(
        kind(sandbox.check_move("a.txt", "A.txt", &plain)),
        SandboxErrorKind::SamePath
    );
}

/// D408 and D441 in the policy checks: a guarded dir and its ancestors, and the store of the app reached through
/// a link (SP-M6) are refused on the canonical pass too. The error shows the input only.
#[test]
fn dm09_guarded_dirs_are_refused_on_both_passes() {
    let fx = Fx::new();
    let cfg_parent = fx.base.join("outside").join("app");
    let cfg = cfg_parent.join("cfg");
    fs::create_dir_all(&cfg).unwrap();
    symlink(fx.base.join("outside"), fx.base.join("root").join("alias")).unwrap();
    symlink(fx.base.join("outside"), fx.base.join("link")).unwrap();
    let sandbox = fx.builder(Access::ReadWrite).protect(&cfg).build().unwrap();
    let plain = RenameOptions::new();

    let via_link = fx.base.join("link").join("app");
    let via_link = via_link.to_str().unwrap();
    assert_eq!(
        kind(sandbox.check_remove(via_link)),
        SandboxErrorKind::ContainsProtected
    );
    assert_eq!(
        kind(sandbox.check_remove(&format!("{via_link}/cfg"))),
        SandboxErrorKind::Denied(DenyKind::Protected)
    );
    assert_eq!(
        kind(sandbox.check_move(via_link, &fx.out("x"), &plain)),
        SandboxErrorKind::ContainsProtected
    );
    let error = sandbox
        .check_move(&fx.out("x"), via_link, &plain)
        .unwrap_err();
    assert_eq!(error.kind(), SandboxErrorKind::ContainsProtected);
    let text = error.to_string();
    assert!(text.starts_with(&format!("to \"{via_link}\": ")), "{text}");
    assert!(!text.contains(cfg_parent.to_str().unwrap()), "{text}");

    // The anchor and an entry are guarded, whatever the spelling.
    assert_eq!(
        kind(sandbox.check_remove(fx.root.path().to_str().unwrap())),
        SandboxErrorKind::ContainsProtected
    );
    let guarded = fx
        .sandbox(Access::ReadWrite)
        .with_guarded([CanonicalDir::new(fx.base.join("outside").join("app")).unwrap()]);
    assert_eq!(
        kind(guarded.check_remove(&fx.out("app"))),
        SandboxErrorKind::ContainsProtected
    );
    assert!(guarded.check_remove(&fx.out("app/cfg")).is_ok());
}

/// D408 in the body of a delete, as in a move: the real path of the parent plus the name is checked against the
/// guards even when the front half let the spelling pass. A guarded empty folder stays; with no guard it goes.
#[test]
fn dm09b_the_delete_body_refuses_a_guarded_folder_on_the_real_path() {
    let fx = Fx::new();
    let root = fx.base.join("root");
    fs::create_dir(root.join("g")).unwrap();
    let rest = Rest::for_test(vec!["g".to_owned()], Op::Delete);
    let guarded = Guards::new([root
        .join("g")
        .to_str()
        .unwrap()
        .split('/')
        .filter(|c| !c.is_empty())]);
    let error = unix_change::remove(&fx.root, &rest, &RemoveOptions::new(), &guarded).unwrap_err();
    assert_eq!(error.kind(), SandboxErrorKind::ContainsProtected, "{error}");
    assert!(root.join("g").is_dir());
    let ancestor = Guards::new([root
        .join("g/deeper")
        .to_str()
        .unwrap()
        .split('/')
        .filter(|c| !c.is_empty())]);
    let error = unix_change::remove(&fx.root, &rest, &RemoveOptions::new(), &ancestor).unwrap_err();
    assert_eq!(error.kind(), SandboxErrorKind::ContainsProtected, "{error}");
    unix_change::remove(&fx.root, &rest, &RemoveOptions::new(), &Guards::default()).unwrap();
    assert!(!root.join("g").exists());
}

/// BE-L1: a full, over-quota or read-only destination, and a failed look at it, are about `to`; the other errors of
/// the commit stay about `from`.
#[test]
fn dm41_destination_side_commit_errors_are_about_to() {
    use super::super::error::MoveSide;
    use super::super::unix_change::{CommitFail, commit_side};
    use std::io::ErrorKind as E;
    for kind in [E::StorageFull, E::QuotaExceeded, E::ReadOnlyFilesystem] {
        assert_eq!(commit_side(CommitFail::Io(kind)), MoveSide::To, "{kind:?}");
    }
    for errno in [Errno::NOSPC, Errno::DQUOT, Errno::ROFS, Errno::ACCESS] {
        assert_eq!(
            commit_side(CommitFail::AtDestination(errno)),
            MoveSide::To,
            "{errno:?}"
        );
    }
    for errno in [Errno::NOSPC, Errno::DQUOT, Errno::ROFS] {
        assert_eq!(commit_side(CommitFail::Errno(errno)), MoveSide::To);
    }
    assert_eq!(commit_side(CommitFail::Errno(Errno::IO)), MoveSide::From);
    assert_eq!(
        commit_side(CommitFail::Io(E::PermissionDenied)),
        MoveSide::From
    );
}

/// SA-L3: a symbolic link that another user owns is not deleted or moved (`NotOwned`), as a file or a folder is
/// not. The test user is made to look like another user (`ForceEuid`), so the row runs without root; with the
/// real user the same calls succeed.
#[test]
fn dm18b_another_users_link_is_not_deleted_or_moved() {
    let fx = Fx::new();
    let root = fx.base.join("root");
    symlink("nowhere", root.join("l")).unwrap();
    symlink("nowhere", root.join("k")).unwrap();
    let sandbox = fx.sandbox(Access::ReadWrite);
    let other = rustix::process::geteuid().as_raw() + 1;
    {
        let _other = ForceEuid::on(other);
        assert_eq!(
            kind(sandbox.remove("l", &RemoveOptions::new())),
            SandboxErrorKind::NotOwned
        );
        assert_eq!(
            kind(sandbox.rename("l", "m", &RenameOptions::new())),
            SandboxErrorKind::NotOwned
        );
        assert!(fs::symlink_metadata(root.join("l")).is_ok());
        assert!(fs::symlink_metadata(root.join("m")).is_err());
    }
    sandbox.remove("l", &RemoveOptions::new()).unwrap();
    sandbox.rename("k", "m", &RenameOptions::new()).unwrap();
    assert!(fs::symlink_metadata(root.join("l")).is_err());
    assert!(fs::symlink_metadata(root.join("m")).is_ok());
}

/// UP-H1: an outside `to` that is refused shows the model's input and no canonical path.
#[test]
fn up_h1_an_outside_destination_error_shows_the_input_only() {
    let fx = Fx::new();
    let ssh = fx.base.join("outside").join(".ssh");
    fs::create_dir(&ssh).unwrap();
    symlink(&ssh, fx.base.join("l")).unwrap();
    let sandbox = fx.sandbox(Access::ReadWrite);
    let input = fx.base.join("l").join("id_rsa");
    let input = input.to_str().unwrap();
    let error = sandbox
        .check_move("a", input, &RenameOptions::new())
        .unwrap_err();
    assert_eq!(error.kind(), SandboxErrorKind::Denied(DenyKind::Secret));
    let text = error.to_string();
    assert!(text.starts_with(&format!("to \"{input}\": ")), "{text}");
    assert!(!text.contains(ssh.to_str().unwrap()), "{text}");
}

/// A destination below a missing folder counts the levels `create_dirs` would make, and only with the option.
#[test]
fn p1a2_a_destination_counts_the_folders_create_dirs_makes() {
    let fx = Fx::new();
    fs::write(fx.base.join("root").join("a"), b"a").unwrap();
    let sandbox = fx.sandbox(Access::ReadWrite);
    let with = sandbox
        .check_move(
            "a",
            "new/deep/b",
            &RenameOptions::new().with_create_dirs(true),
        )
        .unwrap();
    assert_eq!(with.destination().created_dirs(), 2);
    assert!(!with.destination().always_eligible());
    let without = sandbox
        .check_move("a", "new/deep/b", &RenameOptions::new())
        .unwrap();
    assert_eq!(without.destination().created_dirs(), 0);
    assert_eq!(without.destination().canonical_rest, ["new", "deep", "b"]);
}

/// dm35: `check` sets `target_kind` from the lstat it already makes: one probe per component, and none more.
#[test]
fn dm35_check_makes_no_more_probes_than_before() {
    let fx = Fx::new();
    let root = fx.base.join("root");
    fs::create_dir(root.join("d")).unwrap();
    fs::write(root.join("d").join("f"), b"x").unwrap();
    let sandbox = fx.sandbox(Access::ReadWrite);
    probe::clear();
    let checked = sandbox.check("d/f", Access::ReadWrite).unwrap();
    assert_eq!(checked.target_kind(), Some(EntryKind::File));
    let calls = probe::calls();
    assert_eq!(
        calls
            .iter()
            .filter(|(c, _)| *c == probe::Call::LstatKind)
            .count(),
        2,
        "{calls:?}"
    );
    assert!(calls.iter().all(|(c, _)| *c != probe::Call::LstatFacts));
    let dir = sandbox.check("d", Access::ReadWrite).unwrap();
    assert_eq!(dir.target_kind(), Some(EntryKind::Dir));
    assert_eq!(
        sandbox
            .check("d/nope", Access::ReadWrite)
            .unwrap()
            .target_kind(),
        None
    );
}

mod rename;

/// Hooks and forced failures of the unix resolver, for the `remove` rows.
mod remove {
    use std::cell::RefCell;
    use std::os::unix::fs::PermissionsExt;
    use std::os::unix::net::UnixListener;
    use std::process::Command;
    use std::rc::Rc;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    use rustix::io::Errno;

    use super::super::super::canonical::counter;
    use super::super::super::unix::{ForceDirSync, ForceSpecial, ForceWalk, Point, RaceHook};
    use super::*;

    fn plain() -> RemoveOptions {
        RemoveOptions::new()
    }

    /// dm01: a file, a link to an outside file and an empty folder; the link's target is intact.
    #[test]
    fn dm01_a_file_a_link_and_an_empty_dir_are_deleted() {
        let fx = Fx::new();
        let root = fx.base.join("root");
        let outside = fx.base.join("outside").join("t");
        fs::write(&outside, b"keep").unwrap();
        fs::write(root.join("f"), b"abc").unwrap();
        symlink(&outside, root.join("l")).unwrap();
        fs::create_dir(root.join("d")).unwrap();
        let sandbox = fx.sandbox(Access::ReadWrite);

        let file = sandbox.remove("f", &plain()).unwrap();
        assert_eq!(
            (file.kind, file.size, file.link_count),
            (EntryKind::File, 3, Some(1))
        );
        assert_eq!(file.relative_display, "f");
        assert!(file.durable);
        let link = sandbox.remove("l", &plain()).unwrap();
        assert_eq!(link.kind, EntryKind::Symlink);
        assert_eq!(fs::read(&outside).unwrap(), b"keep");
        let dir = sandbox.remove("d", &plain()).unwrap();
        assert_eq!(
            (dir.kind, dir.size, dir.link_count),
            (EntryKind::Dir, 0, None)
        );
        for gone in ["f", "l", "d"] {
            assert!(fs::symlink_metadata(root.join(gone)).is_err(), "{gone}");
        }
    }

    /// dm02: a folder with something in it is `NotEmpty`, and nothing is removed.
    #[test]
    fn dm02_a_non_empty_dir_is_not_empty() {
        let fx = Fx::new();
        let root = fx.base.join("root");
        fs::create_dir(root.join("d")).unwrap();
        fs::write(root.join("d").join("f"), b"x").unwrap();
        let error = fx
            .sandbox(Access::ReadWrite)
            .remove("d", &plain())
            .unwrap_err();
        assert_eq!(error.kind(), SandboxErrorKind::NotEmpty);
        assert!(root.join("d").join("f").exists());
    }

    /// dm03: a FIFO and a socket are `NotRegular` with the delete wording, and nothing is removed.
    #[test]
    fn dm03_a_fifo_and_a_socket_are_not_regular() {
        let fx = Fx::new();
        let root = fx.base.join("root");
        assert!(
            Command::new("mkfifo")
                .arg(root.join("p"))
                .status()
                .unwrap()
                .success()
        );
        let _listener = UnixListener::bind(root.join("s")).unwrap();
        let sandbox = fx.sandbox(Access::ReadWrite);
        for name in ["p", "s"] {
            let error = sandbox.remove(name, &plain()).unwrap_err();
            assert_eq!(error.kind(), SandboxErrorKind::NotRegular, "{name}");
            assert!(error.to_string().contains("deleted"), "{error}");
            assert!(fs::symlink_metadata(root.join(name)).is_ok());
        }
    }

    /// dm05: a parent that is a link is `Symlink`, with both ways of opening it; the outside file is intact.
    #[test]
    fn dm05_a_parent_that_is_a_link_is_refused() {
        let fx = Fx::new();
        let root = fx.base.join("root");
        let outside = fx.base.join("outside");
        fs::write(outside.join("f"), b"keep").unwrap();
        symlink(&outside, root.join("d")).unwrap();
        let sandbox = fx.sandbox(Access::ReadWrite);
        for walk in [false, true] {
            let _guard = walk.then(ForceWalk::on);
            let error = sandbox.remove("d/f", &plain()).unwrap_err();
            assert_eq!(error.kind(), SandboxErrorKind::Symlink, "walk {walk}");
            assert!(outside.join("f").exists());
        }
    }

    /// dm06: the name swapped for a link to an outside file right before the unlink: the link is removed and the
    /// outside target is intact.
    #[test]
    fn dm06_a_name_swapped_to_a_link_removes_the_link_only() {
        let fx = Fx::new();
        let root = fx.base.join("root");
        let outside = fx.base.join("outside").join("t");
        fs::write(&outside, b"keep").unwrap();
        fs::write(root.join("f"), b"x").unwrap();
        let sandbox = fx.sandbox(Access::ReadWrite);
        let (victim, target) = (root.join("f"), outside.clone());
        let _hook = RaceHook::on(move |point, _| {
            if point == Point::BeforeUnlink {
                fs::remove_file(&victim).unwrap();
                symlink(&target, &victim).unwrap();
            }
        });
        let report = sandbox.remove("f", &plain()).unwrap();
        assert_eq!(report.kind, EntryKind::File);
        assert!(fs::symlink_metadata(root.join("f")).is_err());
        assert_eq!(fs::read(&outside).unwrap(), b"keep");
    }

    /// dm07: a folder swapped for a file right before the unlink is `Changed`, and the file is intact; so is a
    /// file swapped for a non-empty folder.
    #[test]
    fn dm07_a_name_swapped_to_another_kind_is_changed() {
        let fx = Fx::new();
        let root = fx.base.join("root");
        fs::create_dir(root.join("d")).unwrap();
        let sandbox = fx.sandbox(Access::ReadWrite);
        let victim = root.join("d");
        let hook = RaceHook::on(move |point, _| {
            if point == Point::BeforeUnlink {
                fs::remove_dir(&victim).unwrap();
                fs::write(&victim, b"file").unwrap();
            }
        });
        let error = sandbox.remove("d", &plain()).unwrap_err();
        assert_eq!(error.kind(), SandboxErrorKind::Changed);
        assert_eq!(fs::read(root.join("d")).unwrap(), b"file");
        drop(hook);

        fs::remove_file(root.join("d")).unwrap();
        fs::write(root.join("g"), b"x").unwrap();
        let victim = root.join("g");
        let _hook = RaceHook::on(move |point, _| {
            if point == Point::BeforeUnlink {
                fs::remove_file(&victim).unwrap();
                fs::create_dir(&victim).unwrap();
                fs::write(victim.join("x"), b"x").unwrap();
            }
        });
        let error = sandbox.remove("g", &plain()).unwrap_err();
        assert_eq!(error.kind(), SandboxErrorKind::Changed);
        assert!(root.join("g").join("x").exists());
    }

    /// dm08: the protected store, its files and its dir are denied for a delete.
    #[test]
    fn dm08_the_protected_store_is_denied() {
        let fx = Fx::new();
        let cfg = fx.base.join("root").join("cfg");
        fs::create_dir_all(cfg.join("llm-discovery")).unwrap();
        fs::write(cfg.join("llm-discovery").join("allowed-dirs.json"), b"{}").unwrap();
        let sandbox = fx.builder(Access::ReadWrite).protect(&cfg).build().unwrap();
        for path in [
            "cfg/llm-discovery/allowed-dirs.json",
            "cfg/llm-discovery/.lock",
            "cfg/llm-discovery",
            "cfg",
        ] {
            let kind = sandbox.remove(path, &plain()).unwrap_err().kind();
            assert!(
                matches!(
                    kind,
                    SandboxErrorKind::Denied(DenyKind::Protected)
                        | SandboxErrorKind::ContainsProtected
                ),
                "{path}: {kind:?}"
            );
        }
        assert!(cfg.join("llm-discovery").join("allowed-dirs.json").exists());
    }

    /// dm17: a file with two names is deleted, one name only, and the report says so.
    #[test]
    fn dm17_a_file_with_two_links_is_deleted_by_name() {
        let fx = Fx::new();
        let root = fx.base.join("root");
        fs::write(root.join("a"), b"x").unwrap();
        fs::hard_link(root.join("a"), root.join("b")).unwrap();
        let report = fx.sandbox(Access::ReadWrite).remove("a", &plain()).unwrap();
        assert_eq!(report.link_count, Some(2));
        assert_eq!(fs::read(root.join("b")).unwrap(), b"x");
    }

    /// dm28: a special file system (forced, as for `/proc`) is refused.
    #[test]
    fn dm28_a_special_file_system_is_refused() {
        let fx = Fx::new();
        fs::write(fx.base.join("root").join("f"), b"x").unwrap();
        let _special = ForceSpecial::on();
        let error = fx
            .sandbox(Access::ReadWrite)
            .remove("f", &plain())
            .unwrap_err();
        assert_eq!(error.kind(), SandboxErrorKind::SpecialFilesystem);
        assert!(fx.base.join("root").join("f").exists());
    }

    /// dm33: a base that was replaced after the sandbox was built is `RootChanged`.
    #[test]
    fn dm33_a_replaced_base_is_root_changed() {
        let fx = Fx::new();
        let root = fx.base.join("root");
        fs::write(root.join("f"), b"x").unwrap();
        let sandbox = fx.sandbox(Access::ReadWrite);
        fs::rename(&root, fx.base.join("old")).unwrap();
        fs::create_dir(&root).unwrap();
        fs::write(root.join("f"), b"new").unwrap();
        let error = sandbox.remove("f", &plain()).unwrap_err();
        assert_eq!(error.kind(), SandboxErrorKind::RootChanged);
        assert!(root.join("f").exists());
    }

    /// dm35: `remove` pins the base once, enters once, and opens nothing by path after the pin.
    #[test]
    fn dm35_remove_resolves_the_base_once() {
        let fx = Fx::new();
        fs::create_dir(fx.base.join("root").join("d")).unwrap();
        fs::write(fx.base.join("root").join("d").join("f"), b"x").unwrap();
        let sandbox = fx.sandbox(Access::ReadWrite);
        counter::reset();
        sandbox.remove("d/f", &plain()).unwrap();
        let sites = counter::sites();
        assert_eq!(
            sites.iter().filter(|s| **s == "remove").count(),
            1,
            "{sites:?}"
        );
        assert_eq!(
            sites.iter().filter(|s| **s == "pin").count(),
            1,
            "{sites:?}"
        );
    }

    /// dm38: a parent that cannot be synced says `durable: false`; a volume with no folder sync does not.
    #[test]
    fn dm38_a_failed_parent_sync_is_not_durable() {
        let fx = Fx::new();
        let root = fx.base.join("root");
        fs::write(root.join("a"), b"x").unwrap();
        fs::write(root.join("b"), b"x").unwrap();
        let sandbox = fx.sandbox(Access::ReadWrite);
        {
            let _sync = ForceDirSync::on(Errno::IO);
            assert!(!sandbox.remove("a", &plain()).unwrap().durable);
        }
        let _sync = ForceDirSync::on(Errno::INVAL);
        assert!(sandbox.remove("b", &plain()).unwrap().durable);
        assert!(!root.join("a").exists());
    }

    /// dm40: a stop flag set right before the unlink is `Stopped`, and nothing is deleted. A flag that is not
    /// set, and no flag at all, delete.
    #[test]
    fn dm40_a_set_stop_flag_stops_the_delete() {
        let fx = Fx::new();
        let root = fx.base.join("root");
        fs::write(root.join("a"), b"x").unwrap();
        fs::write(root.join("b"), b"x").unwrap();
        let sandbox = fx.sandbox(Access::ReadWrite);
        let flag = Arc::new(AtomicBool::new(false));
        let seen = Rc::new(RefCell::new(Vec::new()));
        {
            let (hook_flag, seen) = (Arc::clone(&flag), Rc::clone(&seen));
            let _hook = RaceHook::on(move |point, name| {
                seen.borrow_mut().push((point, name.to_owned()));
                hook_flag.store(true, Ordering::SeqCst);
            });
            let error = sandbox
                .remove("a", &RemoveOptions::new().with_stop(Arc::clone(&flag)))
                .unwrap_err();
            assert_eq!(error.kind(), SandboxErrorKind::Stopped);
        }
        assert_eq!(*seen.borrow(), [(Point::BeforeUnlink, "a".to_owned())]);
        assert!(root.join("a").exists());
        flag.store(false, Ordering::SeqCst);
        sandbox
            .remove("a", &RemoveOptions::new().with_stop(flag))
            .unwrap();
        sandbox.remove("b", &plain()).unwrap();
    }

    /// D413: a file without the owner write bit is refused, and a missing name is `NotFound`.
    #[test]
    fn d413_a_read_only_file_is_refused_and_a_missing_name_is_not_found() {
        let fx = Fx::new();
        let root = fx.base.join("root");
        fs::write(root.join("ro"), b"x").unwrap();
        fs::set_permissions(root.join("ro"), fs::Permissions::from_mode(0o444)).unwrap();
        let sandbox = fx.sandbox(Access::ReadWrite);
        let error = sandbox.remove("ro", &plain()).unwrap_err();
        assert_eq!(error.kind(), SandboxErrorKind::Io);
        assert!(root.join("ro").exists());
        assert_eq!(
            sandbox.remove("nope", &plain()).unwrap_err().kind(),
            SandboxErrorKind::NotFound
        );
        assert_eq!(
            sandbox.remove("nope/f", &plain()).unwrap_err().kind(),
            SandboxErrorKind::NotFound
        );
    }
}
