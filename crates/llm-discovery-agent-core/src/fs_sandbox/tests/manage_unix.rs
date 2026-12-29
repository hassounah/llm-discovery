//! Tests of the unix delete and move (`unix_change.rs`, 0012, P1). The seam row comes first: every stub fails
//! closed, and the row is rewritten as each body lands.

use std::fs;
use std::os::unix::fs::symlink;
use std::path::PathBuf;

use super::super::canonical::{CanonicalDir, probe};
use super::super::error::{DenyKind, SandboxErrorKind};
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

/// dm16 (the check half): names that differ in case only. Where the volume is case-sensitive they are two
/// files, so the move is an ordinary one (`AlreadyExists` when `to` exists); two hard links of one file are
/// one object with two names, which is not a case-only rename.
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

/// Each public entry of the delete and move fails closed with `Internal` until its step lands.
#[test]
fn p0_the_manage_seams_fail_closed() {
    let tmp = tempfile::tempdir().unwrap();
    let sandbox = Sandbox::for_dir(tmp.path(), Access::ReadWrite).unwrap();
    let errors = [
        sandbox.remove("a", &RemoveOptions::new()).unwrap_err(),
        sandbox.rename("a", "b", &RenameOptions::new()).unwrap_err(),
    ];
    for error in errors {
        assert_eq!(error.kind(), SandboxErrorKind::Internal, "{error}");
    }
}
