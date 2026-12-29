//! Rows of `sandbox_with_paths` (0012, P3.1): the tool side of a delete and a move on two paths.

use std::path::PathBuf;
use std::sync::Arc;

use tempfile::TempDir;

use super::super::fixture::{canonical, eligible_tmp};
use super::*;
use crate::fs_sandbox::{RemoveOptions, SandboxErrorKind};
use crate::policy::{Decision, GrantId, Subject};

/// The name of the tool whose grants a delete may use (D418).
const WRITE_TOOL: &str = "write_file";

struct Rig {
    _base: TempDir,
    root: PathBuf,
    one: PathBuf,
    two: PathBuf,
    access: FsAccess,
}

impl Rig {
    fn new() -> Self {
        let base = eligible_tmp();
        let top = canonical(base.path());
        let (root, one, two) = (top.join("root"), top.join("one"), top.join("two"));
        for dir in [&root, &one, &two] {
            std::fs::create_dir_all(dir).unwrap();
        }
        let access = FsAccess::new(Sandbox::for_dir(&root, Access::ReadWrite).unwrap());
        Self {
            _base: base,
            root,
            one,
            two,
            access,
        }
    }

    fn at(dir: &Path, rest: &str) -> String {
        dir.join(rest).to_str().unwrap().to_owned()
    }
}

/// A recorded Write grant on `dir`, as the tool `tool` left it.
fn grant(dir: &Path, scope: GrantScope, tool: &str, id: u64) -> Grant {
    let dir = CanonicalDir::new(dir).unwrap();
    let subject = Subject::path(dir.display(), SubjectAction::Write, dir_key(&dir));
    Grant::recorded(GrantId::new(id), &subject, scope, tool, 1)
}

/// A Once grant of `move_file` as the ask leaves it: keyed by the folder of `path`, labelled with the path itself
/// (the subject of that side of the move).
fn once_for(rig: &Rig, path: &str, id: u64) -> Grant {
    let checked = rig.access.sandbox().check_remove(path).unwrap();
    let subject = Subject::path(
        checked.display(),
        SubjectAction::Write,
        dir_key(checked.dir()),
    );
    Grant::recorded(GrantId::new(id), &subject, GrantScope::Once, MOVE_TOOL, 1)
}

fn admitted(grants: Vec<Grant>) -> CallAdmission {
    CallAdmission::new(Decision::Allowed, grants)
}

fn view(grants: &[Grant]) -> GrantsView {
    GrantsView::from_grants(Arc::from(grants.to_vec()))
}

fn text(result: Result<Sandbox, ToolError>) -> String {
    result.unwrap_err().to_string()
}

fn remove_one(path: &str) -> [(&str, Side); 1] {
    [(path, Side::Remove)]
}

fn move_pair<'a>(from: &'a str, to: &'a str) -> [(&'a str, Side); 2] {
    [(from, Side::MoveFrom), (to, Side::MoveTo)]
}

/// dm44 / dp19 through the tool side: a folder of a live grant is guarded on the early return too (no grant of
/// the call's own), and only when the live grants are known.
#[test]
fn dm44_the_folders_of_live_grants_are_guarded_before_the_early_return() {
    let rig = Rig::new();
    std::fs::create_dir(rig.root.join("g")).unwrap();
    let live = grant(&rig.root.join("g"), GrantScope::Session, WRITE_TOOL, 1);
    let view = view(&[live]);
    let sides = remove_one("g");
    let sandbox = sandbox_with_paths(
        &rig.access,
        &CallAdmission::default(),
        Some(&view),
        &sides,
        None,
    )
    .unwrap();
    let error = sandbox.remove("g", &RemoveOptions::new()).unwrap_err();
    assert_eq!(error.kind(), SandboxErrorKind::ContainsProtected);
    assert!(rig.root.join("g").is_dir());

    // an ancestor of the folder is guarded too
    let sides = move_pair("g", "h");
    let sandbox = sandbox_with_paths(
        &rig.access,
        &CallAdmission::default(),
        Some(&view),
        &sides,
        None,
    )
    .unwrap();
    assert!(
        sandbox
            .rename("g", "h", &crate::fs_sandbox::RenameOptions::new())
            .is_err()
    );
    assert!(rig.root.join("g").is_dir());

    // no grant state: D441 is left to the policy side
    let sides = remove_one("g");
    let sandbox =
        sandbox_with_paths(&rig.access, &CallAdmission::default(), None, &sides, None).unwrap();
    sandbox.remove("g", &RemoveOptions::new()).unwrap();
    assert!(!rig.root.join("g").exists());
}

/// The same guard on the checked path (a call with a grant of its own): the check itself refuses a folder of a
/// live grant below an entry, so no sandbox is built.
#[test]
fn dm44_the_guard_holds_when_the_call_has_a_grant() {
    let rig = Rig::new();
    std::fs::create_dir(rig.root.join("g")).unwrap();
    let other = grant(&rig.one, GrantScope::Session, WRITE_TOOL, 1);
    let live = grant(&rig.root.join("g"), GrantScope::Session, WRITE_TOOL, 2);
    let view = view(&[other.clone(), live]);
    let sides = remove_one("g");
    let message = text(sandbox_with_paths(
        &rig.access,
        &admitted(vec![other]),
        Some(&view),
        &sides,
        None,
    ));
    assert!(message.contains("never moved or deleted"), "{message}");
    assert!(rig.root.join("g").is_dir());
}

/// D430: a move's Turn grant never admits a delete outside the entries, and nothing is deleted. The same grant
/// admits a file move in the same folder.
#[test]
fn d430_a_move_grant_does_not_mint_a_remove_permit() {
    let rig = Rig::new();
    std::fs::write(rig.one.join("f.txt"), b"x").unwrap();
    let turn = grant(&rig.one, GrantScope::Turn, MOVE_TOOL, 1);
    let view = view(std::slice::from_ref(&turn));
    let admission = admitted(vec![turn]);
    let path = Rig::at(&rig.one, "f.txt");
    let sides = remove_one(&path);
    let message = text(sandbox_with_paths(
        &rig.access,
        &admission,
        Some(&view),
        &sides,
        None,
    ));
    assert_eq!(message, CHANGED);
    assert!(rig.one.join("f.txt").exists());

    let to = Rig::at(&rig.one, "g.txt");
    let sides = move_pair(&path, &to);
    let sandbox = sandbox_with_paths(&rig.access, &admission, Some(&view), &sides, None).unwrap();
    sandbox
        .rename(&path, &to, &crate::fs_sandbox::RenameOptions::new())
        .unwrap();
    assert!(rig.one.join("g.txt").exists());
}

/// D430 keeps the other tools' grants: a `write_file` Turn grant does cover a delete (D418).
#[test]
fn d418_a_write_grant_covers_a_delete() {
    let rig = Rig::new();
    std::fs::write(rig.one.join("f.txt"), b"x").unwrap();
    let turn = grant(&rig.one, GrantScope::Turn, WRITE_TOOL, 1);
    let view = view(std::slice::from_ref(&turn));
    let path = Rig::at(&rig.one, "f.txt");
    let sides = remove_one(&path);
    let sandbox = sandbox_with_paths(
        &rig.access,
        &admitted(vec![turn]),
        Some(&view),
        &sides,
        None,
    )
    .unwrap();
    sandbox.remove(&path, &RemoveOptions::new()).unwrap();
    assert!(!rig.one.join("f.txt").exists());
}

/// dp13: a grant revoked between admission and run is `CHANGED`, for either side.
#[test]
fn dp13_a_revoked_grant_is_changed_for_either_side() {
    let rig = Rig::new();
    std::fs::write(rig.one.join("f.txt"), b"x").unwrap();
    let turn = grant(&rig.one, GrantScope::Turn, MOVE_TOOL, 1);
    let gone = view(&[]);
    let from = Rig::at(&rig.one, "f.txt");
    let to = Rig::at(&rig.one, "g.txt");
    let sides = move_pair(&from, &to);
    let message = text(sandbox_with_paths(
        &rig.access,
        &admitted(vec![turn.clone()]),
        Some(&gone),
        &sides,
        None,
    ));
    assert_eq!(message, CHANGED);
    // the source is inside an entry, the destination outside: the destination's grant is the revoked one
    std::fs::write(rig.root.join("a.txt"), b"x").unwrap();
    let sides = move_pair("a.txt", &to);
    let message = text(sandbox_with_paths(
        &rig.access,
        &admitted(vec![turn]),
        Some(&gone),
        &sides,
        None,
    ));
    assert_eq!(message, CHANGED);
    assert!(rig.root.join("a.txt").exists());
}

/// dp20 (S-L2): a folder where a file was approved is `OWN_APPROVAL` under a Turn grant (no wide grant for a
/// folder), and nothing moves.
#[test]
fn dp20_a_folder_under_a_turn_grant_needs_its_own_approval() {
    let rig = Rig::new();
    std::fs::create_dir(rig.one.join("d")).unwrap();
    let turn = grant(&rig.one, GrantScope::Turn, MOVE_TOOL, 1);
    let view = view(std::slice::from_ref(&turn));
    let from = Rig::at(&rig.one, "d");
    let to = Rig::at(&rig.one, "e");
    let sides = move_pair(&from, &to);
    let message = text(sandbox_with_paths(
        &rig.access,
        &admitted(vec![turn]),
        Some(&view),
        &sides,
        None,
    ));
    assert_eq!(message, OWN_APPROVAL);
    assert!(rig.one.join("d").is_dir() && !rig.one.join("e").exists());
}

/// Each side gets its own grant, chained into one sandbox: a move between two outside folders needs both.
#[test]
fn d419_each_side_mints_its_own_grant() {
    let rig = Rig::new();
    std::fs::write(rig.one.join("f.txt"), b"x").unwrap();
    let from = Rig::at(&rig.one, "f.txt");
    let to = Rig::at(&rig.two, "f.txt");
    let once_one = once_for(&rig, &from, 1);
    let once_two = once_for(&rig, &to, 2);
    let sides = move_pair(&from, &to);
    let options = crate::fs_sandbox::RenameOptions::new();

    let message = text(sandbox_with_paths(
        &rig.access,
        &admitted(vec![once_one.clone()]),
        None,
        &sides,
        Some(&options),
    ));
    assert_eq!(message, CHANGED);
    assert!(rig.one.join("f.txt").exists());

    let sandbox = sandbox_with_paths(
        &rig.access,
        &admitted(vec![once_one, once_two]),
        None,
        &sides,
        Some(&options),
    )
    .unwrap();
    sandbox.rename(&from, &to, &options).unwrap();
    assert!(rig.two.join("f.txt").exists() && !rig.one.join("f.txt").exists());
}

/// A call with no `fs/dir` grant at all runs on the base sandbox, which refuses an outside path itself.
#[test]
fn a_call_with_no_grant_runs_on_the_base_and_an_outside_path_is_refused() {
    let rig = Rig::new();
    std::fs::write(rig.one.join("f.txt"), b"x").unwrap();
    let path = Rig::at(&rig.one, "f.txt");
    let sides = remove_one(&path);
    let sandbox =
        sandbox_with_paths(&rig.access, &CallAdmission::default(), None, &sides, None).unwrap();
    assert!(sandbox.remove(&path, &RemoveOptions::new()).is_err());
    assert!(rig.one.join("f.txt").exists());
}

/// A move whose sides are not one `MoveFrom` and one `MoveTo` is refused, not guessed.
#[test]
fn a_move_with_one_side_is_refused() {
    let rig = Rig::new();
    let turn = grant(&rig.one, GrantScope::Once, MOVE_TOOL, 1);
    let sides = [("a", Side::MoveFrom)];
    assert!(sandbox_with_paths(&rig.access, &admitted(vec![turn]), None, &sides, None).is_err());
}

/// A path over 300 bytes: the display is already elided to the label cap, so the Once grants of the ask bind to
/// it, and the approved move runs (a cut label would be an ask whose answer can never be used).
#[test]
fn d419_a_path_over_300_bytes_still_binds_its_once_grants() {
    let rig = Rig::new();
    let mut deep = rig.one.clone();
    for _ in 0..3 {
        deep = deep.join("n".repeat(120));
    }
    std::fs::create_dir_all(&deep).unwrap();
    std::fs::write(deep.join("f.txt"), b"x").unwrap();
    let from = Rig::at(&deep, "f.txt");
    let to = Rig::at(&deep, "g.txt");
    assert!(from.len() > 300);
    let options = crate::fs_sandbox::RenameOptions::new();
    let sides = move_pair(&from, &to);
    let grants = vec![once_for(&rig, &from, 1), once_for(&rig, &to, 2)];
    let sandbox =
        sandbox_with_paths(&rig.access, &admitted(grants), None, &sides, Some(&options)).unwrap();
    sandbox.rename(&from, &to, &options).unwrap();
    assert!(deep.join("g.txt").exists());
}

/// D441 fails closed: a live grant folder that was removed still guards its ancestors, by its lexical form, so
/// the delete of the folder that held it is `ContainsProtected` and nothing goes.
#[test]
fn dm44_a_removed_grant_folder_still_guards_its_ancestors() {
    let rig = Rig::new();
    std::fs::create_dir_all(rig.root.join("held/inner")).unwrap();
    let live = grant(
        &rig.root.join("held/inner"),
        GrantScope::Session,
        WRITE_TOOL,
        1,
    );
    std::fs::remove_dir(rig.root.join("held/inner")).unwrap();
    let view = view(&[live]);
    let sides = remove_one("held");
    let sandbox = sandbox_with_paths(
        &rig.access,
        &CallAdmission::default(),
        Some(&view),
        &sides,
        None,
    )
    .unwrap();
    let error = sandbox.remove("held", &RemoveOptions::new()).unwrap_err();
    assert_eq!(error.kind(), SandboxErrorKind::ContainsProtected);
    assert!(rig.root.join("held").is_dir());
}

/// D441 fails closed: a live `fs/dir` grant whose value does not decode makes the folder unknown, so the call is
/// refused, before and after the early return, and the paths are not even listed.
#[test]
fn dm44_an_undecodable_grant_path_refuses_the_call() {
    let rig = Rig::new();
    std::fs::write(rig.root.join("f.txt"), b"x").unwrap();
    let key = GrantKey::new(KEY_OWNER, KEY_DIR, "%zz").unwrap();
    let subject = Subject::path("odd", SubjectAction::Write, key);
    let odd = Grant::recorded(
        GrantId::new(9),
        &subject,
        GrantScope::Session,
        WRITE_TOOL,
        1,
    );
    let view = view(&[odd]);
    assert!(live_guard_paths(&view).is_none());
    let sides = remove_one("f.txt");
    let message = text(sandbox_with_paths(
        &rig.access,
        &CallAdmission::default(),
        Some(&view),
        &sides,
        None,
    ));
    assert_eq!(message, "refused");
    assert!(rig.root.join("f.txt").exists());
}

/// D419, Fix #66: a Once grant belongs to its side of a move. After an approval, a parent link retargeted into
/// the other side's folder must not let that side's grant cover this one: the grants of both sides are keyed by
/// the folder of their own path, and the destination below resolves into the source's folder here, so only the
/// source's grant fits it by key. Both directions give `CHANGED`, and nothing moves.
#[test]
fn d419_a_once_grant_does_not_cover_the_other_side_of_a_move() {
    let rig = Rig::new();
    std::fs::write(rig.one.join("f.txt"), b"x").unwrap();
    let from = Rig::at(&rig.one, "f.txt");
    let to = Rig::at(&rig.one, "g.txt");
    let options = crate::fs_sandbox::RenameOptions::new();
    let sides = move_pair(&from, &to);
    let for_from = once_for(&rig, &from, 1);
    let for_to = once_for(&rig, &to, 2);
    // The grant that was given for the destination's path, now keyed on the folder this destination sits in: a
    // destination that was approved at another path (`two`), then retargeted to `one`.
    let elsewhere = Rig::at(&rig.two, "g.txt");
    let stale_to = once_for(&rig, &elsewhere, 3);
    let relabelled = |grant: &Grant, label: &str| {
        let subject = Subject::path(label, SubjectAction::Write, grant.key().clone());
        Grant::recorded(grant.id(), &subject, GrantScope::Once, MOVE_TOOL, 1)
    };
    // the destination's grant is the source's (same folder, the source's label): the destination is unbound
    let message = text(sandbox_with_paths(
        &rig.access,
        &admitted(vec![for_from.clone(), relabelled(&for_to, &from)]),
        None,
        &sides,
        Some(&options),
    ));
    assert_eq!(message, CHANGED);
    // and the other way: the source's grant carries the destination's label
    let message = text(sandbox_with_paths(
        &rig.access,
        &admitted(vec![relabelled(&for_from, &to), for_to.clone()]),
        None,
        &sides,
        Some(&options),
    ));
    assert_eq!(message, CHANGED);
    // a destination grant approved at another path never fits, though its key may be this folder's
    let message = text(sandbox_with_paths(
        &rig.access,
        &admitted(vec![for_from.clone(), relabelled(&stale_to, &elsewhere)]),
        None,
        &sides,
        Some(&options),
    ));
    assert_eq!(message, CHANGED);
    assert!(rig.one.join("f.txt").exists() && !rig.one.join("g.txt").exists());
    // each side with its own grant is the normal case
    let sandbox = sandbox_with_paths(
        &rig.access,
        &admitted(vec![for_from, for_to]),
        None,
        &sides,
        Some(&options),
    )
    .unwrap();
    sandbox.rename(&from, &to, &options).unwrap();
    assert!(rig.one.join("g.txt").exists());
}
