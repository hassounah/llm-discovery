//! Rows of the policy for `delete_file` and `move_file` (0012, P3.3: dp01-dp22 and UP-H1).

use std::path::{Path, PathBuf};
use std::time::Duration;

use serde_json::{Value, json};
use tempfile::TempDir;

use super::super::access::{FsLimits, STORE_UNPROTECTED};
use super::super::delete::{self, DeleteFile};
use super::super::fixture::{canonical, eligible_tmp};
use super::super::key::{DELETE_TOOL, MANAGE_TOOLKIT, MOVE_TOOL, dir_key};
use super::super::move_file::{self, MoveFile};
use super::*;
use crate::fs_sandbox::{AllowedEntry, CanonicalDir, Sandbox};
use crate::policy::{GrantId, GrantScope, normalize_scopes};
use crate::testing;
use crate::tool::{Tool, decode_arguments};

const ONCE: &[GrantScope] = &[GrantScope::Once];
const ONCE_TURN: &[GrantScope] = &[GrantScope::Once, GrantScope::Turn];

/// A read+write entry `root`, a read-only entry `ro`, and two folders outside every entry, `one` and `two`.
struct Rig {
    _base: TempDir,
    top: PathBuf,
    root: PathBuf,
    ro: PathBuf,
    one: PathBuf,
    two: PathBuf,
    access: FsAccess,
}

impl Rig {
    fn new() -> Self {
        let base = eligible_tmp();
        let top = canonical(base.path());
        let shared = top.join("shared");
        let (root, ro, one, two) = (
            top.join("root"),
            top.join("ro"),
            shared.join("one"),
            shared.join("two"),
        );
        for dir in [&root, &ro, &one, &two, &top.join("home")] {
            std::fs::create_dir_all(dir).unwrap();
        }
        let sandbox = Sandbox::builder(CanonicalDir::new(&root).unwrap())
            .entry(AllowedEntry::new(
                CanonicalDir::new(&root).unwrap(),
                Access::ReadWrite,
            ))
            .entry(AllowedEntry::new(
                CanonicalDir::new(&ro).unwrap(),
                Access::Read,
            ))
            .no_protected_dirs()
            .home(top.join("home"))
            .build()
            .unwrap();
        let access = FsAccess::new(sandbox).with_delete_and_move(true);
        Self {
            _base: base,
            top,
            root,
            ro,
            one,
            two,
            access,
        }
    }

    fn put(&self, dir: &Path, name: &str) -> String {
        std::fs::write(dir.join(name), "x").unwrap();
        Self::at(dir, name)
    }

    fn at(dir: &Path, name: &str) -> String {
        dir.join(name).to_str().unwrap().to_owned()
    }
}

fn spec_for(name: &str) -> ToolSpec {
    if name == DELETE_TOOL {
        delete::spec()
    } else {
        move_file::spec()
    }
}

async fn verdict(access: &FsAccess, name: &str, args: Value, grants: Vec<Grant>) -> Verdict {
    let policy = AllowListPolicy::new(access.clone());
    let call = ToolCall::new("c1", name, args);
    let cx = testing::turn_context_with((), grants, Vec::new());
    ToolPolicy::<()>::check(&policy, &call, &spec_for(name), &cx).await
}

async fn delete_of(access: &FsAccess, path: &str, grants: Vec<Grant>) -> Verdict {
    verdict(access, DELETE_TOOL, json!({ "path": path }), grants).await
}

async fn move_of(access: &FsAccess, from: &str, to: &str, grants: Vec<Grant>) -> Verdict {
    verdict(access, MOVE_TOOL, json!({ "from": from, "to": to }), grants).await
}

/// A recorded Write grant on `dir`, as the tool `tool` left it.
fn grant(dir: &Path, scope: GrantScope, tool: &str, id: u64) -> Grant {
    let dir = CanonicalDir::new(dir).unwrap();
    let subject = Subject::path(dir.display(), SubjectAction::Write, dir_key(&dir));
    Grant::recorded(GrantId::new(id), &subject, scope, tool, 1)
}

fn ask(verdict: &Verdict) -> (&str, &AskDetail) {
    match verdict {
        Verdict::Ask {
            reason,
            detail: Some(detail),
        } => (reason, detail),
        other => panic!("expected an ask with a detail, got {other:?}"),
    }
}

fn is_granted(verdict: &Verdict, id: u64) -> bool {
    matches!(verdict, Verdict::Granted { grant, .. } if *grant == GrantId::new(id))
}

fn denied(verdict: &Verdict) -> &str {
    match verdict {
        Verdict::Deny { reason } => reason,
        other => panic!("expected a deny, got {other:?}"),
    }
}

/// D432: the names are claimed only with the opt-in; the toolkit is served under the same condition.
#[tokio::test]
async fn d432_the_names_follow_the_opt_in() {
    let rig = Rig::new();
    let path = rig.put(&rig.one, "f.txt");
    let off = FsAccess::new(rig.access.sandbox());
    assert_eq!(delete_of(&off, &path, Vec::new()).await, Verdict::Allow);
    assert!(matches!(
        delete_of(&rig.access, &path, Vec::new()).await,
        Verdict::Ask { .. }
    ));
    let name = ToolkitName::new(MANAGE_TOOLKIT).unwrap();
    let serves =
        |access: FsAccess| ToolPolicy::<()>::serves_toolkit(&AllowListPolicy::new(access), &name);
    assert!(!serves(off));
    assert!(serves(rig.access.clone()));
}

/// dp01: a delete inside a read+write entry is `Allow`; with `ask_writes` it asks.
#[tokio::test]
async fn dp01_a_delete_inside_a_read_write_entry() {
    let rig = Rig::new();
    let path = rig.put(&rig.root, "f.txt");
    assert_eq!(
        delete_of(&rig.access, &path, Vec::new()).await,
        Verdict::Allow
    );
    let asking = rig.access.clone().with_ask_writes(true);
    let got = delete_of(&asking, &path, Vec::new()).await;
    let (reason, detail) = ask(&got);
    // inside an entry the display is the path below the entry
    assert_eq!(reason, "delete \"f.txt\"");
    assert_eq!(detail.summary(), "delete a file in an allowed folder");
    assert_eq!(detail.scopes(), ONCE);
}

/// dp02: outside, and in a read-only entry: one subject, `[Once]`, High, no `covers`.
#[tokio::test]
async fn dp02_a_delete_outside_or_in_a_read_only_entry() {
    let rig = Rig::new();
    for (dir, summary) in [
        (&rig.one, "delete a file outside the allowed folders"),
        (&rig.ro, "delete a file in a read-only folder"),
    ] {
        let path = rig.put(dir, "f.txt");
        let got = delete_of(&rig.access, &path, Vec::new()).await;
        let (_, detail) = ask(&got);
        assert_eq!(detail.summary(), summary);
        assert_eq!(detail.subjects().len(), 1);
        assert_eq!(detail.scopes(), ONCE);
        assert_eq!(detail.severity(), Some(Severity::High));
        assert_eq!(detail.subjects()[0].covers(), None);
        assert_eq!(detail.subjects()[0].action(), SubjectAction::Write);
    }
}

/// dp03: a file from outside into an entry: two subjects, from then to, `[Once, Turn]`, `covers` on `from` only.
#[tokio::test]
async fn dp03_a_file_move_has_two_subjects_and_covers_the_outside_side() {
    let rig = Rig::new();
    let from = rig.put(&rig.one, "f.txt");
    let to = Rig::at(&rig.root, "g.txt");
    let got = move_of(&rig.access, &from, &to, Vec::new()).await;
    let (reason, detail) = ask(&got);
    assert_eq!(reason, format!("move \"{from}\" to \"g.txt\""));
    assert_eq!(detail.summary(), "move a file outside the allowed folders");
    assert_eq!(detail.scopes(), ONCE_TURN);
    let [first, second] = detail.subjects() else {
        panic!("two subjects")
    };
    assert_eq!(first.label(), from);
    assert_eq!(second.label(), "g.txt");
    assert_eq!(first.covers(), Some(rig.one.to_str().unwrap()));
    assert_eq!(second.covers(), None);
}

/// dp04: a folder, a link, and a file onto an existing file with `overwrite` offer `[Once]` only.
#[cfg(unix)]
#[tokio::test]
async fn dp04_folders_links_and_replacing_moves_offer_once() {
    let rig = Rig::new();
    std::fs::create_dir(rig.one.join("d")).unwrap();
    let file = rig.put(&rig.one, "f.txt");
    std::os::unix::fs::symlink(&file, rig.one.join("l")).unwrap();
    let target = rig.put(&rig.two, "t.txt");
    let folder = move_of(
        &rig.access,
        &Rig::at(&rig.one, "d"),
        &Rig::at(&rig.two, "d"),
        Vec::new(),
    )
    .await;
    assert_eq!(ask(&folder).1.scopes(), ONCE);
    assert_eq!(
        ask(&folder).1.summary(),
        "move a folder and everything in it between folders that need your approval"
    );
    let link = move_of(
        &rig.access,
        &Rig::at(&rig.one, "l"),
        &Rig::at(&rig.two, "l"),
        Vec::new(),
    )
    .await;
    assert_eq!(ask(&link).1.scopes(), ONCE);
    let replacing = verdict(
        &rig.access,
        MOVE_TOOL,
        json!({"from": file, "to": target, "overwrite": true}),
        Vec::new(),
    )
    .await;
    assert_eq!(ask(&replacing).1.scopes(), ONCE);
    assert_eq!(
        ask(&replacing).1.summary(),
        "move a file and replace the file at the destination between folders that need your approval"
    );
}

/// dp05: the trait caps are the library's, whatever a policy offers.
#[test]
fn dp05_the_trait_cap_normalises_what_a_policy_offers() {
    let all = [
        GrantScope::Once,
        GrantScope::Turn,
        GrantScope::Session,
        GrantScope::Always,
    ];
    let rig = Rig::new();
    let delete = Tool::<()>::traits(&DeleteFile::new(rig.access.clone()));
    let moved = Tool::<()>::traits(&MoveFile::new(rig.access.clone()));
    assert_eq!(
        normalize_scopes(&all, false, delete.max_grant_scope, |_| true),
        ONCE
    );
    assert_eq!(
        normalize_scopes(&all, false, moved.max_grant_scope, |_| true),
        ONCE_TURN
    );
}

/// dp06: both sides outside, under one Session grant on a common ancestor: `Granted`.
#[tokio::test]
async fn dp06_one_grant_on_a_common_ancestor_covers_both_sides() {
    let rig = Rig::new();
    let from = rig.put(&rig.one, "f.txt");
    let to = Rig::at(&rig.two, "g.txt");
    let wide = grant(
        &rig.top.join("shared"),
        GrantScope::Session,
        "write_file",
        7,
    );
    let got = move_of(&rig.access, &from, &to, vec![wide]).await;
    assert!(is_granted(&got, 7), "{got:?}");
}

/// dp07: two different grants, one per side: it asks (D417).
#[tokio::test]
async fn dp07_two_grants_do_not_make_a_granted() {
    let rig = Rig::new();
    let from = rig.put(&rig.one, "f.txt");
    let to = Rig::at(&rig.two, "g.txt");
    let grants = vec![
        grant(&rig.one, GrantScope::Session, "write_file", 1),
        grant(&rig.two, GrantScope::Session, "write_file", 2),
    ];
    let got = move_of(&rig.access, &from, &to, grants).await;
    assert!(matches!(got, Verdict::Ask { .. }), "{got:?}");
}

/// dp08 and dp21: an earlier `write_file` grant covers a delete (D418).
#[tokio::test]
async fn dp08_a_write_grant_covers_a_delete() {
    let rig = Rig::new();
    let path = rig.put(&rig.one, "f.txt");
    for scope in [GrantScope::Session, GrantScope::Turn] {
        let held = grant(&rig.one, scope, "write_file", 3);
        assert!(is_granted(
            &delete_of(&rig.access, &path, vec![held]).await,
            3
        ));
    }
}

/// dp09: inside an entry the state refusals are denied before any prompt.
#[tokio::test]
async fn dp09_state_refusals_inside_an_entry_are_denied() {
    let rig = Rig::new();
    let file = rig.put(&rig.root, "f.txt");
    let other = rig.put(&rig.root, "g.txt");
    std::fs::create_dir(rig.root.join("d")).unwrap();
    let missing = move_of(&rig.access, "nope.txt", "x.txt", Vec::new()).await;
    assert!(
        denied(&missing).starts_with("from \"nope.txt\": "),
        "{missing:?}"
    );
    let exists = move_of(&rig.access, &file, &other, Vec::new()).await;
    assert!(denied(&exists).starts_with("to \""), "{exists:?}");
    let onto_dir = verdict(
        &rig.access,
        MOVE_TOOL,
        json!({"from": file, "to": "d", "overwrite": true}),
        Vec::new(),
    )
    .await;
    assert!(denied(&onto_dir).starts_with("to \"d\": "), "{onto_dir:?}");
}

/// dp10: outside, the same three states are not looked at: it asks, and the reason leaks nothing of the disk.
#[tokio::test]
async fn dp10_outside_states_are_not_leaked() {
    let rig = Rig::new();
    let file = rig.put(&rig.one, "f.txt");
    let other = rig.put(&rig.two, "g.txt");
    std::fs::create_dir(rig.two.join("d")).unwrap();
    let cases = [
        move_of(
            &rig.access,
            &Rig::at(&rig.one, "nope.txt"),
            &Rig::at(&rig.two, "x.txt"),
            Vec::new(),
        )
        .await,
        move_of(&rig.access, &file, &other, Vec::new()).await,
        verdict(
            &rig.access,
            MOVE_TOOL,
            json!({"from": file, "to": Rig::at(&rig.two, "d"), "overwrite": true}),
            Vec::new(),
        )
        .await,
    ];
    for got in cases {
        assert!(matches!(got, Verdict::Ask { .. }), "{got:?}");
    }
}

/// dp11: the anchor-ask flag never gives these tools an anchor subject.
#[tokio::test]
async fn dp11_no_anchor_subject_for_these_tools() {
    let base = eligible_tmp();
    let top = canonical(base.path());
    let anchor = top.join("proj");
    std::fs::create_dir_all(anchor.join("src")).unwrap();
    std::fs::create_dir_all(top.join("home")).unwrap();
    std::fs::write(anchor.join("src/a.rs"), "a").unwrap();
    let sandbox = Sandbox::builder(CanonicalDir::new(&anchor).unwrap())
        .no_protected_dirs()
        .home(top.join("home"))
        .build()
        .unwrap();
    let access = FsAccess::new(sandbox)
        .with_anchor_asks(true)
        .with_delete_and_move(true);
    let path = Rig::at(&anchor.join("src"), "a.rs");
    let got = delete_of(&access, &path, Vec::new()).await;
    let (_, detail) = ask(&got);
    let key = detail.subjects()[0].key().clone();
    assert_ne!(key, dir_key(&CanonicalDir::new(&anchor).unwrap()));
    assert_eq!(
        key,
        dir_key(&CanonicalDir::new(anchor.join("src")).unwrap())
    );
}

/// dp12, dp15, dp16, dp17: what a move's Turn answer covers (D416, D430).
#[tokio::test]
async fn dp12_a_move_turn_grant_covers_file_moves_and_never_deletes() {
    let rig = Rig::new();
    let turn = grant(&rig.one, GrantScope::Turn, MOVE_TOOL, 5);
    let held = || vec![turn.clone()];
    let file = rig.put(&rig.one, "f.txt");
    let second = rig.put(&rig.one, "s.txt");
    // dp12: a second file move in the same folder
    let to = Rig::at(&rig.one, "moved.txt");
    assert!(is_granted(
        &move_of(&rig.access, &second, &to, held()).await,
        5
    ));
    // dp16: an overwrite move onto an existing file, and a write_file
    let target = rig.put(&rig.one, "t.txt");
    let over = verdict(
        &rig.access,
        MOVE_TOOL,
        json!({"from": file, "to": target, "overwrite": true}),
        held(),
    )
    .await;
    assert!(is_granted(&over, 5), "{over:?}");
    // dp15: a delete there asks, Once
    let del = delete_of(&rig.access, &second, held()).await;
    assert_eq!(ask(&del).1.scopes(), ONCE);
    // dp17: a folder delete and a folder move ask Once
    std::fs::create_dir(rig.one.join("d")).unwrap();
    let folder = Rig::at(&rig.one, "d");
    let del = delete_of(&rig.access, &folder, held()).await;
    assert_eq!(ask(&del).1.scopes(), ONCE);
    let mv = move_of(&rig.access, &folder, &Rig::at(&rig.one, "e"), held()).await;
    assert_eq!(ask(&mv).1.scopes(), ONCE);
}

/// dp14: with the store unprotected every call is refused.
#[tokio::test]
async fn dp14_the_unprotected_store_denies() {
    let rig = Rig::new();
    let store = rig.root.join("sessions");
    std::fs::create_dir(&store).unwrap();
    rig.access.fail_protect_for_test(true);
    assert!(rig.access.turn_start_hook()(Some(&store)).is_err());
    let path = rig.put(&rig.root, "f.txt");
    let got = delete_of(&rig.access, &path, Vec::new()).await;
    assert_eq!(got, Verdict::deny(STORE_UNPROTECTED));
}

/// dp18 (D440): `to` covered by a narrower live grant and `from` outside: both subjects carry `covers`, and the
/// scopes are decided over both.
#[tokio::test]
async fn dp18_a_covered_side_still_needs_approval_and_carries_covers() {
    let rig = Rig::new();
    std::fs::create_dir(rig.two.join("sub")).unwrap();
    let from = rig.put(&rig.one, "f.txt");
    let to = Rig::at(&rig.two.join("sub"), "g.txt");
    let narrow = grant(&rig.two.join("sub"), GrantScope::Session, "write_file", 4);
    let got = move_of(&rig.access, &from, &to, vec![narrow]).await;
    let (_, detail) = ask(&got);
    assert_eq!(detail.scopes(), ONCE_TURN);
    for subject in detail.subjects() {
        assert!(subject.covers().is_some(), "{subject:?}");
    }
}

/// Fix #67 (ask_writes): a live grant on the outside side never answers the side inside a read+write entry, which
/// `write_file` would ask about, so a mixed move asks; and with both sides inside entries, a file move offers Turn
/// and both subjects disclose what it covers.
#[tokio::test]
async fn dp23_ask_writes_asks_about_every_side_of_a_mixed_move() {
    let rig = Rig::new();
    let asking = rig.access.clone().with_ask_writes(true);
    let from = rig.put(&rig.root, "f.txt");
    let to = Rig::at(&rig.one, "g.txt");
    let live = grant(&rig.one, GrantScope::Session, "write_file", 7);
    let got = move_of(&asking, &from, &to, vec![live.clone()]).await;
    assert!(matches!(got, Verdict::Ask { .. }), "{got:?}");
    // without ask_writes the entry side needs nothing and the live grant answers
    let got = move_of(&rig.access, &from, &to, vec![live]).await;
    assert!(is_granted(&got, 7), "{got:?}");
    // both sides inside the entry
    let got = move_of(&asking, &from, &Rig::at(&rig.root, "h.txt"), Vec::new()).await;
    let (_, detail) = ask(&got);
    assert_eq!(detail.scopes(), ONCE_TURN);
    for subject in detail.subjects() {
        assert!(subject.covers().is_some(), "{subject:?}");
    }
}

/// D435 in the policy: inside an entry a taken destination is refused before the tool runs, with the same hint
/// the tool gives: a folder source says it cannot replace a file (and never mentions overwrite), a file onto a file
/// without `overwrite` says how to replace, and a folder at `to` gets the full-path hint.
#[tokio::test]
async fn d435_the_policy_deny_of_a_taken_destination_carries_the_hint() {
    let rig = Rig::new();
    std::fs::create_dir(rig.root.join("d")).unwrap();
    rig.put(&rig.root, "a.txt");
    rig.put(&rig.root, "b.txt");
    let got = move_of(&rig.access, "d", "b.txt", Vec::new()).await;
    let text = denied(&got);
    assert!(text.starts_with("to \"b.txt\": "), "{text}");
    assert!(
        text.ends_with(" A folder cannot replace a file. Choose another name."),
        "{text}"
    );
    // the base sentence names overwrite; the hint for a file source does not belong to a folder source
    assert!(!text.contains("set overwrite"), "{text}");
    let got = move_of(&rig.access, "a.txt", "b.txt", Vec::new()).await;
    assert!(
        denied(&got).ends_with(" To replace a file, set overwrite to true."),
        "{got:?}"
    );
    let got = move_of(&rig.access, "a.txt", "d", Vec::new()).await;
    assert!(
        denied(&got)
            .ends_with(" To move into a folder, give the full new path, such as \"d/a.txt\"."),
        "{got:?}"
    );
}

/// A path over 300 bytes outside every entry: its display is cut at the label cap, so the verdict must not be an
/// ask whose answer can never be used. It is decided here, once, and pinned (no panic, and a deny or an ask that
/// the tool can honour).
#[tokio::test]
async fn a_path_over_300_bytes_outside_every_entry_is_pinned() {
    let rig = Rig::new();
    let mut deep = rig.one.clone();
    for _ in 0..3 {
        deep = deep.join("n".repeat(120));
    }
    std::fs::create_dir_all(&deep).unwrap();
    let file = rig.put(&deep, "f.txt");
    assert!(file.len() > 300);
    let got = delete_of(&rig.access, &file, Vec::new()).await;
    // an ask the tool can honour: its subject label is the elided display, which binds at the tool
    let (_, detail) = ask(&got);
    assert_eq!(detail.scopes(), [GrantScope::Once]);
    assert!(detail.subjects()[0].label().contains('…'));
}

/// PS-H3: a move onto a taken name inside an entry, from a source outside every entry, is denied with the same
/// text whether that source is a file, a folder or missing, for a file `to` and for a folder `to`: the kind of
/// an outside path is never read before approval.
#[tokio::test]
async fn the_deny_of_a_taken_destination_does_not_reveal_an_outside_source() {
    let rig = Rig::new();
    std::fs::create_dir(rig.root.join("d")).unwrap();
    rig.put(&rig.root, "taken.txt");
    // the same last name in three folders, so the full-path hint (built from the model's own text) is equal
    let file = rig.put(&rig.one, "x");
    let folder = Rig::at(&rig.two, "x");
    std::fs::create_dir(&folder).unwrap();
    let missing = Rig::at(&rig.top.join("shared"), "x");
    for to in ["taken.txt", "d"] {
        let mut texts: Vec<String> = Vec::new();
        for from in [&file, &folder, &missing] {
            let got = move_of(&rig.access, from, to, Vec::new()).await;
            texts.push(denied(&got).to_owned());
        }
        assert!(
            texts[0] == texts[1] && texts[1] == texts[2],
            "{to}: {texts:?}"
        );
        assert!(!texts[0].contains("set overwrite"), "{texts:?}");
        assert!(!texts[0].contains("cannot replace"), "{texts:?}");
    }
}

/// dp19 (D441): the folder of a live grant, and an ancestor of it, are never deleted or moved.
#[tokio::test]
async fn dp19_the_folders_of_live_grants_are_guarded() {
    let rig = Rig::new();
    std::fs::create_dir(rig.one.join("g")).unwrap();
    let live = grant(&rig.one.join("g"), GrantScope::Session, "write_file", 6);
    let folder = Rig::at(&rig.one, "g");
    let got = delete_of(&rig.access, &folder, vec![live.clone()]).await;
    assert!(denied(&got).contains("never moved or deleted"), "{got:?}");
    let got = move_of(
        &rig.access,
        rig.one.to_str().unwrap(),
        &Rig::at(&rig.two, "one"),
        vec![live],
    )
    .await;
    assert!(denied(&got).contains("never moved or deleted"), "{got:?}");
}

/// BE-M5: a delete or a move whose check stalls (the guard of live grants is part of the same blocking task) is cut at
/// `check_timeout` with the fixed text, and a cancel ends it as well.
#[tokio::test(start_paused = true)]
async fn be_m5_a_stalled_manage_check_is_denied_in_time() {
    let rig = Rig::new();
    let live = grant(&rig.one, GrantScope::Session, "write_file", 7);
    let file = rig.put(&rig.root, "f.txt");
    let access = rig
        .access
        .clone()
        .with_limits(FsLimits::new().with_check_timeout(Duration::from_millis(200)));
    access.stall_check_for_test(700);
    let timed_out = Verdict::deny("the path could not be checked in time");
    // The clock is paused and does not run while the worker is blocked: the row moves it past `check_timeout`
    // (200 ms) while the real stall (700 ms) is still going, so no wall-clock bound is involved.
    let past_timeout = async { tokio::time::advance(Duration::from_millis(300)).await };
    let (got, ()) = tokio::join!(delete_of(&access, &file, vec![live.clone()]), past_timeout);
    assert_eq!(got, timed_out);
    let to = Rig::at(&rig.root, "g.txt");
    let past_timeout = async { tokio::time::advance(Duration::from_millis(300)).await };
    let (got, ()) = tokio::join!(move_of(&access, &file, &to, vec![live]), past_timeout);
    assert_eq!(got, timed_out);
}

/// BE-M5: the folders of live grants are resolved on the blocking task, which the timeout races, and never on the
/// async side (a stall there would hold the whole runtime). It fails if the guard moves above the `spawn_blocking`.
#[tokio::test]
async fn be_m5_the_guard_of_live_grants_runs_on_the_blocking_task() {
    let rig = Rig::new();
    std::fs::create_dir(rig.one.join("g")).unwrap();
    let folder = rig.one.join("g");
    let live = grant(&folder, GrantScope::Session, "write_file", 8);
    let file = rig.put(&rig.root, "f.txt");
    let async_side = std::thread::current().id();
    let _ = delete_of(&rig.access, &file, vec![live]).await;
    let seen = super::super::key::guard_threads::thread_of(&folder);
    assert!(seen.is_some(), "the guard was resolved");
    assert_ne!(seen, Some(async_side), "not on the async side");
}

/// UP-H1: a move denied in the policy names its side.
#[tokio::test]
async fn up_h1_a_denied_move_starts_with_its_side() {
    let rig = Rig::new();
    let file = rig.put(&rig.root, "f.txt");
    let same = move_of(&rig.access, &file, &file, Vec::new()).await;
    assert!(denied(&same).starts_with("to \""), "{same:?}");
    let missing = move_of(&rig.access, "missing.txt", "other.txt", Vec::new()).await;
    assert!(
        denied(&missing).starts_with("from \"missing.txt\": "),
        "{missing:?}"
    );
    let outside = move_of(&rig.access, &file, &Rig::at(&rig.one, ".env"), Vec::new()).await;
    assert!(denied(&outside).starts_with("to \""), "{outside:?}");
}

/// SA-L5: every input that `Manage::of` rejects is also rejected by the tool's own decode before any I/O, so the
/// policy's `Allow` for it never lets a call run. The files stay where they are.
#[tokio::test]
async fn sa_l5_what_the_policy_cannot_decode_the_tool_refuses_before_any_io() {
    let rig = Rig::new();
    let file = rig.put(&rig.root, "f.txt");
    let access = rig.access.clone();
    let shapes = [
        (DELETE_TOOL, json!({})),
        (DELETE_TOOL, json!({"path": null})),
        (DELETE_TOOL, json!({"path": 7})),
        (DELETE_TOOL, json!({"path": file, "extra": true})),
        (DELETE_TOOL, json!(file)),
        (MOVE_TOOL, json!({})),
        (MOVE_TOOL, json!({"from": file})),
        (MOVE_TOOL, json!({"to": "x"})),
        (MOVE_TOOL, json!({"from": file, "to": 3})),
        (MOVE_TOOL, json!({"from": file, "to": "x", "overwrite": 1})),
        (
            MOVE_TOOL,
            json!({"from": file, "to": "x", "create_dirs": "no"}),
        ),
        (MOVE_TOOL, json!({"from": file, "to": "x", "mode": "fast"})),
    ];
    for (name, args) in shapes {
        let call = ToolCall::new("c1", name, args.clone());
        let tool = FsTool::of(name, true).unwrap();
        assert!(Manage::of(tool, &call).is_none(), "{args}");
        assert_eq!(
            verdict(&access, name, args.clone(), Vec::new()).await,
            Verdict::Allow,
            "{args}"
        );
        let cx = testing::tool_context((), "c1");
        let got = if name == DELETE_TOOL {
            Tool::<()>::call(&DeleteFile::new(access.clone()), call, cx).await
        } else {
            Tool::<()>::call(&MoveFile::new(access.clone()), call, cx).await
        };
        assert!(
            matches!(got, Err(crate::tool::ToolError::InvalidArguments { .. })),
            "{args}: {got:?}"
        );
    }
    assert!(rig.root.join("f.txt").exists() && !rig.root.join("x").exists());
}

/// dp22 (SP-H4): a call that does not decode reaches the tool, even with `ask_writes`, which fails it with the
/// tool's own text before any I/O; `overwrite: true` is decoded by the policy and offers `[Once]`.
#[tokio::test]
async fn dp22_malformed_calls_reach_the_tool_and_overwrite_is_decoded() {
    let rig = Rig::new();
    let asking = rig.access.clone().with_ask_writes(true);
    let file = rig.put(&rig.root, "f.txt");
    let shapes = [
        (MOVE_TOOL, json!({"from": file, "to": "x", "extra": 1})),
        (MOVE_TOOL, json!({"from": file})),
        (
            MOVE_TOOL,
            json!({"from": file, "to": "x", "overwrite": "yes"}),
        ),
        (
            MOVE_TOOL,
            json!({"from": file, "to": "x", "overwrite": null}),
        ),
        (
            MOVE_TOOL,
            json!({"from": file, "to": "x", "create_dirs": null}),
        ),
        (DELETE_TOOL, json!({"path": file, "extra": 1})),
    ];
    for (name, args) in shapes {
        let call = ToolCall::new("c1", name, args.clone());
        let tool_side = if name == MOVE_TOOL {
            decode_arguments::<move_file::Args>(&call).is_err()
        } else {
            decode_arguments::<delete::Args>(&call).is_err()
        };
        assert!(tool_side, "{args}");
        assert_eq!(
            verdict(&asking, name, args, Vec::new()).await,
            Verdict::Allow
        );
    }
    assert!(Rig::at(&rig.root, "f.txt") == file && rig.root.join("f.txt").exists());

    let from = rig.put(&rig.one, "a.txt");
    let onto = rig.put(&rig.two, "b.txt");
    let got = verdict(
        &rig.access,
        MOVE_TOOL,
        json!({"from": from, "to": onto, "overwrite": true}),
        Vec::new(),
    )
    .await;
    assert_eq!(ask(&got).1.scopes(), ONCE);
}
