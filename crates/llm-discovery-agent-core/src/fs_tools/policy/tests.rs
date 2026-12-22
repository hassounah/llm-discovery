//! Rows of the fs policy on generic grants (TRD 7.8: A01-A04, A10, A12, A13, A15, A16, A19, A23-A27).

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use tempfile::TempDir;

use super::super::access::FsLimits;
use super::super::fixture::{canonical, eligible_tmp};
use super::super::key::{CHANGED, KEY_DIR, KEY_OWNER, sandbox_for, sandbox_with};
// only the unix rows (a25) use it
#[cfg(unix)]
use super::super::key::OWN_APPROVAL;
use super::super::read::ReadFile;
use super::super::specs;
use super::super::write::WriteFile;
use super::*;
use crate::fs_sandbox::{AllowedEntry, CanonicalDir, Sandbox};
use crate::policy::{Decision, GrantId, GrantKey, GrantsView};
use crate::testing;
use crate::tool::{CallAdmission, Tool, ToolError};

/// A read-write or read-only anchor, a second folder outside it, and both under a folder where a wide grant is
/// possible.
struct Rig {
    _base: TempDir,
    root: PathBuf,
    other: PathBuf,
    access: FsAccess,
}

impl Rig {
    fn new(mode: Access) -> Self {
        let base = eligible_tmp();
        let top = canonical(base.path());
        let root = top.join("root");
        let other = top.join("other");
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::create_dir_all(other.join("sub")).unwrap();
        std::fs::write(root.join("src/a.rs"), "a").unwrap();
        std::fs::write(other.join("a.txt"), "a").unwrap();
        std::fs::write(other.join("sub/b.txt"), "b").unwrap();
        let access = FsAccess::new(Sandbox::for_dir(&root, mode).unwrap());
        Self {
            _base: base,
            root,
            other,
            access,
        }
    }

    fn at(&self, dir: &Path, rest: &str) -> String {
        dir.join(rest).to_str().unwrap().to_owned()
    }
}

fn spec_of(name: &str) -> ToolSpec {
    specs()
        .into_iter()
        .find(|spec| spec.name.as_str() == name)
        .unwrap()
}

/// The verdict of `access`'s policy for one call, with `grants` as the live grants.
async fn verdict(access: &FsAccess, name: &str, args: Value, grants: Vec<Grant>) -> Verdict {
    let policy = AllowListPolicy::new(access.clone());
    let call = ToolCall::new("c1", name, args);
    let cx = testing::turn_context_with((), grants, Vec::new());
    ToolPolicy::<()>::check(&policy, &call, &spec_of(name), &cx).await
}

/// A recorded grant on `dir`.
fn grant(dir: &Path, action: SubjectAction, scope: GrantScope, id: u64) -> Grant {
    let dir = CanonicalDir::new(dir).unwrap();
    let subject = Subject::path(dir.display(), action, dir_key(&dir));
    Grant::recorded(GrantId::new(id), &subject, scope, "read_file", 1)
}

/// The reason and the detail of an `Ask`.
fn ask(verdict: &Verdict) -> (&str, &AskDetail) {
    match verdict {
        Verdict::Ask {
            reason,
            detail: Some(detail),
        } => (reason, detail),
        other => panic!("expected an ask with a detail, got {other:?}"),
    }
}

const ALL_SCOPES: [GrantScope; 4] = [
    GrantScope::Once,
    GrantScope::Turn,
    GrantScope::Session,
    GrantScope::Always,
];

mod rows {
    use super::*;

    #[test]
    fn a00_the_six_names_are_the_toolkits_tools() {
        for name in [
            "list_files",
            "find_files",
            "search_text",
            "read_file",
            "write_file",
            "edit_file",
        ] {
            assert!(FsTool::of(name).is_some(), "{name}");
        }
        assert!(FsTool::of("grep_files").is_none());
        assert!(FsTool::of("load_toolkit").is_none());
    }

    #[test]
    fn a00_a_refusal_repeats_the_input_capped_and_without_controls() {
        assert_eq!(echo("a\nb\u{1b}c"), "a?b?c");
        assert_eq!(echo("a\u{202e}b\u{200b}c"), "a?b?c");
        assert_eq!(echo(&"x".repeat(500)).len(), ECHO_CHARS);
    }

    /// A01: inside a read-write entry nothing is asked, for every tool.
    #[tokio::test]
    async fn a01_inside_a_read_write_entry_allows_every_tool() {
        let rig = Rig::new(Access::ReadWrite);
        let calls = [
            ("read_file", json!({"path": "src/a.rs"})),
            ("write_file", json!({"path": "src/new.rs", "content": "x"})),
            (
                "edit_file",
                json!({"path": "src/a.rs", "old": "a", "new": "b"}),
            ),
            ("list_files", json!({})),
            ("find_files", json!({"glob": "*.rs"})),
            ("search_text", json!({"pattern": "a"})),
        ];
        for (name, args) in calls {
            let got = verdict(&rig.access, name, args, Vec::new()).await;
            assert_eq!(got, Verdict::Allow, "{name}");
        }
    }

    /// A02: a write inside a read entry asks, with a Write subject on the canonical folder.
    #[tokio::test]
    async fn a02_a_write_in_a_read_entry_asks_with_a_write_subject() {
        let rig = Rig::new(Access::Read);
        let got = verdict(
            &rig.access,
            "write_file",
            json!({"path": "src/new.rs", "content": "x"}),
            Vec::new(),
        )
        .await;
        let (reason, detail) = ask(&got);
        assert_eq!(reason, "write src/new.rs");
        assert_eq!(detail.summary(), "write to a read-only folder");
        assert_eq!(detail.severity(), Some(Severity::High));
        let subject = &detail.subjects()[0];
        assert_eq!(subject.action(), SubjectAction::Write);
        assert_eq!(subject.label(), "src/new.rs");
        let src = CanonicalDir::new(rig.root.join("src")).unwrap();
        assert_eq!(subject.key(), &dir_key(&src));
        assert_eq!(subject.covers(), Some(src.display()));
        // the folder is under the build's own dir: every scope is on offer
        assert_eq!(detail.scopes(), ALL_SCOPES);
    }

    /// A03: an outside folder where a wide grant is possible offers every scope; one under `/tmp` offers Once.
    #[tokio::test]
    async fn a03_the_scopes_follow_the_eligibility_of_the_folder() {
        let rig = Rig::new(Access::ReadWrite);
        let args = json!({"path": rig.at(&rig.other, "a.txt")});
        let got = verdict(&rig.access, "read_file", args, Vec::new()).await;
        let (reason, detail) = ask(&got);
        assert!(reason.starts_with("read "), "{reason}");
        assert_eq!(detail.summary(), "read outside the allowed folders");
        assert_eq!(detail.severity(), Some(Severity::Medium));
        assert_eq!(detail.scopes(), ALL_SCOPES);

        let temp = tempfile::tempdir().unwrap();
        std::fs::write(temp.path().join("f.txt"), "x").unwrap();
        // the long canonical form: a Windows temp dir can carry an 8.3 `RUNNER~1` name, which is refused
        let file = canonical(temp.path()).join("f.txt");
        let args = json!({"path": file.to_str().unwrap()});
        let got = verdict(&rig.access, "read_file", args, Vec::new()).await;
        assert_eq!(ask(&got).1.scopes(), [GrantScope::Once]);
    }

    /// A04: an outside path that is a link into an entry is denied with the entry-relative name, never asked.
    #[cfg(unix)]
    #[tokio::test]
    async fn a04_a_link_into_an_entry_is_denied_with_the_suggestion() {
        let rig = Rig::new(Access::ReadWrite);
        std::os::unix::fs::symlink(rig.root.join("src/a.rs"), rig.other.join("link")).unwrap();
        let args = json!({"path": rig.at(&rig.other, "link")});
        let got = verdict(&rig.access, "read_file", args, Vec::new()).await;
        match got {
            Verdict::Deny { reason, .. } => {
                assert!(reason.contains("reached through a link"), "{reason}");
                assert!(reason.ends_with("use \"src/a.rs\" instead."), "{reason}");
            }
            other => panic!("expected a deny, got {other:?}"),
        }
    }

    /// A24: a directory target is its own covering dir; a file target's is its parent.
    #[tokio::test]
    async fn a24_the_covering_dir_of_a_directory_and_of_a_file() {
        let rig = Rig::new(Access::ReadWrite);
        let sub = CanonicalDir::new(rig.other.join("sub")).unwrap();
        let got = verdict(
            &rig.access,
            "list_files",
            json!({"path": rig.at(&rig.other, "sub")}),
            Vec::new(),
        )
        .await;
        let subject = &ask(&got).1.subjects()[0];
        assert_eq!(subject.key(), &dir_key(&sub));
        assert_eq!(subject.covers(), None);
        let got = verdict(
            &rig.access,
            "read_file",
            json!({"path": rig.at(&rig.other, "sub/b.txt")}),
            Vec::new(),
        )
        .await;
        let subject = &ask(&got).1.subjects()[0];
        assert_eq!(subject.key(), &dir_key(&sub));
        assert_eq!(subject.covers(), Some(sub.display()));
        assert!(subject.label().ends_with("b.txt"), "{}", subject.label());
    }

    /// A12: a Read grant does not cover a write; a Write grant covers a later read. A grant on a folder above
    /// covers the folders below.
    #[tokio::test]
    async fn a12_a_read_grant_does_not_cover_a_write() {
        let rig = Rig::new(Access::ReadWrite);
        let read = grant(&rig.other, SubjectAction::Read, GrantScope::Session, 7);
        let args = json!({"path": rig.at(&rig.other, "sub/b.txt")});
        let got = verdict(&rig.access, "read_file", args, vec![read.clone()]).await;
        assert!(
            matches!(got, Verdict::Granted { grant, .. } if grant == GrantId::new(7)),
            "{got:?}"
        );
        let args = json!({"path": rig.at(&rig.other, "sub/new.txt"), "content": "x"});
        let got = verdict(&rig.access, "write_file", args, vec![read]).await;
        let subject = &ask(&got).1.subjects()[0];
        assert_eq!(subject.action(), SubjectAction::Write);

        let write = grant(&rig.other, SubjectAction::Write, GrantScope::Turn, 8);
        let args = json!({"path": rig.at(&rig.other, "a.txt")});
        let got = verdict(&rig.access, "read_file", args, vec![write]).await;
        assert!(matches!(got, Verdict::Granted { .. }), "{got:?}");
    }

    /// A13/A15: a secret under a granted dir is denied with the sandbox's own text, whatever the grant.
    #[tokio::test]
    async fn a13_a_secret_is_denied_with_the_sandbox_text_whatever_the_grant() {
        let rig = Rig::new(Access::ReadWrite);
        std::fs::write(rig.other.join(".env"), "k=v").unwrap();
        std::fs::write(rig.root.join(".env"), "k=v").unwrap();
        let held = grant(&rig.other, SubjectAction::Write, GrantScope::Always, 3);
        for (path, grants) in [
            (rig.at(&rig.other, ".env"), vec![held]),
            (rig.at(&rig.root, ".env"), Vec::new()),
        ] {
            let want = rig
                .access
                .sandbox()
                .check(&path, Access::Read)
                .unwrap_err()
                .to_string();
            let got = verdict(&rig.access, "read_file", json!({"path": path}), grants).await;
            assert_eq!(got, Verdict::deny(want));
        }
    }

    /// A16: arguments that do not decode are allowed here, so the tool fails first with its own text.
    #[tokio::test]
    async fn a16_undecodable_arguments_are_allowed_to_the_tool() {
        let rig = Rig::new(Access::Read);
        for args in [
            json!({"nope": 1}),
            json!({"path": 5}),
            json!("not an object"),
        ] {
            let got = verdict(&rig.access, "read_file", args, Vec::new()).await;
            assert_eq!(got, Verdict::Allow);
        }
        let tool = ReadFile::new(rig.access.clone());
        let cx = testing::tool_context((), "c1");
        let failed = tool
            .call(ToolCall::new("c1", "read_file", json!({"nope": 1})), cx)
            .await
            .unwrap_err();
        assert!(matches!(failed, ToolError::InvalidArguments { .. }));
    }

    /// A19: with `ask_writes` a write inside a read-write entry asks, and a Write grant makes later ones granted.
    #[tokio::test]
    async fn a19_ask_writes_asks_inside_a_read_write_entry() {
        let rig = Rig::new(Access::ReadWrite);
        let access = rig.access.clone().with_ask_writes(true);
        let args = json!({"path": "src/new.rs", "content": "x"});
        let got = verdict(&access, "write_file", args.clone(), Vec::new()).await;
        let (_, detail) = ask(&got);
        assert_eq!(detail.summary(), "write in an allowed folder");
        assert_eq!(detail.subjects()[0].action(), SubjectAction::Write);
        // reads inside are still not asked
        let read = json!({"path": "src/a.rs"});
        assert_eq!(
            verdict(&access, "read_file", read, Vec::new()).await,
            Verdict::Allow
        );
        let held = grant(
            &rig.root.join("src"),
            SubjectAction::Write,
            GrantScope::Turn,
            4,
        );
        let got = verdict(&access, "write_file", args, vec![held]).await;
        assert!(matches!(got, Verdict::Granted { .. }), "{got:?}");
    }

    /// A10: a wide grant is refused on `/`, on home, on an ancestor of home, on a protected dir and on `/etc`,
    /// however it arrives; Once and an eligible dir are accepted. The same rule keeps such a grant from covering a
    /// call in `check`.
    #[tokio::test]
    async fn a10_seeds_on_ineligible_dirs_are_refused() {
        let tmp = eligible_tmp();
        let top = canonical(tmp.path());
        let home = top.join("home");
        let proj = home.join("proj");
        let guarded = top.join("guarded");
        std::fs::create_dir_all(&proj).unwrap();
        std::fs::create_dir_all(&guarded).unwrap();
        let anchor = CanonicalDir::new(&proj).unwrap();
        let sandbox = Sandbox::builder(anchor.clone())
            .entry(AllowedEntry::new(anchor, Access::ReadWrite))
            .protect(&guarded)
            .home(&home)
            .build()
            .unwrap();
        let policy = AllowListPolicy::new(FsAccess::new(sandbox));
        let seed = |dir: &str, scope: GrantScope| {
            Grant::seed(
                GrantKey::new(KEY_OWNER, KEY_DIR, dir).unwrap(),
                SubjectAction::Read,
                scope,
                "x",
                crate::policy::SubjectKind::Path,
            )
        };
        let text = |p: &Path| p.to_str().unwrap().to_owned();
        let bad = [
            "/".to_owned(),
            text(&home),
            text(&top),
            text(&guarded),
            "/etc".to_owned(),
            "/usr/share".to_owned(),
            "relative/dir".to_owned(),
        ];
        for dir in &bad {
            for scope in [GrantScope::Turn, GrantScope::Session, GrantScope::Always] {
                assert!(
                    !ToolPolicy::<()>::accept_grant(&policy, &seed(dir, scope)),
                    "{dir} {scope:?}"
                );
            }
        }
        for scope in ALL_SCOPES {
            assert!(
                ToolPolicy::<()>::accept_grant(&policy, &seed(&text(&proj), scope)),
                "{scope:?}"
            );
        }
        // a foreign key goes to the fallback; an fs key that is not a dir is refused
        let foreign = Grant::seed(
            GrantKey::new("mcp", "tool", "x").unwrap(),
            SubjectAction::Execute,
            GrantScope::Session,
            "x",
            crate::policy::SubjectKind::Path,
        );
        assert!(ToolPolicy::<()>::accept_grant(&policy, &foreign));
        let odd = Grant::seed(
            GrantKey::new(KEY_OWNER, "file", "/x").unwrap(),
            SubjectAction::Read,
            GrantScope::Once,
            "x",
            crate::policy::SubjectKind::Path,
        );
        assert!(!ToolPolicy::<()>::accept_grant(&policy, &odd));

        // a wide grant that a custom policy recorded on home never covers a call below it
        let rig = Rig::new(Access::ReadWrite);
        let outer = rig.other.parent().unwrap().to_path_buf();
        let wide = Grant::recorded(
            GrantId::new(9),
            &Subject::path(
                "x",
                SubjectAction::Read,
                dir_key(&CanonicalDir::new(&outer).unwrap()),
            ),
            GrantScope::Always,
            "read_file",
            1,
        );
        let cx_grants = vec![wide];
        let args = json!({"path": rig.at(&rig.other, "a.txt")});
        let got = verdict(&rig.access, "read_file", args, cx_grants).await;
        assert!(
            matches!(got, Verdict::Granted { .. }),
            "an eligible parent covers: {got:?}"
        );
        let sandbox = Sandbox::builder(CanonicalDir::new(&rig.root).unwrap())
            .no_protected_dirs()
            .home(&outer)
            .build()
            .unwrap();
        let homed = FsAccess::new(sandbox);
        let wide = Grant::recorded(
            GrantId::new(9),
            &Subject::path(
                "x",
                SubjectAction::Read,
                dir_key(&CanonicalDir::new(&outer).unwrap()),
            ),
            GrantScope::Always,
            "read_file",
            1,
        );
        let args = json!({"path": rig.at(&rig.other, "a.txt")});
        let got = verdict(&homed, "read_file", args, vec![wide]).await;
        assert!(
            matches!(got, Verdict::Ask { .. }),
            "home never covers: {got:?}"
        );
    }

    /// A10: an OS dir is asked for Once only.
    #[cfg(unix)]
    #[tokio::test]
    async fn a10_an_os_dir_offers_once_only() {
        let rig = Rig::new(Access::ReadWrite);
        for dir in ["/usr", "/etc"] {
            let got = verdict(&rig.access, "list_files", json!({"path": dir}), Vec::new()).await;
            let (_, detail) = ask(&got);
            assert_eq!(detail.scopes(), [GrantScope::Once], "{dir}");
        }
    }

    /// A23: a check that stalls is cut at `check_timeout` with the fixed text; a cancel ends it at once.
    #[tokio::test]
    async fn a23_a_stalled_check_is_denied_in_time_and_a_cancel_ends_it_at_once() {
        let rig = Rig::new(Access::ReadWrite);
        let access = rig
            .access
            .clone()
            .with_limits(FsLimits::new().with_check_timeout(Duration::from_millis(100)));
        access.stall_check_for_test(700);
        let started = Instant::now();
        let got = verdict(
            &access,
            "read_file",
            json!({"path": "src/a.rs"}),
            Vec::new(),
        )
        .await;
        assert_eq!(got, Verdict::deny("the path could not be checked in time"));
        assert!(started.elapsed() < Duration::from_millis(600));

        let access = rig.access.clone();
        access.stall_check_for_test(700);
        let policy = AllowListPolicy::new(access);
        let cx = testing::turn_context(());
        let call = ToolCall::new("c1", "read_file", json!({"path": "src/a.rs"}));
        let spec = spec_of("read_file");
        let canceller = cx.cancel().clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(30)).await;
            canceller.cancel();
        });
        let started = Instant::now();
        let got = ToolPolicy::<()>::check(&policy, &call, &spec, &cx).await;
        assert!(matches!(got, Verdict::Deny { .. }), "{got:?}");
        assert!(started.elapsed() < Duration::from_millis(500));
    }

    /// A25 (policy half): a wide grant on a folder does not cover a sub-folder with an unusual name, which is
    /// asked for Once.
    #[cfg(unix)]
    #[tokio::test]
    async fn a25_an_unusual_sub_dir_under_a_wide_grant_is_asked_for_once() {
        let rig = Rig::new(Access::ReadWrite);
        // the model cannot type the name, so it reaches the folder through a link
        let odd = rig.other.join("a\u{202e}b");
        std::fs::create_dir(&odd).unwrap();
        std::fs::write(odd.join("x"), "x").unwrap();
        std::os::unix::fs::symlink(&odd, rig.other.join("via")).unwrap();
        let reached = rig.other.join("via").join("x");
        let wide = grant(&rig.other, SubjectAction::Read, GrantScope::Session, 5);
        let args = json!({"path": reached.to_str().unwrap()});
        let got = verdict(&rig.access, "read_file", args, vec![wide.clone()]).await;
        let (_, detail) = ask(&got);
        assert_eq!(detail.scopes(), [GrantScope::Once]);
        // and a plain sibling is granted
        let args = json!({"path": rig.at(&rig.other, "a.txt")});
        let got = verdict(&rig.access, "read_file", args, vec![wide.clone()]).await;
        assert!(matches!(got, Verdict::Granted { .. }), "{got:?}");

        // the tool side, when a policy stub answered Granted anyway: it refuses and opens nothing
        let admission = CallAdmission::new(Decision::Allowed, vec![wide]);
        let refused = sandbox_for(
            &rig.access,
            &admission,
            reached.to_str().unwrap(),
            Access::Read,
        );
        assert_eq!(
            refused.unwrap_err().to_string(),
            ToolError::failed(OWN_APPROVAL).to_string()
        );
    }

    /// A27b: the protection state survives `with_limits` and `with_ask_writes`, and a later success clears a failure.
    #[test]
    fn a27b_the_protection_state_carries_over_a_rebuild() {
        let rig = Rig::new(Access::ReadWrite);
        let store = rig.root.join("sessions");
        std::fs::create_dir(&store).unwrap();
        rig.access.fail_protect_for_test(true);
        assert!(rig.access.turn_start_hook()(Some(&store)).is_err());
        let rebuilt = rig
            .access
            .clone()
            .with_limits(FsLimits::new())
            .with_ask_writes(true);
        assert!(rebuilt.writes_refused());
        rebuilt.fail_protect_for_test(false);
        assert!(rebuilt.turn_start_hook()(Some(&store)).is_ok());
        assert!(!rebuilt.writes_refused());
        let again = rebuilt.clone().with_limits(FsLimits::new());
        assert!(!again.writes_refused());
    }

    /// A27: when the store cannot be protected, every fs call refuses with the fixed text, reads under the store's
    /// parent included, and nothing is written; a later successful protect lets calls through again.
    #[tokio::test]
    async fn a27_a_store_that_cannot_be_protected_refuses_every_call() {
        let rig = Rig::new(Access::ReadWrite);
        let store = rig.root.join("sessions");
        std::fs::create_dir(&store).unwrap();
        rig.access.fail_protect_for_test(true);
        let hook = rig.access.turn_start_hook();
        assert!(hook(Some(&store)).is_err());
        assert!(rig.access.writes_refused());
        let target = store.join("s.jsonl");
        let args = json!({"path": target.to_str().unwrap(), "content": "x"});
        let got = verdict(&rig.access, "write_file", args.clone(), Vec::new()).await;
        assert_eq!(got, Verdict::deny(STORE_UNPROTECTED));
        let tool = WriteFile::new(rig.access.clone());
        let cx = testing::tool_context((), "c1");
        let failed = tool
            .call(ToolCall::new("c1", "write_file", args), cx)
            .await
            .unwrap_err();
        assert_eq!(
            failed.to_string(),
            ToolError::failed(STORE_UNPROTECTED).to_string()
        );
        assert!(!target.exists());
        let read = json!({"path": "src/a.rs"});
        let got = verdict(&rig.access, "read_file", read.clone(), Vec::new()).await;
        assert_eq!(got, Verdict::deny(STORE_UNPROTECTED));
        let tool = ReadFile::new(rig.access.clone());
        let cx = testing::tool_context((), "c2");
        let failed = tool
            .call(ToolCall::new("c2", "read_file", read.clone()), cx)
            .await
            .unwrap_err();
        assert_eq!(
            failed.to_string(),
            ToolError::failed(STORE_UNPROTECTED).to_string()
        );
        rig.access.fail_protect_for_test(false);
        assert!(hook(Some(&store)).is_ok());
        let got = verdict(&rig.access, "read_file", read, Vec::new()).await;
        assert_eq!(got, Verdict::Allow);
    }

    /// A26 (core): protecting two stores accumulates, repeating one changes nothing, and a later `add_entry` keeps
    /// both.
    #[tokio::test]
    async fn a26_protect_accumulates_and_is_idempotent() {
        let rig = Rig::new(Access::ReadWrite);
        let one = rig.root.join("one");
        let two = rig.root.join("two");
        std::fs::create_dir(&one).unwrap();
        std::fs::create_dir(&two).unwrap();
        rig.access.protect(&one).unwrap();
        rig.access.protect(&one).unwrap();
        rig.access.protect(&two).unwrap();
        let extra = tempfile::tempdir().unwrap();
        let entry = AllowedEntry::new(CanonicalDir::new(extra.path()).unwrap(), Access::Read);
        rig.access.add_entry(entry).unwrap();
        for dir in [&one, &two] {
            let path = dir.join("s.jsonl");
            let args = json!({"path": path.to_str().unwrap(), "content": "x"});
            let got = verdict(&rig.access, "write_file", args, Vec::new()).await;
            assert!(matches!(got, Verdict::Deny { .. }), "{got:?}");
        }
        assert!(!rig.access.writes_refused());
    }

    /// The install's hook: a store seen once costs nothing later, and no location only warns.
    #[test]
    fn a26_the_hook_protects_each_location_once() {
        let rig = Rig::new(Access::ReadWrite);
        let store = rig.root.join("sessions");
        std::fs::create_dir(&store).unwrap();
        let hook = rig.access.turn_start_hook();
        assert!(hook(Some(&store)).is_ok());
        // a second turn is a set lookup: it still succeeds when the dir is gone
        std::fs::remove_dir(&store).unwrap();
        assert!(hook(Some(&store)).is_ok());
        assert!(hook(None).is_ok());
        assert!(hook(None).is_ok());
        assert!(!rig.access.writes_refused());
        // a location that cannot be protected fails closed, and the same one protected later clears it
        let other = rig.root.join("other-store");
        std::fs::create_dir(&other).unwrap();
        rig.access.fail_protect_for_test(true);
        assert!(hook(Some(&other)).is_err());
        assert!(rig.access.writes_refused());
        // the store that was protected before is still skipped
        assert!(hook(Some(&store)).is_ok());
        assert!(rig.access.writes_refused());
        rig.access.fail_protect_for_test(false);
        assert!(hook(Some(&other)).is_ok());
        assert!(!rig.access.writes_refused());
        // a relative location is refused by the sandbox itself
        assert!(hook(Some(Path::new("relative/store"))).is_err());
        assert!(rig.access.writes_refused());
    }

    /// K11 core: the policy serves the fs toolkit, and only the fallback decides for others.
    #[test]
    fn k11_the_policy_serves_the_fs_toolkit() {
        let rig = Rig::new(Access::Read);
        let policy = rig.access.policy();
        let fs = ToolkitName::new("fs").unwrap();
        let other = ToolkitName::new("other").unwrap();
        assert!(ToolPolicy::<()>::serves_toolkit(&policy, &fs));
        assert_eq!(
            ToolPolicy::<()>::serves_toolkit(&policy, &other),
            ToolPolicy::<()>::serves_toolkit(&AllowAll, &other)
        );
    }

    /// B4: the policy, installed without the toolkit, still decides for a call that has an fs tool's name: it
    /// never allows an outside path.
    #[tokio::test]
    async fn b4_allowlist_without_fs_toolkit_fails_closed_for_an_outside_path() {
        let rig = Rig::new(Access::Read);
        let args = json!({"path": rig.at(&rig.other, "a.txt")});
        let got = verdict(&rig.access, "read_file", args, Vec::new()).await;
        assert!(matches!(got, Verdict::Ask { .. }), "{got:?}");
        // and a call that is not an fs tool goes to the fallback
        let policy = AllowListPolicy::new(rig.access.clone());
        let call = ToolCall::new("c1", "other_tool", json!({}));
        let spec = ToolSpec::new("other_tool", "x", json!({"type": "object"}));
        let cx = testing::turn_context(());
        let got = ToolPolicy::<()>::check(&policy, &call, &spec, &cx).await;
        assert_eq!(got, Verdict::Allow);
    }

    /// A14b (tool side): an outside path reached through a link in its parent is checked as the canonical folder.
    /// A Once grant opens it as written; a folder grant covers only inputs that are written below the folder, so
    /// the sandbox refuses the same input (`NotAllowed`): safe, and the model is told the path is not allowed.
    #[cfg(unix)]
    #[test]
    fn a14b_a_folder_grant_does_not_open_a_path_written_through_a_link() {
        let rig = Rig::new(Access::ReadWrite);
        let alias = rig.other.parent().unwrap().join("alias");
        std::os::unix::fs::symlink(&rig.other, &alias).unwrap();
        let path = alias.join("a.txt");
        let path = path.to_str().unwrap();
        let base = rig.access.sandbox();
        let checked = base.check(path, Access::Read).unwrap();
        assert_eq!(checked.standing(), Standing::Outside);
        assert_eq!(checked.dir().path(), rig.other);
        let once = base.with_grant(&checked.grant_once()).unwrap();
        assert!(once.open_file(path).is_ok());
        let wide = base.with_grant(&checked.grant_dir().unwrap()).unwrap();
        assert!(wide.open_file(path).is_err());
    }

    /// A20: an `Allowed` call with no admitting grant runs on the base sandbox, which refuses an outside path.
    #[test]
    fn a20_no_admitting_grant_means_the_base_sandbox() {
        let rig = Rig::new(Access::ReadWrite);
        let admission = CallAdmission::default();
        let path = rig.at(&rig.other, "a.txt");
        let sandbox = sandbox_for(&rig.access, &admission, &path, Access::Read).unwrap();
        assert!(sandbox.open_file(&path).is_err());
        let inside = sandbox_for(&rig.access, &admission, "src/a.rs", Access::Read).unwrap();
        assert!(inside.open_file("src/a.rs").is_ok());
    }

    /// A11: a grant for one dir does not cover a path that resolves to another one at run time.
    #[test]
    fn a11_a_grant_does_not_follow_the_path_to_another_dir() {
        let rig = Rig::new(Access::ReadWrite);
        let elsewhere = rig.other.join("sub");
        let held = grant(&elsewhere, SubjectAction::Read, GrantScope::Once, 2);
        let admission = CallAdmission::new(Decision::Allowed, vec![held.clone()]);
        // the approved dir works
        let path = rig.at(&elsewhere, "b.txt");
        let ok = sandbox_for(&rig.access, &admission, &path, Access::Read).unwrap();
        assert!(ok.open_file(&path).is_ok());
        // the same grant, for a path that now resolves to a different dir, is refused
        let path = rig.at(&rig.other, "a.txt");
        let err = sandbox_for(&rig.access, &admission, &path, Access::Read).unwrap_err();
        assert!(
            err.to_string()
                .contains("path changed after it was approved"),
            "{err}"
        );
        // the approved folder is replaced by a link to another folder: the tool side refuses, opens nothing
        let real = rig.other.join("swap_real");
        std::fs::create_dir_all(&real).unwrap();
        std::fs::write(real.join("c.txt"), "c").unwrap();
        let approved = grant(&real, SubjectAction::Read, GrantScope::Once, 4);
        let admission = CallAdmission::new(Decision::Allowed, vec![approved]);
        let before = rig.at(&real, "c.txt");
        assert!(sandbox_for(&rig.access, &admission, &before, Access::Read).is_ok());
        std::fs::rename(&real, rig.other.join("swap_moved")).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(rig.other.join("sub"), &real).unwrap();
        #[cfg(unix)]
        {
            let after = rig.at(&real, "b.txt");
            let err = sandbox_for(&rig.access, &admission, &after, Access::Read).unwrap_err();
            assert!(
                err.to_string()
                    .contains("path changed after it was approved"),
                "{err}"
            );
        }
        // a Once grant never covers a folder below its own
        let above = grant(&rig.other, SubjectAction::Read, GrantScope::Once, 3);
        let admission = CallAdmission::new(Decision::Allowed, vec![above]);
        let path = rig.at(&elsewhere, "b.txt");
        assert!(sandbox_for(&rig.access, &admission, &path, Access::Read).is_err());
    }

    /// The tool side mints a wide grant for a folder below a wide grant, and a write needs a Write grant.
    #[test]
    fn a12_the_tool_side_uses_a_wide_grant_for_a_folder_below_it() {
        let rig = Rig::new(Access::ReadWrite);
        let wide = grant(&rig.other, SubjectAction::Write, GrantScope::Session, 6);
        let admission = CallAdmission::new(Decision::Allowed, vec![wide]);
        let path = rig.at(&rig.other, "sub/b.txt");
        let sandbox = sandbox_for(&rig.access, &admission, &path, Access::Read).unwrap();
        assert!(sandbox.open_file(&path).is_ok());
        let new = rig.at(&rig.other, "sub/new.txt");
        let sandbox = sandbox_for(&rig.access, &admission, &new, Access::ReadWrite).unwrap();
        assert!(
            sandbox
                .write_file(&new, b"x", &crate::fs_sandbox::WriteOptions::new())
                .is_ok()
        );
        let read_only = grant(&rig.other, SubjectAction::Read, GrantScope::Session, 7);
        let admission = CallAdmission::new(Decision::Allowed, vec![read_only]);
        assert!(sandbox_for(&rig.access, &admission, &new, Access::ReadWrite).is_err());
    }

    /// A Session grant on the parent of the temp folder (`AppData\Local`) does not cover a call below the temp
    /// folder. The ancestor rule makes that parent ineligible, so the grant is no wide cover at all: the policy asks
    /// Once, and the tool side finds no usable cover, refuses with the CHANGED text and mints nothing. (The
    /// own-approval answer for "a wide grant above, but this folder cannot carry one" is unreachable on Windows
    /// since the ancestor rule: a folder above a never-always one is never eligible; a25 pins that answer on Unix.)
    #[cfg(windows)]
    #[tokio::test]
    async fn a29_a_wide_grant_on_an_ancestor_does_not_cover_a_temp_folder() {
        let rig = Rig::new(Access::ReadWrite);
        let temp = tempfile::tempdir().unwrap();
        let file = canonical(temp.path()).join("f.txt");
        std::fs::write(&file, "x").unwrap();
        let ancestor = canonical(&std::env::temp_dir())
            .parent()
            .unwrap()
            .to_owned();
        let wide = grant(&ancestor, SubjectAction::Read, GrantScope::Session, 9);
        let path = file.to_str().unwrap().to_owned();
        let args = json!({ "path": path });
        let got = verdict(&rig.access, "read_file", args, vec![wide.clone()]).await;
        assert_eq!(ask(&got).1.scopes(), [GrantScope::Once], "{got:?}");
        let admission = CallAdmission::new(Decision::Allowed, vec![wide]);
        let err = sandbox_for(&rig.access, &admission, &path, Access::Read).unwrap_err();
        assert_eq!(err.to_string(), ToolError::failed(CHANGED).to_string());
    }

    /// L4 (security-b4): a wide grant that admitted the call but was revoked before the tool ran is refused with
    /// the CHANGED text; the same grant, still live, works.
    #[test]
    fn a28_a_wide_grant_revoked_after_admission_is_refused_by_the_tool() {
        let rig = Rig::new(Access::ReadWrite);
        let wide = grant(&rig.other, SubjectAction::Read, GrantScope::Session, 8);
        let admission = CallAdmission::new(Decision::Allowed, vec![wide.clone()]);
        let path = rig.at(&rig.other, "sub/b.txt");
        let live = GrantsView::from_grants(Arc::from(vec![wide]));
        let ok = sandbox_with(&rig.access, &admission, Some(&live), &path, Access::Read).unwrap();
        assert!(ok.open_file(&path).is_ok());
        let revoked = GrantsView::from_grants(Arc::from(Vec::new()));
        let err =
            sandbox_with(&rig.access, &admission, Some(&revoked), &path, Access::Read).unwrap_err();
        assert_eq!(err.to_string(), ToolError::failed(CHANGED).to_string());
        // no grant state: the check is skipped
        assert!(sandbox_with(&rig.access, &admission, None, &path, Access::Read).is_ok());
    }
}
