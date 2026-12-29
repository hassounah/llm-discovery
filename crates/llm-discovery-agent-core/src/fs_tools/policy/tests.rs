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

/// A project folder `proj` (the anchor, no entries) with `src` and `tests`, a sibling `other`, and the home
/// `home`, all under a folder where a wide grant is possible (the rows of 0009 C1: AN01-AN15).
struct AnchorRig {
    _base: TempDir,
    top: PathBuf,
    anchor: PathBuf,
    access: FsAccess,
}

impl AnchorRig {
    /// `on` is `with_anchor_asks`; `shape` adds entries or protected dirs to the builder.
    fn build(
        on: bool,
        shape: impl FnOnce(
            crate::fs_sandbox::SandboxBuilder,
            &Path,
        ) -> crate::fs_sandbox::SandboxBuilder,
    ) -> Self {
        let base = eligible_tmp();
        let top = canonical(base.path());
        let anchor = top.join("proj");
        for dir in ["proj/src", "proj/tests", "other", "home"] {
            std::fs::create_dir_all(top.join(dir)).unwrap();
        }
        std::fs::write(anchor.join("src/a.rs"), "a").unwrap();
        std::fs::write(anchor.join("tests/b.rs"), "b").unwrap();
        std::fs::write(top.join("other/c.txt"), "c").unwrap();
        let builder = Sandbox::builder(CanonicalDir::new(&anchor).unwrap())
            .no_protected_dirs()
            .home(top.join("home"));
        let sandbox = shape(builder, &top).build().unwrap();
        let access = FsAccess::new(sandbox).with_anchor_asks(on);
        Self {
            _base: base,
            top,
            anchor,
            access,
        }
    }

    fn new(on: bool) -> Self {
        Self::build(on, |builder, _| builder)
    }

    fn anchor_dir(&self) -> CanonicalDir {
        CanonicalDir::new(&self.anchor).unwrap()
    }

    /// The verdict for a `read_file` of `path` (relative to the anchor, or absolute).
    async fn read(&self, path: &str, grants: Vec<Grant>) -> Verdict {
        verdict(&self.access, "read_file", json!({ "path": path }), grants).await
    }

    /// The grant a user's answer to the ask for `read_file` of `path` records: the ask's own subject, scope and
    /// tool, as the library keeps it.
    async fn answered(&self, path: &str, scope: GrantScope, id: u64) -> Grant {
        let got = self.read(path, Vec::new()).await;
        let (_, detail) = ask(&got);
        let subject = detail.subjects()[0].clone();
        Grant::recorded(GrantId::new(id), &subject, scope, "read_file", 1)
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
            assert!(FsTool::of(name, false).is_some(), "{name}");
            assert!(FsTool::of(name, true).is_some(), "{name}");
        }
        assert!(FsTool::of("grep_files", true).is_none());
        assert!(FsTool::of("load_toolkit", true).is_none());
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

    /// AN01: by default a read in `anchor/src` asks with the key of its own folder, as before; and a Once grant keyed
    /// at the anchor gives today's result for a call below it, bit for bit (PB-M7).
    #[tokio::test]
    async fn an01_default_asks_for_the_own_folder_and_ignores_an_anchor_once() {
        let rig = AnchorRig::new(false);
        let got = rig.read("src/a.rs", Vec::new()).await;
        let (reason, detail) = ask(&got);
        let src = CanonicalDir::new(rig.anchor.join("src")).unwrap();
        let expected = AskDetail::single(
            "read outside the allowed folders",
            // joined by component: the label uses the platform's separator
            Subject::path(
                rig.anchor.join("src").join("a.rs").to_str().unwrap(),
                SubjectAction::Read,
                dir_key(&src),
            )
            .with_covers(src.display()),
        )
        .with_scopes(&ALL_SCOPES)
        .with_severity(Severity::Medium);
        assert_eq!(detail, &expected);
        assert!(reason.starts_with("read "), "{reason}");
        // a Once grant at the anchor, recorded from an ask, does not run a call below it
        let subject = Subject::path(
            rig.anchor.join("src/a.rs").to_str().unwrap(),
            SubjectAction::Read,
            dir_key(&rig.anchor_dir()),
        );
        let once = Grant::recorded(GrantId::new(1), &subject, GrantScope::Once, "read_file", 1);
        let admission = CallAdmission::new(Decision::Allowed, vec![once]);
        let err = sandbox_for(&rig.access, &admission, "src/a.rs", Access::Read).unwrap_err();
        assert_eq!(err.to_string(), ToolError::failed(CHANGED).to_string());
    }

    /// AN02: on, a read in `anchor/src` asks with the key of the anchor, covers the anchor, and offers all four
    /// scopes.
    #[tokio::test]
    async fn an02_on_the_ask_names_the_anchor() {
        let rig = AnchorRig::new(true);
        let got = rig.read("src/a.rs", Vec::new()).await;
        let (_, detail) = ask(&got);
        let subject = &detail.subjects()[0];
        assert_eq!(subject.key(), &dir_key(&rig.anchor_dir()));
        assert_eq!(subject.covers(), Some(rig.anchor_dir().display()));
        assert_eq!(detail.scopes(), ALL_SCOPES);
        assert_eq!(detail.severity(), Some(Severity::Medium));
    }

    /// AN03: on, a Session answer covers a later read in `anchor/tests` with no ask.
    #[tokio::test]
    async fn an03_a_session_answer_covers_a_later_read_elsewhere_in_the_anchor() {
        let rig = AnchorRig::new(true);
        let session = rig.answered("src/a.rs", GrantScope::Session, 3).await;
        let got = rig.read("tests/b.rs", vec![session]).await;
        assert!(matches!(got, Verdict::Granted { .. }), "{got:?}");
    }

    /// AN04: on, a Once answer runs the call below the anchor; a second read asks again.
    #[tokio::test]
    async fn an04_a_once_answer_runs_the_call_and_the_next_one_asks_again() {
        let rig = AnchorRig::new(true);
        let once = rig.answered("src/a.rs", GrantScope::Once, 4).await;
        let admission = CallAdmission::new(Decision::Allowed, vec![once]);
        let sandbox = sandbox_for(&rig.access, &admission, "src/a.rs", Access::Read).unwrap();
        assert!(sandbox.open_file("src/a.rs").is_ok());
        let again = rig.read("src/a.rs", Vec::new()).await;
        assert!(matches!(again, Verdict::Ask { .. }), "{again:?}");
    }

    /// AN05 (i): a never-always own folder under an ineligible anchor: no anchor naming, Once only. (ii): an
    /// ineligible anchor (home) with an eligible own folder: the own folder's key, every scope (D356).
    #[tokio::test]
    async fn an05_an_ineligible_anchor_is_never_named() {
        let tmp = tempfile::tempdir().unwrap();
        let base = canonical(tmp.path());
        std::fs::create_dir_all(base.join("p/y")).unwrap();
        std::fs::write(base.join("p/y/f.txt"), "x").unwrap();
        let access = FsAccess::new(
            Sandbox::builder(CanonicalDir::new(base.join("p")).unwrap())
                .no_protected_dirs()
                .build()
                .unwrap(),
        )
        .with_anchor_asks(true);
        let got = verdict(&access, "read_file", json!({"path": "y/f.txt"}), Vec::new()).await;
        let (_, detail) = ask(&got);
        let own = CanonicalDir::new(base.join("p/y")).unwrap();
        assert_eq!(detail.subjects()[0].key(), &dir_key(&own));
        assert_eq!(detail.scopes(), [GrantScope::Once]);

        let rig = AnchorRig::build(true, |builder, top| {
            let home = CanonicalDir::new(top.join("proj")).unwrap();
            // home is the anchor itself
            builder.home(home.path().to_path_buf())
        });
        std::fs::create_dir_all(rig.anchor.join("src/app")).unwrap();
        std::fs::write(rig.anchor.join("src/app/m.rs"), "m").unwrap();
        let got = rig.read("src/app/m.rs", Vec::new()).await;
        let (_, detail) = ask(&got);
        let app = CanonicalDir::new(rig.anchor.join("src/app")).unwrap();
        assert_eq!(detail.subjects()[0].key(), &dir_key(&app));
        assert_eq!(detail.scopes(), ALL_SCOPES);
    }

    /// AN06: on, with an eligible anchor, folders inside it that cannot carry a wide grant are not named.
    #[tokio::test]
    async fn an06_unfit_folders_inside_the_anchor_keep_their_own_ask() {
        let rig = AnchorRig::build(true, |builder, top| builder.protect(top.join("proj/cfg")));
        let anchor_key = dir_key(&rig.anchor_dir());
        // (a) the protected dir inside the anchor is denied, no ask
        std::fs::create_dir_all(rig.anchor.join("cfg")).unwrap();
        std::fs::write(rig.anchor.join("cfg/s.txt"), "s").unwrap();
        let got = rig.read("cfg/s.txt", Vec::new()).await;
        assert!(matches!(got, Verdict::Deny { .. }), "{got:?}");
        // (b) an auto-run folder, (c) a hidden-character name, (d) an elided display, (e) created dirs:
        // each keeps its own folder's key and only "this call"
        // (c) the model cannot type a hidden character, but a link can lead to a folder that has one
        let hidden = rig.anchor.join("a\u{202E}b");
        std::fs::create_dir_all(&hidden).unwrap();
        std::fs::write(hidden.join("f.txt"), "x").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&hidden, rig.anchor.join("lnk")).unwrap();
        let long = (0..3).fold(rig.anchor.clone(), |dir, _| dir.join("d".repeat(120)));
        std::fs::create_dir_all(&long).unwrap();
        std::fs::write(long.join("f.txt"), "x").unwrap();
        std::fs::create_dir_all(rig.anchor.join(".git/hooks")).unwrap();
        std::fs::write(rig.anchor.join(".git/hooks/h"), "x").unwrap();
        #[cfg_attr(not(unix), allow(unused_mut))] // the link case below is unix only
        let mut cases = vec![
            (".git/hooks/h".to_owned(), rig.anchor.join(".git/hooks")),
            (long.join("f.txt").to_str().unwrap().to_owned(), long),
        ];
        #[cfg(unix)]
        cases.push(("lnk/f.txt".to_owned(), hidden));
        for (path, own) in cases {
            let got = rig.read(&path, Vec::new()).await;
            let (_, detail) = ask(&got);
            let own = CanonicalDir::new(own).unwrap();
            assert_eq!(detail.subjects()[0].key(), &dir_key(&own), "{path}");
            assert_ne!(detail.subjects()[0].key(), &anchor_key, "{path}");
            assert_eq!(detail.scopes(), [GrantScope::Once], "{path}");
        }
        // (e) a write that creates two folders has no folder to grant: today's ask
        let write = verdict(
            &rig.access,
            "write_file",
            json!({"path": "src/new1/new2/f.txt", "content": "x"}),
            Vec::new(),
        )
        .await;
        let (_, detail) = ask(&write);
        // the covering folder is `src`, below the anchor, and has no grant of its own to name
        let src = CanonicalDir::new(rig.anchor.join("src")).unwrap();
        assert_eq!(detail.subjects()[0].key(), &dir_key(&src));
        assert_eq!(detail.scopes(), [GrantScope::Once]);
    }

    /// AN07: a path outside the anchor is never named after it.
    #[tokio::test]
    async fn an07_a_path_outside_the_anchor_is_not_named_after_it() {
        let rig = AnchorRig::new(true);
        let outside = rig.top.join("other/c.txt");
        // (a `..` in the path is refused by the sandbox itself, so only the absolute form can ask)
        for path in [outside.to_str().unwrap()] {
            let got = rig.read(path, Vec::new()).await;
            let (_, detail) = ask(&got);
            let other = CanonicalDir::new(rig.top.join("other")).unwrap();
            assert_eq!(detail.subjects()[0].key(), &dir_key(&other), "{path}");
        }
    }

    /// AN08a: on, no entries: the label is the canonical file path, the covers text the anchor's, the key the anchor's.
    #[tokio::test]
    async fn an08a_the_ask_holds_the_canonical_forms() {
        let rig = AnchorRig::new(true);
        let got = rig.read("src/a.rs", Vec::new()).await;
        let (_, detail) = ask(&got);
        let subject = &detail.subjects()[0];
        let file = canonical(&rig.anchor.join("src/a.rs"));
        assert_eq!(subject.label(), file.to_str().unwrap());
        assert_eq!(subject.covers(), Some(rig.anchor_dir().display()));
        assert_eq!(subject.key(), &dir_key(&rig.anchor_dir()));
    }

    /// AN08b: on, an entry on the anchor and a path that reaches it through a link: denied with the suggestion.
    #[cfg(unix)]
    #[tokio::test]
    async fn an08b_a_link_into_an_entry_is_denied_not_asked() {
        let rig = AnchorRig::build(true, |builder, top| {
            builder.entry(AllowedEntry::new(
                CanonicalDir::new(top.join("proj")).unwrap(),
                Access::ReadWrite,
            ))
        });
        std::os::unix::fs::symlink(rig.anchor.join("src"), rig.top.join("other/lnk")).unwrap();
        let path = rig.top.join("other/lnk/a.rs");
        let got = rig.read(path.to_str().unwrap(), Vec::new()).await;
        match got {
            Verdict::Deny { reason } => assert!(reason.contains("use \"src/a.rs\""), "{reason}"),
            other => panic!("expected a deny, got {other:?}"),
        }
    }

    /// AN08c: on, links inside the anchor to `/etc` and to a `.ssh` are not named after the anchor.
    #[cfg(unix)]
    #[tokio::test]
    async fn an08c_a_link_out_of_the_anchor_is_not_named_after_it() {
        let rig = AnchorRig::new(true);
        std::fs::create_dir_all(rig.top.join("home/.ssh")).unwrap();
        std::fs::write(rig.top.join("home/.ssh/id"), "k").unwrap();
        std::os::unix::fs::symlink("/etc", rig.anchor.join("to_etc")).unwrap();
        std::os::unix::fs::symlink(rig.top.join("home/.ssh"), rig.anchor.join("to_ssh")).unwrap();
        for path in ["to_etc/hostname", "to_ssh/id"] {
            let got = rig.read(path, Vec::new()).await;
            match &got {
                Verdict::Deny { .. } => {}
                Verdict::Ask {
                    detail: Some(detail),
                    ..
                } => assert_ne!(
                    detail.subjects()[0].key(),
                    &dir_key(&rig.anchor_dir()),
                    "{path}"
                ),
                other => panic!("{path}: {other:?}"),
            }
        }
    }

    /// AN09: an anchor-keyed Session grant never covers a folder outside the anchor.
    #[tokio::test]
    async fn an09_an_anchor_grant_does_not_reach_outside() {
        let rig = AnchorRig::new(true);
        let session = rig.answered("src/a.rs", GrantScope::Session, 9).await;
        let outside = rig.top.join("other/c.txt");
        let got = rig
            .read(outside.to_str().unwrap(), vec![session.clone()])
            .await;
        assert!(matches!(got, Verdict::Ask { .. }), "{got:?}");
        let dir = dir_components(&CanonicalDir::new(rig.top.join("other")).unwrap()).unwrap();
        let sandbox = rig.access.sandbox();
        assert!(find_cover(&sandbox, [&session], &dir, SubjectAction::Read, true).is_none());
    }

    /// AN10: a Once seed at the anchor covers only the anchor itself, with the flag on.
    #[tokio::test]
    async fn an10_a_once_seed_at_the_anchor_covers_only_the_anchor() {
        let rig = AnchorRig::new(true);
        let key = dir_key(&rig.anchor_dir());
        let seed = Grant::seed(
            key,
            SubjectAction::Read,
            GrantScope::Once,
            "x",
            crate::policy::SubjectKind::Path,
        );
        let held = seed.into_held(GrantId::new(5), 1);
        let below = rig.read("src/a.rs", vec![held.clone()]).await;
        assert!(matches!(below, Verdict::Ask { .. }), "{below:?}");
        // the cover search: the anchor's own folder only
        let sandbox = rig.access.sandbox();
        let comps = |dir: &Path| dir_components(&CanonicalDir::new(dir).unwrap()).unwrap();
        let find = |dir: &Path| {
            find_cover(&sandbox, [&held], &comps(dir), SubjectAction::Read, true).is_some()
        };
        assert!(find(&rig.anchor));
        assert!(!find(&rig.anchor.join("src")));
    }

    /// AN11: the tool-side Once rule needs an admitted grant: other grants alone give `CHANGED`.
    #[tokio::test]
    async fn an11_the_once_rule_needs_an_admitting_grant() {
        let rig = AnchorRig::new(true);
        let unrelated = grant(
            &rig.top.join("other"),
            SubjectAction::Read,
            GrantScope::Once,
            11,
        );
        let admission = CallAdmission::new(Decision::Allowed, vec![unrelated]);
        let err = sandbox_for(&rig.access, &admission, "src/a.rs", Access::Read).unwrap_err();
        assert_eq!(err.to_string(), ToolError::failed(CHANGED).to_string());
    }

    /// AN13: a link swap after a Once answer is refused (the label no longer matches), and so is a label cut by the
    /// cap.
    #[cfg(unix)]
    #[tokio::test]
    async fn an13_a_swap_after_a_once_answer_is_refused() {
        let rig = AnchorRig::new(true);
        std::fs::create_dir_all(rig.anchor.join("other")).unwrap();
        std::fs::write(rig.anchor.join("other/a.rs"), "o").unwrap();
        let once = rig.answered("src/a.rs", GrantScope::Once, 13).await;
        let admission = CallAdmission::new(Decision::Allowed, vec![once]);
        assert!(sandbox_for(&rig.access, &admission, "src/a.rs", Access::Read).is_ok());
        std::fs::remove_dir_all(rig.anchor.join("src")).unwrap();
        std::os::unix::fs::symlink(rig.anchor.join("other"), rig.anchor.join("src")).unwrap();
        let err = sandbox_for(&rig.access, &admission, "src/a.rs", Access::Read).unwrap_err();
        assert_eq!(err.to_string(), ToolError::failed(CHANGED).to_string());

        // a multi-byte name cut by the label cap: the grant's label ends in the cut mark and never matches
        let name = "日".repeat(40);
        let deep = rig.anchor.join(&name).join(&name).join(&name);
        std::fs::create_dir_all(&deep).unwrap();
        std::fs::write(deep.join("f.txt"), "x").unwrap();
        let display = canonical(&deep.join("f.txt"));
        let subject = Subject::path(
            display.to_str().unwrap(),
            SubjectAction::Read,
            dir_key(&rig.anchor_dir()),
        );
        assert!(subject.label().ends_with('…'), "{}", subject.label());
        let cut = Grant::recorded(GrantId::new(14), &subject, GrantScope::Once, "read_file", 1);
        let admission = CallAdmission::new(Decision::Allowed, vec![cut]);
        let path = deep.join("f.txt");
        let err = sandbox_for(
            &rig.access,
            &admission,
            path.to_str().unwrap(),
            Access::Read,
        )
        .unwrap_err();
        assert_eq!(err.to_string(), ToolError::failed(CHANGED).to_string());
    }

    /// AN14: a Once seed at the anchor (no tool) admitted for a call below it gives `CHANGED`.
    #[tokio::test]
    async fn an14_a_seed_at_the_anchor_never_runs_a_call_below_it() {
        let rig = AnchorRig::new(true);
        let seed = Grant::seed(
            dir_key(&rig.anchor_dir()),
            SubjectAction::Read,
            GrantScope::Once,
            rig.anchor.join("src/a.rs").to_str().unwrap(),
            crate::policy::SubjectKind::Path,
        )
        .into_held(GrantId::new(15), 1);
        let admission = CallAdmission::new(Decision::Allowed, vec![seed]);
        let err = sandbox_for(&rig.access, &admission, "src/a.rs", Access::Read).unwrap_err();
        assert_eq!(err.to_string(), ToolError::failed(CHANGED).to_string());
    }

    /// AN16 (ID8): a Once answer at the anchor, then `src` becomes a link to the anchor itself. The call's folder is
    /// now the anchor, where `find_cover` would take any Once grant keyed there: the label binding must stop it.
    #[cfg(unix)]
    #[tokio::test]
    async fn an16_a_folder_swapped_for_a_link_to_the_anchor_is_refused() {
        let rig = AnchorRig::new(true);
        std::fs::write(rig.anchor.join("a.rs"), "root").unwrap();
        let once = rig.answered("src/a.rs", GrantScope::Once, 16).await;
        let admission = CallAdmission::new(Decision::Allowed, vec![once]);
        assert!(sandbox_for(&rig.access, &admission, "src/a.rs", Access::Read).is_ok());
        std::fs::remove_dir_all(rig.anchor.join("src")).unwrap();
        std::os::unix::fs::symlink(&rig.anchor, rig.anchor.join("src")).unwrap();
        let err = sandbox_for(&rig.access, &admission, "src/a.rs", Access::Read).unwrap_err();
        assert_eq!(err.to_string(), ToolError::failed(CHANGED).to_string());
    }

    /// AN17 (ID8): a Once answer for `src/a.rs`, then that file becomes a link to a file in the anchor root.
    #[cfg(unix)]
    #[tokio::test]
    async fn an17_a_file_swapped_for_a_link_into_the_anchor_root_is_refused() {
        let rig = AnchorRig::new(true);
        std::fs::write(rig.anchor.join("root.txt"), "root").unwrap();
        let once = rig.answered("src/a.rs", GrantScope::Once, 17).await;
        let admission = CallAdmission::new(Decision::Allowed, vec![once]);
        std::fs::remove_file(rig.anchor.join("src/a.rs")).unwrap();
        std::os::unix::fs::symlink(rig.anchor.join("root.txt"), rig.anchor.join("src/a.rs"))
            .unwrap();
        let err = sandbox_for(&rig.access, &admission, "src/a.rs", Access::Read).unwrap_err();
        assert_eq!(err.to_string(), ToolError::failed(CHANGED).to_string());
    }

    /// AN18: each tool-side condition of a Once answer at the anchor, alone: the grant is keyed at the anchor, is
    /// Once, has a tool and a label equal to the call's path, and one other condition fails each time.
    #[tokio::test]
    async fn an18_each_once_condition_is_needed() {
        let once_at = |rig: &AnchorRig, path: &Path, action: SubjectAction, id: u64| {
            let shown = canonical(path);
            let subject =
                Subject::path(shown.to_str().unwrap(), action, dir_key(&rig.anchor_dir()));
            Grant::recorded(GrantId::new(id), &subject, GrantScope::Once, "read_file", 1)
        };
        let changed = ToolError::failed(CHANGED).to_string();
        let run = |rig: &AnchorRig, grant: Grant, path: &str, need: Access| {
            let admission = CallAdmission::new(Decision::Allowed, vec![grant]);
            sandbox_for(&rig.access, &admission, path, need)
        };

        // control: every condition holds, so the call runs
        let rig = AnchorRig::new(true);
        let a = rig.anchor.join("src/a.rs");
        let grant = once_at(&rig, &a, SubjectAction::Read, 20);
        assert!(run(&rig, grant, "src/a.rs", Access::Read).is_ok());

        // 4: the call's folder is not below the anchor
        let outside = rig.top.join("other/c.txt");
        let grant = once_at(&rig, &outside, SubjectAction::Read, 21);
        let err = run(&rig, grant, outside.to_str().unwrap(), Access::Read).unwrap_err();
        assert_eq!(err.to_string(), changed, "folder not below the anchor");

        // 5: the call's folder cannot carry a wide grant
        std::fs::create_dir_all(rig.anchor.join(".git/hooks")).unwrap();
        std::fs::write(rig.anchor.join(".git/hooks/h"), "x").unwrap();
        let hook = rig.anchor.join(".git/hooks/h");
        let grant = once_at(&rig, &hook, SubjectAction::Read, 22);
        let err = run(&rig, grant, ".git/hooks/h", Access::Read).unwrap_err();
        assert_eq!(err.to_string(), changed, "folder cannot carry a wide grant");

        // action: a Read answer does not run a write
        let grant = once_at(&rig, &a, SubjectAction::Read, 23);
        let err = run(&rig, grant, "src/a.rs", Access::ReadWrite).unwrap_err();
        assert_eq!(err.to_string(), changed, "read answer for a write");

        // the cut mark: a name that ends in it equals its own label, and still never binds
        let odd = rig.anchor.join("src/x\u{2026}");
        std::fs::write(&odd, "x").unwrap();
        let grant = once_at(&rig, &odd, SubjectAction::Read, 24);
        assert_eq!(grant.label(), canonical(&odd).to_str().unwrap());
        assert!(grant.label().ends_with('\u{2026}'));
        let err = run(&rig, grant, "src/x\u{2026}", Access::Read).unwrap_err();
        assert_eq!(err.to_string(), changed, "label ends in the cut mark");

        // 6: the anchor itself cannot carry a wide grant (it is the home folder here)
        let rig = AnchorRig::build(true, |builder, top| builder.home(top.join("proj")));
        let grant = once_at(&rig, &rig.anchor.join("src/a.rs"), SubjectAction::Read, 25);
        let err = run(&rig, grant, "src/a.rs", Access::Read).unwrap_err();
        assert_eq!(err.to_string(), changed, "anchor cannot carry a wide grant");
    }

    /// AN19: a standing of `Allowed` (a write in a read-write entry, asked only with `with_ask_writes`) never
    /// names the anchor: the ask keeps its own folder.
    #[tokio::test]
    async fn an19_an_allowed_standing_never_names_the_anchor() {
        let rig = AnchorRig::build(true, |builder, top| {
            builder.entry(AllowedEntry::new(
                CanonicalDir::new(top.join("proj/src")).unwrap(),
                Access::ReadWrite,
            ))
        });
        // a read in the entry: allowed, nothing asked
        let got = rig.read("src/a.rs", Vec::new()).await;
        assert!(!matches!(got, Verdict::Ask { .. }), "{got:?}");
        // a write in the entry, asked: its own folder's key
        let access = rig.access.clone().with_ask_writes(true);
        let got = verdict(
            &access,
            "write_file",
            json!({"path": "src/new.rs", "content": "x"}),
            Vec::new(),
        )
        .await;
        let (_, detail) = ask(&got);
        let src = CanonicalDir::new(rig.anchor.join("src")).unwrap();
        assert_eq!(detail.subjects()[0].key(), &dir_key(&src));
        assert_ne!(detail.subjects()[0].key(), &dir_key(&rig.anchor_dir()));
    }

    /// AN15: a read-only entry below the anchor keeps today's ask for a write; one on the anchor, or above it,
    /// names the anchor.
    #[tokio::test]
    async fn an15_a_read_only_entry_decides_whether_a_write_names_the_anchor() {
        let write = |rig: &AnchorRig, path: &str| {
            let args = json!({"path": path, "content": "x"});
            let access = rig.access.clone();
            async move { verdict(&access, "write_file", args, Vec::new()).await }
        };
        let anchor_key = |rig: &AnchorRig| dir_key(&rig.anchor_dir());
        // below the anchor
        let rig = AnchorRig::build(true, |builder, top| {
            std::fs::create_dir_all(top.join("proj/docs")).unwrap();
            builder.entry(AllowedEntry::new(
                CanonicalDir::new(top.join("proj/docs")).unwrap(),
                Access::Read,
            ))
        });
        let got = write(&rig, "docs/x.md").await;
        let (_, detail) = ask(&got);
        let docs = CanonicalDir::new(rig.anchor.join("docs")).unwrap();
        assert_eq!(detail.subjects()[0].key(), &dir_key(&docs));
        // on the anchor
        let rig = AnchorRig::build(true, |builder, top| {
            builder.entry(AllowedEntry::new(
                CanonicalDir::new(top.join("proj")).unwrap(),
                Access::Read,
            ))
        });
        let got = write(&rig, "src/new.rs").await;
        assert_eq!(ask(&got).1.subjects()[0].key(), &anchor_key(&rig));
        // above the anchor
        let rig = AnchorRig::build(true, |builder, top| {
            builder.entry(AllowedEntry::new(
                CanonicalDir::new(top).unwrap(),
                Access::Read,
            ))
        });
        let got = write(&rig, "src/new.rs").await;
        assert_eq!(ask(&got).1.subjects()[0].key(), &anchor_key(&rig));
    }
}
