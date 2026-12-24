//! The rows of A2 (TRD §8.3): the hub, the approver, the sink and the checks of the command line.

use std::fs::{self, File};
#[cfg(unix)]
use std::os::unix::fs::symlink;
use std::time::Duration;

use futures_util::FutureExt;
use llm_discovery_agent::fs_sandbox::Access;
use llm_discovery_agent::fs_tools::{AllowListPolicy, WideRefusal, dir_key};
use llm_discovery_agent::testing::turn_context;
use llm_discovery_agent::{
    ApprovalId, ApprovalRequest, Approver, GrantKey, SubjectAction, SubjectKind, ToolCall,
    ToolPolicy, ToolSpec, TurnId, Verdict,
};
use serde_json::{Value, json};
use tempfile::TempDir;

use super::*;
use crate::test_support::{eligible_tmp, plain_canonical};

/// Sets a unix permission mode. Other platforms have no such modes, so nothing is set there.
fn chmod(path: impl AsRef<Path>, mode: u32) {
    #[cfg(unix)]
    fs::set_permissions(
        path,
        <fs::Permissions as std::os::unix::fs::PermissionsExt>::from_mode(mode),
    )
    .unwrap();
    #[cfg(not(unix))]
    let _ = (path, mode);
}

/// A work area under a folder where a wide grant is possible: the working folder, a home, the config and
/// cache folders (not made), and a few folders to allow.
struct Rig {
    _tmp: TempDir,
    root: PathBuf,
}

impl Rig {
    fn new() -> Self {
        let tmp = eligible_tmp();
        let root = plain_canonical(tmp.path());
        for dir in ["proj/src", "home", "work/sub", "docs", "other"] {
            fs::create_dir_all(root.join(dir)).unwrap();
        }
        fs::write(root.join("proj/src/a.rs"), "a").unwrap();
        fs::write(root.join("proj/f.txt"), "f").unwrap();
        Self { _tmp: tmp, root }
    }

    fn p(&self, rel: &str) -> PathBuf {
        self.root.join(rel)
    }

    fn cfg(&self) -> PathBuf {
        self.p("cfg")
    }

    fn input(&self) -> HubInput {
        HubInput {
            cwd: self.p("proj"),
            cli: CliDirs::default(),
            home: Some(self.p("home")),
            config_dir: Some(self.cfg()),
            cache_dir: Some(self.p("cache")),
        }
    }

    fn input_with(&self, rw: &[&str], ro: &[&str]) -> HubInput {
        let mut input = self.input();
        let rw: Vec<PathBuf> = rw.iter().map(|d| self.p(d)).collect();
        let ro: Vec<PathBuf> = ro.iter().map(|d| self.p(d)).collect();
        input.cli = validate_with(&input, &rw, &ro).unwrap();
        input
    }

    fn hub(&self) -> Arc<ToolsHub> {
        ToolsHub::build(self.input()).expect("a hub")
    }

    /// A config folder the way the app makes it, with `entries` as the saved rows.
    fn saved(&self, entries: &Value) {
        fs::create_dir_all(self.cfg()).unwrap();
        chmod(self.cfg(), 0o700);
        let file = self.cfg().join(crate::config::FILE);
        let doc = json!({"version": 1, "entries": entries});
        fs::write(&file, serde_json::to_vec(&doc).unwrap()).unwrap();
        chmod(&file, 0o600);
    }

    fn file(&self) -> Option<Value> {
        let bytes = fs::read(self.cfg().join(crate::config::FILE)).ok()?;
        serde_json::from_slice(&bytes).ok()
    }

    fn file_paths(&self) -> Vec<(String, String)> {
        let Some(doc) = self.file() else {
            return Vec::new();
        };
        doc["entries"]
            .as_array()
            .map(|rows| {
                rows.iter()
                    .map(|r| {
                        (
                            r["path"].as_str().unwrap_or("").to_owned(),
                            r["mode"].as_str().unwrap_or("").to_owned(),
                        )
                    })
                    .collect()
            })
            .unwrap_or_default()
    }
}

fn assert_eligible(hub: &ToolsHub, dir: &Path) {
    assert!(
        wide_grant_eligible(&hub.access().sandbox(), dir),
        "the rig's folder must be eligible"
    );
}

/// An Always grant for `dir`, as the library would hand the sink.
fn always(dir: &Path, action: SubjectAction) -> Grant {
    scoped(dir, action, GrantScope::Always)
}

fn scoped(dir: &Path, action: SubjectAction, scope: GrantScope) -> Grant {
    let dir = CanonicalDir::new(dir).unwrap();
    Grant::seed(
        dir_key(&dir),
        action,
        scope,
        dir.display(),
        SubjectKind::Path,
    )
}

fn entries_of(hub: &ToolsHub) -> Vec<(PathBuf, Access)> {
    hub.access()
        .sandbox()
        .entries()
        .iter()
        .map(|e| (PathBuf::from(e.dir().display()), e.access()))
        .collect()
}

fn spec_of(name: &str) -> ToolSpec {
    ToolSpec::new(name, "test", json!({"type": "object"}))
}

/// The policy's verdict for a `read_file` of `path`.
async fn read_verdict(hub: &ToolsHub, path: &Path) -> Verdict {
    let policy = AllowListPolicy::new(hub.access().clone());
    let call = ToolCall::new("c1", "read_file", json!({"path": path.to_str().unwrap()}));
    let cx = turn_context(());
    ToolPolicy::<()>::check(&policy, &call, &spec_of("read_file"), &cx).await
}

fn request() -> ApprovalRequest {
    ApprovalRequest::new(
        TurnId::generate(),
        ToolCall::new("c1", "read_file", json!({"path": "x"})),
        spec_of("read_file"),
        "test",
    )
}

mod rows {
    use super::*;

    // ---- hub rows ----

    /// T01: the flags give read-write and read-only entries in an eligible folder; the launch folder is never one.
    #[test]
    fn t01_flags_become_entries_and_the_launch_folder_is_not_one() {
        let rig = Rig::new();
        let input = rig.input_with(&["work"], &["docs"]);
        assert_eq!(
            input.cli.rows,
            vec![
                (rig.p("work"), GrantAction::Write),
                (rig.p("docs"), GrantAction::Read)
            ]
        );
        let hub = ToolsHub::build(input).unwrap();
        assert_eligible(&hub, &rig.p("work"));
        let entries = entries_of(&hub);
        assert!(
            entries.contains(&(rig.p("work"), Access::ReadWrite)),
            "{entries:?}"
        );
        assert!(
            entries.contains(&(rig.p("docs"), Access::Read)),
            "{entries:?}"
        );
        assert!(!entries.iter().any(|(p, _)| *p == rig.p("proj")));
        assert_eq!(hub.anchor().display(), rig.p("proj").to_str().unwrap());

        // the same folder twice: the widest, and one note
        let both = rig.input_with(&["work"], &["work"]);
        assert_eq!(both.cli.rows, vec![(rig.p("work"), GrantAction::Write)]);
        assert_eq!(both.cli.merged.len(), 1);
        assert!(both.cli.merged[0].contains(rig.p("work").to_str().unwrap()));
        let hub = ToolsHub::build(both).unwrap();
        assert!(
            hub.take_notes()
                .iter()
                .any(|n| n.contains("read-only and as read+write"))
        );
    }

    /// T02: an empty list is valid; a read in the working folder asks; a folder that cannot carry a wide grant
    /// offers `Once` only; started in home, a folder inside it names its own folder with every scope.
    #[tokio::test]
    async fn t02_an_empty_list_asks_and_never_always_folders_offer_once_only() {
        let rig = Rig::new();
        let hub = rig.hub();
        assert!(entries_of(&hub).is_empty());
        let got = read_verdict(&hub, &rig.p("proj/f.txt")).await;
        let Verdict::Ask {
            detail: Some(detail),
            ..
        } = &got
        else {
            panic!("expected an ask, got {got:?}");
        };
        assert!(detail.scopes().contains(&GrantScope::Always));

        // a file directly in home: its own folder is never-always
        fs::write(rig.p("home/h.txt"), "h").unwrap();
        let got = read_verdict(&hub, &rig.p("home/h.txt")).await;
        let Verdict::Ask {
            detail: Some(detail),
            ..
        } = &got
        else {
            panic!("expected an ask, got {got:?}");
        };
        assert_eq!(detail.scopes(), [GrantScope::Once]);

        // started in home: a file in an eligible folder inside it
        fs::create_dir_all(rig.p("home/proj/x")).unwrap();
        fs::write(rig.p("home/proj/x.txt"), "x").unwrap();
        let mut input = rig.input();
        input.cwd = rig.p("home");
        let hub = ToolsHub::build(input).unwrap();
        let got = read_verdict(&hub, &rig.p("home/proj/x.txt")).await;
        let Verdict::Ask {
            detail: Some(detail),
            ..
        } = &got
        else {
            panic!("expected an ask, got {got:?}");
        };
        let own = CanonicalDir::new(rig.p("home/proj")).unwrap();
        assert_eq!(detail.subjects()[0].key(), &dir_key(&own));
        assert_eq!(detail.scopes().len(), 4);
    }

    /// T03: the texts of the checks, per refusal, a missing folder and a file; an unreadable working folder with
    /// no flags turns tools off; with a flag the flag's folder is the anchor.
    #[test]
    fn t03_the_checks_and_the_anchor_fallbacks() {
        let rig = Rig::new();
        fs::create_dir_all(rig.cfg()).unwrap();
        chmod(rig.cfg(), 0o700);
        let input = rig.input();
        let check = |arg: &Path| validate_with(&input, &[arg.to_path_buf()], &[]).unwrap_err();

        let home = rig.p("home");
        let text = check(&home);
        assert!(text.starts_with("--allow-dir:"), "{text}");
        assert!(text.contains("home folder"), "{text}");

        let missing = rig.p("nope");
        assert_eq!(
            check(&missing),
            copy::cli_missing_for("--allow-dir", missing.to_str().unwrap())
        );
        let file = rig.p("proj/f.txt");
        assert_eq!(
            check(&file),
            copy::cli_not_a_folder_for("--allow-dir", file.to_str().unwrap())
        );
        let root = Path::new("/");
        assert!(check(root).contains("cannot be allowed as a whole"));

        // PS-L4: the config folder and the cache folder are refused, even before the cache folder exists
        let cfg = rig.cfg();
        assert!(check(&cfg).contains("cannot be allowed as a whole"));
        fs::create_dir_all(rig.p("cache")).unwrap();
        assert!(check(&rig.p("cache")).contains("cannot be allowed as a whole"));

        // the refusal texts are the library's words
        let sandbox = validation_sandbox(
            CanonicalDir::new(rig.p("proj")).unwrap(),
            input.home.clone(),
            input.config_dir.clone(),
            input.cache_dir.clone(),
        )
        .unwrap();
        let why = wide_grant_refusal(&sandbox, &home).unwrap();
        assert!(matches!(why, WideRefusal::Home));
        assert_eq!(
            check(&home),
            copy::cli_refused_for("--allow-dir", home.to_str().unwrap(), &why)
        );
        // G3 (UX M1): a read-only flag is named by its own name, in every error
        let named = |arg: &Path| validate_with(&input, &[], &[arg.to_path_buf()]).unwrap_err();
        assert_eq!(
            named(&missing),
            copy::cli_missing_for("--allow-dir-read-only", missing.to_str().unwrap())
        );
        assert_eq!(
            named(&file),
            copy::cli_not_a_folder_for("--allow-dir-read-only", file.to_str().unwrap())
        );
        let refused = named(&home);
        assert!(refused.starts_with("--allow-dir-read-only:"), "{refused}");
        assert!(
            refused.contains("start without --allow-dir-read-only"),
            "{refused}"
        );

        // an unreadable working folder
        let mut gone = rig.input();
        gone.cwd = rig.p("gone");
        assert!(ToolsHub::build(gone.clone()).is_none());
        gone.cli = validate_with(&gone, &[rig.p("work")], &[]).unwrap();
        let hub = ToolsHub::build(gone).unwrap();
        assert_eq!(hub.anchor().display(), rig.p("work").to_str().unwrap());
    }

    /// T04: the config and cache folders are protected, including before the config folder exists.
    #[test]
    fn t04_config_and_cache_are_protected_before_they_exist() {
        let rig = Rig::new();
        assert!(!rig.cfg().exists());
        let hub = rig.hub();
        let sandbox = hub.access().sandbox();
        for dir in [rig.cfg(), rig.p("cache")] {
            for name in [crate::config::FILE, "hints.json"] {
                let target = dir.join(name);
                assert!(
                    sandbox
                        .check(target.to_str().unwrap(), Access::Read)
                        .is_err(),
                    "{}",
                    target.display()
                );
            }
        }
    }

    // ---- approver and book ----

    fn answer_of(scope: Scope) -> AskAnswer {
        AskAnswer::Scope(scope)
    }

    /// T05: `decide` parks in its body, before the future is polled; answering `Once` approves.
    #[tokio::test]
    async fn t05_decide_parks_before_it_is_polled() {
        let book = AskBook::new();
        let approver = TuiApprover::new(Arc::clone(&book));
        let cx = turn_context(());
        let req = request();
        let id = req.approval_id.as_str().to_owned();
        let fut = approver.decide(req, &cx);
        assert_eq!(book.len(), 1, "the slot exists before the first poll");
        book.answer(&id, answer_of(Scope::Once));
        assert_eq!(fut.await, ApprovalDecision::approve());
        assert!(book.is_empty());
    }

    /// T06: every scope maps to its decision; a Session grant writes nothing.
    #[tokio::test]
    async fn t06_scopes_map_to_decisions_and_session_writes_nothing() {
        assert_eq!(
            decision_of(answer_of(Scope::Once)),
            ApprovalDecision::approve()
        );
        for (scope, theirs) in [
            (Scope::Turn, GrantScope::Turn),
            (Scope::Session, GrantScope::Session),
            (Scope::Always, GrantScope::Always),
        ] {
            assert_eq!(
                decision_of(answer_of(scope)),
                ApprovalDecision::approve_for(theirs)
            );
        }
        assert_eq!(
            decision_of(AskAnswer::Deny),
            ApprovalDecision::deny(copy::DENY_DECLINED)
        );
        assert_eq!(
            decision_of(AskAnswer::DenyAndStop),
            ApprovalDecision::deny(copy::DENY_DECLINED)
        );
        let rig = Rig::new();
        let sink = TuiSink::new(rig.hub());
        let grant = scoped(&rig.p("work"), SubjectAction::Write, GrantScope::Session);
        sink.save_grant(grant).await.unwrap();
        assert!(!rig.cfg().exists(), "nothing was written");
    }

    /// T07: a closed book denies at once with the closed text.
    #[tokio::test]
    async fn t07_a_closed_book_denies_at_once() {
        let book = AskBook::new();
        book.close();
        let approver = TuiApprover::new(Arc::clone(&book));
        let cx = turn_context(());
        let decision = approver.decide(request(), &cx).now_or_never();
        assert_eq!(decision, Some(ApprovalDecision::deny(copy::DENY_CLOSED)));
        assert!(book.is_empty());
        // closing a book with a parked ask denies it
        let open = AskBook::new();
        let approver = TuiApprover::new(Arc::clone(&open));
        let fut = approver.decide(request(), &cx);
        open.close();
        assert_eq!(fut.await, ApprovalDecision::deny(copy::DENY_CLOSED));
    }

    /// ID26: the end of an old run, arriving after `/new` reopened the book, leaves the new run's ask parked.
    #[tokio::test]
    async fn id26_a_late_run_end_does_not_clear_the_next_runs_ask() {
        let book = AskBook::new();
        let old = book.reopen();
        let new = book.reopen();
        let approver = TuiApprover::new(Arc::clone(&book));
        let req = request();
        let id = req.approval_id.as_str().to_owned();
        let task = tokio::spawn(async move {
            let cx = turn_context(());
            approver.decide(req, &cx).await
        });
        tokio::task::yield_now().await;
        assert_eq!(book.len(), 1, "the new run's ask is parked");
        book.clear(old);
        assert_eq!(book.len(), 1, "the old run's end left it alone");
        book.answer(&id, answer_of(Scope::Once));
        assert_eq!(task.await.unwrap(), ApprovalDecision::approve());
        book.clear(new);
        assert!(book.is_empty());
    }

    /// T08: the approver has no timeout: a day of paused time with an ask open leaves it parked, and the
    /// answer still works.
    #[tokio::test(start_paused = true)]
    async fn t08_an_open_ask_never_times_out() {
        let book = AskBook::new();
        let approver = TuiApprover::new(Arc::clone(&book));
        let req = request();
        let id = req.approval_id.as_str().to_owned();
        let task = tokio::spawn(async move {
            let cx = turn_context(());
            approver.decide(req, &cx).await
        });
        tokio::time::sleep(Duration::from_secs(24 * 60 * 60)).await;
        assert!(!task.is_finished(), "still parked after 24 h");
        assert_eq!(book.len(), 1);
        book.answer(&id, answer_of(Scope::Once));
        assert_eq!(task.await.unwrap(), ApprovalDecision::approve());
    }

    /// T19: an answer that came first is kept (at most 4) and `decide` returns at once; a closed book ignores one.
    #[tokio::test]
    async fn t19_early_answers_are_kept_four_at_a_time() {
        let book = AskBook::new();
        let approver = TuiApprover::new(Arc::clone(&book));
        let cx = turn_context(());
        let req = request();
        book.answer(req.approval_id.as_str(), answer_of(Scope::Session));
        let decision = approver.decide(req, &cx).now_or_never();
        assert_eq!(
            decision,
            Some(ApprovalDecision::approve_for(GrantScope::Session))
        );

        let ids: Vec<String> = (0..5).map(|_| ApprovalId::generate().to_string()).collect();
        for id in &ids {
            book.answer(id, AskAnswer::Deny);
        }
        assert_eq!(book.len(), 4, "only 4 are kept");
        // the oldest went first: its ask parks instead of returning
        let early_id = ids[0].clone();
        assert!(book.park(&early_id).is_waiting());
        book.close();
        book.answer("ap_late", AskAnswer::Deny);
        assert!(book.is_empty());
    }

    /// The approver's future, dropped, removes its slot.
    #[tokio::test]
    async fn a_dropped_decide_removes_its_slot() {
        let book = AskBook::new();
        let approver = TuiApprover::new(Arc::clone(&book));
        let cx = turn_context(());
        let fut = approver.decide(request(), &cx);
        assert_eq!(book.len(), 1);
        drop(fut);
        assert!(book.is_empty());
    }

    // ---- sink ----

    /// T09: Always makes a live entry and a file row; a second hub from the same file reads with no ask.
    #[tokio::test]
    async fn t09_always_gives_an_entry_and_a_row() {
        let rig = Rig::new();
        let hub = rig.hub();
        assert_eligible(&hub, &rig.p("work"));
        let sink = TuiSink::new(Arc::clone(&hub));
        sink.save_grant(always(&rig.p("work"), SubjectAction::Write))
            .await
            .unwrap();
        assert!(entries_of(&hub).contains(&(rig.p("work"), Access::ReadWrite)));
        assert_eq!(
            rig.file_paths(),
            vec![(
                rig.p("work").to_str().unwrap().to_owned(),
                "read_write".to_owned()
            )]
        );
        fs::write(rig.p("work/n.txt"), "n").unwrap();
        // the next process: the saved row is live and a read in it asks nothing
        let next = rig.hub();
        let got = read_verdict(&next, &rig.p("work/n.txt")).await;
        assert!(matches!(got, Verdict::Allow), "{got:?}");
    }

    /// T10: with a store that cannot be written, an Always grant is refused and no entry appears.
    #[tokio::test]
    async fn t10_a_read_only_store_saves_nothing_and_adds_no_entry() {
        let rig = Rig::new();
        fs::create_dir_all(rig.cfg()).unwrap();
        chmod(rig.cfg(), 0o700);
        let file = rig.cfg().join(crate::config::FILE);
        fs::write(&file, br#"{"version":9,"entries":[]}"#).unwrap();
        chmod(&file, 0o600);
        let before = fs::read(&file).unwrap();
        let hub = rig.hub();
        let sink = TuiSink::new(Arc::clone(&hub));
        let err = sink
            .save_grant(always(&rig.p("work"), SubjectAction::Write))
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains(StoreError::ReadOnly.reason()),
            "{err}"
        );
        assert!(entries_of(&hub).is_empty());
        assert_eq!(fs::read(&file).unwrap(), before);
    }

    /// T11: an Always grant that is not a folder grant is refused.
    #[tokio::test]
    async fn t11_an_always_grant_of_another_kind_is_refused() {
        let rig = Rig::new();
        let sink = TuiSink::new(rig.hub());
        let identity = GrantKey::new("other", "thing", "x").unwrap();
        let grant = Grant::seed(
            identity,
            SubjectAction::Read,
            GrantScope::Always,
            "x",
            SubjectKind::Path,
        );
        let err = sink.save_grant(grant).await.unwrap_err();
        assert!(err.to_string().contains(SAVE_NOT_A_FOLDER), "{err}");
        assert!(!rig.cfg().exists());
    }

    /// T12: a revoke changes neither the file nor the live entries.
    #[tokio::test]
    async fn t12_a_revoke_changes_nothing() {
        let rig = Rig::new();
        let hub = rig.hub();
        let sink = TuiSink::new(Arc::clone(&hub));
        let grant = always(&rig.p("work"), SubjectAction::Write);
        sink.save_grant(grant.clone()).await.unwrap();
        let file = fs::read(rig.cfg().join(crate::config::FILE)).unwrap();
        let live = entries_of(&hub);
        sink.revoke_grant(&grant).await.unwrap();
        assert_eq!(fs::read(rig.cfg().join(crate::config::FILE)).unwrap(), file);
        assert_eq!(entries_of(&hub), live);
    }

    /// Holds the store's lock file from the test, so a save's blocking step waits for it.
    fn hold_store_lock(rig: &Rig) -> File {
        fs::create_dir_all(rig.cfg()).unwrap();
        chmod(rig.cfg(), 0o700);
        let file = File::options()
            .create(true)
            .truncate(false)
            .write(true)
            .open(rig.cfg().join(crate::config::LOCK_FILE))
            .unwrap();
        chmod(rig.cfg().join(crate::config::LOCK_FILE), 0o600);
        file.lock().unwrap();
        file
    }

    /// T17: the save future is dropped while its blocking step waits: no live entry, the file is not written.
    #[tokio::test]
    async fn t17_a_dropped_save_leaves_no_entry_and_no_row() {
        let rig = Rig::new();
        let hub = rig.hub();
        assert_eligible(&hub, &rig.p("work"));
        let sink = TuiSink::new(Arc::clone(&hub));
        let held = hold_store_lock(&rig);
        let grant = always(&rig.p("work"), SubjectAction::Write);
        // the blocking step is stuck on the lock when the timeout drops the save (the turn's cancel)
        let timed = tokio::time::timeout(Duration::from_millis(150), sink.save_grant(grant)).await;
        assert!(timed.is_err(), "the save was waiting");
        drop(held);
        // the blocking step gets the lock now and must skip the write
        for _ in 0..40 {
            tokio::time::sleep(Duration::from_millis(25)).await;
            if hub.state.try_lock().is_ok() {
                break;
            }
        }
        assert!(entries_of(&hub).is_empty());
        assert!(rig.file_paths().is_empty(), "{:?}", rig.file());
        let leftovers: Vec<_> = fs::read_dir(rig.cfg())
            .unwrap()
            .filter_map(Result::ok)
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.starts_with(".allowed-dirs."))
            .collect();
        assert!(leftovers.is_empty(), "{leftovers:?}");
    }

    /// T18: the sink's time budget runs out while the blocking step waits for the op lock: the same drop, the same
    /// result. The clock is paused: the 5 s budget runs out at once, while the blocking step is stuck on a real lock.
    #[tokio::test(start_paused = true)]
    #[allow(clippy::await_holding_lock)] // the test holds the op lock on purpose, to stall the save
    async fn t18_a_budget_that_runs_out_leaves_no_entry_and_no_row() {
        let rig = Rig::new();
        let hub = rig.hub();
        assert_eligible(&hub, &rig.p("work"));
        let sink = TuiSink::new(Arc::clone(&hub));
        let op_lock = locked(&hub.state);
        let grant = always(&rig.p("work"), SubjectAction::Write);
        let budget = Duration::from_secs(5);
        // a paused clock does not advance by itself while a blocking task is out, so the test advances it
        let task =
            tokio::spawn(async move { tokio::time::timeout(budget, sink.save_grant(grant)).await });
        for _ in 0..5 {
            tokio::task::yield_now().await;
            std::thread::sleep(Duration::from_millis(20));
        }
        tokio::time::advance(budget + Duration::from_secs(1)).await;
        let timed = task.await.unwrap();
        assert!(timed.is_err(), "the save was waiting for the op lock");
        drop(op_lock);
        // the blocking step takes the lock now and must skip the write; wait for it in real time
        for _ in 0..100 {
            if rig.cfg().join(crate::config::LOCK_FILE).exists() {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        std::thread::sleep(Duration::from_millis(100));
        assert!(entries_of(&hub).is_empty());
        assert!(rig.file_paths().is_empty(), "{:?}", rig.file());
    }

    /// T20: a save in flight for X while X is removed in `/dirs`: the tail refuses, X is not live, the file has no X.
    #[tokio::test]
    async fn t20_a_removal_between_the_write_and_the_tail_refuses_the_save() {
        let rig = Rig::new();
        let hub = rig.hub();
        let sink = TuiSink::new(Arc::clone(&hub));
        let me = Arc::clone(&hub);
        let x = rig.p("work");
        let edit = DirEdit {
            path: x.clone(),
            change: DirChange::Remove,
        };
        *locked(&hub.after_store) =
            Some(Arc::new(move || me.fence_now(std::slice::from_ref(&edit))));
        let err = sink
            .save_grant(always(&x, SubjectAction::Write))
            .await
            .unwrap_err();
        assert!(err.to_string().contains(SAVE_EDITED), "{err}");
        finish_compensations(&hub).await;
        assert!(entries_of(&hub).is_empty());
        assert!(rig.file_paths().is_empty(), "{:?}", rig.file());
    }

    async fn finish_compensations(hub: &ToolsHub) {
        let handles: Vec<_> = locked(&hub.compensations).drain(..).collect();
        for handle in handles {
            handle.await.unwrap();
        }
    }

    /// ID27: a save that reads the epoch while the fence is between its tombstones and the epoch store is
    /// older than the tombstones, so it is refused.
    #[test]
    fn id27_a_save_that_starts_inside_the_fence_is_refused() {
        let rig = Rig::new();
        let hub = rig.hub();
        let x = rig.p("work");
        let seen = std::rc::Rc::new(std::cell::Cell::new(None));
        let probe = std::rc::Rc::clone(&seen);
        let reader = Arc::clone(&hub);
        BEFORE_EPOCH_STORE.with(|h| {
            *h.borrow_mut() = Some(Box::new(move || probe.set(Some(reader.epoch()))));
        });
        hub.fence_now(&[DirEdit {
            path: x.clone(),
            change: DirChange::Remove,
        }]);
        let start = seen.get().expect("the hook ran inside the fence");
        let flag = AtomicBool::new(false);
        assert!(
            matches!(
                hub.save_blocking(&x, Access::Read, start, &flag).err(),
                Some(SaveError::Edited)
            ),
            "the save that started inside the fence is refused"
        );
    }

    /// T20b-i: a fence that lands before the save's blocking step refuses the folder, its parent and its child;
    /// an unrelated sibling goes through; a downgrade refuses `read_write` only; a save that starts later goes through.
    #[test]
    fn t20b_i_related_tombstones_refuse_a_save_that_started_earlier() {
        let rig = Rig::new();
        let hub = rig.hub();
        let x = rig.p("work");
        let sub = rig.p("work/sub");
        let parent = rig.root.clone();
        let sibling = rig.p("docs");
        let flag = AtomicBool::new(false);
        let start = hub.epoch();
        hub.fence_now(&[DirEdit {
            path: x.clone(),
            change: DirChange::Remove,
        }]);
        for (folder, why) in [(&x, "the folder"), (&sub, "below"), (&parent, "above")] {
            let err = hub
                .save_blocking(folder, Access::Read, start, &flag)
                .err()
                .unwrap_or_else(|| panic!("{why} must be refused"));
            assert!(
                matches!(err, SaveError::Edited | SaveError::NotEligible),
                "{why}: {err:?}"
            );
        }
        assert!(matches!(
            hub.save_blocking(&sub, Access::Read, start, &flag).err(),
            Some(SaveError::Edited)
        ));
        assert!(matches!(
            hub.save_blocking(&x, Access::ReadWrite, start, &flag).err(),
            Some(SaveError::Edited)
        ));
        assert!(rig.file_paths().is_empty());
        // an unrelated sibling goes through
        assert!(
            hub.save_blocking(&sibling, Access::Read, start, &flag)
                .is_ok()
        );
        // a save that starts after the removal goes through (a new approval)
        let later = hub.epoch();
        assert!(
            hub.save_blocking(&sub, Access::ReadWrite, later, &flag)
                .is_ok()
        );

        // a downgrade tombstone: a read save goes through, a read_write save does not
        let rig = Rig::new();
        let hub = rig.hub();
        let start = hub.epoch();
        hub.fence_now(&[DirEdit {
            path: rig.p("work"),
            change: DirChange::SetMode(GrantAction::Read),
        }]);
        assert!(matches!(
            hub.save_blocking(&rig.p("work/sub"), Access::ReadWrite, start, &flag)
                .err(),
            Some(SaveError::Edited)
        ));
        assert!(
            hub.save_blocking(&rig.p("work/sub"), Access::Read, start, &flag)
                .is_ok()
        );
    }

    /// T20b-ii: the fence lands between the write and the tail: the tail refuses and the compensating op puts the
    /// row back. A parent row that was new is gone; an existing one has its old mode; a failing compensation
    /// leaves a note.
    #[cfg(unix)] // a read-only config folder makes the compensation fail
    #[tokio::test]
    async fn t20b_ii_the_compensating_op_restores_the_row() {
        // a new row is gone again
        let rig = Rig::new();
        let hub = rig.hub();
        let me = Arc::clone(&hub);
        let edit = DirEdit {
            path: rig.p("work"),
            change: DirChange::Remove,
        };
        *locked(&hub.after_store) =
            Some(Arc::new(move || me.fence_now(std::slice::from_ref(&edit))));
        let sink = TuiSink::new(Arc::clone(&hub));
        let parent = rig.p("work");
        sink.save_grant(always(&parent, SubjectAction::Read))
            .await
            .unwrap_err();
        finish_compensations(&hub).await;
        assert!(rig.file_paths().is_empty(), "{:?}", rig.file());
        assert!(entries_of(&hub).is_empty());

        // an existing row has its old mode back
        let rig = Rig::new();
        rig.saved(&json!([{"path": rig.p("work").to_str().unwrap(), "mode": "read"}]));
        let hub = rig.hub();
        let me = Arc::clone(&hub);
        let edit = DirEdit {
            path: rig.p("work"),
            change: DirChange::SetMode(GrantAction::Read),
        };
        *locked(&hub.after_store) =
            Some(Arc::new(move || me.fence_now(std::slice::from_ref(&edit))));
        let sink = TuiSink::new(Arc::clone(&hub));
        sink.save_grant(always(&rig.p("work"), SubjectAction::Write))
            .await
            .unwrap_err();
        finish_compensations(&hub).await;
        assert_eq!(
            rig.file_paths(),
            vec![(
                rig.p("work").to_str().unwrap().to_owned(),
                "read".to_owned()
            )]
        );

        // a compensation that fails leaves the residual note
        let rig = Rig::new();
        let hub = rig.hub();
        let me = Arc::clone(&hub);
        let cfg = rig.cfg();
        let edit = DirEdit {
            path: rig.p("work"),
            change: DirChange::Remove,
        };
        *locked(&hub.after_store) = Some(Arc::new(move || {
            me.fence_now(std::slice::from_ref(&edit));
            chmod(&cfg, 0o500);
        }));
        let sink = TuiSink::new(Arc::clone(&hub));
        sink.save_grant(always(&rig.p("work"), SubjectAction::Write))
            .await
            .unwrap_err();
        finish_compensations(&hub).await;
        chmod(rig.cfg(), 0o700);
        let notes = hub.take_notes();
        assert!(
            notes
                .iter()
                .any(|n| n.contains(copy::status_tag(DirStatus::ActiveAtNextStart))),
            "{notes:?}"
        );
    }

    /// T27 (ID14; the plan's T23 is A3's first-run row, so the sink rows are T27 and T28): a save on a folder that already has a saved row, undone after `/dirs` took access away, does
    /// not bring back what `/dirs` removed or lowered.
    #[tokio::test]
    async fn t27_compensate_respects_removal_and_downgrade() {
        for (change, previous, expected) in [
            (DirChange::Remove, "read", None),
            (
                DirChange::SetMode(GrantAction::Read),
                "read_write",
                // the save wrote nothing (the row was read+write already), so there is nothing to undo, and
                // `/dirs` writes its own change to the file when it applies (security L2)
                Some("read_write"),
            ),
        ] {
            let rig = Rig::new();
            let work = rig.p("work");
            rig.saved(&json!([{"path": work.to_str().unwrap(), "mode": previous}]));
            let hub = rig.hub();
            let me = Arc::clone(&hub);
            let edit = DirEdit {
                path: work.clone(),
                change,
            };
            *locked(&hub.after_store) =
                Some(Arc::new(move || me.fence_now(std::slice::from_ref(&edit))));
            let sink = TuiSink::new(Arc::clone(&hub));
            sink.save_grant(always(&work, SubjectAction::Write))
                .await
                .unwrap_err();
            finish_compensations(&hub).await;
            let want: Vec<(String, String)> = expected
                .map(|mode| vec![(work.to_str().unwrap().to_owned(), mode.to_owned())])
                .unwrap_or_default();
            assert_eq!(rig.file_paths(), want, "{change:?}");
        }
    }

    /// ID17: a command-line folder approved "Always" has a row in the file although its source stays the command
    /// line; `/dirs` Remove takes the row out too.
    #[tokio::test]
    async fn a3_remove_cli_folder_saved_always_leaves_no_row() {
        let rig = Rig::new();
        let hub = ToolsHub::build(rig.input_with(&["docs"], &[])).expect("a hub");
        let flag = AtomicBool::new(false);
        let start = hub.epoch();
        let saved = hub
            .save_blocking(&rig.p("docs"), Access::ReadWrite, start, &flag)
            .unwrap_or_else(|why| panic!("saved: {why:?}"));
        hub.save_tail(saved, start, &flag)
            .unwrap_or_else(|why| panic!("tail: {why:?}"));
        assert_eq!(rig.file_paths().len(), 1);
        let result = hub.apply_blocking(&[DirEdit {
            path: rig.p("docs"),
            change: DirChange::Remove,
        }]);
        assert_eq!(result.store, Ok(()));
        assert!(rig.file_paths().is_empty(), "{:?}", rig.file_paths());
    }

    /// TRD l.401: with a store that cannot be written the live hub still has the change, and the apply reports the
    /// store as read only. The file is left as it was.
    #[tokio::test]
    async fn a3_a_read_only_store_still_changes_the_live_hub() {
        let rig = Rig::new();
        fs::create_dir_all(rig.cfg()).unwrap();
        chmod(rig.cfg(), 0o700);
        let file = rig.cfg().join(crate::config::FILE);
        fs::write(&file, br#"{"version":9,"entries":[]}"#).unwrap();
        chmod(&file, 0o600);
        let before = fs::read(&file).unwrap();
        for dir in ["docs", "more"] {
            fs::create_dir_all(rig.p(dir)).unwrap();
        }
        let hub = ToolsHub::build(rig.input_with(&["docs", "more"], &[])).expect("a hub");
        assert_eq!(entries_of(&hub).len(), 2);
        let result = hub.apply_blocking(&[
            DirEdit {
                path: rig.p("docs"),
                change: DirChange::Remove,
            },
            DirEdit {
                path: rig.p("more"),
                change: DirChange::SetMode(GrantAction::Read),
            },
        ]);
        assert_eq!(result.store, Err(StoreError::ReadOnly));
        assert_eq!(result.removed.len(), 1, "{result:?}");
        assert_eq!(result.downgraded.len(), 1, "{result:?}");
        assert_eq!(
            entries_of(&hub)
                .into_iter()
                .map(|(_, access)| access)
                .collect::<Vec<_>>(),
            [Access::Read],
            "the live hub has both changes"
        );
        assert_eq!(fs::read(&file).unwrap(), before);
    }

    /// ID17: a row another copy of the app saved after this one loaded is found and removed, and every edit gets
    /// its op.
    #[tokio::test]
    async fn a3_remove_row_saved_elsewhere_deletes_it() {
        let rig = Rig::new();
        rig.saved(&json!([]));
        let hub = rig.hub();
        let other = crate::config::AllowStore::load(&rig.cfg());
        let flag = AtomicBool::new(false);
        for dir in ["work", "other"] {
            other
                .apply(
                    StoreOp::Upsert {
                        path: rig.p(dir),
                        mode: GrantAction::Write,
                    },
                    &flag,
                )
                .expect("the other copy saves");
        }
        assert_eq!(rig.file_paths().len(), 2);
        let result = hub.apply_blocking(&[
            DirEdit {
                path: rig.p("work"),
                change: DirChange::Remove,
            },
            DirEdit {
                path: rig.p("other"),
                change: DirChange::SetMode(GrantAction::Read),
            },
        ]);
        assert_eq!(result.store, Ok(()));
        let rows = rig.file_paths();
        assert_eq!(
            rows,
            vec![(
                rig.p("other").to_str().unwrap().to_owned(),
                "read".to_owned()
            )]
        );
    }

    /// G3 (backend M1): a held lock, an unsafe file or a corrupt one fails every remaining op the same way, so the
    /// rest are not tried (each would wait out the lock) and are listed as failed with the same reason.
    #[tokio::test]
    async fn g3_a_store_failure_that_repeats_stops_the_loop_and_lists_every_folder() {
        for why in [StoreError::Locked, StoreError::Unsafe, StoreError::Corrupt] {
            let rig = Rig::new();
            rig.saved(&json!([]));
            let hub = rig.hub();
            let flag = AtomicBool::new(false);
            let store = hub.store().expect("a store");
            for dir in ["work", "other"] {
                store
                    .apply(
                        StoreOp::Upsert {
                            path: rig.p(dir),
                            mode: GrantAction::Write,
                        },
                        &flag,
                    )
                    .expect("a saved row");
            }
            store.fail_nth_apply(1, why);
            let result = hub.apply_blocking(&[
                DirEdit {
                    path: rig.p("work"),
                    change: DirChange::Remove,
                },
                DirEdit {
                    path: rig.p("other"),
                    change: DirChange::Remove,
                },
            ]);
            assert_eq!(result.store, Err(why));
            assert_eq!(
                result.store_failed.len(),
                2,
                "both folders are listed: {why:?}"
            );
            // the second op never ran, so its row is still in the file (a run op would have removed it)
            assert_eq!(
                rig.file_paths().len(),
                2,
                "no op ran after the failure: {why:?}"
            );
        }
    }

    /// ID17: the first store op fails, the second still runs, and the result names the first failure.
    #[tokio::test]
    async fn a3_a_failed_store_op_does_not_stop_the_next_one() {
        let rig = Rig::new();
        rig.saved(&json!([]));
        let hub = rig.hub();
        let flag = AtomicBool::new(false);
        let store = hub.store().expect("a store");
        for dir in ["work", "other"] {
            store
                .apply(
                    StoreOp::Upsert {
                        path: rig.p(dir),
                        mode: GrantAction::Write,
                    },
                    &flag,
                )
                .expect("a saved row");
        }
        // an error that is about this one write, not the file: the next op is still tried
        store.fail_nth_apply(1, StoreError::Io);
        let result = hub.apply_blocking(&[
            DirEdit {
                path: rig.p("work"),
                change: DirChange::Remove,
            },
            DirEdit {
                path: rig.p("other"),
                change: DirChange::Remove,
            },
        ]);
        assert_eq!(result.store, Err(StoreError::Io));
        assert_eq!(
            result.store_failed,
            vec![SafeText::path(&rig.p("work").to_string_lossy())],
            "the note can name the folder whose op failed"
        );
        let rows = rig.file_paths();
        assert_eq!(
            rows,
            vec![(
                rig.p("work").to_str().unwrap().to_owned(),
                "read_write".to_owned()
            )],
            "the first row stays, the second op ran"
        );
    }

    /// A2 review L1: a folder that vanishes between the gate and the sandbox loop is skipped and shown as
    /// missing; the other folder stays and tools stay on.
    #[test]
    fn a2_l1_a_folder_gone_before_the_sandbox_is_built_keeps_tools_on() {
        let rig = Rig::new();
        let input = rig.input_with(&["work", "docs"], &[]);
        let gone = rig.p("docs");
        BEFORE_SANDBOX.with(|h| {
            *h.borrow_mut() = Some(Box::new(move || {
                fs::remove_dir_all(gone).unwrap();
            }));
        });
        let hub = ToolsHub::build(input).expect("tools stay on");
        let entries = entries_of(&hub);
        assert_eq!(entries, vec![(rig.p("work"), Access::ReadWrite)]);
        let rows = hub.rows();
        let status = |p: &str| rows.iter().find(|r| r.path == rig.p(p)).map(|r| r.status);
        assert_eq!(status("work"), Some(RowStatus::Active));
        assert_eq!(status("docs"), Some(RowStatus::Missing));
    }

    /// ID20: a folder swapped for a link to an ineligible folder between the gate and the sandbox loop is never
    /// added; its row is changed, and the other folder stays.
    #[cfg(unix)]
    #[test]
    fn a2_build_swap_after_gate_is_never_added() {
        let rig = Rig::new();
        let input = rig.input_with(&["work", "docs"], &[]);
        let (docs, home) = (rig.p("docs"), rig.p("home"));
        BEFORE_SANDBOX.with(|h| {
            *h.borrow_mut() = Some(Box::new(move || {
                fs::remove_dir_all(&docs).unwrap();
                symlink(&home, &docs).unwrap();
            }));
        });
        let hub = ToolsHub::build(input).expect("tools stay on");
        assert_eq!(
            entries_of(&hub),
            vec![(rig.p("work"), Access::ReadWrite)],
            "the link target must not be allowed"
        );
        let rows = hub.rows();
        let status = |p: &str| rows.iter().find(|r| r.path == rig.p(p)).map(|r| r.status);
        assert_eq!(status("docs"), Some(RowStatus::Changed));
        assert_eq!(status("work"), Some(RowStatus::Active));
    }

    /// G3 (backend M2): a save whose tail waits for the op lock does not park the runtime worker: on a runtime with
    /// one worker, another task keeps running while the lock is held elsewhere.
    #[tokio::test(flavor = "current_thread")]
    async fn g3_a_tail_waiting_for_the_op_lock_does_not_park_the_worker() {
        let rig = Rig::new();
        let hub = rig.hub();
        let me = Arc::clone(&hub);
        let (locked_tx, locked_rx) = std::sync::mpsc::channel();
        let locked_rx = Mutex::new(locked_rx);
        // after the blocking step, another holder takes the op lock for 400 ms (an undo that waits on the file lock)
        *locked(&hub.after_store) = Some(Arc::new(move || {
            let hub = Arc::clone(&me);
            let tx = locked_tx.clone();
            std::thread::spawn(move || {
                let _held = locked(&hub.state);
                let _ = tx.send(());
                std::thread::sleep(Duration::from_millis(400));
            });
            locked(&locked_rx)
                .recv()
                .expect("the other holder has the lock");
        }));
        let ticks = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counter = Arc::clone(&ticks);
        let ticker = tokio::spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_millis(20)).await;
                counter.fetch_add(1, Ordering::SeqCst);
            }
        });
        let sink = TuiSink::new(Arc::clone(&hub));
        sink.save_grant(always(&rig.p("work"), SubjectAction::Write))
            .await
            .expect("the save went through");
        ticker.abort();
        assert!(
            ticks.load(Ordering::SeqCst) >= 5,
            "the worker was free while the tail waited: {} ticks",
            ticks.load(Ordering::SeqCst)
        );
    }

    /// G3 (security L2): a save that changed nothing on disk (the row was there already, same mode) is not undone
    /// when it is dropped or refused: undoing it could erase another process's change.
    #[tokio::test]
    async fn g3_a_save_that_wrote_nothing_is_never_undone() {
        let rig = Rig::new();
        let hub = rig.hub();
        let flag = AtomicBool::new(false);
        let start = hub.epoch();
        let first = hub
            .save_blocking(&rig.p("docs"), Access::ReadWrite, start, &flag)
            .unwrap_or_else(|why| panic!("first: {why:?}"));
        assert!(first.wrote);
        hub.save_tail(first, start, &flag)
            .unwrap_or_else(|why| panic!("tail: {why:?}"));
        let again = hub
            .save_blocking(&rig.p("docs"), Access::ReadWrite, hub.epoch(), &flag)
            .unwrap_or_else(|why| panic!("again: {why:?}"));
        assert!(again.persisted && !again.wrote);
        // dropped unused: nothing is handed to the undo
        drop(again);
        assert!(locked(&hub.compensations).is_empty());
        // and a refused tail does not undo it either
        let again = hub
            .save_blocking(&rig.p("docs"), Access::ReadWrite, start, &flag)
            .unwrap_or_else(|why| panic!("again: {why:?}"));
        assert!(!again.wrote);
        let refused = hub.save_tail(again, start, &AtomicBool::new(true));
        assert!(refused.is_err());
        assert!(locked(&hub.compensations).is_empty());
        assert_eq!(rig.file_paths().len(), 1);
    }

    /// G3 (backend M2, review of the tail): a save future dropped while its tail waits for the op lock must not add
    /// the live entry or keep the stored row. The flag is read under the lock, in the same critical section as
    /// the live change.
    #[tokio::test]
    async fn g3_a_save_dropped_while_its_tail_waits_adds_no_entry_and_no_row() {
        let rig = Rig::new();
        let hub = rig.hub();
        let me = Arc::clone(&hub);
        let (held_tx, held_rx) = std::sync::mpsc::channel();
        let held_rx = Mutex::new(held_rx);
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        // after the blocking step, another holder takes the op lock and keeps it until the test lets go
        *locked(&hub.after_store) = Some(Arc::new({
            let release_rx = Mutex::new(Some(release_rx));
            move || {
                let hub = Arc::clone(&me);
                let tx = held_tx.clone();
                let release = locked(&release_rx).take();
                std::thread::spawn(move || {
                    let _held = locked(&hub.state);
                    let _ = tx.send(());
                    if let Some(release) = release {
                        // bounded: a row that goes wrong fails, it does not hang
                        let _ = release.recv_timeout(Duration::from_secs(10));
                    }
                });
                locked(&held_rx)
                    .recv()
                    .expect("the other holder has the lock");
            }
        }));
        let sink = TuiSink::new(Arc::clone(&hub));
        let grant = always(&rig.p("work"), SubjectAction::Write);
        let save = tokio::spawn(async move { sink.save_grant(grant).await });
        // the save has written its row and its tail is waiting for the lock
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert_eq!(rig.file_paths().len(), 1, "the row is written first");
        save.abort();
        let _ = save.await;
        release_tx.send(()).expect("let go of the lock");
        // the tail runs now, finds the flag set, adds nothing and puts the row back
        for _ in 0..100 {
            finish_compensations(&hub).await;
            if rig.file_paths().is_empty() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(rig.file_paths().is_empty(), "{:?}", rig.file_paths());
        assert!(
            !entries_of(&hub).iter().any(|(p, _)| *p == rig.p("work")),
            "no live entry was added"
        );
    }

    /// T28c (ID14): a tail that is refused, entered after the pool has shut down, does not deadlock on the op lock
    /// and leaves the previous row.
    #[test]
    fn t28c_a_refused_tail_on_a_closed_pool_does_not_hold_the_lock() {
        let rig = Rig::new();
        rig.saved(&json!([{"path": rig.p("work").to_str().unwrap(), "mode": "read"}]));
        let hub = rig.hub();
        let flag = AtomicBool::new(false);
        let start = hub.epoch();
        let saved = hub
            .save_blocking(&rig.p("work"), Access::ReadWrite, start, &flag)
            .unwrap_or_else(|why| panic!("the write is done: {why:?}"));
        // a removal lands after the write: the tail refuses
        hub.fence_now(&[DirEdit {
            path: rig.p("work"),
            change: DirChange::SetMode(GrantAction::Read),
        }]);
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .unwrap();
        let handle = rt.handle().clone();
        rt.shutdown_background();
        let (done, finished) = std::sync::mpsc::channel();
        let worker = {
            let hub = Arc::clone(&hub);
            std::thread::spawn(move || {
                let _entered = handle.enter();
                let result = hub.save_tail(saved, start, &AtomicBool::new(false));
                let _ = done.send(result.is_err());
            })
        };
        let refused = finished
            .recv_timeout(Duration::from_secs(10))
            .expect("the tail returned: it does not hold the op lock");
        assert!(refused);
        worker.join().unwrap();
        assert_eq!(rig.file_paths()[0].1, "read");
    }

    /// T28b (ID14): a compensation sent to a pool that has shut down is not lost: the guard the closure owns
    /// runs the undo when the closure is dropped unrun.
    #[test]
    fn t28b_a_compensation_sent_to_a_closed_pool_still_runs() {
        let rig = Rig::new();
        rig.saved(&json!([{"path": rig.p("work").to_str().unwrap(), "mode": "read"}]));
        let hub = rig.hub();
        let flag = AtomicBool::new(false);
        let saved = hub
            .save_blocking(&rig.p("work"), Access::ReadWrite, hub.epoch(), &flag)
            .unwrap_or_else(|why| panic!("the write is done: {why:?}"));
        assert_eq!(rig.file_paths()[0].1, "read_write");

        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .unwrap();
        let handle = rt.handle().clone();
        // the pool is shut down: a closure sent to it is dropped without running
        rt.shutdown_background();
        {
            let _entered = handle.enter();
            drop(saved);
        }
        let mut paths = Vec::new();
        for _ in 0..100 {
            paths = rig.file_paths();
            if paths.first().is_some_and(|p| p.1 == "read") {
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        assert_eq!(
            paths.first().map(|p| p.1.as_str()),
            Some("read"),
            "{paths:?}"
        );
    }

    /// T28 (ID14): a save dropped after the row was written leaves the previous row: dropped inside the blocking
    /// step (the abandon flag is set after the write), and dropped between the blocking step and the tail.
    #[tokio::test]
    async fn t28_a_drop_after_the_write_puts_the_row_back() {
        let work_row = |rig: &Rig, mode: &str| {
            vec![(rig.p("work").to_str().unwrap().to_owned(), mode.to_owned())]
        };
        // inside the blocking step
        let rig = Rig::new();
        rig.saved(&json!([{"path": rig.p("work").to_str().unwrap(), "mode": "read"}]));
        let hub = rig.hub();
        let flag = Arc::new(AtomicBool::new(false));
        let set = Arc::clone(&flag);
        *locked(&hub.after_apply) = Some(Arc::new(move || set.store(true, Ordering::SeqCst)));
        let err = hub
            .save_blocking(&rig.p("work"), Access::ReadWrite, hub.epoch(), &flag)
            .err()
            .expect("the save is refused");
        assert!(
            matches!(err, SaveError::Store(StoreError::Abandoned)),
            "{err:?}"
        );
        assert_eq!(rig.file_paths(), work_row(&rig, "read"));

        // between the blocking step and the tail
        let rig = Rig::new();
        rig.saved(&json!([{"path": rig.p("work").to_str().unwrap(), "mode": "read"}]));
        let hub = rig.hub();
        let flag = AtomicBool::new(false);
        let saved = hub
            .save_blocking(&rig.p("work"), Access::ReadWrite, hub.epoch(), &flag)
            .unwrap_or_else(|why| panic!("the write is done: {why:?}"));
        assert_eq!(rig.file_paths(), work_row(&rig, "read_write"));
        drop(saved);
        finish_compensations(&hub).await;
        assert_eq!(rig.file_paths(), work_row(&rig, "read"));
    }

    /// T21: concurrent Read and ReadWrite saves of one folder end ReadWrite, live and in the file.
    #[tokio::test]
    async fn t21_concurrent_saves_never_downgrade() {
        for order in 0..2 {
            let rig = Rig::new();
            let hub = rig.hub();
            let sink = TuiSink::new(Arc::clone(&hub));
            let read = sink.save_grant(always(&rig.p("work"), SubjectAction::Read));
            let write = sink.save_grant(always(&rig.p("work"), SubjectAction::Write));
            let (a, b) = if order == 0 {
                tokio::join!(read, write)
            } else {
                let (b, a) = tokio::join!(write, read);
                (a, b)
            };
            a.unwrap();
            b.unwrap();
            assert_eq!(entries_of(&hub), vec![(rig.p("work"), Access::ReadWrite)]);
            assert_eq!(
                rig.file_paths(),
                vec![(
                    rig.p("work").to_str().unwrap().to_owned(),
                    "read_write".to_owned()
                )]
            );
        }
    }

    /// T22: a grant whose path is not the folder's canonical form is refused: no entry, no row.
    #[cfg(unix)]
    #[tokio::test]
    async fn t22_a_path_that_is_not_canonical_is_refused() {
        let rig = Rig::new();
        let hub = rig.hub();
        symlink(rig.p("work"), rig.p("lnk")).unwrap();
        let sink = TuiSink::new(Arc::clone(&hub));
        let identity = GrantKey::new("fs", "dir", rig.p("lnk").to_str().unwrap()).unwrap();
        let grant = Grant::seed(
            identity,
            SubjectAction::Write,
            GrantScope::Always,
            rig.p("lnk").to_str().unwrap(),
            SubjectKind::Path,
        );
        let err = sink.save_grant(grant).await.unwrap_err();
        assert!(err.to_string().contains(SAVE_CHANGED), "{err}");
        assert!(entries_of(&hub).is_empty());
        assert!(rig.file_paths().is_empty());
    }

    /// H08: a folder swapped for a link out of the allowed area is not the folder that was approved.
    #[cfg(unix)]
    #[test]
    fn h08_a_swapped_folder_is_not_the_approved_one() {
        let rig = Rig::new();
        fs::create_dir_all(rig.p("proj/a")).unwrap();
        fs::write(rig.p("proj/a/notes.md"), "n").unwrap();
        let hub = rig.hub();
        let sandbox = hub.access().sandbox();
        let approved = sandbox
            .check("a/notes.md", Access::Read)
            .unwrap()
            .dir()
            .display()
            .to_owned();
        fs::remove_dir_all(rig.p("proj/a")).unwrap();
        symlink("/etc", rig.p("proj/a")).unwrap();
        match sandbox.check("a/notes.md", Access::Read) {
            Err(_) => {}
            Ok(now) => {
                assert_ne!(now.dir().display(), approved);
                assert!(wide_grant_refusal(&sandbox, now.dir().path()).is_some());
            }
        }
    }

    /// H08b: a prompt open, the folder swapped for a link to another eligible folder, the answer Always: no entry,
    /// no row, a refusal.
    #[cfg(unix)]
    #[tokio::test]
    async fn h08b_a_swap_before_an_always_answer_saves_nothing() {
        let rig = Rig::new();
        let hub = rig.hub();
        fs::create_dir_all(rig.p("proj/a")).unwrap();
        let approved = rig.p("proj/a");
        let grant = always(&approved, SubjectAction::Write);
        fs::remove_dir_all(&approved).unwrap();
        symlink(rig.p("other"), &approved).unwrap();
        assert_eligible(&hub, &rig.p("other"));
        let sink = TuiSink::new(Arc::clone(&hub));
        let err = sink.save_grant(grant).await.unwrap_err();
        assert!(err.to_string().contains(SAVE_CHANGED), "{err}");
        assert!(entries_of(&hub).is_empty());
        assert!(rig.file_paths().is_empty());
    }

    /// H11: a hand-edited file that lists `/`, home and `/etc` gives inactive rows; the sink refuses home.
    #[tokio::test]
    async fn h11_a_hand_edited_file_gives_inactive_rows() {
        let rig = Rig::new();
        let home = rig.p("home");
        // a drive root and a system folder on Windows, where `/` and `/etc` are not absolute paths
        let (top, system) = if cfg!(windows) {
            (r"C:\", r"C:\Windows")
        } else {
            ("/", "/etc")
        };
        rig.saved(&json!([
            {"path": top, "mode": "read"},
            {"path": home.to_str().unwrap(), "mode": "read_write"},
            {"path": system, "mode": "read"},
            {"path": rig.p("docs").to_str().unwrap(), "mode": "read"},
        ]));
        let hub = rig.hub();
        let rows = hub.rows();
        let status = |p: &Path| rows.iter().find(|r| r.path == p).map(|r| r.status);
        assert_eq!(status(Path::new(top)), Some(RowStatus::Refused));
        assert_eq!(status(&home), Some(RowStatus::Refused));
        // where the system folder is a link (macOS: `/etc` is `/private/etc`) the row is not the folder it names,
        // so it is Changed
        let system_is_itself = fs::canonicalize(system).is_ok_and(|real| real == Path::new(system));
        let system_status = if system_is_itself || cfg!(windows) {
            RowStatus::Refused
        } else {
            RowStatus::Changed
        };
        assert_eq!(status(Path::new(system)), Some(system_status));
        assert_eq!(status(&rig.p("docs")), Some(RowStatus::Active));
        let live = entries_of(&hub);
        assert_eq!(live, vec![(rig.p("docs"), Access::Read)]);
        let sandbox = hub.access().sandbox();
        assert!(matches!(
            wide_grant_refusal(&sandbox, &home),
            Some(WideRefusal::Home)
        ));
        let sink = TuiSink::new(Arc::clone(&hub));
        let err = sink
            .save_grant(always(&home, SubjectAction::Write))
            .await
            .unwrap_err();
        assert!(err.to_string().contains(SAVE_NOT_ELIGIBLE), "{err}");
    }

    // ---- the apply gate ----

    /// The guard clears the flag on every path: a drop, an error return and an aborted task (PB-H5).
    #[tokio::test]
    async fn the_apply_guard_drops_on_every_path() {
        let rig = Rig::new();
        let hub = rig.hub();
        let guard = hub.begin_apply().expect("the first guard");
        assert!(hub.applying());
        assert!(hub.begin_apply().is_none(), "a second apply cannot begin");
        drop(guard);
        assert!(!hub.applying());

        let failing = |hub: &ToolsHub| -> Result<(), ()> {
            let _guard = hub.begin_apply().ok_or(())?;
            Err(())
        };
        assert!(failing(&hub).is_err());
        assert!(!hub.applying(), "an error path clears the flag");

        let held = Arc::clone(&hub);
        let task = tokio::spawn(async move {
            let _guard = held.begin_apply().expect("a guard");
            std::future::pending::<()>().await;
        });
        while !hub.applying() {
            tokio::task::yield_now().await;
        }
        task.abort();
        let _ = task.await;
        assert!(!hub.applying(), "an aborted task clears the flag");
    }

    /// `related` is component-wise: `/a/b` is not related to `/a/bc`.
    #[test]
    fn related_is_component_wise() {
        assert!(related(Path::new("/a/b"), Path::new("/a/b")));
        assert!(related(Path::new("/a"), Path::new("/a/b")));
        assert!(related(Path::new("/a/b"), Path::new("/a")));
        assert!(!related(Path::new("/a/b"), Path::new("/a/bc")));
        assert!(!related(Path::new("/a/b"), Path::new("/c")));
    }
}
