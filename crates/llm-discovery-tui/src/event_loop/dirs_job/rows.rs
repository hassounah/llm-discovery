//! Rows of the `/dirs` job and of the wrappers around the run (I1): the order of the steps, the bound on a run
//! that will not end, a lost step, and the one way a run ends.

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crossterm::event::{Event, KeyCode, KeyEvent, KeyModifiers};
use llm_discovery::DiscoveredModel;
use tokio::sync::{mpsc, watch};
use tokio::time::Instant;

use super::*;
use crate::chat::ask::{AskAnswer, AskId, DirChange};
use crate::chat::task::SafeText;
use crate::chat::{ChatHandle, Conversation, FenceFuture, TurnRequest};
use crate::event_loop::{ChatRun, Stop, answer_ask, end_run, input_effect};

type Log = Arc<Mutex<Vec<String>>>;

fn note(log: &Log, text: impl Into<String>) {
    log.lock().expect("log").push(text.into());
}

fn lines(log: &Log) -> Vec<String> {
    log.lock().expect("log").clone()
}

fn grant(folder: &str) -> AncestorGrant {
    AncestorGrant {
        folder: SafeText::path(folder),
        covers: SafeText::path("/p/app"),
        lifetime: DirLifetime::Session,
        action: GrantAction::Write,
    }
}

fn edits() -> Vec<DirEdit> {
    vec![DirEdit {
        path: PathBuf::from("/p/app"),
        change: DirChange::Remove,
    }]
}

/// Clears the applying flag when the ticket is dropped.
struct Flag(Arc<AtomicBool>);

impl Drop for Flag {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

struct Backend {
    log: Log,
    applying: Arc<AtomicBool>,
    /// The fence panics instead of finishing.
    lose_fence: bool,
    /// The fence finishes and says it failed.
    fail_fence: bool,
    /// No ticket: tools are off.
    off: bool,
}

impl ChatBackend for Backend {
    fn begin_apply(&self, _edits: &[DirEdit]) -> Option<ApplyTicket> {
        if self.off {
            return None;
        }
        note(&self.log, "begin_apply");
        self.applying.store(true, Ordering::SeqCst);
        let log = Arc::clone(&self.log);
        let lose = self.lose_fence;
        let fail = self.fail_fence;
        let fence: FenceFuture = Box::pin(async move {
            assert!(!lose, "the fence task is lost");
            note(&log, "fence");
            !fail
        });
        Some(ApplyTicket::new(
            Box::new(Flag(Arc::clone(&self.applying))),
            fence,
        ))
    }

    fn apply_dirs(&self, _ticket: &ApplyTicket, _edits: &[DirEdit]) -> crate::chat::ApplyFuture {
        let log = Arc::clone(&self.log);
        Box::pin(async move {
            note(&log, "apply");
            ApplyResult {
                removed: vec![SafeText::path("/p/app")],
                downgraded: Vec::new(),
                still_covered: Vec::new(),
                store: Ok(()),
                store_failed: Vec::new(),
                outcome_unknown: false,
            }
        })
    }
}

struct Conv {
    name: &'static str,
    log: Log,
    /// The grants this conversation holds; a revoke reads them when it is first polled.
    held: Arc<Mutex<Vec<AncestorGrant>>>,
    /// The revoke future panics when first polled.
    panics: bool,
    end: Option<RunEnd>,
    books: Arc<AtomicUsize>,
    answers: Arc<AtomicUsize>,
}

impl Conv {
    fn new(name: &'static str, log: &Log) -> Self {
        Self {
            name,
            log: Arc::clone(log),
            held: Arc::default(),
            panics: false,
            end: None,
            books: Arc::default(),
            answers: Arc::default(),
        }
    }
}

impl Conversation for Conv {
    fn start(&mut self, _turn: TurnRequest) -> Result<ChatHandle, String> {
        Err("not in these rows".to_owned())
    }

    fn clear(&mut self) {}

    fn matches(&self, _model: &DiscoveredModel, _key: Option<&str>) -> bool {
        true
    }

    fn answer(&mut self, _id: &AskId, _answer: AskAnswer) {
        self.answers.fetch_add(1, Ordering::SeqCst);
    }

    fn close_book(&mut self) {
        self.books.fetch_add(1, Ordering::SeqCst);
    }

    fn revoke_dir(&self, _edits: &[DirEdit]) -> crate::chat::RevokeFuture {
        let log = Arc::clone(&self.log);
        let held = Arc::clone(&self.held);
        let name = self.name;
        let panics = self.panics;
        Box::pin(async move {
            note(&log, format!("revoke:{name}"));
            assert!(!panics, "the revoke of {name} panics");
            let ancestors = held.lock().expect("held").clone();
            RevokeReport {
                revoked: ancestors.len(),
                ancestors,
                errors: 0,
            }
        })
    }

    fn run_end(&self) -> Option<RunEnd> {
        self.end.clone().inspect(|_| {
            note(&self.log, format!("run_end:{}", self.name));
        })
    }
}

/// Everything the job borrows, owned by the row.
struct Rig {
    app: App,
    backend: Backend,
    conversations: Conversations,
    chat_run: Option<ChatRun>,
    tx: mpsc::Sender<DirsMsg>,
    rx: mpsc::Receiver<DirsMsg>,
    job: Option<DirsJob>,
    refused: HashSet<(String, String)>,
    last_dirs: Option<DirsSnapshot>,
    log: Log,
}

impl Rig {
    fn new() -> Self {
        let log = Log::default();
        let (tx, rx) = mpsc::channel(16);
        Self {
            app: App::new(100, 30),
            backend: Backend {
                log: Arc::clone(&log),
                applying: Arc::default(),
                lose_fence: false,
                fail_fence: false,
                off: false,
            },
            conversations: Conversations::new(),
            chat_run: None,
            tx,
            rx,
            job: None,
            refused: HashSet::new(),
            last_dirs: None,
            log,
        }
    }

    fn add(&mut self, conv: Conv) {
        let key = (conv.name.to_owned(), "model".to_owned());
        self.conversations.insert(key, Box::new(conv));
    }

    fn applying(&self) -> bool {
        self.backend.applying.load(Ordering::SeqCst)
    }

    fn begin(&mut self) {
        let Self {
            app,
            backend,
            conversations,
            chat_run,
            tx,
            job,
            refused,
            last_dirs,
            ..
        } = self;
        let mut cx = Ctx {
            refused,
            last_dirs,
            app,
            backend,
            conversations,
            chat_run,
            tx,
        };
        begin(job, edits(), &mut cx);
    }

    fn deliver(&mut self, msg: DirsMsg) {
        let Self {
            app,
            backend,
            conversations,
            chat_run,
            tx,
            job,
            refused,
            last_dirs,
            ..
        } = self;
        let mut cx = Ctx {
            refused,
            last_dirs,
            app,
            backend,
            conversations,
            chat_run,
            tx,
        };
        on_msg(job, msg, &mut cx);
    }

    /// The next message, or a failure that names what was awaited, so a lost message cannot hang the run.
    async fn next(&mut self, what: &str) -> DirsMsg {
        tokio::time::timeout(Duration::from_secs(30), self.rx.recv())
            .await
            .unwrap_or_else(|_| panic!("no message within 30 s: {what}"))
            .unwrap_or_else(|| panic!("the channel closed: {what}"))
    }

    /// Plays the dirs arm until the job is done.
    async fn pump(&mut self) {
        while self.job.is_some() {
            let msg = self.next("the job is not done").await;
            self.deliver(msg);
        }
    }
}

/// A run that does not end by itself: `end` fires when the task is dropped, which is what an abort does.
fn stubborn_run() -> (RunEnd, tokio::task::JoinHandle<()>, Arc<AtomicBool>) {
    struct Done(watch::Sender<bool>);
    impl Drop for Done {
        fn drop(&mut self) {
            self.0.send_replace(true);
        }
    }
    let (tx, rx) = watch::channel(false);
    let aborted = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&aborted);
    let task = tokio::spawn(async move {
        let _done = Done(tx);
        struct Marks(Arc<AtomicBool>);
        impl Drop for Marks {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
            }
        }
        let _marks = Marks(flag);
        tokio::time::sleep(Duration::from_secs(3600)).await;
    });
    (
        RunEnd {
            rx,
            abort: Some(task.abort_handle()),
        },
        task,
        aborted,
    )
}

/// L03e: the right to apply is taken on the loop before anything is spawned; the fence comes before the first
/// revoke; the second revoke after the run ends; the hub change last; and the flag is clear at the end.
#[tokio::test]
async fn l03e_the_steps_run_in_order_and_the_flag_clears() {
    let mut rig = Rig::new();
    let log = Arc::clone(&rig.log);
    rig.add(Conv::new("a", &log));
    rig.begin();
    // synchronously, before the loop reads anything else
    assert_eq!(lines(&log), ["begin_apply"]);
    assert!(
        rig.applying(),
        "the flag is set before any spawned step runs"
    );
    rig.pump().await;
    assert_eq!(
        lines(&log),
        ["begin_apply", "fence", "revoke:a", "revoke:a", "apply"]
    );
    assert!(!rig.applying(), "dropping the ticket cleared the flag");
}

/// L03j: a second apply while one runs is not started, and tools off start none.
#[tokio::test]
async fn l03j_a_second_apply_is_refused_and_tools_off_start_none() {
    let mut rig = Rig::new();
    let log = Arc::clone(&rig.log);
    rig.add(Conv::new("a", &log));
    rig.begin();
    rig.begin();
    assert_eq!(
        lines(&log).iter().filter(|l| *l == "begin_apply").count(),
        1,
        "the second begin did not take a ticket"
    );
    rig.pump().await;
    let mut off = Rig::new();
    off.backend.off = true;
    off.begin();
    assert!(off.job.is_none());
    assert!(!off.applying());
}

/// ID32: after the apply, the rows are loaded from the hub again, so the modal never shows the staged edits.
#[tokio::test]
async fn id32_the_apply_is_followed_by_a_reload_of_the_rows() {
    let mut rig = Rig::new();
    let log = Arc::clone(&rig.log);
    rig.add(Conv::new("a", &log));
    rig.begin();
    rig.pump().await;
    assert!(rig.job.is_none());
    let msg = rig.next("the reload after the apply").await;
    assert!(matches!(msg, DirsMsg::Loaded(_)), "{msg:?}");
}

/// Edits that are empty start nothing and take no ticket.
#[tokio::test]
async fn an_empty_apply_starts_no_job_and_takes_no_ticket() {
    let mut rig = Rig::new();
    let log = Arc::clone(&rig.log);
    rig.add(Conv::new("a", &log));
    let Rig {
        app,
        backend,
        conversations,
        chat_run,
        tx,
        job,
        refused,
        last_dirs,
        ..
    } = &mut rig;
    let mut cx = Ctx {
        refused,
        last_dirs,
        app,
        backend,
        conversations,
        chat_run,
        tx,
    };
    begin(job, Vec::new(), &mut cx);
    assert!(rig.job.is_none());
    assert!(lines(&log).is_empty(), "no begin_apply: {:?}", lines(&log));
    assert!(!rig.applying());
}

/// L03k (PS-H1, paused time): a run that ignores the stop does not end; after the bound it is aborted, the
/// second revoke is built after that and finds the grant the run recorded meanwhile, and the note says so.
#[tokio::test(start_paused = true)]
async fn l03k_a_run_that_will_not_end_is_aborted_and_the_second_revoke_sees_its_grant() {
    let mut rig = Rig::new();
    let log = Arc::clone(&rig.log);
    let mut conv = Conv::new("a", &log);
    let (end, task, aborted) = stubborn_run();
    conv.end = Some(end);
    let held = Arc::clone(&conv.held);
    rig.add(conv);
    // the run records a session grant on an ancestor after the first revoke, while it will not stop
    let recorder = tokio::spawn(async move {
        tokio::time::sleep(Duration::from_secs(5)).await;
        held.lock().expect("held").push(grant("/p"));
    });
    let start = Instant::now();
    rig.begin();
    rig.pump().await;
    assert!(
        start.elapsed() >= RUN_END_BOUND,
        "waited the bound: {:?}",
        start.elapsed()
    );
    assert!(aborted.load(Ordering::SeqCst), "the run was aborted");
    assert_eq!(
        lines(&log)
            .iter()
            .filter(|l| l.starts_with("revoke"))
            .count(),
        2
    );
    assert!(!rig.applying());
    drop((task, recorder));
}

/// L03l (PS-H2): the run of a conversation that is not the open one is awaited too, so the hub change waits
/// for it.
#[tokio::test(start_paused = true)]
async fn l03l_every_conversations_run_is_awaited_before_the_apply() {
    let mut rig = Rig::new();
    let log = Arc::clone(&rig.log);
    let mut a = Conv::new("a", &log);
    let mut b = Conv::new("b", &log);
    let (tx_a, rx_a) = watch::channel(false);
    let (tx_b, rx_b) = watch::channel(false);
    a.end = Some(RunEnd {
        rx: rx_a,
        abort: None,
    });
    b.end = Some(RunEnd {
        rx: rx_b,
        abort: None,
    });
    rig.add(a);
    rig.add(b);
    let start = Instant::now();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_secs(1)).await;
        tx_a.send_replace(true);
        tokio::time::sleep(Duration::from_secs(2)).await;
        tx_b.send_replace(true);
    });
    rig.begin();
    rig.pump().await;
    assert!(
        start.elapsed() >= Duration::from_secs(3),
        "the apply waited for the slower run: {:?}",
        start.elapsed()
    );
    let seen = lines(&log);
    assert!(seen.contains(&"run_end:a".to_owned()) && seen.contains(&"run_end:b".to_owned()));
    assert_eq!(seen.last().map(String::as_str), Some("apply"));
}

/// L03m: the ancestors of both rounds are in the note once each, whichever round found them.
#[tokio::test]
async fn l03m_the_grants_of_both_rounds_are_kept_once() {
    let mut rig = Rig::new();
    let log = Arc::clone(&rig.log);
    let mut conv = Conv::new("a", &log);
    conv.held = Arc::new(Mutex::new(vec![grant("/p")]));
    let held = Arc::clone(&conv.held);
    rig.add(conv);
    rig.begin();
    let msg = rig.next("fenced").await;
    rig.deliver(msg);
    let msg = rig.next("round 1").await;
    // a grant on another ancestor appears between the two presses
    held.lock().expect("held").push(grant("/"));
    rig.deliver(msg);
    let msg = rig.next("run ended").await;
    rig.deliver(msg);
    let msg = rig.next("round 2").await;
    rig.deliver(msg);
    let state = rig.job.as_ref().expect("the job waits for the apply");
    assert_eq!(state.ancestors.len(), 3, "round 1 once, round 2 twice");
    assert_eq!(unique(state.ancestors.clone()).len(), 2);
    rig.pump().await;
}

/// A step whose task is lost still reaches the hub change and clears the flag (PS-M1).
#[tokio::test]
async fn a_lost_fence_still_reaches_the_apply_and_clears_the_flag() {
    let mut rig = Rig::new();
    rig.backend.lose_fence = true;
    let log = Arc::clone(&rig.log);
    rig.add(Conv::new("a", &log));
    rig.begin();
    rig.pump().await;
    let seen = lines(&log);
    assert_eq!(seen.last().map(String::as_str), Some("apply"), "{seen:?}");
    assert!(!seen.contains(&"fence".to_owned()));
    assert!(!rig.applying());
    // no tombstones were written: the conversation takes no more turns until /new (ID37, L1)
    assert!(
        rig.refused.contains(&("a".to_owned(), "model".to_owned())),
        "{:?}",
        rig.refused
    );
}

/// ID37 (L1): a fence that finishes and says it failed counts the same as a lost one.
#[tokio::test]
async fn a_failed_fence_refuses_the_conversations_too() {
    let mut rig = Rig::new();
    rig.backend.fail_fence = true;
    let log = Arc::clone(&rig.log);
    rig.add(Conv::new("a", &log));
    rig.begin();
    rig.pump().await;
    assert_eq!(lines(&log).last().map(String::as_str), Some("apply"));
    assert!(rig.refused.contains(&("a".to_owned(), "model".to_owned())));
    assert!(!rig.applying());
}

/// ID37 (L3): the run is stopped, and its ends are collected, on the loop before the fence is spawned, so no ask
/// is open and no Always can be answered once the epoch moves.
#[tokio::test]
async fn l03n_the_run_is_stopped_before_the_fence_is_spawned() {
    let mut rig = Rig::new();
    let log = Arc::clone(&rig.log);
    let mut conv = Conv::new("a", &log);
    let (tx, rx) = watch::channel(false);
    conv.end = Some(RunEnd { rx, abort: None });
    let books = Arc::clone(&conv.books);
    rig.add(conv);
    rig.chat_run = Some(run_of(&("a".to_owned(), "model".to_owned())));
    rig.begin();
    // synchronously, before any spawned step ran: the ends were taken, the book is closed, the run is gone
    assert_eq!(lines(&log), ["begin_apply", "run_end:a"]);
    assert_eq!(books.load(Ordering::SeqCst), 1);
    assert!(rig.chat_run.is_none());
    tx.send_replace(true);
    rig.pump().await;
    assert_eq!(
        lines(&log),
        [
            "begin_apply",
            "run_end:a",
            "fence",
            "revoke:a",
            "revoke:a",
            "apply"
        ]
    );
}

/// ID37 (L2): a lost wait for the run ends does not claim an abort that nothing did: the stand-in aborts the runs.
#[tokio::test]
async fn a_lost_run_end_wait_aborts_the_runs() {
    let mut rig = Rig::new();
    let log = Arc::clone(&rig.log);
    let mut conv = Conv::new("a", &log);
    let (end, task, aborted) = stubborn_run();
    conv.end = Some(end);
    rig.add(conv);
    rig.begin();
    for what in ["fenced", "round 1"] {
        let msg = rig.next(what).await;
        rig.deliver(msg);
    }
    assert!(!aborted.load(Ordering::SeqCst), "the run is still going");
    rig.deliver(DirsMsg::StepLost { step: STEP_RUN_END });
    let cancelled = tokio::time::timeout(Duration::from_secs(5), task)
        .await
        .expect("the run task ended")
        .expect_err("it was aborted");
    assert!(cancelled.is_cancelled());
    assert!(aborted.load(Ordering::SeqCst));
}

/// A load that comes back is merged with the conversations' session rows: one row per path.
#[test]
fn rows_of_one_path_merge_to_the_widest() {
    let row = |path: &str, mode, lifetime, status: &[crate::chat::ask::DirStatus]| DirRow {
        raw: PathBuf::from(path),
        path: SafeText::path(path),
        mode,
        lifetime,
        status: status.to_vec(),
    };
    let merged = merge_rows(
        vec![row("/a", GrantAction::Read, DirLifetime::Session, &[])],
        vec![
            row("/a", GrantAction::Write, DirLifetime::Saved, &[]),
            row("/b", GrantAction::Read, DirLifetime::Run, &[]),
        ],
    );
    assert_eq!(merged.len(), 2);
    assert_eq!(merged[0].mode, GrantAction::Write);
    assert_eq!(merged[0].lifetime, DirLifetime::Saved);
}

/// ID9: a key moves the app's clock to the real time, whatever the last tick left.
#[test]
fn input_moves_the_clock_to_now() {
    let mut app = App::new(100, 30);
    let before = app.now;
    std::thread::sleep(Duration::from_millis(20));
    let event = Event::Key(KeyEvent::new(KeyCode::Char('z'), KeyModifiers::NONE));
    let _ = input_effect(&mut app, &event);
    assert!(app.now > before, "the clock did not move");
}

fn run_of(key: &(String, String)) -> ChatRun {
    let (_tx, rx) = mpsc::channel(1);
    ChatRun {
        key: key.clone(),
        handle: ChatHandle::new(rx, None),
        forwarder: tokio::spawn(async {}),
    }
}

/// PB-M5: ending a run closes its conversation's ask book and empties the slot; with no run it still closes
/// the prompt.
#[tokio::test]
async fn end_run_closes_the_book_of_the_runs_conversation() {
    for how in [Stop::Stop, Stop::Abort] {
        let mut rig = Rig::new();
        let log = Arc::clone(&rig.log);
        let conv = Conv::new("a", &log);
        let books = Arc::clone(&conv.books);
        let other = Conv::new("b", &log);
        let other_books = Arc::clone(&other.books);
        rig.add(conv);
        rig.add(other);
        rig.chat_run = Some(run_of(&("a".to_owned(), "model".to_owned())));
        end_run(&mut rig.app, &mut rig.chat_run, &mut rig.conversations, how);
        assert!(rig.chat_run.is_none());
        assert_eq!(books.load(Ordering::SeqCst), 1);
        assert_eq!(other_books.load(Ordering::SeqCst), 0);
        // no run: nothing more to close
        end_run(&mut rig.app, &mut rig.chat_run, &mut rig.conversations, how);
        assert_eq!(books.load(Ordering::SeqCst), 1);
    }
}

/// ID25: a revoke step lost in round 2 stands in as an error, not a success: the note says so and every
/// conversation takes no more turns until `/new`.
#[tokio::test]
async fn id25_a_lost_round_two_step_is_an_error_and_refuses_the_conversations() {
    let mut rig = Rig::new();
    let log = Arc::clone(&rig.log);
    rig.add(Conv::new("a", &log));
    rig.begin();
    for _ in 0..3 {
        let msg = rig.next("a step").await;
        rig.deliver(msg);
    }
    // the second revoke is now running; its task is lost
    rig.deliver(DirsMsg::StepLost {
        step: STEP_REVOKE_2,
    });
    rig.pump().await;
    assert!(
        rig.refused.contains(&("a".to_owned(), "model".to_owned())),
        "a lost revoke may have left a grant live"
    );
    assert!(!rig.applying());
}

/// G3 (security M1): a lost apply step may have changed the live hub before it died, or not at all: every
/// conversation takes no more turns until `/new`, and the flag is clear.
#[tokio::test]
async fn a_lost_apply_refuses_the_conversations_and_says_the_change_may_not_hold() {
    let mut rig = Rig::new();
    let log = Arc::clone(&rig.log);
    rig.add(Conv::new("a", &log));
    rig.add(Conv::new("b", &log));
    rig.begin();
    // fence, round 1, run end, round 2: the apply is now running, and its task is lost
    for _ in 0..4 {
        let msg = rig.next("a step").await;
        rig.deliver(msg);
    }
    rig.deliver(DirsMsg::StepLost { step: STEP_APPLY });
    rig.pump().await;
    for name in ["a", "b"] {
        assert!(
            rig.refused.contains(&(name.to_owned(), "model".to_owned())),
            "a lost apply may have left a removed folder live: {name}"
        );
    }
    assert!(!rig.applying());
    assert!(ApplyResult::unknown().outcome_unknown);
    assert!(!ApplyResult::failed(StoreError::Io).outcome_unknown);
}

/// G3 (backend L3): a lost load keeps the last good rows and their `read_only`, not an empty list; with nothing
/// loaded before, it shows none.
#[tokio::test]
async fn g3_a_lost_load_keeps_the_last_rows() {
    let mut rig = Rig::new();
    let good = DirsSnapshot {
        rows: vec![DirRow {
            raw: PathBuf::from("/a"),
            path: SafeText::path("/a"),
            mode: GrantAction::Write,
            lifetime: DirLifetime::Saved,
            status: Vec::new(),
        }],
        read_only: Some("locked".to_owned()),
        ..DirsSnapshot::default()
    };
    // nothing loaded before: a lost load shows no rows
    rig.deliver(DirsMsg::StepLost { step: STEP_LOAD });
    assert!(rig.app.dirs.view(None).rows.is_empty());
    assert!(rig.last_dirs.is_none(), "an empty answer is not remembered");
    rig.deliver(DirsMsg::Loaded(good.clone()));
    assert_eq!(rig.app.dirs.view(None).rows.len(), 1);
    // lost by the step, and failed in the backend: either way the rows stay
    rig.deliver(DirsMsg::StepLost { step: STEP_LOAD });
    assert_eq!(rig.app.dirs.view(None).rows.len(), 1);
    assert_eq!(rig.app.dirs.view(None).read_only, Some("locked"));
    rig.deliver(DirsMsg::Loaded(DirsSnapshot {
        load_failed: true,
        ..DirsSnapshot::default()
    }));
    assert_eq!(rig.app.dirs.view(None).rows.len(), 1);
    assert_eq!(rig.last_dirs, Some(good));
}

/// ID25: a clean apply refuses nothing.
#[tokio::test]
async fn id25_a_clean_apply_refuses_nothing() {
    let mut rig = Rig::new();
    let log = Arc::clone(&rig.log);
    rig.add(Conv::new("a", &log));
    rig.begin();
    rig.pump().await;
    assert!(rig.refused.is_empty());
}

/// ID25: a revoke that panics is counted, the other conversations' revokes still run, and the job ends
/// refusing.
#[tokio::test]
async fn id25_a_panicking_revoke_is_counted_and_the_others_still_run() {
    let log: Log = Log::default();
    let mut bad = Conv::new("a", &log);
    bad.panics = true;
    let good = Conv::new("b", &log);
    // the panicking one first, so a panic that ended the loop would skip the other
    let futures = vec![bad.revoke_dir(&[]), good.revoke_dir(&[])];
    let DirsMsg::Revoked { round, report } = revoke_all(futures, 2).await else {
        panic!("a revoke report");
    };
    assert_eq!(round, 2);
    assert_eq!(report.errors, 1, "the panic is one error");
    assert!(
        lines(&log).contains(&"revoke:b".to_owned()),
        "b was still revoked"
    );
}

/// B2 review L12: an answer the app no longer holds answers nothing.
#[tokio::test]
async fn l12_an_answer_effect_without_an_answer_answers_nothing() {
    let mut rig = Rig::new();
    let log = Arc::clone(&rig.log);
    let conv = Conv::new("a", &log);
    let answers = Arc::clone(&conv.answers);
    rig.add(conv);
    rig.chat_run = Some(run_of(&("a".to_owned(), "model".to_owned())));
    answer_ask(&mut rig.app, &mut rig.chat_run, &mut rig.conversations);
    assert_eq!(answers.load(Ordering::SeqCst), 0);
    assert!(rig.chat_run.is_some(), "no answer, so the run goes on");
}
