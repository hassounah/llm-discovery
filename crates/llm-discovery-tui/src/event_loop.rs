//! The one `select!` loop (TRD 3.7.5): terminal events, the bounded `AppMsg` channel and a 33 ms
//! tick. The screen is redrawn on a tick, and only when the state is dirty.

use std::collections::{HashMap, HashSet};
use std::io;
use std::time::Instant;

use crossterm::event::Event;
use futures_util::{Stream, StreamExt};
use ratatui::Terminal;
use ratatui::backend::Backend;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tokio::time::{MissedTickBehavior, interval};

use crate::app::{App, CopyPayload, Effect};
use crate::chat::ask::AskAnswer;
use crate::chat::state::ChatState;
use crate::chat::task::{ChatEnvelope, ChatMsg, forward as forward_chat};
use crate::chat::{
    ChatBackend, ChatHandle, Conversation, DISABLED_MESSAGE, DirsMsg, DisabledBackend, Rebound,
    TurnRequest, copy, key_choice,
};
use crate::clipboard::Toast;
use crate::forwarder::TICK;
use crate::msg::{CHANNEL_CAPACITY, Envelope};
use crate::session::StartError;
use crate::style::Styles;
use crate::ui;

/// A running scan, as far as the loop needs to know.
pub struct ScanHandle {
    /// Cancels the scan.
    pub cancel: Box<dyn Fn() + Send>,
}

/// Starts a scan: spawns whatever feeds `tx`, tagging every message with `generation`, and returns
/// how to cancel it. An `Err` is shown as the scan's failure.
pub type Starter<'a> =
    dyn FnMut(&App, mpsc::Sender<Envelope>, u64) -> Result<ScanHandle, StartError> + 'a;

/// What the loop asks of the outside world besides starting scans: the clipboard and the cache.
pub trait Hooks {
    /// Copies `payload` and says what happened.
    fn copy(&mut self, app: &App, payload: &CopyPayload) -> Toast;
    /// A scan ended, by finishing or failing. Remembers what should be remembered.
    fn scan_ended(&mut self, app: &mut App);
    /// The backend that answers chat turns. Without the `chat` feature, and in tests that do not care,
    /// it refuses to start one.
    fn chat(&self) -> &dyn ChatBackend {
        &DisabledBackend
    }
    /// An environment variable, for the chat's key choice (D34). Tests override it.
    fn env(&self, name: &str) -> Option<String> {
        std::env::var(name).ok()
    }
}

/// How many chat messages can wait for the loop.
pub const CHAT_CHANNEL_CAPACITY: usize = 64;

/// How many `/dirs` job messages can wait for the loop.
pub const DIRS_CHANNEL_CAPACITY: usize = 16;

mod dirs_job;

/// A running chat turn: the backend's handle, and the task that sanitizes and forwards its events.
struct ChatRun {
    /// The conversation the turn belongs to, so ending it can close that conversation's ask book.
    key: (String, String),
    handle: ChatHandle,
    forwarder: JoinHandle<()>,
}

/// How a run is ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Stop {
    /// Ask it to end and record how (Esc, retry, close, `/dirs`).
    Stop,
    /// Kill it (quit, clear).
    Abort,
}

/// The one way a run ends (PB-M5): its conversation's ask book is closed, so every open and later ask is denied
/// and nothing waits on a person; the run is stopped or aborted; and the app closes the prompt and marks every
/// open tool line stopped. Without a run it still closes the prompt, so a stale one cannot stay on screen.
fn end_run(app: &mut App, run: &mut Option<ChatRun>, conversations: &mut Conversations, how: Stop) {
    if let Some(run) = run.take() {
        if let Some(conversation) = conversations.get_mut(&run.key) {
            conversation.close_book();
        }
        match how {
            Stop::Stop => run.stop(),
            Stop::Abort => run.abort(),
        }
    }
    app.finalise_open();
}

/// `/tools`: flips the file tools for the open chat's model, says what happened, and refreshes the status
/// line. The conversation picks the change up at its next turn start (D369).
fn toggle_tools(app: &mut App, hooks: &dyn Hooks) {
    let Some(model) = app.chat_model.clone() else {
        return;
    };
    let outcome = hooks.chat().toggle_tools(&model);
    let running = app.chat.as_ref().is_some_and(ChatState::streaming);
    if let Some(note) = copy::toggled_note(&outcome, running) {
        app.push_chat_note(&note);
    }
    app.set_tools_state(hooks.chat().tools_state(&model));
}

/// Delivers the app's answer to the open ask, once. An answer the app no longer holds (the ask was finalised
/// between the key and now) answers nothing. `DenyAndStop` also ends the run, through the one wrapper (PB-M5).
fn answer_ask(app: &mut App, run: &mut Option<ChatRun>, conversations: &mut Conversations) {
    let Some((id, answer)) = app.take_ask_answer() else {
        return;
    };
    if let Some(conversation) = app.chat_key().and_then(|key| conversations.get_mut(key)) {
        conversation.answer(&id, answer);
    }
    if answer == AskAnswer::DenyAndStop {
        end_run(app, run, conversations, Stop::Stop);
    }
}

impl ChatRun {
    /// Esc, retry and close: the turn is asked to end and records how (D118), and its events are
    /// dropped from here on.
    fn stop(mut self) {
        self.handle.stop();
        self.forwarder.abort();
    }

    /// Quit and clear: the turn is asked to stop and then killed. Nothing it would record is kept.
    fn abort(mut self) {
        self.handle.stop();
        self.handle.abort();
        self.forwarder.abort();
    }
}

/// What a key, a paste or a focus event does to the app, as the one effect the loop acts on. The app's clock
/// is moved to the real time first, so after a stall the keys queued behind an ask get the time they arrived,
/// not the last tick's (ID9).
fn input_effect(app: &mut App, event: &Event) -> Effect {
    app.stamp(Instant::now());
    match event {
        Event::Key(key) => app.on_key(key),
        Event::Paste(text) => app.on_paste(text),
        Event::FocusGained => app.on_focus(),
        _ => Effect::None,
    }
}

/// The conversations of this run, by (origin, model id). A closed chat keeps its conversation, so
/// reopening it restores the session along with the transcript (D115). They live here and not in `App`,
/// which is plain data: a conversation holds a key and async handles.
type Conversations = HashMap<(String, String), Box<dyn Conversation>>;

/// What the transcript says when a rebind started a new conversation.
const RESTARTED_NOTE: &str =
    "this server changed since the last message; the conversation was restarted";

/// The chat was opened: works out the key once (D34, D128), then opens the conversation for the model
/// or reuses the one it has. A record or key that changed since (after a rescan) is rebound; the
/// session is kept unless the server's trust facts changed.
fn open_chat(app: &mut App, hooks: &dyn Hooks, conversations: &mut Conversations) {
    let (Some(model), Some(id)) = (app.chat_model.clone(), app.chat_key().cloned()) else {
        return;
    };
    let choice = key_choice::choose(&model, |name| hooks.env(name));
    app.set_chat_notice(choice.notice.as_deref());
    let key = choice.key.map(key_choice::ChatKey::into_string);
    match conversations.get_mut(&id) {
        Some(conversation) if conversation.matches(&model, key.as_deref()) => {}
        Some(conversation) => {
            if conversation.rebind(&model, key) == Rebound::Restarted {
                // The old transcript stays on screen, so say that the model no longer has it.
                app.push_chat_note(RESTARTED_NOTE);
            }
        }
        None => {
            conversations.insert(id, hooks.chat().open(&model, key));
        }
    }
    // after the rebind: a restart changes what the backend wants for the model (D368)
    app.set_tools_state(hooks.chat().tools_state(&model));
}

/// `/new`: the run is aborted and the chat starts a fresh session. A refused conversation (ID25) is dropped
/// whole, because its agent still holds the session grant a failed revoke left; the next turn builds a new
/// one with none.
fn clear_chat(
    app: &mut App,
    run: &mut Option<ChatRun>,
    conversations: &mut Conversations,
    refused: &mut HashSet<(String, String)>,
) {
    end_run(app, run, conversations, Stop::Abort);
    let Some(id) = app.chat_key().cloned() else {
        return;
    };
    if refused.remove(&id) {
        conversations.remove(&id);
    } else if let Some(conversation) = conversations.get_mut(&id) {
        conversation.clear();
    }
}

/// Starts the turn the chat state has asked for: the last message, sent again when `retry`. The old
/// turn, if any, stops first.
fn start_turn(
    app: &mut App,
    hooks: &dyn Hooks,
    tx: &mpsc::Sender<ChatEnvelope>,
    run: &mut Option<ChatRun>,
    conversations: &mut Conversations,
    refused: &HashSet<(String, String)>,
    retry: bool,
) {
    end_run(app, run, conversations, Stop::Stop);
    let (Some(id), Some(text)) = (
        app.chat_key().cloned(),
        app.chat_last_user().map(str::to_owned),
    ) else {
        return;
    };
    if refused.contains(&id) {
        app.chat_start_failed(copy::REFUSED_AFTER_FOLDER_CHANGE);
        return;
    }
    if !conversations.contains_key(&id) {
        open_chat(app, hooks, conversations);
    }
    let Some(conversation) = conversations.get_mut(&id) else {
        return;
    };
    let turn = if retry {
        TurnRequest::Retry { text }
    } else {
        TurnRequest::Send(text)
    };
    match conversation.start(turn) {
        Ok(mut handle) => {
            let events = handle.take_events();
            let forwarder = tokio::spawn(forward_chat(app.chat_generation(), events, tx.clone()));
            *run = Some(ChatRun {
                key: id,
                handle,
                forwarder,
            });
        }
        Err(reason) => app.chat_start_failed(&reason),
    }
    // the agent was built (or not) for this turn: a window too small for the tools turns them off now
    if let Some(model) = app.chat_model.clone() {
        app.set_tools_state(hooks.chat().tools_state(&model));
    }
}

/// Hooks that do nothing: a copy fails with a toast, and nothing is remembered.
#[cfg(test)]
pub struct NoHooks;

#[cfg(test)]
impl Hooks for NoHooks {
    fn copy(&mut self, _: &App, _: &CopyPayload) -> Toast {
        Toast {
            text: "copy is not available".to_owned(),
            sticky: false,
        }
    }

    fn scan_ended(&mut self, _: &mut App) {}
}

/// What the loop did, for tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stats {
    /// How many times the screen was drawn.
    pub draws: u64,
}

/// Runs until the user quits, the event stream ends, or reading it fails. Any running scan is
/// cancelled on the way out.
///
/// # Errors
///
/// Returns terminal I/O errors.
#[cfg(test)]
pub async fn run<B, E>(
    terminal: &mut Terminal<B>,
    app: &mut App,
    styles: Styles,
    events: E,
    start: &mut Starter<'_>,
    auto_start: bool,
) -> io::Result<Stats>
where
    B: Backend,
    B::Error: std::error::Error + Send + Sync + 'static,
    E: Stream<Item = io::Result<Event>> + Unpin,
{
    run_with(
        terminal,
        app,
        styles,
        events,
        start,
        &mut NoHooks,
        auto_start,
    )
    .await
}

/// `run` with `hooks` for the copy key and for what a finished scan leaves behind.
///
/// # Errors
///
/// Returns terminal I/O errors.
pub async fn run_with<B, E>(
    terminal: &mut Terminal<B>,
    app: &mut App,
    styles: Styles,
    mut events: E,
    start: &mut Starter<'_>,
    hooks: &mut dyn Hooks,
    auto_start: bool,
) -> io::Result<Stats>
where
    B: Backend,
    B::Error: std::error::Error + Send + Sync + 'static,
    E: Stream<Item = io::Result<Event>> + Unpin,
{
    let (tx, mut rx) = mpsc::channel(CHANNEL_CAPACITY);
    let mut tick = interval(TICK);
    tick.set_missed_tick_behavior(MissedTickBehavior::Delay);
    let (chat_tx, mut chat_rx) = mpsc::channel(CHAT_CHANNEL_CAPACITY);
    let (dirs_tx, mut dirs_rx) = mpsc::channel::<DirsMsg>(DIRS_CHANNEL_CAPACITY);
    let mut dirs_job: Option<dirs_job::DirsJob> = None;
    // Conversations that take no more turns until `/new`, after a revoke failed (ID25).
    let mut refused: HashSet<(String, String)> = HashSet::new();
    let mut chat_run: Option<ChatRun> = None;
    let mut last_dirs: Option<crate::chat::DirsSnapshot> = None;
    let mut conversations = Conversations::new();
    let mut handle: Option<ScanHandle> = None;
    let mut stats = Stats { draws: 0 };
    // What the `/dirs` work borrows from the loop for one call.
    macro_rules! dirs_cx {
        () => {
            dirs_job::Ctx {
                refused: &mut refused,
                last_dirs: &mut last_dirs,
                app: &mut *app,
                backend: hooks.chat(),
                conversations: &mut conversations,
                chat_run: &mut chat_run,
                tx: &dirs_tx,
            }
        };
    }
    if auto_start && app.request_start() == Effect::StartScan {
        begin(app, start, &tx, &mut handle);
    }
    loop {
        tokio::select! {
            event = events.next() => match event {
                None => break,
                Some(Err(e)) => {
                    return finish(app, handle, chat_run, &mut conversations, Err(e));
                }
                Some(Ok(event @ (Event::Key(_) | Event::Paste(_) | Event::FocusGained))) => {
                    let had_run = chat_run.is_some();
                    match input_effect(app, &event) {
                    Effect::Quit => break,
                    Effect::OpenChat if !hooks.chat().available() => {
                        app.chat_unavailable(DISABLED_MESSAGE);
                    }
                    Effect::OpenChat => {
                        open_chat(app, &*hooks, &mut conversations);
                        // the rows also say whether the store is read only, so the Always prompt can say so before
                        // /dirs was ever opened
                        dirs_job::load(&mut dirs_cx!());
                        dirs_job::take_notes(&mut dirs_cx!());
                    }
                    effect @ (Effect::SendChat | Effect::RetryChat) => {
                        start_turn(
                            app,
                            &*hooks,
                            &chat_tx,
                            &mut chat_run,
                            &mut conversations,
                            &refused,
                            effect == Effect::RetryChat,
                        );
                    }
                    Effect::CancelChat | Effect::CloseChat => {
                        end_run(app, &mut chat_run, &mut conversations, Stop::Stop);
                    }
                    Effect::ClearChat => {
                        clear_chat(app, &mut chat_run, &mut conversations, &mut refused);
                    }
                    Effect::ToggleReasoning => {}
                    Effect::AnswerAsk => {
                        answer_ask(app, &mut chat_run, &mut conversations);
                    }
                    Effect::ToggleTools => toggle_tools(app, &*hooks),
                    Effect::LoadDirs => dirs_job::load(&mut dirs_cx!()),
                    Effect::PreviewDirs => {
                        // the first `s` only looks: the staged edits stay until the apply takes them (ID24)
                        let edits = app.dir_edits().to_vec();
                        let next = dirs_job::preview(&mut dirs_cx!(), &edits);
                        if next == Effect::ApplyDirs {
                            let edits = app.take_dir_edits();
                            dirs_job::begin(&mut dirs_job, edits, &mut dirs_cx!());
                        }
                    }
                    Effect::ApplyDirs => {
                        let edits = app.take_dir_edits();
                        dirs_job::begin(&mut dirs_job, edits, &mut dirs_cx!());
                    }
                    Effect::StartScan => begin(app, start, &tx, &mut handle),
                    Effect::CancelScan => {
                        if let Some(h) = &handle {
                            (h.cancel)();
                        }
                    }
                    Effect::Copy => match app.copy_payload() {
                        Ok(payload) => {
                            let toast = hooks.copy(app, &payload);
                            app.set_toast(&toast, Instant::now());
                        }
                        Err(message) => app.set_toast(
                            &Toast { text: message.to_owned(), sticky: false },
                            Instant::now(),
                        ),
                    },
                    Effect::None => {}
                    }
                    // a run that this key ended (Esc, close, /new, deny and stop): the notes its tools made show
                    // now, not at the next open or apply (ID37, M1)
                    if had_run && chat_run.is_none() {
                        dirs_job::take_notes(&mut dirs_cx!());
                    }
                }
                Some(Ok(Event::Resize(width, height))) => {
                    app.stamp(Instant::now());
                    app.resize(width, height);
                }
                Some(Ok(_)) => {}
            },
            Some(envelope) = rx.recv() => {
                let was_scanning = app.scanning();
                app.on_msg(envelope);
                if !app.scanning() {
                    handle = None;
                    if was_scanning {
                        hooks.scan_ended(app);
                    }
                }
            }
            Some(envelope) = chat_rx.recv() => {
                // an ask is armed from the time it arrived, not from the last tick (ID9)
                app.stamp(Instant::now());
                // the turn ended (done, stopped or failed): the notes the tools made during it show now, not at
                // the next reopen (ID37, M1)
                let ended = matches!(envelope.msg, ChatMsg::Done { .. } | ChatMsg::Error(_));
                app.on_chat_msg(envelope);
                if ended {
                    dirs_job::take_notes(&mut dirs_cx!());
                }
            }
            Some(msg) = dirs_rx.recv() => {
                dirs_job::on_msg(&mut dirs_job, msg, &mut dirs_cx!());
            }
            _ = tick.tick() => {
                app.chat_tick(Instant::now());
                app.expire_toast(app.now);
                if app.dirty {
                    terminal
                        .draw(|frame| ui::draw(frame, app, &styles))
                        .map_err(io::Error::other)?;
                    // only now is the frame on the screen: a prompt in it starts its quiet period here, never
                    // before a draw that may have blocked (ID23)
                    app.note_frame_shown(Instant::now());
                    app.dirty = false;
                    stats.draws += 1;
                }
            }
        }
    }
    finish(app, handle, chat_run, &mut conversations, Ok(stats))
}

/// Starts a scan as the next generation.
fn begin(
    app: &mut App,
    start: &mut Starter<'_>,
    tx: &mpsc::Sender<Envelope>,
    handle: &mut Option<ScanHandle>,
) {
    let generation = app.next_generation();
    match start(app, tx.clone(), generation) {
        Ok(h) => {
            app.scan_started(generation);
            *handle = Some(h);
        }
        Err(e) => app.scan_failed(&e.code, &e.message),
    }
}

/// Leaving the loop: stops the scan and the chat turn.
fn finish(
    app: &mut App,
    handle: Option<ScanHandle>,
    mut chat_run: Option<ChatRun>,
    conversations: &mut Conversations,
    result: io::Result<Stats>,
) -> io::Result<Stats> {
    if let Some(h) = handle {
        (h.cancel)();
    }
    end_run(app, &mut chat_run, conversations, Stop::Abort);
    result
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    use llm_discovery::ScanEvent;
    use ratatui::backend::TestBackend;

    use super::*;
    use crate::app::ScanState;
    use crate::forwarder::forward;
    use crate::style::ColorMode;

    fn key(c: char) -> Event {
        Event::Key(KeyEvent::new(KeyCode::Char(c), KeyModifiers::NONE))
    }

    fn feed(rx: mpsc::UnboundedReceiver<Event>) -> impl Stream<Item = io::Result<Event>> + Unpin {
        Box::pin(futures_util::stream::unfold(rx, |mut rx| async move {
            rx.recv().await.map(|e| (Ok(e), rx))
        }))
    }

    fn no_scan() -> impl FnMut(&App, mpsc::Sender<Envelope>, u64) -> Result<ScanHandle, StartError>
    {
        |_, _, _| {
            Err(StartError {
                code: "start".to_owned(),
                message: "not wired".to_owned(),
            })
        }
    }

    #[tokio::test]
    async fn redraws_only_when_dirty() {
        let (tx, rx) = mpsc::unbounded_channel();
        let mut terminal = Terminal::new(TestBackend::new(100, 30)).expect("terminal");
        let mut app = App::new(100, 30);
        let driver = tokio::spawn(async move {
            // Idle for several ticks: only the initial draw happens.
            tokio::time::sleep(Duration::from_millis(250)).await;
            tx.send(Event::Resize(100, 30)).expect("send");
            tokio::time::sleep(Duration::from_millis(250)).await;
            tx.send(key('z')).expect("send"); // unbound: no change
            tokio::time::sleep(Duration::from_millis(150)).await;
            tx.send(key('q')).expect("send");
        });
        let mut starter = no_scan();
        let stats = run(
            &mut terminal,
            &mut app,
            Styles::new(ColorMode::Plain),
            feed(rx),
            &mut starter,
            false,
        )
        .await
        .expect("run");
        driver.await.expect("driver");
        assert_eq!(stats.draws, 2, "initial draw and the resize, nothing else");
    }

    #[tokio::test]
    async fn ctrl_c_quits_from_edit_mode() {
        let (tx, rx) = mpsc::unbounded_channel();
        tx.send(key('e')).expect("send");
        tx.send(Event::Key(KeyEvent::new(
            KeyCode::Char('c'),
            KeyModifiers::CONTROL,
        )))
        .expect("send");
        let mut terminal = Terminal::new(TestBackend::new(100, 30)).expect("terminal");
        let mut app = App::new(100, 30);
        let mut starter = no_scan();
        tokio::time::timeout(
            Duration::from_secs(5),
            run(
                &mut terminal,
                &mut app,
                Styles::new(ColorMode::Plain),
                feed(rx),
                &mut starter,
                false,
            ),
        )
        .await
        .expect("quits")
        .expect("run");
    }

    #[tokio::test]
    async fn auto_start_begins_a_scan_before_any_key_and_respects_the_checks() {
        for (providers_on, want_started) in [(true, true), (false, false)] {
            let (tx, rx) = mpsc::unbounded_channel();
            tx.send(key('q')).expect("send");
            let started = Arc::new(AtomicBool::new(false));
            let flag = Arc::clone(&started);
            let mut starter = move |_: &App, _: mpsc::Sender<Envelope>, generation: u64| {
                assert_eq!(generation, 1);
                flag.store(true, Ordering::SeqCst);
                Ok(ScanHandle {
                    cancel: Box::new(|| {}),
                })
            };
            let mut terminal = Terminal::new(TestBackend::new(100, 30)).expect("terminal");
            let mut app = App::new(100, 30);
            if !providers_on {
                app.select_providers(&[]);
            }
            let looped = run(
                &mut terminal,
                &mut app,
                Styles::new(ColorMode::Plain),
                feed(rx),
                &mut starter,
                true,
            );
            tokio::time::timeout(Duration::from_secs(30), looped)
                .await
                .expect("the loop ended within 30 s")
                .expect("run");
            assert_eq!(started.load(Ordering::SeqCst), want_started);
            assert_eq!(app.scanning(), want_started);
            if !want_started {
                assert_eq!(app.status.as_deref(), Some("select at least one provider"));
            }
        }
    }

    #[tokio::test]
    async fn a_failed_start_is_shown_and_the_loop_keeps_running() {
        let (tx, rx) = mpsc::unbounded_channel();
        tx.send(key('s')).expect("send");
        tx.send(key('q')).expect("send");
        let mut terminal = Terminal::new(TestBackend::new(100, 30)).expect("terminal");
        let mut app = App::new(100, 30);
        let mut starter = no_scan();
        run(
            &mut terminal,
            &mut app,
            Styles::new(ColorMode::Plain),
            feed(rx),
            &mut starter,
            false,
        )
        .await
        .expect("run");
        assert!(matches!(&app.scan, ScanState::Failed(m) if m == "error[start]: not wired"));
    }

    #[tokio::test]
    async fn a_scan_flows_from_the_forwarder_to_the_state_and_is_cancelled_on_quit() {
        let (tx, rx) = mpsc::unbounded_channel();
        let cancelled = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&cancelled);
        let mut starter = move |_: &App, msgs: mpsc::Sender<Envelope>, generation: u64| {
            let (src_tx, src_rx) = mpsc::channel::<ScanEvent>(16);
            let lines: Vec<ScanEvent> = include_str!("test_data/minimal.ndjson")
                .lines()
                .map(|l| serde_json::from_str(l).expect(l))
                .collect();
            tokio::spawn(async move {
                for ev in lines {
                    if src_tx.send(ev).await.is_err() {
                        return;
                    }
                }
            });
            tokio::spawn(forward(src_rx, msgs, TICK, generation));
            let flag = Arc::clone(&flag);
            Ok(ScanHandle {
                cancel: Box::new(move || flag.store(true, Ordering::SeqCst)),
            })
        };
        let driver = tokio::spawn(async move {
            tx.send(key('s')).expect("send");
            tokio::time::sleep(Duration::from_millis(600)).await;
            tx.send(key('q')).expect("send");
        });
        let mut terminal = Terminal::new(TestBackend::new(100, 30)).expect("terminal");
        let mut app = App::new(100, 30);
        run(
            &mut terminal,
            &mut app,
            Styles::new(ColorMode::Plain),
            feed(rx),
            &mut starter,
            false,
        )
        .await
        .expect("run");
        driver.await.expect("driver");
        assert!(
            matches!(&app.scan, ScanState::Done(s) if s.scan_id == "s1"),
            "{:?}",
            app.scan
        );
        assert_eq!(app.warnings.len(), 1);
        assert!(
            !cancelled.load(Ordering::SeqCst),
            "a finished scan has nothing left to cancel"
        );
    }

    /// Hooks that record what the loop asked of them.
    #[derive(Default)]
    struct Recorder {
        copied: Vec<String>,
        ended: u32,
    }

    impl Hooks for Recorder {
        fn copy(&mut self, _: &App, payload: &CopyPayload) -> Toast {
            self.copied.push(payload.label.clone());
            Toast {
                text: format!("Copied {} (1 B) to clipboard", payload.label),
                sticky: false,
            }
        }

        fn scan_ended(&mut self, _: &mut App) {
            self.ended += 1;
        }
    }

    #[tokio::test]
    async fn the_copy_key_reaches_the_hook_and_its_toast_is_shown() {
        use crate::app::SelectionKey;

        let (tx, rx) = mpsc::unbounded_channel();
        let driver = tokio::spawn(async move {
            tx.send(key('c')).expect("send");
            tokio::time::sleep(Duration::from_millis(100)).await;
            tx.send(key('q')).expect("send");
        });
        let mut terminal = Terminal::new(TestBackend::new(100, 30)).expect("terminal");
        let mut app = App::new(100, 30);
        // Nothing selected: refused with a toast, and the hook is not called.
        let mut hooks = Recorder::default();
        let mut starter = no_scan();
        let looped = run_with(
            &mut terminal,
            &mut app,
            Styles::new(ColorMode::Plain),
            feed(rx),
            &mut starter,
            &mut hooks,
            false,
        );
        tokio::time::timeout(Duration::from_secs(30), looped)
            .await
            .expect("the loop ended within 30 s")
            .expect("run");
        driver.await.expect("driver");
        assert!(hooks.copied.is_empty());
        assert_eq!(app.status.as_deref(), Some(crate::view::COPY_NOTHING));

        // With a model selected, the hook gets its id.
        let ep = serde_json::json!({
            "base_url": "http://10.0.0.5:11434", "host": {"ip": "10.0.0.5"}, "port": 11434,
            "provider": "ollama", "provider_name": "Ollama",
            "identification": {"confidence": "confirmed"}, "auth": "not_required",
            "tls": {"kind": "none"}, "source": "target"});
        let found: ScanEvent = serde_json::from_value(serde_json::json!({
            "event": "model_found", "model": {"schema_version": 1, "endpoint": ep,
            "card": {"id": "llama3", "load_state": "unknown", "enriched": false}}}))
        .expect("event");
        app.scan_started(1);
        app.on_msg(Envelope {
            generation: 1,
            msg: crate::msg::AppMsg::Event(Box::new(found)),
        });
        app.selection = Some(SelectionKey::Model(
            "http://10.0.0.5:11434".to_owned(),
            "llama3".to_owned(),
        ));
        let (tx, rx) = mpsc::unbounded_channel();
        tx.send(key('c')).expect("send");
        tx.send(key('q')).expect("send");
        let looped = run_with(
            &mut terminal,
            &mut app,
            Styles::new(ColorMode::Plain),
            feed(rx),
            &mut starter,
            &mut hooks,
            false,
        );
        tokio::time::timeout(Duration::from_secs(30), looped)
            .await
            .expect("the loop ended within 30 s")
            .expect("run");
        assert_eq!(hooks.copied, ["llama3"]);
        assert_eq!(
            app.status.as_deref(),
            Some("Copied llama3 (1 B) to clipboard")
        );
    }

    #[tokio::test]
    async fn the_scan_ended_hook_runs_once_when_a_scan_finishes() {
        let (tx, rx) = mpsc::unbounded_channel();
        let mut starter = |_: &App, out: mpsc::Sender<Envelope>, generation: u64| {
            let events = vec![
                serde_json::json!({"event": "started", "scan_id": "s1", "targets": ["10.0.0.0/24"],
                    "hosts": 1, "ports": [1], "capabilities": ["identify"],
                    "permits": {"connect": 1, "http": 1}}),
                serde_json::json!({"event": "finished", "scan_id": "s1", "duration_ms": 1,
                    "hosts": 1, "ports_probed": 1, "ports_open": 0, "endpoints": 0,
                    "endpoints_auth_required": 0, "endpoints_tls_failed": 0, "models": 0,
                    "warnings": 0, "cancelled": false, "deadline_exceeded": false,
                    "permits": {"connect": 1, "http": 1}}),
            ];
            tokio::spawn(async move {
                for e in events {
                    let ev: ScanEvent = serde_json::from_value(e).expect("event");
                    let msg = crate::msg::AppMsg::Event(Box::new(ev));
                    let _ = out.send(Envelope { generation, msg }).await;
                }
            });
            Ok(ScanHandle {
                cancel: Box::new(|| {}),
            })
        };
        let driver = tokio::spawn(async move {
            tx.send(key('s')).expect("send");
            tokio::time::sleep(Duration::from_millis(400)).await;
            tx.send(key('q')).expect("send");
        });
        let mut terminal = Terminal::new(TestBackend::new(100, 30)).expect("terminal");
        let mut app = App::new(100, 30);
        let mut hooks = Recorder::default();
        let looped = run_with(
            &mut terminal,
            &mut app,
            Styles::new(ColorMode::Plain),
            feed(rx),
            &mut starter,
            &mut hooks,
            false,
        );
        tokio::time::timeout(Duration::from_secs(30), looped)
            .await
            .expect("the loop ended within 30 s")
            .expect("run");
        driver.await.expect("driver");
        assert_eq!(hooks.ended, 1);
    }

    #[tokio::test]
    async fn quitting_cancels_a_running_scan() {
        let (tx, rx) = mpsc::unbounded_channel();
        tx.send(key('s')).expect("send");
        tx.send(key('q')).expect("send");
        let cancelled = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&cancelled);
        let mut starter = move |_: &App, _: mpsc::Sender<Envelope>, _: u64| {
            let flag = Arc::clone(&flag);
            Ok(ScanHandle {
                cancel: Box::new(move || flag.store(true, Ordering::SeqCst)),
            })
        };
        let mut terminal = Terminal::new(TestBackend::new(100, 30)).expect("terminal");
        let mut app = App::new(100, 30);
        let looped = run(
            &mut terminal,
            &mut app,
            Styles::new(ColorMode::Plain),
            feed(rx),
            &mut starter,
            false,
        );
        tokio::time::timeout(Duration::from_secs(30), looped)
            .await
            .expect("the loop ended within 30 s")
            .expect("run");
        assert!(cancelled.load(Ordering::SeqCst));
    }
}

#[cfg(test)]
mod chat_tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    use llm_discovery::DiscoveredModel;
    use ratatui::backend::TestBackend;

    use super::*;
    use crate::chat::ask::{OffReason, ToolsState, ToolsToggle};
    use crate::chat::task::RawEvent;
    use crate::style::ColorMode;
    use crate::test_results::found;

    /// Counts a turn's task going away, however it ends.
    struct Guard(Arc<Counts>);

    impl Drop for Guard {
        fn drop(&mut self) {
            self.0.ended.fetch_add(1, Ordering::SeqCst);
        }
    }

    /// What the scripted backend saw.
    #[derive(Default)]
    struct Counts {
        opens: AtomicUsize,
        starts: AtomicUsize,
        ended: AtomicUsize,
        stops: AtomicUsize,
        clears: AtomicUsize,
        rebinds: AtomicUsize,
        requests: std::sync::Mutex<Vec<TurnRequest>>,
        /// What `matches` answers.
        matching: std::sync::atomic::AtomicBool,
        /// Whether `rebind` restarts the conversation.
        restarting: std::sync::atomic::AtomicBool,
        /// Whether the `/dirs` rows never arrive (a folder that is slow to canonicalise).
        slow_dirs: std::sync::atomic::AtomicBool,
        /// Whether the tools hold a note for the user.
        has_note: std::sync::atomic::AtomicBool,
        /// Whether a turn makes the tools hold a note and then ends.
        note_during_turn: std::sync::atomic::AtomicBool,
        /// Whether a turn makes the tools hold a note and then keeps running until it is stopped.
        note_and_hold: std::sync::atomic::AtomicBool,
        /// How many times `toggle_tools` was called.
        toggles: AtomicUsize,
        /// The model ids `toggle_tools` was called with.
        toggled: std::sync::Mutex<Vec<String>>,
        /// Whether the model's window is too small for the tools once a turn has started (TE03).
        window_after_start: std::sync::atomic::AtomicBool,
        /// Whether a turn's text is `/tools` (TH01).
        say_tools: std::sync::atomic::AtomicBool,
        /// Whether the model's card reports Tools (the toggle then turns off first).
        reported_card: std::sync::atomic::AtomicBool,
    }

    /// A backend whose conversations start a task that says "partial" and then waits to be stopped.
    struct Scripted(Arc<Counts>);

    impl Scripted {
        fn new() -> Self {
            let counts = Counts::default();
            counts.matching.store(true, Ordering::SeqCst);
            Self(Arc::new(counts))
        }
    }

    impl ChatBackend for Scripted {
        fn open(&self, _: &DiscoveredModel, _: Option<String>) -> Box<dyn Conversation> {
            self.0.opens.fetch_add(1, Ordering::SeqCst);
            Box::new(ScriptedChat(Arc::clone(&self.0)))
        }

        fn tools_state(&self, _: &DiscoveredModel) -> ToolsState {
            if self.0.toggles.load(Ordering::SeqCst) == 0 {
                return ToolsState::Off(OffReason::Flag);
            }
            if self.0.window_after_start.load(Ordering::SeqCst)
                && self.0.starts.load(Ordering::SeqCst) > 0
            {
                return ToolsState::Off(OffReason::Window { tokens: 2048 });
            }
            ToolsState::OnByUser {
                folders: 2,
                manage: true,
            }
        }

        fn toggle_tools(&self, model: &DiscoveredModel) -> ToolsToggle {
            self.0
                .toggled
                .lock()
                .expect("lock")
                .push(model.card.id.to_string());
            let before = self.0.toggles.fetch_add(1, Ordering::SeqCst);
            if self.0.reported_card.load(Ordering::SeqCst) {
                // a card that reports Tools: off first, then on again (H2)
                return if before.is_multiple_of(2) {
                    ToolsToggle::TurnedOff
                } else {
                    ToolsToggle::TurnedOnAgain
                };
            }
            ToolsToggle::TurnedOn
        }

        fn take_notes(&self) -> crate::chat::BoxFut<Vec<String>> {
            let note = self
                .0
                .has_note
                .swap(false, Ordering::SeqCst)
                .then(|| "the same folder was given twice and merged".to_owned());
            Box::pin(std::future::ready(note.into_iter().collect()))
        }

        fn dirs(&self) -> Option<crate::chat::DirsFuture> {
            if self.0.slow_dirs.load(Ordering::SeqCst) {
                return Some(Box::pin(std::future::pending()));
            }
            Some(Box::pin(async {
                crate::chat::DirsSnapshot {
                    read_only: Some("a newer version wrote it".to_owned()),
                    ..crate::chat::DirsSnapshot::default()
                }
            }))
        }
    }

    struct ScriptedChat(Arc<Counts>);

    impl Conversation for ScriptedChat {
        fn start(&mut self, turn: TurnRequest) -> Result<ChatHandle, String> {
            self.0.starts.fetch_add(1, Ordering::SeqCst);
            self.0.requests.lock().expect("lock").push(turn);
            let (tx, rx) = mpsc::channel(8);
            let guard = Guard(Arc::clone(&self.0));
            let stopped = Arc::new(tokio::sync::Notify::new());
            let wait = Arc::clone(&stopped);
            let counts_in = Arc::clone(&self.0);
            let task = tokio::spawn(async move {
                let _guard = guard;
                let said = if counts_in.say_tools.load(Ordering::SeqCst) {
                    "/tools"
                } else {
                    "partial"
                };
                let _ = tx.send(RawEvent::Text(said.into())).await;
                if counts_in.note_and_hold.load(Ordering::SeqCst) {
                    counts_in.has_note.store(true, Ordering::SeqCst);
                }
                if counts_in.note_during_turn.load(Ordering::SeqCst) {
                    // the hub gets a note while the turn runs, and the turn ends
                    counts_in.has_note.store(true, Ordering::SeqCst);
                    let done = RawEvent::Done {
                        stop: crate::chat::task::RawStop::Completed,
                        usage: None,
                    };
                    let _ = tx.send(done).await;
                    return;
                }
                tokio::select! {
                    () = tokio::time::sleep(Duration::from_secs(3600)) => {}
                    () = wait.notified() => {}
                }
            });
            let counts = Arc::clone(&self.0);
            Ok(ChatHandle::with_stop(
                rx,
                Box::new(move || {
                    counts.stops.fetch_add(1, Ordering::SeqCst);
                    stopped.notify_one();
                }),
                Some(task.abort_handle()),
            ))
        }

        fn clear(&mut self) {
            self.0.clears.fetch_add(1, Ordering::SeqCst);
        }

        fn matches(&self, _: &DiscoveredModel, _: Option<&str>) -> bool {
            self.0.matching.load(Ordering::SeqCst)
        }

        fn rebind(&mut self, _: &DiscoveredModel, _: Option<String>) -> Rebound {
            self.0.rebinds.fetch_add(1, Ordering::SeqCst);
            if self.0.restarting.load(Ordering::SeqCst) {
                // a restart forgets the user's opt-in, as the real backend does
                self.0.toggles.store(0, Ordering::SeqCst);
                Rebound::Restarted
            } else {
                Rebound::Kept
            }
        }
    }

    struct ChatHooks(Scripted);

    impl Hooks for ChatHooks {
        fn copy(&mut self, _: &App, _: &CopyPayload) -> Toast {
            Toast {
                text: String::new(),
                sticky: false,
            }
        }

        fn scan_ended(&mut self, _: &mut App) {}

        fn chat(&self) -> &dyn ChatBackend {
            &self.0
        }

        fn env(&self, _: &str) -> Option<String> {
            None
        }
    }

    fn press(code: KeyCode, mods: KeyModifiers) -> Event {
        Event::Key(KeyEvent::new(code, mods))
    }

    fn plain(code: KeyCode) -> Event {
        press(code, KeyModifiers::NONE)
    }

    /// Plays `keys` (a pause after each) into a loop over the found app, then returns the hooks.
    async fn play(keys: Vec<Event>) -> ChatHooks {
        let mut hooks = ChatHooks(Scripted::new());
        play_with(&mut hooks, keys).await;
        hooks
    }

    /// Plays `keys` into a loop over the found app with `hooks`, and returns the app as it ended.
    async fn play_with(hooks: &mut dyn Hooks, keys: Vec<Event>) -> App {
        let (tx, rx) = mpsc::unbounded_channel();
        let driver = tokio::spawn(async move {
            for k in keys {
                tx.send(k).expect("send");
                tokio::time::sleep(Duration::from_millis(80)).await;
            }
        });
        let mut app = found(100, 30);
        app.focus = crate::app::Focus::Results;
        let mut terminal = Terminal::new(TestBackend::new(100, 30)).expect("terminal");
        let mut starter = |_: &App, _: mpsc::Sender<Envelope>, _: u64| {
            Err(StartError {
                code: "start".to_owned(),
                message: "not wired".to_owned(),
            })
        };
        let looped = run_with(
            &mut terminal,
            &mut app,
            Styles::new(ColorMode::Plain),
            Box::pin(futures_util::stream::unfold(rx, |mut rx| async move {
                rx.recv().await.map(|e| (Ok(e), rx))
            })),
            &mut starter,
            hooks,
            false,
        );
        // a deadlock fails here, by name, and does not hang the whole run
        tokio::time::timeout(Duration::from_secs(30), looped)
            .await
            .expect("the loop ended within 30 s")
            .expect("run");
        driver.abort();
        tokio::time::sleep(Duration::from_millis(50)).await;
        app
    }

    /// Down, Down, Enter opens the first model's chat; then "hi" and Enter send it.
    fn open_and_send() -> Vec<Event> {
        vec![
            plain(KeyCode::Down),
            plain(KeyCode::Down),
            plain(KeyCode::Enter),
            plain(KeyCode::Char('h')),
            plain(KeyCode::Char('i')),
            plain(KeyCode::Enter),
        ]
    }

    #[tokio::test]
    async fn ctrl_c_mid_stream_quits_and_aborts_the_chat_task() {
        let mut keys = open_and_send();
        keys.push(press(KeyCode::Char('c'), KeyModifiers::CONTROL));
        let hooks = play(keys).await;
        assert_eq!(hooks.0.0.starts.load(Ordering::SeqCst), 1);
        assert_eq!(
            hooks.0.0.ended.load(Ordering::SeqCst),
            1,
            "the task is gone"
        );
    }

    /// `/tools` and Enter, typed.
    fn type_tools() -> Vec<Event> {
        let mut keys: Vec<Event> = "/tools".chars().map(|c| plain(KeyCode::Char(c))).collect();
        keys.push(plain(KeyCode::Enter));
        keys
    }

    fn open_chat_keys() -> Vec<Event> {
        vec![
            plain(KeyCode::Down),
            plain(KeyCode::Down),
            plain(KeyCode::Enter),
        ]
    }

    fn shown_entries(app: &App) -> String {
        format!("{:?}", app.chat.as_ref().expect("open").entries())
    }

    /// TE01: `/tools` calls the backend once, adds one note and sets the state; with no chat open the handler
    /// does nothing.
    #[tokio::test]
    async fn te01_the_toggle_calls_the_backend_once_and_says_so() {
        let mut hooks = ChatHooks(Scripted::new());
        let mut keys = open_chat_keys();
        keys.extend(type_tools());
        keys.push(plain(KeyCode::Char('x')));
        let app = play_with(&mut hooks, keys).await;
        assert_eq!(hooks.0.0.toggles.load(Ordering::SeqCst), 1);
        let chat_model = app.chat_model.as_ref().expect("a chat model");
        assert_eq!(
            *hooks.0.0.toggled.lock().expect("lock"),
            vec![chat_model.card.id.to_string()],
            "called with the chat's model"
        );
        let note = copy::toggled_note(&ToolsToggle::TurnedOn, false).expect("a note");
        let shown = shown_entries(&app);
        assert_eq!(shown.matches(&note).count(), 1, "{shown}");
        assert_eq!(
            app.chat.as_ref().expect("open").tools_state(),
            &ToolsState::OnByUser {
                folders: 2,
                manage: true
            }
        );

        let hooks = ChatHooks(Scripted::new());
        let mut app = found(100, 30);
        toggle_tools(&mut app, &hooks);
        assert_eq!(
            hooks.0.0.toggles.load(Ordering::SeqCst),
            0,
            "no chat: no call"
        );
    }

    /// H2: `/tools` twice on a card that reports Tools says "on again", and never that the server did not
    /// report tool support.
    #[tokio::test]
    async fn h2_toggling_a_reported_card_twice_never_says_it_did_not_report() {
        let scripted = Scripted::new();
        scripted.0.reported_card.store(true, Ordering::SeqCst);
        let mut hooks = ChatHooks(scripted);
        let mut keys = open_chat_keys();
        keys.extend(type_tools());
        keys.extend(type_tools());
        keys.push(plain(KeyCode::Char('x')));
        let app = play_with(&mut hooks, keys).await;
        assert_eq!(hooks.0.0.toggles.load(Ordering::SeqCst), 2);
        let shown = shown_entries(&app);
        let again = copy::toggled_note(&ToolsToggle::TurnedOnAgain, false).expect("a note");
        assert_eq!(shown.matches(&again).count(), 1, "{shown}");
        assert!(!shown.contains("did not report"), "{shown}");
    }

    /// TE02: a toggle while a reply runs stops nothing and says the change applies from the next message.
    #[tokio::test]
    async fn te02_a_toggle_during_a_reply_stops_nothing() {
        // the loop's own end stops the run once; the baseline has no toggle
        let mut baseline = ChatHooks(Scripted::new());
        let mut keys = open_and_send();
        keys.push(plain(KeyCode::Char('x')));
        play_with(&mut baseline, keys).await;
        let mut hooks = ChatHooks(Scripted::new());
        let mut keys = open_and_send();
        keys.extend(type_tools());
        keys.push(plain(KeyCode::Char('x')));
        let app = play_with(&mut hooks, keys).await;
        assert_eq!(hooks.0.0.toggles.load(Ordering::SeqCst), 1);
        assert_eq!(
            hooks.0.0.stops.load(Ordering::SeqCst),
            baseline.0.0.stops.load(Ordering::SeqCst),
            "the toggle stopped nothing"
        );
        assert_eq!(hooks.0.0.starts.load(Ordering::SeqCst), 1, "no new turn");
        let note = copy::toggled_note(&ToolsToggle::TurnedOn, true).expect("a note");
        let shown = shown_entries(&app);
        assert!(shown.contains(&note), "{shown}");
    }

    /// TE03: the next turn re-reads the state, so a window that cannot hold the tools shows as off.
    #[tokio::test]
    async fn te03_the_next_turn_rereads_the_state() {
        let scripted = Scripted::new();
        scripted.0.window_after_start.store(true, Ordering::SeqCst);
        let mut hooks = ChatHooks(scripted);
        let mut keys = open_chat_keys();
        keys.extend(type_tools());
        keys.extend([
            plain(KeyCode::Char('h')),
            plain(KeyCode::Char('i')),
            plain(KeyCode::Enter),
            plain(KeyCode::Char('x')),
        ]);
        let app = play_with(&mut hooks, keys).await;
        assert_eq!(
            app.chat.as_ref().expect("open").tools_state(),
            &ToolsState::Off(OffReason::Window { tokens: 2048 })
        );
    }

    /// TH01: a reply that says `/tools` is text: it never calls the backend's toggle.
    #[tokio::test]
    async fn th01_a_reply_that_says_tools_does_not_toggle() {
        let scripted = Scripted::new();
        scripted.0.say_tools.store(true, Ordering::SeqCst);
        let mut hooks = ChatHooks(scripted);
        let mut keys = open_and_send();
        keys.push(plain(KeyCode::Char('x')));
        let app = play_with(&mut hooks, keys).await;
        assert_eq!(hooks.0.0.toggles.load(Ordering::SeqCst), 0);
        assert_eq!(
            app.chat.as_ref().expect("open").tools_state(),
            &ToolsState::Off(OffReason::Flag)
        );
        assert!(shown_entries(&app).contains("/tools"), "the text is shown");
    }

    /// A backend whose first draw blocks for longer than the quiet period, and then has an approve key and
    /// Ctrl-C waiting, as if they had been typed during the block.
    struct BlockedDraw {
        inner: TestBackend,
        blocked: bool,
        keys: mpsc::UnboundedSender<Event>,
        /// The screen after the latest draw.
        screen: Arc<std::sync::Mutex<String>>,
    }

    impl Backend for BlockedDraw {
        type Error = std::convert::Infallible;

        fn draw<'a, I>(&mut self, content: I) -> Result<(), Self::Error>
        where
            I: Iterator<Item = (u16, u16, &'a ratatui::buffer::Cell)>,
        {
            self.inner.draw(content)?;
            *self.screen.lock().expect("lock") = self.inner.to_string();
            if !self.blocked {
                self.blocked = true;
                std::thread::sleep(Duration::from_millis(1300));
                self.keys.send(plain(KeyCode::Char('o'))).expect("send");
                // the quit comes later, so the key is handled and drawn first
                let quit = self.keys.clone();
                tokio::spawn(async move {
                    tokio::time::sleep(Duration::from_millis(600)).await;
                    let _ = quit.send(Event::Key(KeyEvent::new(
                        KeyCode::Char('c'),
                        KeyModifiers::CONTROL,
                    )));
                });
            }
            Ok(())
        }

        fn hide_cursor(&mut self) -> Result<(), Self::Error> {
            self.inner.hide_cursor()
        }

        fn show_cursor(&mut self) -> Result<(), Self::Error> {
            self.inner.show_cursor()
        }

        fn get_cursor_position(&mut self) -> Result<ratatui::layout::Position, Self::Error> {
            self.inner.get_cursor_position()
        }

        fn set_cursor_position<P: Into<ratatui::layout::Position>>(
            &mut self,
            position: P,
        ) -> Result<(), Self::Error> {
            self.inner.set_cursor_position(position)
        }

        fn clear(&mut self) -> Result<(), Self::Error> {
            self.inner.clear()
        }

        fn clear_region(
            &mut self,
            clear_type: ratatui::backend::ClearType,
        ) -> Result<(), Self::Error> {
            self.inner.clear_region(clear_type)
        }

        fn size(&self) -> Result<ratatui::layout::Size, Self::Error> {
            self.inner.size()
        }

        fn window_size(&mut self) -> Result<ratatui::backend::WindowSize, Self::Error> {
            self.inner.window_size()
        }

        fn flush(&mut self) -> Result<(), Self::Error> {
            self.inner.flush()
        }
    }

    /// ID23: a draw that blocks for more than the quiet period does not count as the prompt being shown
    /// before it returned: an approve key that was waiting during the block answers nothing.
    #[tokio::test]
    async fn a_blocked_draw_does_not_arm_the_prompt_for_a_key_that_waited() {
        let (tx, rx) = mpsc::unbounded_channel();
        let screen = Arc::new(std::sync::Mutex::new(String::new()));
        let backend = BlockedDraw {
            inner: TestBackend::new(100, 30),
            blocked: false,
            keys: tx,
            screen: Arc::clone(&screen),
        };
        let mut terminal = Terminal::new(backend).expect("terminal");
        let mut app = crate::test_support::app_with_ask();
        let mut starter = |_: &App, _: mpsc::Sender<Envelope>, _: u64| {
            Err(StartError {
                code: "start".to_owned(),
                message: "not wired".to_owned(),
            })
        };
        let looped = run(
            &mut terminal,
            &mut app,
            Styles::new(ColorMode::Plain),
            Box::pin(futures_util::stream::unfold(rx, |mut rx| async move {
                rx.recv().await.map(|e| (Ok(e), rx))
            })),
            &mut starter,
            false,
        );
        tokio::time::timeout(Duration::from_secs(30), looped)
            .await
            .expect("the loop ended within 30 s")
            .expect("run");
        // an answered prompt is gone from the next draw, so the approve footer still being on the last screen
        // shows that the key answered nothing
        let last = screen.lock().expect("lock").clone();
        assert!(
            last.contains("x deny and stop"),
            "the key waited through the block; the quiet period starts when the draw returned:\n{last}"
        );
    }

    /// The status line and the `/dirs` header are fed from the backend when the chat opens.
    #[tokio::test]
    async fn opening_the_chat_feeds_the_tools_state_to_the_app() {
        let mut hooks = ChatHooks(Scripted::new());
        let app = play_with(&mut hooks, open_and_send()).await;
        let state = app.chat.as_ref().map(|chat| *chat.tools_state());
        assert_eq!(
            state,
            Some(crate::chat::ask::ToolsState::Off(
                crate::chat::ask::OffReason::Flag
            )),
            "the backend's answer, not the default"
        );
    }

    /// ID33: opening the chat loads the rows, and the load's read-only answer reaches the chat before /dirs was ever
    /// opened.
    #[tokio::test]
    async fn opening_the_chat_tells_the_chat_the_store_is_read_only() {
        let mut hooks = ChatHooks(Scripted::new());
        let app = play_with(&mut hooks, open_and_send()).await;
        assert_eq!(
            app.chat.as_ref().and_then(|chat| chat.store_read_only()),
            Some("a newer version wrote it")
        );
    }

    /// ID35: a note the tools hold reaches the chat when it opens, and only once.
    #[tokio::test]
    async fn opening_the_chat_shows_the_notes_the_tools_hold() {
        let scripted = Scripted::new();
        scripted.0.has_note.store(true, Ordering::SeqCst);
        let mut hooks = ChatHooks(scripted);
        let app = play_with(&mut hooks, open_and_send()).await;
        let shown = format!("{:?}", app.chat.as_ref().expect("open").entries());
        assert_eq!(
            shown.matches("the same folder was given twice").count(),
            1,
            "{shown}"
        );
    }

    /// ID37 (M1): a note the hub gets during a turn shows when the turn ends, once, without reopening the chat.
    #[tokio::test]
    async fn a_note_made_during_a_turn_shows_when_the_turn_ends() {
        let scripted = Scripted::new();
        scripted.0.note_during_turn.store(true, Ordering::SeqCst);
        let mut hooks = ChatHooks(scripted);
        let app = play_with(&mut hooks, open_and_send()).await;
        let shown = format!("{:?}", app.chat.as_ref().expect("open").entries());
        assert_eq!(
            shown.matches("the same folder was given twice").count(),
            1,
            "{shown}"
        );
    }

    /// ID37 (M1): a note the hub got during a turn that the user stops with Esc shows at once, once.
    #[tokio::test]
    async fn a_note_made_during_a_turn_that_esc_stops_shows() {
        let scripted = Scripted::new();
        scripted.0.note_and_hold.store(true, Ordering::SeqCst);
        let mut hooks = ChatHooks(scripted);
        let mut keys = open_and_send();
        keys.push(plain(KeyCode::Esc));
        // one more event after Esc, so the loop has run the note task before it ends
        keys.push(plain(KeyCode::Char('x')));
        let app = play_with(&mut hooks, keys).await;
        let shown = format!("{:?}", app.chat.as_ref().expect("open").entries());
        assert_eq!(
            shown.matches("the same folder was given twice").count(),
            1,
            "{shown}"
        );
    }

    /// L08: the rows of `/dirs` never arrive (a slow folder). The loop is not held by them: `/dirs` opens on the
    /// "checking" rows and Ctrl-C still quits.
    #[tokio::test]
    async fn l08_a_slow_dirs_load_does_not_hold_the_loop() {
        let scripted = Scripted::new();
        scripted.0.slow_dirs.store(true, Ordering::SeqCst);
        let mut hooks = ChatHooks(scripted);
        let keys = vec![
            plain(KeyCode::Down),
            plain(KeyCode::Down),
            plain(KeyCode::Enter),
            press(KeyCode::Char('w'), KeyModifiers::ALT),
            press(KeyCode::Char('c'), KeyModifiers::CONTROL),
        ];
        let app = play_with(&mut hooks, keys).await;
        assert_eq!(
            app.mode,
            crate::app::InputMode::Modal(crate::app::Modal::Dirs),
            "the modal was open when Ctrl-C ended the loop"
        );
    }

    /// ID25: a conversation whose revoke failed takes no new turn, and a send says why.
    #[tokio::test]
    async fn a_refused_conversation_starts_no_turn() {
        let mut keys = open_and_send();
        keys.push(press(KeyCode::Char('c'), KeyModifiers::CONTROL));
        let mut hooks = ChatHooks(Scripted::new());
        let mut app = play_with(&mut hooks, keys).await;
        let counts = Arc::clone(&hooks.0.0);
        assert_eq!(counts.starts.load(Ordering::SeqCst), 1);
        let key = app.chat_key().cloned().expect("a chat key");
        let (tx, _rx) = mpsc::channel(8);
        let mut run = None;
        let mut conversations = Conversations::new();
        let refused: HashSet<(String, String)> = std::iter::once(key).collect();
        start_turn(
            &mut app,
            &hooks,
            &tx,
            &mut run,
            &mut conversations,
            &refused,
            false,
        );
        assert!(run.is_none());
        assert_eq!(
            counts.starts.load(Ordering::SeqCst),
            1,
            "no second turn started"
        );
        assert!(conversations.is_empty(), "no conversation was even opened");
    }

    /// ID25: `/new` on a refused conversation drops it whole, so the next turn runs on a fresh agent.
    #[tokio::test]
    async fn new_on_a_refused_conversation_drops_it_and_the_next_turn_runs() {
        let mut keys = open_and_send();
        keys.push(press(KeyCode::Char('c'), KeyModifiers::CONTROL));
        let mut hooks = ChatHooks(Scripted::new());
        let mut app = play_with(&mut hooks, keys).await;
        let counts = Arc::clone(&hooks.0.0);
        let key = app.chat_key().cloned().expect("a chat key");
        let (tx, _rx) = mpsc::channel(8);
        let mut run = None;
        let mut conversations = Conversations::new();
        open_chat(&mut app, &hooks, &mut conversations);
        assert!(conversations.contains_key(&key));
        let opens = counts.opens.load(Ordering::SeqCst);
        let mut refused: HashSet<(String, String)> = std::iter::once(key.clone()).collect();
        clear_chat(&mut app, &mut run, &mut conversations, &mut refused);
        assert!(refused.is_empty(), "the refusal is lifted");
        assert!(
            !conversations.contains_key(&key),
            "the old agent, and the grant it holds, is gone"
        );
        let starts = counts.starts.load(Ordering::SeqCst);
        start_turn(
            &mut app,
            &hooks,
            &tx,
            &mut run,
            &mut conversations,
            &refused,
            false,
        );
        assert_eq!(counts.starts.load(Ordering::SeqCst), starts + 1);
        assert_eq!(
            counts.opens.load(Ordering::SeqCst),
            opens + 1,
            "a new conversation was opened"
        );
    }

    #[tokio::test]
    async fn alt_a_during_a_stream_stops_the_turn_and_retries_the_same_message() {
        let mut keys = open_and_send();
        keys.push(press(KeyCode::Char('a'), KeyModifiers::ALT));
        keys.push(press(KeyCode::Char('c'), KeyModifiers::CONTROL));
        let hooks = play(keys).await;
        let counts = &hooks.0.0;
        assert_eq!(
            counts.starts.load(Ordering::SeqCst),
            2,
            "sent, then retried"
        );
        assert_eq!(
            counts.ended.load(Ordering::SeqCst),
            2,
            "the first turn was stopped, the second ended with the quit"
        );
        assert_eq!(
            *counts.requests.lock().expect("lock"),
            [
                TurnRequest::Send("hi".into()),
                TurnRequest::Retry { text: "hi".into() }
            ],
            "the retry runs the same message again"
        );
        assert!(
            counts.stops.load(Ordering::SeqCst) >= 1,
            "the first turn was asked to stop, not killed"
        );
        assert_eq!(counts.opens.load(Ordering::SeqCst), 1, "one conversation");
    }

    #[tokio::test]
    async fn esc_stops_the_turn_cooperatively_and_keeps_the_conversation() {
        let mut keys = open_and_send();
        keys.push(plain(KeyCode::Esc));
        keys.push(press(KeyCode::Char('c'), KeyModifiers::CONTROL));
        let hooks = play(keys).await;
        let counts = &hooks.0.0;
        assert!(counts.stops.load(Ordering::SeqCst) >= 1);
        assert_eq!(counts.ended.load(Ordering::SeqCst), 1);
        assert_eq!(counts.clears.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn reopening_a_closed_chat_reuses_its_conversation() {
        let mut keys = open_and_send();
        keys.push(plain(KeyCode::Esc));
        keys.push(press(KeyCode::Char('d'), KeyModifiers::CONTROL));
        // Back on the model list: Enter opens the same chat again, and "yo" is a second message.
        keys.push(plain(KeyCode::Enter));
        keys.push(plain(KeyCode::Char('y')));
        keys.push(plain(KeyCode::Char('o')));
        keys.push(plain(KeyCode::Enter));
        keys.push(press(KeyCode::Char('c'), KeyModifiers::CONTROL));
        let hooks = play(keys).await;
        let counts = &hooks.0.0;
        assert_eq!(counts.opens.load(Ordering::SeqCst), 1, "opened once");
        assert_eq!(counts.rebinds.load(Ordering::SeqCst), 0, "nothing changed");
        assert_eq!(
            *counts.requests.lock().expect("lock"),
            [
                TurnRequest::Send("hi".into()),
                TurnRequest::Send("yo".into())
            ]
        );
    }

    #[tokio::test]
    async fn a_conversation_for_a_changed_record_or_key_is_rebound_not_replaced() {
        let mut hooks = ChatHooks(Scripted::new());
        hooks.0.0.matching.store(false, Ordering::SeqCst);
        let mut keys = open_and_send();
        keys.push(plain(KeyCode::Esc));
        keys.push(press(KeyCode::Char('d'), KeyModifiers::CONTROL));
        keys.push(plain(KeyCode::Enter));
        keys.push(press(KeyCode::Char('c'), KeyModifiers::CONTROL));
        let app = play_with(&mut hooks, keys).await;
        let counts = &hooks.0.0;
        assert_eq!(counts.opens.load(Ordering::SeqCst), 1, "the session stays");
        assert_eq!(counts.rebinds.load(Ordering::SeqCst), 1);
        let shown = format!("{:?}", app.chat.as_ref().expect("open").entries());
        assert!(
            !shown.contains("restarted"),
            "a kept history needs no note: {shown}"
        );
    }

    #[tokio::test]
    async fn a_rebind_that_restarts_the_conversation_says_so_in_the_transcript() {
        let mut hooks = ChatHooks(Scripted::new());
        hooks.0.0.matching.store(false, Ordering::SeqCst);
        hooks.0.0.restarting.store(true, Ordering::SeqCst);
        let mut keys = open_and_send();
        keys.push(plain(KeyCode::Esc));
        keys.push(press(KeyCode::Char('d'), KeyModifiers::CONTROL));
        keys.push(plain(KeyCode::Enter));
        keys.push(press(KeyCode::Char('c'), KeyModifiers::CONTROL));
        let app = play_with(&mut hooks, keys).await;
        let shown = format!("{:?}", app.chat.as_ref().expect("open").entries());
        assert!(
            shown.contains("hi"),
            "the old transcript stays on screen: {shown}"
        );
        assert!(shown.contains(RESTARTED_NOTE), "{shown}");
    }

    /// After a restarting rebind the status line shows what the backend now says, not what it said before.
    #[tokio::test]
    async fn a_restarted_rebind_refreshes_the_tools_status_line() {
        let mut hooks = ChatHooks(Scripted::new());
        hooks.0.0.matching.store(false, Ordering::SeqCst);
        hooks.0.0.restarting.store(true, Ordering::SeqCst);
        let mut keys = open_chat_keys();
        keys.extend(type_tools());
        keys.push(press(KeyCode::Char('d'), KeyModifiers::CONTROL));
        keys.push(plain(KeyCode::Enter));
        keys.push(plain(KeyCode::Char('x')));
        let app = play_with(&mut hooks, keys).await;
        assert_eq!(hooks.0.0.rebinds.load(Ordering::SeqCst), 1);
        assert_eq!(
            app.chat.as_ref().expect("open").tools_state(),
            &ToolsState::Off(OffReason::Flag),
            "the state read after the restart"
        );
    }

    #[tokio::test]
    async fn clearing_the_chat_drops_the_turn_and_starts_a_fresh_session() {
        let mut keys = open_and_send();
        keys.push(press(KeyCode::Char('x'), KeyModifiers::ALT));
        keys.push(plain(KeyCode::Char('y')));
        keys.push(press(KeyCode::Char('c'), KeyModifiers::CONTROL));
        let hooks = play(keys).await;
        let counts = &hooks.0.0;
        assert_eq!(counts.clears.load(Ordering::SeqCst), 1);
        assert_eq!(counts.ended.load(Ordering::SeqCst), 1, "the turn is gone");
    }

    #[tokio::test]
    async fn a_start_error_is_shown_and_the_loop_keeps_running() {
        struct Refuses;
        impl ChatBackend for Refuses {
            fn open(&self, _: &DiscoveredModel, _: Option<String>) -> Box<dyn Conversation> {
                Box::new(crate::chat::FailedConversation::new("no way"))
            }
        }
        struct RefusingHooks(Refuses);
        impl Hooks for RefusingHooks {
            fn copy(&mut self, _: &App, _: &CopyPayload) -> Toast {
                Toast {
                    text: String::new(),
                    sticky: false,
                }
            }
            fn scan_ended(&mut self, _: &mut App) {}
            fn chat(&self) -> &dyn ChatBackend {
                &self.0
            }
            fn env(&self, _: &str) -> Option<String> {
                None
            }
        }
        let mut keys = open_and_send();
        keys.push(plain(KeyCode::Char('z')));
        let app = play_with(&mut RefusingHooks(Refuses), keys).await;
        let chat = app.chat.as_ref().expect("the chat is still open");
        assert!(!chat.streaming(), "the failed start ended the turn");
        assert_eq!(
            chat.input().text(),
            "hiz",
            "the message came back to the input"
        );
    }

    /// The real agent backend over a scripted model, through the loop: the reply reaches the transcript.
    #[cfg(feature = "chat")]
    #[tokio::test]
    async fn an_agent_backed_chat_streams_a_reply_into_the_transcript() {
        use llm_discovery_agent::mock::MockChatModel;
        use llm_discovery_agent::{AiMessage, ChatModel, ChatResponse, FinishReason};

        use crate::chat::agent_backend::AgentBackend;

        struct AgentHooks(AgentBackend);
        impl Hooks for AgentHooks {
            fn copy(&mut self, _: &App, _: &CopyPayload) -> Toast {
                Toast {
                    text: String::new(),
                    sticky: false,
                }
            }
            fn scan_ended(&mut self, _: &mut App) {}
            fn chat(&self) -> &dyn ChatBackend {
                &self.0
            }
            fn env(&self, _: &str) -> Option<String> {
                None
            }
        }
        let mock = Arc::new(MockChatModel::new("tiny").reply(ChatResponse::new(
            AiMessage::new("pong"),
            FinishReason::Stop,
        )));
        let backend = {
            let mock = Arc::clone(&mock);
            AgentBackend::with_models(move |_| Arc::clone(&mock) as Arc<dyn ChatModel>)
        };
        let mut keys = open_and_send();
        // Time for the reply to stream in and be drawn.
        keys.extend((0..5).map(|_| Event::Resize(100, 30)));
        let app = play_with(&mut AgentHooks(backend), keys).await;
        let chat = app.chat.as_ref().expect("the chat is open");
        assert!(!chat.streaming(), "the turn ended");
        let shown = format!("{:?}", chat.entries());
        assert!(shown.contains("pong"), "{shown}");
    }

    /// Hooks whose backend is the real `DisabledBackend`, as in a build without the `chat` feature.
    struct NoChatHooks;

    impl Hooks for NoChatHooks {
        fn copy(&mut self, _: &App, _: &CopyPayload) -> Toast {
            Toast {
                text: String::new(),
                sticky: false,
            }
        }

        fn scan_ended(&mut self, _: &mut App) {}
    }

    #[tokio::test]
    async fn enter_on_a_model_without_chat_built_in_says_so_and_opens_nothing() {
        let (tx, rx) = mpsc::unbounded_channel();
        for k in [
            plain(KeyCode::Down),
            plain(KeyCode::Down),
            plain(KeyCode::Enter),
        ] {
            tx.send(k).expect("send");
        }
        drop(tx);
        let mut app = found(100, 30);
        app.focus = crate::app::Focus::Results;
        let mut terminal = Terminal::new(TestBackend::new(100, 30)).expect("terminal");
        let mut starter = |_: &App, _: mpsc::Sender<Envelope>, _: u64| {
            Err(StartError {
                code: "start".to_owned(),
                message: "not wired".to_owned(),
            })
        };
        let mut hooks = NoChatHooks;
        let looped = run_with(
            &mut terminal,
            &mut app,
            Styles::new(ColorMode::Plain),
            Box::pin(futures_util::stream::unfold(rx, |mut rx| async move {
                rx.recv().await.map(|e| (Ok(e), rx))
            })),
            &mut starter,
            &mut hooks,
            false,
        );
        tokio::time::timeout(Duration::from_secs(30), looped)
            .await
            .expect("the loop ended within 30 s")
            .expect("run");
        assert!(app.chat.is_none(), "no pane opened");
        assert!(app.chat_model.is_none());
        assert_eq!(app.mode, crate::app::InputMode::Normal);
        assert_eq!(app.status.as_deref(), Some(DISABLED_MESSAGE));
    }

    #[tokio::test]
    async fn closing_the_chat_stops_its_turn() {
        let mut keys = open_and_send();
        keys.push(plain(KeyCode::Esc));
        keys.push(press(KeyCode::Char('d'), KeyModifiers::CONTROL));
        keys.push(plain(KeyCode::Char('q')));
        let hooks = play(keys).await;
        assert_eq!(hooks.0.0.ended.load(Ordering::SeqCst), 1);
    }
}
