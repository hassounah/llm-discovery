//! The one `select!` loop (TRD 3.7.5): terminal events, the bounded `AppMsg` channel and a 33 ms
//! tick. The screen is redrawn on a tick, and only when the state is dirty.

use std::io;

use crossterm::event::Event;
use futures_util::{Stream, StreamExt};
use ratatui::Terminal;
use ratatui::backend::Backend;
use tokio::sync::mpsc;
use tokio::time::{MissedTickBehavior, interval};

use crate::app::{App, Effect};
use crate::forwarder::TICK;
use crate::msg::{CHANNEL_CAPACITY, Envelope};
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
    dyn FnMut(&App, mpsc::Sender<Envelope>, u64) -> Result<ScanHandle, String> + 'a;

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
pub async fn run<B, E>(
    terminal: &mut Terminal<B>,
    app: &mut App,
    styles: Styles,
    mut events: E,
    start: &mut Starter<'_>,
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
    let mut handle: Option<ScanHandle> = None;
    let mut stats = Stats { draws: 0 };
    if auto_start && app.request_start() == Effect::StartScan {
        begin(app, start, &tx, &mut handle);
    }
    loop {
        tokio::select! {
            event = events.next() => match event {
                None => break,
                Some(Err(e)) => return finish(handle, Err(e)),
                Some(Ok(Event::Key(key))) => match app.on_key(&key) {
                    Effect::Quit => break,
                    Effect::StartScan => begin(app, start, &tx, &mut handle),
                    Effect::CancelScan => {
                        if let Some(h) = &handle {
                            (h.cancel)();
                        }
                    }
                    Effect::None => {}
                },
                Some(Ok(Event::Resize(width, height))) => app.resize(width, height),
                Some(Ok(_)) => {}
            },
            Some(envelope) = rx.recv() => {
                app.on_msg(envelope);
                if !app.scanning() {
                    handle = None;
                }
            }
            _ = tick.tick() => {
                if app.dirty {
                    terminal
                        .draw(|frame| ui::draw(frame, app, &styles))
                        .map_err(io::Error::other)?;
                    app.dirty = false;
                    stats.draws += 1;
                }
            }
        }
    }
    finish(handle, Ok(stats))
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
        Err(message) => app.scan_failed(&message),
    }
}

fn finish(handle: Option<ScanHandle>, result: io::Result<Stats>) -> io::Result<Stats> {
    if let Some(h) = handle {
        (h.cancel)();
    }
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

    fn no_scan() -> impl FnMut(&App, mpsc::Sender<Envelope>, u64) -> Result<ScanHandle, String> {
        |_, _, _| Err("not wired".to_owned())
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
            run(
                &mut terminal,
                &mut app,
                Styles::new(ColorMode::Plain),
                feed(rx),
                &mut starter,
                true,
            )
            .await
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
            let lines: Vec<ScanEvent> = include_str!("../tests/data/minimal.ndjson")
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
        assert!(cancelled.load(Ordering::SeqCst));
    }
}
