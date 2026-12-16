//! The supervisor (TRD 4.13, D49): admission, slots, the watchdog, the drop guard and shutdown.
//!
//! A supervised turn is a tokio task. The supervisor takes the session at admission (`SessionBusy` at once), gives
//! the turn a slot, forwards its events to a bounded channel (a consumer that falls behind is detached and the turn
//! goes on), and runs the watchdog: at `turn_timeout` the turn is cancelled, and after a further `grace` its task is
//! aborted. After an abort or a panic the supervisor writes the closing `TurnEnd` behind the session's append mutex
//! (D84, D85), so the store is closed too.

use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::future::Future;
use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use tokio::sync::{Notify, mpsc, oneshot};
use tokio::task::{JoinError, JoinHandle};
use tokio::time::sleep;

use crate::agent::{Agent, RunContext};
use crate::config::Priority;
use crate::error::{AgentError, ConfigError};
use crate::event::AgentEvent;
use crate::ids::TurnId;
use crate::obs::{self, Unbounded};
use crate::outcome::{CancelReason, RunOutcome, StopReason, UsageTotals};
use crate::run::{AgentRun, StopHandle, TurnInput};
use crate::session::project;
use crate::session::{Busy, NewRecord, Session};

/// Options of the supervisor. Hand-written defaults (D91).
///
/// # Example
///
/// ```
/// use std::time::Duration;
/// use llm_discovery_agent_core::SupervisorConfig;
///
/// assert_eq!(SupervisorConfig::default().turn_timeout, Some(Duration::from_secs(600)));
/// ```
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct SupervisorConfig {
    /// The most interactive turns at once; `None` is unlimited.
    pub max_interactive: Option<NonZeroUsize>,
    /// Background turns that run at once: 1.
    pub background_slots: NonZeroUsize,
    /// Slots kept free for interactive turns: 0.
    pub background_reserve: usize,
    /// How long one turn may run: 600 s.
    pub turn_timeout: Option<Duration>,
    /// How long a stopped turn gets before it is aborted and its recovery `TurnEnd` is written (D84): 60 s.
    pub grace: Duration,
    /// Events buffered per turn: 256. When full, the consumer is detached.
    pub event_buffer: usize,
}

impl SupervisorConfig {
    /// The default options.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the interactive limit.
    #[must_use]
    pub fn with_max_interactive(mut self, n: Option<NonZeroUsize>) -> Self {
        self.max_interactive = n;
        self
    }

    /// Sets the background slots.
    #[must_use]
    pub fn with_background_slots(mut self, n: NonZeroUsize) -> Self {
        self.background_slots = n;
        self
    }

    /// Sets the background reserve: the number of `background_slots` kept free for interactive turns. It only
    /// lowers the background cap (`background_slots - reserve`, and at least 1); interactive turns are limited
    /// by `max_interactive` alone.
    #[must_use]
    pub fn with_background_reserve(mut self, n: usize) -> Self {
        self.background_reserve = n;
        self
    }

    /// Sets the turn timeout.
    #[must_use]
    pub fn with_turn_timeout(mut self, d: Option<Duration>) -> Self {
        self.turn_timeout = d;
        self
    }

    /// Sets the grace period.
    #[must_use]
    pub fn with_grace(mut self, d: Duration) -> Self {
        self.grace = d;
        self
    }

    /// Sets the event buffer.
    #[must_use]
    pub fn with_event_buffer(mut self, n: usize) -> Self {
        self.event_buffer = n;
        self
    }

    /// Checks the values.
    ///
    /// # Errors
    ///
    /// A `ConfigError` for an `event_buffer` of 0 (no event could be queued), a `turn_timeout` of 0, or a
    /// `background_reserve` that leaves no background slot.
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.event_buffer == 0 {
            return Err(ConfigError::new(
                "supervisor.event_buffer",
                "is 0, so no event could be queued; set it to 1 or more",
            ));
        }
        if self.turn_timeout.is_some_and(|t| t.is_zero()) {
            return Err(ConfigError::new(
                "supervisor.turn_timeout",
                "is 0, which would cancel every turn at once; use None for no limit",
            ));
        }
        Ok(())
    }
}

impl Default for SupervisorConfig {
    fn default() -> Self {
        Self {
            max_interactive: None,
            background_slots: NonZeroUsize::MIN,
            background_reserve: 0,
            turn_timeout: Some(Duration::from_secs(600)),
            grace: Duration::from_secs(60),
            event_buffer: 256,
        }
    }
}

/// Why the supervisor refused a turn.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum AdmissionError {
    /// The session already has a turn running.
    #[error("the session already has a turn running; wait for it to finish or cancel it")]
    SessionBusy,
    /// No slot is free for this turn.
    #[error("no slot is free for this turn; try again later")]
    NoSlot,
    /// The supervisor is shutting down.
    #[error("the supervisor is shutting down; start the turn on a new supervisor")]
    Closed,
}

/// What `drain` found.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DrainReport {
    /// Turns that finished by themselves.
    pub finished: usize,
    /// Turns that were still running at the timeout and were cancelled with `Shutdown`. This counts the turns
    /// that were asked to stop; it does not say whether each one stopped by itself or the watchdog had to abort
    /// it after the grace period.
    pub aborted: usize,
}

/// A snapshot of the supervisor.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SupervisorStats {
    /// Interactive turns running.
    pub interactive: usize,
    /// Background turns running.
    pub background: usize,
    /// Background turns waiting for a slot.
    pub queued: usize,
    /// Consumers that were detached because they stalled.
    pub detached: usize,
}

/// Which pool a turn draws from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Class {
    Interactive,
    Background,
}

/// A background turn that waits for a slot.
struct Waiter {
    id: u64,
    grant: oneshot::Sender<()>,
}

#[derive(Default)]
struct State {
    closed: bool,
    next_id: u64,
    /// Turns admitted and not yet ended (a lease exists), whether or not they are in `live` yet.
    admitted: usize,
    interactive: usize,
    background: usize,
    detached: usize,
    queue: VecDeque<Waiter>,
    live: HashMap<u64, StopHandle>,
}

struct Shared {
    config: SupervisorConfig,
    state: Mutex<State>,
    idle: Notify,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// How many background turns may run at once: the slots minus the reserve, and at least one.
    fn background_capacity(&self) -> usize {
        self.config
            .background_slots
            .get()
            .saturating_sub(self.config.background_reserve)
            .max(1)
    }

    /// Grants free background slots to the queue, first in first out. The state is locked by the caller.
    fn dispatch(&self, state: &mut State) {
        while state.background < self.background_capacity() {
            let Some(waiter) = state.queue.pop_front() else {
                break;
            };
            // The slot is counted for the waiter's lease now. When the waiter's task is gone (the send fails),
            // the slot is not given back here: the lease is still alive and gives it back once, in its drop.
            state.background += 1;
            let _ = waiter.grant.send(());
        }
    }
}

/// Gives back one of a counter's units. A counter that is already 0 is a bug: it is a debug assertion, and
/// stays at 0 in a release build.
fn release(count: &mut usize) {
    debug_assert!(*count > 0, "a slot or a turn was released twice");
    *count = count.saturating_sub(1);
}

/// A turn's place in the supervisor. Dropping it frees the slot and the registry entry, whatever way the turn
/// ended (the drop guard of D49).
struct Lease {
    shared: Arc<Shared>,
    id: u64,
    class: Class,
    /// Whether the turn holds a slot (a queued background turn does not, yet).
    running: bool,
}

impl Drop for Lease {
    fn drop(&mut self) {
        {
            let mut state = self.shared.lock();
            state.live.remove(&self.id);
            release(&mut state.admitted);
            match (self.class, self.running) {
                (Class::Interactive, _) => release(&mut state.interactive),
                (Class::Background, true) => release(&mut state.background),
                (Class::Background, false) => {
                    let queued = state.queue.len();
                    state.queue.retain(|waiter| waiter.id != self.id);
                    if state.queue.len() == queued {
                        // not in the queue: the grant was given, and the slot with it. This is the one place
                        // that gives it back (a grant nobody received is not given back in `dispatch`)
                        release(&mut state.background);
                    }
                }
            }
            self.shared.dispatch(&mut state);
        }
        self.shared.idle.notify_waiters();
    }
}

/// What admission hands to the task that runs the turn.
struct Admitted {
    busy: Busy,
    lease: Lease,
    slot: Option<oneshot::Receiver<()>>,
}

/// The turn's end of the event channel, and the usage seen so far.
struct Feed {
    tx: mpsc::Sender<AgentEvent>,
    usage: Arc<Mutex<UsageTotals>>,
    shared: Arc<Shared>,
    turn: TurnId,
    detached: bool,
}

impl Feed {
    fn observe(&self, event: &AgentEvent) {
        let mut usage = self.usage.lock().unwrap_or_else(PoisonError::into_inner);
        match event {
            AgentEvent::StepFinished(step) => usage.add_usage(step.usage.as_ref()),
            AgentEvent::ToolFinished(_) => usage.tool_calls = usage.tool_calls.saturating_add(1),
            _ => {}
        }
    }

    /// Hands `event` to the consumer. A consumer whose channel is full is detached; the turn goes on.
    fn forward(&mut self, event: AgentEvent) {
        if self.detached {
            return;
        }
        match self.tx.try_send(event) {
            Ok(()) => {}
            Err(mpsc::error::TrySendError::Full(_)) => {
                self.detached = true;
                self.shared.lock().detached += 1;
                obs::consumer_detached(&self.turn);
            }
            Err(mpsc::error::TrySendError::Closed(_)) => self.detached = true,
        }
    }
}

/// Drives a run to its terminal event, feeding the consumer and the usage counter.
async fn drive(mut run: AgentRun, mut feed: Feed) -> Result<RunOutcome, AgentError> {
    while let Some(event) = run.next().await {
        feed.observe(&event);
        let terminal = match &event {
            AgentEvent::Finished(outcome) => Some(Ok(outcome.clone())),
            AgentEvent::Failed(error) => Some(Err(error.clone())),
            _ => None,
        };
        feed.forward(event);
        if let Some(result) = terminal {
            return result;
        }
    }
    Err(AgentError::internal(
        "the run ended without a terminal event",
    ))
}

/// Everything the supervising task needs besides the turn itself.
struct Watch {
    lease: Lease,
    slot: Option<oneshot::Receiver<()>>,
    session: Session,
    turn: TurnId,
    stop: StopHandle,
    tx: mpsc::Sender<AgentEvent>,
    usage: Arc<Mutex<UsageTotals>>,
    done: oneshot::Sender<Result<RunOutcome, AgentError>>,
}

impl Watch {
    fn usage(&self) -> UsageTotals {
        *self.usage.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Releases the session and the slot, then delivers the result: the order lets a caller who has the outcome
    /// open the session again.
    fn finish(self, result: Result<RunOutcome, AgentError>, event: Option<AgentEvent>) {
        let Self {
            lease,
            session,
            tx,
            done,
            ..
        } = self;
        drop(session);
        drop(lease);
        if let Some(event) = event {
            let _ = tx.try_send(event);
        }
        drop(tx);
        let _ = done.send(result);
    }
}

/// How the turn's task ended.
enum Ended {
    /// The turn returned its result.
    Done(Box<Result<RunOutcome, AgentError>>),
    /// A panic escaped the turn (the payload is dropped unread).
    Panicked,
    /// The runtime stopped the task.
    Stopped,
    /// The watchdog aborted the task.
    Aborted,
}

impl From<Result<Result<RunOutcome, AgentError>, JoinError>> for Ended {
    fn from(joined: Result<Result<RunOutcome, AgentError>, JoinError>) -> Self {
        match joined {
            Ok(result) => Self::Done(Box::new(result)),
            Err(error) if error.is_panic() => Self::Panicked,
            Err(_) => Self::Stopped,
        }
    }
}

/// Aborts the turn's task and says how it ended. The turn may have finished in the same instant, and then its
/// result is kept: `Aborted` is reported only when the abort actually took the task.
async fn abort_and_settle(driver: &mut JoinHandle<Result<RunOutcome, AgentError>>) -> Ended {
    driver.abort();
    match driver.await {
        Ok(result) => Ended::Done(Box::new(result)),
        Err(error) if error.is_panic() => Ended::Panicked,
        Err(_) => Ended::Aborted,
    }
}

async fn elapsed(limit: Option<Duration>) {
    match limit {
        Some(limit) => sleep(limit).await,
        None => std::future::pending().await,
    }
}

/// Writes the closing `TurnEnd` of a turn that did not end itself, when the store still shows it open and no new
/// turn has taken the session (a new turn's admission closes it instead, D84). The append mutex is taken by
/// `Session::append`, so this never overlaps another write (D85).
async fn close_turn(
    session: &Session,
    turn: &TurnId,
    stop: StopReason,
    usage: UsageTotals,
    recovered: bool,
) {
    let Some(_busy) = session.begin() else {
        return;
    };
    let Ok(state) = session.refresh().await else {
        obs::close_failed(turn);
        return;
    };
    if project::open_turn(&state.records).as_ref() != Some(turn) {
        return;
    }
    let end = NewRecord::turn_end(turn.clone(), stop, usage).with_recovered(recovered);
    if session.append(end).await.is_err() {
        obs::close_failed(turn);
    }
}

/// `close_turn`, bounded by `grace`: a store that hangs must not hold the lease, and with it the drain. On a
/// timeout the lease is released and the next admission closes the turn instead (D84).
async fn close_within(
    grace: Duration,
    session: &Session,
    turn: &TurnId,
    stop: StopReason,
    usage: UsageTotals,
    recovered: bool,
) {
    if tokio::time::timeout(grace, close_turn(session, turn, stop, usage, recovered))
        .await
        .is_err()
    {
        obs::close_timed_out(turn);
    }
}

/// The task that watches one turn: waits for a slot, runs the turn, enforces the timeout and the grace period,
/// and closes the store when the turn did not.
async fn supervise<F>(mut watch: Watch, work: F)
where
    F: Future<Output = Result<RunOutcome, AgentError>> + Send + 'static,
{
    if let Some(slot) = watch.slot.take() {
        let granted = tokio::select! {
            granted = slot => granted.is_ok(),
            () = watch.stop.token().cancelled() => false,
        };
        if !granted {
            // cancelled before it ever ran: nothing was written
            let reason = watch.stop.reason().unwrap_or(CancelReason::Shutdown);
            let outcome = RunOutcome::new(watch.turn.clone(), StopReason::Cancelled { reason });
            let event = AgentEvent::Finished(outcome.clone());
            // the turn never ran, and `work` holds the session's busy mark: free it before the outcome is
            // delivered, so a caller who restarts at once is not refused (D49)
            drop(work);
            watch.finish(Ok(outcome), Some(event));
            return;
        }
        watch.lease.running = true;
    }

    let limit = watch.lease.shared.config.turn_timeout;
    let grace = watch.lease.shared.config.grace;
    let mut driver = tokio::spawn(work);
    let first = tokio::select! {
        joined = &mut driver => Some(joined),
        () = elapsed(limit) => {
            obs::watchdog_cancelled(&watch.turn);
            watch.stop.cancel(CancelReason::Timeout);
            None
        }
        () = watch.stop.token().cancelled() => None,
    };
    let ended = match first {
        Some(joined) => Ended::from(joined),
        None => tokio::select! {
            joined = &mut driver => Ended::from(joined),
            () = sleep(grace) => abort_and_settle(&mut driver).await,
        },
    };

    match ended {
        Ended::Done(result) => watch.finish(*result, None),
        Ended::Panicked => {
            // layer 3 (D90): the payload is dropped unread
            obs::turn_panicked(&watch.turn);
            let mut usage = watch.usage();
            usage.complete = false;
            let stop = StopReason::Cancelled {
                reason: CancelReason::Interrupted,
            };
            close_within(grace, &watch.session, &watch.turn, stop, usage, true).await;
            let failed = || AgentError::internal("the turn panicked");
            watch.finish(Err(failed()), Some(AgentEvent::Failed(failed())));
        }
        Ended::Stopped => {
            let failed = || AgentError::internal("the turn was stopped by the runtime");
            watch.finish(Err(failed()), Some(AgentEvent::Failed(failed())));
        }
        Ended::Aborted => {
            obs::watchdog_aborted(&watch.turn);
            let mut usage = watch.usage();
            usage.complete = false;
            let stop = StopReason::Cancelled {
                reason: CancelReason::Watchdog,
            };
            close_within(
                grace,
                &watch.session,
                &watch.turn,
                stop.clone(),
                usage,
                false,
            )
            .await;
            let outcome = RunOutcome::new(watch.turn.clone(), stop).with_usage(usage);
            let event = AgentEvent::Finished(outcome.clone());
            watch.finish(Ok(outcome), Some(event));
        }
    }
}

/// Runs supervised turns (D49): one per session, bounded by slots, with a watchdog.
///
/// Cheap to clone; clones share the slots. `start`, `start_background` and `drain` need a tokio runtime. The
/// scheduler stays in the app: the supervisor answers "run this now, at this priority", not "when".
///
/// A panic that escapes a turn is caught and the turn ends with `AgentError::Internal`; the payload is never
/// read or logged here. A library cannot change the process-wide panic hook, so the app's hook (the default one
/// prints the payload to stderr) decides what a panic prints.
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::{Supervisor, SupervisorConfig};
///
/// let supervisor = Supervisor::new(SupervisorConfig::default());
/// assert_eq!(supervisor.stats().interactive, 0);
/// ```
#[derive(Clone)]
pub struct Supervisor {
    shared: Arc<Shared>,
}

impl Supervisor {
    /// A supervisor with `config`. A `None` `turn_timeout` is logged as a warning (D91).
    #[must_use]
    pub fn new(config: SupervisorConfig) -> Self {
        if config.turn_timeout.is_none() {
            obs::unbounded(Unbounded::TurnTimeout);
        }
        Self {
            shared: Arc::new(Shared {
                config,
                state: Mutex::new(State::default()),
                idle: Notify::new(),
            }),
        }
    }

    /// A supervisor with `config`, after `SupervisorConfig::validate`.
    ///
    /// # Errors
    ///
    /// A `ConfigError` for a value that would stop every turn or queue no event.
    pub fn try_new(config: SupervisorConfig) -> Result<Self, ConfigError> {
        config.validate()?;
        Ok(Self::new(config))
    }

    /// Starts an interactive turn in `session`: the session is taken now, and the turn runs on its own task.
    ///
    /// # Errors
    ///
    /// `AdmissionError::Closed` after `stop_all` or `drain`, `SessionBusy` when the session has a turn, and
    /// `NoSlot` when `max_interactive` turns already run.
    pub fn start<C: Send + Sync + 'static>(
        &self,
        agent: &Agent<C>,
        session: &Session,
        input: TurnInput,
        cx: RunContext<C>,
    ) -> Result<TurnHandle, AdmissionError> {
        self.launch(agent, session, input, cx, Class::Interactive)
    }

    /// Starts a background turn. It waits first in first out for one of `background_slots` slots (less the
    /// reserve), so low-priority work cannot take the last slot. The session is busy while the turn waits.
    ///
    /// The queue has no cap of its own: each queued turn holds a session, so the number of sessions bounds it.
    ///
    /// # Errors
    ///
    /// `AdmissionError::Closed` and `SessionBusy`.
    pub fn start_background<C: Send + Sync + 'static>(
        &self,
        agent: &Agent<C>,
        session: &Session,
        input: TurnInput,
        cx: RunContext<C>,
    ) -> Result<TurnHandle, AdmissionError> {
        let cx = if cx.priority().is_none() {
            cx.with_priority(Priority::Background)
        } else {
            cx
        };
        self.launch(agent, session, input, cx, Class::Background)
    }

    fn launch<C: Send + Sync + 'static>(
        &self,
        agent: &Agent<C>,
        session: &Session,
        input: TurnInput,
        cx: RunContext<C>,
        class: Class,
    ) -> Result<TurnHandle, AdmissionError> {
        let admitted = self.admit(session, class)?;
        let run = agent.run_admitted(session, admitted.busy, input, cx);
        let turn = run.turn_id().clone();
        let stop = run.stop_handle();
        Ok(self.spawn_turn(
            session,
            turn,
            stop,
            admitted.lease,
            admitted.slot,
            move |feed| drive(run, feed),
        ))
    }

    /// Admission: closed, the session, then the slot.
    fn admit(&self, session: &Session, class: Class) -> Result<Admitted, AdmissionError> {
        let mut state = self.shared.lock();
        if state.closed {
            return Err(AdmissionError::Closed);
        }
        if class == Class::Interactive
            && self
                .shared
                .config
                .max_interactive
                .is_some_and(|max| state.interactive >= max.get())
        {
            return Err(AdmissionError::NoSlot);
        }
        let busy = session.begin().ok_or(AdmissionError::SessionBusy)?;
        let id = state.next_id;
        state.next_id += 1;
        state.admitted += 1;
        let slot = match class {
            Class::Interactive => {
                state.interactive += 1;
                None
            }
            Class::Background => {
                let (grant, slot) = oneshot::channel();
                state.queue.push_back(Waiter { id, grant });
                self.shared.dispatch(&mut state);
                Some(slot)
            }
        };
        let lease = Lease {
            shared: Arc::clone(&self.shared),
            id,
            class,
            running: class == Class::Interactive,
        };
        drop(state);
        Ok(Admitted { busy, lease, slot })
    }

    /// Spawns the watching task for a turn that `make` builds from its feed.
    fn spawn_turn<F, M>(
        &self,
        session: &Session,
        turn: TurnId,
        stop: StopHandle,
        lease: Lease,
        slot: Option<oneshot::Receiver<()>>,
        make: M,
    ) -> TurnHandle
    where
        M: FnOnce(Feed) -> F,
        F: Future<Output = Result<RunOutcome, AgentError>> + Send + 'static,
    {
        let (tx, events) = mpsc::channel(self.shared.config.event_buffer.max(1));
        let (done, outcome) = oneshot::channel();
        let usage = Arc::new(Mutex::new(UsageTotals::new()));
        {
            let mut state = self.shared.lock();
            state.live.insert(lease.id, stop.clone());
            // `stop_all` or `drain` may have run between admission and here: this turn was not in `live` for
            // them, so it is stopped now
            if state.closed {
                stop.cancel(CancelReason::Shutdown);
            }
        }
        let feed = Feed {
            tx: tx.clone(),
            usage: Arc::clone(&usage),
            shared: Arc::clone(&self.shared),
            turn: turn.clone(),
            detached: false,
        };
        let watch = Watch {
            lease,
            slot,
            session: session.clone(),
            turn: turn.clone(),
            stop: stop.clone(),
            tx,
            usage,
            done,
        };
        tokio::spawn(supervise(watch, make(feed)));
        TurnHandle {
            turn_id: turn,
            events,
            outcome,
            stop,
        }
    }

    /// Stops accepting turns and cancels every running one with `reason`.
    pub fn stop_all(&self, reason: CancelReason) {
        let stops: Vec<StopHandle> = {
            let mut state = self.shared.lock();
            state.closed = true;
            state.live.values().cloned().collect()
        };
        for stop in stops {
            stop.cancel(reason.clone());
        }
    }

    /// Stops accepting turns and waits up to `timeout` for the running ones to finish. At the deadline the rest
    /// are cancelled with `Shutdown`, and the report counts each kind. The call returns when every turn has
    /// ended, so it takes about `timeout` plus up to twice the grace period (the watchdog's grace before it
    /// aborts a turn, and the grace for closing the turn's record). A turn that is admitted but not yet running at
    /// the deadline is cancelled when it starts, and counts as aborted.
    pub async fn drain(&self, timeout: Duration) -> DrainReport {
        let started = {
            let mut state = self.shared.lock();
            state.closed = true;
            state.admitted
        };
        if tokio::time::timeout(timeout, self.idle()).await.is_ok() {
            return DrainReport {
                finished: started,
                aborted: 0,
            };
        }
        let (stops, unregistered) = {
            let state = self.shared.lock();
            let stops: Vec<StopHandle> = state.live.values().cloned().collect();
            (stops, state.admitted.saturating_sub(state.live.len()))
        };
        let remaining = stops.len() + unregistered;
        for stop in stops {
            stop.cancel(CancelReason::Shutdown);
        }
        self.idle().await;
        DrainReport {
            finished: started.saturating_sub(remaining),
            aborted: remaining,
        }
    }

    /// Resolves when no turn is admitted: a turn counts from its admission, not from its registration in `live`.
    async fn idle(&self) {
        loop {
            let notified = self.shared.idle.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.shared.lock().admitted == 0 {
                return;
            }
            notified.await;
        }
    }

    /// A snapshot of the slots and the queue.
    #[must_use]
    pub fn stats(&self) -> SupervisorStats {
        let state = self.shared.lock();
        SupervisorStats {
            interactive: state.interactive,
            background: state.background,
            queued: state.queue.len(),
            detached: state.detached,
        }
    }
}

impl fmt::Debug for Supervisor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Supervisor")
            .field("stats", &self.stats())
            .finish_non_exhaustive()
    }
}

/// A supervised turn: its events, its outcome and a way to cancel it.
///
/// Dropping the handle does not cancel the turn: the supervisor owns its life, and the watchdog bounds it.
/// A handle whose event channel fills up (`event_buffer`) is detached: the events stop, the turn goes on, and
/// `outcome` still returns its result.
pub struct TurnHandle {
    turn_id: TurnId,
    events: mpsc::Receiver<AgentEvent>,
    outcome: oneshot::Receiver<Result<RunOutcome, AgentError>>,
    stop: StopHandle,
}

impl TurnHandle {
    /// The turn's id.
    #[must_use]
    pub fn turn_id(&self) -> &TurnId {
        &self.turn_id
    }

    /// The next event, or `None` when the turn is over or the consumer was detached.
    pub async fn next_event(&mut self) -> Option<AgentEvent> {
        self.events.recv().await
    }

    /// Cancels the turn. The first reason given is kept.
    pub fn cancel(&self, reason: CancelReason) {
        self.stop.cancel(reason);
    }

    /// Waits for the turn to end and returns its outcome. Events still queued are dropped.
    ///
    /// # Errors
    ///
    /// The turn's own `AgentError`, and `AgentError::Internal` when a panic escaped it.
    pub async fn outcome(self) -> Result<RunOutcome, AgentError> {
        let Self {
            events, outcome, ..
        } = self;
        drop(events);
        outcome
            .await
            .unwrap_or_else(|_| Err(AgentError::internal("the supervisor dropped the turn")))
    }
}

impl fmt::Debug for TurnHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TurnHandle")
            .field("turn_id", &self.turn_id)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::error::StoreError;
    use crate::ids::{BoxFuture, SessionId};
    use crate::obs::tests::tracing_subscriber_shim::{Capture, set_default, with_default};
    use crate::session::{HistoryStore, LoadReport, MemoryStore, Record, SessionState};
    use llm_discovery_client::Message;

    #[test]
    fn defaults_are_the_documented_values() {
        let c = SupervisorConfig::default();
        assert!(c.max_interactive.is_none());
        assert_eq!(c.background_slots.get(), 1);
        assert_eq!(c.background_reserve, 0);
        assert_eq!(c.turn_timeout, Some(Duration::from_secs(600)));
        assert_eq!(c.grace, Duration::from_secs(60));
        assert_eq!(c.event_buffer, 256);
        let tuned = SupervisorConfig::new()
            .with_max_interactive(NonZeroUsize::new(2))
            .with_background_slots(NonZeroUsize::new(3).unwrap())
            .with_background_reserve(1)
            .with_turn_timeout(None)
            .with_grace(Duration::from_secs(1))
            .with_event_buffer(8);
        assert_eq!(
            (
                tuned.background_slots.get(),
                tuned.background_reserve,
                tuned.event_buffer
            ),
            (3, 1, 8)
        );
        assert!(tuned.turn_timeout.is_none() && tuned.max_interactive.is_some());
    }

    #[test]
    fn validate_refuses_a_zero_buffer_and_a_zero_timeout() {
        assert!(SupervisorConfig::new().validate().is_ok());
        assert!(Supervisor::try_new(SupervisorConfig::new()).is_ok());
        let buffer = SupervisorConfig::new().with_event_buffer(0);
        assert_eq!(
            buffer.validate().unwrap_err().option,
            "supervisor.event_buffer"
        );
        assert!(Supervisor::try_new(buffer).is_err());
        let timeout = SupervisorConfig::new().with_turn_timeout(Some(Duration::ZERO));
        assert_eq!(
            timeout.validate().unwrap_err().option,
            "supervisor.turn_timeout"
        );
        assert!(
            SupervisorConfig::new()
                .with_turn_timeout(None)
                .validate()
                .is_ok()
        );
    }

    #[test]
    fn admission_messages_say_what_to_do() {
        insta::assert_snapshot!(
            "admission_errors",
            [
                AdmissionError::SessionBusy,
                AdmissionError::NoSlot,
                AdmissionError::Closed
            ]
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("\n")
        );
        assert_eq!(DrainReport::default().aborted, 0);
        assert_eq!(SupervisorStats::default().queued, 0);
    }

    fn capacity(slots: usize, reserve: usize) -> usize {
        let config = SupervisorConfig::new()
            .with_background_slots(NonZeroUsize::new(slots).unwrap())
            .with_background_reserve(reserve);
        Supervisor::new(config).shared.background_capacity()
    }

    #[test]
    fn the_reserve_is_kept_free_but_one_background_turn_can_always_run() {
        assert_eq!(capacity(1, 0), 1);
        assert_eq!(capacity(2, 1), 1);
        assert_eq!(capacity(3, 1), 2);
        assert_eq!(capacity(1, 1), 1);
        assert_eq!(capacity(2, 5), 1);
    }

    #[test]
    fn a_missing_turn_timeout_is_logged_and_the_default_is_not() {
        let quiet = Capture::default();
        let lines = Arc::clone(&quiet.lines);
        with_default(quiet, || {
            let _ = Supervisor::new(SupervisorConfig::new());
        });
        assert!(lines.lock().unwrap().is_empty());

        let loud = Capture::default();
        let lines = Arc::clone(&loud.lines);
        with_default(loud, || {
            let _ = Supervisor::new(SupervisorConfig::new().with_turn_timeout(None));
        });
        let lines = lines.lock().unwrap();
        assert_eq!(lines.len(), 1, "{lines:?}");
        assert!(lines[0].starts_with("WARN"), "{lines:?}");
        assert!(lines[0].contains("turn_timeout"), "{lines:?}");
    }

    fn explode() -> Result<RunOutcome, AgentError> {
        panic!("canary-7f3a9c")
    }

    /// A turn that wrote its human record, then panics in a way no seam guard caught (layer 3, D90).
    #[test]
    fn a_panic_that_escapes_the_turn_ends_internal_closes_the_store_and_logs_no_payload() {
        let capture = Capture::default();
        let lines = Arc::clone(&capture.lines);
        let (first, result, records, supervisor) = with_default(capture, || {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            runtime.block_on(async {
                let store: Arc<dyn HistoryStore> = Arc::new(MemoryStore::new());
                let session =
                    Session::open_or_create(Arc::clone(&store), SessionId::new("p").unwrap())
                        .await
                        .unwrap()
                        .session;
                let supervisor = Supervisor::new(SupervisorConfig::new());
                let turn = TurnId::generate();
                session
                    .append(NewRecord::message(turn.clone(), Message::human("hi")))
                    .await
                    .unwrap();
                let admitted = supervisor.admit(&session, Class::Interactive).unwrap();
                let busy = admitted.busy;
                let mut handle = supervisor.spawn_turn(
                    &session,
                    turn,
                    StopHandle::new(),
                    admitted.lease,
                    admitted.slot,
                    move |_feed| async move {
                        let _busy = busy;
                        explode()
                    },
                );
                let first = handle.next_event().await;
                let result = handle.outcome().await;
                let records = store.load(session.id()).await.unwrap().0.records;
                (first, result, records, supervisor)
            })
        });
        assert!(matches!(
            first,
            Some(AgentEvent::Failed(AgentError::Internal { .. }))
        ));
        assert!(matches!(result, Err(AgentError::Internal { .. })));
        let ends: Vec<_> = records
            .iter()
            .filter(|r| matches!(r, Record::TurnEnd { .. }))
            .collect();
        assert_eq!(ends.len(), 1, "{records:?}");
        assert!(matches!(
            ends[0],
            Record::TurnEnd {
                stop: StopReason::Cancelled {
                    reason: CancelReason::Interrupted
                },
                recovered: true,
                ..
            }
        ));
        assert_eq!(supervisor.stats(), SupervisorStats::default());
        let lines = lines.lock().unwrap();
        assert!(
            lines.iter().any(|l| l.contains("turn panicked")),
            "{lines:?}"
        );
        assert!(
            !lines.iter().any(|l| l.contains("canary")),
            "the payload leaked: {lines:?}"
        );
    }

    #[tokio::test]
    async fn a_closed_supervisor_refuses_before_it_looks_at_the_session() {
        let supervisor = Supervisor::new(SupervisorConfig::new());
        supervisor.stop_all(CancelReason::Shutdown);
        let session = Session::transient();
        assert_eq!(
            supervisor.admit(&session, Class::Interactive).err(),
            Some(AdmissionError::Closed)
        );
        // the refused call did not take the session
        assert!(session.begin().is_some());
        assert_eq!(
            supervisor.drain(Duration::from_secs(1)).await,
            DrainReport::default()
        );
    }

    #[test]
    fn a_lease_dropped_while_queued_leaves_the_queue_and_frees_the_next_waiter() {
        let supervisor = Supervisor::new(SupervisorConfig::new());
        let (a, b) = (Session::transient(), Session::transient());
        let first = supervisor.admit(&a, Class::Background).unwrap();
        let second = supervisor.admit(&b, Class::Background).unwrap();
        assert_eq!(supervisor.stats().queued, 1);
        assert_eq!(supervisor.stats().background, 1);
        drop(second.lease);
        assert_eq!(supervisor.stats().queued, 0);
        drop(first.lease);
        assert_eq!(supervisor.stats(), SupervisorStats::default());
    }

    #[test]
    fn a_lease_dropped_after_its_grant_gives_the_slot_back() {
        let supervisor = Supervisor::new(SupervisorConfig::new());
        let session = Session::transient();
        let granted = supervisor.admit(&session, Class::Background).unwrap();
        assert_eq!(supervisor.stats().background, 1);
        // the grant is already given, but the task never saw it
        drop(granted.slot);
        drop(granted.lease);
        assert_eq!(supervisor.stats(), SupervisorStats::default());
    }

    #[test]
    fn a_grant_nobody_received_is_given_back_once_by_its_lease() {
        let config = SupervisorConfig::new().with_background_slots(NonZeroUsize::new(2).unwrap());
        let supervisor = Supervisor::new(config);
        let admit = |_: usize| {
            supervisor
                .admit(&Session::transient(), Class::Background)
                .unwrap()
        };
        let (a, b, c, d, e) = (admit(0), admit(1), admit(2), admit(3), admit(4));
        let counts = || {
            let stats = supervisor.stats();
            (stats.background, stats.queued)
        };
        assert_eq!(counts(), (2, 3));
        // c's task is gone before its grant arrives (a cancelled queued turn), and its lease is still alive
        drop(c.slot);
        drop(a.lease);
        // the grant went to c and failed; c's lease holds that slot until it drops, so d keeps waiting
        assert_eq!(
            counts(),
            (2, 2),
            "the slot was given back twice or too early"
        );
        drop(c.lease);
        assert_eq!(counts(), (2, 1), "the slot went on to d");
        for lease in [b.lease, d.lease, e.lease] {
            drop(lease);
            assert!(supervisor.stats().background <= 2);
        }
        assert_eq!(supervisor.stats(), SupervisorStats::default());
    }

    #[tokio::test(start_paused = true)]
    async fn drain_waits_for_a_turn_that_is_admitted_but_not_yet_registered() {
        let supervisor = Supervisor::new(SupervisorConfig::new());
        let session = Session::transient();
        let admitted = supervisor.admit(&session, Class::Interactive).unwrap();
        let drainer = {
            let supervisor = supervisor.clone();
            tokio::spawn(async move { supervisor.drain(Duration::from_secs(60)).await })
        };
        for _ in 0..10 {
            tokio::task::yield_now().await;
        }
        assert!(
            !drainer.is_finished(),
            "drain returned while a turn was admitted"
        );
        drop(admitted);
        let report = drainer.await.unwrap();
        assert_eq!(
            report,
            DrainReport {
                finished: 1,
                aborted: 0
            }
        );
    }

    #[tokio::test]
    async fn a_turn_registered_after_stop_all_is_cancelled_with_shutdown() {
        let supervisor = Supervisor::new(SupervisorConfig::new());
        let session = Session::transient();
        let admitted = supervisor.admit(&session, Class::Interactive).unwrap();
        // stop_all runs between admission and registration: the turn is not in `live` for it
        supervisor.stop_all(CancelReason::Shutdown);
        let stop = StopHandle::new();
        let watcher = stop.clone();
        let busy = admitted.busy;
        let turn = TurnId::generate();
        let handle = supervisor.spawn_turn(
            &session,
            turn.clone(),
            stop,
            admitted.lease,
            admitted.slot,
            move |_feed| async move {
                let _busy = busy;
                watcher.token().cancelled().await;
                let reason = watcher.reason().unwrap_or(CancelReason::User);
                Ok(RunOutcome::new(turn, StopReason::Cancelled { reason }))
            },
        );
        let outcome = handle.outcome().await.unwrap();
        assert!(
            matches!(
                outcome.stop,
                StopReason::Cancelled {
                    reason: CancelReason::Shutdown
                }
            ),
            "{:?}",
            outcome.stop
        );
        assert_eq!(supervisor.stats(), SupervisorStats::default());
    }

    #[tokio::test(start_paused = true)]
    async fn a_turn_that_finished_before_the_abort_keeps_its_result() {
        // no timers: the task is finished before the abort, which is the race the grace period can hit
        let own = TurnId::generate();
        let mut done = tokio::spawn({
            let own = own.clone();
            async move { Ok(RunOutcome::new(own, StopReason::Completed)) }
        });
        while !done.is_finished() {
            tokio::task::yield_now().await;
        }
        match abort_and_settle(&mut done).await {
            Ended::Done(result) => assert!((*result).unwrap().stop.is_completed()),
            _ => panic!("a finished turn lost its result"),
        }

        let mut failed = tokio::spawn(async { Err(AgentError::internal("x")) });
        while !failed.is_finished() {
            tokio::task::yield_now().await;
        }
        match abort_and_settle(&mut failed).await {
            Ended::Done(result) => assert!((*result).is_err()),
            _ => panic!("a failed turn lost its error"),
        }

        let mut panicked = tokio::spawn(async { explode() });
        while !panicked.is_finished() {
            tokio::task::yield_now().await;
        }
        assert!(matches!(
            abort_and_settle(&mut panicked).await,
            Ended::Panicked
        ));

        // a task that is still running is taken by the abort
        let mut running = tokio::spawn(std::future::pending::<Result<RunOutcome, AgentError>>());
        assert!(matches!(
            abort_and_settle(&mut running).await,
            Ended::Aborted
        ));
    }

    /// A store whose appends stop answering after the first `allowed` ones.
    struct Hangs {
        inner: MemoryStore,
        allowed: usize,
        seen: AtomicUsize,
    }

    impl HistoryStore for Hangs {
        fn load<'a>(
            &'a self,
            id: &'a SessionId,
        ) -> BoxFuture<'a, Result<(SessionState, LoadReport), StoreError>> {
            self.inner.load(id)
        }

        fn append<'a>(
            &'a self,
            id: &'a SessionId,
            record: NewRecord,
        ) -> BoxFuture<'a, Result<Record, StoreError>> {
            Box::pin(async move {
                if self.seen.fetch_add(1, Ordering::SeqCst) >= self.allowed {
                    std::future::pending::<()>().await;
                }
                self.inner.append(id, record).await
            })
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_store_that_hangs_while_the_turn_is_closed_does_not_hold_the_lease() {
        let store: Arc<dyn HistoryStore> = Arc::new(Hangs {
            inner: MemoryStore::new(),
            allowed: 1,
            seen: AtomicUsize::new(0),
        });
        let session = Session::open_or_create(store, SessionId::new("h").unwrap())
            .await
            .unwrap()
            .session;
        let config = SupervisorConfig::new().with_grace(Duration::from_secs(5));
        let supervisor = Supervisor::new(config);
        let turn = TurnId::generate();
        session
            .append(NewRecord::message(
                turn.clone(),
                Message::human("CANARY-hung-store-3317"),
            ))
            .await
            .unwrap();
        let sink = Capture::default();
        let _logs = set_default(sink.clone());
        let admitted = supervisor.admit(&session, Class::Interactive).unwrap();
        let busy = admitted.busy;
        let handle = supervisor.spawn_turn(
            &session,
            turn,
            StopHandle::new(),
            admitted.lease,
            admitted.slot,
            move |_feed| async move {
                let _busy = busy;
                explode()
            },
        );
        let result = tokio::time::timeout(Duration::from_secs(600), handle.outcome())
            .await
            .expect("the close is bounded by the grace period");
        assert!(matches!(result, Err(AgentError::Internal { .. })));
        assert_eq!(supervisor.stats(), SupervisorStats::default());
        // the timeout is logged once, with the turn id and no content
        let lines = sink.lines.lock().unwrap().clone();
        let timed_out: Vec<&String> = lines
            .iter()
            .filter(|line| line.contains("did not answer in time"))
            .collect();
        assert_eq!(timed_out.len(), 1, "{lines:?}");
        assert!(timed_out[0].starts_with("WARN "), "{}", timed_out[0]);
        assert!(
            !lines.iter().any(|line| line.contains("CANARY")),
            "no content in the logs: {lines:?}"
        );
        // drain returns at once: nothing is left admitted
        assert_eq!(
            supervisor.drain(Duration::from_secs(1)).await,
            DrainReport::default()
        );
    }

    #[tokio::test]
    async fn a_background_turn_that_panics_gives_its_slot_to_the_next_one() {
        let supervisor = Supervisor::new(SupervisorConfig::new());
        let (first, second) = (Session::transient(), Session::transient());
        let a = supervisor.admit(&first, Class::Background).unwrap();
        let b = supervisor.admit(&second, Class::Background).unwrap();
        assert_eq!(
            (supervisor.stats().background, supervisor.stats().queued),
            (1, 1)
        );
        let (busy_a, busy_b) = (a.busy, b.busy);
        let panicking = supervisor.spawn_turn(
            &first,
            TurnId::generate(),
            StopHandle::new(),
            a.lease,
            a.slot,
            move |_feed| async move {
                let _busy = busy_a;
                explode()
            },
        );
        let own = TurnId::generate();
        let next = {
            let own = own.clone();
            supervisor.spawn_turn(
                &second,
                own.clone(),
                StopHandle::new(),
                b.lease,
                b.slot,
                move |_feed| async move {
                    let _busy = busy_b;
                    Ok(RunOutcome::new(own, StopReason::Completed))
                },
            )
        };
        assert!(matches!(
            panicking.outcome().await,
            Err(AgentError::Internal { .. })
        ));
        // the waiter ran in the slot the panicked turn gave up
        assert!(next.outcome().await.unwrap().stop.is_completed());
        assert_eq!(supervisor.stats(), SupervisorStats::default());
    }

    #[tokio::test]
    async fn an_admission_dropped_before_its_turn_starts_frees_everything() {
        // a launch that fails after admission drops what admission handed out
        let supervisor = Supervisor::new(SupervisorConfig::new());
        let session = Session::transient();
        let admitted = supervisor.admit(&session, Class::Background).unwrap();
        assert!(session.begin().is_none(), "admission took the session");
        assert_eq!(supervisor.stats().background, 1);
        drop(admitted);
        assert_eq!(supervisor.stats(), SupervisorStats::default());
        assert!(session.begin().is_some(), "the session is free again");
        assert_eq!(
            supervisor.drain(Duration::from_secs(1)).await,
            DrainReport::default()
        );
    }
}
