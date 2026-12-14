//! Per-origin limits (TRD 4.10, D34, D63, D94): one priority limiter per request origin, in a handle that pools
//! share on purpose. No process-global state.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use llm_discovery_client::Url;
use tokio::sync::oneshot;

use crate::config::Priority;

/// How many calls may run against one origin at a time. Shareable across pools; no global state (D94).
///
/// Clones share the limiters and the configuration: a limit set through one handle applies to all of them.
///
/// # Example
///
/// ```
/// use std::num::NonZeroUsize;
/// use llm_discovery_agent_core::OriginLimits;
///
/// let limits = OriginLimits::new().with_default(NonZeroUsize::new(2).unwrap());
/// assert_eq!(limits.default_permits().get(), 2);
/// ```
#[derive(Debug, Clone)]
pub struct OriginLimits {
    shared: Arc<Shared>,
}

#[derive(Debug)]
struct Shared {
    config: Mutex<Config>,
    limiters: Mutex<HashMap<String, Arc<Limiter>>>,
}

#[derive(Debug)]
struct Config {
    default: NonZeroUsize,
    per_origin: BTreeMap<String, NonZeroUsize>,
}

impl Config {
    fn permits_for(&self, key: &str) -> NonZeroUsize {
        self.per_origin.get(key).copied().unwrap_or(self.default)
    }
}

/// The key of an origin: scheme, host and port, with a default port made explicit (a path never matters).
pub(crate) fn origin_key(url: &Url) -> String {
    let origin = url.origin();
    if origin.is_tuple() {
        origin.ascii_serialization()
    } else {
        url.as_str().to_owned()
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl OriginLimits {
    /// One permit per origin (D63).
    #[must_use]
    pub fn new() -> Self {
        Self {
            shared: Arc::new(Shared {
                config: Mutex::new(Config {
                    default: NonZeroUsize::MIN,
                    per_origin: BTreeMap::new(),
                }),
                limiters: Mutex::new(HashMap::new()),
            }),
        }
    }

    /// Sets the default permits per origin. The change reaches every clone of this handle.
    #[must_use]
    pub fn with_default(self, permits: NonZeroUsize) -> Self {
        lock(&self.shared.config).default = permits;
        self.apply_config();
        self
    }

    /// Sets the permits of one origin (the path of `origin` is ignored). The change reaches every clone.
    #[must_use]
    pub fn with_limit(self, origin: &Url, permits: NonZeroUsize) -> Self {
        lock(&self.shared.config)
            .per_origin
            .insert(origin_key(origin), permits);
        self.apply_config();
        self
    }

    /// The default permits.
    #[must_use]
    pub fn default_permits(&self) -> NonZeroUsize {
        lock(&self.shared.config).default
    }

    /// The permits of `origin`.
    #[must_use]
    pub fn permits_for(&self, origin: &Url) -> NonZeroUsize {
        lock(&self.shared.config).permits_for(&origin_key(origin))
    }

    /// Whether `other` is a clone of this handle (the same limiters).
    #[cfg_attr(not(test), allow(dead_code))] // read by the builder's tests
    pub(crate) fn same_as(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.shared, &other.shared)
    }

    /// Re-reads the configuration into the limiters that exist already.
    fn apply_config(&self) {
        let limiters: Vec<(String, Arc<Limiter>)> = lock(&self.shared.limiters)
            .iter()
            .map(|(key, limiter)| (key.clone(), Arc::clone(limiter)))
            .collect();
        let config = lock(&self.shared.config);
        for (key, limiter) in limiters {
            limiter.set_capacity(config.permits_for(&key).get());
        }
    }

    fn limiter(&self, key: &str) -> Arc<Limiter> {
        let capacity = lock(&self.shared.config).permits_for(key).get();
        Arc::clone(
            lock(&self.shared.limiters)
                .entry(key.to_owned())
                .or_insert_with(|| Arc::new(Limiter::new(capacity))),
        )
    }

    /// Waits for the right to make one call to `origin` (D34). An unknown origin is not limited. The permit
    /// is released when it is dropped; dropping the future first gives up the place in the queue. The future
    /// is ready on its first poll when the origin has room.
    pub(crate) async fn acquire(&self, origin: Option<&Url>, priority: Priority) -> LimitPermit {
        let Some(origin) = origin else {
            return LimitPermit::none();
        };
        self.limiter(&origin_key(origin)).acquire(priority).await
    }
}

impl Default for OriginLimits {
    fn default() -> Self {
        Self::new()
    }
}

/// A granted permit; the place is given back on drop.
#[derive(Debug)]
pub(crate) struct LimitPermit {
    held: Option<(Arc<Limiter>, Priority)>,
}

impl LimitPermit {
    fn none() -> Self {
        Self { held: None }
    }
}

impl Drop for LimitPermit {
    fn drop(&mut self) {
        if let Some((limiter, priority)) = self.held.take() {
            limiter.release(priority);
        }
    }
}

/// One origin's priority limiter: interactive waiters go before background ones, and at most one background
/// call runs at a time (D34).
#[derive(Debug)]
struct Limiter {
    state: Mutex<LimiterState>,
}

#[derive(Debug)]
struct LimiterState {
    capacity: usize,
    in_use: usize,
    background_in_use: usize,
    next_id: u64,
    waiters: VecDeque<Waiter>,
}

#[derive(Debug)]
struct Waiter {
    id: u64,
    priority: Priority,
    grant: oneshot::Sender<()>,
}

impl LimiterState {
    /// Whether a call of `priority` may start now.
    fn has_room(&self, priority: Priority) -> bool {
        self.in_use < self.capacity
            && (priority == Priority::Interactive || self.background_in_use == 0)
    }

    fn take(&mut self, priority: Priority) {
        self.in_use += 1;
        if priority == Priority::Background {
            self.background_in_use += 1;
        }
    }

    /// Grants the places that are free, interactive waiters first.
    fn dispatch(&mut self) {
        loop {
            let next = self
                .waiters
                .iter()
                .position(|w| w.priority == Priority::Interactive && self.has_room(w.priority))
                .or_else(|| {
                    self.waiters.iter().position(|w| {
                        w.priority == Priority::Background && self.has_room(w.priority)
                    })
                });
            let Some(index) = next else { return };
            let Some(waiter) = self.waiters.remove(index) else {
                return;
            };
            self.take(waiter.priority);
            // A receiver that is gone already finds its place taken and gives it back when it is dropped
            let _ = waiter.grant.send(());
        }
    }

    fn give_back(&mut self, priority: Priority) {
        self.in_use = self.in_use.saturating_sub(1);
        if priority == Priority::Background {
            self.background_in_use = self.background_in_use.saturating_sub(1);
        }
        self.dispatch();
    }
}

/// A waiter that is dropped before it is granted leaves the queue; one that was granted gives its place back.
struct WaitGuard {
    limiter: Arc<Limiter>,
    id: u64,
    priority: Priority,
    rx: oneshot::Receiver<()>,
    done: bool,
}

impl Drop for WaitGuard {
    fn drop(&mut self) {
        if self.done {
            return;
        }
        let mut state = lock(&self.limiter.state);
        match state.waiters.iter().position(|w| w.id == self.id) {
            Some(index) => {
                state.waiters.remove(index);
                state.dispatch();
            }
            // not in the queue any more: the place was granted and nobody will use it
            None => state.give_back(self.priority),
        }
    }
}

impl Limiter {
    fn new(capacity: usize) -> Self {
        Self {
            state: Mutex::new(LimiterState {
                capacity,
                in_use: 0,
                background_in_use: 0,
                next_id: 0,
                waiters: VecDeque::new(),
            }),
        }
    }

    fn set_capacity(&self, capacity: usize) {
        let mut state = lock(&self.state);
        state.capacity = capacity;
        state.dispatch();
    }

    fn release(&self, priority: Priority) {
        lock(&self.state).give_back(priority);
    }

    async fn acquire(self: Arc<Self>, priority: Priority) -> LimitPermit {
        let (id, rx) = {
            let mut state = lock(&self.state);
            if state.has_room(priority) {
                state.take(priority);
                drop(state);
                return LimitPermit {
                    held: Some((self, priority)),
                };
            }
            let (grant, rx) = oneshot::channel();
            let id = state.next_id;
            state.next_id += 1;
            state.waiters.push_back(Waiter {
                id,
                priority,
                grant,
            });
            (id, rx)
        };
        let mut guard = WaitGuard {
            limiter: Arc::clone(&self),
            id,
            priority,
            rx,
            done: false,
        };
        // the sender is only dropped unsent when the limiter itself goes away, which cannot happen while this
        // future holds it; either way the place is not ours
        let _ = (&mut guard.rx).await;
        guard.done = true;
        LimitPermit {
            held: Some((self, priority)),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::future::Future;
    use std::pin::{Pin, pin};
    use std::task::Poll;
    use std::time::Duration;

    use super::*;

    fn url(text: &str) -> Url {
        Url::parse(text).unwrap()
    }

    fn two() -> NonZeroUsize {
        NonZeroUsize::new(2).unwrap()
    }

    /// Polls `future` once.
    async fn once<F: Future>(future: &mut Pin<&mut F>) -> Poll<F::Output> {
        std::future::poll_fn(|cx| Poll::Ready(future.as_mut().poll(cx))).await
    }

    #[test]
    fn the_default_is_one_permit_and_overrides_apply_per_origin() {
        let a = url("http://a:1/");
        let b = url("http://b:1/");
        let limits = OriginLimits::new();
        assert_eq!(limits.permits_for(&a).get(), 1);
        let limits = limits
            .with_limit(&a, NonZeroUsize::new(3).unwrap())
            .with_default(two());
        assert_eq!(limits.permits_for(&a).get(), 3);
        assert_eq!(limits.permits_for(&b).get(), 2);
        assert_eq!(OriginLimits::default().default_permits().get(), 1);
    }

    #[test]
    fn the_key_is_the_origin_not_the_url() {
        assert_eq!(
            origin_key(&url("http://h:80/v1/chat?x=1")),
            origin_key(&url("http://h/"))
        );
        assert_ne!(
            origin_key(&url("http://h:81/")),
            origin_key(&url("http://h/"))
        );
        let limits = OriginLimits::new().with_limit(&url("http://h:8080/v1"), two());
        assert_eq!(limits.permits_for(&url("http://h:8080/other")).get(), 2);
    }

    #[test]
    fn clones_share_the_configuration() {
        let limits = OriginLimits::new();
        let clone = limits.clone();
        let _ = limits.with_default(two());
        assert_eq!(clone.default_permits().get(), 2);
        assert!(clone.same_as(&clone.clone()));
        assert!(!clone.same_as(&OriginLimits::new()));
    }

    #[tokio::test]
    async fn one_permit_serializes_two_callers_and_a_drop_releases() {
        let limits = OriginLimits::new();
        let origin = url("http://h:1/");
        let first = limits.acquire(Some(&origin), Priority::Interactive).await;
        let mut second = pin!(limits.acquire(Some(&origin), Priority::Interactive));
        assert!(once(&mut second).await.is_pending());
        drop(first);
        let permit = second.await;
        drop(permit);
        // the place is free again and an unknown origin is never limited
        let _again = limits.acquire(Some(&origin), Priority::Interactive).await;
        let _a = limits.acquire(None, Priority::Interactive).await;
        let _b = limits.acquire(None, Priority::Interactive).await;
    }

    #[tokio::test]
    async fn the_first_poll_is_ready_when_there_is_room() {
        let limits = OriginLimits::new().with_default(two());
        let origin = url("http://h:1/");
        let mut one = pin!(limits.acquire(Some(&origin), Priority::Interactive));
        assert!(once(&mut one).await.is_ready());
    }

    #[tokio::test]
    async fn pools_that_share_the_handle_are_serialized_and_separate_handles_are_not() {
        let origin = url("http://h:1/");
        let shared = OriginLimits::new();
        let held = shared
            .clone()
            .acquire(Some(&origin), Priority::Interactive)
            .await;
        let mut blocked = pin!(shared.acquire(Some(&origin), Priority::Interactive));
        assert!(once(&mut blocked).await.is_pending());
        let separate = OriginLimits::new();
        let mut free = pin!(separate.acquire(Some(&origin), Priority::Interactive));
        assert!(once(&mut free).await.is_ready());
        drop(held);
        drop(blocked.await);
    }

    #[tokio::test]
    async fn interactive_waiters_go_before_background_ones() {
        let limits = OriginLimits::new();
        let origin = url("http://h:1/");
        let held = limits.acquire(Some(&origin), Priority::Interactive).await;
        let mut background = pin!(limits.acquire(Some(&origin), Priority::Background));
        assert!(once(&mut background).await.is_pending());
        let mut interactive = pin!(limits.acquire(Some(&origin), Priority::Interactive));
        assert!(once(&mut interactive).await.is_pending());
        drop(held);
        // the interactive waiter arrived later and still gets the place first
        let granted = interactive.await;
        assert!(once(&mut background).await.is_pending());
        drop(granted);
        drop(background.await);
    }

    #[tokio::test]
    async fn at_most_one_background_call_runs_at_a_time() {
        let limits = OriginLimits::new().with_default(NonZeroUsize::new(3).unwrap());
        let origin = url("http://h:1/");
        let first = limits.acquire(Some(&origin), Priority::Background).await;
        let mut second = pin!(limits.acquire(Some(&origin), Priority::Background));
        assert!(
            once(&mut second).await.is_pending(),
            "room is free but a background call runs"
        );
        let mut interactive = pin!(limits.acquire(Some(&origin), Priority::Interactive));
        assert!(once(&mut interactive).await.is_ready());
        drop(first);
        drop(second.await);
    }

    #[tokio::test]
    async fn a_dropped_waiter_leaves_the_queue() {
        let limits = OriginLimits::new();
        let origin = url("http://h:1/");
        let held = limits.acquire(Some(&origin), Priority::Interactive).await;
        {
            let mut gone = pin!(limits.acquire(Some(&origin), Priority::Interactive));
            assert!(once(&mut gone).await.is_pending());
        }
        let mut next = pin!(limits.acquire(Some(&origin), Priority::Interactive));
        assert!(once(&mut next).await.is_pending());
        drop(held);
        let granted = next.await;
        drop(granted);
        let mut after = pin!(limits.acquire(Some(&origin), Priority::Interactive));
        assert!(once(&mut after).await.is_ready(), "no place leaked");
    }

    #[tokio::test]
    async fn a_waiter_granted_and_then_dropped_gives_the_place_back() {
        let limits = OriginLimits::new();
        let origin = url("http://h:1/");
        let held = limits.acquire(Some(&origin), Priority::Interactive).await;
        {
            let mut waiting = pin!(limits.acquire(Some(&origin), Priority::Interactive));
            assert!(once(&mut waiting).await.is_pending());
            drop(held); // grants `waiting`, which has not read the grant yet
        }
        let mut after = pin!(limits.acquire(Some(&origin), Priority::Interactive));
        assert!(
            once(&mut after).await.is_ready(),
            "the granted place came back"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn raising_the_limit_wakes_the_waiters() {
        let limits = OriginLimits::new();
        let origin = url("http://h:1/");
        let _held = limits.acquire(Some(&origin), Priority::Interactive).await;
        let waiter = {
            let limits = limits.clone();
            let origin = origin.clone();
            tokio::spawn(async move {
                let _permit = limits.acquire(Some(&origin), Priority::Interactive).await;
            })
        };
        tokio::time::sleep(Duration::from_millis(10)).await;
        assert!(!waiter.is_finished());
        let _ = limits.with_default(two());
        waiter.await.unwrap();
    }
}
