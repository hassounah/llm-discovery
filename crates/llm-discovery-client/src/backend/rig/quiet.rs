//! Keeps the backend library's own tracing records out of the caller's subscriber.
//!
//! The library writes server-supplied text into its records verbatim, before this crate can scrub it: an
//! in-band stream error message, an unknown finish reason, a tool-call id, the id and model of a reply.
//! Such text can echo the API key and carry control characters. So, unless the caller asks for them
//! (`ClientOptions::backend_logs`), every call into the library is polled under a no-op dispatcher: its
//! events are dropped and the spans it opens are disabled.
//!
//! The library calls back into this crate's transport, whose own records are scrubbed and wanted. [`quiet`]
//! therefore remembers the caller's dispatcher while it polls, and [`audible`] puts it back around the
//! transport. The two always run on the same thread, one inside the other, so a thread-local carries it.
//! No part of the library spawns a task (true of the version in use), so nothing escapes the wrapper; the
//! canary's default phase fails on any backend record, so an upgrade that spawns would be caught. The
//! thread-local also needs the transport call to run in the same poll: the canary's check for the client's
//! own request record catches a change that moves it to another task.

use std::cell::RefCell;
use std::future::{self, Future};
use std::pin::pin;
use std::sync::OnceLock;

use tracing::dispatcher::{self, Dispatch};
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Metadata, Subscriber};

thread_local! {
    /// The dispatcher the caller had when [`quiet`] last started polling on this thread.
    static CALLER: RefCell<Option<Dispatch>> = const { RefCell::new(None) };
}

/// Puts the previous value of [`CALLER`] back, also when the polled code panics.
struct Restore(Option<Dispatch>);

impl Drop for Restore {
    fn drop(&mut self) {
        CALLER.with(|cell| *cell.borrow_mut() = self.0.take());
    }
}

/// A subscriber that wants nothing.
struct Silent;

impl Subscriber for Silent {
    fn enabled(&self, _: &Metadata<'_>) -> bool {
        false
    }
    fn new_span(&self, _: &Attributes<'_>) -> Id {
        Id::from_u64(1)
    }
    fn record(&self, _: &Id, _: &Record<'_>) {}
    fn record_follows_from(&self, _: &Id, _: &Id) {}
    fn event(&self, _: &Event<'_>) {}
    fn enter(&self, _: &Id) {}
    fn exit(&self, _: &Id) {}
}

/// The dispatcher that drops everything.
///
/// It is built with [`Dispatch::new`] and not [`Dispatch::none`] on purpose. `tracing` caches, per log
/// site, whether any subscriber wants it, and while the process has one dispatcher only, it asks the
/// current one. A site first reached under `Dispatch::none()` would then be cached as "nobody wants it" for
/// the caller's subscriber as well, for good. A real dispatcher makes `tracing` ask all of them, so a site
/// reached here stays on for the caller wherever it runs.
fn silent() -> &'static Dispatch {
    static SILENT: OnceLock<Dispatch> = OnceLock::new();
    SILENT.get_or_init(|| Dispatch::new(Silent))
}

/// Runs `f` with the backend library's records dropped.
pub(super) fn silenced<R>(f: impl FnOnce() -> R) -> R {
    let caller = dispatcher::get_default(Dispatch::clone);
    let _restore = Restore(CALLER.with(|cell| cell.replace(Some(caller))));
    dispatcher::with_default(silent(), f)
}

/// Polls `future` with the backend library's records dropped, unless `backend_logs` asks for them.
pub(super) async fn quiet<F: Future>(backend_logs: bool, future: F) -> F::Output {
    if backend_logs {
        return future.await;
    }
    let mut future = pin!(future);
    future::poll_fn(|cx| silenced(|| future.as_mut().poll(cx))).await
}

/// Runs `f` under the caller's dispatcher, if it is inside [`silenced`]; as it is otherwise.
fn restored<R>(f: impl FnOnce() -> R) -> R {
    match CALLER.with(|cell| cell.borrow().clone()) {
        Some(caller) => dispatcher::with_default(&caller, f),
        None => f(),
    }
}

/// Polls `future` under the caller's dispatcher: for this crate's own code that the library calls.
pub(super) async fn audible<F: Future>(future: F) -> F::Output {
    let mut future = pin!(future);
    future::poll_fn(|cx| restored(|| future.as_mut().poll(cx))).await
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use tracing::span::{Attributes, Id, Record};
    use tracing::{Event, Metadata, Subscriber};

    use super::*;

    /// Counts events.
    #[derive(Clone, Default)]
    struct Count(Arc<AtomicUsize>);

    impl Subscriber for Count {
        fn enabled(&self, _: &Metadata<'_>) -> bool {
            true
        }
        fn new_span(&self, _: &Attributes<'_>) -> Id {
            Id::from_u64(1)
        }
        fn record(&self, _: &Id, _: &Record<'_>) {}
        fn record_follows_from(&self, _: &Id, _: &Id) {}
        fn event(&self, _: &Event<'_>) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
        fn enter(&self, _: &Id) {}
        fn exit(&self, _: &Id) {}
    }

    fn seen(count: &Count) -> usize {
        count.0.load(Ordering::SeqCst)
    }

    #[test]
    fn a_silenced_call_drops_events_and_an_unsilenced_one_keeps_them() {
        let count = Count::default();
        let _guard = tracing::subscriber::set_default(count.clone());
        silenced(|| tracing::warn!("dropped"));
        assert_eq!(seen(&count), 0);
        tracing::warn!("kept");
        assert_eq!(seen(&count), 1);
    }

    #[test]
    fn audible_code_inside_a_silenced_call_reaches_the_caller() {
        let count = Count::default();
        let _guard = tracing::subscriber::set_default(count.clone());
        let inner = async {
            tracing::warn!("dropped");
            audible(async { tracing::warn!("kept") }).await;
            tracing::warn!("dropped again");
        };
        futures_util::FutureExt::now_or_never(quiet(false, inner)).expect("ready");
        assert_eq!(seen(&count), 1);
    }

    #[test]
    fn with_the_option_on_nothing_is_dropped() {
        let count = Count::default();
        let _guard = tracing::subscriber::set_default(count.clone());
        let inner = async {
            tracing::warn!("kept");
            audible(async { tracing::warn!("kept too") }).await;
        };
        futures_util::FutureExt::now_or_never(quiet(true, inner)).expect("ready");
        assert_eq!(seen(&count), 2);
    }

    #[test]
    fn the_caller_is_restored_after_a_panic() {
        let count = Count::default();
        let _guard = tracing::subscriber::set_default(count.clone());
        let outcome = std::panic::catch_unwind(|| silenced(|| panic!("boom")));
        assert!(outcome.is_err());
        CALLER.with(|cell| assert!(cell.borrow().is_none()));
        tracing::warn!("kept");
        assert_eq!(seen(&count), 1);
    }
}
