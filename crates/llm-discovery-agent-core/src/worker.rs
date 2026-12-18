//! Which threads belong to the blocking API's private runtime (`blocking` feature, D99).
//!
//! A blocking call waits on a channel for work that runs on the private runtime. Made from one of that
//! runtime's own threads it can wait for work that needs the thread it blocks, so the blocking API refuses it
//! at once. This module is the mark that lets it tell.
//!
//! A sync closure run through `spawn_blocking` (`FnTool::blocking`, `ApproverFn::blocking`) sits on a thread of
//! the same runtime, but blocking it costs no worker, so [`off_the_workers`] lifts the mark around it.

#[cfg(feature = "blocking")]
use std::cell::Cell;

#[cfg(feature = "blocking")]
thread_local! {
    static PRIVATE_WORKER: Cell<bool> = const { Cell::new(false) };
}

/// Marks the current thread as one of the private runtime's. Called once per thread, as it starts.
#[cfg(feature = "blocking")]
pub(crate) fn mark_private_thread() {
    PRIVATE_WORKER.with(|flag| flag.set(true));
}

/// Whether the current thread is one of the private runtime's.
#[cfg(feature = "blocking")]
pub(crate) fn on_private_worker() -> bool {
    PRIVATE_WORKER.with(Cell::get)
}

/// Runs `f` with the private-runtime mark lifted: `f` is a sync closure on a blocking-pool thread, where a
/// blocking call is safe.
#[cfg(feature = "blocking")]
pub(crate) fn off_the_workers<R>(f: impl FnOnce() -> R) -> R {
    struct Restore(bool);

    impl Drop for Restore {
        fn drop(&mut self) {
            PRIVATE_WORKER.with(|flag| flag.set(self.0));
        }
    }

    let _restore = Restore(PRIVATE_WORKER.with(|flag| flag.replace(false)));
    f()
}

/// Without the `blocking` feature there is no private runtime, so there is nothing to lift.
#[cfg(not(feature = "blocking"))]
pub(crate) fn off_the_workers<R>(f: impl FnOnce() -> R) -> R {
    f()
}

#[cfg(all(test, feature = "blocking"))]
mod tests {
    use super::*;

    #[test]
    fn the_mark_is_per_thread_and_lifted_only_inside_the_closure() {
        assert!(!on_private_worker());
        std::thread::spawn(|| {
            mark_private_thread();
            assert!(on_private_worker());
            assert!(!off_the_workers(on_private_worker));
            assert!(on_private_worker(), "the mark comes back");
            let caught = std::panic::catch_unwind(|| off_the_workers(|| panic!("boom")));
            assert!(caught.is_err());
            assert!(on_private_worker(), "the mark comes back after a panic too");
        })
        .join()
        .unwrap();
        assert!(!on_private_worker(), "another thread is unmarked");
    }
}
