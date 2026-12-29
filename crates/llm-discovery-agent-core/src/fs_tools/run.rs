//! What the six tools share (TRD 4.4): the permit and the blocking pool, the stop signal, the argument ranges and
//! the way a sandbox refusal reaches the model. Nothing here knows a tool's own rules.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use llm_discovery::CancelToken;

use super::access::FsAccess;
use crate::fs_sandbox::SandboxError;
use crate::tool::ToolError;

/// The text of a work item that panicked or was lost.
const LOST: &str = "the file tool stopped before it finished";

/// When a blocking run must stop: the turn was cancelled, the call timed out (its future was dropped), or the
/// caller said so. Cheap to ask, so a walk asks it per entry and a read per 64 KiB.
#[derive(Debug, Clone)]
pub(super) struct Stop {
    flag: Arc<AtomicBool>,
    token: CancelToken,
}

impl Stop {
    /// A stop that nothing sets: for the unit rows that call a tool's core directly.
    #[cfg(test)]
    pub(super) fn never() -> Self {
        Self {
            flag: Arc::new(AtomicBool::new(false)),
            token: CancelToken::new(),
        }
    }

    /// A stop that `token` sets.
    #[cfg(test)]
    pub(super) fn from_token(token: &CancelToken) -> Self {
        Self {
            flag: Arc::new(AtomicBool::new(false)),
            token: token.clone(),
        }
    }

    /// Whether the run must end now.
    pub(super) fn is_set(&self) -> bool {
        self.flag.load(Ordering::Relaxed) || self.token.is_cancelled()
    }
}

/// Sets the stop flag when the call's future is dropped (the tool timeout), so the blocking work ends within one
/// entry and its permit is free again.
struct StopOnDrop(Arc<AtomicBool>);

impl Drop for StopOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

/// Runs `work` on the blocking pool while holding one of the access's permits, which the closure owns, so the
/// permit is released when the work ends and not when the future is dropped (B1 handoff 2 and 13).
///
/// # Errors
///
/// What `work` returns, `Cancelled` when the turn was cancelled first, and `Failed` when the work was lost.
pub(super) async fn blocking<T, F>(
    access: &FsAccess,
    cancel: &CancelToken,
    work: F,
) -> Result<T, ToolError>
where
    T: Send + 'static,
    F: FnOnce(&Stop) -> Result<T, ToolError> + Send + 'static,
{
    let permit = Arc::clone(access.permits())
        .acquire_owned()
        .await
        .map_err(|_| ToolError::failed(LOST))?;
    let flag = Arc::new(AtomicBool::new(false));
    let _guard = StopOnDrop(Arc::clone(&flag));
    let stop = Stop {
        flag,
        token: cancel.clone(),
    };
    let handle = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        work(&stop)
    });
    match handle.await {
        Ok(result) => result,
        Err(_) => Err(ToolError::failed(LOST)),
    }
}

/// [`blocking`] for `delete_file` and `move_file`, whose work takes the stop **flag** itself, because
/// `RemoveOptions::with_stop` and `RenameOptions::with_stop` take an `Arc<AtomicBool>` (D431, SP-H1).
///
/// **Cancel semantics (checked in `tool/dispatcher.rs`).** A turn cancel does **not** drop the tool's future at
/// once: the dispatcher lets it run for `cancel_grace` and drops it only after that; a timeout and the turn's
/// deadline drop it at once, which sets the flag through `StopOnDrop`. So on a cancel the future is still
/// awaited, and nothing would set the flag during the grace. This function does: `cancelled()` stores the flag
/// and the handle is **awaited to the end**, so the true result of the work is returned (a commit that was
/// already issued is reported as done). It spawns no task and aborts nothing. A token that is already cancelled
/// resolves at once, which covers a cancel before the start.
///
/// # Errors
///
/// What `work` returns, and `Failed` when the work was lost.
///
/// `started` is set at the top of the blocking closure, once the permit is held and the worker thread runs. The
/// caller reads it on a timeout to tell a call that never started from one that may have changed something.
pub(super) async fn blocking_with_flag<T, F>(
    access: &FsAccess,
    cancel: &CancelToken,
    started: Arc<AtomicBool>,
    work: F,
) -> Result<T, ToolError>
where
    T: Send + 'static,
    F: FnOnce(Arc<AtomicBool>) -> Result<T, ToolError> + Send + 'static,
{
    let permit = Arc::clone(access.permits())
        .acquire_owned()
        .await
        .map_err(|_| ToolError::failed(LOST))?;
    // a cancel that came before the start is in the flag before the worker exists
    let flag = Arc::new(AtomicBool::new(cancel.is_cancelled()));
    #[cfg(test)]
    probe::remember(access, &flag);
    let _guard = StopOnDrop(Arc::clone(&flag));
    let worker_flag = Arc::clone(&flag);
    let mut handle = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        started.store(true, Ordering::SeqCst);
        work(worker_flag)
    });
    let joined = tokio::select! {
        done = &mut handle => done,
        () = cancel.cancelled() => {
            flag.store(true, Ordering::SeqCst);
            handle.await
        }
    };
    joined.unwrap_or_else(|_| Err(ToolError::failed(LOST)))
}

/// The stop flag of the last `blocking_with_flag` call of an access, so a row can poll it instead of sleeping.
/// Keyed by the access's permits, so rows that run side by side do not meet.
#[cfg(test)]
pub(super) mod probe {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock, PoisonError};
    use std::time::{Duration, Instant};

    use super::{Arc, AtomicBool, FsAccess, Ordering};

    fn slots() -> &'static Mutex<HashMap<usize, Arc<AtomicBool>>> {
        static SLOTS: OnceLock<Mutex<HashMap<usize, Arc<AtomicBool>>>> = OnceLock::new();
        SLOTS.get_or_init(Mutex::default)
    }

    fn key(access: &FsAccess) -> usize {
        Arc::as_ptr(access.permits()) as usize
    }

    pub(super) fn remember(access: &FsAccess, flag: &Arc<AtomicBool>) {
        slots()
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(key(access), Arc::clone(flag));
    }

    /// Waits, at most ten seconds, until the stop flag of the access's last call is set.
    #[cfg_attr(not(unix), allow(dead_code))] // only the unix rows (manage_calls) poll it
    pub(in crate::fs_tools) async fn flag_set(access: &FsAccess) {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let set = slots()
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .get(&key(access))
                .is_some_and(|flag| flag.load(Ordering::SeqCst));
            if set {
                return;
            }
            assert!(Instant::now() < deadline, "the stop flag was never set");
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    }
}

/// An argument that is in `lo..=hi`, or `default` when it is absent. A failure names the field and the range, never
/// the value (D24).
///
/// # Errors
///
/// `InvalidArguments` when the value is out of range.
pub(super) fn in_range(
    field: &str,
    value: Option<u32>,
    default: u32,
    lo: u32,
    hi: u32,
) -> Result<usize, ToolError> {
    let value = value.unwrap_or(default);
    if (lo..=hi).contains(&value) {
        Ok(usize::try_from(value).unwrap_or(usize::MAX))
    } else {
        Err(ToolError::invalid_arguments(&format!(
            "{field} must be between {lo} and {hi}"
        )))
    }
}

/// A sandbox refusal or failure as the model reads it: the sandbox's own text, which never holds a path outside the
/// allowed folders.
pub(super) fn refuse(error: SandboxError) -> ToolError {
    ToolError::failed(error)
}

/// `bytes` as `4.1 KB`: binary units, one decimal from the second unit on.
pub(super) fn human_size(bytes: u64) -> String {
    const UNITS: [&str; 4] = ["KB", "MB", "GB", "TB"];
    if bytes < 1024 {
        return format!("{bytes} B");
    }
    let mut size = bytes as f64 / 1024.0;
    let mut unit = 0;
    while size >= 1024.0 && unit + 1 < UNITS.len() {
        size /= 1024.0;
        unit += 1;
    }
    format!("{size:.1} {}", UNITS[unit])
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::super::access::FsLimits;
    use super::super::fixture::Tree;
    use super::*;

    mod rows {
        use std::sync::atomic::AtomicUsize;

        use super::*;

        #[test]
        fn sizes_read_like_a_file_manager() {
            assert_eq!(human_size(0), "0 B");
            assert_eq!(human_size(1023), "1023 B");
            assert_eq!(human_size(1024), "1.0 KB");
            assert_eq!(human_size(4200), "4.1 KB");
            assert_eq!(human_size(3 << 20), "3.0 MB");
            assert_eq!(human_size(5 << 30), "5.0 GB");
            assert!(human_size(u64::MAX).ends_with("TB"));
        }

        #[test]
        fn ranges_name_the_field_and_never_the_value() {
            assert_eq!(in_range("limit", None, 50, 1, 200).unwrap(), 50);
            assert_eq!(in_range("limit", Some(200), 50, 1, 200).unwrap(), 200);
            for bad in [0, 201, u32::MAX] {
                let error = in_range("limit", Some(bad), 50, 1, 200).unwrap_err();
                // the same text for every bad value: the value is not in it
                assert_eq!(
                    error.to_string(),
                    "invalid arguments: limit must be between 1 and 200",
                    "{bad}"
                );
            }
        }

        fn access(max_concurrent: usize) -> FsAccess {
            let tree = Tree::new();
            let sandbox = tree.sandbox.clone();
            // the tree is dropped here; these rows never touch the disk
            FsAccess::new(sandbox).with_limits(FsLimits::new().with_max_concurrent(max_concurrent))
        }

        /// F12: 8 calls at once with `max_concurrent` 4: at most 4 run, and 4 do.
        #[tokio::test]
        async fn f12_at_most_max_concurrent_runs_are_in_flight() {
            let access = access(4);
            let now = Arc::new(AtomicUsize::new(0));
            let peak = Arc::new(AtomicUsize::new(0));
            let token = CancelToken::new();
            let tasks: Vec<_> = (0..8)
                .map(|_| {
                    let (access, token) = (access.clone(), token.clone());
                    let (now, peak) = (Arc::clone(&now), Arc::clone(&peak));
                    tokio::spawn(async move {
                        blocking(&access, &token, move |_| {
                            let inside = now.fetch_add(1, Ordering::SeqCst) + 1;
                            peak.fetch_max(inside, Ordering::SeqCst);
                            std::thread::sleep(Duration::from_millis(40));
                            now.fetch_sub(1, Ordering::SeqCst);
                            Ok(())
                        })
                        .await
                    })
                })
                .collect();
            for task in tasks {
                task.await.unwrap().unwrap();
            }
            assert_eq!(peak.load(Ordering::SeqCst), 4);
            assert_eq!(access.permits().available_permits(), 4);
        }

        /// F11: a cancel reaches the work, which ends within one look at the stop, and the permit is free again.
        #[tokio::test]
        async fn f11_a_cancel_ends_the_work_and_frees_the_permit() {
            let access = access(2);
            let token = CancelToken::new();
            let canceller = token.clone();
            tokio::spawn(async move {
                tokio::time::sleep(Duration::from_millis(30)).await;
                canceller.cancel();
            });
            let started = Instant::now();
            let result: Result<(), ToolError> = blocking(&access, &token, |stop| {
                while !stop.is_set() {
                    std::thread::sleep(Duration::from_millis(1));
                }
                Err(ToolError::Cancelled)
            })
            .await;
            assert!(matches!(result, Err(ToolError::Cancelled)));
            assert!(started.elapsed() < Duration::from_secs(2));
            assert_eq!(access.permits().available_permits(), 2);
        }

        /// A call whose future is dropped (the tool timeout) stops its work and gives the permit back.
        #[tokio::test]
        async fn a_dropped_call_stops_its_work_and_frees_the_permit() {
            let access = access(1);
            let token = CancelToken::new();
            let ended = Arc::new(AtomicBool::new(false));
            let flag = Arc::clone(&ended);
            let call = blocking(&access, &token, move |stop| {
                while !stop.is_set() {
                    std::thread::sleep(Duration::from_millis(1));
                }
                flag.store(true, Ordering::SeqCst);
                Ok(())
            });
            let timed_out = tokio::time::timeout(Duration::from_millis(30), call).await;
            assert!(timed_out.is_err());
            for _ in 0..200 {
                if access.permits().available_permits() == 1 {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            assert!(ended.load(Ordering::SeqCst), "the work saw the stop");
            assert_eq!(access.permits().available_permits(), 1);
        }

        #[test]
        fn the_stop_follows_the_token_and_the_flag() {
            let token = CancelToken::new();
            let stop = Stop::from_token(&token);
            assert!(!stop.is_set());
            token.cancel();
            assert!(stop.is_set());
            assert!(!Stop::never().is_set());
        }
    }
}
