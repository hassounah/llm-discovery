//! `delete_file` and `move_file` through the `Tool` trait, with a hook on the worker thread (0012, P3.2: dt11,
//! dt15 and the stop bridge). Unix only: the hook points are those of the unix resolver. The folder-scan cells of
//! dt11 and dt15 (i) need the scan of P1d and are written in P3.4.

use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::json;

use super::access::{FsAccess, FsLimits};
use super::delete::DeleteFile;
use super::key::{DELETE_TOOL, MOVE_TOOL};
use super::move_file::MoveFile;
use crate::fs_sandbox::hooks::{At, on};
use crate::fs_sandbox::{Access, Sandbox};
use crate::testing::tool_context;
use crate::tool::{Tool, ToolError};
use crate::{ToolCall, ToolOutput};

/// Sent when the worker ends: the closure drops what the hook returned.
struct Done(Sender<()>);

impl Drop for Done {
    fn drop(&mut self) {
        let _ = self.0.send(());
    }
}

/// The three channels of a blocked worker: it says it has arrived, waits to be let go, and says it is done.
struct Gate {
    reached: Arc<Mutex<Receiver<()>>>,
    go: Sender<()>,
    done: Receiver<()>,
}

/// Installs a hook at `at` that blocks the worker until the gate lets it go.
fn gate(access: &FsAccess, at: At) -> Gate {
    let (reached_tx, reached) = channel();
    let (go, go_rx) = channel();
    let (done_tx, done) = channel();
    let go_rx = Arc::new(Mutex::new(go_rx));
    access.set_worker_hook_for_test(move || {
        let (reached, go_rx) = (reached_tx.clone(), Arc::clone(&go_rx));
        let installed = on(at, move || {
            let _ = reached.send(());
            let _ = go_rx.lock().unwrap().recv();
        });
        Box::new((installed, Done(done_tx.clone())))
    });
    Gate {
        reached: Arc::new(Mutex::new(reached)),
        go,
        done,
    }
}

impl Gate {
    /// Waits until the worker is at the hook. It waits on the blocking pool, so it works on a paused clock too.
    async fn arrived(&self) {
        let reached = Arc::clone(&self.reached);
        tokio::task::spawn_blocking(move || {
            reached
                .lock()
                .unwrap()
                .recv_timeout(Duration::from_secs(10))
                .unwrap();
        })
        .await
        .unwrap();
    }

    /// Lets the worker go and waits until it has ended.
    fn release_and_wait(&self) {
        self.go.send(()).unwrap();
        self.done.recv_timeout(Duration::from_secs(10)).unwrap();
    }
}

fn access_for(tmp: &tempfile::TempDir) -> FsAccess {
    FsAccess::new(Sandbox::for_dir(tmp.path(), Access::ReadWrite).unwrap())
        .with_delete_and_move(true)
}

fn message(result: Result<ToolOutput, ToolError>) -> String {
    match result {
        Err(ToolError::Failed { message }) => message,
        other => panic!("expected a failure, got {other:?}"),
    }
}

/// dt15 (ii): a turn cancel while the worker is at the unlink gives `Stopped`, and the file stays. The bridge
/// stores the flag and keeps awaiting the worker; the true result comes back.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn dt15_ii_a_cancel_before_the_unlink_stops_the_delete() {
    let tmp = tempfile::tempdir().unwrap();
    std::fs::write(tmp.path().join("a.txt"), "x").unwrap();
    let access = access_for(&tmp);
    let gate = gate(&access, At::BeforeUnlink);
    let cx = tool_context((), "c1");
    let token = cx.cancel().clone();
    let tool = DeleteFile::new(access);
    let running = tokio::spawn(async move {
        let call = ToolCall::new("c1", DELETE_TOOL, json!({"path": "a.txt"}));
        Tool::<()>::call(&tool, call, cx).await
    });
    gate.arrived().await;
    token.cancel();
    tokio::time::sleep(Duration::from_millis(300)).await;
    gate.release_and_wait();
    let text = message(running.await.unwrap());
    assert!(text.contains("stopped before anything changed"), "{text}");
    assert!(tmp.path().join("a.txt").exists());
}

/// dt15 (i, file variant): the same for a move, at the commit of the rename; nothing is at `to`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn dt15_i_a_cancel_before_the_rename_stops_the_move() {
    let tmp = tempfile::tempdir().unwrap();
    std::fs::write(tmp.path().join("a.txt"), "x").unwrap();
    let access = access_for(&tmp);
    let gate = gate(&access, At::BeforeRename);
    let cx = tool_context((), "c1");
    let token = cx.cancel().clone();
    let tool = MoveFile::new(access);
    let running = tokio::spawn(async move {
        let call = ToolCall::new("c1", MOVE_TOOL, json!({"from": "a.txt", "to": "b.txt"}));
        Tool::<()>::call(&tool, call, cx).await
    });
    gate.arrived().await;
    token.cancel();
    tokio::time::sleep(Duration::from_millis(300)).await;
    gate.release_and_wait();
    let text = message(running.await.unwrap());
    assert!(text.contains("stopped before anything changed"), "{text}");
    assert!(tmp.path().join("a.txt").exists() && !tmp.path().join("b.txt").exists());
}

/// dt15 (i, folder): a cancel while the worker is past the scan of a folder move stops it before the commit, and
/// the folder is where it was.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn dt15_i_a_cancel_after_the_scan_stops_a_folder_move() {
    let tmp = tempfile::tempdir().unwrap();
    std::fs::create_dir(tmp.path().join("d")).unwrap();
    std::fs::write(tmp.path().join("d/x.txt"), "x").unwrap();
    let access = access_for(&tmp);
    let gate = gate(&access, At::AfterScan);
    let cx = tool_context((), "c1");
    let token = cx.cancel().clone();
    let tool = MoveFile::new(access);
    let running = tokio::spawn(async move {
        let call = ToolCall::new("c1", MOVE_TOOL, json!({"from": "d", "to": "e"}));
        Tool::<()>::call(&tool, call, cx).await
    });
    gate.arrived().await;
    token.cancel();
    tokio::time::sleep(Duration::from_millis(300)).await;
    gate.release_and_wait();
    let text = message(running.await.unwrap());
    assert!(text.contains("stopped before anything changed"), "{text}");
    assert!(tmp.path().join("d/x.txt").exists() && !tmp.path().join("e").exists());
}

/// dt11 (folder): a timeout while the scan is done and the worker waits gives `TIMED_OUT_MAYBE` for the move; the
/// dropped future sets the flag, so the worker ends `Stopped` and nothing moves afterwards (D431).
#[tokio::test(start_paused = true)]
async fn dt11_a_folder_move_that_times_out_is_stopped_afterwards() {
    let tmp = tempfile::tempdir().unwrap();
    std::fs::create_dir(tmp.path().join("d")).unwrap();
    std::fs::write(tmp.path().join("d/x.txt"), "x").unwrap();
    let access = access_for(&tmp);
    let gate = gate(&access, At::AfterScan);
    let tool = MoveFile::new(access);
    let cx = tool_context((), "c1");
    let running = tokio::spawn(async move {
        let call = ToolCall::new("c1", MOVE_TOOL, json!({"from": "d", "to": "e"}));
        Tool::<()>::call(&tool, call, cx).await
    });
    gate.arrived().await;
    tokio::time::advance(Duration::from_secs(30)).await;
    let text = message(running.await.unwrap());
    assert_eq!(
        text,
        "from \"d\" to \"e\": timed out; it may still have been moved; check both names with list_files."
    );
    gate.release_and_wait();
    assert!(tmp.path().join("d/x.txt").exists() && !tmp.path().join("e").exists());
}

/// F2: a call that times out while every permit is held never started: it says so and nothing changed. A move
/// names both paths; a delete names its one.
#[tokio::test(start_paused = true)]
async fn f2_a_timeout_with_every_permit_held_says_nothing_started() {
    let tmp = tempfile::tempdir().unwrap();
    std::fs::write(tmp.path().join("a.txt"), "x").unwrap();
    std::fs::write(tmp.path().join("m.txt"), "x").unwrap();
    let access = access_for(&tmp).with_limits(FsLimits::new().with_max_concurrent(1));
    let _held = Arc::clone(access.permits()).acquire_owned().await.unwrap();
    let delete = DeleteFile::new(access.clone());
    let delete_call = ToolCall::new("c1", DELETE_TOOL, json!({"path": "a.txt"}));
    let delete_cx = tool_context((), "c1");
    let deleting =
        tokio::spawn(async move { Tool::<()>::call(&delete, delete_call, delete_cx).await });
    let moving_tool = MoveFile::new(access);
    let move_call = ToolCall::new("c2", MOVE_TOOL, json!({"from": "m.txt", "to": "n.txt"}));
    let move_cx = tool_context((), "c2");
    let moving =
        tokio::spawn(async move { Tool::<()>::call(&moving_tool, move_call, move_cx).await });
    tokio::time::advance(Duration::from_secs(30)).await;
    assert_eq!(
        message(deleting.await.unwrap()),
        "a.txt: timed out before it started; nothing was changed."
    );
    assert_eq!(
        message(moving.await.unwrap()),
        "from \"m.txt\" to \"n.txt\": timed out before it started; nothing was changed."
    );
    assert!(tmp.path().join("a.txt").exists() && tmp.path().join("m.txt").exists());
}

/// A cancel that is not delivered until after the commit reports the true result: the worker is let go with no
/// cancel, so the call succeeds (the bridge never aborts).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_call_that_is_not_cancelled_finishes() {
    let tmp = tempfile::tempdir().unwrap();
    std::fs::write(tmp.path().join("a.txt"), "x").unwrap();
    let access = access_for(&tmp);
    let gate = gate(&access, At::BeforeUnlink);
    let tool = DeleteFile::new(access);
    let cx = tool_context((), "c1");
    let running = tokio::spawn(async move {
        let call = ToolCall::new("c1", DELETE_TOOL, json!({"path": "a.txt"}));
        Tool::<()>::call(&tool, call, cx).await
    });
    gate.arrived().await;
    gate.release_and_wait();
    assert_eq!(
        running.await.unwrap().unwrap(),
        ToolOutput::text("deleted a.txt (1 bytes).")
    );
    assert!(!tmp.path().join("a.txt").exists());
}

/// A token that is already cancelled when the call starts: nothing changes.
#[tokio::test]
async fn a_cancel_before_the_start_changes_nothing() {
    let tmp = tempfile::tempdir().unwrap();
    std::fs::write(tmp.path().join("a.txt"), "x").unwrap();
    let access = access_for(&tmp);
    let cx = tool_context((), "c1");
    cx.cancel().cancel();
    let call = ToolCall::new("c1", DELETE_TOOL, json!({"path": "a.txt"}));
    let text = message(Tool::<()>::call(&DeleteFile::new(access), call, cx).await);
    assert!(text.contains("stopped before anything changed"), "{text}");
    assert!(tmp.path().join("a.txt").exists());
}

/// dt11 (file variant): a timeout while the worker waits gives `TIMED_OUT_MAYBE`; the dropped future sets the
/// flag, so when the worker is let go it ends with `Stopped` and the file is intact.
#[tokio::test(start_paused = true)]
async fn dt11_a_timeout_says_it_may_have_happened_and_the_work_stops() {
    let tmp = tempfile::tempdir().unwrap();
    std::fs::write(tmp.path().join("a.txt"), "x").unwrap();
    let access = access_for(&tmp);
    let gate = gate(&access, At::BeforeUnlink);
    let tool = DeleteFile::new(access);
    let cx = tool_context((), "c1");
    let running = tokio::spawn(async move {
        let call = ToolCall::new("c1", DELETE_TOOL, json!({"path": "a.txt"}));
        Tool::<()>::call(&tool, call, cx).await
    });
    gate.arrived().await;
    // the clock does not run by itself while the worker is blocked: move it past the tool's own timer
    tokio::time::advance(Duration::from_secs(10)).await;
    let text = message(running.await.unwrap());
    assert_eq!(
        text,
        "a.txt: timed out; it may still have been deleted; check with list_files."
    );
    gate.release_and_wait();
    assert!(tmp.path().join("a.txt").exists(), "the work was stopped");
}
