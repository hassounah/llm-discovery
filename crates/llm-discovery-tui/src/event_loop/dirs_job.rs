//! The `/dirs` work the loop owns (TRD 3.8, plan I1, D327, D328, D347, D351, D352).
//!
//! Loading the rows and the previews are one-shot. The apply is a state machine the loop drives: every step is a
//! future built on the loop from loop-owned state, spawned with a [`DirsMsg`] sender, and its answer comes back on
//! the dirs arm. Nothing here blocks the loop, so the screen keeps drawing and Ctrl-C keeps working.
//!
//! The steps, in order:
//!
//! 1. **Fence.** [`begin`] takes the right to apply ([`ChatBackend::begin_apply`]) on the loop, before anything is
//!    spawned and before the next event is read, so no turn starts in the gap. It collects the run ends of every
//!    conversation, then stops the running turn, which closes its book, so no prompt is open and no Always can be
//!    answered once the fence moves the epoch (PS-H2, ID37). The fence runs first.
//! 2. **Revoke, round 1,** in every conversation, awaited.
//! 3. **Wait for the end of every conversation's latest run,** up to [`RUN_END_BOUND`]; a run that does not end
//!    is aborted.
//! 4. **Revoke, round 2,** built only now, so the grants a run recorded in the window are found.
//! 5. **Change the hub, then the store** ([`ChatBackend::apply_dirs`]).
//! 6. **Note.** Dropping the ticket clears the applying flag, on every path.
//!
//! A step whose task is lost (a panic, an abort) sends [`DirsMsg::StepLost`] from a drop guard, and the job moves
//! on, so the flag is always cleared.

use std::collections::HashSet;
use std::future::Future;

use tokio::sync::mpsc;
use tokio::task::JoinSet;

use super::{ChatRun, Conversations};
use crate::app::{App, Effect};
use crate::chat::ask::{AncestorGrant, DirEdit, DirLifetime, DirRow, GrantAction};
use crate::chat::{
    ApplyNote, ApplyResult, ApplyTicket, ChatBackend, DirsMsg, DirsSnapshot, RUN_END_BOUND,
    RevokeFuture, RevokeReport, RunEnd, RunEndOutcome, StoreError, copy,
};

/// The step numbers a [`DirsMsg::StepLost`] names. 0 is the load, which is not part of the apply.
const STEP_LOAD: u8 = 0;
const STEP_FENCE: u8 = 1;
const STEP_REVOKE_1: u8 = 2;
const STEP_RUN_END: u8 = 3;
const STEP_REVOKE_2: u8 = 4;
const STEP_APPLY: u8 = 5;

/// What the loop lends the `/dirs` work for one call.
pub(super) struct Ctx<'a> {
    /// The conversations that take no more turns until `/new` (ID25).
    pub refused: &'a mut HashSet<(String, String)>,
    /// The last rows that loaded well, kept for a load that is lost (G3, backend L3).
    pub last_dirs: &'a mut Option<DirsSnapshot>,
    pub app: &'a mut App,
    pub backend: &'a dyn ChatBackend,
    pub conversations: &'a mut Conversations,
    pub chat_run: &'a mut Option<ChatRun>,
    pub tx: &'a mpsc::Sender<DirsMsg>,
}

/// Where the apply is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Step {
    Fencing,
    Revoking1,
    AwaitingRunEnd,
    Revoking2,
    Applying,
}

/// A running apply. Dropping it drops the ticket, which clears the applying flag.
pub(super) struct DirsJob {
    step: Step,
    edits: Vec<DirEdit>,
    ticket: ApplyTicket,
    ancestors: Vec<AncestorGrant>,
    stopped: bool,
    /// The run ends collected before the running turn was stopped. They are kept, so a lost wait can abort them.
    ends: Vec<RunEnd>,
    run: RunEndOutcome,
    /// Revokes that failed or were lost in the second round, which is the one that decides whether a grant may
    /// still be live (ID25). A failure in the first round is made good by the second.
    round2_errors: usize,
}

impl DirsJob {
    fn new(edits: Vec<DirEdit>, ticket: ApplyTicket) -> Self {
        Self {
            step: Step::Fencing,
            edits,
            ticket,
            ancestors: Vec::new(),
            stopped: false,
            ends: Vec::new(),
            run: RunEndOutcome::Ended,
            round2_errors: 0,
        }
    }
}

/// Collects every conversation's latest run end, then stops the running turn, which closes its book. Called before
/// the fence is spawned: once the epoch moves, no prompt is open, so no Always can be answered and saved after the
/// tombstones (PS-H2 keeps the order: the ends are collected before the stop).
fn stop_the_run(state: &mut DirsJob, cx: &mut Ctx<'_>) {
    state.ends = cx
        .conversations
        .values()
        .filter_map(|c| c.run_end())
        .collect();
    if cx.chat_run.is_some() {
        super::end_run(cx.app, cx.chat_run, cx.conversations, super::Stop::Stop);
        state.stopped = true;
    }
}

/// Sends [`DirsMsg::StepLost`] when it is dropped armed: the step's task panicked or was aborted.
struct LostGuard {
    tx: mpsc::Sender<DirsMsg>,
    step: u8,
    armed: bool,
}

impl Drop for LostGuard {
    fn drop(&mut self) {
        if self.armed {
            // A full channel cannot happen with one job and at most one message in flight per step.
            let _ = self.tx.try_send(DirsMsg::StepLost { step: self.step });
        }
    }
}

/// Spawns `work` and sends what it returns; a task that never returns sends `StepLost`.
fn spawn_step(
    tx: &mpsc::Sender<DirsMsg>,
    step: u8,
    work: impl Future<Output = DirsMsg> + Send + 'static,
) {
    let guard = LostGuard {
        tx: tx.clone(),
        step,
        armed: true,
    };
    let tx = tx.clone();
    tokio::spawn(async move {
        // the whole guard moves into the task, so it drops with the task however the task ends
        let mut guard = guard;
        let msg = work.await;
        guard.armed = false;
        let _ = tx.send(msg).await;
    });
}

/// Folds the rows of this run's conversations into the saved and command-line rows: one row per path, the widest
/// mode and lifetime, every status tag.
fn merge_rows(base: Vec<DirRow>, extra: Vec<DirRow>) -> Vec<DirRow> {
    fn rank(l: DirLifetime) -> u8 {
        match l {
            DirLifetime::Saved => 2,
            DirLifetime::Run => 1,
            DirLifetime::Session => 0,
        }
    }
    let mut rows = base;
    for row in extra {
        match rows.iter_mut().find(|r| r.raw == row.raw) {
            Some(seen) => {
                if row.mode == GrantAction::Write {
                    seen.mode = GrantAction::Write;
                }
                if rank(row.lifetime) > rank(seen.lifetime) {
                    seen.lifetime = row.lifetime;
                }
                for status in row.status {
                    if !seen.status.contains(&status) {
                        seen.status.push(status);
                    }
                }
            }
            None => rows.push(row),
        }
    }
    rows
}

/// The grants of `list` once each, in order.
fn unique(list: Vec<AncestorGrant>) -> Vec<AncestorGrant> {
    let mut out: Vec<AncestorGrant> = Vec::new();
    for grant in list {
        if !out.contains(&grant) {
            out.push(grant);
        }
    }
    out
}

/// `/dirs` was opened: loads the rows off the loop and sends them back merged with every conversation's
/// session rows (D328).
pub(super) fn load(cx: &mut Ctx<'_>) {
    let session: Vec<DirRow> = cx
        .conversations
        .values()
        .flat_map(|c| c.dir_rows())
        .collect();
    let rows = cx.backend.dirs();
    spawn_step(cx.tx, STEP_LOAD, async move {
        let mut snapshot = match rows {
            Some(fut) => fut.await,
            None => DirsSnapshot::default(),
        };
        snapshot.rows = merge_rows(snapshot.rows, session);
        DirsMsg::Loaded(snapshot)
    });
}

/// Takes the notes the tools hold (a folder given twice, a store problem, a revoke that could not be undone) off
/// the loop, and sends them back to be shown as chat notes (ID35). A lost task loses only the notes.
pub(super) fn take_notes(cx: &mut Ctx<'_>) {
    let notes = cx.backend.take_notes();
    let tx = cx.tx.clone();
    tokio::spawn(async move {
        let notes = notes.await;
        if !notes.is_empty() {
            let _ = tx.send(DirsMsg::Notes(notes)).await;
        }
    });
}

/// Tells the open chat whether its file tools are on, for the status line and the `/dirs` header.
pub(super) fn feed_tools_state(cx: &mut Ctx<'_>) {
    if let Some(model) = cx.app.chat_model.clone() {
        cx.app.set_tools_state(cx.backend.tools_state(&model));
    }
}

/// The first `s`: asks every conversation what else the edits would revoke and hands the list to the app, which
/// answers with what to do next. The preview is advisory; the apply reads the real set again.
pub(super) fn preview(cx: &mut Ctx<'_>, edits: &[DirEdit]) -> Effect {
    let list: Vec<AncestorGrant> = cx
        .conversations
        .values()
        .flat_map(|c| c.related_grants(edits))
        .collect();
    cx.app.dirs_preview(unique(list))
}

/// Starts an apply of `edits`, unless one runs. `applying` is set here, on the loop, before any spawn.
pub(super) fn begin(job: &mut Option<DirsJob>, edits: Vec<DirEdit>, cx: &mut Ctx<'_>) {
    if job.is_some() {
        // The app already refuses a second apply; a job that runs keeps `applying` set and shows nothing new.
        return;
    }
    if edits.is_empty() {
        cx.app
            .dirs_not_applied(copy::DIRS_NOTHING_STAGED.to_owned());
        return;
    }
    let Some(mut ticket) = cx.backend.begin_apply(&edits) else {
        // nothing ran: no row is drawn as changed, and `applying` is cleared
        cx.app
            .dirs_not_applied(StoreError::Unavailable.reason().to_owned());
        return;
    };
    let fence = ticket.take_fence();
    let mut state = DirsJob::new(edits, ticket);
    stop_the_run(&mut state, cx);
    *job = Some(state);
    let Some(fence) = fence else {
        // A ticket without a fence has nothing to order: go straight to the revoke.
        advance(job, DirsMsg::Fenced, cx);
        return;
    };
    spawn_step(cx.tx, STEP_FENCE, async move {
        if fence.await {
            DirsMsg::Fenced
        } else {
            // a fence that failed is a fence that was lost: the same stand-in and the same count (ID37)
            DirsMsg::StepLost { step: STEP_FENCE }
        }
    });
}

/// The rows arrived. Every good load tells the chat whether saved folders can change, so a read-only store shows
/// in the Always prompt without `/dirs` being opened. A load that was lost keeps the last good rows and the last
/// `read_only`, and says so: an empty list would read as "no folders" and drop the read-only notice (G3).
fn loaded(cx: &mut Ctx<'_>, snapshot: DirsSnapshot) {
    let snapshot = if snapshot.load_failed {
        cx.app.push_chat_note(copy::DIRS_LOAD_LOST);
        cx.last_dirs.clone().unwrap_or_default()
    } else {
        *cx.last_dirs = Some(snapshot.clone());
        snapshot
    };
    cx.app.set_store_read_only(snapshot.read_only.clone());
    cx.app.dirs_loaded(snapshot);
}

/// One message from the dirs arm.
pub(super) fn on_msg(job: &mut Option<DirsJob>, msg: DirsMsg, cx: &mut Ctx<'_>) {
    match msg {
        DirsMsg::Loaded(snapshot) => loaded(cx, snapshot),
        DirsMsg::Notes(notes) => {
            for note in &notes {
                cx.app.push_chat_note(note);
            }
        }
        DirsMsg::StepLost { step: STEP_LOAD } => loaded(
            cx,
            DirsSnapshot {
                load_failed: true,
                ..DirsSnapshot::default()
            },
        ),
        DirsMsg::StepLost { step } => {
            // The lost step is replaced by an empty answer, so the job still reaches the hub change and the guard.
            // A lost revoke is an error, never a success: it may have left a grant live (ID25).
            let lost = RevokeReport {
                errors: 1,
                ..RevokeReport::default()
            };
            let stand_in = match step {
                STEP_FENCE => {
                    // no tombstones, no epoch: a save that started earlier may still land, so it counts like a
                    // failed round-2 revoke: every conversation is refused and the note says so (ID37, L1)
                    if let Some(state) = job.as_mut() {
                        state.round2_errors += 1;
                    }
                    DirsMsg::Fenced
                }
                STEP_REVOKE_1 => DirsMsg::Revoked {
                    round: 1,
                    report: lost,
                },
                STEP_RUN_END => {
                    // the wait is gone, so nothing bounds the runs any more: abort them here, so `Aborted` is true
                    if let Some(state) = job.as_ref() {
                        for end in &state.ends {
                            if let Some(abort) = &end.abort {
                                abort.abort();
                            }
                        }
                    }
                    DirsMsg::RunEnded(RunEndOutcome::Aborted)
                }
                STEP_REVOKE_2 => DirsMsg::Revoked {
                    round: 2,
                    report: lost,
                },
                // the closure may have changed the live hub before it was lost: say so, and refuse (G3, M1)
                STEP_APPLY => DirsMsg::Applied(ApplyResult::unknown()),
                _ => return,
            };
            advance(job, stand_in, cx);
        }
        other => advance(job, other, cx),
    }
}

/// The revoke futures of every conversation, awaited in order into one report. Each runs as a task of its own,
/// so one that panics is an error and the others still run (ID25).
async fn revoke_all(futures: Vec<RevokeFuture>, round: u8) -> DirsMsg {
    let mut report = RevokeReport::default();
    for fut in futures {
        match tokio::spawn(fut).await {
            Ok(one) => {
                report.revoked += one.revoked;
                report.errors += one.errors;
                report.ancestors.extend(one.ancestors);
            }
            Err(_) => report.errors += 1,
        }
    }
    DirsMsg::Revoked { round, report }
}

/// Waits for every run end; the worst outcome wins.
async fn wait_all(ends: Vec<RunEnd>) -> DirsMsg {
    let mut set = JoinSet::new();
    for end in ends {
        set.spawn(end.wait(RUN_END_BOUND));
    }
    let mut worst = RunEndOutcome::Ended;
    while let Some(done) = set.join_next().await {
        // a lost wait is as bad as an abort
        if done.unwrap_or(RunEndOutcome::Aborted) == RunEndOutcome::Aborted {
            worst = RunEndOutcome::Aborted;
        }
    }
    DirsMsg::RunEnded(worst)
}

/// Moves the job one step on.
fn advance(job: &mut Option<DirsJob>, msg: DirsMsg, cx: &mut Ctx<'_>) {
    let Some(state) = job.as_mut() else {
        return;
    };
    match (state.step, msg) {
        (Step::Fencing, DirsMsg::Fenced) => {
            let futures = round(state, cx);
            state.step = Step::Revoking1;
            spawn_step(cx.tx, STEP_REVOKE_1, revoke_all(futures, 1));
        }
        (Step::Revoking1, DirsMsg::Revoked { round: 1, report }) => {
            state.ancestors.extend(report.ancestors);
            // the ends were collected and the turn stopped in `begin`; the job keeps its own copies for an abort
            state.step = Step::AwaitingRunEnd;
            spawn_step(cx.tx, STEP_RUN_END, wait_all(state.ends.clone()));
        }
        (Step::AwaitingRunEnd, DirsMsg::RunEnded(outcome)) => {
            state.run = outcome;
            // built now, from the conversations as they are, so a chat opened meanwhile is included
            let futures = round(state, cx);
            state.step = Step::Revoking2;
            spawn_step(cx.tx, STEP_REVOKE_2, revoke_all(futures, 2));
        }
        (Step::Revoking2, DirsMsg::Revoked { round: 2, report }) => {
            state.round2_errors += report.errors;
            state.ancestors.extend(report.ancestors);
            let apply = cx.backend.apply_dirs(&state.ticket, &state.edits);
            state.step = Step::Applying;
            spawn_step(
                cx.tx,
                STEP_APPLY,
                async move { DirsMsg::Applied(apply.await) },
            );
        }
        (Step::Applying, DirsMsg::Applied(result)) => {
            let result_unknown = result.outcome_unknown;
            let note = ApplyNote {
                result,
                ancestors: unique(std::mem::take(&mut state.ancestors)),
                stopped: state.stopped,
                run: state.run,
                revoke_errors: state.round2_errors,
            };
            // a lost apply refuses like a failed round 2: a removed folder may still be live
            let unrevoked = state.round2_errors > 0 || result_unknown;
            // dropping the job drops the ticket, which clears the applying flag
            *job = None;
            if unrevoked {
                // Fail closed: a grant may still be live, so no conversation starts another turn until /new.
                // The note says so itself, from `ApplyNote.revoke_errors`.
                cx.refused.extend(cx.conversations.keys().cloned());
            }
            cx.app.dirs_applied(copy::applied_note(&note));
            // the rows come from the hub again, never from the staged edits (ID32), and the folder count in
            // the status line changed
            load(cx);
            take_notes(cx);
            feed_tools_state(cx);
        }
        // a message for a step the job is no longer in
        _ => {}
    }
}

/// The revoke futures of one round.
fn round(state: &DirsJob, cx: &Ctx<'_>) -> Vec<RevokeFuture> {
    cx.conversations
        .values()
        .map(|c| c.revoke_dir(&state.edits))
        .collect()
}

#[cfg(test)]
mod rows;
