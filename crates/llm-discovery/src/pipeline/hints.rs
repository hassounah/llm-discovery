//! T0 Hints (TRD 3.6, plan step 3.4).
//!
//! The driver prepares the hints before `Started` (merging `hints` and `cached_hints`, resolving
//! names and applying the scope guard, see `driver::prepare_hints`) and feeds the accepted ones in.
//! This stage reports each as `HintFound` and forwards it. The driver waits for the stage to end
//! before it starts any network stage, so every `HintFound` precedes every `HostAlive`, `PortOpen`
//! and later event.
//!
//! The stage opens no connection: where a hint goes next (Identify's hint lane, or a single-port
//! sweep job) is the driver's wiring, not T0's.

use super::stage::StageCtx;
use crate::event::ScanEvent;
use crate::target::Hint;

/// T0: emits `HintFound` for every hint, then forwards it.
///
/// Returns when the input closes, or as soon as the scan is cancelled or a receiver is gone.
pub(crate) async fn run_hints(mut ctx: StageCtx<Hint, Hint>) {
    loop {
        let hint = tokio::select! {
            biased;
            () = ctx.cancel.cancelled() => return,
            next = ctx.input.recv() => match next {
                Some(hint) => hint,
                None => return,
            },
        };
        ctx.stats.update(|s| s.items_in += 1);
        let found = ScanEvent::HintFound { hint: hint.clone() };
        if !ctx.events.send(found).await {
            return;
        }
        ctx.stats.update(|s| s.items_out += 1);
        let sent = tokio::select! {
            sent = ctx.output.send(hint) => sent.is_ok(),
            () = ctx.cancel.cancelled() => false,
        };
        if !sent {
            return;
        }
    }
}

#[cfg(test)]
mod tests;
