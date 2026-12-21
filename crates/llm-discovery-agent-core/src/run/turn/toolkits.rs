//! The three calls the turn setup makes for toolkits and grants (§3.8, D255, D244). Step 0 freezes where they are
//! called; A3, AP2 and B4 write the bodies. Each is inert until then and fails closed.

use std::path::Path;

use crate::agent::AgentInner;
use crate::ids::ToolkitName;
use crate::policy::{Grant, GrantImport};
use crate::toolkit::LoadedToolkit;

/// Runs the agent's turn-start hook with the session store's location (P-SEC-M2). The hook is the fs toolkit's
/// protection of the session files. An error from it means the protection is not in place; the fs tools then
/// refuse every write. With no hook (an agent with no fs toolkit) there is nothing to do.
///
/// Fails closed: a hook that errors never lets the turn go on as if protected. B4 writes the refusal; until then
/// the result is only reported to the caller.
pub(super) fn run_turn_start<C>(agent: &AgentInner<C>, location: Option<&Path>) -> bool {
    // STUB(0008): B4 turns an error into the refusal of every write and a warning.
    agent
        .turn_start
        .as_ref()
        .is_none_or(|hook| hook(location).is_ok())
}

/// Seeds the grants a sessionless run brings with `TurnInput::with_grants` (D244). They are held for this run
/// only and go through the same strict rules as every seed.
pub(super) fn import_run_grants<C>(agent: &AgentInner<C>, grants: Vec<Grant>) -> GrantImport {
    // STUB(0008): AP2 emits `Warning::GrantRefused` per refusal. Fail closed: every seed is refused.
    agent.grants.import_turn(&agent.policy, grants)
}

/// Restores the toolkits that were loaded when the session last ended a turn, and those the input names (§3.8,
/// OD-19). Returns the names that are loaded for this turn, in load order.
pub(super) fn restore_toolkits<C>(
    agent: &AgentInner<C>,
    snapshot: Vec<LoadedToolkit>,
    input: Vec<LoadedToolkit>,
) -> Vec<ToolkitName> {
    // STUB(0008): A3 restores from the snapshot, behind the live-grant rule of a gated toolkit. Fail closed:
    // nothing is restored.
    let _ = (agent, snapshot, input);
    Vec::new()
}
