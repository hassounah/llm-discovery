//! Step 6 of the checks (D140, D157): the fixed deny set.
//!
//! Pure rules over folded components. They run on the raw anchored form before any syscall, on the canonical
//! form, and on the real path after an open. This file does no I/O. Owner of the bodies: step 3.

use super::error::{DenyKind, Op};

/// The deny rule that `full` hits for `op`, if any. `full` is the whole anchored component list: the entry's
/// own components, then the path below it.
pub(super) fn evaluate(full: &[&str], op: Op) -> Option<DenyKind> {
    let _ = (full, op);
    None // STUB(step 3)
}

/// Whether no dir at `full` may ever be offered as "always": the dir is in or under a system, protected,
/// secret or auto-run rule. The stub fails closed.
pub(super) fn is_dir_never_eligible(full: &[&str]) -> bool {
    let _ = full;
    true // STUB(step 3): fails closed
}
