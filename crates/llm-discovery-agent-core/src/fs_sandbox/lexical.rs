//! The tool-side front half and the policy-side `check` (steps 3 to 6 of the checks).
//!
//! This is the one file that may call `Rest::mint(`, so every path that reaches a resolver has passed the deny
//! check first (D156, PS-H2). The `check-deps` scan enforces that. This file does no file-system I/O itself;
//! `check` reaches the file system only through `canonical::probe`. Owner of the bodies: step 3.

use super::error::{Op, SandboxError};
use super::permit::Rest;

/// Mints the permit for `rest` below `full`, running the deny check, and shows `input` in a refusal.
pub(super) fn mint(
    full: &[&str],
    rest: Vec<String>,
    op: Op,
    input: &str,
) -> Result<Rest, SandboxError> {
    Rest::mint(full, rest, op).map_err(|error| error.with_input(input))
}
