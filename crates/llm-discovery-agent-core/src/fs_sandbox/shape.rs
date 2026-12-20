//! Step 1 of the checks (D135): the shape of a path string.
//!
//! 1 to `MAX_PATH_BYTES` bytes, at most `MAX_COMPONENT_BYTES` per component, at most `MAX_COMPONENTS`
//! components, and no control, format, line-separator or invisible character. A bad input is never echoed
//! (`SandboxError::path`). This file does no I/O. Owner of the body: step 2.

use super::error::{SandboxError, SandboxErrorKind};

/// Checks the shape of `path`.
pub(super) fn check(path: &str) -> Result<(), SandboxError> {
    let _ = path;
    Err(SandboxError::path(SandboxErrorKind::Unimplemented)) // STUB(step 2)
}
