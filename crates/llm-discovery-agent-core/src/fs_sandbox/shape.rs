//! Step 1 of the checks (D135): the shape of a path string.
//!
//! 1 to `MAX_PATH_BYTES` bytes, at most `MAX_COMPONENT_BYTES` per component, at most `MAX_COMPONENTS`
//! components, and no control, format, line-separator or invisible character. A bad input is never echoed
//! (`SandboxError::path`). This file does no I/O. Owner of the body: step 2.

use super::display;
use super::error::{SandboxError, SandboxErrorKind};
use super::{MAX_COMPONENT_BYTES, MAX_COMPONENTS, MAX_PATH_BYTES};

/// Checks the shape of `path`.
///
/// Components are the non-empty parts between `/` or `\`, on every platform: a `\` is refused later by the
/// syntax rules where it matters, and splitting on it here only makes the size rules stricter.
pub(super) fn check(path: &str) -> Result<(), SandboxError> {
    if path.is_empty() {
        return Err(SandboxError::path(SandboxErrorKind::Empty));
    }
    if path.len() > MAX_PATH_BYTES {
        return Err(SandboxError::path(SandboxErrorKind::TooLong));
    }
    if path.chars().any(display::is_hidden) {
        return Err(SandboxError::path(SandboxErrorKind::ControlCharacter));
    }
    let mut count = 0usize;
    for component in path.split(['/', '\\']).filter(|c| !c.is_empty()) {
        if component.len() > MAX_COMPONENT_BYTES {
            return Err(SandboxError::path(SandboxErrorKind::ComponentTooLong));
        }
        count += 1;
    }
    if count > MAX_COMPONENTS {
        return Err(SandboxError::path(SandboxErrorKind::TooManyComponents));
    }
    Ok(())
}
