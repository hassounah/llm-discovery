//! Step 2 of the checks (D136, D160): the syntax of a path, for one platform flavour.
//!
//! [`Flavor::Unix`] and [`Flavor::Windows`] are pure parsers compiled on every OS. This file does no I/O.
//! Owner of the bodies: step 2.

use super::error::{SandboxError, SandboxErrorKind};

/// Which platform's rules to apply.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Flavor {
    Unix,
    Windows,
}

impl Flavor {
    /// The flavour of the platform this code runs on.
    pub(super) fn native() -> Self {
        if cfg!(windows) {
            Flavor::Windows
        } else {
            Flavor::Unix
        }
    }
}

/// A path split into components, with `.` and empty components dropped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Parsed {
    /// Whether the path is absolute (a root on unix; a drive and root on Windows, where the drive is the
    /// first component).
    pub(super) absolute: bool,
    pub(super) components: Vec<String>,
}

/// Parses `path` under the rules of `flavor`. The 8.3 short-name shape is refused on both flavours (D160).
pub(super) fn parse(path: &str, flavor: Flavor) -> Result<Parsed, SandboxError> {
    let _ = (path, flavor);
    Err(SandboxError::path(SandboxErrorKind::Unimplemented)) // STUB(step 2)
}

/// The single-component rule for the name of a `SandboxDir` child: not empty, `.` or `..`, no separator,
/// and the syntax rules of the platform flavour.
pub(super) fn check_child(name: &str) -> Result<(), SandboxError> {
    let _ = name;
    Err(SandboxError::path(SandboxErrorKind::Unimplemented)) // STUB(step 2)
}
