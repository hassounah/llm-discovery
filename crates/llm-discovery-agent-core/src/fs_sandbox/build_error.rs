//! The error of building a sandbox (UX-H1, UX-H2).
//!
//! [`SandboxBuildError`] is for the developer who sets the sandbox up: its `Display` names the path that the app
//! gave, and says what is wrong with it. It is a different type from [`SandboxError`](super::SandboxError), whose
//! text goes to the model and never holds a path of the app. A build error is never shown to the model.

use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::MAX_ENTRIES;
use super::error::{DenyKind, SandboxError, SandboxErrorKind};

/// What is wrong with the way a sandbox was set up. A `match` on this enum needs a wildcard arm.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SandboxBuildErrorKind {
    /// A `protect` path is not absolute.
    NotAbsolute,
    /// A `protect` path holds a `..` component.
    ParentComponent,
    /// A `protect` path is a file system root (or a Windows drive), not a folder of the app.
    ProtectRoot,
    /// No part of a `protect` path can be resolved on this file system.
    ProtectUnresolvable,
    /// `build` was called with neither `protect` nor `no_protected_dirs`.
    ProtectionUnset,
    /// More than `MAX_ENTRIES` entries.
    TooManyEntries,
    /// An entry is in, or under, a folder that the fixed deny set never allows.
    EntryDenied(DenyKind),
    /// An entry replaces another entry for the same folder, but the folder is another one now (its identity
    /// differs).
    EntryReplaced,
    /// A path is not valid UTF-8 (a `protect` path, or the canonical form of a folder).
    NonUtf8,
    /// A folder that must be a directory is not one.
    NotADirectory,
    /// A folder could not be canonicalized or opened. See [`SandboxBuildError::io_kind`].
    Io,
}

/// Why a sandbox, an entry or a canonical folder could not be built. The text is for developers and names the
/// path that the app gave. It is not a [`SandboxError`](super::SandboxError), and it is never shown to the model.
#[derive(Debug, Clone, thiserror::Error)]
#[error("{}", self.message())]
pub struct SandboxBuildError {
    kind: SandboxBuildErrorKind,
    path: Option<PathBuf>,
    io: Option<io::ErrorKind>,
    #[source]
    source: Option<Arc<io::Error>>,
}

impl SandboxBuildError {
    /// An error of `kind` about `path`.
    pub(super) fn new(kind: SandboxBuildErrorKind, path: Option<&Path>) -> Self {
        Self {
            kind,
            path: path.map(Path::to_path_buf),
            io: None,
            source: None,
        }
    }

    /// The error of opening `path` as a folder, from the internal error of [`CanonicalDir`](super::CanonicalDir).
    pub(super) fn from_open(path: &Path, error: &SandboxError) -> Self {
        let kind = match error.kind() {
            SandboxErrorKind::NonUtf8 => SandboxBuildErrorKind::NonUtf8,
            SandboxErrorKind::NotADirectory => SandboxBuildErrorKind::NotADirectory,
            _ => SandboxBuildErrorKind::Io,
        };
        Self {
            kind,
            path: Some(path.to_path_buf()),
            io: error.io_kind(),
            source: error.source.clone(),
        }
    }

    /// What is wrong.
    pub fn kind(&self) -> SandboxBuildErrorKind {
        self.kind
    }

    /// The path the app gave, when the error is about one.
    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    /// The kind of the operating-system error behind an `Io` error, and `None` for every other kind.
    pub fn io_kind(&self) -> Option<io::ErrorKind> {
        self.io
    }

    /// The text `Display` shows.
    fn message(&self) -> String {
        let path = self
            .path
            .as_ref()
            .map_or_else(String::new, |path| path.display().to_string());
        match self.kind {
            SandboxBuildErrorKind::NotAbsolute => {
                format!("protect path `{path}` is not absolute. Give a full path")
            }
            SandboxBuildErrorKind::ParentComponent => {
                format!("protect path `{path}` holds a `..` component. Give the path without it")
            }
            SandboxBuildErrorKind::ProtectRoot => format!(
                "protect path `{path}` is a file system root, not a folder of the app. Name the app's own folder"
            ),
            SandboxBuildErrorKind::ProtectUnresolvable => format!(
                "no part of protect path `{path}` can be resolved on this file system"
            ),
            SandboxBuildErrorKind::ProtectionUnset => "neither `protect` nor `no_protected_dirs` was called. Name the app's own folders with `protect`, or say there are none with `no_protected_dirs`".to_owned(),
            SandboxBuildErrorKind::TooManyEntries => format!(
                "entry `{path}` is one too many: a sandbox holds at most {MAX_ENTRIES} entries"
            ),
            SandboxBuildErrorKind::EntryDenied(kind) => format!(
                "entry `{path}` is {}. It can never be allowed",
                match kind {
                    DenyKind::SystemDir => "in a system or kernel folder",
                    DenyKind::Protected => "in or under a protected folder of the app",
                    DenyKind::Secret => "in or under a folder of secrets",
                    DenyKind::AutoRun => "in or under a folder of build, hook or start-up files",
                }
            ),
            SandboxBuildErrorKind::EntryReplaced => format!(
                "entry `{path}` is already an entry, but its folder is another one now (it was replaced)"
            ),
            SandboxBuildErrorKind::NonUtf8 => format!("path `{path}` is not valid UTF-8"),
            SandboxBuildErrorKind::NotADirectory => format!("`{path}` is not a directory"),
            SandboxBuildErrorKind::Io => match self.io {
                Some(kind) => format!("could not open `{path}` ({kind})"),
                None => format!("could not open `{path}`"),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use std::error::Error;

    use super::*;

    const KINDS: [SandboxBuildErrorKind; 11] = [
        SandboxBuildErrorKind::NotAbsolute,
        SandboxBuildErrorKind::ParentComponent,
        SandboxBuildErrorKind::ProtectRoot,
        SandboxBuildErrorKind::ProtectUnresolvable,
        SandboxBuildErrorKind::ProtectionUnset,
        SandboxBuildErrorKind::TooManyEntries,
        SandboxBuildErrorKind::EntryDenied(DenyKind::Secret),
        SandboxBuildErrorKind::EntryReplaced,
        SandboxBuildErrorKind::NonUtf8,
        SandboxBuildErrorKind::NotADirectory,
        SandboxBuildErrorKind::Io,
    ];

    /// An exhaustive match, with no wildcard: a kind added later does not compile until it is listed here and
    /// in `KINDS`.
    fn slot(kind: SandboxBuildErrorKind) -> usize {
        match kind {
            SandboxBuildErrorKind::NotAbsolute => 0,
            SandboxBuildErrorKind::ParentComponent => 1,
            SandboxBuildErrorKind::ProtectRoot => 2,
            SandboxBuildErrorKind::ProtectUnresolvable => 3,
            SandboxBuildErrorKind::ProtectionUnset => 4,
            SandboxBuildErrorKind::TooManyEntries => 5,
            SandboxBuildErrorKind::EntryDenied(_) => 6,
            SandboxBuildErrorKind::EntryReplaced => 7,
            SandboxBuildErrorKind::NonUtf8 => 8,
            SandboxBuildErrorKind::NotADirectory => 9,
            SandboxBuildErrorKind::Io => 10,
        }
    }

    #[test]
    fn the_kind_list_covers_every_kind() {
        let slots: Vec<usize> = KINDS.iter().map(|kind| slot(*kind)).collect();
        assert_eq!(slots, (0..KINDS.len()).collect::<Vec<_>>());
    }

    /// Every kind that is about a path names it, and the one that is not says what to call instead.
    #[test]
    fn every_display_names_the_app_path() {
        let path = Path::new("/srv/app/some-dir");
        for kind in KINDS {
            let error = SandboxBuildError::new(kind, Some(path));
            let text = error.to_string();
            if kind == SandboxBuildErrorKind::ProtectionUnset {
                assert!(text.contains("no_protected_dirs"), "{text}");
            } else {
                assert!(text.contains("/srv/app/some-dir"), "{kind:?}: {text}");
            }
            assert_eq!(error.kind(), kind);
        }
    }

    #[test]
    fn a_denied_entry_says_which_rule() {
        for (kind, word) in [
            (DenyKind::SystemDir, "system"),
            (DenyKind::Protected, "protected"),
            (DenyKind::Secret, "secrets"),
            (DenyKind::AutoRun, "start-up"),
        ] {
            let error = SandboxBuildError::new(
                SandboxBuildErrorKind::EntryDenied(kind),
                Some(Path::new("/x")),
            );
            assert!(error.to_string().contains(word), "{error}");
        }
    }

    #[test]
    fn an_io_error_keeps_its_kind_and_its_source() {
        let source = io::Error::from(io::ErrorKind::PermissionDenied);
        let inner = SandboxError::construction_io(super::super::error::Op::Open, source);
        let error = SandboxBuildError::from_open(Path::new("/a/b"), &inner);
        assert_eq!(error.kind(), SandboxBuildErrorKind::Io);
        assert_eq!(error.io_kind(), Some(io::ErrorKind::PermissionDenied));
        assert!(error.source().is_some());
        assert!(error.to_string().contains("permission denied"), "{error}");
        // Without an OS error kind the text still names the path.
        let plain = SandboxBuildError::new(SandboxBuildErrorKind::Io, Some(Path::new("/a/b")));
        assert!(plain.to_string().contains("/a/b"));
        assert!(plain.source().is_none());
    }

    #[test]
    fn a_build_error_is_not_a_sandbox_error_and_is_send_sync_clone() {
        fn assert_traits<T: Error + Send + Sync + Clone + 'static>() {}
        assert_traits::<SandboxBuildError>();
        let boxed: Box<dyn Error + Send + Sync> = Box::new(SandboxBuildError::new(
            SandboxBuildErrorKind::ProtectionUnset,
            None,
        ));
        assert!(boxed.downcast_ref::<SandboxError>().is_none());
    }
}
