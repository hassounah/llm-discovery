//! The error type of `fs_sandbox` (D147 rev 2, D161).
//!
//! This file is a frozen seam (SF): the fields and the constructors below are what every later step builds
//! errors with. `Display` is the model-facing text of TRD section 3.5 and lives in `message.rs`; the `#[error]`
//! attribute only calls it.

use std::io;
use std::sync::Arc;

use super::display;

/// What an operation was doing when it failed. It picks the verb of an `Io` message (`read`, `open`, `list`,
/// `write`, `create folder`), and the scope of the deny rules (`Write` and `CreateFolder` are writes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum Op {
    Read,
    Open,
    List,
    Write,
    CreateFolder,
    /// Removing a file, a link or an empty folder.
    Delete,
    /// Renaming a file, a link or a folder to another path.
    Move,
}

/// Which path of a move an error is about. It is shown as a prefix of the echoed input (D446).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum MoveSide {
    /// The source of the move.
    From,
    /// The destination of the move.
    To,
}

impl MoveSide {
    /// The word of the prefix.
    pub(super) fn word(self) -> &'static str {
        match self {
            MoveSide::From => "from",
            MoveSide::To => "to",
        }
    }
}

impl Op {
    /// Whether the operation changes the file system, so that the write-only deny rules apply.
    pub(super) fn is_write(self) -> bool {
        matches!(self, Op::Write | Op::CreateFolder | Op::Delete | Op::Move)
    }

    /// The verb of the model-facing message.
    pub(super) fn verb(self) -> &'static str {
        match self {
            Op::Read => "read",
            Op::Open => "open",
            Op::List => "list",
            Op::Write => "write",
            Op::CreateFolder => "create folder",
            Op::Delete => "delete",
            Op::Move => "move",
        }
    }
}

/// The model's own input, escaped and capped **at construction** (D153): the cap applies to the escaped text,
/// cuts on a character boundary and never inside a `\u{…}`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Shown(String);

impl Shown {
    /// Escapes and caps `input`.
    pub(super) fn new(input: &str) -> Self {
        Self(display::escape_capped(input))
    }

    /// The display text.
    pub(super) fn as_str(&self) -> &str {
        &self.0
    }
}

/// Why a path was refused, or an operation failed. `Display` is the model-facing text of the message table:
/// it never contains an entry, home, a protected dir or a canonical path outside the entries, whichever
/// constructor built the error. The type is `Clone`: the source is held in an `Arc`.
#[derive(Debug, Clone, thiserror::Error)]
#[error("{}", self.message())]
pub struct SandboxError {
    pub(super) kind: SandboxErrorKind,
    /// The model's input, escaped and capped. `None` for step-1 failures ("the path") and for construction.
    pub(super) input: Option<Shown>,
    pub(super) op: Option<Op>,
    pub(super) io: Option<io::ErrorKind>,
    /// The Windows file-name rule token, for the `Colon`, `InvalidCharacter`, `ReservedName` and
    /// `TrailingDotOrSpace` messages.
    pub(super) rule: Option<&'static str>,
    /// For a move, which of its two paths the error is about: the text then reads `from "<input>": ` or
    /// `to "<input>": ` (D446). Set by `check_move` and `rename`.
    pub(super) side: Option<MoveSide>,
    /// The source the model gave, for the one kind whose text names it next to the destination
    /// ([`ReplacedByOther`](SandboxErrorKind::ReplacedByOther)).
    pub(super) from: Option<Shown>,
    #[source]
    pub(super) source: Option<Arc<io::Error>>,
}

impl SandboxError {
    fn bare(kind: SandboxErrorKind) -> Self {
        Self {
            kind,
            input: None,
            op: None,
            io: None,
            rule: None,
            side: None,
            from: None,
            source: None,
        }
    }

    /// An error that echoes the model's `input`, escaped and capped now.
    pub(super) fn input(kind: SandboxErrorKind, input: &str) -> Self {
        Self {
            input: Some(Shown::new(input)),
            ..Self::bare(kind)
        }
    }

    /// A step-1 failure: the message says "the path", because a bad input is never echoed.
    pub(super) fn path(kind: SandboxErrorKind) -> Self {
        Self::bare(kind)
    }

    /// An I/O failure of `op` on the model's `input`.
    pub(super) fn io(op: Op, input: &str, source: io::Error) -> Self {
        Self {
            input: Some(Shown::new(input)),
            op: Some(op),
            io: Some(source.kind()),
            source: Some(Arc::new(source)),
            ..Self::bare(SandboxErrorKind::Io)
        }
    }

    /// A Windows file-name failure, with the rule that refused the name.
    pub(super) fn rule(kind: SandboxErrorKind, input: &str, rule: &'static str) -> Self {
        Self {
            input: Some(Shown::new(input)),
            rule: Some(rule),
            ..Self::bare(kind)
        }
    }

    /// A failure to open a folder on the model path (`CanonicalDir::open`): `input` is `None`, and the caller that
    /// holds the model's text adds it. The setup calls return a `SandboxBuildError` instead (UX-H1).
    pub(super) fn construction(kind: SandboxErrorKind) -> Self {
        Self::bare(kind)
    }

    /// An I/O failure of `CanonicalDir::open` on a dir that cannot be opened: like
    /// [`construction`](Self::construction) with `Io`, the `op` and the OS error kind. Added after the seam
    /// table was written, because `construction` has no way to carry them.
    pub(super) fn construction_io(op: Op, source: io::Error) -> Self {
        Self {
            op: Some(op),
            io: Some(source.kind()),
            source: Some(Arc::new(source)),
            ..Self::bare(SandboxErrorKind::Io)
        }
    }

    /// The same error, echoing `input`. For a refusal built where the model's text is not at hand (the deny in
    /// `Rest::mint`): the caller that holds the input adds it.
    pub(super) fn with_input(mut self, input: &str) -> Self {
        self.input = Some(Shown::new(input));
        self
    }

    /// The same error, naming the source of the move as the model gave it (escaped and capped now).
    #[cfg(any(unix, test))]
    pub(super) fn with_from(mut self, from: &str) -> Self {
        self.from = Some(Shown::new(from));
        self
    }

    /// The same error, for `op`: the op picks the wording of the kinds that read differently for a delete or a
    /// move (`Denied(AutoRun)`, `NotOwned`, `NotRegular`, `ReservedName`, `Changed`).
    pub(super) fn with_op(mut self, op: Op) -> Self {
        self.op = Some(op);
        self
    }

    /// The same error, marked as about `side` of a move, so the text reads `from "<input>": ` or `to "<input>": `.
    /// It has no effect on an error with no input.
    pub(super) fn with_side(mut self, side: MoveSide) -> Self {
        self.side = Some(side);
        self
    }

    /// Why the path was refused, or what failed.
    pub fn kind(&self) -> SandboxErrorKind {
        self.kind
    }

    /// What a caller should do with this error: see [`ErrorClass`]. Every kind that is not listed there, including
    /// kinds added later (D161), is a [`ErrorClass::Refusal`], so a caller that treats a refusal as final stays
    /// safe when a new kind appears.
    pub fn class(&self) -> ErrorClass {
        match self.kind {
            SandboxErrorKind::NotFound
            | SandboxErrorKind::Io
            | SandboxErrorKind::Changed
            | SandboxErrorKind::AlreadyExists
            | SandboxErrorKind::RootChanged
            | SandboxErrorKind::NotEmpty
            | SandboxErrorKind::NotReplaced
            | SandboxErrorKind::Stopped => ErrorClass::Retryable,
            SandboxErrorKind::Internal => ErrorClass::Bug,
            _ => ErrorClass::Refusal,
        }
    }

    /// Whether [`class`](Self::class) is [`ErrorClass::Refusal`]. False for the kinds `NotFound`, `Io`, `Changed`,
    /// `AlreadyExists`, `RootChanged`, `NotEmpty`, `NotReplaced` and `Stopped`, and for `Internal`; true for every
    /// other kind, including kinds added later.
    pub fn is_refusal(&self) -> bool {
        self.class() == ErrorClass::Refusal
    }

    /// The kind of the OS error behind an `Io` error, and `None` for every other kind.
    pub fn io_kind(&self) -> Option<io::ErrorKind> {
        self.io
    }
}

/// What a caller should do with a [`SandboxError`] (see [`SandboxError::class`]). A `match` on this enum needs a
/// wildcard arm, and that arm must treat the error as a refusal.
///
/// The rule: an error is `Retryable` only when it depends on state that can change between calls, and a
/// `Refusal` when the same call can never succeed unchanged, even if a different request would.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorClass {
    /// A verdict on the path or the call: do not retry it as it is (`TooManyNewDirs` and `TooLarge` are
    /// refusals too: a smaller request is another call). Tell the model the text, or the user.
    Refusal,
    /// An error that depends on the state of the disk or on the call (`NotFound`, `Changed`, `AlreadyExists`,
    /// `RootChanged`, `NotEmpty`, `NotReplaced`, `Stopped`, `Io`). Its text does not say "refused", except for
    /// `NotReplaced`, which tells the model to choose another destination. The model can act on it: read again, pick another name, or tell
    /// the user.
    Retryable,
    /// A bug in this crate or in the way it was called (`Internal`). Log it and tell the user; the model cannot
    /// fix it.
    Bug,
}

/// Why a path was refused or an operation failed. A `match` on this enum needs a wildcard arm, and that arm
/// must map to Ask or Deny, never to Allow (D161).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SandboxErrorKind {
    /// The path is empty.
    Empty,
    /// The path is longer than `MAX_PATH_BYTES`.
    TooLong,
    /// A component is longer than `MAX_COMPONENT_BYTES`.
    ComponentTooLong,
    /// The path has more than `MAX_COMPONENTS` components.
    TooManyComponents,
    /// The path holds a control, format or invisible character.
    ControlCharacter,
    /// The path starts with `~`, which is not expanded.
    Tilde,
    /// The path holds a `..` component.
    ParentComponent,
    /// A unix path holds a `\`.
    Backslash,
    /// A Windows path with a drive and no root (`C:x`).
    DriveRelative,
    /// A Windows path with a root and no drive (`\x`).
    RootRelative,
    /// A UNC or verbatim network path.
    UncPath,
    /// A Windows device or verbatim path (`\\.\`, `\\?\`, `\??\`). A bare device name such as `CON` is
    /// `ReservedName`.
    DevicePath,
    /// A Windows name holds a `:`.
    Colon,
    /// A Windows reserved name (`NUL`, `COM1`, `COM¹`).
    ReservedName,
    /// A Windows name ends in a dot or a space.
    TrailingDotOrSpace,
    /// A Windows name holds one of `< > " | ? *`.
    InvalidCharacter,
    /// An 8.3 short-name shape (`CREDEN~1.JSO`), on every platform (D160).
    ShortName,
    /// In no entry and no grant, at tool time.
    NotAllowed,
    /// A write under a `Read` entry with no grant, at tool time.
    ReadOnly,
    /// Hit by the fixed deny set. Never askable.
    Denied(DenyKind),
    /// A part of the path is a symbolic link.
    Symlink,
    /// A Windows reparse point that is not a symlink or junction: a OneDrive or other cloud placeholder, or a
    /// deduplicated file (D169). It is refused on purpose, and never followed.
    ReparsePoint,
    /// The real path after the open differs from entry plus rest under the fold: an 8.3 name, or a fold
    /// mismatch (D154).
    Alias,
    /// A part of the path is a file, not a folder.
    NotADirectory,
    /// The path does not exist.
    NotFound,
    /// A FIFO, socket, device, directory, or a target with no file name (D159).
    NotRegular,
    /// A kernel or device file system.
    SpecialFilesystem,
    /// An allowed folder changed on disk since it was allowed.
    RootChanged,
    /// A listing child is on another mounted file system.
    MountBoundary,
    /// The file belongs to another user and is not replaced.
    NotOwned,
    /// The file has several hard links and is not replaced.
    MultipleLinks,
    /// A write needs more than `MAX_NEW_DIRS` new folders, or more than its grant allows.
    TooManyNewDirs,
    /// A create that found the file already there.
    AlreadyExists,
    /// The file changed since it was read.
    Changed,
    /// The content of a write is over the write limit (`MAX_WRITE_BYTES`, or the override in `WriteOptions`).
    /// Nothing is made on disk.
    TooLarge,
    /// A canonical path that is not valid UTF-8.
    NonUtf8,
    /// A folder to delete is not empty. Only empty folders are deleted.
    NotEmpty,
    /// A move with `overwrite` found a folder or a symbolic link at the destination, and overwrite replaces
    /// only a file.
    NotReplaced,
    /// A move with `overwrite` replaced the old file at the destination, and what moved was not the checked
    /// source: a name was swapped in the last moment. The old file cannot be restored. A refusal, not
    /// retryable: the model checks both names and tells the user.
    ReplacedByOther,
    /// A move whose destination is the same path as its source.
    SamePath,
    /// A folder move whose destination is inside the folder itself.
    IntoItself,
    /// A move whose source and destination are on different file systems.
    CrossDevice,
    /// The path is, or holds, an allowed folder, the working folder, the home folder or the app's own
    /// settings, which are never moved or deleted.
    ContainsProtected,
    /// A folder move that would change the deny verdict of something inside it: the strongest kind of the
    /// difference. The text is the same for every kind.
    HoldsDenied(DenyKind),
    /// A folder move over more entries than the cap in its top levels (`MAX_MOVE_TREE_ENTRIES`).
    TreeTooLarge,
    /// The call was cancelled or timed out before anything changed.
    Stopped,
    /// An internal check failed: a bug in this crate, not a refusal of the model's path. It never depends on the
    /// input, and it stays after step 9.
    Internal,
    /// An operating-system error. See [`SandboxError::io_kind`].
    Io,
}

/// Which part of the fixed deny set a path hit.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DenyKind {
    /// A kernel, device or automount folder (`/proc`, `/dev`, `/net`).
    SystemDir,
    /// An app dir named with `SandboxBuilder::protect`.
    Protected,
    /// A secret: keys, tokens, `.env`, cloud credentials.
    Secret,
    /// A file that runs on its own: shell rc files, build scripts, hooks, start-up folders. Only writes are
    /// refused.
    AutoRun,
}

#[cfg(test)]
mod tests {
    use std::error::Error as _;

    use super::*;

    fn every_kind() -> Vec<SandboxErrorKind> {
        use SandboxErrorKind as K;
        vec![
            K::Empty,
            K::TooLong,
            K::ComponentTooLong,
            K::TooManyComponents,
            K::ControlCharacter,
            K::Tilde,
            K::ParentComponent,
            K::Backslash,
            K::DriveRelative,
            K::RootRelative,
            K::UncPath,
            K::DevicePath,
            K::Colon,
            K::ReservedName,
            K::TrailingDotOrSpace,
            K::InvalidCharacter,
            K::ShortName,
            K::NotAllowed,
            K::ReadOnly,
            K::Denied(DenyKind::SystemDir),
            K::Denied(DenyKind::Protected),
            K::Denied(DenyKind::Secret),
            K::Denied(DenyKind::AutoRun),
            K::Symlink,
            K::ReparsePoint,
            K::Alias,
            K::NotADirectory,
            K::NotFound,
            K::NotRegular,
            K::SpecialFilesystem,
            K::RootChanged,
            K::MountBoundary,
            K::NotOwned,
            K::MultipleLinks,
            K::TooManyNewDirs,
            K::AlreadyExists,
            K::Changed,
            K::TooLarge,
            K::NonUtf8,
            K::NotEmpty,
            K::NotReplaced,
            K::ReplacedByOther,
            K::SamePath,
            K::IntoItself,
            K::CrossDevice,
            K::ContainsProtected,
            K::HoldsDenied(DenyKind::Secret),
            K::TreeTooLarge,
            K::Stopped,
            K::Internal,
            K::Io,
        ]
    }

    #[test]
    fn only_the_operational_kinds_are_not_refusals() {
        let operational: Vec<_> = every_kind()
            .into_iter()
            .filter(|k| !SandboxError::path(*k).is_refusal())
            .collect();
        // In the order of `every_kind`.
        assert_eq!(
            operational,
            [
                SandboxErrorKind::NotFound,
                SandboxErrorKind::RootChanged,
                SandboxErrorKind::AlreadyExists,
                SandboxErrorKind::Changed,
                SandboxErrorKind::NotEmpty,
                SandboxErrorKind::NotReplaced,
                SandboxErrorKind::Stopped,
                SandboxErrorKind::Internal,
                SandboxErrorKind::Io,
            ]
        );
    }

    /// `class` for every kind: the five kinds that depend on the state of the disk are `Retryable`, `Internal` is a
    /// `Bug`, and the rest are refusals, `TooManyNewDirs` and `TooLarge` included: the same call can never
    /// succeed unchanged. `is_refusal` agrees with `class`.
    #[test]
    fn the_class_of_every_kind_agrees_with_is_refusal() {
        assert_eq!(
            SandboxError::path(SandboxErrorKind::TooManyNewDirs).class(),
            ErrorClass::Refusal
        );
        assert_eq!(
            SandboxError::path(SandboxErrorKind::TooLarge).class(),
            ErrorClass::Refusal
        );
        for kind in every_kind() {
            let error = SandboxError::path(kind);
            let want = match kind {
                SandboxErrorKind::NotFound
                | SandboxErrorKind::Io
                | SandboxErrorKind::Changed
                | SandboxErrorKind::AlreadyExists
                | SandboxErrorKind::RootChanged
                | SandboxErrorKind::NotEmpty
                | SandboxErrorKind::NotReplaced
                | SandboxErrorKind::Stopped => ErrorClass::Retryable,
                SandboxErrorKind::Internal => ErrorClass::Bug,
                _ => ErrorClass::Refusal,
            };
            assert_eq!(error.class(), want, "{kind:?}");
            assert_eq!(error.is_refusal(), want == ErrorClass::Refusal, "{kind:?}");
        }
    }

    #[test]
    fn the_constructors_set_exactly_their_fields() {
        let input = SandboxError::input(SandboxErrorKind::Tilde, "~/x");
        assert_eq!(input.input.as_ref().map(Shown::as_str), Some("~/x"));
        assert!(input.op.is_none() && input.io.is_none() && input.rule.is_none());

        let path = SandboxError::path(SandboxErrorKind::Empty);
        assert!(path.input.is_none() && path.source.is_none());

        let rule = SandboxError::rule(SandboxErrorKind::Colon, "a:b", "colon");
        assert_eq!(rule.rule, Some("colon"));
        assert_eq!(rule.input.as_ref().map(Shown::as_str), Some("a:b"));

        let construction = SandboxError::construction(SandboxErrorKind::NonUtf8);
        assert!(construction.input.is_none() && construction.op.is_none());

        let io = SandboxError::io(
            Op::Read,
            "a.txt",
            io::Error::from(io::ErrorKind::PermissionDenied),
        );
        assert_eq!(io.kind(), SandboxErrorKind::Io);
        assert_eq!(io.io_kind(), Some(io::ErrorKind::PermissionDenied));
        assert_eq!(io.op, Some(Op::Read));
        assert!(io.source().is_some());

        let early =
            SandboxError::construction_io(Op::Open, io::Error::from(io::ErrorKind::NotFound));
        assert!(early.input.is_none());
        assert_eq!(early.io_kind(), Some(io::ErrorKind::NotFound));

        let later = SandboxError::path(SandboxErrorKind::Denied(DenyKind::Secret)).with_input("x");
        assert_eq!(later.input.as_ref().map(Shown::as_str), Some("x"));
        assert_eq!(later.kind(), SandboxErrorKind::Denied(DenyKind::Secret));
    }

    #[test]
    fn only_io_errors_have_an_io_kind() {
        for kind in every_kind() {
            assert_eq!(SandboxError::path(kind).io_kind(), None);
        }
    }

    #[test]
    fn the_input_is_escaped_and_capped_when_the_error_is_built() {
        let hidden: String = std::iter::repeat_n('\u{200b}', 100).collect();
        let error = SandboxError::input(SandboxErrorKind::NotAllowed, &hidden);
        let shown = error.input.as_ref().map(Shown::as_str).unwrap_or_default();
        assert!(
            shown.len() <= super::super::MAX_DISPLAY_BYTES,
            "{}",
            shown.len()
        );
        assert!(!shown.contains('\u{200b}'));
        let io = SandboxError::io(Op::Open, &hidden, io::Error::from(io::ErrorKind::NotFound));
        assert!(
            io.input
                .as_ref()
                .map(Shown::as_str)
                .unwrap_or_default()
                .len()
                <= super::super::MAX_DISPLAY_BYTES
        );
    }

    #[test]
    fn the_op_verbs_are_the_message_vocabulary() {
        let verbs: Vec<_> = [
            Op::Read,
            Op::Open,
            Op::List,
            Op::Write,
            Op::CreateFolder,
            Op::Delete,
            Op::Move,
        ]
        .into_iter()
        .map(Op::verb)
        .collect();
        assert_eq!(
            verbs,
            [
                "read",
                "open",
                "list",
                "write",
                "create folder",
                "delete",
                "move"
            ]
        );
        assert!(Op::Write.is_write() && Op::CreateFolder.is_write());
        assert!(Op::Delete.is_write() && Op::Move.is_write());
        assert!(!Op::Read.is_write() && !Op::Open.is_write() && !Op::List.is_write());
    }

    #[test]
    fn the_error_is_clone_send_sync_and_a_std_error() {
        fn assert_all<T: Clone + Send + Sync + std::error::Error + 'static>() {}
        assert_all::<SandboxError>();
        let error = SandboxError::io(Op::Write, "x", io::Error::from(io::ErrorKind::NotFound));
        let copy = error.clone();
        assert_eq!(copy.kind(), error.kind());
        assert!(copy.source().is_some());
    }
}
