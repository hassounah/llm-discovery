//! The model-facing text of every error (D147, D168, TRD section 3.5).
//!
//! The template is `<input>: refused, <reason>. <next step>.`; an `Io` error is `<input>: could not <op> it
//! (<kind>). <next step>.`. `<input>` is the model's own text, escaped and capped when the error was built, or
//! `the path` when the error has no input. The reason never holds an entry, a home, a protected dir or a
//! canonical path, and an OS error is shown by its `io::ErrorKind` only. This file does no I/O. Owner of the
//! body: step 2.

use super::error::SandboxErrorKind as K;
use super::error::{DenyKind, Op, SandboxError};
use super::{MAX_COMPONENT_BYTES, MAX_COMPONENTS, MAX_NEW_DIRS, MAX_PATH_BYTES};

/// What stands in place of the input when an error has none.
const NO_INPUT: &str = "the path";

/// The rule token of the `ReservedName` refusal of a write to a temp-style name (CR-5 N2). It is not a Windows
/// rule, so the text of `ReservedName` with this token does not say "Windows".
pub(super) const TEMP_NAME_RULE: &str = "temporary file name";

/// The text of a kind that does not name a path: the app built the sandbox wrongly.
const MISBUILT: &str = "the sandbox was not built correctly";

impl SandboxError {
    /// The text `Display` shows.
    pub(super) fn message(&self) -> String {
        let input = self.input.as_ref().map_or(NO_INPUT, |shown| shown.as_str());
        if self.kind == K::Io {
            return format!("{input}: {}", self.io_text());
        }
        // An operational error says what happened and what to do, and is not a refusal (UX-M6).
        if matches!(
            self.kind,
            K::NotFound | K::Changed | K::AlreadyExists | K::RootChanged
        ) {
            return format!("{input}: {}", self.reason());
        }
        format!("{input}: refused, {}", self.reason())
    }

    /// `could not <op> it (<kind>). Tell the user if it keeps happening.`
    fn io_text(&self) -> String {
        let verb = self.op.unwrap_or(Op::Open).verb();
        match self.io {
            Some(kind) => {
                format!("could not {verb} it ({kind}). Tell the user if it keeps happening.")
            }
            None => format!("could not {verb} it. Tell the user if it keeps happening."),
        }
    }

    /// The Windows rule token, in parentheses, or nothing.
    fn rule_text(&self) -> String {
        self.rule
            .map_or_else(String::new, |rule| format!(" ({rule})"))
    }

    /// One arm per kind, so that a new kind does not compile until it has its text.
    fn reason(&self) -> String {
        match self.kind {
            K::Empty => "the path is empty. Give a file or folder path.".into(),
            K::TooLong | K::ComponentTooLong | K::TooManyComponents => format!(
                "the path is too long (max {MAX_PATH_BYTES} bytes, {MAX_COMPONENT_BYTES} per name, {MAX_COMPONENTS} parts). Use a shorter path."
            ),
            K::ControlCharacter => "the path contains a control or invisible character. Retype it without them.".into(),
            K::Tilde => "\"~\" is not expanded. Use an absolute path or one relative to the working directory. For a file whose name starts with \"~\", write \"./~name\".".into(),
            K::ParentComponent => "\"..\" is not allowed. For a file outside the working directory give its absolute path; the user will be asked.".into(),
            K::Backslash => "\"\\\" is not a separator here. Use \"/\".".into(),
            K::DriveRelative | K::RootRelative => "give a full path with a drive (\"C:\\…\") or a relative one.".into(),
            K::UncPath | K::DevicePath => "network and device paths are not allowed. Use a local path.".into(),
            K::ReservedName if self.rule == Some(TEMP_NAME_RULE) => "a write cannot use a temporary file name (\".<name>.<16 hex digits>.tmp\"), which listings hide. Use another name.".into(),
            K::Colon | K::InvalidCharacter | K::ReservedName | K::TrailingDotOrSpace => format!(
                "this is not a valid Windows file name{}. Use a plain name.",
                self.rule_text()
            ),
            K::ShortName => "short \"~1\" names are not accepted. Ask the user to rename it.".into(),
            K::NotAllowed => "it is not in an allowed folder. Ask the user to allow it; do not try other paths to the same file.".into(),
            K::ReadOnly => "the folder is read-only for you. Ask the user for write access, or tell them the change.".into(),
            K::Denied(DenyKind::Secret) => "secret files are never readable or writable. Do not retry with another spelling; ask the user for the value you need.".into(),
            K::Denied(DenyKind::AutoRun) => "writing build, hook or start-up files is not allowed (reading is fine). Tell the user the change; they can apply it.".into(),
            K::Denied(DenyKind::SystemDir) => "system folders are never accessible. Tell the user what you need.".into(),
            K::Denied(DenyKind::Protected) => "this app's own settings are never accessible. Tell the user what you need.".into(),
            K::Symlink => "a part of the path is a symbolic link, and links are not followed. Tell the user, or ask them to place the file inside the allowed folder.".into(),
            K::ReparsePoint => "a part of the path is a link or cloud placeholder (reparse point) and is not followed. Tell the user it is a cloud or link placeholder and ask them to move it into the folder; do not try other paths.".into(),
            K::Alias => "the path names a file by another spelling. Use the exact name as listed.".into(),
            K::NotADirectory => "a part of the path is a file, not a folder. Check the path by listing the folder.".into(),
            K::NotFound => "it does not exist. Check the name by listing the folder.".into(),
            K::NotRegular => "it is not a regular file (folder, pipe, socket or device). List a folder to see what it holds; give a file path to read.".into(),
            K::SpecialFilesystem => "kernel and device file systems are never readable. Tell the user what you need.".into(),
            K::RootChanged => "it is in an allowed folder that changed on disk since the user allowed it. Ask the user to allow it again.".into(),
            K::MountBoundary => "it is on another mounted file system, which a listing does not enter. Tell the user.".into(),
            K::NotOwned => "the file belongs to another user and is not replaced. Write under a new name or tell the user.".into(),
            K::MultipleLinks => "the file has several hard links and is not replaced. Write under a new name or tell the user.".into(),
            K::TooManyNewDirs => format!(
                "it needs more than {MAX_NEW_DIRS} new folders. Create a shallower path."
            ),
            K::AlreadyExists => "it already exists. Read it, then replace it or choose another name.".into(),
            K::TooLarge => "the content is over the write limit. Write a smaller file, or tell the user.".into(),
            K::Changed => "it changed since you read it. Read it again, then redo the edit.".into(),
            K::NonUtf8 => "a folder name is not valid UTF-8 and cannot be used. Tell the user the path; it cannot be opened by this tool.".into(),
            K::Internal => format!("{MISBUILT} (an internal check failed). Tell the user."),
            // The caller handles `Io` before it asks for a reason.
            K::Io => self.io_text(),
        }
    }
}
