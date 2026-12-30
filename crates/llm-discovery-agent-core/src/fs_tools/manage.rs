//! The ask texts of `delete_file` and `move_file` (0012, TRD 6.3, D436): the library's own summaries, and the way
//! back from a summary to the case it was made for. An app that draws the prompt reads the case with
//! [`manage_ask_case`] instead of matching the text.

use super::key::{DELETE_TOOL, MOVE_TOOL};
use crate::policy::AskDetail;

/// Which prompt case an `fs_manage` ask is (D436). It is mapped back from the summary that the library's own
/// policy writes, so an app never matches the text.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ManageAskCase {
    /// `delete_file` on a file.
    DeleteFile,
    /// `delete_file` on a folder. The policy never checks that it is empty: the tool refuses a folder with
    /// anything in it.
    DeleteFolder,
    /// `delete_file` on a symbolic link: the link only.
    DeleteLink,
    /// `delete_file` where nothing is at this path (outside the allowed folders the policy reads the kind for the
    /// person only; the model learns the state only after approval).
    DeleteUnknown,
    /// `move_file` of a file, replacing nothing.
    MoveFile,
    /// `move_file` of a file onto a file, with `overwrite`.
    MoveFileReplacing,
    /// `move_file` of a folder and everything in it.
    MoveFolder,
    /// `move_file` of a symbolic link: the link only.
    MoveLink,
    /// `move_file` where nothing is at this path (outside the allowed folders the policy reads the kind for the
    /// person only; the model learns the state only after approval).
    MoveUnknown,
    /// `move_file` that changes only the letter case of a name.
    CaseOnly,
}

/// Where the side that needs approval is, for the end of a summary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum AskLocation {
    /// In no allowed folder.
    Outside,
    /// In a folder that is read-only for the model.
    ReadOnly,
    /// In a read+write folder (every write asks, `ask_writes`).
    Allowed,
    /// A move whose two sides both need approval.
    Between,
}

pub(super) const DELETE_FILE: &str = "delete a file";
pub(super) const DELETE_FOLDER: &str = "delete a folder (only if it is empty)";
pub(super) const DELETE_LINK: &str =
    "delete a symbolic link (the link only, not what it points to)";
pub(super) const DELETE_UNKNOWN: &str =
    "delete whatever is at this path, if it is a file, a symbolic link or an empty folder";
pub(super) const MOVE_FILE: &str = "move a file";
pub(super) const MOVE_FILE_REPLACING: &str = "move a file and replace the file at the destination";
pub(super) const MOVE_FOLDER: &str = "move a folder and everything in it";
pub(super) const MOVE_LINK: &str = "move a symbolic link (the link only)";
pub(super) const MOVE_UNKNOWN: &str = "move whatever is at this path";
pub(super) const CASE_ONLY: &str = "rename (only the letter case changes)";

// ----------------------------------------------------------------------------------- model-facing output (6.4)

/// The note after a file that has other names (U-L4).
pub(super) const OTHER_NAMES: &str = " It had other names, which keep its content.";

/// How much sooner than the dispatcher's timeout a tool gives up on its own. The tool owns the timeout text
/// (`timed_out_maybe`), so its timer must fire first.
pub(super) const TIMEOUT_SLACK: std::time::Duration = std::time::Duration::from_millis(250);

/// The text of a delete that timed out. A worker that never started changed nothing; one that started may have
/// issued the commit just before the flag was set (D431).
pub(super) fn timed_out_delete(input: &str, started: bool) -> String {
    let path = super::text::echo(input);
    if started {
        format!("{path}: timed out; it may still have been deleted; check with list_files.")
    } else {
        format!("{path}: timed out before it started; nothing was changed.")
    }
}

/// The text of a move that timed out, naming both paths as the model gave them.
pub(super) fn timed_out_move(from: &str, to: &str, started: bool) -> String {
    let (from, to) = (super::text::echo(from), super::text::echo(to));
    if started {
        format!(
            "from \"{from}\" to \"{to}\": timed out; it may still have been moved; check both names with list_files."
        )
    } else {
        format!("from \"{from}\" to \"{to}\": timed out before it started; nothing was changed.")
    }
}

/// The note after a move that left both names (D402, S-L8).
pub(super) fn both_names(from: &str) -> String {
    format!(
        " The old name could not be removed (it may be open in another program), so the file now has both names, and a change through either name changes both; delete {} to finish.",
        super::text::echo(from)
    )
}

/// The summary of `case`, without its location.
const fn base(case: ManageAskCase) -> &'static str {
    match case {
        ManageAskCase::DeleteFile => DELETE_FILE,
        ManageAskCase::DeleteFolder => DELETE_FOLDER,
        ManageAskCase::DeleteLink => DELETE_LINK,
        ManageAskCase::DeleteUnknown => DELETE_UNKNOWN,
        ManageAskCase::MoveFile => MOVE_FILE,
        ManageAskCase::MoveFileReplacing => MOVE_FILE_REPLACING,
        ManageAskCase::MoveFolder => MOVE_FOLDER,
        ManageAskCase::MoveLink => MOVE_LINK,
        ManageAskCase::MoveUnknown => MOVE_UNKNOWN,
        ManageAskCase::CaseOnly => CASE_ONLY,
    }
}

/// The words of a location, with the space in front.
const fn suffix(location: AskLocation) -> &'static str {
    match location {
        AskLocation::Outside => " outside the allowed folders",
        AskLocation::ReadOnly => " in a read-only folder",
        AskLocation::Allowed => " in an allowed folder",
        AskLocation::Between => " between folders that need your approval",
    }
}

/// The tool that asks for `case`.
const fn tool_of(case: ManageAskCase) -> &'static str {
    match case {
        ManageAskCase::DeleteFile
        | ManageAskCase::DeleteFolder
        | ManageAskCase::DeleteLink
        | ManageAskCase::DeleteUnknown => DELETE_TOOL,
        _ => MOVE_TOOL,
    }
}

/// Every case, for the way back.
const CASES: [ManageAskCase; 10] = [
    ManageAskCase::DeleteFile,
    ManageAskCase::DeleteFolder,
    ManageAskCase::DeleteLink,
    ManageAskCase::DeleteUnknown,
    ManageAskCase::MoveFile,
    ManageAskCase::MoveFileReplacing,
    ManageAskCase::MoveFolder,
    ManageAskCase::MoveLink,
    ManageAskCase::MoveUnknown,
    ManageAskCase::CaseOnly,
];

/// Every location, for the way back.
const LOCATIONS: [AskLocation; 4] = [
    AskLocation::Outside,
    AskLocation::ReadOnly,
    AskLocation::Allowed,
    AskLocation::Between,
];

/// The summary of an ask: the library text of `case`, then where the side that needs approval is. No path is in
/// it (§6.3).
pub(super) fn summary(case: ManageAskCase, location: AskLocation) -> String {
    format!("{}{}", base(case), suffix(location))
}

/// The case of an ask for `tool` whose detail the library's policy wrote, or `None` for any other tool and for a
/// summary that is not one of the library's (an app's own policy, or a summary that the detail's sanitizing
/// changed). Use it to choose the headline of a prompt (D436).
#[must_use]
pub fn manage_ask_case(tool: &str, detail: &AskDetail) -> Option<ManageAskCase> {
    let text = detail.summary();
    CASES.into_iter().find(|case| {
        tool_of(*case) == tool
            && LOCATIONS
                .into_iter()
                .any(|location| text == summary(*case, location))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::{Subject, SubjectAction};

    fn detail(summary: &str) -> AskDetail {
        let key = crate::policy::GrantKey::new("fs", "dir", "/x").unwrap();
        AskDetail::single(summary, Subject::path("/x/a", SubjectAction::Write, key))
    }

    /// D436: every case and every location maps back to its case, for its own tool and no other.
    #[test]
    fn dt08_the_round_trip_covers_every_case_and_location() {
        for case in CASES {
            for location in LOCATIONS {
                let text = summary(case, location);
                assert_eq!(
                    manage_ask_case(tool_of(case), &detail(&text)),
                    Some(case),
                    "{text}"
                );
                let other = if tool_of(case) == DELETE_TOOL {
                    MOVE_TOOL
                } else {
                    DELETE_TOOL
                };
                assert_eq!(manage_ask_case(other, &detail(&text)), None, "{text}");
            }
        }
    }

    #[test]
    fn dt08_an_unknown_summary_or_tool_has_no_case() {
        assert_eq!(manage_ask_case(MOVE_TOOL, &detail("move a file")), None);
        assert_eq!(
            manage_ask_case(MOVE_TOOL, &detail("move a file elsewhere")),
            None
        );
        assert_eq!(
            manage_ask_case("write_file", &detail("write in an allowed folder")),
            None
        );
        assert_eq!(
            manage_ask_case(
                "write_file",
                &detail(&summary(ManageAskCase::MoveFile, AskLocation::Outside))
            ),
            None
        );
    }

    /// The summaries are one short line each, and no two cases share a text (the round trip is a function).
    #[test]
    fn dt08_the_summaries_are_distinct_and_fit_the_detail_cap() {
        let mut seen = std::collections::HashSet::new();
        for case in CASES {
            for location in LOCATIONS {
                let text = summary(case, location);
                assert!(text.len() <= 200, "{text}");
                assert!(!text.contains('\n'), "{text}");
                assert_eq!(detail(&text).summary(), text, "the detail changed it");
                assert!(seen.insert(text.clone()), "{text} twice");
            }
        }
    }

    /// §6.3: the texts are the TRD's, character for character.
    #[test]
    fn dt08_the_texts_are_the_trds() {
        let outside = |case| summary(case, AskLocation::Outside);
        assert_eq!(
            outside(ManageAskCase::DeleteFolder),
            "delete a folder (only if it is empty) outside the allowed folders"
        );
        assert_eq!(
            summary(ManageAskCase::MoveFileReplacing, AskLocation::Allowed),
            "move a file and replace the file at the destination in an allowed folder"
        );
        assert_eq!(
            summary(ManageAskCase::CaseOnly, AskLocation::ReadOnly),
            "rename (only the letter case changes) in a read-only folder"
        );
        assert_eq!(
            summary(ManageAskCase::MoveFolder, AskLocation::Between),
            "move a folder and everything in it between folders that need your approval"
        );
    }
}
