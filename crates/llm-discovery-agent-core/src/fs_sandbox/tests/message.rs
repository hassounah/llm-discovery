//! The message table and its insta snapshots (`message.rs`). Only the owner of step 2 runs the snapshot tests
//! with `INSTA_UPDATE`; a `.snap.new` file is never committed.

use std::error::Error as _;
use std::io;

use super::super::error::{DenyKind, MoveSide, Op, SandboxError, SandboxErrorKind as K};
use super::super::message::{NAMEDFORK_RULE, TEMP_NAME_RULE};
use super::super::syntax::{Flavor, parse};
use super::super::{
    MAX_COMPONENT_BYTES, MAX_COMPONENTS, MAX_MOVE_TREE_ENTRIES, MAX_NEW_DIRS, MAX_PATH_BYTES,
};

/// Every kind, in the order of the snapshots. A new variant must be added here and to [`sample`].
pub(super) const ALL: [K; 51] = [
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
];

/// The kinds whose text has no `refused, `: they say what happened.
pub(super) fn is_unrefused(kind: K) -> bool {
    matches!(
        kind,
        K::NotFound
            | K::Changed
            | K::AlreadyExists
            | K::RootChanged
            | K::NotEmpty
            | K::Stopped
            | K::ReplacedByOther
    )
}

/// The ops of an `Io` error that have a snapshot.
const IO_OPS: usize = 7;
/// The op-aware arms for a delete (`Denied(AutoRun)`, `NotOwned`, `NotRegular`, `ReservedName` temp and
/// `ReservedName` namedfork) and for a move (the same five, and `Changed`).
const DELETE_ARMS: usize = 5;
const MOVE_ARMS: usize = 7;
/// The two side prefixes of a move error.
const SIDES: usize = 2;

/// The number of snapshot files: one per kind, one per `Op` of an `Io` error, one per Windows rule, one per
/// op-aware arm, one per move side and one for the swapped overwrite with both names.
const SNAPSHOTS: usize = ALL.len() + IO_OPS + 4 + DELETE_ARMS + MOVE_ARMS + SIDES + 1;

/// An error of `kind`, built the way its owner builds it, over `input`. The match has no wildcard arm, so a
/// new kind does not compile until it is listed here (and in the message table).
pub(super) fn sample(kind: K, input: &str) -> SandboxError {
    match kind {
        // Step 1 and construction: the text says "the path".
        K::Empty
        | K::TooLong
        | K::ComponentTooLong
        | K::TooManyComponents
        | K::ControlCharacter
        | K::NonUtf8
        | K::Internal => SandboxError::path(kind),
        K::Io => SandboxError::io(
            Op::Read,
            input,
            io::Error::from(io::ErrorKind::PermissionDenied),
        ),
        K::Tilde
        | K::ParentComponent
        | K::Backslash
        | K::DriveRelative
        | K::RootRelative
        | K::UncPath
        | K::DevicePath
        | K::Colon
        | K::ReservedName
        | K::TrailingDotOrSpace
        | K::InvalidCharacter
        | K::ShortName
        | K::NotAllowed
        | K::ReadOnly
        | K::Denied(DenyKind::SystemDir)
        | K::Denied(DenyKind::Protected)
        | K::Denied(DenyKind::Secret)
        | K::Denied(DenyKind::AutoRun)
        | K::Symlink
        | K::ReparsePoint
        | K::Alias
        | K::NotADirectory
        | K::NotFound
        | K::NotRegular
        | K::SpecialFilesystem
        | K::RootChanged
        | K::MountBoundary
        | K::NotOwned
        | K::MultipleLinks
        | K::TooManyNewDirs
        | K::AlreadyExists
        | K::Changed
        | K::TooLarge
        | K::NotEmpty
        | K::NotReplaced
        | K::ReplacedByOther
        | K::SamePath
        | K::IntoItself
        | K::CrossDevice
        | K::ContainsProtected
        | K::HoldsDenied(_)
        | K::TreeTooLarge
        | K::Stopped => SandboxError::input(kind, input),
    }
}

/// Whether the text of `kind` starts with the escaped input, or with "the path".
fn echoes_input(kind: K) -> bool {
    !matches!(
        kind,
        K::Empty
            | K::TooLong
            | K::ComponentTooLong
            | K::TooManyComponents
            | K::ControlCharacter
            | K::NonUtf8
            | K::Internal
    )
}

/// The text after `<input>: `.
pub(super) fn after_input(error: &SandboxError, input: &str) -> String {
    let text = error.to_string();
    let shown = if echoes_input(error.kind()) {
        input
    } else {
        "the path"
    };
    text.strip_prefix(&format!("{shown}: "))
        .unwrap_or_else(|| panic!("{text:?} does not start with {shown:?}"))
        .to_owned()
}

fn snapshot_name(kind: K) -> String {
    format!("kind_{kind:?}")
        .replace(['(', ')'], "_")
        .to_lowercase()
}

#[test]
fn the_list_of_kinds_is_complete_and_has_no_repeat() {
    assert_eq!(ALL.len(), 51);
    for (i, a) in ALL.iter().enumerate() {
        assert!(!ALL[i + 1..].contains(a), "{a:?} is listed twice");
    }
}

#[test]
fn every_kind_has_a_snapshot() {
    for kind in ALL {
        insta::assert_snapshot!(
            snapshot_name(kind),
            sample(kind, "src/notes.txt").to_string()
        );
    }
}

#[test]
fn io_has_a_snapshot_for_each_op() {
    for (op, name) in [
        (Op::Read, "read"),
        (Op::Open, "open"),
        (Op::List, "list"),
        (Op::Write, "write"),
        (Op::CreateFolder, "create_folder"),
        (Op::Delete, "delete"),
        (Op::Move, "move"),
    ] {
        let error = SandboxError::io(
            op,
            "src/notes.txt",
            io::Error::from(io::ErrorKind::PermissionDenied),
        );
        insta::assert_snapshot!(format!("io_op_{name}"), error.to_string());
    }
}

#[test]
fn each_windows_rule_has_a_snapshot() {
    for (input, name) in [
        ("a.txt:secret", "colon"),
        ("a*b", "invalid_character"),
        ("src/NUL.txt", "reserved_device_name"),
        ("dir./x", "trailing_dot_or_space"),
    ] {
        let error = parse(input, Flavor::Windows).unwrap_err();
        insta::assert_snapshot!(format!("rule_{name}"), error.to_string());
    }
}

#[test]
fn the_snapshot_files_are_exactly_the_documented_set() {
    let dir = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/fs_sandbox/tests/snapshots"
    );
    let files: Vec<String> = std::fs::read_dir(dir)
        .expect("the snapshot dir")
        .map(|entry| {
            entry
                .expect("entry")
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    assert!(files.iter().all(|f| f.ends_with(".snap")), "{files:?}");
    assert_eq!(files.len(), SNAPSHOTS, "{files:?}");
}

#[test]
fn every_text_has_the_template_shape() {
    for kind in ALL {
        let rest = after_input(&sample(kind, "src/notes.txt"), "src/notes.txt");
        if kind == K::Io {
            assert!(
                rest.starts_with("could not read it (permission denied). "),
                "{rest}"
            );
        } else if is_unrefused(kind) {
            // An operational error says what happened. It is not a refusal, so it does not say "refused".
            assert!(!rest.starts_with("refused"), "{kind:?}: {rest}");
            assert!(!rest.contains("refused"), "{kind:?}: {rest}");
        } else {
            assert!(rest.starts_with("refused, "), "{kind:?}: {rest}");
        }
        assert!(rest.ends_with('.'), "{kind:?}: {rest}");
        assert!(!rest.contains('\n'), "{kind:?}");
    }
}

/// H70, the message half: the text after the echoed input depends on the kind, the op and the rule, never on
/// the input or on an OS error's own text. The input of the first error holds a marker that the second does not.
#[test]
fn h70_the_text_after_the_input_holds_nothing_of_the_host() {
    for kind in ALL {
        let with_marker = sample(kind, "HOSTMARK/ROOTMARK/x");
        let plain = sample(kind, "x");
        let rest = after_input(&with_marker, "HOSTMARK/ROOTMARK/x");
        assert_eq!(rest, after_input(&plain, "x"), "{kind:?}");
        assert!(!rest.contains("MARK"), "{kind:?}: {rest}");
    }
}

#[test]
fn h70_an_os_error_is_shown_by_its_kind_only() {
    let os = io::Error::other("/home/someone/HOSTMARK/secret.txt: permission denied (os error 13)");
    let error = SandboxError::io(Op::Write, "x", os);
    let text = error.to_string();
    assert!(
        !text.contains("HOSTMARK") && !text.contains("os error"),
        "{text}"
    );
    assert_eq!(
        text,
        "x: could not write it (other error). Tell the user if it keeps happening."
    );
    // The construction form has no input and no path either.
    let early = SandboxError::construction_io(Op::Open, io::Error::from(io::ErrorKind::NotFound));
    assert_eq!(
        early.to_string(),
        "the path: could not open it (entity not found). Tell the user if it keeps happening."
    );
}

#[test]
fn the_numbers_come_from_the_constants() {
    let long = sample(K::TooLong, "x").to_string();
    for number in [MAX_PATH_BYTES, MAX_COMPONENT_BYTES, MAX_COMPONENTS] {
        assert!(long.contains(&number.to_string()), "{long}");
    }
    let dirs = sample(K::TooManyNewDirs, "x").to_string();
    assert!(
        dirs.contains(&format!("more than {MAX_NEW_DIRS} new folders")),
        "{dirs}"
    );
    // The three size kinds share one text.
    assert_eq!(sample(K::ComponentTooLong, "x").to_string(), long);
    assert_eq!(sample(K::TooManyComponents, "x").to_string(), long);
}

#[test]
fn the_texts_of_the_plan_decisions() {
    let text = |kind| sample(kind, "x").to_string();
    // PU-M6: the core crate names no tool of the app.
    assert!(text(K::NotADirectory).ends_with("Check the path by listing the folder."));
    assert!(text(K::NotFound).ends_with("Check the name by listing the folder."));
    // PS-H3 and rev 2.1.
    assert!(
        text(K::NonUtf8).ends_with("Tell the user the path; it cannot be opened by this tool.")
    );
    assert!(text(K::ReparsePoint).contains("cloud placeholder"));
    assert!(text(K::ReparsePoint).contains("move it into the folder"));
}

#[test]
fn kinds_that_share_a_row_share_a_text() {
    let text = |kind| sample(kind, "x").to_string();
    assert_eq!(text(K::DriveRelative), text(K::RootRelative));
    assert_eq!(text(K::UncPath), text(K::DevicePath));
    for kind in [
        K::Colon,
        K::ReservedName,
        K::TrailingDotOrSpace,
        K::InvalidCharacter,
    ] {
        assert_eq!(
            text(kind),
            "x: refused, this is not a valid Windows file name. Use a plain name."
        );
    }
}

#[test]
fn the_is_refusal_allow_list_holds_over_every_kind() {
    let operational = [
        K::NotFound,
        K::Io,
        K::Changed,
        K::AlreadyExists,
        K::RootChanged,
        K::NotEmpty,
        K::NotReplaced,
        K::Stopped,
        K::Internal,
    ];
    for kind in ALL {
        assert_eq!(
            sample(kind, "x").is_refusal(),
            !operational.contains(&kind),
            "{kind:?}"
        );
    }
}

#[test]
fn a_long_input_is_capped_inside_the_text() {
    let long = "d/".repeat(300);
    let text = SandboxError::input(K::Tilde, &long).to_string();
    let input_end = text.find(": refused").expect("template");
    assert!(input_end <= super::super::MAX_DISPLAY_BYTES, "{input_end}");
    assert!(text.contains('\u{2026}'));
}

#[test]
fn display_error_and_source_agree() {
    let error = SandboxError::io(Op::List, "x", io::Error::from(io::ErrorKind::NotFound));
    assert_eq!(error.to_string(), error.message());
    assert!(error.source().is_some());
    assert!(sample(K::Symlink, "x").source().is_none());
}

/// The op-aware arm samples of one op: the kinds whose text differs for a delete or a move.
fn op_aware(op: Op) -> Vec<(&'static str, SandboxError)> {
    let input = "src/notes.txt";
    let mut arms = vec![
        (
            "denied_autorun",
            SandboxError::input(K::Denied(DenyKind::AutoRun), input).with_op(op),
        ),
        (
            "notowned",
            SandboxError::input(K::NotOwned, input).with_op(op),
        ),
        (
            "notregular",
            SandboxError::input(K::NotRegular, input).with_op(op),
        ),
        (
            "reservedname_temp",
            SandboxError::rule(K::ReservedName, input, TEMP_NAME_RULE).with_op(op),
        ),
        (
            "reservedname_namedfork",
            SandboxError::rule(K::ReservedName, input, NAMEDFORK_RULE).with_op(op),
        ),
    ];
    if op == Op::Move {
        arms.push((
            "changed",
            SandboxError::input(K::Changed, input).with_op(op),
        ));
        arms.push((
            "alreadyexists",
            SandboxError::input(K::AlreadyExists, input).with_op(op),
        ));
    }
    arms
}

#[test]
fn the_op_aware_arms_have_a_snapshot_for_delete_and_move() {
    for (op, name) in [(Op::Delete, "delete"), (Op::Move, "move")] {
        for (arm, error) in op_aware(op) {
            insta::assert_snapshot!(format!("kind_{arm}_{name}"), error.to_string());
        }
    }
}

#[test]
fn the_op_aware_arms_do_not_change_the_text_for_the_old_ops() {
    for op in [Op::Read, Op::Open, Op::List, Op::Write, Op::CreateFolder] {
        let old = |kind| SandboxError::input(kind, "x").with_op(op).to_string();
        assert_eq!(old(K::NotOwned), sample(K::NotOwned, "x").to_string());
        assert_eq!(old(K::NotRegular), sample(K::NotRegular, "x").to_string());
        assert_eq!(old(K::Changed), sample(K::Changed, "x").to_string());
        assert_eq!(
            old(K::Denied(DenyKind::AutoRun)),
            sample(K::Denied(DenyKind::AutoRun), "x").to_string()
        );
    }
    // A move says its own words for `AlreadyExists` too; read, write and edit keep theirs.
    let exists = |op| {
        SandboxError::input(K::AlreadyExists, "x")
            .with_op(op)
            .to_string()
    };
    assert_eq!(exists(Op::Write), sample(K::AlreadyExists, "x").to_string());
    assert_ne!(exists(Op::Move), sample(K::AlreadyExists, "x").to_string());
    // A move says its own words for `Changed`; a delete keeps the edit text.
    let changed = |op| SandboxError::input(K::Changed, "x").with_op(op).to_string();
    assert_eq!(changed(Op::Delete), sample(K::Changed, "x").to_string());
    assert_ne!(changed(Op::Move), sample(K::Changed, "x").to_string());
}

#[test]
fn the_side_prefix_echoes_the_input_only() {
    for (side, name) in [(MoveSide::From, "from"), (MoveSide::To, "to")] {
        let error = SandboxError::input(K::NotAllowed, "src/notes.txt")
            .with_op(Op::Move)
            .with_side(side);
        insta::assert_snapshot!(format!("move_side_{name}"), error.to_string());
        assert!(
            error
                .to_string()
                .starts_with(&format!("{name} \"src/notes.txt\": refused, ")),
            "{error}"
        );
    }
    // No input to echo: the text is unchanged.
    let bare = SandboxError::path(K::Empty).with_side(MoveSide::To);
    assert_eq!(bare.to_string(), SandboxError::path(K::Empty).to_string());
    // The input is the escaped one, so a hidden character cannot forge the prefix.
    let forged = SandboxError::input(K::Symlink, "a\u{200b}b")
        .with_side(MoveSide::From)
        .to_string();
    assert!(!forged.contains('\u{200b}'), "{forged}");
    // An Io error carries the prefix too.
    let io = SandboxError::io(Op::Move, "a", io::Error::from(io::ErrorKind::NotFound))
        .with_side(MoveSide::To)
        .to_string();
    assert!(io.starts_with("to \"a\": could not move it"), "{io}");
}

/// The swapped-overwrite kind names both sides: its own path as the prefix and the source as the model gave it.
#[test]
fn the_replaced_by_other_text_names_the_destination_and_the_source() {
    let error = SandboxError::input(K::ReplacedByOther, "b.txt")
        .with_op(Op::Move)
        .with_side(MoveSide::To)
        .with_from("a\u{200b}.txt");
    assert_eq!(
        error.to_string(),
        "to \"b.txt\": the old file here was replaced, but by something other than the checked file from \"a\\u{200B}.txt\". The old file cannot be restored. Check both names with list_files and tell the user."
    );
    assert!(error.is_refusal());
    insta::assert_snapshot!("move_replaced_by_other", error.to_string());
}

#[test]
fn the_new_kinds_say_what_the_trd_says() {
    let text = |kind| sample(kind, "x").to_string();
    assert!(
        text(K::NotEmpty)
            .starts_with("x: the folder is not empty, and only empty folders are deleted.")
    );
    assert!(text(K::Stopped).starts_with("x: stopped before anything changed"));
    assert!(text(K::NotReplaced).starts_with("x: refused, it is a folder or a symbolic link"));
    assert!(text(K::SamePath).ends_with("Give a different destination."));
    assert!(text(K::IntoItself).contains("cannot be moved into itself"));
    assert!(text(K::CrossDevice).contains("different file systems"));
    assert!(text(K::ContainsProtected).contains("never moved or deleted"));
    assert!(text(K::TreeTooLarge).contains(&format!("more than {MAX_MOVE_TREE_ENTRIES} entries")));
    // One text for every deny kind, so the reason is no probe.
    for kind in [
        DenyKind::SystemDir,
        DenyKind::Protected,
        DenyKind::Secret,
        DenyKind::AutoRun,
    ] {
        assert_eq!(
            text(K::HoldsDenied(kind)),
            text(K::HoldsDenied(DenyKind::Secret))
        );
    }
}
