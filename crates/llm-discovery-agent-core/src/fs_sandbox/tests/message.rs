//! The message table and its insta snapshots (`message.rs`). Only the owner of step 2 runs the snapshot tests
//! with `INSTA_UPDATE`; a `.snap.new` file is never committed.

use std::error::Error as _;
use std::io;

use super::super::error::{DenyKind, Op, SandboxError, SandboxErrorKind as K};
use super::super::syntax::{Flavor, parse};
use super::super::{MAX_COMPONENT_BYTES, MAX_COMPONENTS, MAX_NEW_DIRS, MAX_PATH_BYTES};

/// Every kind, in the order of the snapshots. A new variant must be added here and to [`sample`].
pub(super) const ALL: [K; 41] = [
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
    K::Internal,
    K::Io,
];

/// The number of snapshot files: one per kind, one per `Op` of an `Io` error, one per Windows rule.
const SNAPSHOTS: usize = ALL.len() + 5 + 4;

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
        | K::TooLarge => SandboxError::input(kind, input),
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
    assert_eq!(ALL.len(), 41);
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
        } else if matches!(
            kind,
            K::NotFound | K::Changed | K::AlreadyExists | K::RootChanged
        ) {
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
