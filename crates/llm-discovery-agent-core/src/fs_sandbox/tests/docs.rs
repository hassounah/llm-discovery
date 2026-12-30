//! The drift test of `docs/fs-sandbox.md` against the message table (PU-H4). Every kind's text after the input
//! must appear verbatim on the page, and every function the which-call table names must exist.

use std::io;

use super::super::error::{Op, SandboxError, SandboxErrorKind as K};
use super::super::message::{NAMEDFORK_RULE, TEMP_NAME_RULE};
use super::super::syntax::{Flavor, parse};
use super::super::{Access, Sandbox, WriteOptions};
use super::message::{ALL, after_input, is_unrefused, sample};

const PAGE: &str = include_str!("../../../docs/fs-sandbox.md");

/// The input of every sample: its text is not on the page, only what follows it.
const INPUT: &str = "src/notes.txt";

/// The kinds whose text is not a plain suffix of `sample`, and is checked by its own test below.
fn has_own_check(kind: K) -> bool {
    matches!(
        kind,
        K::Io | K::Colon | K::InvalidCharacter | K::ReservedName | K::TrailingDotOrSpace
    )
}

/// The text after `<input>: refused, `: what the page's table holds. `NotFound`, `Changed` and `AlreadyExists`
/// have no `refused, `: the whole text after the input is the row.
fn reason(error: &SandboxError, input: &str) -> String {
    let text = after_input(error, input);
    if is_unrefused(error.kind()) {
        assert!(!text.starts_with("refused"), "{text:?}");
        return text;
    }
    text.strip_prefix("refused, ")
        .unwrap_or_else(|| panic!("{text:?} is not a refusal"))
        .to_owned()
}

#[test]
fn every_kind_text_is_on_the_page_verbatim() {
    for kind in ALL {
        if has_own_check(kind) {
            continue;
        }
        let text = reason(&sample(kind, INPUT), INPUT);
        assert!(
            PAGE.contains(&format!("`{text}`")),
            "docs/fs-sandbox.md has no row with the text of {kind:?}: {text}"
        );
    }
}

#[test]
fn the_windows_rule_texts_are_on_the_page() {
    for input in ["a.txt:secret", "a*b", "src/NUL.txt", "dir./x"] {
        let error = parse(input, Flavor::Windows).unwrap_err();
        let text = reason(&error, input);
        assert!(
            PAGE.contains(&format!("`{text}`")),
            "docs/fs-sandbox.md has no row for {text}"
        );
    }
}

#[test]
fn the_io_text_matches_its_row_for_every_op() {
    let row = "`could not <op> it (<kind>). Tell the user if it keeps happening.`";
    assert!(PAGE.contains(row), "the Io row is missing or changed");
    for (op, verb) in [
        (Op::Read, "read"),
        (Op::Open, "open"),
        (Op::List, "list"),
        (Op::Write, "write"),
        (Op::CreateFolder, "create folder"),
        (Op::Delete, "delete"),
        (Op::Move, "move"),
    ] {
        let error = SandboxError::io(op, INPUT, io::Error::from(io::ErrorKind::PermissionDenied));
        let text = after_input(&error, INPUT);
        let template = text
            .replace(&format!("could not {verb} it"), "could not <op> it")
            .replace("(permission denied)", "(<kind>)");
        assert_eq!(template, row.trim_matches('`'), "{op:?}");
        assert!(PAGE.contains(&format!("`{verb}`")), "the page lacks {verb}");
    }
}

/// The names in the first column of the "Which call" table: lowercase identifiers in backticks.
fn which_call_names() -> Vec<String> {
    let table = PAGE
        .split("# Which call")
        .nth(1)
        .and_then(|rest| rest.split("\n# ").next())
        .expect("the page has a `Which call` section");
    let mut names = Vec::new();
    for line in table.lines().filter(|line| line.starts_with("| `")) {
        let cell = line.trim_start_matches('|').split('|').next().unwrap_or("");
        for part in cell.split('`').skip(1).step_by(2) {
            if !part.is_empty() && part.chars().all(|c| c.is_ascii_lowercase() || c == '_') {
                names.push(part.to_owned());
            }
        }
    }
    names
}

#[test]
fn every_function_in_the_which_call_table_exists() {
    let sources = [
        include_str!("../mod.rs"),
        include_str!("../lexical.rs"),
        include_str!("../grant.rs"),
    ];
    let names = which_call_names();
    for want in [
        "check",
        "open_file",
        "read_capped",
        "open_dir",
        "entries",
        "write_file",
        "with_grant",
    ] {
        assert!(names.iter().any(|n| n == want), "{want} left the table");
    }
    for name in &names {
        let found = sources
            .iter()
            .any(|source| source.contains(&format!("pub fn {name}(")));
        assert!(
            found,
            "the which-call table names `{name}`, which is not a pub fn"
        );
    }
}

/// The name of a kind's variant: `Denied(Secret)` is `Denied`.
fn variant_name(kind: K) -> String {
    format!("{kind:?}")
        .split('(')
        .next()
        .unwrap_or_default()
        .to_owned()
}

/// The refusal of a write to a temp-style name (CR-5 N2) is built by the front half, so the test drives it.
#[test]
fn the_temp_name_refusal_text_is_on_the_page() {
    let tmp = tempfile::tempdir().unwrap();
    let sandbox = Sandbox::for_dir(tmp.path(), Access::ReadWrite).unwrap();
    let input = "a/.b.0123456789abcdef.tmp";
    let error = sandbox
        .write_file(input, b"x", &WriteOptions::new())
        .unwrap_err();
    assert_eq!(error.kind(), K::ReservedName);
    let text = reason(&error, input);
    assert!(
        text.starts_with("a write cannot use a temporary file name"),
        "{text}"
    );
    assert!(PAGE.contains(&format!("`{text}`")), "no row for {text}");
}

/// The page lists exactly the kinds for which `is_refusal` is false, and says their class.
#[test]
fn the_is_refusal_list_matches_the_code() {
    let paragraph = PAGE
        .split("[`SandboxError::class`]")
        .nth(1)
        .and_then(|rest| rest.split("\n\n").next())
        .expect("the page has the class paragraph");
    assert!(
        paragraph.contains("[`ErrorClass::Retryable`]")
            && paragraph.contains("[`ErrorClass::Bug`]")
            && paragraph.contains("[`ErrorClass::Refusal`]"),
        "the paragraph names every class"
    );
    let mut operational: Vec<String> = ALL
        .iter()
        .filter(|kind| !sample(**kind, INPUT).is_refusal())
        .map(|kind| variant_name(*kind))
        .collect();
    operational.sort();
    let mut listed: Vec<String> = ALL
        .iter()
        .map(|kind| variant_name(*kind))
        .filter(|name| paragraph.contains(&format!("`{name}`")))
        .collect();
    listed.sort();
    listed.dedup();
    assert_eq!(listed, operational);
}

/// The texts that a delete or a move words differently are on the page, with the op they are for.
#[test]
fn the_delete_and_move_texts_are_on_the_page() {
    let input = "src/notes.txt";
    let arms = [
        (K::Denied(super::super::error::DenyKind::AutoRun), None),
        (K::NotOwned, None),
        (K::NotRegular, None),
        (K::Changed, Some(Op::Move)),
    ];
    for op in [Op::Delete, Op::Move] {
        for (kind, only) in arms {
            if only.is_some_and(|only| only != op) {
                continue;
            }
            let text = reason(&SandboxError::input(kind, input).with_op(op), input);
            assert!(
                PAGE.contains(&format!("`{text}`")),
                "no row for {kind:?} under {op:?}: {text}"
            );
        }
        for rule in [TEMP_NAME_RULE, NAMEDFORK_RULE] {
            let error = SandboxError::rule(K::ReservedName, input, rule).with_op(op);
            let text = reason(&error, input);
            assert!(
                PAGE.contains(&format!("`{text}`")),
                "no row for {rule} under {op:?}: {text}"
            );
        }
    }
}

/// The side prefix of a move is on the page.
#[test]
fn the_move_side_prefix_is_on_the_page() {
    assert!(PAGE.contains("`from \"<input>\": `") && PAGE.contains("`to \"<input>\": `"));
}

/// The `compile_fail` example that lists every kind must list exactly the kinds that exist, or it would fail to
/// compile for the wrong reason.
#[test]
fn the_exhaustive_kind_example_lists_every_kind() {
    let example = PAGE
        .split("SandboxErrorKind as K")
        .nth(1)
        .and_then(|rest| rest.split("```").next())
        .expect("the page has the SandboxErrorKind example");
    let mut listed: Vec<String> = example
        .split("K::")
        .skip(1)
        .map(|rest| {
            rest.chars()
                .take_while(|c| c.is_ascii_alphanumeric())
                .collect()
        })
        .collect();
    listed.sort();
    listed.dedup();
    let mut kinds: Vec<String> = ALL.iter().map(|kind| variant_name(*kind)).collect();
    kinds.sort();
    kinds.dedup();
    assert_eq!(listed, kinds);
}

#[test]
fn the_page_keeps_its_limits_and_handoff_notes() {
    for needle in [
        "never executable",
        "An overwrite keeps the old file's mode",
        "An overwrite is checked against `Expect` just before a plain rename",
        "A write path may not name a temp-style file or folder",
        "Windows has no fd-relative open and is best-effort",
        "`RootChanged`, `NotEmpty`, `NotReplaced` and `Stopped` (the model can act on the text)",
        "Seven kinds say what happened and have no `refused,`",
        "retryable only when it depends on state that can change between calls",
        "# Setup errors",
        "never holds a path of the app, not even in `Debug`",
        "`source()` still returns it",
        "A denied name is still listed",
        "Only a [`SandboxDir`] stops at a mount",
        "FAT and exFAT",
        "A file without the owner write bit",
        "[`WriteReport::durable`] says whether the write reached stable storage",
        "is refused as `TooLarge` before any folder or temp",
        "Never report \"cancelled\" to the model once",
        "Keep the stamp with its content",
        "Persist \"always\" as data",
        "never store a",
        "`offer_to_model()` answers",
        "Check with the strongest access the whole call needs",
        "world-writable",
        "`/proc`",
        "OneDrive",
        "`0711`",
        "A grant belongs to the sandbox that minted it",
        "What an app cannot do",
        "Windows has no system-folder rule",
        "wildcard arm",
    ] {
        assert!(PAGE.contains(needle), "the page lost: {needle}");
    }
}
