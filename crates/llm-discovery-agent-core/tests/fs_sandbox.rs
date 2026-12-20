//! The integration half of the `fs_sandbox` hostile-path table (TRD section 8.1). Every row is a named
//! `hNN_*` test, in the area module that owns it: `policy` (step 3), `windows` (step 7) and the tool rows
//! (step 8).
//!
//! Skips print `fs_sandbox skip: <row>: <why>`, so the CI log can be grepped. A row the job must run panics
//! instead of skipping when `CI=true` (PS-M3).

#![allow(clippy::unwrap_used, clippy::expect_used)]
#![allow(dead_code, unused_macros, unused_imports)] // STUB(step 8): scaffolding, used as the rows land.

use std::fs;
use std::path::{Path, PathBuf};

use llm_discovery_agent_core::fs_sandbox::{
    Access, AllowedEntry, CanonicalDir, MAX_DISPLAY_BYTES, Sandbox, SandboxError, SandboxErrorKind,
};
use tempfile::TempDir;
use unicode_general_category::{GeneralCategory, get_general_category};

/// The rows a job must run when `CI=true`: H64 on Linux, the Windows link rows and H66.
const MUST_RUN_ON_CI: &[&str] = &["H64", "H45w", "H46w", "H47w", "H54w", "H66"];

/// Whether the job runs under CI.
fn on_ci() -> bool {
    std::env::var("CI").is_ok_and(|v| v == "true")
}

/// Skips a row with a note, or panics when the row must run under `CI=true`.
macro_rules! skip {
    ($row:expr, $why:expr) => {{
        if on_ci() && MUST_RUN_ON_CI.contains(&$row) {
            panic!(
                "fs_sandbox: row {} must run under CI and cannot skip: {}",
                $row, $why
            );
        }
        println!("fs_sandbox skip: {}: {}", $row, $why);
        return;
    }};
}

/// One hostile row: runs `$call` (with the fixture as `$fx`), expects a refusal of kind `$kind`, and asserts
/// the template shape and H70 on its text.
macro_rules! hostile {
    ($name:ident, |$fx:ident| $call:expr, input = $input:expr, kind = $kind:expr) => {
        #[test]
        fn $name() {
            let $fx = Fixture::new();
            let error = ($call).expect_err(concat!(stringify!($name), ": expected a refusal"));
            assert_eq!(error.kind(), $kind, "{}", stringify!($name));
            assert_template(&error, $input, &$fx);
        }
    };
}

/// A root, a home and a protected dir, each with a unique marker in its name, so a leak of any of them into
/// an error text can be found (H70).
struct Fixture {
    _tmp: TempDir,
    root: CanonicalDir,
    home: CanonicalDir,
    protected: PathBuf,
    markers: Vec<String>,
}

impl Fixture {
    fn new() -> Self {
        let tmp = tempfile::Builder::new()
            .prefix("fssbx-tmp-")
            .tempdir()
            .unwrap();
        let base = fs::canonicalize(tmp.path()).unwrap();
        let root_marker = "ROOTMARK7f3a".to_owned();
        let home_marker = "HOMEMARK91c2".to_owned();
        let protected_marker = "PROTMARKd04e".to_owned();
        let root = base.join(&root_marker);
        let home = base.join(&home_marker);
        let protected = base.join(&protected_marker);
        fs::create_dir(&root).unwrap();
        fs::create_dir(&home).unwrap();
        Self {
            root: CanonicalDir::new(&root).unwrap(),
            home: CanonicalDir::new(&home).unwrap(),
            protected,
            markers: vec![root_marker, home_marker, protected_marker],
            _tmp: tmp,
        }
    }

    /// A sandbox with the root as anchor and `Read`/`ReadWrite` entry, the home, and the protected dir.
    fn sandbox(&self, access: Access) -> Sandbox {
        Sandbox::builder(self.root.clone())
            .entry(AllowedEntry::new(self.root.clone(), access))
            .home(self.home.path())
            .protect(&self.protected)
            .build()
            .unwrap()
    }
}

/// An absolute input built only from the canonical form of `dir`, with `\\?\` stripped on Windows.
fn abs(dir: &CanonicalDir, rel: &str) -> String {
    let joined = dir.path().join(rel);
    let text = joined.to_str().unwrap();
    text.strip_prefix(r"\\?\").unwrap_or(text).to_owned()
}

/// The test-side escape of an input, independent of the crate's own.
fn escaped(input: &str) -> String {
    input
        .chars()
        .map(|c| {
            let hidden = c.is_control()
                || matches!(
                    get_general_category(c),
                    GeneralCategory::Format
                        | GeneralCategory::LineSeparator
                        | GeneralCategory::ParagraphSeparator
                );
            if hidden {
                format!("\\u{{{:04X}}}", u32::from(c))
            } else if cfg!(unix) && c == '\\' {
                "\\\\".to_owned()
            } else {
                c.to_string()
            }
        })
        .collect()
}

/// The kinds whose message says "the path" instead of echoing the input (step 1 and construction).
fn is_unechoed(kind: SandboxErrorKind) -> bool {
    matches!(
        kind,
        SandboxErrorKind::Empty
            | SandboxErrorKind::TooLong
            | SandboxErrorKind::ComponentTooLong
            | SandboxErrorKind::TooManyComponents
            | SandboxErrorKind::ControlCharacter
            | SandboxErrorKind::NonUtf8
            | SandboxErrorKind::NotAbsolute
            | SandboxErrorKind::TooManyEntries
            | SandboxErrorKind::ProtectionUnset
            | SandboxErrorKind::Unimplemented
    )
}

/// Asserts the template shape of `error`'s text: the escaped input (or "the path"), then `: refused` or `: could
/// not`. And H70: the part after the echoed input names none of the fixture's markers.
fn assert_template(error: &SandboxError, input: &str, fixture: &Fixture) {
    let text = error.to_string();
    let echoed = if is_unechoed(error.kind()) {
        "the path".to_owned()
    } else {
        escaped(input)
    };
    let rest = if echoed.len() > MAX_DISPLAY_BYTES {
        // A capped input is cut in the middle: compare its head, and find the reason after the input.
        let mut end = 16;
        while !echoed.is_char_boundary(end) {
            end -= 1;
        }
        assert!(
            text.starts_with(&echoed[..end]),
            "{text:?} does not start with the input"
        );
        let at = text
            .rfind(": refused")
            .or_else(|| text.rfind(": could not"))
            .unwrap_or_else(|| panic!("{text:?} has no `: refused` or `: could not`"));
        text[at..].to_owned()
    } else {
        assert!(
            text.starts_with(&echoed),
            "{text:?} does not start with {echoed:?}"
        );
        text[echoed.len()..].to_owned()
    };
    assert!(
        rest.starts_with(": refused") || rest.starts_with(": could not"),
        "{text:?}: after the input comes neither `: refused` nor `: could not`"
    );
    for marker in &fixture.markers {
        assert!(!rest.contains(marker.as_str()), "{text:?} leaks {marker}");
    }
}

mod policy {
    //! The check column of the table, and the policy-side rows (step 3 fills this module).
}

mod windows {
    //! The Windows rows (step 7 fills this module).
}

#[test]
fn the_fixture_has_unique_markers_in_its_canonical_dirs() {
    let fixture = Fixture::new();
    assert!(fixture.root.as_str().contains("ROOTMARK7f3a"));
    assert!(fixture.home.as_str().contains("HOMEMARK91c2"));
    assert!(fixture.protected.to_str().unwrap().contains("PROTMARKd04e"));
    assert!(!fixture.protected.exists());
    assert_eq!(fixture.markers.len(), 3);
}

#[test]
fn abs_builds_from_the_canonical_form() {
    let fixture = Fixture::new();
    let input = abs(&fixture.root, "src/main.rs");
    assert!(input.starts_with(fixture.root.as_str()) || cfg!(windows));
    assert!(input.ends_with("main.rs"));
    assert!(!input.starts_with(r"\\?\"));
}

#[test]
fn escaped_matches_the_documented_forms() {
    assert_eq!(escaped("a\u{202e}b"), "a\\u{202E}b");
    assert_eq!(escaped("a\nb"), "a\\u{000A}b");
    assert_eq!(escaped("plain/path.rs"), "plain/path.rs");
    if cfg!(unix) {
        assert_eq!(escaped("a\\b"), "a\\\\b");
    }
}

#[test]
fn the_template_check_accepts_the_stub_error_and_names_no_marker() {
    // The skeleton's tool entry points all fail closed with `Unimplemented`, whose text has no path.
    let fixture = Fixture::new();
    let error = Sandbox::builder(fixture.root.clone()).build().unwrap_err();
    assert_eq!(error.kind(), SandboxErrorKind::Unimplemented);
    assert_template(&error, "ignored", &fixture);
}

#[test]
fn a_skip_of_a_row_that_may_skip_returns_with_a_note() {
    // "H00" is not in `MUST_RUN_ON_CI`, so the skip returns, under CI too.
    skip!("H00", "scaffold check");
    #[allow(unreachable_code)]
    {
        panic!("the skip did not return");
    }
}

#[test]
fn the_rows_that_must_run_on_ci_are_the_documented_ones() {
    assert_eq!(
        MUST_RUN_ON_CI,
        ["H64", "H45w", "H46w", "H47w", "H54w", "H66"]
    );
}
