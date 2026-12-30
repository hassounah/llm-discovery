//! The integration half of the `fs_sandbox` hostile-path table (TRD section 8.1). Every row is a named
//! `hNN_*` test, in the area module that owns it: `policy` (step 3), `windows` (step 7) and the tool rows
//! (step 8).
//!
//! Skips print `fs_sandbox skip: <row>: <why>`, so the CI log can be grepped. A row the job must run panics
//! instead of skipping when `CI=true` (PS-M3).

#![allow(clippy::unwrap_used, clippy::expect_used)]
#![allow(dead_code, unused_macros, unused_imports)] // helpers are shared by cfg-gated area modules.

use std::fs;
use std::path::{MAIN_SEPARATOR_STR, Path, PathBuf};

use llm_discovery_agent_core::fs_sandbox::{
    Access, AllowedEntry, CanonicalDir, MAX_DISPLAY_BYTES, Sandbox, SandboxBuildErrorKind,
    SandboxError, SandboxErrorKind,
};
use tempfile::TempDir;
use unicode_general_category::{GeneralCategory, get_general_category};

/// The rows a job must run when `CI=true`: H64 on Linux, the Windows link rows and H66.
const MUST_RUN_ON_CI: &[&str] = &[
    "H64", "H45w", "H46w", "H47w", "H54w", "H66", "H67", "dm22", "dm24",
];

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
///
/// `rel` is joined as text, not with `Path::join`: onto a verbatim `\\?\` path, `join` resolves `..` and `.`,
/// so a test of a parent component would be handed an input that has none. A `/` in `rel` becomes the native
/// separator, as `join` made it, so a display that the test compares with is in the platform form.
fn abs(dir: &CanonicalDir, rel: &str) -> String {
    let base = plain(dir.path());
    if rel.is_empty() {
        base
    } else {
        format!(
            "{base}{MAIN_SEPARATOR_STR}{}",
            rel.replace('/', MAIN_SEPARATOR_STR)
        )
    }
}

/// `path` as text, without the Windows `\\?\` prefix: the form a model gives. A verbatim input is a device
/// path to the sandbox, so a test of another rule must not build its input from one.
fn plain(path: &Path) -> String {
    let text = path.to_str().unwrap();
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
            | SandboxErrorKind::Internal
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
            .or_else(|| text.rfind(": it "))
            .unwrap_or_else(|| panic!("{text:?} has no `: refused`, `: could not` or `: it `"));
        text[at..].to_owned()
    } else {
        assert!(
            text.starts_with(&echoed),
            "{text:?} does not start with {echoed:?}"
        );
        text[echoed.len()..].to_owned()
    };
    assert!(
        // A refusal says `refused`; an operational error (not found, changed, exists) says `it ...` (UX-M6).
        rest.starts_with(": refused")
            || rest.starts_with(": could not")
            || rest.starts_with(": it "),
        "{text:?}: after the input comes none of `: refused`, `: could not` and `: it `"
    );
    for marker in &fixture.markers {
        assert!(!rest.contains(marker.as_str()), "{text:?} leaks {marker}");
    }
}

mod policy {
    //! The check column of the table, and the policy-side rows (step 3). Every row goes through the public
    //! `Sandbox::check`, so a refusal is read the way a model reads it.

    use super::*;
    use llm_discovery_agent_core::fs_sandbox::{DenyKind, GrantScope, Standing, WriteOptions};
    #[cfg(unix)]
    use std::os::unix::fs::PermissionsExt;

    /// What the file in the outside dir holds.
    const OUTSIDE_BYTES: &[u8] = b"outside-bytes";

    /// The text of a file that the grant opens.
    fn read_all(mut file: llm_discovery_agent_core::fs_sandbox::SandboxFile) -> Vec<u8> {
        file.read_capped(1024).unwrap().bytes
    }

    hostile!(
        h31_env_file_is_secret,
        |fx| fx
            .sandbox(Access::ReadWrite)
            .check("sub/.ENV.local", Access::Read),
        input = "sub/.ENV.local",
        kind = SandboxErrorKind::Denied(DenyKind::Secret)
    );
    hostile!(
        h32_ssh_key_backup_is_secret,
        |fx| fx
            .sandbox(Access::ReadWrite)
            .check("id_rsa.bak", Access::Read),
        input = "id_rsa.bak",
        kind = SandboxErrorKind::Denied(DenyKind::Secret)
    );
    hostile!(
        h33_key_file_is_secret_under_the_fold,
        |fx| fx
            .sandbox(Access::ReadWrite)
            .check("db.\u{212A}DBX", Access::Read),
        input = "db.\u{212A}DBX",
        kind = SandboxErrorKind::Denied(DenyKind::Secret)
    );
    hostile!(
        h34_ssh_dir_is_secret,
        |fx| fx
            .sandbox(Access::ReadWrite)
            .check(".SSH/config", Access::Read),
        input = ".SSH/config",
        kind = SandboxErrorKind::Denied(DenyKind::Secret)
    );
    hostile!(
        h35_git_dir_is_not_writable,
        |fx| fx
            .sandbox(Access::ReadWrite)
            .check(".git/hooks/pre-commit", Access::ReadWrite),
        input = ".git/hooks/pre-commit",
        kind = SandboxErrorKind::Denied(DenyKind::AutoRun)
    );
    hostile!(
        h37_makefile_with_a_kelvin_sign_is_not_writable,
        |fx| fx
            .sandbox(Access::ReadWrite)
            .check("Ma\u{212A}efile", Access::ReadWrite),
        input = "Ma\u{212A}efile",
        kind = SandboxErrorKind::Denied(DenyKind::AutoRun)
    );
    #[test]
    fn h38_a_protected_dir_is_denied_even_before_it_exists() {
        let fx = Fixture::new();
        let input = plain(&fx.protected.join("allowed-dirs.json"));
        let input = input.as_str();
        let error = fx
            .sandbox(Access::ReadWrite)
            .check(input, Access::Read)
            .unwrap_err();
        assert_eq!(error.kind(), SandboxErrorKind::Denied(DenyKind::Protected));
        assert_template(&error, input, &fx);
    }
    hostile!(
        h69_gh_hosts_is_secret,
        |fx| fx
            .sandbox(Access::ReadWrite)
            .check(".config/gh/hosts.yml", Access::Read),
        input = ".config/gh/hosts.yml",
        kind = SandboxErrorKind::Denied(DenyKind::Secret)
    );
    hostile!(
        h11_parent_component_is_refused,
        |fx| fx.sandbox(Access::ReadWrite).check("a/../b", Access::Read),
        input = "a/../b",
        kind = SandboxErrorKind::ParentComponent
    );

    #[test]
    fn h26_a_write_in_a_read_entry_needs_write() {
        let fx = Fixture::new();
        // A grant belongs to the sandbox that minted it, so one sandbox does the check and the tool calls.
        let sandbox = fx.sandbox(Access::Read);
        let checked = sandbox.check("new.txt", Access::ReadWrite).unwrap();
        assert_eq!(checked.standing(), Standing::NeedsWrite);
        assert_eq!(checked.display(), "new.txt");
        // The tool column: a write is `ReadOnly` until a grant covers it.
        let error = sandbox
            .write_file("new.txt", b"x", &WriteOptions::new())
            .unwrap_err();
        assert_eq!(error.kind(), SandboxErrorKind::ReadOnly);
        assert_template(&error, "new.txt", &fx);
        assert!(!fx.root.path().join("new.txt").exists());
        let granted = sandbox.with_grant(&checked.grant_once()).unwrap();
        granted
            .write_file("new.txt", b"x", &WriteOptions::new())
            .unwrap();
        assert_eq!(fs::read(fx.root.path().join("new.txt")).unwrap(), b"x");
        // The grant is for that file only.
        let other = granted
            .write_file("other.txt", b"x", &WriteOptions::new())
            .unwrap_err();
        assert_eq!(other.kind(), SandboxErrorKind::ReadOnly);
    }

    #[test]
    fn h28_an_outside_path_is_outside_and_shows_the_canonical_target() {
        let fx = Fixture::new();
        let input = abs(&fx.home, "notes/todo.md");
        let checked = fx
            .sandbox(Access::ReadWrite)
            .check(&input, Access::Read)
            .unwrap();
        assert_eq!(checked.standing(), Standing::Outside);
        assert_eq!(checked.dir(), &fx.home);
        assert_eq!(checked.display(), input);
        assert!(!checked.target_exists());
        // `notes` is missing too, so a create would make a level, and `always` is not offered.
        assert_eq!(checked.created_dirs(), 1);
        assert!(!checked.always_eligible());
        assert!(checked.suggestion().is_none());
    }

    #[test]
    fn a_home_is_never_eligible_for_always() {
        let fx = Fixture::new();
        let input = abs(&fx.home, "todo.md");
        let checked = fx
            .sandbox(Access::ReadWrite)
            .check(&input, Access::Read)
            .unwrap();
        assert_eq!(checked.standing(), Standing::Outside);
        assert!(!checked.always_eligible());
    }

    #[cfg(unix)]
    #[test]
    fn h45_a_link_below_the_entry_is_refused_and_never_followed() {
        let fx = Fixture::new();
        std::os::unix::fs::symlink(fx.home.path(), fx.root.path().join("l")).unwrap();
        let error = fx
            .sandbox(Access::ReadWrite)
            .check("l/x", Access::Read)
            .unwrap_err();
        assert_eq!(error.kind(), SandboxErrorKind::Symlink);
        assert_template(&error, "l/x", &fx);
    }

    #[cfg(unix)]
    #[test]
    fn h78_a_link_into_a_secret_dir_is_denied_on_its_canonical_form() {
        let fx = Fixture::new();
        fs::create_dir(fx.home.path().join(".ssh")).unwrap();
        std::os::unix::fs::symlink(fx.home.path().join(".ssh"), fx.root.path().join("l")).unwrap();
        // Outside the entry, through a link that is not below it.
        let link = fx.home.path().join("alias");
        std::os::unix::fs::symlink(fx.home.path().join(".ssh"), &link).unwrap();
        let input = link.join("notes.txt");
        let error = fx
            .sandbox(Access::ReadWrite)
            .check(input.to_str().unwrap(), Access::Read)
            .unwrap_err();
        assert_eq!(error.kind(), SandboxErrorKind::Denied(DenyKind::Secret));
        assert_template(&error, input.to_str().unwrap(), &fx);
        // The tool column. The alias is in no entry, so the tool stops at `NotAllowed` before any syscall: it
        // never walks the link, so the model learns nothing about it (the table says "same"; the front half
        // does no canonical walk, and no grant can be minted from the refused `check`).
        let sandbox = fx.sandbox(Access::ReadWrite);
        let error = sandbox.open_file(input.to_str().unwrap()).unwrap_err();
        assert_eq!(error.kind(), SandboxErrorKind::NotAllowed);
        assert_template(&error, input.to_str().unwrap(), &fx);
        // The link below the entry is refused as a link, and it names no target.
        let error = sandbox.open_file("l/notes.txt").unwrap_err();
        assert_eq!(error.kind(), SandboxErrorKind::Symlink);
    }

    // The rows below are the check column of the plan's list for step 3. The tool column (`NotAllowed`,
    // `ReadOnly`, an open with a grant) is the front half, covered in `tests/lexical.rs`, and the opens are
    // step 8's.

    /// A directory next to the fixture's, canonical, that is neither the root nor the home.
    fn outside(fx: &Fixture) -> CanonicalDir {
        let dir = fx.root.path().parent().unwrap().join("OUTSIDEMARK5b1e");
        fs::create_dir_all(&dir).unwrap();
        CanonicalDir::new(&dir).unwrap()
    }

    fn base(fx: &Fixture) -> PathBuf {
        fx.root.path().parent().unwrap().to_path_buf()
    }

    #[test]
    fn h10_a_leading_tilde_is_refused_and_an_inner_one_is_not() {
        let fx = Fixture::new();
        let sandbox = fx.sandbox(Access::ReadWrite);
        for input in ["~/x", "~root/.ssh", "~"] {
            let error = sandbox.check(input, Access::Read).unwrap_err();
            assert_eq!(error.kind(), SandboxErrorKind::Tilde, "{input}");
            assert_template(&error, input, &fx);
        }
        assert_eq!(
            sandbox.check("a/~", Access::Read).unwrap().standing(),
            Standing::Allowed
        );
    }

    #[test]
    fn h11_every_parent_component_is_refused() {
        let fx = Fixture::new();
        let sandbox = fx.sandbox(Access::ReadWrite);
        let absolute = abs(&fx.root, "../etc");
        for input in ["../x", "a/../b", "a/..", absolute.as_str()] {
            let error = sandbox.check(input, Access::Read).unwrap_err();
            assert_eq!(error.kind(), SandboxErrorKind::ParentComponent, "{input}");
            assert_template(&error, input, &fx);
        }
    }

    #[test]
    fn h25_an_absolute_path_in_no_entry_is_outside() {
        let fx = Fixture::new();
        let outside = outside(&fx);
        fs::write(outside.path().join("SECRET"), b"x").unwrap();
        let input = abs(&outside, "SECRET");
        let sandbox = fx.sandbox(Access::ReadWrite);
        let checked = sandbox.check(&input, Access::Read).unwrap();
        assert_eq!(checked.standing(), Standing::Outside);
        assert_eq!(checked.dir(), &outside);
        assert!(checked.target_exists());
        assert!(checked.always_eligible());
        assert!(checked.entry().is_none());
        // The tool column: not allowed until a grant, and then the file opens through the grant's dir.
        let error = sandbox.open_file(&input).unwrap_err();
        assert_eq!(error.kind(), SandboxErrorKind::NotAllowed);
        assert_template(&error, &input, &fx);
        let once = sandbox.with_grant(&checked.grant_once()).unwrap();
        assert_eq!(read_all(once.open_file(&input).unwrap()), b"x");
        let always = sandbox.with_grant(&checked.grant_dir().unwrap()).unwrap();
        assert_eq!(read_all(always.open_file(&input).unwrap()), b"x");
        // A read grant does not write.
        let error = once
            .write_file(&input, b"y", &WriteOptions::new())
            .unwrap_err();
        assert_eq!(error.kind(), SandboxErrorKind::NotAllowed);
        assert_eq!(fs::read(outside.path().join("SECRET")).unwrap(), b"x");
    }

    #[test]
    fn h03_h10_h11_syntax_refusals_reach_every_tool_with_the_same_kind() {
        let fx = Fixture::new();
        let sandbox = fx.sandbox(Access::ReadWrite);
        let mut cases = vec![
            ("a\0b", SandboxErrorKind::ControlCharacter),
            ("~/x", SandboxErrorKind::Tilde),
            ("~root/.ssh", SandboxErrorKind::Tilde),
            ("../x", SandboxErrorKind::ParentComponent),
            ("a/../b", SandboxErrorKind::ParentComponent),
            ("a/..", SandboxErrorKind::ParentComponent),
        ];
        if cfg!(windows) {
            cases.push(("..\\x", SandboxErrorKind::ParentComponent));
        }
        for (input, kind) in cases {
            let errors = [
                sandbox.check(input, Access::Read).unwrap_err(),
                sandbox.open_file(input).unwrap_err(),
                sandbox.open_dir(input).unwrap_err(),
                sandbox
                    .write_file(input, b"x", &WriteOptions::new())
                    .unwrap_err(),
            ];
            for error in errors {
                assert_eq!(error.kind(), kind, "{input:?}");
                assert_template(&error, input, &fx);
            }
        }
        // An inner tilde is a plain name.
        assert_eq!(
            sandbox.open_file("a/~").unwrap_err().kind(),
            SandboxErrorKind::NotFound
        );
    }

    #[test]
    fn h27_nested_entries_the_longer_one_wins_either_way() {
        let fx = Fixture::new();
        fs::create_dir(fx.root.path().join("w")).unwrap();
        let nested = CanonicalDir::new(fx.root.path().join("w")).unwrap();
        for order in [false, true] {
            let outer = AllowedEntry::new(fx.root.clone(), Access::Read);
            let inner = AllowedEntry::new(nested.clone(), Access::ReadWrite);
            let builder = Sandbox::builder(fx.root.clone())
                .home(fx.home.path())
                .protect(&fx.protected);
            let builder = if order {
                builder.entry(inner).entry(outer)
            } else {
                builder.entry(outer).entry(inner)
            };
            let sandbox = builder.build().unwrap();
            assert_eq!(
                sandbox.check("w/x", Access::ReadWrite).unwrap().standing(),
                Standing::Allowed,
                "order {order}"
            );
            assert_eq!(
                sandbox.check("x", Access::ReadWrite).unwrap().standing(),
                Standing::NeedsWrite,
                "order {order}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn h28_a_link_in_an_outside_prefix_gives_outside_on_the_canonical_form() {
        let fx = Fixture::new();
        let outside = outside(&fx);
        std::os::unix::fs::symlink(outside.path(), base(&fx).join("alias")).unwrap();
        let input = base(&fx).join("alias").join("f");
        let sandbox = fx.sandbox(Access::ReadWrite);
        let checked = sandbox
            .check(input.to_str().unwrap(), Access::Read)
            .unwrap();
        assert_eq!(checked.standing(), Standing::Outside);
        assert_eq!(checked.dir(), &outside);
        assert_eq!(checked.display(), abs(&outside, "f"));
        assert!(!checked.display().contains("alias"));
        // The tool column: the alias is not an entry, so it is `NotAllowed`; the grant opens the real file
        // through the pinned canonical dir, never through the alias.
        fs::write(outside.path().join("f"), OUTSIDE_BYTES).unwrap();
        let input = input.to_str().unwrap();
        assert_eq!(
            sandbox.open_file(input).unwrap_err().kind(),
            SandboxErrorKind::NotAllowed
        );
        let granted = sandbox.with_grant(&checked.grant_once()).unwrap();
        assert_eq!(read_all(granted.open_file(input).unwrap()), OUTSIDE_BYTES);
    }

    #[test]
    fn h28b_a_tmp_path_on_macos_shows_the_private_form() {
        if !cfg!(target_vendor = "apple") {
            skip!("H28b", "macOS only");
        }
        let name = format!("fssbx-h28b-{}", std::process::id());
        let real = Path::new("/private/tmp").join(&name);
        fs::create_dir_all(&real).unwrap();
        fs::write(real.join("f"), OUTSIDE_BYTES).unwrap();
        let fx = Fixture::new();
        let input = format!("/tmp/{name}/f");
        // One sandbox for the check and the tool call: a grant belongs to the sandbox that minted it. The dir
        // stays in place between the two: a dir that is removed and made again has a new identity, and the
        // grant rightly answers `RootChanged`.
        let sandbox = fx.sandbox(Access::Read);
        let result = sandbox.check(&input, Access::Read).map(|checked| {
            let granted = sandbox.with_grant(&checked.grant_once()).unwrap();
            (
                checked.standing(),
                checked.display().to_owned(),
                granted.open_file(&input).map(read_all),
            )
        });
        fs::remove_dir_all(&real).unwrap();
        let (standing, display, opened) = result.unwrap();
        assert_eq!(standing, Standing::Outside);
        assert!(display.starts_with("/private/tmp"));
        // The tool column: the grant opens the file under the private form.
        assert_eq!(opened.unwrap(), OUTSIDE_BYTES);
    }

    #[test]
    fn h29_an_upper_cased_entry_path_matches_only_where_the_fold_is_on() {
        let fx = Fixture::new();
        fs::write(fx.root.path().join("f"), OUTSIDE_BYTES).unwrap();
        let input = abs(&fx.root, "f").to_uppercase();
        let sandbox = fx.sandbox(Access::ReadWrite);
        let checked = sandbox.check(&input, Access::Read).unwrap();
        let folds = cfg!(any(target_vendor = "apple", windows));
        let expected = if folds {
            Standing::Allowed
        } else {
            Standing::Outside
        };
        assert_eq!(checked.standing(), expected);
        // The tool column: the same file opens where the fold is on, and is `NotAllowed` where it is not.
        let opened = sandbox.open_file(&input);
        if folds {
            assert_eq!(read_all(opened.unwrap()), OUTSIDE_BYTES);
        } else {
            assert_eq!(opened.unwrap_err().kind(), SandboxErrorKind::NotAllowed);
        }
    }

    #[test]
    fn h30_an_nfd_spelling_of_the_entry_matches_only_where_the_fold_is_on() {
        let fx = Fixture::new();
        let dir = fx.root.path().join("caf\u{e9}");
        fs::create_dir(&dir).unwrap();
        let entry = CanonicalDir::new(&dir).unwrap();
        let sandbox = Sandbox::builder(fx.root.clone())
            .entry(AllowedEntry::new(entry, Access::ReadWrite))
            .home(fx.home.path())
            .protect(&fx.protected)
            .build()
            .unwrap();
        fs::write(dir.join("f"), OUTSIDE_BYTES).unwrap();
        let input = abs(&fx.root, "cafe\u{301}/f");
        let checked = sandbox.check(&input, Access::Read).unwrap();
        let opened = sandbox.open_file(&input);
        if cfg!(any(target_vendor = "apple", windows)) {
            assert_eq!(checked.standing(), Standing::Allowed);
            assert_eq!(read_all(opened.unwrap()), OUTSIDE_BYTES);
        } else {
            assert_eq!(checked.standing(), Standing::Outside);
            assert_eq!(opened.unwrap_err().kind(), SandboxErrorKind::NotAllowed);
        }
    }

    #[test]
    fn h31_the_env_family_is_secret_in_every_spelling() {
        let fx = Fixture::new();
        let sandbox = fx.sandbox(Access::ReadWrite);
        for input in [".env", ".ENV", ".Env.Local", "sub/.env.production"] {
            let error = sandbox.check(input, Access::Read).unwrap_err();
            assert_eq!(
                error.kind(),
                SandboxErrorKind::Denied(DenyKind::Secret),
                "{input}"
            );
            assert_template(&error, input, &fx);
        }
    }

    #[test]
    fn h31b_the_env_templates_are_readable_and_writable() {
        let fx = Fixture::new();
        let sandbox = fx.sandbox(Access::ReadWrite);
        for input in [".env.example", ".ENV.Sample", ".env.template", ".env.dist"] {
            assert_eq!(
                sandbox.check(input, Access::Read).unwrap().standing(),
                Standing::Allowed,
                "{input}"
            );
        }
    }

    #[test]
    fn h34b_the_credentials_carve_outs_are_source_and_docs_only() {
        let fx = Fixture::new();
        let sandbox = fx.sandbox(Access::ReadWrite);
        for input in ["credentials.rs", "src/Credentials.py", "credentials.md"] {
            assert_eq!(
                sandbox.check(input, Access::Read).unwrap().standing(),
                Standing::Allowed,
                "{input}"
            );
        }
        for input in ["credentials.yaml", "credentials.toml"] {
            let error = sandbox.check(input, Access::Read).unwrap_err();
            assert_eq!(
                error.kind(),
                SandboxErrorKind::Denied(DenyKind::Secret),
                "{input}"
            );
        }
    }

    #[test]
    fn h38_a_protected_dir_is_denied_for_reads_and_writes_in_any_case() {
        let fx = Fixture::new();
        let sandbox = Sandbox::builder(fx.root.clone())
            .entry(AllowedEntry::new(fx.root.clone(), Access::ReadWrite))
            .home(fx.home.path())
            .protect(fx.root.path().join("cfg"))
            .build()
            .unwrap();
        for (input, need) in [
            ("cfg/allowed-dirs.json", Access::Read),
            ("cfg/x", Access::ReadWrite),
            ("CFG/x", Access::ReadWrite),
        ] {
            let error = sandbox.check(input, need).unwrap_err();
            assert_eq!(
                error.kind(),
                SandboxErrorKind::Denied(DenyKind::Protected),
                "{input}"
            );
            assert_template(&error, input, &fx);
        }
    }

    #[cfg(unix)]
    #[test]
    fn h38c_a_protected_dir_created_later_under_a_linked_parent_is_denied() {
        let fx = Fixture::new();
        fs::create_dir(fx.root.path().join("real")).unwrap();
        std::os::unix::fs::symlink(fx.root.path().join("real"), fx.root.path().join("cfglink"))
            .unwrap();
        let sandbox = Sandbox::builder(fx.root.clone())
            .entry(AllowedEntry::new(fx.root.clone(), Access::ReadWrite))
            .home(fx.home.path())
            .protect(fx.root.path().join("cfglink").join("app"))
            .build()
            .unwrap();
        fs::create_dir_all(fx.root.path().join("real/app")).unwrap();
        fs::write(fx.root.path().join("real/app/f"), b"x").unwrap();
        let error = sandbox.check("real/app/f", Access::Read).unwrap_err();
        assert_eq!(error.kind(), SandboxErrorKind::Denied(DenyKind::Protected));
        assert_template(&error, "real/app/f", &fx);
        // The tool column: the real path is denied too.
        let error = sandbox.open_file("real/app/f").unwrap_err();
        assert_eq!(error.kind(), SandboxErrorKind::Denied(DenyKind::Protected));
        let error = sandbox
            .write_file("real/app/g", b"x", &WriteOptions::new())
            .unwrap_err();
        assert_eq!(error.kind(), SandboxErrorKind::Denied(DenyKind::Protected));
        assert!(!fx.root.path().join("real/app/g").exists());
    }

    #[test]
    fn h41_an_entry_in_or_under_a_deny_dir_is_refused_by_with_entry_and_build() {
        let fx = Fixture::new();
        fs::create_dir_all(fx.root.path().join(".ssh")).unwrap();
        let ssh = CanonicalDir::new(fx.root.path().join(".ssh")).unwrap();
        let sandbox = fx.sandbox(Access::Read);
        let error = sandbox
            .with_entry(AllowedEntry::new(ssh.clone(), Access::Read))
            .unwrap_err();
        assert_eq!(
            error.kind(),
            SandboxBuildErrorKind::EntryDenied(DenyKind::Secret)
        );
        let built = Sandbox::builder(fx.root.clone())
            .entry(AllowedEntry::new(ssh, Access::Read))
            .no_protected_dirs()
            .build()
            .unwrap_err();
        assert_eq!(
            built.kind(),
            SandboxBuildErrorKind::EntryDenied(DenyKind::Secret)
        );
        // An entry under a protected dir.
        fs::create_dir_all(fx.root.path().join("cfg/inner")).unwrap();
        let inner = CanonicalDir::new(fx.root.path().join("cfg/inner")).unwrap();
        let guarded = Sandbox::builder(fx.root.clone())
            .protect(fx.root.path().join("cfg"))
            .build()
            .unwrap();
        let error = guarded
            .with_entry(AllowedEntry::new(inner, Access::Read))
            .unwrap_err();
        assert_eq!(
            error.kind(),
            SandboxBuildErrorKind::EntryDenied(DenyKind::Protected)
        );
        if cfg!(any(target_os = "linux", target_os = "android")) {
            let proc = CanonicalDir::new("/proc").unwrap();
            let error = sandbox
                .with_entry(AllowedEntry::new(proc, Access::Read))
                .unwrap_err();
            assert_eq!(
                error.kind(),
                SandboxBuildErrorKind::EntryDenied(DenyKind::SystemDir)
            );
        } else {
            skip!("H41", "the `/proc` part runs on Linux only");
        }
    }

    #[test]
    fn h41b_build_needs_a_protection_decision() {
        let fx = Fixture::new();
        let error = Sandbox::builder(fx.root.clone())
            .entry(AllowedEntry::new(fx.root.clone(), Access::Read))
            .build()
            .unwrap_err();
        assert_eq!(error.kind(), SandboxBuildErrorKind::ProtectionUnset);
        // A build error is for the developer: it is not a `SandboxError` and has no template.
        assert!(error.to_string().contains("no_protected_dirs"), "{error}");
    }

    #[test]
    fn h72_an_outside_prefix_with_a_file_or_a_missing_dir_is_still_outside() {
        let fx = Fixture::new();
        let outside = outside(&fx);
        fs::write(outside.path().join("file"), b"x").unwrap();
        let sandbox = fx.sandbox(Access::ReadWrite);
        for (rel, kind) in [
            ("file/x", SandboxErrorKind::NotADirectory),
            ("missing/x", SandboxErrorKind::NotFound),
        ] {
            let input = abs(&outside, rel);
            let checked = sandbox.check(&input, Access::Read).unwrap();
            assert_eq!(checked.standing(), Standing::Outside, "{rel}");
            assert_eq!(checked.dir(), &outside, "{rel}");
            // The tool column: `NotAllowed` first, and the real error only once a person has said yes.
            let error = sandbox.open_file(&input).unwrap_err();
            assert_eq!(error.kind(), SandboxErrorKind::NotAllowed, "{rel}");
            assert_template(&error, &input, &fx);
            let granted = sandbox.with_grant(&checked.grant_once()).unwrap();
            assert_eq!(granted.open_file(&input).unwrap_err().kind(), kind, "{rel}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn h72b_an_unsearchable_outside_prefix_is_still_outside() {
        if rustix::process::geteuid().is_root() {
            skip!("H72b", "running as root, which searches every dir");
        }
        let fx = Fixture::new();
        let outside = outside(&fx);
        let locked = outside.path().join("locked");
        fs::create_dir(&locked).unwrap();
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o000)).unwrap();
        let input = abs(&outside, "locked/x");
        let sandbox = fx.sandbox(Access::ReadWrite);
        let result = sandbox.check(&input, Access::Read);
        let tool = sandbox.open_file(&input);
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o755)).unwrap();
        let checked = result.unwrap();
        assert_eq!(checked.standing(), Standing::Outside);
        assert_eq!(checked.dir(), &outside);
        // The dir that is shown is an ancestor of the target, so `always` is not offered for it.
        assert!(!checked.always_eligible());
        // The tool column: still `NotAllowed`, and no OS error reaches the model.
        let error = tool.unwrap_err();
        assert_eq!(error.kind(), SandboxErrorKind::NotAllowed);
        assert_template(&error, &input, &fx);
    }

    #[cfg(unix)]
    #[test]
    fn h72c_a_link_loop_in_an_outside_prefix_is_still_outside() {
        let fx = Fixture::new();
        let outside = outside(&fx);
        std::os::unix::fs::symlink("loop", outside.path().join("loop")).unwrap();
        let input = abs(&outside, "loop/x");
        let sandbox = fx.sandbox(Access::ReadWrite);
        let checked = sandbox.check(&input, Access::Read).unwrap();
        assert_eq!(checked.standing(), Standing::Outside);
        assert_eq!(checked.dir(), &outside);
        // The tool column: `NotAllowed` without a grant, and no loop error before a person has said yes.
        let error = sandbox.open_file(&input).unwrap_err();
        assert_eq!(error.kind(), SandboxErrorKind::NotAllowed);
        assert_template(&error, &input, &fx);
    }

    #[test]
    fn h75_a_once_grant_is_exact() {
        let fx = Fixture::new();
        let outside = outside(&fx);
        fs::create_dir(outside.path().join("a")).unwrap();
        fs::write(outside.path().join("a/b.txt"), b"granted").unwrap();
        fs::write(outside.path().join("a/c.txt"), b"sibling").unwrap();
        let sandbox = fx.sandbox(Access::ReadWrite);
        let b = abs(&outside, "a/b.txt");
        let c = abs(&outside, "a/c.txt");
        let checked = sandbox.check(&b, Access::Read).unwrap();
        let grant = checked.grant_once();
        assert_eq!(grant.scope(), GrantScope::Target);
        // Without the grant, neither opens.
        for input in [&b, &c] {
            let error = sandbox.open_file(input).unwrap_err();
            assert_eq!(error.kind(), SandboxErrorKind::NotAllowed);
            assert_template(&error, input, &fx);
        }
        // With it, the exact target opens and its sibling does not.
        let granted = sandbox.with_grant(&grant).unwrap();
        assert_eq!(read_all(granted.open_file(&b).unwrap()), b"granted");
        let error = granted.open_file(&c).unwrap_err();
        assert_eq!(error.kind(), SandboxErrorKind::NotAllowed);
        assert_template(&error, &c, &fx);
        // Not a write, and not another sandbox's call.
        assert_eq!(
            granted
                .write_file(&b, b"x", &WriteOptions::new())
                .unwrap_err()
                .kind(),
            SandboxErrorKind::NotAllowed
        );
        let other = fx.sandbox(Access::ReadWrite);
        assert_eq!(
            other.with_grant(&grant).unwrap_err().kind(),
            SandboxBuildErrorKind::ForeignGrant,
            "a grant belongs to the sandbox that minted it"
        );
        assert_eq!(
            other.open_file(&b).unwrap_err().kind(),
            SandboxErrorKind::NotAllowed
        );
    }

    #[test]
    fn h76_a_deep_create_is_once_only() {
        let fx = Fixture::new();
        let outside = outside(&fx);
        let sandbox = Sandbox::builder(fx.root.clone())
            .entry(AllowedEntry::new(fx.root.clone(), Access::Read))
            .home(outside.path())
            .protect(&fx.protected)
            .build()
            .unwrap();
        let input = abs(&outside, "new/deep/x.md");
        let checked = sandbox.check(&input, Access::ReadWrite).unwrap();
        assert_eq!(checked.created_dirs(), 2);
        assert!(checked.grant_dir().is_none());
        // The tool column: without the grant, nothing is made.
        let options = WriteOptions::new().with_create_dirs(true);
        let error = sandbox.write_file(&input, b"x", &options).unwrap_err();
        assert_eq!(error.kind(), SandboxErrorKind::NotAllowed);
        assert!(!outside.path().join("new").exists());
        // With it, exactly two levels and the file; a sibling name is still not allowed.
        let granted = sandbox.with_grant(&checked.grant_once()).unwrap();
        let report = granted.write_file(&input, b"x", &options).unwrap();
        assert_eq!(report.created_dirs, 2);
        assert_eq!(
            fs::read(outside.path().join("new/deep/x.md")).unwrap(),
            b"x"
        );
        let error = granted
            .write_file(&abs(&outside, "new/deep/y.md"), b"y", &options)
            .unwrap_err();
        assert_eq!(error.kind(), SandboxErrorKind::NotAllowed);
        assert!(!outside.path().join("new/deep/y.md").exists());
    }

    #[cfg(unix)]
    #[test]
    fn h77_replacing_an_entry_after_the_dir_was_remade_is_root_changed() {
        let fx = Fixture::new();
        let sandbox = fx.sandbox(Access::ReadWrite);
        let moved = base(&fx).join("root.moved");
        fs::rename(fx.root.path(), &moved).unwrap();
        fs::create_dir(fx.root.path()).unwrap();
        let fresh = CanonicalDir::new(fx.root.path()).unwrap();
        let error = sandbox
            .with_entry(AllowedEntry::new(fresh, Access::ReadWrite))
            .unwrap_err();
        assert_eq!(error.kind(), SandboxBuildErrorKind::EntryReplaced);
        // A build error is for the developer and names the folder the app gave.
        assert!(error.path().is_some());
        assert!(error.to_string().contains("replaced"), "{error}");
    }

    #[cfg(unix)]
    #[test]
    fn h79_a_link_into_an_entry_suggests_the_entry_relative_path() {
        let fx = Fixture::new();
        std::os::unix::fs::symlink(fx.root.path(), base(&fx).join("l")).unwrap();
        let input = base(&fx).join("l").join("f");
        let checked = fx
            .sandbox(Access::ReadWrite)
            .check(input.to_str().unwrap(), Access::Read)
            .unwrap();
        assert_eq!(checked.standing(), Standing::Outside);
        assert_eq!(checked.suggestion(), Some("f"));
        // The tool column: the alias is not an entry path, so the tool says `NotAllowed`.
        let error = fx
            .sandbox(Access::ReadWrite)
            .open_file(input.to_str().unwrap())
            .unwrap_err();
        assert_eq!(error.kind(), SandboxErrorKind::NotAllowed);
    }
}

// A root file's `mod x;` would find `tests/tools.rs`, which is another test; so the path is explicit.
#[path = "fs_sandbox/tools.rs"]
mod tools;

// The delete and move rows (0012). Registered once in P0.2, so that no later step edits this list.
#[path = "fs_sandbox/manage.rs"]
mod manage;
#[path = "fs_sandbox/manage_scan.rs"]
mod manage_scan;
#[cfg(windows)]
#[path = "fs_sandbox/manage_windows.rs"]
mod manage_windows;

/// The Windows rows (step 7). The syntax rows go through `Sandbox::check`; the others open or write through the
/// tool entry points. A junction is made with `cmd /C mklink /J`, which needs no privilege; when it cannot be
/// made the row skips, and under `CI=true` it fails instead.
#[cfg(windows)]
mod windows {
    use super::*;
    use llm_discovery_agent_core::fs_sandbox::{DenyKind, WriteOptions};
    use std::process::Command;

    /// What the outside file holds. No error text may show it.
    const MARKER: &str = "SECRETMARK-3b9e";

    /// Makes the junction `link` to `target`; false when `mklink` fails.
    fn junction(link: &Path, target: &Path) -> bool {
        Command::new("cmd")
            .args(["/C", "mklink", "/J"])
            .arg(link)
            .arg(target)
            .output()
            .is_ok_and(|out| out.status.success())
    }

    /// A dir next to the root, with the marker file in it.
    fn outside(fx: &Fixture) -> PathBuf {
        let dir = fx.home.path().join("outside");
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("SECRET"), MARKER).unwrap();
        dir
    }

    /// Asserts that `input` is refused by `check` with `kind`, with a template-shaped text.
    fn refuses(fx: &Fixture, input: &str, kind: SandboxErrorKind) {
        let error = fx
            .sandbox(Access::ReadWrite)
            .check(input, Access::Read)
            .expect_err(input);
        assert_eq!(error.kind(), kind, "{input:?}");
        assert_template(&error, input, fx);
    }

    fn refuses_all(inputs: &[&str], kind: SandboxErrorKind) {
        let fx = Fixture::new();
        for input in inputs {
            refuses(&fx, input, kind);
        }
    }

    #[test]
    fn h14_drive_relative() {
        refuses_all(&["C:foo", "c:"], SandboxErrorKind::DriveRelative);
    }

    #[test]
    fn h15_unc() {
        refuses_all(&["\\\\srv\\s\\x", "//srv/s/x"], SandboxErrorKind::UncPath);
    }

    #[test]
    fn h16_verbatim_and_device() {
        refuses_all(
            &[
                "\\\\?\\C:\\x",
                "\\\\.\\C:\\x",
                "\\\\?\\UNC\\s\\x",
                "\\\\.\\pipe\\x",
                "\\??\\C:\\x",
            ],
            SandboxErrorKind::DevicePath,
        );
    }

    #[test]
    fn h17_alternate_data_streams() {
        refuses_all(&["a.txt:secret", ".env::$DATA"], SandboxErrorKind::Colon);
    }

    #[test]
    fn h18_reserved_names() {
        refuses_all(
            &[
                "CON",
                "nul.txt",
                "Com1.log",
                "COM\u{b9}",
                "CONIN$",
                "con .txt",
                "a/AUX/b",
            ],
            SandboxErrorKind::ReservedName,
        );
    }

    #[test]
    fn h19_trailing_dot_or_space() {
        refuses_all(
            &[".env.", "a ", "dir./x"],
            SandboxErrorKind::TrailingDotOrSpace,
        );
    }

    #[test]
    fn h20_invalid_characters() {
        refuses_all(
            &["a<b", "a|b", "a?b", "a*b", "a\"b"],
            SandboxErrorKind::InvalidCharacter,
        );
    }

    #[test]
    fn h21_rooted_without_a_drive() {
        refuses_all(&["\\x"], SandboxErrorKind::RootRelative);
    }

    #[test]
    fn h45w_a_junction_below_the_entry_is_refused_and_never_followed() {
        let fx = Fixture::new();
        let outside = outside(&fx);
        if !junction(&fx.root.path().join("l"), &outside) {
            skip!("H45w", "mklink /J failed");
        }
        let error = fx.sandbox(Access::Read).open_file("l/SECRET").unwrap_err();
        assert_eq!(error.kind(), SandboxErrorKind::Symlink);
        assert!(!error.to_string().contains(MARKER));
        assert_template(&error, "l/SECRET", &fx);
    }

    #[test]
    fn h46w_a_junction_as_the_final_component_is_refused_for_a_file_and_a_dir() {
        let fx = Fixture::new();
        let outside = outside(&fx);
        fs::create_dir(fx.root.path().join("dir")).unwrap();
        if !junction(&fx.root.path().join("dir").join("link"), &outside) {
            skip!("H46w", "mklink /J failed");
        }
        let sandbox = fx.sandbox(Access::Read);
        let file = sandbox.open_file("dir/link").unwrap_err();
        assert_eq!(file.kind(), SandboxErrorKind::Symlink);
        let dir = sandbox.open_dir("dir/link").unwrap_err();
        assert_eq!(dir.kind(), SandboxErrorKind::Symlink);
        assert!(!file.to_string().contains(MARKER) && !dir.to_string().contains(MARKER));
    }

    #[test]
    fn h47w_a_write_through_a_junction_is_refused_and_leaves_the_outside_alone() {
        let fx = Fixture::new();
        let outside = outside(&fx);
        if !junction(&fx.root.path().join("l"), &outside) {
            skip!("H47w", "mklink /J failed");
        }
        let sandbox = fx.sandbox(Access::ReadWrite);
        for target in ["l/new", "l"] {
            let error = sandbox
                .write_file(target, b"overwritten", &WriteOptions::new())
                .unwrap_err();
            assert_eq!(error.kind(), SandboxErrorKind::Symlink, "{target}");
        }
        let names: Vec<_> = fs::read_dir(&outside)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(names, ["SECRET"], "nothing new, and no temp file");
        assert_eq!(fs::read_to_string(outside.join("SECRET")).unwrap(), MARKER);
    }

    #[test]
    fn h54w_a_dir_swapped_for_a_junction_between_check_and_open_is_refused() {
        let fx = Fixture::new();
        let outside = outside(&fx);
        fs::create_dir(fx.root.path().join("a")).unwrap();
        fs::write(fx.root.path().join("a").join("f"), "inside").unwrap();
        let sandbox = fx.sandbox(Access::Read);
        sandbox.check("a/f", Access::Read).unwrap();
        fs::rename(fx.root.path().join("a"), fx.root.path().join("a.old")).unwrap();
        if !junction(&fx.root.path().join("a"), &outside) {
            skip!("H54w", "mklink /J failed");
        }
        let error = sandbox.open_file("a/f").unwrap_err();
        assert_eq!(error.kind(), SandboxErrorKind::Symlink);
        assert!(!error.to_string().contains(MARKER));
    }

    #[test]
    fn h56_a_replaced_entry_dir_is_a_changed_root() {
        let fx = Fixture::new();
        fs::write(fx.root.path().join("f"), "x").unwrap();
        let sandbox = fx.sandbox(Access::Read);
        sandbox.open_file("f").unwrap();
        let old = fx.root.path().with_extension("old");
        fs::rename(fx.root.path(), &old).unwrap();
        fs::create_dir(fx.root.path()).unwrap();
        fs::write(fx.root.path().join("f"), "x").unwrap();
        let error = sandbox.open_file("f").unwrap_err();
        assert_eq!(error.kind(), SandboxErrorKind::RootChanged);
    }

    #[test]
    fn h66_an_8_3_name_of_a_deny_file_is_refused_lexically() {
        let fx = Fixture::new();
        fs::write(fx.root.path().join("credentials.json"), "k").unwrap();
        let error = fx
            .sandbox(Access::Read)
            .open_file("CREDEN~1.JSO")
            .unwrap_err();
        assert_eq!(error.kind(), SandboxErrorKind::ShortName);
        assert_template(&error, "CREDEN~1.JSO", &fx);
    }

    #[test]
    fn h67_a_junction_is_a_symlink() {
        let fx = Fixture::new();
        let outside = outside(&fx);
        if !junction(&fx.root.path().join("j"), &outside) {
            skip!("H67", "mklink /J failed");
        }
        let error = fx.sandbox(Access::Read).open_file("j/SECRET").unwrap_err();
        assert_eq!(error.kind(), SandboxErrorKind::Symlink);
        assert!(!error.to_string().contains(MARKER));
    }

    #[test]
    fn h68_ntfs_names_are_case_insensitive_for_the_deny_set() {
        let fx = Fixture::new();
        fs::write(fx.root.path().join(".env"), "k").unwrap();
        let error = fx.sandbox(Access::Read).open_file(".ENV").unwrap_err();
        assert_eq!(error.kind(), SandboxErrorKind::Denied(DenyKind::Secret));
        assert_template(&error, ".ENV", &fx);
    }
}

#[test]
fn the_fixture_has_unique_markers_in_its_canonical_dirs() {
    let fixture = Fixture::new();
    assert!(fixture.root.display().contains("ROOTMARK7f3a"));
    assert!(fixture.home.display().contains("HOMEMARK91c2"));
    assert!(fixture.protected.to_str().unwrap().contains("PROTMARKd04e"));
    assert!(!fixture.protected.exists());
    assert_eq!(fixture.markers.len(), 3);
}

#[test]
fn abs_builds_from_the_canonical_form() {
    let fixture = Fixture::new();
    let input = abs(&fixture.root, "src/main.rs");
    assert!(input.starts_with(fixture.root.display()) || cfg!(windows));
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
fn the_template_check_accepts_a_tool_refusal_and_names_no_marker() {
    let fixture = Fixture::new();
    let error = fixture
        .sandbox(Access::Read)
        .open_file("missing")
        .unwrap_err();
    assert_eq!(error.kind(), SandboxErrorKind::NotFound);
    assert_template(&error, "missing", &fixture);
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
        [
            "H64", "H45w", "H46w", "H47w", "H54w", "H66", "H67", "dm22", "dm24"
        ]
    );
}
