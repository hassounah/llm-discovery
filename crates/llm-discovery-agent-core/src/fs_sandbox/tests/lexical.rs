//! Unit tests of the front half of the checks and of `check` (`lexical.rs`, `grant.rs` and the builder in
//! `mod.rs`): no syscall before the deny (H39b), the refusals before any syscall (H25, H26, H75, H76), the
//! outside branch (H28, H72 to H72c, H78, H79), `always_eligible` (H69b), `with_entry` (H77, H41) and `protect`
//! (H38, H38c).

#[cfg(unix)]
use std::ffi::OsStr;
use std::fs;
#[cfg(unix)]
use std::os::unix::ffi::OsStrExt;
use std::path::{MAIN_SEPARATOR_STR, Path, PathBuf};
use std::sync::Arc;

use tempfile::TempDir;

use super::super::canonical::{counter, probe};
use super::super::lexical::{OutsideRefusal, Want, mint_child};
use super::super::{
    MAX_GRANTS, SandboxBuildError, SandboxBuildErrorKind, eligible_components, is_root,
};
use super::*;

/// A base dir with a `root` (anchor and entry), an `outside` holding a `SECRET` file, and a `home`.
struct Fx {
    _tmp: TempDir,
    base: PathBuf,
    root: CanonicalDir,
    outside: CanonicalDir,
    home: CanonicalDir,
}

impl Fx {
    fn new() -> Self {
        let tmp = tempfile::tempdir().unwrap();
        // Without the verbatim `\\?\` that Windows' `canonicalize` adds: the tests build model inputs from
        // this path, and `\\?\` is a `DevicePath` refusal. `CanonicalDir::new` canonicalizes again.
        let base = plain(&fs::canonicalize(tmp.path()).unwrap());
        for name in ["root", "outside", "home"] {
            fs::create_dir(base.join(name)).unwrap();
        }
        fs::write(base.join("outside").join("SECRET"), b"secret").unwrap();
        Self {
            root: CanonicalDir::new(base.join("root")).unwrap(),
            outside: CanonicalDir::new(base.join("outside")).unwrap(),
            home: CanonicalDir::new(base.join("home")).unwrap(),
            base,
            _tmp: tmp,
        }
    }

    fn builder(&self, access: Access) -> SandboxBuilder {
        Sandbox::builder(self.root.clone())
            .entry(AllowedEntry::new(self.root.clone(), access))
            .home(self.home.path())
    }

    fn sandbox(&self, access: Access) -> Sandbox {
        self.builder(access).no_protected_dirs().build().unwrap()
    }

    /// `rel` is joined as text: onto a verbatim `\\?\` path, `Path::join` resolves `..` and `.`.
    fn abs(&self, dir: &CanonicalDir, rel: &str) -> String {
        let base = plain(dir.path()).to_str().unwrap().to_owned();
        if rel.is_empty() {
            base
        } else {
            format!(
                "{base}{MAIN_SEPARATOR_STR}{}",
                rel.replace('/', MAIN_SEPARATOR_STR)
            )
        }
    }
}

/// `path` without the `\\?\` prefix (a no-op where there is none).
fn plain(path: &Path) -> PathBuf {
    let text = path.to_str().unwrap();
    PathBuf::from(text.strip_prefix(r"\\?\").unwrap_or(text))
}

fn kind<T: std::fmt::Debug>(result: Result<T, SandboxError>) -> SandboxErrorKind {
    result.unwrap_err().kind()
}

/// The kind of a build error.
fn build_kind<T: std::fmt::Debug>(result: Result<T, SandboxBuildError>) -> SandboxBuildErrorKind {
    result.unwrap_err().kind()
}

/// F4: vfat and SMB strip trailing dots and spaces, so a write to `.x.<16 hex>.tmp.` would land on a name that
/// listings hide. The refusal tries the name trimmed, in the name or in a folder on the way. A read is not
/// refused, and an ordinary name with a trailing dot is not either. Unix only: on Windows the syntax step
/// refuses a trailing dot or space first (`TrailingDotOrSpace`).
#[cfg(unix)]
#[test]
fn a_write_to_a_temp_name_with_trailing_dots_or_spaces_is_refused() {
    let fx = Fx::new();
    let sandbox = fx.sandbox(Access::ReadWrite);
    for name in [
        ".x.0123456789abcdef.tmp",
        ".x.0123456789abcdef.tmp.",
        ".x.0123456789abcdef.tmp..",
        ".x.0123456789abcdef.tmp ",
        ".x.0123456789abcdef.tmp. .",
    ] {
        for input in [
            fx.abs(&fx.root, name),
            fx.abs(&fx.root, &format!("{name}/y")),
        ] {
            let error = sandbox.front(&input, Want::Write).err().unwrap();
            assert_eq!(error.kind(), SandboxErrorKind::ReservedName, "{name:?}");
            if name.ends_with('.') || name.ends_with(' ') {
                // The read of the same name is not refused.
                assert!(sandbox.front(&input, Want::File).is_ok(), "{name:?}");
            }
        }
    }
    for name in ["x.", "x. ", ".x.tmp.", ".x.0123456789abcdeg.tmp."] {
        let input = fx.abs(&fx.root, name);
        assert!(sandbox.front(&input, Want::Write).is_ok(), "{name:?}");
    }
}

#[test]
fn a_path_inside_an_entry_is_allowed_with_its_relative_display() {
    let fx = Fx::new();
    fs::create_dir(fx.root.path().join("src")).unwrap();
    fs::write(fx.root.path().join("src").join("main.rs"), b"fn main() {}").unwrap();
    let sandbox = fx.sandbox(Access::ReadWrite);
    let checked = sandbox.check("src/main.rs", Access::Read).unwrap();
    assert_eq!(checked.standing(), Standing::Allowed);
    assert_eq!(checked.display(), "src/main.rs");
    assert_eq!(checked.dir().path(), fx.root.path().join("src"));
    assert!(checked.target_exists());
    assert_eq!(checked.created_dirs(), 0);
    assert_eq!(checked.entry().map(AllowedEntry::dir), Some(&fx.root));
    assert!(checked.suggestion().is_none());
    assert_eq!(checked.need(), Access::Read);
    // An absolute path inside the entry gives the same answer.
    let absolute = sandbox
        .check(&fx.abs(&fx.root, "src/main.rs"), Access::Read)
        .unwrap();
    assert_eq!(absolute.standing(), Standing::Allowed);
    assert_eq!(absolute.display(), "src/main.rs");
}

#[test]
fn the_entry_itself_is_a_path_with_zero_components() {
    let fx = Fx::new();
    let sandbox = fx.sandbox(Access::Read);
    for path in [".", "./", &fx.abs(&fx.root, "")] {
        let checked = sandbox.check(path, Access::Read).unwrap();
        assert_eq!(checked.standing(), Standing::Allowed, "{path}");
        assert_eq!(checked.display(), ".");
        assert_eq!(checked.dir(), &fx.root);
        assert!(checked.target_exists());
    }
}

#[test]
fn a_missing_target_below_an_entry_counts_the_levels_it_would_create() {
    let fx = Fx::new();
    let sandbox = fx.sandbox(Access::ReadWrite);
    let checked = sandbox.check("a/b/c.txt", Access::ReadWrite).unwrap();
    assert_eq!(checked.standing(), Standing::Allowed);
    assert_eq!(checked.created_dirs(), 2);
    assert!(!checked.target_exists());
    assert_eq!(checked.dir(), &fx.root);
    assert!(
        !checked.always_eligible(),
        "created_dirs > 0 is never eligible"
    );
    let flat = sandbox.check("c.txt", Access::ReadWrite).unwrap();
    assert_eq!((flat.created_dirs(), flat.target_exists()), (0, false));
    fs::create_dir(fx.root.path().join("a")).unwrap();
    let one = sandbox.check("a/b/c.txt", Access::ReadWrite).unwrap();
    assert_eq!(one.created_dirs(), 1);
    assert_eq!(one.dir().path(), fx.root.path().join("a"));
}

#[test]
fn h26_a_write_under_a_read_entry_needs_write() {
    let fx = Fx::new();
    let sandbox = fx.sandbox(Access::Read);
    let checked = sandbox.check("x", Access::ReadWrite).unwrap();
    assert_eq!(checked.standing(), Standing::NeedsWrite);
    assert!(checked.entry().is_some());
    assert_eq!(
        sandbox.check("x", Access::Read).unwrap().standing(),
        Standing::Allowed
    );
}

#[test]
fn h27_the_longest_entry_wins_for_nested_entries() {
    let fx = Fx::new();
    fs::create_dir(fx.root.path().join("w")).unwrap();
    let nested = CanonicalDir::new(fx.root.path().join("w")).unwrap();
    // Added shortest first: the order of the entries is still longest first.
    let sandbox = fx
        .builder(Access::Read)
        .entry(AllowedEntry::new(nested.clone(), Access::ReadWrite))
        .no_protected_dirs()
        .build()
        .unwrap();
    assert_eq!(sandbox.entries()[0].dir(), &nested);
    assert_eq!(sandbox.entries()[1].dir(), &fx.root);
    assert_eq!(
        sandbox.check("w/x", Access::ReadWrite).unwrap().standing(),
        Standing::Allowed
    );
    assert_eq!(
        sandbox.check("x", Access::ReadWrite).unwrap().standing(),
        Standing::NeedsWrite
    );
    assert_eq!(
        sandbox
            .check("w/x", Access::Read)
            .unwrap()
            .entry()
            .unwrap()
            .dir(),
        &nested
    );
}

#[test]
fn a_tilde_inside_a_name_is_fine_and_a_leading_one_is_refused() {
    let fx = Fx::new();
    let sandbox = fx.sandbox(Access::ReadWrite);
    assert_eq!(
        sandbox.check("a/~", Access::Read).unwrap().standing(),
        Standing::Allowed
    );
    assert_eq!(
        kind(sandbox.check("~/x", Access::Read)),
        SandboxErrorKind::Tilde
    );
    assert_eq!(
        kind(sandbox.check("../x", Access::Read)),
        SandboxErrorKind::ParentComponent
    );
    assert_eq!(
        kind(sandbox.check("", Access::Read)),
        SandboxErrorKind::Empty
    );
}

#[test]
fn a_write_to_an_auto_run_file_is_denied_and_a_read_is_not() {
    let fx = Fx::new();
    let sandbox = fx.sandbox(Access::ReadWrite);
    assert_eq!(
        kind(sandbox.check(".git/config", Access::ReadWrite)),
        SandboxErrorKind::Denied(DenyKind::AutoRun)
    );
    assert_eq!(
        sandbox
            .check(".git/config", Access::Read)
            .unwrap()
            .standing(),
        Standing::Allowed
    );
    assert_eq!(
        kind(sandbox.check(".env", Access::Read)),
        SandboxErrorKind::Denied(DenyKind::Secret)
    );
    assert_eq!(
        kind(sandbox.check(&fx.abs(&fx.outside, ".ssh/id_rsa"), Access::Read)),
        SandboxErrorKind::Denied(DenyKind::Secret)
    );
}

#[test]
fn a_denied_error_echoes_the_input_and_nothing_else() {
    let fx = Fx::new();
    let sandbox = fx.sandbox(Access::ReadWrite);
    let error = sandbox.check("sub/.env", Access::Read).unwrap_err();
    assert_eq!(error.input.as_ref().map(|s| s.as_str()), Some("sub/.env"));
    assert!(error.source.is_none() && error.io.is_none());
}

#[cfg(unix)]
mod links {
    use std::os::unix::fs::symlink;

    use super::*;

    #[test]
    fn h45_h46_a_link_below_an_entry_is_refused_in_the_middle_and_at_the_end() {
        let fx = Fx::new();
        symlink(fx.outside.path(), fx.root.path().join("link")).unwrap();
        fs::create_dir(fx.root.path().join("dir")).unwrap();
        symlink(
            fx.outside.path().join("SECRET"),
            fx.root.path().join("dir/leaf"),
        )
        .unwrap();
        symlink("/nonexistent-target", fx.root.path().join("dangling")).unwrap();
        let sandbox = fx.sandbox(Access::ReadWrite);
        for path in [
            "link/SECRET",
            "dir/leaf",
            "link",
            "dangling",
            "link/missing/x",
        ] {
            assert_eq!(
                kind(sandbox.check(path, Access::Read)),
                SandboxErrorKind::Symlink,
                "{path}"
            );
        }
        for path in ["link/SECRET", "dir/leaf"] {
            assert_eq!(
                kind(sandbox.check(path, Access::ReadWrite)),
                SandboxErrorKind::Symlink,
                "{path}"
            );
        }
    }

    #[test]
    fn a_file_in_the_middle_of_a_path_below_an_entry_is_not_a_directory() {
        let fx = Fx::new();
        fs::write(fx.root.path().join("file"), b"x").unwrap();
        let sandbox = fx.sandbox(Access::ReadWrite);
        assert_eq!(
            kind(sandbox.check("file/x", Access::Read)),
            SandboxErrorKind::NotADirectory
        );
        assert_eq!(
            kind(sandbox.check("file/x/y", Access::Read)),
            SandboxErrorKind::NotADirectory
        );
        let ok = sandbox.check("file", Access::Read).unwrap();
        assert!(ok.target_exists());
        assert_eq!(ok.dir(), &fx.root);
    }

    #[test]
    fn h28_a_link_in_an_outside_prefix_gives_outside_on_the_canonical_form() {
        let fx = Fx::new();
        symlink(fx.outside.path(), fx.base.join("alias")).unwrap();
        let sandbox = fx.sandbox(Access::ReadWrite);
        let input = fx.base.join("alias").join("SECRET");
        let checked = sandbox
            .check(input.to_str().unwrap(), Access::Read)
            .unwrap();
        assert_eq!(checked.standing(), Standing::Outside);
        assert!(checked.entry().is_none());
        assert_eq!(checked.dir(), &fx.outside);
        assert_eq!(checked.display(), fx.abs(&fx.outside, "SECRET"));
        assert!(checked.target_exists());
        assert_eq!(checked.created_dirs(), 0);
        assert!(checked.always_eligible());
        assert!(checked.suggestion().is_none());
    }

    #[test]
    fn h72_an_outside_prefix_that_holds_a_file_or_a_missing_dir_is_still_outside() {
        let fx = Fx::new();
        fs::write(fx.outside.path().join("file"), b"x").unwrap();
        let sandbox = fx.sandbox(Access::ReadWrite);
        let through_file = sandbox
            .check(&fx.abs(&fx.outside, "file/x"), Access::Read)
            .unwrap();
        assert_eq!(through_file.standing(), Standing::Outside);
        assert_eq!(
            through_file.dir(),
            &fx.outside,
            "a file is not a covering dir"
        );
        let missing = sandbox
            .check(&fx.abs(&fx.outside, "missing/x"), Access::Read)
            .unwrap();
        assert_eq!(missing.standing(), Standing::Outside);
        assert_eq!(missing.dir(), &fx.outside);
        assert_eq!(missing.created_dirs(), 1);
        assert!(!missing.target_exists());
        assert!(!missing.always_eligible());
        assert!(
            missing.grant_dir().is_none(),
            "OD-5: a deep create is once only"
        );
    }

    #[test]
    fn h72b_an_outside_prefix_that_cannot_be_searched_is_still_outside() {
        use std::os::unix::fs::PermissionsExt;
        if rustix::process::geteuid().is_root() {
            return; // root searches every dir, so there is nothing to absorb
        }
        let fx = Fx::new();
        let locked = fx.outside.path().join("locked");
        fs::create_dir(&locked).unwrap();
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o000)).unwrap();
        let sandbox = fx.sandbox(Access::ReadWrite);
        let result = sandbox.check(&fx.abs(&fx.outside, "locked/x"), Access::Read);
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o755)).unwrap();
        let checked = result.unwrap();
        assert_eq!(checked.standing(), Standing::Outside);
        assert_eq!(checked.dir(), &fx.outside);
    }

    #[test]
    fn h72c_a_link_loop_in_an_outside_prefix_is_still_outside() {
        let fx = Fx::new();
        symlink("loop", fx.outside.path().join("loop")).unwrap();
        let sandbox = fx.sandbox(Access::ReadWrite);
        let checked = sandbox
            .check(&fx.abs(&fx.outside, "loop/x"), Access::Read)
            .unwrap();
        assert_eq!(checked.standing(), Standing::Outside);
        assert_eq!(checked.dir(), &fx.outside);
        assert!(!checked.target_exists());
    }

    #[test]
    fn h78_the_deny_set_runs_again_on_the_canonical_form_of_an_outside_path() {
        let fx = Fx::new();
        fs::create_dir(fx.root.path().join(".ssh")).unwrap();
        symlink(fx.root.path().join(".ssh"), fx.base.join("l")).unwrap();
        let sandbox = fx.sandbox(Access::ReadWrite);
        let input = fx.base.join("l").join("notes.txt");
        let error = sandbox
            .check(input.to_str().unwrap(), Access::Read)
            .unwrap_err();
        assert_eq!(error.kind(), SandboxErrorKind::Denied(DenyKind::Secret));
        assert_eq!(error.input.as_ref().map(|s| s.as_str()), input.to_str());
    }

    #[test]
    fn a_canonical_form_inside_a_system_dir_is_denied() {
        let fx = Fx::new();
        symlink("/dev", fx.base.join("d")).unwrap();
        let sandbox = fx.sandbox(Access::ReadWrite);
        let input = fx.base.join("d").join("null");
        let result = sandbox.check(input.to_str().unwrap(), Access::Read);
        // `/dev` is a system root on Linux and macOS; elsewhere the path is just outside.
        if cfg!(any(
            target_os = "linux",
            target_os = "android",
            target_vendor = "apple"
        )) {
            assert_eq!(kind(result), SandboxErrorKind::Denied(DenyKind::SystemDir));
        } else {
            assert!(result.is_ok());
        }
    }

    #[test]
    fn h79_a_link_into_an_entry_gives_outside_with_a_suggestion() {
        let fx = Fx::new();
        symlink(fx.root.path(), fx.base.join("l")).unwrap();
        fs::create_dir(fx.root.path().join("sub")).unwrap();
        let sandbox = fx.sandbox(Access::ReadWrite);
        let input = fx.base.join("l").join("f");
        let checked = sandbox
            .check(input.to_str().unwrap(), Access::Read)
            .unwrap();
        assert_eq!(checked.standing(), Standing::Outside);
        assert_eq!(checked.suggestion(), Some("f"));
        let deeper = fx.base.join("l").join("sub").join("g");
        let checked = sandbox
            .check(deeper.to_str().unwrap(), Access::Read)
            .unwrap();
        assert_eq!(checked.suggestion(), Some("sub/g"));
        let entry = fx.base.join("l");
        let checked = sandbox
            .check(entry.to_str().unwrap(), Access::Read)
            .unwrap();
        assert_eq!(checked.suggestion(), Some("."));
    }

    // APFS refuses a non-UTF-8 name at create (`EILSEQ`), so there is no such dir to link to there.
    #[cfg(not(target_vendor = "apple"))]
    #[test]
    fn a_non_utf8_canonical_form_of_an_outside_path_is_refused() {
        use std::ffi::OsStr;
        use std::os::unix::ffi::OsStrExt;
        let fx = Fx::new();
        let bad = fx.outside.path().join(OsStr::from_bytes(b"caf\xe9"));
        fs::create_dir(&bad).unwrap();
        symlink(&bad, fx.base.join("l")).unwrap();
        let sandbox = fx.sandbox(Access::ReadWrite);
        let input = fx.base.join("l").join("f");
        let error = sandbox
            .check(input.to_str().unwrap(), Access::Read)
            .unwrap_err();
        assert_eq!(error.kind(), SandboxErrorKind::NonUtf8);
        // TRD 3.5: the input is not shown for `NonUtf8`.
        assert!(error.input.is_none());
    }

    #[test]
    fn an_outside_path_never_returns_a_tool_only_kind() {
        let fx = Fx::new();
        symlink("/nonexistent", fx.outside.path().join("dangling")).unwrap();
        fs::write(fx.outside.path().join("file"), b"x").unwrap();
        let sandbox = fx.sandbox(Access::ReadWrite);
        for path in [
            "dangling",
            "dangling/x",
            "file/x",
            "file/x/y",
            "missing",
            "missing/x/y/z",
            "SECRET/x",
        ] {
            let result = sandbox.check(&fx.abs(&fx.outside, path), Access::ReadWrite);
            assert_eq!(result.unwrap().standing(), Standing::Outside, "{path}");
        }
    }

    #[test]
    fn h38c_a_protected_dir_created_later_under_a_linked_parent_is_denied() {
        let fx = Fx::new();
        fs::create_dir(fx.root.path().join("real")).unwrap();
        // `late` does not exist at build, so the canonical form of `late/app` is only the lexical one,
        // and it is recomputed on every call (D154).
        let late = fx.base.join("late");
        let sandbox = fx
            .builder(Access::ReadWrite)
            .protect(late.join("app"))
            .build()
            .unwrap();
        assert_eq!(
            sandbox
                .check("real/app/f", Access::Read)
                .unwrap()
                .standing(),
            Standing::Allowed
        );
        // Now `late` appears as a link into the entry: the protected dir is `root/real/app`.
        symlink(fx.root.path().join("real"), &late).unwrap();
        assert_eq!(
            kind(sandbox.check("real/app/f", Access::Read)),
            SandboxErrorKind::Denied(DenyKind::Protected)
        );
        assert_eq!(
            kind(sandbox.front("real/app/f", Want::File)),
            SandboxErrorKind::Denied(DenyKind::Protected)
        );
    }

    #[test]
    fn s_l2_home_is_canonicalized_through_a_link() {
        let fx = Fx::new();
        symlink(fx.home.path(), fx.base.join("homelink")).unwrap();
        let sandbox = Sandbox::builder(fx.root.clone())
            .entry(AllowedEntry::new(fx.root.clone(), Access::Read))
            .no_protected_dirs()
            .home(fx.base.join("homelink"))
            .build()
            .unwrap();
        assert_eq!(sandbox.inner.home.as_ref(), Some(&fx.home));
        assert!(!sandbox.always_eligible(&fx.home));
    }
}

#[test]
fn h29_the_entry_match_folds_the_case_on_macos_and_windows_only() {
    let fx = Fx::new();
    let sandbox = fx.sandbox(Access::ReadWrite);
    let upper = plain(fx.root.path()).to_str().unwrap().to_uppercase();
    let checked = sandbox.check(&format!("{upper}/f"), Access::Read).unwrap();
    if cfg!(any(target_vendor = "apple", windows)) {
        assert_eq!(checked.standing(), Standing::Allowed);
    } else {
        assert_eq!(checked.standing(), Standing::Outside);
        assert_eq!(
            sandbox
                .front(&format!("{upper}/f"), Want::File)
                .unwrap_err()
                .kind(),
            SandboxErrorKind::NotAllowed
        );
    }
}

#[test]
fn h30_an_nfd_entry_path_matches_only_where_the_allow_side_folds() {
    let fx = Fx::new();
    let nfc = "caf\u{e9}";
    let nfd = "cafe\u{301}";
    fs::create_dir(fx.root.path().join(nfc)).unwrap();
    let entry = CanonicalDir::new(fx.root.path().join(nfc)).unwrap();
    let sandbox = Sandbox::builder(fx.root.clone())
        .entry(AllowedEntry::new(entry.clone(), Access::ReadWrite))
        .no_protected_dirs()
        .build()
        .unwrap();
    let input = format!("{}/{nfd}/f", plain(fx.root.path()).to_str().unwrap());
    let checked = sandbox.check(&input, Access::Read).unwrap();
    // The name `nfd` is a different file name on a file system that does not normalise, so the walk below
    // the entry sees a missing dir, not a link, and the answer is `Allowed` or `Outside`.
    if cfg!(any(target_vendor = "apple", windows)) {
        assert_eq!(checked.standing(), Standing::Allowed);
    } else {
        assert_eq!(checked.standing(), Standing::Outside);
    }
}

// ----------------------------------------------------------------------------------------------- the tool side

#[test]
fn h25_an_outside_path_is_not_allowed_without_a_grant_and_opens_with_one() {
    let fx = Fx::new();
    let sandbox = fx.sandbox(Access::ReadWrite);
    let input = fx.abs(&fx.outside, "SECRET");
    probe::clear();
    counter::reset();
    assert_eq!(
        kind(sandbox.front(&input, Want::File)),
        SandboxErrorKind::NotAllowed
    );
    assert!(
        probe::calls().is_empty(),
        "no syscall before NotAllowed: {:?}",
        probe::calls()
    );
    assert_eq!(counter::count(), 0);
    let checked = sandbox.check(&input, Access::Read).unwrap();
    assert_eq!(checked.standing(), Standing::Outside);
    assert_eq!(checked.dir(), &fx.outside);
    let granted = sandbox.with_grant(&checked.grant_once()).unwrap();
    let front = granted.front(&input, Want::File).unwrap();
    assert_eq!(front.base, fx.outside);
    assert_eq!(front.rest.components(), ["SECRET"]);
    assert_eq!(front.grant_new_dirs, None);
}

#[test]
fn h26_a_write_under_a_read_entry_is_read_only_without_a_grant() {
    let fx = Fx::new();
    let sandbox = fx.sandbox(Access::Read);
    probe::clear();
    assert_eq!(
        kind(sandbox.front("x", Want::Write)),
        SandboxErrorKind::ReadOnly
    );
    assert!(probe::calls().is_empty());
    let checked = sandbox.check("x", Access::ReadWrite).unwrap();
    assert_eq!(checked.standing(), Standing::NeedsWrite);
    let granted = sandbox.with_grant(&checked.grant_once()).unwrap();
    let front = granted.front("x", Want::Write).unwrap();
    assert_eq!(front.rest.components(), ["x"]);
    assert_eq!(front.base, fx.root);
    // A read still goes through the entry.
    assert_eq!(sandbox.front("x", Want::File).unwrap().grant_new_dirs, None);
}

#[test]
fn h75_a_target_grant_is_exact() {
    let fx = Fx::new();
    let sandbox = fx.sandbox(Access::ReadWrite);
    let a = fx.abs(&fx.outside, "a/b.txt");
    let granted = sandbox
        .with_grant(&sandbox.check(&a, Access::Read).unwrap().grant_once())
        .unwrap();
    assert!(granted.front(&a, Want::File).is_ok());
    for other in ["a/c.txt", "a/b.txt/x", "b.txt", "a"] {
        assert_eq!(
            kind(granted.front(&fx.abs(&fx.outside, other), Want::File)),
            SandboxErrorKind::NotAllowed,
            "{other}"
        );
    }
    // A read grant does not give a write.
    assert_eq!(
        kind(granted.front(&a, Want::Write)),
        SandboxErrorKind::NotAllowed
    );
}

#[test]
fn h76_a_deep_create_is_once_only_and_bound_to_its_new_levels() {
    let fx = Fx::new();
    let sandbox = Sandbox::builder(fx.root.clone())
        .entry(AllowedEntry::new(fx.root.clone(), Access::Read))
        .home(fx.outside.path())
        .no_protected_dirs()
        .build()
        .unwrap();
    let input = fx.abs(&fx.outside, "new/deep/x.md");
    let checked = sandbox.check(&input, Access::ReadWrite).unwrap();
    assert_eq!(checked.standing(), Standing::Outside);
    assert_eq!(checked.created_dirs(), 2);
    assert_eq!(checked.dir(), &fx.outside);
    assert!(!checked.always_eligible());
    assert!(checked.grant_dir().is_none());
    let granted = sandbox.with_grant(&checked.grant_once()).unwrap();
    let front = granted.front(&input, Want::Write).unwrap();
    assert_eq!(front.grant_new_dirs, Some(2));
    assert_eq!(front.rest.components(), ["new", "deep", "x.md"]);
    assert_eq!(front.base, fx.outside);
    assert_eq!(
        kind(granted.front(&fx.abs(&fx.outside, "new/deep/y.md"), Want::Write)),
        SandboxErrorKind::NotAllowed
    );
}

#[test]
fn a_dir_grant_works_like_an_entry_on_its_dir() {
    let fx = Fx::new();
    let sandbox = fx.sandbox(Access::Read);
    let input = fx.abs(&fx.outside, "sub/f.txt");
    // The dir to offer is the one that exists, so the offer is made for a file directly in it.
    let checked = sandbox
        .check(&fx.abs(&fx.outside, "f.txt"), Access::ReadWrite)
        .unwrap();
    assert!(checked.always_eligible());
    let grant = checked.grant_dir().unwrap();
    assert_eq!(grant.scope(), GrantScope::Dir);
    let granted = sandbox.with_grant(&grant).unwrap();
    let front = granted.front(&input, Want::Write).unwrap();
    assert_eq!(
        (front.base.clone(), front.grant_new_dirs),
        (fx.outside.clone(), None)
    );
    assert_eq!(front.rest.components(), ["sub", "f.txt"]);
    // Another file under the same dir is covered, the sibling dir is not.
    assert!(
        granted
            .front(&fx.abs(&fx.outside, "other/g"), Want::Write)
            .is_ok()
    );
    assert_eq!(
        kind(granted.front(&fx.abs(&fx.home, "x"), Want::Write)),
        SandboxErrorKind::NotAllowed
    );
}

#[test]
fn a_grant_belongs_to_the_sandbox_that_minted_it() {
    let fx = Fx::new();
    let one = fx.sandbox(Access::ReadWrite);
    let other = fx.sandbox(Access::ReadWrite);
    let input = fx.abs(&fx.outside, "SECRET");
    let grant = one.check(&input, Access::Read).unwrap().grant_once();
    assert!(
        one.with_grant(&grant)
            .unwrap()
            .front(&input, Want::File)
            .is_ok()
    );
    // A clone and a derived sandbox keep the id; a separate build does not.
    assert!(
        one.clone()
            .with_grant(&grant)
            .unwrap()
            .front(&input, Want::File)
            .is_ok()
    );
    let derived = one
        .with_grant(&grant)
        .unwrap()
        .with_entry(AllowedEntry::new(fx.home.clone(), Access::Read))
        .unwrap();
    assert!(derived.front(&input, Want::File).is_ok());
    // Another sandbox's grant is an error that names the grant's dir (UX-H4), and it never opens anything.
    let error = other.with_grant(&grant).unwrap_err();
    assert_eq!(error.kind(), SandboxBuildErrorKind::ForeignGrant);
    assert!(error.path().is_none());
    let dir_text = plain(grant.dir().path()).to_str().unwrap().to_owned();
    assert!(!error.to_string().contains(&dir_text), "{error}");
    assert_eq!(
        kind(other.front(&input, Want::File)),
        SandboxErrorKind::NotAllowed
    );
}

/// UX-H4, B-M1: an equal grant is held once, the number of grants is capped, `without_grants` clears them, and
/// `without_entry` drops the grants at or under the folder it removes.
#[test]
fn the_grant_lifecycle_dedups_caps_and_revokes() {
    let fx = Fx::new();
    let sandbox = fx.sandbox(Access::ReadWrite);
    let input = fx.abs(&fx.outside, "SECRET");
    let grant = sandbox.check(&input, Access::Read).unwrap().grant_once();
    let one = sandbox.with_grant(&grant).unwrap();
    let again = one.with_grant(&grant).unwrap();
    assert_eq!(again.inner.grants.len(), 1, "an equal grant is a no-op");
    assert!(Arc::ptr_eq(&one.inner, &again.inner));
    // `without_grants` clears them all and keeps the entries.
    let cleared = again.without_grants();
    assert_eq!(cleared.inner.grants.len(), 0);
    assert_eq!(cleared.entries().len(), sandbox.entries().len());
    assert_eq!(
        kind(cleared.front(&input, Want::File)),
        SandboxErrorKind::NotAllowed
    );
    // The grant that was dropped can be added again.
    assert_eq!(cleared.with_grant(&grant).unwrap().inner.grants.len(), 1);
    // The cap: `MAX_GRANTS` distinct grants, and the next one is refused. No public call makes this many distinct
    // grants cheaply, so the test changes the private `lexical` field to tell them apart.
    let mut capped = sandbox.clone();
    let mut first = grant.clone();
    for n in 0..MAX_GRANTS {
        let mut distinct = grant.clone();
        distinct.lexical = vec![format!("g{n}")];
        if n == 0 {
            first = distinct.clone();
        }
        capped = capped.with_grant(&distinct).unwrap();
    }
    assert_eq!(capped.inner.grants.len(), MAX_GRANTS);
    let mut one_more = grant.clone();
    one_more.lexical = vec!["one-more".to_owned()];
    let error = capped.with_grant(&one_more).unwrap_err();
    assert_eq!(error.kind(), SandboxBuildErrorKind::TooManyGrants);
    assert!(error.to_string().contains("without_grants"), "{error}");
    // An equal grant at the cap is still a no-op, not an error.
    assert_eq!(
        capped.with_grant(&first).unwrap().inner.grants.len(),
        MAX_GRANTS
    );
}

/// UX-H4: removing an entry revokes the grants for that folder and below, and keeps the others.
#[test]
fn without_entry_revokes_the_grants_under_the_folder() {
    let fx = Fx::new();
    let sandbox = fx.sandbox(Access::ReadWrite);
    let outside_grant = sandbox
        .check(&fx.abs(&fx.outside, "f.txt"), Access::Read)
        .unwrap()
        .grant_dir()
        .unwrap();
    assert_eq!(outside_grant.scope(), GrantScope::Dir);
    let with = sandbox.with_grant(&outside_grant).unwrap();
    let both = with
        .with_entry(AllowedEntry::new(fx.outside.clone(), Access::Read))
        .unwrap();
    assert_eq!(both.inner.grants.len(), 1);
    // A grant for the root dir is not touched by removing another entry.
    let root_grant = sandbox
        .check(&fx.abs(&fx.root, "g.txt"), Access::Read)
        .unwrap()
        .grant_once();
    let held = both.with_grant(&root_grant).unwrap();
    assert_eq!(held.inner.grants.len(), 2);
    let removed = held.without_entry(&fx.outside);
    assert_eq!(removed.inner.grants.len(), 1);
    assert_eq!(removed.inner.grants[0].dir(), &fx.root);
    assert!(removed.entries().iter().all(|e| e.dir() != &fx.outside));
    // Removing an entry that is not there changes nothing.
    assert_eq!(removed.without_entry(&fx.home).inner.grants.len(), 1);
}

#[test]
fn an_entry_that_covers_is_used_before_any_grant() {
    let fx = Fx::new();
    let sandbox = fx.sandbox(Access::ReadWrite);
    let grant = sandbox
        .check(&fx.abs(&fx.outside, "SECRET"), Access::Read)
        .unwrap()
        .grant_once();
    let front = sandbox
        .with_grant(&grant)
        .unwrap()
        .front("f", Want::Write)
        .unwrap();
    assert_eq!(front.base, fx.root);
    assert_eq!(front.grant_new_dirs, None);
}

#[test]
fn the_front_half_denies_before_it_refuses_for_standing() {
    let fx = Fx::new();
    let sandbox = fx.sandbox(Access::Read);
    probe::clear();
    // Outside and denied: `Denied`, not `NotAllowed`. Inside a read entry and a denied write: `Denied`.
    assert_eq!(
        kind(sandbox.front(&fx.abs(&fx.outside, ".ssh/id_rsa"), Want::File)),
        SandboxErrorKind::Denied(DenyKind::Secret)
    );
    assert_eq!(
        kind(sandbox.front(".git/config", Want::Write)),
        SandboxErrorKind::Denied(DenyKind::AutoRun)
    );
    assert_eq!(
        kind(sandbox.front(".env", Want::File)),
        SandboxErrorKind::Denied(DenyKind::Secret)
    );
    assert!(probe::calls().is_empty());
}

#[test]
fn ps_m1_a_grant_is_denied_on_its_canonical_form_too() {
    let fx = Fx::new();
    let sandbox = fx.sandbox(Access::ReadWrite);
    let input = fx.abs(&fx.outside, "x");
    // A grant whose lexical form is harmless but whose canonical target is a secret.
    let honest = sandbox.check(&input, Access::Read).unwrap().grant_once();
    let mut forged = honest.clone();
    forged.canonical_rest = vec![".ssh".to_owned(), "k".to_owned()];
    assert_eq!(
        kind(
            sandbox
                .with_grant(&forged)
                .unwrap()
                .front(&input, Want::File)
        ),
        SandboxErrorKind::Denied(DenyKind::Secret)
    );
    assert!(
        sandbox
            .with_grant(&honest)
            .unwrap()
            .front(&input, Want::File)
            .is_ok()
    );
}

#[test]
fn zero_components_are_not_a_regular_file_but_a_dir_is_fine() {
    let fx = Fx::new();
    let sandbox = fx.sandbox(Access::ReadWrite);
    for path in [".", "./", &fx.abs(&fx.root, "")] {
        assert_eq!(
            kind(sandbox.front(path, Want::File)),
            SandboxErrorKind::NotRegular,
            "{path}"
        );
        assert_eq!(
            kind(sandbox.front(path, Want::Write)),
            SandboxErrorKind::NotRegular,
            "{path}"
        );
        let front = sandbox.front(path, Want::Dir).unwrap();
        assert!(front.rest.components().is_empty());
        assert_eq!(front.base, fx.root);
    }
}

#[test]
fn the_permit_carries_the_protected_dirs_and_the_op() {
    let fx = Fx::new();
    let sandbox = fx
        .builder(Access::ReadWrite)
        .protect(fx.base.join("elsewhere"))
        .build()
        .unwrap();
    let front = sandbox.front("a.txt", Want::Write).unwrap();
    assert!(!front.rest.protected().is_empty());
    assert_eq!(front.rest.op(), Op::Write);
    assert_eq!(
        sandbox.front("a.txt", Want::File).unwrap().rest.op(),
        Op::Open
    );
    assert_eq!(
        sandbox.front("a.txt", Want::Dir).unwrap().rest.op(),
        Op::Open
    );
}

#[test]
fn step_one_and_two_errors_come_before_any_matching() {
    let fx = Fx::new();
    let sandbox = fx.sandbox(Access::ReadWrite);
    probe::clear();
    assert_eq!(kind(sandbox.front("", Want::File)), SandboxErrorKind::Empty);
    assert_eq!(
        kind(sandbox.front("a\0b", Want::File)),
        SandboxErrorKind::ControlCharacter
    );
    assert_eq!(
        kind(sandbox.front("../x", Want::File)),
        SandboxErrorKind::ParentComponent
    );
    assert_eq!(
        kind(sandbox.front("~/x", Want::Write)),
        SandboxErrorKind::Tilde
    );
    assert!(probe::calls().is_empty());
}

// ----------------------------------------------------------------------------------------- H39b, no syscall

/// A sandbox in the three configurations of H39b: no entry; the root `/` as a `Read` entry; and a relative
/// input under the anchor `/`. Each has a protected dir that does not exist, so that the recomputation runs.
#[cfg(unix)]
fn h39b_sandboxes(fx: &Fx) -> Vec<(&'static str, Sandbox)> {
    let missing = fx.base.join("missing-protected").join("app");
    let slash = CanonicalDir::new("/").unwrap();
    let none = Sandbox::builder(fx.root.clone())
        .home(fx.home.path())
        .protect(&missing)
        .build()
        .unwrap();
    let entry_root = Sandbox::builder(fx.root.clone())
        .entry(AllowedEntry::new(slash.clone(), Access::Read))
        .home(fx.home.path())
        .protect(&missing)
        .build()
        .unwrap();
    let anchor_root = Sandbox::builder(slash.clone())
        .entry(AllowedEntry::new(slash, Access::Read))
        .home(fx.home.path())
        .protect(&missing)
        .build()
        .unwrap();
    vec![
        ("no entry", none),
        ("entry /", entry_root),
        ("anchor /", anchor_root),
    ]
}

#[cfg(unix)]
#[test]
fn h39b_a_denied_system_path_is_never_probed_in_any_configuration() {
    let fx = Fx::new();
    let mut inputs: Vec<(&str, &str)> = Vec::new();
    #[cfg(any(target_os = "linux", target_os = "android"))]
    inputs.extend([
        ("/net/x.invalid/y", "net/x.invalid/y"),
        ("/NET/x.invalid/y", "NET/x.invalid/y"),
        ("/afs/x.invalid/y", "afs/x.invalid/y"),
        ("/misc/x.invalid/y", "misc/x.invalid/y"),
        ("/proc/self/environ", "proc/self/environ"),
    ]);
    #[cfg(target_vendor = "apple")]
    inputs.extend([
        ("/net/x.invalid/y", "net/x.invalid/y"),
        ("/NET/x.invalid/y", "NET/x.invalid/y"),
        ("/Network/x.invalid/y", "Network/x.invalid/y"),
        ("/network/X.invalid/y", "network/X.invalid/y"),
    ]);
    if inputs.is_empty() {
        return;
    }
    for (config, sandbox) in h39b_sandboxes(&fx) {
        for (absolute, relative) in &inputs {
            // The relative form joins the anchor, so it is a system path only when the anchor is `/`.
            let candidates: Vec<&str> = if config == "anchor /" {
                vec![absolute, relative]
            } else {
                vec![absolute]
            };
            for input in candidates {
                for call in ["check", "front"] {
                    probe::clear();
                    counter::reset();
                    let error = match call {
                        "check" => sandbox.check(input, Access::Read).map(drop),
                        _ => sandbox.front(input, Want::File).map(drop),
                    }
                    .unwrap_err();
                    assert_eq!(
                        error.kind(),
                        SandboxErrorKind::Denied(DenyKind::SystemDir),
                        "{config} {call} {input}"
                    );
                    let app = fx.base.join("missing-protected").join("app");
                    for (probe_kind, path) in probe::calls() {
                        // Only the recompute of the missing protected dir may probe: its own path, or an
                        // ancestor of it that is still inside the fixture. Never `/`, never the input.
                        assert!(
                            path.starts_with(&fx.base) && app.starts_with(&path),
                            "{config} {call} {input}: probed {probe_kind:?} {path:?}"
                        );
                    }
                    assert_eq!(counter::count(), 0);
                }
            }
        }
    }
}

#[cfg(unix)]
#[test]
fn h39b_positive_control_a_nonexistent_outside_path_is_probed() {
    let fx = Fx::new();
    for (config, sandbox) in h39b_sandboxes(&fx) {
        probe::clear();
        let input = format!("/nonexistent-h39b-{}/y", std::process::id());
        let checked = sandbox.check(&input, Access::Read);
        assert!(checked.is_ok(), "{config}");
        assert!(
            probe::calls().iter().any(|(_, path)| path
                .to_str()
                .is_some_and(|p| p.contains("nonexistent-h39b"))),
            "{config}: the control must record a probe: {:?}",
            probe::calls()
        );
    }
}

// ------------------------------------------------------------------------------------------- always_eligible

#[test]
fn h69b_the_always_eligible_matrix() {
    let fx = Fx::new();
    fs::create_dir_all(fx.root.path().join("proj/.git")).unwrap();
    fs::create_dir_all(fx.root.path().join("Library/LaunchAgents")).unwrap();
    fs::create_dir_all(fx.root.path().join(".ssh")).unwrap();
    fs::create_dir_all(fx.root.path().join("plain/inner")).unwrap();
    fs::create_dir_all(fx.root.path().join("cfg")).unwrap();
    let sandbox = fx
        .builder(Access::ReadWrite)
        .protect(fx.root.path().join("cfg"))
        .build()
        .unwrap();
    let dir = |rel: &str| CanonicalDir::new(fx.root.path().join(rel)).unwrap();
    // Eligible.
    assert!(sandbox.always_eligible(&dir("plain")));
    assert!(sandbox.always_eligible(&dir("plain/inner")));
    assert!(sandbox.always_eligible(&fx.outside));
    // Not eligible: home, an ancestor of home, a root, protected, auto-run and secret dirs.
    assert!(!sandbox.always_eligible(&fx.home));
    assert!(!sandbox.always_eligible(&CanonicalDir::new(&fx.base).unwrap()));
    assert!(
        !sandbox.always_eligible(&CanonicalDir::new(fx.base.ancestors().last().unwrap()).unwrap())
    );
    assert!(!sandbox.always_eligible(&dir("cfg")));
    assert!(!sandbox.always_eligible(&dir("proj/.git")));
    assert!(!sandbox.always_eligible(&dir("Library/LaunchAgents")));
    assert!(!sandbox.always_eligible(&dir(".ssh")));
}

#[cfg(unix)]
#[test]
fn h74_a_dir_with_an_unusual_name_is_never_eligible_and_shown_escaped() {
    let fx = Fx::new();
    let name = "a\u{202e}b";
    fs::create_dir(fx.outside.path().join(name)).unwrap();
    let sandbox = fx.sandbox(Access::ReadWrite);
    let dir = CanonicalDir::new(fx.outside.path().join(name)).unwrap();
    assert!(dir.has_unusual_chars());
    assert!(!sandbox.always_eligible(&dir));
    // The input itself is refused by step 1 (a hidden character), so the dir is reached through a link.
    let input = fx.abs(&fx.outside, &format!("{name}/f"));
    assert_eq!(
        kind(sandbox.check(&input, Access::Read)),
        SandboxErrorKind::ControlCharacter
    );
    std::os::unix::fs::symlink(dir.path(), fx.base.join("plain")).unwrap();
    let via = sandbox
        .check(
            fx.base.join("plain").join("f").to_str().unwrap(),
            Access::Read,
        )
        .unwrap();
    assert_eq!(via.dir(), &dir);
    assert!(!via.always_eligible());
}

#[test]
fn the_pure_eligibility_rules_cover_the_windows_flavour_too() {
    // `C:\` under the Windows flavour: the drive alone is a root.
    assert!(is_root(&["c:"], true));
    assert!(!is_root(&["c:", "x"], true));
    assert!(is_root(&[], false));
    assert!(!is_root(&["x"], false));
    assert!(!eligible_components(&["c:"], None, true));
    assert!(eligible_components(&["c:", "work"], None, true));
    assert!(!eligible_components(&[], None, false));
    assert!(eligible_components(&["tmp", "work"], None, false));
    // Home and every ancestor of it.
    let home = ["home", "u"];
    assert!(!eligible_components(&["home", "u"], Some(&home), false));
    assert!(!eligible_components(&["home"], Some(&home), false));
    assert!(!eligible_components(&["HOME", "U"], Some(&home), false));
    assert!(eligible_components(
        &["home", "u", "work"],
        Some(&home),
        false
    ));
    assert!(eligible_components(&["home", "v"], Some(&home), false));
    // Auto-run and secret dirs, under the Windows startup folder too.
    assert!(!eligible_components(&["home", "u", ".git"], None, false));
    assert!(!eligible_components(
        &[
            "c:",
            "users",
            "u",
            "AppData",
            "Roaming",
            "Microsoft",
            "Windows",
            "Start Menu",
            "Programs",
            "Startup"
        ],
        None,
        true
    ));
}

// -------------------------------------------------------------------------------------- with_entry and build

#[test]
fn with_entry_orders_the_entries_longest_first_and_replaces_by_dir() {
    let fx = Fx::new();
    fs::create_dir_all(fx.root.path().join("a/b")).unwrap();
    let a = CanonicalDir::new(fx.root.path().join("a")).unwrap();
    let b = CanonicalDir::new(fx.root.path().join("a/b")).unwrap();
    let sandbox = fx.sandbox(Access::Read);
    let with_b = sandbox
        .with_entry(AllowedEntry::new(b.clone(), Access::Read))
        .unwrap();
    let with_a = with_b
        .with_entry(AllowedEntry::new(a.clone(), Access::ReadWrite))
        .unwrap();
    let dirs: Vec<&CanonicalDir> = with_a.entries().iter().map(AllowedEntry::dir).collect();
    assert_eq!(dirs, [&b, &a, &fx.root]);
    // The original is untouched.
    assert_eq!(sandbox.entries().len(), 1);
    // The same dir again replaces the access and does not add an entry.
    let again = with_a
        .with_entry(AllowedEntry::new(a.clone(), Access::Read))
        .unwrap();
    assert_eq!(again.entries().len(), 3);
    assert_eq!(again.entries()[1].access(), Access::Read);
    // And it can be removed.
    let without = again.without_entry(&a);
    assert_eq!(without.entries().len(), 2);
    assert!(without.entries().iter().all(|e| e.dir() != &a));
}

#[test]
fn h77_replacing_an_entry_keeps_its_identity_or_fails_with_root_changed() {
    let fx = Fx::new();
    let sandbox = fx.sandbox(Access::ReadWrite);
    // The dir is moved away and made again: the same path, a new identity.
    let moved = fx.base.join("root.old");
    fs::rename(fx.root.path(), &moved).unwrap();
    fs::create_dir(fx.root.path()).unwrap();
    let fresh = CanonicalDir::new(fx.root.path()).unwrap();
    assert_eq!(fresh, fx.root);
    assert!(!fresh.same_identity(&fx.root));
    let error = sandbox
        .with_entry(AllowedEntry::new(fresh, Access::ReadWrite))
        .unwrap_err();
    assert_eq!(error.kind(), SandboxBuildErrorKind::EntryReplaced);
    assert!(error.path().is_some());
    // The same identity is accepted, and only the access changes.
    let same = sandbox
        .with_entry(AllowedEntry::new(fx.root.clone(), Access::Read))
        .unwrap();
    assert_eq!(same.entries().len(), 1);
    assert_eq!(same.entries()[0].access(), Access::Read);
}

#[test]
fn h41_an_entry_in_or_under_a_deny_dir_is_refused() {
    let fx = Fx::new();
    fs::create_dir_all(fx.root.path().join(".ssh/sub")).unwrap();
    fs::create_dir_all(fx.root.path().join("cfg/inner")).unwrap();
    fs::create_dir_all(fx.root.path().join(".git/sub")).unwrap();
    let sandbox = fx
        .builder(Access::ReadWrite)
        .protect(fx.root.path().join("cfg"))
        .build()
        .unwrap();
    for (rel, want) in [
        (".ssh", DenyKind::Secret),
        (".ssh/sub", DenyKind::Secret),
        ("cfg", DenyKind::Protected),
        ("cfg/inner", DenyKind::Protected),
    ] {
        let dir = CanonicalDir::new(fx.root.path().join(rel)).unwrap();
        let error = sandbox
            .with_entry(AllowedEntry::new(dir.clone(), Access::Read))
            .unwrap_err();
        assert_eq!(
            error.kind(),
            SandboxBuildErrorKind::EntryDenied(want),
            "{rel}"
        );
        let native = rel.replace('/', MAIN_SEPARATOR_STR);
        assert!(error.to_string().contains(&native), "{error}");
        assert!(!error.to_string().contains(r"\\?\"), "{error}");
        // `build` refuses the same entry.
        let built = Sandbox::builder(fx.root.clone())
            .entry(AllowedEntry::new(dir, Access::Read))
            .protect(fx.root.path().join("cfg"))
            .build();
        assert_eq!(
            build_kind(built),
            SandboxBuildErrorKind::EntryDenied(want),
            "{rel}"
        );
    }
    // An auto-run dir may be an entry (H35b): writes under it are denied by the rules, not the entry.
    let git = CanonicalDir::new(fx.root.path().join(".git/sub")).unwrap();
    let with_git = sandbox
        .with_entry(AllowedEntry::new(git, Access::ReadWrite))
        .unwrap();
    assert_eq!(
        kind(with_git.check(&fx.abs(&fx.root, ".git/sub/x"), Access::ReadWrite)),
        SandboxErrorKind::Denied(DenyKind::AutoRun)
    );
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        let proc = CanonicalDir::new("/proc").unwrap();
        assert_eq!(
            sandbox
                .with_entry(AllowedEntry::new(proc, Access::Read))
                .unwrap_err()
                .kind(),
            SandboxBuildErrorKind::EntryDenied(DenyKind::SystemDir)
        );
    }
}

#[test]
fn too_many_entries_is_refused_past_the_limit_and_a_replacement_still_works() {
    let fx = Fx::new();
    let mut sandbox = fx.sandbox(Access::Read);
    for index in 0..MAX_ENTRIES - 1 {
        let dir = fx.root.path().join(format!("d{index}"));
        fs::create_dir(&dir).unwrap();
        sandbox = sandbox
            .with_entry(AllowedEntry::new(
                CanonicalDir::new(&dir).unwrap(),
                Access::Read,
            ))
            .unwrap();
    }
    assert_eq!(sandbox.entries().len(), MAX_ENTRIES);
    fs::create_dir(fx.root.path().join("one-more")).unwrap();
    let extra = CanonicalDir::new(fx.root.path().join("one-more")).unwrap();
    let error = sandbox
        .with_entry(AllowedEntry::new(extra, Access::Read))
        .unwrap_err();
    assert_eq!(error.kind(), SandboxBuildErrorKind::TooManyEntries);
    assert!(error.to_string().contains("one-more"), "{error}");
    assert!(
        sandbox
            .with_entry(AllowedEntry::new(fx.root.clone(), Access::ReadWrite))
            .is_ok()
    );
}

/// S-M2: `~/bin` and `~/.local/bin` are on the user's PATH, so a dir at or under them is never "always"; another
/// dir under home is not affected by that rule.
#[test]
fn the_home_bin_dirs_are_never_always_eligible() {
    let fx = Fx::new();
    let sandbox = fx.sandbox(Access::Read);
    for rel in ["bin", "bin/sub", ".local/bin", ".local/bin/x"] {
        fs::create_dir_all(fx.home.path().join(rel)).unwrap();
        let dir = CanonicalDir::new(fx.home.path().join(rel)).unwrap();
        assert!(!sandbox.always_eligible(&dir), "{rel}");
    }
    fs::create_dir_all(fx.home.path().join("work/bin")).unwrap();
    let work = CanonicalDir::new(fx.home.path().join("work")).unwrap();
    let nested = CanonicalDir::new(fx.home.path().join("work/bin")).unwrap();
    assert!(sandbox.always_eligible(&work));
    assert!(
        sandbox.always_eligible(&nested),
        "only `bin` directly under home"
    );
}

/// S-M2: a write in or under `~/bin` is denied as `AutoRun` (it is on the user's PATH), a read is not, and
/// `~/work/bin` is not affected.
#[test]
fn a_write_under_home_bin_is_denied_but_a_read_is_not() {
    let fx = Fx::new();
    fs::create_dir_all(fx.home.path().join("bin/sub")).unwrap();
    fs::create_dir_all(fx.home.path().join("work/bin")).unwrap();
    fs::write(fx.home.path().join("bin/tool"), b"x").unwrap();
    let base = fx.sandbox(Access::ReadWrite);
    let bin = CanonicalDir::new(fx.home.path().join("bin")).unwrap();
    let work = CanonicalDir::new(fx.home.path().join("work")).unwrap();
    let sandbox = base
        .with_entry(AllowedEntry::new(bin, Access::ReadWrite))
        .unwrap()
        .with_entry(AllowedEntry::new(work, Access::ReadWrite))
        .unwrap();
    let home = CanonicalDir::new(fx.home.path()).unwrap();
    for rel in ["bin/tool", "bin/new", "bin/sub/x"] {
        assert_eq!(
            kind(sandbox.check(&fx.abs(&home, rel), Access::ReadWrite)),
            SandboxErrorKind::Denied(DenyKind::AutoRun),
            "{rel}"
        );
    }
    assert!(
        sandbox
            .check(&fx.abs(&home, "bin/tool"), Access::Read)
            .is_ok()
    );
    assert!(
        sandbox
            .check(&fx.abs(&home, "work/bin/x"), Access::ReadWrite)
            .is_ok()
    );
}

/// UX-M2: a dir whose shown form is cut (a long path) is never offered as "always", and `grant_dir` is `None`:
/// a person who reads the prompt could not tell which dir it is. A short dir beside it is still eligible.
#[test]
fn a_long_canonical_dir_is_never_always_eligible() {
    let fx = Fx::new();
    let sandbox = fx.sandbox(Access::Read);
    let long = fx
        .outside
        .path()
        .join("a".repeat(120))
        .join("b".repeat(120))
        .join("c".repeat(120));
    fs::create_dir_all(&long).unwrap();
    let long_dir = CanonicalDir::new(&long).unwrap();
    assert!(
        long_dir.display().contains('\u{2026}'),
        "{}",
        long_dir.display()
    );
    assert!(long_dir.is_elided());
    assert!(!sandbox.always_eligible(&long_dir));
    let target = format!("{}/f.txt", plain(&long).to_str().unwrap());
    let checked = sandbox.check(&target, Access::Read).unwrap();
    assert_eq!(checked.standing(), Standing::Outside);
    assert!(!checked.always_eligible());
    assert!(checked.grant_dir().is_none());
    // The control: a short dir outside is eligible, and a once-grant still works for the long one.
    let short = sandbox
        .check(&fx.abs(&fx.outside, "f.txt"), Access::Read)
        .unwrap();
    assert!(!fx.outside.is_elided());
    assert!(sandbox.always_eligible(&fx.outside));
    assert!(short.always_eligible());
    assert!(short.grant_dir().is_some());
}

/// UX-M2: the shown target of a prompt is cut too: an elided display is never "always".
#[test]
fn a_cut_display_is_never_always_eligible_even_in_a_short_dir() {
    let fx = Fx::new();
    let sandbox = fx.sandbox(Access::Read);
    let name = format!("{}.txt", "n".repeat(240));
    let dir = plain(fx.outside.path()).to_str().unwrap().to_owned();
    let target = format!("{dir}{MAIN_SEPARATOR_STR}{name}");
    let checked = sandbox.check(&target, Access::Read).unwrap();
    assert_eq!(checked.created_dirs(), 0);
    assert!(!fx.outside.is_elided(), "the dir itself is short");
    assert!(sandbox.always_eligible(&fx.outside));
    assert!(
        checked.display().contains('\u{2026}'),
        "{}",
        checked.display()
    );
    assert!(!checked.always_eligible());
    assert!(checked.grant_dir().is_none());
}

/// UX-H1: a build error names the app path, and a model-facing error from a built sandbox never holds an entry,
/// home or protect path, in `Display` or in `Debug`.
#[test]
fn a_build_error_names_the_path_and_a_model_error_never_does() {
    let fx = Fx::new();
    let protect = fx.base.join("app-config-marker");
    let error = Sandbox::builder(fx.root.clone())
        .protect(format!(
            "rel/{}",
            protect.file_name().unwrap().to_str().unwrap()
        ))
        .build()
        .unwrap_err();
    assert!(error.to_string().contains("app-config-marker"), "{error}");

    let sandbox = fx
        .builder(Access::ReadWrite)
        .protect(&protect)
        .build()
        .unwrap();
    let marks = [
        plain(fx.root.path()).to_str().unwrap().to_owned(),
        plain(fx.home.path()).to_str().unwrap().to_owned(),
        plain(&protect).to_str().unwrap().to_owned(),
        "app-config-marker".to_owned(),
    ];
    let outside = fx.abs(&fx.outside, "f");
    let guarded = plain(&protect.join("x")).to_str().unwrap().to_owned();
    let inside_root = fx.abs(&fx.root, "missing");
    let errors = [
        (
            guarded.clone(),
            sandbox.check(&guarded, Access::Read).unwrap_err(),
        ),
        (
            ".env".to_owned(),
            sandbox.check(".env", Access::Read).unwrap_err(),
        ),
        (
            "missing".to_owned(),
            sandbox.open_file("missing").unwrap_err(),
        ),
        (outside.clone(), sandbox.open_file(&outside).unwrap_err()),
        (
            inside_root.clone(),
            sandbox.open_file(&inside_root).unwrap_err(),
        ),
        (
            "missing".to_owned(),
            sandbox.open_dir("missing").unwrap_err(),
        ),
    ];
    for (input, error) in errors {
        // Take the model's own input out of the text, raw and escaped, and then look for the paths of the app: the
        // entry, home and protect paths are not echoed by anything else, in `Display` or in `Debug`.
        // `Debug` escapes the echoed text once more (a backslash doubles again on Windows), so that form goes too.
        let escaped = super::super::display::escape_capped(&input);
        let debug_of = |text: &str| {
            let quoted = format!("{text:?}");
            quoted[1..quoted.len() - 1].to_owned()
        };
        for text in [error.to_string(), format!("{error:?}")] {
            let rest = text
                .replace(&debug_of(&escaped), "")
                .replace(&debug_of(&input), "")
                .replace(&input, "")
                .replace(&escaped, "");
            for mark in &marks {
                assert!(!rest.contains(mark.as_str()), "{mark} in {text}");
            }
        }
    }
}

#[test]
fn h41b_build_needs_protect_or_no_protected_dirs() {
    let fx = Fx::new();
    let unset = Sandbox::builder(fx.root.clone())
        .entry(AllowedEntry::new(fx.root.clone(), Access::Read))
        .build();
    assert_eq!(build_kind(unset), SandboxBuildErrorKind::ProtectionUnset);
    assert!(
        Sandbox::builder(fx.root.clone())
            .no_protected_dirs()
            .build()
            .is_ok()
    );
    assert!(
        Sandbox::builder(fx.root.clone())
            .protect(fx.base.join("p"))
            .build()
            .is_ok()
    );
    // Both together are fine too.
    assert!(
        Sandbox::builder(fx.root.clone())
            .protect(fx.base.join("p"))
            .no_protected_dirs()
            .build()
            .is_ok()
    );
}

#[test]
fn protect_takes_an_absolute_path_with_no_parent_component() {
    let fx = Fx::new();
    let build = |path: PathBuf| Sandbox::builder(fx.root.clone()).protect(path).build();
    let relative = build(PathBuf::from("relative/dir")).unwrap_err();
    assert_eq!(relative.kind(), SandboxBuildErrorKind::NotAbsolute);
    assert!(relative.to_string().contains("relative/dir"), "{relative}");
    let parent = build(fx.base.join("a").join("..").join("b")).unwrap_err();
    assert_eq!(parent.kind(), SandboxBuildErrorKind::ParentComponent);
    assert!(parent.to_string().contains(".."), "{parent}");
    assert!(build(fx.base.join("a").join(".").join("b")).is_ok());
    assert!(build(fx.base.join("not").join("there").join("yet")).is_ok());
}

#[cfg(unix)]
#[test]
fn protect_refuses_a_path_that_is_not_utf8() {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;
    let fx = Fx::new();
    let bad = fx.base.join(OsStr::from_bytes(b"caf\xe9"));
    let error = Sandbox::builder(fx.root.clone())
        .protect(bad)
        .build()
        .unwrap_err();
    assert_eq!(error.kind(), SandboxBuildErrorKind::NonUtf8);
}

#[test]
fn h38_a_protected_dir_is_denied_for_reads_and_writes_in_any_case() {
    let fx = Fx::new();
    let sandbox = fx
        .builder(Access::ReadWrite)
        .protect(fx.root.path().join("cfg"))
        .build()
        .unwrap();
    for (path, need) in [
        ("cfg/allowed-dirs.json", Access::Read),
        ("cfg/x", Access::ReadWrite),
        ("CFG/x", Access::ReadWrite),
        ("cfg", Access::Read),
    ] {
        assert_eq!(
            kind(sandbox.check(path, need)),
            SandboxErrorKind::Denied(DenyKind::Protected),
            "{path}"
        );
        let want = if need == Access::Read {
            Want::File
        } else {
            Want::Write
        };
        assert_eq!(
            kind(sandbox.front(path, want)),
            SandboxErrorKind::Denied(DenyKind::Protected),
            "{path}"
        );
    }
    // A name that only starts like it is fine.
    assert!(sandbox.check("cfgx/f", Access::Read).is_ok());
    assert!(sandbox.check("other/cfg", Access::Read).is_ok());
}

#[test]
fn for_dir_builds_one_entry_with_no_protected_dirs() {
    let fx = Fx::new();
    let sandbox = Sandbox::for_dir(fx.root.path(), Access::ReadWrite).unwrap();
    assert_eq!(sandbox.anchor(), &fx.root);
    assert_eq!(sandbox.entries().len(), 1);
    assert_eq!(sandbox.entries()[0].access(), Access::ReadWrite);
    assert_eq!(
        sandbox.check("f", Access::ReadWrite).unwrap().standing(),
        Standing::Allowed
    );
    assert_eq!(
        build_kind(Sandbox::for_dir(fx.base.join("missing"), Access::Read)),
        SandboxBuildErrorKind::Io
    );
    let file = fx.base.join("file");
    fs::write(&file, b"x").unwrap();
    assert_eq!(
        build_kind(Sandbox::for_dir(&file, Access::Read)),
        SandboxBuildErrorKind::NotADirectory
    );
}

#[test]
fn an_explicit_home_that_does_not_exist_fails_the_build() {
    let fx = Fx::new();
    let error = Sandbox::builder(fx.root.clone())
        .no_protected_dirs()
        .home(fx.base.join("no-home"))
        .build()
        .unwrap_err();
    assert_eq!(error.kind(), SandboxBuildErrorKind::Io);
    assert!(error.to_string().contains("no-home"), "{error}");
}

#[test]
fn the_outside_refusal_converts_to_the_documented_kinds_and_never_to_io() {
    let denied = OutsideRefusal::Denied(DenyKind::Secret).into_error("x/y");
    assert_eq!(denied.kind(), SandboxErrorKind::Denied(DenyKind::Secret));
    assert_eq!(denied.input.as_ref().map(|s| s.as_str()), Some("x/y"));
    let non_utf8 = OutsideRefusal::NonUtf8.into_error("x/y");
    assert_eq!(non_utf8.kind(), SandboxErrorKind::NonUtf8);
    assert!(non_utf8.input.is_none());
    // PS-H3: when nothing can cover the path, the model gets the same `NotAllowed` as for any other outside
    // path, not an `Io` that would say something about the host.
    let no_cover = OutsideRefusal::NoCover.into_error("x/y");
    assert_eq!(no_cover.kind(), SandboxErrorKind::NotAllowed);
    assert_eq!(no_cover.input.as_ref().map(|s| s.as_str()), Some("x/y"));
    assert!(no_cover.io.is_none() && no_cover.source.is_none());
}

#[test]
fn trailing_dots_and_spaces_do_not_slip_past_the_deny_fold() {
    let fx = Fx::new();
    let sandbox = fx.sandbox(Access::ReadWrite);
    // On Windows the syntax rule refuses a trailing dot or space first (the deny fold is the second line there);
    // everywhere else the deny fold is what catches it.
    let want = |deny: DenyKind| {
        if cfg!(windows) {
            SandboxErrorKind::TrailingDotOrSpace
        } else {
            SandboxErrorKind::Denied(deny)
        }
    };
    for path in [
        ".env.",
        ".env ",
        ".env. .",
        ".ENV...",
        "sub/.ssh./config",
        ".ssh /id_x",
        "key.pem.",
        "id_rsa ",
    ] {
        assert_eq!(
            kind(sandbox.check(path, Access::Read)),
            want(DenyKind::Secret),
            "{path:?}"
        );
    }
    for path in [".git /hooks/x", ".git./hooks/x", "Makefile.", "Makefile "] {
        assert_eq!(
            kind(sandbox.check(path, Access::ReadWrite)),
            want(DenyKind::AutoRun),
            "{path:?}"
        );
        if cfg!(windows) {
            // The syntax rule refuses the name for a read too.
            assert_eq!(
                kind(sandbox.check(path, Access::Read)),
                SandboxErrorKind::TrailingDotOrSpace,
                "{path:?}"
            );
        } else {
            assert!(sandbox.check(path, Access::Read).is_ok(), "{path:?}");
        }
    }
    // A protected dir too, in the lexical form and when named with a trailing dot.
    let guarded = fx
        .builder(Access::ReadWrite)
        .protect(fx.root.path().join("cfg"))
        .build()
        .unwrap();
    let want_protected = if cfg!(windows) {
        SandboxErrorKind::TrailingDotOrSpace
    } else {
        SandboxErrorKind::Denied(DenyKind::Protected)
    };
    assert_eq!(kind(guarded.check("cfg./x", Access::Read)), want_protected);
    assert_eq!(kind(guarded.check("cfg /x", Access::Read)), want_protected);
    // A name that only ends in a dot after a plain stem is not a rule hit (and is a bad name on Windows).
    if cfg!(windows) {
        assert_eq!(
            kind(sandbox.check("notes.", Access::Read)),
            SandboxErrorKind::TrailingDotOrSpace
        );
    } else {
        assert!(sandbox.check("notes.", Access::Read).is_ok());
    }
}

#[test]
fn with_no_known_home_a_shallow_dir_is_never_eligible() {
    let fx = Fx::new();
    let sandbox = fx.sandbox(Access::ReadWrite);
    let no_home = sandbox.derived(|inner| inner.home = None);
    assert!(no_home.inner.home.is_none());
    let base = CanonicalDir::new(&fx.base).unwrap();
    // The rule closes dirs of one or two components, and nothing deeper.
    for (dir, depth) in [
        (&base, base.components().len()),
        (&fx.outside, fx.outside.components().len()),
    ] {
        assert_eq!(no_home.always_eligible(dir), depth > 2, "{:?}", dir.path());
    }
    // With a known home that is not an ancestor, the same shallow dir is eligible.
    let far_home = sandbox.derived(|inner| inner.home = Some(fx.home.clone()));
    assert!(far_home.always_eligible(&fx.outside));
}

#[test]
fn protect_refuses_a_root_and_a_dir_below_it_is_not_a_root() {
    let fx = Fx::new();
    let build = |path: &str| {
        Sandbox::builder(fx.root.clone())
            .protect(path)
            .build()
            .map(drop)
    };
    // The root of the platform: `/`, or the drive root on Windows.
    let root = fx
        .base
        .ancestors()
        .last()
        .unwrap()
        .to_str()
        .unwrap()
        .to_owned();
    let error = build(&root).unwrap_err();
    assert_eq!(error.kind(), SandboxBuildErrorKind::ProtectRoot);
    assert!(error.to_string().contains(&root), "{error}");
    let below = Path::new(&root)
        .join("nonexistent-protect-root-x")
        .join("y");
    assert!(
        build(below.to_str().unwrap()).is_ok(),
        "the root itself resolves"
    );
    // On unix `/C:` is an ordinary dir name, not a drive root.
    if cfg!(unix) {
        assert!(build("/C:").is_ok());
    }
}

#[test]
fn the_protected_set_is_shared_while_every_protected_dir_exists() {
    let fx = Fx::new();
    fs::create_dir(fx.root.path().join("cfg")).unwrap();
    let sandbox = fx
        .builder(Access::ReadWrite)
        .protect(fx.root.path().join("cfg"))
        .build()
        .unwrap();
    let one = sandbox.protected_set();
    let two = sandbox.protected_set();
    assert!(std::sync::Arc::ptr_eq(&one, &two));
    // A permit shares the very same set, so minting copies no strings (seam amendment).
    let front = sandbox.front("a.txt", Want::Write).unwrap();
    assert!(std::ptr::eq(front.rest.protected(), &*one));
    // A clone of the sandbox shares it too.
    assert!(std::sync::Arc::ptr_eq(
        &one,
        &sandbox.clone().protected_set()
    ));
    // A missing protected dir is recomputed, so each call builds a fresh set.
    let late = Sandbox::builder(fx.root.clone())
        .protect(fx.base.join("not-yet").join("app"))
        .build()
        .unwrap();
    assert!(!std::sync::Arc::ptr_eq(
        &late.protected_set(),
        &late.protected_set()
    ));
}

#[test]
fn a_checked_grant_round_trips_to_an_entry_for_always() {
    let fx = Fx::new();
    let sandbox = fx.sandbox(Access::Read);
    let checked = sandbox
        .check(&fx.abs(&fx.outside, "f"), Access::ReadWrite)
        .unwrap();
    let entry = checked.grant_dir().unwrap().to_entry().unwrap();
    assert_eq!(entry.dir(), &fx.outside);
    assert_eq!(entry.access(), Access::ReadWrite);
    let widened = sandbox.with_entry(entry).unwrap();
    assert_eq!(
        widened
            .check(&fx.abs(&fx.outside, "f"), Access::ReadWrite)
            .unwrap()
            .standing(),
        Standing::Allowed
    );
}

#[test]
fn a_child_permit_is_the_name_below_the_dir_after_the_syntax_and_deny_checks() {
    let dir_full: Vec<String> = ["home", "u"].iter().map(|c| (*c).to_owned()).collect();
    let set = Arc::new(Default::default());
    let rest = mint_child(&dir_full, "notes.md", Op::Read, Arc::clone(&set)).unwrap();
    assert_eq!(rest.components(), ["notes.md"]);
    assert_eq!(rest.op(), Op::Read);
    // The deny set sees the whole path: a secret name, and a name under a secret dir.
    let denied = |full: &[String], name: &str, op| {
        mint_child(full, name, op, Arc::clone(&set))
            .unwrap_err()
            .kind()
    };
    assert_eq!(
        denied(&dir_full, ".env", Op::Read),
        SandboxErrorKind::Denied(DenyKind::Secret)
    );
    let ssh: Vec<String> = ["home", "u", ".ssh"]
        .iter()
        .map(|c| (*c).to_owned())
        .collect();
    assert_eq!(
        denied(&ssh, "config", Op::Read),
        SandboxErrorKind::Denied(DenyKind::Secret)
    );
    // A write-only rule applies to the write op only.
    assert!(mint_child(&dir_full, ".git", Op::Read, Arc::clone(&set)).is_ok());
    assert_eq!(
        denied(&dir_full, ".git", Op::Write),
        SandboxErrorKind::Denied(DenyKind::AutoRun)
    );
    // A name that is not one plain component is refused by the syntax rules, and shown.
    for (bad, want) in [
        ("..", SandboxErrorKind::ParentComponent),
        (".", SandboxErrorKind::Alias),
        ("a/b", SandboxErrorKind::Alias),
        ("CREDEN~1.JSO", SandboxErrorKind::ShortName),
    ] {
        let error = mint_child(&dir_full, bad, Op::Read, Arc::clone(&set)).unwrap_err();
        assert_eq!(error.kind(), want, "{bad}");
    }
}

// ------------------------------------------------------------------------------------------- B1 (H81 to H92)

#[test]
fn h81_access_parses_exactly_its_two_names() {
    assert_eq!("read".parse::<Access>(), Ok(Access::Read));
    assert_eq!("read_write".parse::<Access>(), Ok(Access::ReadWrite));
    for bad in ["Read", "READ", "rw", "", " read", "read ", "read-write"] {
        let error = bad.parse::<Access>().unwrap_err();
        assert_eq!(
            error.to_string(),
            "expected \"read\" or \"read_write\"",
            "{bad:?}"
        );
    }
    for access in [Access::Read, Access::ReadWrite] {
        assert_eq!(access.as_str().parse::<Access>(), Ok(access));
    }
}

#[test]
fn h83_a_leading_tilde_is_a_name_only_with_a_dot_slash() {
    let fx = Fx::new();
    fs::write(fx.root.path().join("~$doc.docx"), b"x").unwrap();
    let sandbox = fx.sandbox(Access::Read);
    assert!(sandbox.open_file("./~$doc.docx").is_ok());
    let error = sandbox.open_file("~$doc.docx").unwrap_err();
    assert_eq!(error.kind(), SandboxErrorKind::Tilde);
    assert!(error.to_string().contains("./~name"), "{error}");
}

#[test]
fn h91_the_path_form_of_always_eligible_matches_the_dir_form() {
    let fx = Fx::new();
    fs::create_dir_all(fx.root.path().join("plain")).unwrap();
    fs::create_dir_all(fx.root.path().join("cfg")).unwrap();
    fs::create_dir_all(fx.home.path().join("bin")).unwrap();
    fs::create_dir_all(fx.home.path().join("work")).unwrap();
    let sandbox = fx
        .builder(Access::ReadWrite)
        .protect(fx.root.path().join("cfg"))
        .build()
        .unwrap();
    let existing = [
        fx.root.path().join("plain"),
        fx.outside.path().to_owned(),
        fx.home.path().to_owned(),
        fx.home.path().join("bin"),
        fx.home.path().join("work"),
        fx.root.path().join("cfg"),
        fx.base.clone(),
        PathBuf::from(fx.base.ancestors().last().unwrap()),
    ];
    for path in &existing {
        let dir = CanonicalDir::new(path).unwrap();
        assert_eq!(
            sandbox.path_always_eligible(dir.path()),
            sandbox.always_eligible(&dir),
            "{}",
            path.display()
        );
    }
    assert!(sandbox.path_always_eligible(&fx.root.path().join("plain")));
    assert!(sandbox.path_always_eligible(fx.outside.path()));
    assert!(!sandbox.path_always_eligible(fx.home.path()));
    assert!(!sandbox.path_always_eligible(&fx.home.path().join("bin")));
    assert!(!sandbox.path_always_eligible(&fx.root.path().join("cfg")));
    assert!(!sandbox.path_always_eligible(&fx.base));
    assert!(!sandbox.path_always_eligible(fx.base.ancestors().last().unwrap()));
    // No I/O, so a dir that does not exist is judged by its text.
    assert!(sandbox.path_always_eligible(&fx.outside.path().join("not-there")));
    // A hidden character, an elided display, a relative path and a `.` or `..` component are never eligible.
    assert!(!sandbox.path_always_eligible(&fx.outside.path().join("a\u{202e}b")));
    let mut long = fx.outside.path().to_owned();
    for _ in 0..40 {
        long.push("d".repeat(100));
    }
    assert!(!sandbox.path_always_eligible(&long));
    assert!(!sandbox.path_always_eligible(Path::new("plain")));
    // (built on the plain base: Windows' `push` resolves a `.` or `..` lexically on a verbatim `\\?\` path)
    let outside = fx.base.join("outside");
    assert!(!sandbox.path_always_eligible(&outside.join("..").join("x")));
    assert!(!sandbox.path_always_eligible(&outside.join(".")));
}

/// H91 (more): a path with a trailing slash is judged like the same path without it, a non-UTF-8 path is never
/// eligible, and a link is judged as written (the caller passes the canonical form).
#[test]
fn h91_trailing_slash_non_utf8_and_link_paths() {
    let fx = Fx::new();
    fs::create_dir_all(fx.root.path().join("plain")).unwrap();
    let sandbox = fx.sandbox(Access::ReadWrite);
    let plain = fx.root.path().join("plain");
    let slashed = PathBuf::from(format!("{}/", plain.display()));
    assert_eq!(
        sandbox.path_always_eligible(&slashed),
        sandbox.path_always_eligible(&plain)
    );
    let home = PathBuf::from(format!("{}/", fx.home.path().display()));
    assert!(!sandbox.path_always_eligible(&home));
    #[cfg(unix)]
    {
        let bad = fx.outside.path().join(OsStr::from_bytes(b"caf\xe9"));
        assert!(!sandbox.path_always_eligible(&bad));
        // as written: a link to home is not home, so the text alone says it is eligible
        let link = fx.outside.path().join("to-home");
        std::os::unix::fs::symlink(fx.home.path(), &link).unwrap();
        assert!(sandbox.path_always_eligible(&link));
        let dir = CanonicalDir::new(&link).unwrap();
        assert!(!sandbox.always_eligible(&dir));
    }
}

#[test]
fn h91_the_path_form_makes_no_system_call() {
    let fx = Fx::new();
    let sandbox = fx.sandbox(Access::ReadWrite);
    probe::clear();
    counter::reset();
    for path in [
        fx.outside.path().to_owned(),
        fx.home.path().to_owned(),
        PathBuf::from("relative"),
        fx.outside.path().join("..").join("x"),
    ] {
        let _ = sandbox.path_always_eligible(&path);
    }
    assert!(probe::calls().is_empty());
    assert_eq!(counter::count(), 0);
}

#[test]
fn h92_with_protected_adds_one_dir_and_keeps_the_rest() {
    let fx = Fx::new();
    for rel in ["app/sub", "cfg", "open", ".ssh"] {
        fs::create_dir_all(fx.root.path().join(rel)).unwrap();
    }
    fs::write(fx.root.path().join("app/sub/f"), b"x").unwrap();
    fs::write(fx.root.path().join("open/f"), b"x").unwrap();
    let original = fx
        .builder(Access::ReadWrite)
        .protect(fx.root.path().join("cfg"))
        .build()
        .unwrap();
    let derived = original
        .with_protected(&fx.root.path().join("app"))
        .unwrap();
    let path = |rel: &str| fx.abs(&fx.root, rel);
    // The new dir: read, write and list are refused, for a file and for the dir itself.
    for rel in ["app/sub/f", "app/new", "app/sub", "app"] {
        for access in [Access::Read, Access::ReadWrite] {
            assert!(
                matches!(
                    kind(derived.check(&path(rel), access)),
                    SandboxErrorKind::Denied(_)
                ),
                "{rel}"
            );
        }
    }
    assert!(matches!(
        kind(derived.open_file(&path("app/sub/f"))),
        SandboxErrorKind::Denied(_)
    ));
    assert!(matches!(
        kind(derived.open_dir(&path("app/sub"))),
        SandboxErrorKind::Denied(_)
    ));
    // Earlier protections and the fixed denies stay.
    for rel in ["cfg/x", ".ssh/id"] {
        assert!(
            matches!(
                kind(derived.check(&path(rel), Access::Read)),
                SandboxErrorKind::Denied(_)
            ),
            "{rel}"
        );
    }
    // The same dir again adds nothing.
    let again = derived.with_protected(&fx.root.path().join("app")).unwrap();
    assert_eq!(again.inner.protected.len(), derived.inner.protected.len());
    assert_eq!(
        derived.inner.protected.len(),
        original.inner.protected.len() + 1
    );
    // Other dirs are not affected, and the original is unchanged.
    assert!(derived.open_file(&path("open/f")).is_ok());
    assert!(original.open_file(&path("app/sub/f")).is_ok());
    assert!(original.check(&path("app/new"), Access::ReadWrite).is_ok());
    // The same rule as `protect`.
    assert_eq!(
        build_kind(original.with_protected(Path::new("rel"))),
        SandboxBuildErrorKind::NotAbsolute
    );
    assert_eq!(
        // (the plain base: a verbatim `\\?\` path has its `..` resolved by `push` on Windows)
        build_kind(original.with_protected(&fx.base.join("root").join("a").join(".."))),
        SandboxBuildErrorKind::ParentComponent
    );
    assert_eq!(
        build_kind(original.with_protected(fx.base.ancestors().last().unwrap())),
        SandboxBuildErrorKind::ProtectRoot
    );
}

const MANAGE_WANTS: [Want; 3] = [Want::Remove, Want::MoveFrom, Want::MoveTo];

/// P1a.1: the three new wants need a write, so a read-only entry is `ReadOnly` and an outside path is
/// `NotAllowed`, and an ordinary name below a read-write entry mints a permit.
#[test]
fn p1a1_the_manage_wants_need_a_write_and_mint_below_an_entry() {
    let fx = Fx::new();
    let read = fx.sandbox(Access::Read);
    let write = fx.sandbox(Access::ReadWrite);
    for want in MANAGE_WANTS {
        assert_eq!(kind(read.front("a/f", want)), SandboxErrorKind::ReadOnly);
        assert_eq!(
            kind(write.front(&fx.abs(&fx.outside, "f"), want)),
            SandboxErrorKind::NotAllowed
        );
        let front = write.front("a/f", want).unwrap();
        assert_eq!(front.rest.components(), ["a", "f"]);
        assert_eq!(front.rest.op(), want.op_for_test());
        assert_eq!(front.base, fx.root);
        assert_eq!(front.grant_new_dirs, None);
    }
}

impl Want {
    fn op_for_test(self) -> super::super::error::Op {
        use super::super::error::Op;
        match self {
            Want::Remove => Op::Delete,
            _ => Op::Move,
        }
    }
}

/// dm13 (the deny part): the deny set runs first, with the op of the want, and the error carries the op and the
/// side, so a move reads `from "<input>": ` or `to "<input>": `.
#[test]
fn dm13_the_deny_check_runs_with_the_manage_op_and_the_side() {
    let fx = Fx::new();
    let sandbox = fx.sandbox(Access::ReadWrite);
    for want in MANAGE_WANTS {
        let error = sandbox.front(".git/config", want).unwrap_err();
        assert_eq!(error.kind(), SandboxErrorKind::Denied(DenyKind::AutoRun));
        let text = error.to_string();
        match want {
            Want::MoveFrom => assert!(text.starts_with("from \".git/config\": "), "{text}"),
            Want::MoveTo => assert!(text.starts_with("to \".git/config\": "), "{text}"),
            _ => assert!(text.starts_with(".git/config: "), "{text}"),
        }
        assert_eq!(
            kind(sandbox.front(".env", want)),
            SandboxErrorKind::Denied(DenyKind::Secret)
        );
    }
}

/// dm14 (D408): the entry, an ancestor of it and the filesystem root are `ContainsProtected`, whatever the
/// want, and so is an empty rest below the entry (the entry itself).
#[test]
fn dm14_a_guarded_dir_and_its_ancestors_are_contains_protected() {
    let fx = Fx::new();
    let sandbox = fx.sandbox(Access::ReadWrite);
    for want in MANAGE_WANTS {
        for input in [
            fx.abs(&fx.root, ""),
            fx.base.to_str().unwrap().to_owned(),
            fx.base
                .ancestors()
                .last()
                .unwrap()
                .to_str()
                .unwrap()
                .to_owned(),
            // The home dir is guarded too.
            fx.abs(&fx.home, ""),
        ] {
            assert_eq!(
                kind(sandbox.front(&input, want)),
                SandboxErrorKind::ContainsProtected,
                "{input}"
            );
        }
    }
}

/// dm14 (D441): a `with_guarded` dir and its ancestors are guarded, and a name below it is not.
#[test]
fn dm14_a_with_guarded_dir_is_guarded_and_its_children_are_not() {
    let fx = Fx::new();
    fs::create_dir(fx.base.join("root").join("keep")).unwrap();
    let keep = CanonicalDir::new(fx.base.join("root").join("keep")).unwrap();
    let sandbox = fx.sandbox(Access::ReadWrite).with_guarded([keep]);
    for want in MANAGE_WANTS {
        assert_eq!(
            kind(sandbox.front("keep", want)),
            SandboxErrorKind::ContainsProtected
        );
        assert!(sandbox.front("keep/f", want).is_ok());
        assert!(sandbox.front("other", want).is_ok());
    }
    // A read of the guarded dir is not a delete: the rule belongs to the manage wants only.
    assert!(sandbox.front("keep", Want::Dir).is_ok());
}

/// dm15 (D408): a protected dir is guarded in its lexical form, and so is an ancestor of it. A protected dir
/// that is missing at `build` is guarded too.
#[test]
fn dm15_a_protected_dir_and_its_ancestors_are_contains_protected() {
    let fx = Fx::new();
    fs::create_dir_all(fx.base.join("root").join("p").join("q")).unwrap();
    let sandbox = fx
        .builder(Access::ReadWrite)
        .protect(fx.base.join("root").join("p").join("q"))
        .protect(fx.base.join("root").join("later"))
        .build()
        .unwrap();
    for want in MANAGE_WANTS {
        // The protected dir itself is a deny hit, and the deny check comes first; its ancestor is guarded.
        assert_eq!(
            kind(sandbox.front("p", want)),
            SandboxErrorKind::ContainsProtected
        );
        for input in ["p/q", "later"] {
            assert_eq!(
                kind(sandbox.front(input, want)),
                SandboxErrorKind::Denied(DenyKind::Protected),
                "{input}"
            );
        }
    }
}

/// dm27 (D411): temp names and `..namedfork` are `ReservedName` on every component, with the rule that picks the
/// text, for a delete and for both sides of a move. A read of a temp name stays fine.
#[test]
fn dm27_reserved_names_are_refused_on_every_component() {
    let fx = Fx::new();
    let sandbox = fx.sandbox(Access::ReadWrite);
    let temp = ".x.0123456789abcdef.tmp";
    for want in MANAGE_WANTS {
        for input in [temp.to_owned(), format!("d/{temp}"), format!("{temp}/d")] {
            let error = sandbox.front(&input, want).unwrap_err();
            assert_eq!(error.kind(), SandboxErrorKind::ReservedName, "{input}");
        }
        let error = sandbox.front("d/..namedfork/rsrc", want).unwrap_err();
        assert_eq!(error.kind(), SandboxErrorKind::ReservedName);
        assert!(error.to_string().contains("..namedfork"), "{error}");
        let error = sandbox.front("f/..NamedFork", want).unwrap_err();
        assert_eq!(error.kind(), SandboxErrorKind::ReservedName);
    }
    assert!(sandbox.front(temp, Want::File).is_ok());
}

/// dm04: the front half of a delete or a move makes no probe at all (the file system is not read before the
/// deny check, nor after it).
#[test]
fn dm04_the_manage_front_half_makes_no_probe() {
    let fx = Fx::new();
    let sandbox = fx.sandbox(Access::ReadWrite);
    counter::reset();
    for want in MANAGE_WANTS {
        let _ = sandbox.front(".env", want);
        let _ = sandbox.front("a/b/c", want);
        let _ = sandbox.front("", want);
    }
    assert_eq!(counter::count(), 0);
}

/// dm44 (the plain-file rule stays): a read or a write front half of an empty rest keeps `NotRegular`.
#[test]
fn dm44_the_old_wants_keep_their_empty_rest_rule() {
    let fx = Fx::new();
    let sandbox = fx.sandbox(Access::ReadWrite);
    for want in [Want::File, Want::Write] {
        assert_eq!(
            kind(sandbox.front(&fx.abs(&fx.root, ""), want)),
            SandboxErrorKind::NotRegular
        );
    }
}

/// SP-L4: a `Target` grant's `dir` is the parent, so the grant guards the parent and its ancestors and never
/// the target. An empty outside folder deleted under its own once grant is `Ok`, and its parent cannot be
/// deleted through that grant. It needs `check_remove`, which lands in P1a.2.
#[test]
#[ignore = "needs check_remove (P1a.2)"]
fn sp_l4_a_once_grant_guards_the_parent_and_not_the_target() {
    let fx = Fx::new();
    fs::create_dir(fx.base.join("outside").join("empty")).unwrap();
    let sandbox = fx.sandbox(Access::ReadWrite);
    let input = fx.abs(&fx.outside, "empty");
    let checked = sandbox.check_remove(&input).unwrap();
    let granted = sandbox.with_grant(&checked.grant_once()).unwrap();
    assert!(granted.front(&input, Want::Remove).is_ok());
    assert_eq!(
        kind(granted.front(&fx.abs(&fx.outside, ""), Want::Remove)),
        SandboxErrorKind::ContainsProtected
    );
}

#[cfg(unix)]
mod rows {
    use std::os::unix::fs::symlink;

    use super::*;

    /// H90 (D208): L5 is unchanged. A link outside the entries that leads into `.ssh` is `Denied`; the error
    /// carries the input the model gave and nothing of the canonical path, in its fields or in its text.
    #[test]
    fn h90_a_link_into_ssh_outside_the_entries_is_denied_with_the_input_only() {
        let fx = Fx::new();
        let ssh = fx.outside.path().join(".ssh");
        fs::create_dir(&ssh).unwrap();
        fs::write(ssh.join("id_rsa"), b"k").unwrap();
        symlink(&ssh, fx.base.join("l")).unwrap();
        let sandbox = fx.sandbox(Access::Read);
        let input = fx.base.join("l").join("id_rsa");
        let input = input.to_str().unwrap();
        for result in [
            sandbox.check(input, Access::Read).map(|_| ()),
            sandbox.open_file(input).map(|_| ()),
        ] {
            let error = result.unwrap_err();
            assert_eq!(error.kind(), SandboxErrorKind::Denied(DenyKind::Secret));
            assert_eq!(error.input.as_ref().map(|s| s.as_str()), Some(input));
            let text = error.to_string();
            let canonical = ssh.to_str().unwrap();
            assert!(!text.contains(canonical), "{text}");
            assert!(!format!("{error:?}").contains(canonical), "{error:?}");
            assert!(text.contains("l/id_rsa"), "{text}");
        }
    }
}
