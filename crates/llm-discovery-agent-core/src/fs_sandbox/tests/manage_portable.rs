//! Tests of the portable delete and move (`portable_change.rs`, 0012, P2). They run on every OS, like the other
//! portable rows; the rows that need real Windows are in `tests/fs_sandbox/manage_windows.rs`.

use std::cell::RefCell;
use std::fs;
use std::io;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use super::super::canonical::CanonicalDir;
use super::super::change::Guards;
use super::super::error::{DenyKind, Op, SandboxError, SandboxErrorKind};
use super::super::permit::Rest;
#[cfg(unix)]
use super::super::portable::hooks::BeforeCommit;
use super::super::portable::hooks::{Attributes, AttributesOf, NoHardLinks, ScanHook, ScanPoint};
#[cfg(unix)]
use super::super::unix::ForceNoAncestorRule;
use super::super::{
    Access, AllowedEntry, CommitKind, EntryKind, RemoveOptions, RemoveReport, RenameOptions,
    RenameReport, Sandbox, portable_change,
};

/// `FILE_ATTRIBUTE_REPARSE_POINT`, what a cloud placeholder has.
const PLACEHOLDER: u32 = 0x400;

/// Removes `path` (a `/`-separated name below `dir`) through the portable body.
fn remove(dir: &std::path::Path, path: &str) -> Result<RemoveReport, SandboxError> {
    remove_with(dir, path, &RemoveOptions::new())
}

fn remove_with(
    dir: &std::path::Path,
    path: &str,
    options: &RemoveOptions,
) -> Result<RemoveReport, SandboxError> {
    let base = CanonicalDir::new(dir).unwrap();
    let rest = Rest::for_test(path.split('/').map(str::to_owned).collect(), Op::Delete);
    portable_change::remove(&base, &rest, options, &Guards::default())
}

fn tmp() -> (tempfile::TempDir, std::path::PathBuf) {
    let tmp = tempfile::tempdir().unwrap();
    let dir = fs::canonicalize(tmp.path()).unwrap();
    (tmp, dir)
}

/// Moves `from` to `to` (`/`-separated names below `dir`) through the front half and the portable body.
fn rename(
    dir: &std::path::Path,
    from: &str,
    to: &str,
    options: &RenameOptions,
) -> Result<RenameReport, SandboxError> {
    let sandbox = Sandbox::for_dir(dir, Access::ReadWrite).unwrap();
    let job = sandbox.front_move(from, to)?;
    portable_change::rename(&job, options)
}

#[test]
fn p2_a_file_moves_by_link_and_unlink() {
    let (_guard, dir) = tmp();
    fs::write(dir.join("a.txt"), b"hello").unwrap();
    let report = rename(&dir, "a.txt", "b.txt", &RenameOptions::new()).unwrap();
    assert_eq!(report.kind, EntryKind::File);
    assert_eq!(report.commit, CommitKind::LinkUnlink);
    assert!(!report.both_names_left && report.durable);
    assert_eq!(
        (report.replaced, report.case_only, report.link_count),
        (None, false, None)
    );
    assert_eq!(
        (report.from_display.as_str(), report.to_display.as_str()),
        ("a.txt", "b.txt")
    );
    assert!(!dir.join("a.txt").exists());
    assert_eq!(fs::read(dir.join("b.txt")).unwrap(), b"hello");
}

/// dm46 (W, and on Linux under `portable`): a volume with no hard links takes "must be missing, then rename".
#[test]
fn p2_dm46_a_volume_without_hard_links_takes_the_stat_and_rename_route() {
    let (_guard, dir) = tmp();
    fs::write(dir.join("a.txt"), b"hello").unwrap();
    let _no_links = NoHardLinks::on();
    let report = rename(&dir, "a.txt", "b.txt", &RenameOptions::new()).unwrap();
    assert_eq!(report.commit, CommitKind::StatRename);
    assert!(!dir.join("a.txt").exists());
    assert_eq!(fs::read(dir.join("b.txt")).unwrap(), b"hello");

    // The route still refuses a name that is there.
    fs::write(dir.join("c.txt"), b"c").unwrap();
    let error = rename(&dir, "b.txt", "c.txt", &RenameOptions::new()).unwrap_err();
    assert_eq!(error.kind(), SandboxErrorKind::AlreadyExists);
    assert_eq!(fs::read(dir.join("c.txt")).unwrap(), b"c");
}

/// A `hard_link` error that is not "no hard links here" is an error, not a fallback.
#[test]
fn p2_another_link_error_is_an_error_and_moves_nothing() {
    let (_guard, dir) = tmp();
    fs::write(dir.join("a.txt"), b"hello").unwrap();
    let _failing = NoHardLinks::failing(io::ErrorKind::PermissionDenied);
    let error = rename(&dir, "a.txt", "b.txt", &RenameOptions::new()).unwrap_err();
    assert_eq!(error.kind(), SandboxErrorKind::Io);
    assert_eq!(error.io_kind(), Some(io::ErrorKind::PermissionDenied));
    assert!(dir.join("a.txt").exists() && !dir.join("b.txt").exists());
}

#[test]
fn p2_an_existing_destination_is_refused_without_overwrite() {
    let (_guard, dir) = tmp();
    fs::write(dir.join("a.txt"), b"new").unwrap();
    fs::write(dir.join("b.txt"), b"old").unwrap();
    let error = rename(&dir, "a.txt", "b.txt", &RenameOptions::new()).unwrap_err();
    assert_eq!(error.kind(), SandboxErrorKind::AlreadyExists);
    assert!(error.to_string().starts_with("to \"b.txt\": "), "{error}");
    assert_eq!(fs::read(dir.join("b.txt")).unwrap(), b"old");
    assert!(dir.join("a.txt").exists());
}

/// dm18 (portable cells): `overwrite` onto a file replaces it; onto a folder, a read-only file or a link it does
/// not.
#[test]
fn p2_overwrite_replaces_a_file_and_refuses_the_rest() {
    let (_guard, dir) = tmp();
    fs::write(dir.join("a.txt"), b"new").unwrap();
    fs::write(dir.join("b.txt"), b"old!").unwrap();
    let on = RenameOptions::new().with_overwrite(true);
    let report = rename(&dir, "a.txt", "b.txt", &on).unwrap();
    assert_eq!(
        (report.replaced, report.commit),
        (Some(4), CommitKind::Replace)
    );
    assert_eq!(fs::read(dir.join("b.txt")).unwrap(), b"new");
    assert!(!dir.join("a.txt").exists());

    // onto a folder
    fs::write(dir.join("a.txt"), b"x").unwrap();
    fs::create_dir(dir.join("d")).unwrap();
    let error = rename(&dir, "a.txt", "d", &on).unwrap_err();
    assert_eq!(error.kind(), SandboxErrorKind::NotReplaced);
    assert!(dir.join("a.txt").exists() && dir.join("d").is_dir());
}

#[cfg(unix)]
#[test]
fn p2_overwrite_refuses_a_read_only_file_and_a_link() {
    use std::os::unix::fs::PermissionsExt;
    let (_guard, dir) = tmp();
    let on = RenameOptions::new().with_overwrite(true);
    fs::write(dir.join("a.txt"), b"new").unwrap();
    fs::write(dir.join("ro.txt"), b"old").unwrap();
    fs::set_permissions(dir.join("ro.txt"), fs::Permissions::from_mode(0o444)).unwrap();
    let error = rename(&dir, "a.txt", "ro.txt", &on).unwrap_err();
    assert_eq!(error.kind(), SandboxErrorKind::Io);
    assert_eq!(error.io_kind(), Some(io::ErrorKind::PermissionDenied));
    assert_eq!(fs::read(dir.join("ro.txt")).unwrap(), b"old");
    assert!(dir.join("a.txt").exists());

    std::os::unix::fs::symlink(dir.join("a.txt"), dir.join("ln")).unwrap();
    let error = rename(&dir, "a.txt", "ln", &on).unwrap_err();
    assert_eq!(error.kind(), SandboxErrorKind::NotReplaced);
    assert!(fs::symlink_metadata(dir.join("ln")).is_ok() && dir.join("a.txt").exists());
}

/// A link is moved as a link (never followed), by must-be-missing and rename.
#[cfg(unix)]
#[test]
fn p2_a_link_moves_as_a_link() {
    let (_guard, dir) = tmp();
    fs::write(dir.join("t.txt"), b"x").unwrap();
    std::os::unix::fs::symlink("t.txt", dir.join("ln")).unwrap();
    let report = rename(&dir, "ln", "ln2", &RenameOptions::new()).unwrap();
    assert_eq!(
        (report.kind, report.commit),
        (EntryKind::Symlink, CommitKind::StatRename)
    );
    assert!(fs::symlink_metadata(dir.join("ln")).is_err());
    assert_eq!(
        fs::read_link(dir.join("ln2")).unwrap(),
        std::path::Path::new("t.txt")
    );
}

#[test]
fn p2_a_set_stop_flag_stops_before_the_commit() {
    let (_guard, dir) = tmp();
    fs::write(dir.join("a.txt"), b"x").unwrap();
    let stop = Arc::new(AtomicBool::new(true));
    let options = RenameOptions::new().with_stop(Arc::clone(&stop));
    let error = rename(&dir, "a.txt", "b.txt", &options).unwrap_err();
    assert_eq!(error.kind(), SandboxErrorKind::Stopped);
    assert!(dir.join("a.txt").exists() && !dir.join("b.txt").exists());
}

#[test]
fn p2_create_dirs_makes_the_missing_levels_only_when_asked() {
    let (_guard, dir) = tmp();
    fs::write(dir.join("a.txt"), b"x").unwrap();
    let error = rename(&dir, "a.txt", "new/deep/a.txt", &RenameOptions::new()).unwrap_err();
    assert_eq!(error.kind(), SandboxErrorKind::NotFound);
    assert!(!dir.join("new").exists());
    let on = RenameOptions::new().with_create_dirs(true);
    let report = rename(&dir, "a.txt", "new/deep/a.txt", &on).unwrap();
    assert_eq!(report.created_dirs, 2);
    assert!(dir.join("new/deep/a.txt").exists());
}

/// S-L1: a source swapped for another file after the check is not moved as the file that was approved: the new
/// name is removed again and the result is `Changed`.
#[cfg(unix)]
#[test]
fn p2_a_source_swapped_before_the_link_is_changed() {
    let (_guard, dir) = tmp();
    fs::write(dir.join("a.txt"), b"seen").unwrap();
    let swap_dir = dir.clone();
    let _hook = BeforeCommit::set(move |_| {
        // Another file takes the name: it exists while the first does, so it has its own identity.
        fs::write(swap_dir.join("other.txt"), b"swapped").unwrap();
        fs::rename(swap_dir.join("other.txt"), swap_dir.join("a.txt")).unwrap();
    });
    let error = rename(&dir, "a.txt", "b.txt", &RenameOptions::new()).unwrap_err();
    assert_eq!(error.kind(), SandboxErrorKind::Changed);
    assert!(!dir.join("b.txt").exists(), "the new name is removed again");
    assert_eq!(fs::read(dir.join("a.txt")).unwrap(), b"swapped");
}

/// S-L8: when the old name cannot be removed after the link, both names are left and the move says so.
#[cfg(unix)]
#[test]
fn p2_both_names_are_left_when_the_old_name_cannot_be_removed() {
    use std::os::unix::fs::PermissionsExt;
    if rustix::process::geteuid().is_root() {
        return; // root removes names in a read-only folder
    }
    let (_guard, dir) = tmp();
    fs::create_dir(dir.join("src")).unwrap();
    fs::create_dir(dir.join("dst")).unwrap();
    fs::write(dir.join("src/a.txt"), b"x").unwrap();
    let sandbox = Sandbox::for_dir(&dir, Access::ReadWrite).unwrap();
    let job = sandbox.front_move("src/a.txt", "dst/a.txt").unwrap();
    fs::set_permissions(dir.join("src"), fs::Permissions::from_mode(0o555)).unwrap();
    let result = portable_change::rename(&job, &RenameOptions::new());
    fs::set_permissions(dir.join("src"), fs::Permissions::from_mode(0o755)).unwrap();
    let report = result.unwrap();
    assert_eq!(report.commit, CommitKind::LinkUnlink);
    assert!(report.both_names_left && !report.durable);
    assert!(dir.join("src/a.txt").exists() && dir.join("dst/a.txt").exists());
}

#[test]
fn p2_a_missing_source_is_not_found_on_the_from_side() {
    let (_guard, dir) = tmp();
    let error = rename(&dir, "nope.txt", "b.txt", &RenameOptions::new()).unwrap_err();
    assert_eq!(error.kind(), SandboxErrorKind::NotFound);
    assert!(
        error.to_string().starts_with("from \"nope.txt\": "),
        "{error}"
    );
}

#[test]
fn p2_remove_deletes_a_file_and_reports_it() {
    let (_guard, dir) = tmp();
    fs::write(dir.join("old.txt"), b"hello").unwrap();
    let report = remove(&dir, "old.txt").unwrap();
    assert_eq!(report.kind, EntryKind::File);
    assert_eq!(report.size, 5);
    assert_eq!(report.link_count, None);
    assert_eq!(report.relative_display, "old.txt");
    assert!(!dir.join("old.txt").exists());
}

#[test]
fn p2_remove_deletes_a_file_in_a_subfolder() {
    let (_guard, dir) = tmp();
    fs::create_dir(dir.join("sub")).unwrap();
    fs::write(dir.join("sub/f.txt"), b"x").unwrap();
    let report = remove(&dir, "sub/f.txt").unwrap();
    assert_eq!(report.relative_display, "sub/f.txt");
    assert!(dir.join("sub").is_dir() && !dir.join("sub/f.txt").exists());
}

#[test]
fn p2_a_missing_name_is_not_found() {
    let (_guard, dir) = tmp();
    assert_eq!(
        remove(&dir, "nope").unwrap_err().kind(),
        SandboxErrorKind::NotFound
    );
    assert_eq!(
        remove(&dir, "no/such/file").unwrap_err().kind(),
        SandboxErrorKind::NotFound
    );
}

/// dm02 (portable cell): an empty folder goes, a folder with anything in it is `NotEmpty` and stays.
#[test]
fn p2_an_empty_folder_goes_and_a_full_one_is_not_empty() {
    let (_guard, dir) = tmp();
    fs::create_dir(dir.join("empty")).unwrap();
    let report = remove(&dir, "empty").unwrap();
    assert_eq!((report.kind, report.size), (EntryKind::Dir, 0));
    assert!(!dir.join("empty").exists());

    fs::create_dir(dir.join("full")).unwrap();
    fs::write(dir.join("full/keep.txt"), b"x").unwrap();
    let error = remove(&dir, "full").unwrap_err();
    assert_eq!(error.kind(), SandboxErrorKind::NotEmpty);
    assert!(dir.join("full/keep.txt").exists());
}

/// dm08 (portable cell): a link is removed as a link, and what it points to stays.
#[cfg(unix)]
#[test]
fn p2_a_link_is_removed_and_its_target_stays() {
    let (_guard, dir) = tmp();
    let outside = tempfile::tempdir().unwrap();
    fs::write(outside.path().join("secret.txt"), b"keep").unwrap();
    std::os::unix::fs::symlink(outside.path().join("secret.txt"), dir.join("ln")).unwrap();
    let report = remove(&dir, "ln").unwrap();
    assert_eq!(report.kind, EntryKind::Symlink);
    assert!(fs::symlink_metadata(dir.join("ln")).is_err());
    assert!(outside.path().join("secret.txt").exists());

    std::os::unix::fs::symlink(outside.path(), dir.join("dirln")).unwrap();
    let report = remove(&dir, "dirln").unwrap();
    assert_eq!(report.kind, EntryKind::Symlink);
    assert!(outside.path().join("secret.txt").exists());
}

/// A link in a parent is `Symlink`: nothing is removed through it.
#[cfg(unix)]
#[test]
fn p2_a_link_in_a_parent_is_refused() {
    let (_guard, dir) = tmp();
    let outside = tempfile::tempdir().unwrap();
    fs::write(outside.path().join("f.txt"), b"keep").unwrap();
    std::os::unix::fs::symlink(outside.path(), dir.join("ln")).unwrap();
    let error = remove(&dir, "ln/f.txt").unwrap_err();
    assert_eq!(error.kind(), SandboxErrorKind::Symlink);
    assert!(outside.path().join("f.txt").exists());
}

/// A name that the deny set refuses at its real path is `Denied`, and nothing is removed.
#[test]
fn p2_a_denied_name_is_refused() {
    let (_guard, dir) = tmp();
    fs::write(dir.join(".env"), b"SECRET=1").unwrap();
    let error = remove(&dir, ".env").unwrap_err();
    assert!(matches!(error.kind(), SandboxErrorKind::Denied(_)));
    assert!(dir.join(".env").exists());
}

/// SP-L2, dm43 (portable cell): a file without write permission is `Io(PermissionDenied)`, and it stays (D439).
#[cfg(unix)]
#[test]
fn p2_a_read_only_file_is_permission_denied_and_stays() {
    use std::os::unix::fs::PermissionsExt;
    let (_guard, dir) = tmp();
    let file = dir.join("ro.txt");
    fs::write(&file, b"x").unwrap();
    fs::set_permissions(&file, fs::Permissions::from_mode(0o444)).unwrap();
    let error = remove(&dir, "ro.txt").unwrap_err();
    assert_eq!(error.kind(), SandboxErrorKind::Io);
    assert_eq!(error.io_kind(), Some(io::ErrorKind::PermissionDenied));
    assert!(file.exists());
    // Writable again: the same call removes it.
    fs::set_permissions(&file, fs::Permissions::from_mode(0o644)).unwrap();
    remove(&dir, "ro.txt").unwrap();
    assert!(!file.exists());
}

/// dm31 (placeholder through the override): any other reparse point is `ReparsePoint`, and it stays.
#[test]
fn p2_a_placeholder_is_a_reparse_point_and_stays() {
    let (_guard, dir) = tmp();
    fs::write(dir.join("cloud.txt"), b"x").unwrap();
    {
        let _placeholder = Attributes::set(PLACEHOLDER);
        let error = remove(&dir, "cloud.txt").unwrap_err();
        assert_eq!(error.kind(), SandboxErrorKind::ReparsePoint);
    }
    assert!(dir.join("cloud.txt").exists());
    // The override is gone with its guard.
    remove(&dir, "cloud.txt").unwrap();
}

/// D431: a flag that is set before the commit gives `Stopped`, with nothing removed.
#[test]
fn p2_a_set_stop_flag_stops_before_the_delete() {
    let (_guard, dir) = tmp();
    fs::write(dir.join("f.txt"), b"x").unwrap();
    let stop = Arc::new(AtomicBool::new(true));
    let options = RemoveOptions::new().with_stop(Arc::clone(&stop));
    let error = remove_with(&dir, "f.txt", &options).unwrap_err();
    assert_eq!(error.kind(), SandboxErrorKind::Stopped);
    assert!(dir.join("f.txt").exists());
    stop.store(false, std::sync::atomic::Ordering::SeqCst);
    remove_with(&dir, "f.txt", &options).unwrap();
}

/// dm29 (L under `portable`, B-M6): each Windows verbatim, device and UNC spelling is refused at syntax step 2, in
/// `path`, in `from` and in `to`. The Windows flavour is asked for by name, so the row runs on every OS. The
/// refusal of a `from` or `to` names its side and echoes the input.
#[test]
fn p2_dm29_verbatim_device_and_unc_input_is_refused_in_every_field() {
    use super::super::error::MoveSide;
    use super::super::syntax::{Flavor, parse};

    let cases = [
        (r"\\?\C:\x", SandboxErrorKind::DevicePath),
        (r"\\?\UNC\s\x", SandboxErrorKind::DevicePath),
        (r"\\.\x", SandboxErrorKind::DevicePath),
        (r"\??\C:\x", SandboxErrorKind::DevicePath),
        (r"\\s\x", SandboxErrorKind::UncPath),
        (r"//s/x", SandboxErrorKind::UncPath),
    ];
    for (input, want) in cases {
        let error = parse(input, Flavor::Windows).unwrap_err();
        assert_eq!(error.kind(), want, "{input}");
        // path: the delete.
        assert_eq!(
            error.clone().with_op(Op::Delete).kind(),
            want,
            "path {input}"
        );
        // from and to: the same kind, and the text names the side.
        for (side, name) in [(MoveSide::From, "from"), (MoveSide::To, "to")] {
            let sided = parse(input, Flavor::Windows)
                .unwrap_err()
                .with_op(Op::Move)
                .with_side(side);
            assert_eq!(sided.kind(), want, "{name} {input}");
            assert!(
                sided.to_string().starts_with(&format!("{name} \"")),
                "{sided}"
            );
        }
    }
    // A plain drive path is not one of them.
    assert!(parse(r"C:\x\y", Flavor::Windows).is_ok());
}

/// dm30 (L under `portable`): D408 hits both ways between an entry given in the verbatim form and a protected
/// dir given in the plain form, because both are compared as component lists (the verbatim prefix is not a
/// component). The strip of `\\?\` is Windows-only in `CanonicalDir::components`, so this row builds the two
/// lists as Windows does and runs the pure rule on them.
#[test]
fn p2_dm30_d408_hits_both_ways_between_verbatim_and_plain_forms() {
    use super::super::change::contains_protected;

    fn windows_components(path: &str) -> Vec<String> {
        let shown = path.strip_prefix(r"\\?\").unwrap_or(path);
        shown
            .split(['/', '\\'])
            .filter(|c| !c.is_empty())
            .map(str::to_owned)
            .collect()
    }
    fn refs(parts: &[String]) -> Vec<&str> {
        parts.iter().map(String::as_str).collect()
    }

    let verbatim = windows_components(r"\\?\D:\p");
    let plain = windows_components(r"D:\p");
    assert_eq!(verbatim, plain);
    let deep = windows_components(r"D:\p\cfg");

    // An entry `\\?\D:\p` is an ancestor of the protected `D:\p\cfg`; the plain spelling is the same list.
    let protected_deep = Guards::new([deep.clone()]);
    assert!(contains_protected(&refs(&verbatim), &protected_deep));
    assert!(contains_protected(&refs(&plain), &protected_deep));
    // The reverse: the protected dir is given verbatim, and the plain `D:\p\cfg` is that dir itself.
    let protected_verbatim = Guards::new([windows_components(r"\\?\D:\p\cfg")]);
    assert!(contains_protected(&refs(&deep), &protected_verbatim));
    // A sibling is not hit, and the case of a drive letter and a name does not matter.
    assert!(!contains_protected(
        &refs(&windows_components(r"D:\q")),
        &protected_deep
    ));
    assert!(contains_protected(
        &refs(&windows_components(r"d:\P")),
        &protected_deep
    ));
}

/// A base that was replaced is `RootChanged`.
#[test]
fn p2_a_base_that_changed_is_root_changed() {
    let (_guard, dir) = tmp();
    let base = CanonicalDir::new(&dir).unwrap();
    fs::write(dir.join("f.txt"), b"x").unwrap();
    let moved = dir.with_extension("moved");
    fs::rename(&dir, &moved).unwrap();
    fs::create_dir(&dir).unwrap();
    let rest = Rest::for_test(vec!["f.txt".to_owned()], Op::Delete);
    let error = portable_change::remove(&base, &rest, &RemoveOptions::new(), &Guards::default())
        .unwrap_err();
    assert_eq!(error.kind(), SandboxErrorKind::RootChanged);
    fs::remove_dir_all(&dir).unwrap();
    fs::rename(&moved, &dir).unwrap();
}

// The scan of a folder move (P2.3). The rows use the real portable walker on temp dirs, with the ancestor rule
// off where the move would reach a protected dir from above. Rows that read a name that is not text, or that
// need the ancestor hook, are unix-only; the others run on Windows too.

/// A base with a `root` (anchor and read+write entry) and a `home`, and a sandbox that protects `dirs`.
struct Scan {
    _tmp: tempfile::TempDir,
    root: std::path::PathBuf,
    sandbox: Sandbox,
}

impl Scan {
    fn new(protect: &[&str]) -> Self {
        let tmp = tempfile::tempdir().unwrap();
        let base = fs::canonicalize(tmp.path()).unwrap();
        fs::create_dir(base.join("root")).unwrap();
        fs::create_dir(base.join("home")).unwrap();
        let root = base.join("root");
        let canonical = CanonicalDir::new(&root).unwrap();
        let mut builder = Sandbox::builder(canonical.clone())
            .entry(AllowedEntry::new(canonical, Access::ReadWrite))
            .home(base.join("home"));
        if protect.is_empty() {
            builder = builder.no_protected_dirs();
        }
        for dir in protect {
            builder = builder.protect(root.join(dir));
        }
        Self {
            _tmp: tmp,
            root,
            sandbox: builder.build().unwrap(),
        }
    }

    fn rename(
        &self,
        from: &str,
        to: &str,
        options: &RenameOptions,
    ) -> Result<RenameReport, SandboxError> {
        let job = self.sandbox.front_move(from, to)?;
        portable_change::rename(&job, options)
    }

    /// Makes the chain of folders `parts` below the root and returns its path.
    fn chain(&self, parts: &[&str]) -> std::path::PathBuf {
        let at = parts.iter().fold(self.root.clone(), |p, n| p.join(n));
        fs::create_dir_all(&at).unwrap();
        at
    }
}

fn scan_plain() -> RenameOptions {
    RenameOptions::new()
}

/// The names that the scan visits, recorded by the scan hook.
fn visited() -> (Rc<RefCell<Vec<String>>>, ScanHook) {
    let seen = Rc::new(RefCell::new(Vec::<String>::new()));
    let log = Rc::clone(&seen);
    let hook = ScanHook::set(move |point, name| {
        if point == ScanPoint::Entry {
            log.borrow_mut().push(name.to_owned());
        }
    });
    (seen, hook)
}

#[test]
fn p2_a_clean_folder_moves_and_the_walk_stops_at_depth_d() {
    let fx = Scan::new(&[]);
    let l6 = fx.chain(&["d", "l1", "l2", "l3", "l4", "l5", "l6"]);
    fs::write(l6.join("deep"), b"x").unwrap();
    fs::write(fx.root.join("d/top.txt"), b"x").unwrap();
    let (seen, _hook) = visited();
    let report = fx.rename("d", "e", &scan_plain()).unwrap();
    assert_eq!(report.kind, EntryKind::Dir);
    assert!(
        seen.borrow().iter().any(|n| n == "l6"),
        "{:?}",
        seen.borrow()
    );
    assert!(
        !seen.borrow().iter().any(|n| n == "deep"),
        "{:?}",
        seen.borrow()
    );
    assert!(fx.root.join("e/l1/l2/l3/l4/l5/l6/deep").exists() && !fx.root.join("d").exists());
}

/// dm23 (D444): the cap trips on entry `cap + 1`, and entries below depth `D` do not count.
#[test]
fn p2_dm23_the_cap_trips_on_entry_cap_plus_one() {
    let fx = Scan::new(&[]);
    fx.chain(&["d", "sub"]);
    fs::write(fx.root.join("d/sub/inner"), b"x").unwrap();
    fs::write(fx.root.join("d/file"), b"x").unwrap();
    // A dir, a file in it, and a file: 3 entries, and a fourth below.
    fs::write(fx.root.join("d/more"), b"x").unwrap();
    let error = fx
        .rename("d", "e", &scan_plain().with_max_tree_entries(3))
        .unwrap_err();
    assert_eq!(error.kind(), SandboxErrorKind::TreeTooLarge, "{error}");
    assert!(error.to_string().starts_with("from \"d\": "), "{error}");
    assert!(fx.root.join("d/file").exists() && !fx.root.join("e").exists());
    fx.rename("d", "e", &scan_plain().with_max_tree_entries(4))
        .unwrap();

    // Below depth D (= 6) nothing counts: 6 folders and 2 files above, 3000 files below.
    let l6 = fx.chain(&["big", "l1", "l2", "l3", "l4", "l5", "l6"]);
    fs::write(fx.root.join("big/a"), b"x").unwrap();
    fs::write(fx.root.join("big/b"), b"x").unwrap();
    for i in 0..3000 {
        fs::write(l6.join(format!("n{i}")), b"").unwrap();
    }
    fx.rename("big", "big2", &scan_plain().with_max_tree_entries(8))
        .unwrap();
}

/// dm26: the source swapped for another folder after the walk is `Changed`.
#[test]
fn p2_dm26_the_source_swapped_after_the_scan_is_changed() {
    let fx = Scan::new(&[]);
    fx.chain(&["d"]);
    fs::write(fx.root.join("d/f"), b"x").unwrap();
    let at = fx.root.clone();
    let _hook = ScanHook::set(move |point, _| {
        if point == ScanPoint::After {
            fs::rename(at.join("d"), at.join("gone")).unwrap();
            fs::create_dir(at.join("d")).unwrap();
        }
    });
    let error = fx.rename("d", "e", &scan_plain()).unwrap_err();
    assert_eq!(error.kind(), SandboxErrorKind::Changed, "{error}");
    assert!(error.to_string().starts_with("from \"d\": "), "{error}");
    assert!(fx.root.join("gone/f").exists() && !fx.root.join("e").exists());
}

/// dm39: a flag set during the scan is seen at the next folder, and one inside a flat folder every 256 entries.
#[test]
fn p2_dm39_the_flag_stops_the_scan() {
    let fx = Scan::new(&[]);
    fx.chain(&["d", "a", "inner"]);
    fs::write(fx.root.join("d/a/file"), b"x").unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&stop);
    let hook = ScanHook::set(move |point, _| {
        if point == ScanPoint::Entry {
            flag.store(true, std::sync::atomic::Ordering::SeqCst);
        }
    });
    let options = scan_plain().with_stop(Arc::clone(&stop));
    let error = fx.rename("d", "e", &options).unwrap_err();
    assert_eq!(error.kind(), SandboxErrorKind::Stopped, "{error}");
    assert!(fx.root.join("d/a/file").exists() && !fx.root.join("e").exists());
    drop(hook);

    // A flat folder: the poll is at the 256th entry, before it is visited.
    fx.chain(&["flat"]);
    for i in 0..600 {
        fs::write(fx.root.join("flat").join(format!("f{i:03}")), b"").unwrap();
    }
    let stop = Arc::new(AtomicBool::new(false));
    let (flag, count) = (Arc::clone(&stop), Rc::new(RefCell::new(0usize)));
    let counter = Rc::clone(&count);
    let _hook = ScanHook::set(move |point, _| {
        if point == ScanPoint::Entry {
            *counter.borrow_mut() += 1;
            if *counter.borrow() == 10 {
                flag.store(true, std::sync::atomic::Ordering::SeqCst);
            }
        }
    });
    let error = fx
        .rename("flat", "flat2", &scan_plain().with_stop(Arc::clone(&stop)))
        .unwrap_err();
    assert_eq!(error.kind(), SandboxErrorKind::Stopped);
    assert_eq!(*count.borrow(), 255);
}

/// dm39: the flag set at the end of the scan stops the move before the commit.
#[test]
fn p2_dm39_the_flag_set_after_the_scan_stops_the_move() {
    let fx = Scan::new(&[]);
    fx.chain(&["d"]);
    let stop = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&stop);
    let _hook = ScanHook::set(move |point, _| {
        if point == ScanPoint::After {
            flag.store(true, std::sync::atomic::Ordering::SeqCst);
        }
    });
    let error = fx
        .rename("d", "e", &scan_plain().with_stop(Arc::clone(&stop)))
        .unwrap_err();
    assert_eq!(error.kind(), SandboxErrorKind::Stopped, "{error}");
    assert!(fx.root.join("d").is_dir() && !fx.root.join("e").exists());
}

/// dm11: a folder that exposes a secret by leaving its place.
#[test]
fn p2_dm11_a_move_that_exposes_a_secret_is_held() {
    let fx = Scan::new(&[]);
    fx.chain(&["h", ".config", "gh"]);
    fs::write(fx.root.join("h/.config/gh/hosts.yml"), b"x").unwrap();
    let error = fx.rename("h/.config", "h/cfg", &scan_plain()).unwrap_err();
    assert_eq!(
        error.kind(),
        SandboxErrorKind::HoldsDenied(DenyKind::Secret),
        "{error}"
    );
    assert!(fx.root.join("h/.config/gh/hosts.yml").exists());
}

/// dm12: a folder that becomes auto-run by where it lands is held; a whole repository moves.
#[test]
fn p2_dm12_auto_run_is_held_and_a_whole_repository_moves() {
    let fx = Scan::new(&[]);
    fx.chain(&["s", "git"]);
    fs::write(fx.root.join("s/git/config"), b"x").unwrap();
    fx.chain(&["h"]);
    let error = fx.rename("s", "h/.config", &scan_plain()).unwrap_err();
    assert_eq!(
        error.kind(),
        SandboxErrorKind::HoldsDenied(DenyKind::AutoRun),
        "{error}"
    );
    assert!(fx.root.join("s/git/config").exists());
    // A real `.git/hooks` hits `AutoRun` on both sides, so the whole repository moves.
    fx.chain(&["repo", ".git", "hooks"]);
    fs::write(fx.root.join("repo/.git/hooks/pre-commit"), b"x").unwrap();
    fx.chain(&["t"]);
    fx.rename("repo", "t/repo", &scan_plain()).unwrap();
    assert!(fx.root.join("t/repo/.git/hooks/pre-commit").exists());
}

/// dm41: the masked kind is found: `Secret` on both sides hides nothing of the `AutoRun` that only the new side
/// has.
#[test]
fn p2_dm41_the_masked_kind_is_found() {
    let fx = Scan::new(&[]);
    fx.chain(&["x", "bin"]);
    fs::write(fx.root.join("x/bin/credentials"), b"x").unwrap();
    fx.chain(&["h"]);
    let error = fx.rename("x", "h/.local", &scan_plain()).unwrap_err();
    assert_eq!(
        error.kind(),
        SandboxErrorKind::HoldsDenied(DenyKind::AutoRun),
        "{error}"
    );
    assert!(fx.root.join("x/bin/credentials").exists() && !fx.root.join("h/.local").exists());
}

/// A `Final` hit on both sides does not mask a path difference of the same entry.
#[test]
fn p2_a_final_hit_on_both_sides_does_not_mask_the_path_difference() {
    let fx = Scan::new(&[]);
    fx.chain(&["s", "roaming", "microsoft"]);
    fs::write(fx.root.join("s/roaming/microsoft/credentials"), b"x").unwrap();
    let error = fx.rename("s", "appdata", &scan_plain()).unwrap_err();
    assert_eq!(
        error.kind(),
        SandboxErrorKind::HoldsDenied(DenyKind::Secret),
        "{error}"
    );
}

/// SP-H2: a `Seq` window whose last component is at depth `S - 1 = 6` is refused.
#[test]
fn p2_boundary_a_seq_match_ending_at_depth_s_minus_1_is_held() {
    let fx = Scan::new(&[]);
    let tail = fx.chain(&[
        "s",
        "roaming",
        "microsoft",
        "windows",
        "start menu",
        "programs",
        "startup",
    ]);
    fs::write(tail.join("run.cmd"), b"x").unwrap();
    let error = fx.rename("s", "appdata", &scan_plain()).unwrap_err();
    assert_eq!(
        error.kind(),
        SandboxErrorKind::HoldsDenied(DenyKind::AutoRun),
        "{error}"
    );
    assert!(tail.join("run.cmd").exists() && !fx.root.join("appdata").exists());
}

/// SP-L3 (a portable dm10, the plant caught by D409 alone): a protected file planted in the moved folder, moved
/// onto the protected path with the ancestor rule off, is `Protected`.
#[cfg(unix)]
#[test]
fn p2_dm10_a_move_onto_a_protected_path_is_held_by_the_scan_alone() {
    let fx = Scan::new(&["cfg/llm-discovery"]);
    fx.chain(&["x", "llm-discovery"]);
    fs::write(fx.root.join("x/llm-discovery/allowed-dirs.json"), b"{}").unwrap();
    // With the ancestor rule on, the front half refuses the move first.
    let front = fx.sandbox.front_move("x", "cfg").unwrap_err();
    assert_eq!(front.kind(), SandboxErrorKind::ContainsProtected, "{front}");
    let _off = ForceNoAncestorRule::on();
    let error = fx.rename("x", "cfg", &scan_plain()).unwrap_err();
    assert_eq!(
        error.kind(),
        SandboxErrorKind::HoldsDenied(DenyKind::Protected),
        "{error}"
    );
    assert!(fx.root.join("x/llm-discovery/allowed-dirs.json").exists());
    assert!(!fx.root.join("cfg").exists());
}

/// SP-H2: a protected dir 7 below the new prefix makes `D = 7`; an entry at exactly depth 7 is held, and the
/// same shape at depth 8 under an unprotected chain is Ok and never visited.
#[cfg(unix)]
#[test]
fn p2_boundary_depth_exactly_7_is_held_and_depth_8_is_not_visited() {
    let fx = Scan::new(&["new/c1/c2/c3/c4/c5/c6/c7"]);
    let c6 = fx.chain(&["s", "c1", "c2", "c3", "c4", "c5", "c6"]);
    fs::write(c6.join("c7"), b"x").unwrap();
    let off = ForceNoAncestorRule::on();
    let error = fx.rename("s", "new", &scan_plain()).unwrap_err();
    assert_eq!(
        error.kind(),
        SandboxErrorKind::HoldsDenied(DenyKind::Protected),
        "{error}"
    );
    assert!(c6.join("c7").exists() && !fx.root.join("new").exists());

    let d7 = fx.chain(&["u", "d1", "d2", "d3", "d4", "d5", "d6", "d7"]);
    fs::write(d7.join("f"), b"x").unwrap();
    let (seen, _hook) = visited();
    fx.rename("u", "new", &scan_plain()).unwrap();
    drop(off);
    assert!(
        seen.borrow().iter().any(|n| n == "d7"),
        "{:?}",
        seen.borrow()
    );
    assert!(
        !seen.borrow().iter().any(|n| n == "f"),
        "{:?}",
        seen.borrow()
    );
}

/// A link is judged by its name and never followed, and a name that is not text, inside `D`, is `NonUtf8`.
#[cfg(unix)]
#[test]
fn p2_a_link_is_not_followed_and_a_name_that_is_not_text_is_refused() {
    use std::os::unix::ffi::OsStrExt;
    let fx = Scan::new(&[]);
    fx.chain(&["d"]);
    fx.chain(&["outside", ".ssh"]);
    std::os::unix::fs::symlink(fx.root.join("outside"), fx.root.join("d/to_outside")).unwrap();
    let (seen, hook) = visited();
    fx.rename("d", "d2", &scan_plain()).unwrap();
    drop(hook);
    assert_eq!(*seen.borrow(), ["to_outside"]);

    // APFS refuses a non-UTF-8 name at create (`EILSEQ`), so there is no such name to walk there.
    if !cfg!(target_vendor = "apple") {
        fx.chain(&["odd"]);
        let bad = std::ffi::OsStr::from_bytes(b"bad\xff");
        fs::write(fx.root.join("odd").join(bad), b"x").unwrap();
        let error = fx.rename("odd", "odd2", &scan_plain()).unwrap_err();
        assert_eq!(error.kind(), SandboxErrorKind::NonUtf8, "{error}");
        assert!(fx.root.join("odd").is_dir());
    }
}

/// A reparse point that is not a link (a placeholder, a dedup folder) inside the tree hides children that cannot
/// be judged, so the move is refused and nothing moves. A real tree with no such entry still moves.
#[test]
fn p2_a_reparse_folder_in_the_tree_is_refused_and_a_plain_one_is_walked() {
    let fx = Scan::new(&[]);
    fx.chain(&["d", "res"]);
    fs::write(fx.root.join("d/res/child"), b"x").unwrap();
    {
        let _forced = AttributesOf::set("res", PLACEHOLDER);
        let error = fx.rename("d", "e", &scan_plain()).unwrap_err();
        assert_eq!(error.kind(), SandboxErrorKind::ReparsePoint, "{error}");
        assert!(error.to_string().starts_with("from \"d\": "), "{error}");
        assert!(fx.root.join("d/res/child").exists() && !fx.root.join("e").exists());
    }
    let (seen, _hook) = visited();
    fx.rename("d", "e", &scan_plain()).unwrap();
    assert!(
        seen.borrow().iter().any(|n| n == "child"),
        "{:?}",
        seen.borrow()
    );
}

/// A reparse folder below depth `D` is not judged: the walk never reaches it, as for any other entry.
#[test]
fn p2_a_reparse_folder_below_depth_d_is_not_reached() {
    let fx = Scan::new(&[]);
    fx.chain(&["d", "l1", "l2", "l3", "l4", "l5", "l6", "res"]);
    let _forced = AttributesOf::set("res", PLACEHOLDER);
    fx.rename("d", "e", &scan_plain()).unwrap();
    assert!(fx.root.join("e/l1/l2/l3/l4/l5/l6/res").is_dir());
}

/// D422: a source swapped for another file between the check and the commit is `Changed`, and the other file
/// keeps its name.
#[cfg(unix)]
#[test]
fn p2_a_source_swapped_at_the_recheck_is_changed() {
    let (_guard, dir) = tmp();
    fs::write(dir.join("a.txt"), b"seen").unwrap();
    let at = dir.clone();
    let _hook = ScanHook::set(move |point, _| {
        if point == ScanPoint::SourceRecheck {
            fs::write(at.join("other.txt"), b"swapped").unwrap();
            fs::rename(at.join("other.txt"), at.join("a.txt")).unwrap();
        }
    });
    let error = rename(&dir, "a.txt", "b.txt", &RenameOptions::new()).unwrap_err();
    assert_eq!(error.kind(), SandboxErrorKind::Changed, "{error}");
    assert!(!dir.join("b.txt").exists());
    assert_eq!(fs::read(dir.join("a.txt")).unwrap(), b"swapped");
}

/// The recheck also compares the kind: a file replaced by a folder is `Changed`.
#[cfg(unix)]
#[test]
fn p2_a_source_that_became_a_folder_at_the_recheck_is_changed() {
    let (_guard, dir) = tmp();
    fs::write(dir.join("a"), b"seen").unwrap();
    let at = dir.clone();
    let _hook = ScanHook::set(move |point, _| {
        if point == ScanPoint::SourceRecheck {
            fs::remove_file(at.join("a")).unwrap();
            fs::create_dir(at.join("a")).unwrap();
        }
    });
    let error = rename(&dir, "a", "b", &RenameOptions::new()).unwrap_err();
    assert_eq!(error.kind(), SandboxErrorKind::Changed, "{error}");
    assert!(dir.join("a").is_dir() && !dir.join("b").exists());
}

/// D422: when the source is swapped after the recheck, the stat-and-rename route moves the other entry; the new
/// name is not the file that was seen, so it is moved back and the result is `Changed`.
#[cfg(unix)]
#[test]
fn p2_a_swap_after_the_recheck_is_moved_back_and_changed() {
    let (_guard, dir) = tmp();
    fs::write(dir.join("a.txt"), b"seen").unwrap();
    let at = dir.clone();
    let _hook = ScanHook::set(move |point, _| {
        if point == ScanPoint::Commit {
            fs::write(at.join("other.txt"), b"swapped").unwrap();
            fs::rename(at.join("other.txt"), at.join("a.txt")).unwrap();
        }
    });
    let _no_links = NoHardLinks::on();
    let error = rename(&dir, "a.txt", "b.txt", &RenameOptions::new()).unwrap_err();
    assert_eq!(error.kind(), SandboxErrorKind::Changed, "{error}");
    assert!(!dir.join("b.txt").exists(), "the other entry went back");
    assert_eq!(fs::read(dir.join("a.txt")).unwrap(), b"swapped");
}

/// Rewrites the file at `path` with `bytes` and the last-write time it had, so that only its creation time (on
/// unix, its inode) differs: what NTFS file-name tunneling does to a file that takes a recently freed name.
#[cfg(unix)]
fn recreate_with_old_mtime(path: &std::path::Path, bytes: &[u8]) {
    let mtime = fs::metadata(path).unwrap().modified().unwrap();
    fs::remove_file(path).unwrap();
    let file = fs::File::create(path).unwrap();
    io::Write::write_all(&mut &file, bytes).unwrap();
    file.set_modified(mtime).unwrap();
}

/// A creation time that changed in the rename (tunneling) is not a swap: the confirmation compares the kind, the
/// size and the last-write time, so the move stands. A different size is a swap, and the entry goes back.
#[cfg(unix)]
#[test]
fn p2_the_confirmation_ignores_the_creation_time_and_not_the_size() {
    let (_guard, dir) = tmp();
    fs::write(dir.join("a.txt"), b"seen").unwrap();
    let _no_links = NoHardLinks::on();
    let at = dir.clone();
    let hook = ScanHook::set(move |point, _| {
        if point == ScanPoint::Committed {
            recreate_with_old_mtime(&at.join("b.txt"), b"seen");
        }
    });
    let report = rename(&dir, "a.txt", "b.txt", &RenameOptions::new()).unwrap();
    assert_eq!(report.commit, CommitKind::StatRename);
    assert_eq!(fs::read(dir.join("b.txt")).unwrap(), b"seen");
    drop(hook);

    let at = dir.clone();
    let _hook = ScanHook::set(move |point, _| {
        if point == ScanPoint::Committed {
            recreate_with_old_mtime(&at.join("c.txt"), b"a different size");
        }
    });
    let error = rename(&dir, "b.txt", "c.txt", &RenameOptions::new()).unwrap_err();
    assert_eq!(error.kind(), SandboxErrorKind::Changed, "{error}");
    assert!(!dir.join("c.txt").exists(), "the other entry went back");
    assert_eq!(fs::read(dir.join("b.txt")).unwrap(), b"a different size");
}

/// A move that replaced a file is never undone and never `Changed`: the old destination is gone, so a move back
/// would lose it. A file other than the one that was checked is reported as moved, which is what happened.
#[cfg(unix)]
#[test]
fn p2_a_replacing_move_is_not_confirmed_or_moved_back() {
    let (_guard, dir) = tmp();
    fs::write(dir.join("a.txt"), b"seen").unwrap();
    fs::write(dir.join("dest.txt"), b"old destination").unwrap();
    let at = dir.clone();
    let _hook = ScanHook::set(move |point, _| {
        if point == ScanPoint::Commit {
            fs::write(at.join("other.txt"), b"swapped").unwrap();
            fs::rename(at.join("other.txt"), at.join("a.txt")).unwrap();
        }
    });
    let report = rename(
        &dir,
        "a.txt",
        "dest.txt",
        &RenameOptions::new().with_overwrite(true),
    )
    .unwrap();
    assert_eq!(report.commit, CommitKind::Replace);
    assert!(!dir.join("a.txt").exists(), "nothing was moved back");
    assert_eq!(fs::read(dir.join("dest.txt")).unwrap(), b"swapped");
}

/// A junction in the tree is a leaf: it is judged by name, never followed, and it moves as the junction it is.
#[cfg(windows)]
#[test]
fn p2_a_junction_in_the_tree_is_a_leaf() {
    let fx = Scan::new(&[]);
    fx.chain(&["d"]);
    fx.chain(&["outside", ".ssh"]);
    let status = std::process::Command::new("cmd")
        .args(["/C", "mklink", "/J"])
        .arg(fx.root.join("d/to_outside"))
        .arg(fx.root.join("outside"))
        .output()
        .unwrap()
        .status;
    assert!(status.success());
    let (seen, hook) = visited();
    fx.rename("d", "d2", &scan_plain()).unwrap();
    drop(hook);
    assert_eq!(*seen.borrow(), ["to_outside"]);
    assert!(fx.root.join("outside/.ssh").is_dir());
}

/// dm30 (W): a real `CanonicalDir` from the verbatim and the plain spelling of one folder has the same
/// component list, so the production strip of `\\?\` is what D408 compares.
#[cfg(windows)]
#[test]
fn p2_dm30_a_real_canonical_dir_strips_the_verbatim_prefix() {
    let tmp = tempfile::tempdir().unwrap();
    let base = fs::canonicalize(tmp.path()).unwrap();
    fs::create_dir(base.join("p")).unwrap();
    let verbatim = CanonicalDir::new(base.join("p")).unwrap();
    let plain_text = verbatim.display().to_owned();
    assert!(!plain_text.starts_with(r"\\?\"), "{plain_text}");
    let plain = CanonicalDir::new(&plain_text).unwrap();
    assert_eq!(verbatim.components(), plain.components());
    assert!(verbatim.components().iter().all(|c| !c.contains('?')));
}
