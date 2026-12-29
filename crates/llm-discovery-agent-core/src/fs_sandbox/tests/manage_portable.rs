//! Tests of the portable delete and move (`portable_change.rs`, 0012, P2). They run on every OS, like the other
//! portable rows; the rows that need real Windows are in `tests/fs_sandbox/manage_windows.rs`.

use std::fs;
use std::io;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use super::super::canonical::CanonicalDir;
use super::super::error::{Op, SandboxError, SandboxErrorKind};
use super::super::permit::Rest;
#[cfg(unix)]
use super::super::portable::hooks::BeforeCommit;
use super::super::portable::hooks::{Attributes, NoHardLinks};
use super::super::{
    Access, CommitKind, EntryKind, RemoveOptions, RemoveReport, RenameOptions, RenameReport,
    Sandbox, portable_change,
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
    portable_change::remove(&base, &rest, options)
}

fn tmp() -> (tempfile::TempDir, std::path::PathBuf) {
    let tmp = tempfile::tempdir().unwrap();
    let dir = fs::canonicalize(tmp.path()).unwrap();
    (tmp, dir)
}

/// The portable scan fails closed until P2.3 writes its body.
#[test]
fn p0_the_portable_scan_seam_fails_closed() {
    let scan = portable_change::scan_tree(&RenameOptions::new()).unwrap_err();
    assert_eq!(scan.kind(), SandboxErrorKind::Internal);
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

/// SP-H3: a folder source is guarded. Until P2.3 writes the scan it fails closed with `Internal` before any
/// commit, and nothing moves. P2.3 deletes this row.
#[test]
fn p2_folder_move_fails_closed_until_scan() {
    let (_guard, dir) = tmp();
    fs::create_dir(dir.join("d")).unwrap();
    fs::write(dir.join("d/f.txt"), b"x").unwrap();
    let error = rename(&dir, "d", "e", &RenameOptions::new()).unwrap_err();
    assert_eq!(error.kind(), SandboxErrorKind::Internal);
    assert!(dir.join("d/f.txt").exists() && !dir.join("e").exists());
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
    use super::super::change::{Guards, contains_protected};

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
    let error = portable_change::remove(&base, &rest, &RemoveOptions::new()).unwrap_err();
    assert_eq!(error.kind(), SandboxErrorKind::RootChanged);
    fs::remove_dir_all(&dir).unwrap();
    fs::rename(&moved, &dir).unwrap();
}
