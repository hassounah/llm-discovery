//! The folder-move scan rows of the public API (0012, D409): the deny-diff, the cap and the stop flag. The unix
//! rows of the walker are in `src/fs_sandbox/tests/scan_unix.rs`; this file holds what needs the public API or a
//! real mount.

#[cfg(unix)]
use super::*;
#[cfg(unix)]
use llm_discovery_agent_core::fs_sandbox::RenameOptions;

/// dm24, on the real mount of the CI job: a folder that holds a mount at depth 1 is not moved, because a rename
/// of it would take the mount point along (`MountBoundary`). A mount deeper than the scan's depth `D` is never
/// looked at (R14); that half has no mount to stand on here and is covered by the walker's depth rows.
///
/// The row moves the folder that holds the CI mount, so a scan that failed to refuse would rename it: it is
/// guarded to move nothing, and the assertion at the end proves the folder is where it was.
#[cfg(target_os = "linux")]
#[test]
fn dm24_a_mount_inside_the_moved_folder_is_refused() {
    let Some(mount) = std::env::var_os("FS_SANDBOX_TEST_MOUNT") else {
        skip!("dm24", "FS_SANDBOX_TEST_MOUNT is not set");
    };
    let mount = PathBuf::from(mount);
    let name = mount
        .file_name()
        .and_then(|n| n.to_str())
        .expect("the mount dir has a name")
        .to_owned();
    let parent = mount.parent().expect("the mount dir has a parent");
    let sandbox = Sandbox::for_dir(parent, Access::ReadWrite).unwrap();
    let error = sandbox
        .rename(&name, &format!("{name}-moved"), &RenameOptions::new())
        .unwrap_err();
    assert_eq!(error.kind(), SandboxErrorKind::MountBoundary, "{error}");
    assert!(
        error.to_string().starts_with(&format!("from \"{name}\": ")),
        "{error}"
    );
    assert!(
        mount.join("sub").is_dir(),
        "the folder with the mount is where it was"
    );
    assert!(!parent.join(format!("{name}-moved")).exists());
}

/// dm23, dm25 and dm39 through the public API: the cap, a name that is not text, and the stop flag, each with the
/// text of the `from` side and nothing moved.
#[cfg(unix)]
#[test]
fn dm23_dm25_dm39_the_scan_refuses_through_the_public_api() {
    use std::os::unix::ffi::OsStrExt;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    let tmp = tempfile::tempdir().unwrap();
    let root = fs::canonicalize(tmp.path()).unwrap();
    fs::create_dir_all(root.join("big")).unwrap();
    for i in 0..4 {
        fs::write(root.join("big").join(format!("f{i}")), b"x").unwrap();
    }
    // APFS refuses a non-UTF-8 name at create (`EILSEQ`), so the `odd` row cannot arise there.
    let odd = !cfg!(target_vendor = "apple");
    fs::create_dir_all(root.join("odd")).unwrap();
    if odd {
        fs::write(
            root.join("odd").join(std::ffi::OsStr::from_bytes(b"x\xff")),
            b"x",
        )
        .unwrap();
    }
    fs::create_dir_all(root.join("calm")).unwrap();
    fs::write(root.join("calm/f"), b"x").unwrap();
    let sandbox = Sandbox::for_dir(&root, Access::ReadWrite).unwrap();

    let error = sandbox
        .rename(
            "big",
            "big2",
            &RenameOptions::new().with_max_tree_entries(3),
        )
        .unwrap_err();
    assert_eq!(error.kind(), SandboxErrorKind::TreeTooLarge, "{error}");
    assert!(error.to_string().starts_with("from \"big\": "), "{error}");
    assert!(root.join("big/f0").exists() && !root.join("big2").exists());

    if odd {
        let error = sandbox
            .rename("odd", "odd2", &RenameOptions::new())
            .unwrap_err();
        assert_eq!(error.kind(), SandboxErrorKind::NonUtf8, "{error}");
        assert!(root.join("odd").is_dir() && !root.join("odd2").exists());
    }

    let stop = Arc::new(AtomicBool::new(true));
    let error = sandbox
        .rename("calm", "calm2", &RenameOptions::new().with_stop(stop))
        .unwrap_err();
    assert_eq!(error.kind(), SandboxErrorKind::Stopped, "{error}");
    assert!(root.join("calm/f").exists() && !root.join("calm2").exists());

    // And the same folders move when nothing is wrong with them.
    sandbox
        .rename("calm", "calm2", &RenameOptions::new())
        .unwrap();
    assert!(root.join("calm2/f").exists());
}
