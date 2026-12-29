//! The delete and move rows of the public API (0012): `remove`, `rename`, `check_remove` and `check_move`. The
//! rows land with the steps that own them (P1b, P1c.2 and later); this file is registered in P0.2.

#[cfg(unix)]
use super::*;
#[cfg(unix)]
use llm_discovery_agent_core::fs_sandbox::{EntryKind, RemoveOptions};

/// dm01, dm02, dm08 through the public API: a file and an empty folder are deleted, a folder with something in
/// it is `NotEmpty`, a denied name is `Denied`, and the report says what went.
#[cfg(unix)]
#[test]
fn dm01_remove_through_the_public_api() {
    let tmp = tempfile::tempdir().unwrap();
    let root = fs::canonicalize(tmp.path()).unwrap();
    fs::write(root.join("a.txt"), b"abc").unwrap();
    fs::create_dir(root.join("empty")).unwrap();
    fs::create_dir(root.join("full")).unwrap();
    fs::write(root.join("full").join("x"), b"x").unwrap();
    fs::write(root.join(".env"), b"SECRET=1").unwrap();
    let sandbox = Sandbox::for_dir(&root, Access::ReadWrite).unwrap();
    let options = RemoveOptions::new();

    let file = sandbox.remove("a.txt", &options).unwrap();
    assert_eq!((file.kind, file.size), (EntryKind::File, 3));
    assert_eq!(file.relative_display, "a.txt");
    let empty = sandbox.remove("empty", &options).unwrap();
    assert_eq!(empty.kind, EntryKind::Dir);
    assert_eq!(
        sandbox.remove("full", &options).unwrap_err().kind(),
        SandboxErrorKind::NotEmpty
    );
    assert!(matches!(
        sandbox.remove(".env", &options).unwrap_err().kind(),
        SandboxErrorKind::Denied(_)
    ));
    assert!(root.join("full").join("x").exists());
    assert!(root.join(".env").exists());
    assert!(!root.join("a.txt").exists());
}
