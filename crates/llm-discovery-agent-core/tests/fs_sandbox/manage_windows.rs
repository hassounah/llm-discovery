//! The Windows delete and move rows (0012). The rows land with P2; this file is registered in P0.2.

use std::time::Duration;

use super::*;
use llm_discovery_agent_core::fs_sandbox::RenameOptions;

/// NTFS file-name tunneling gives a file that takes a name deleted in the same folder a moment before the old
/// file's creation time. A delete and then a move into the same name (a common sequence) is not `Changed`.
#[test]
fn a_move_onto_a_name_deleted_a_second_earlier_succeeds() {
    let tmp = tempfile::tempdir().unwrap();
    let root = fs::canonicalize(tmp.path()).unwrap();
    fs::write(root.join("old.txt"), b"old").unwrap();
    std::thread::sleep(Duration::from_millis(50));
    fs::write(root.join("a.txt"), b"seen").unwrap();
    let sandbox = Sandbox::for_dir(&root, Access::ReadWrite).unwrap();
    fs::remove_file(root.join("old.txt")).unwrap();
    sandbox
        .rename("a.txt", "old.txt", &RenameOptions::new())
        .unwrap();
    assert!(!root.join("a.txt").exists());
    assert_eq!(fs::read(root.join("old.txt")).unwrap(), b"seen");
}

/// An overwrite onto a file whose creation time differs from the source's replaces it and reports the move: the
/// creation time says nothing after a rename, and the old file could not be brought back.
#[test]
fn an_overwrite_onto_a_file_with_another_creation_time_succeeds() {
    let tmp = tempfile::tempdir().unwrap();
    let root = fs::canonicalize(tmp.path()).unwrap();
    fs::write(root.join("dest.txt"), b"old destination").unwrap();
    std::thread::sleep(Duration::from_millis(50));
    fs::write(root.join("a.txt"), b"seen").unwrap();
    let sandbox = Sandbox::for_dir(&root, Access::ReadWrite).unwrap();
    let report = sandbox
        .rename(
            "a.txt",
            "dest.txt",
            &RenameOptions::new().with_overwrite(true),
        )
        .unwrap();
    assert_eq!(report.replaced, Some(15));
    assert!(!root.join("a.txt").exists());
    assert_eq!(fs::read(root.join("dest.txt")).unwrap(), b"seen");
}
