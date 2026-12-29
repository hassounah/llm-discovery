//! Tests of the unix delete and move (`unix_change.rs`, 0012, P1). The seam row comes first: every stub fails
//! closed, and the row is rewritten as each body lands.

use super::super::error::SandboxErrorKind;
use super::super::{Access, RemoveOptions, RenameOptions, Sandbox};

/// Each public entry of the delete and move fails closed with `Internal` until its step lands.
#[test]
fn p0_the_manage_seams_fail_closed() {
    let tmp = tempfile::tempdir().unwrap();
    let sandbox = Sandbox::for_dir(tmp.path(), Access::ReadWrite).unwrap();
    let errors = [
        sandbox.check_remove("a").unwrap_err(),
        sandbox
            .check_move("a", "b", &RenameOptions::new())
            .unwrap_err(),
        sandbox.remove("a", &RemoveOptions::new()).unwrap_err(),
        sandbox.rename("a", "b", &RenameOptions::new()).unwrap_err(),
    ];
    for error in errors {
        assert_eq!(error.kind(), SandboxErrorKind::Internal, "{error}");
    }
}
