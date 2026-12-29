//! Tests of the unix deny-diff scan of a folder move (`unix_scan.rs`, 0012, P1d).

use std::os::fd::AsFd;

use super::super::RenameOptions;
use super::super::deny::ProtectedSet;
use super::super::error::SandboxErrorKind;
use super::super::unix_scan::{self, ScanJob};

/// The seam fails closed until P1d writes the body.
#[test]
fn p0_the_unix_scan_stub_fails_closed() {
    let tmp = tempfile::tempdir().unwrap();
    let parent = std::fs::File::open(tmp.path()).unwrap();
    let protected = ProtectedSet::default();
    let job = ScanJob {
        parent: parent.as_fd(),
        name: "d",
        old_prefix: vec!["a".to_owned(), "d".to_owned()],
        new_prefix: vec!["b".to_owned(), "d".to_owned()],
        protected: &protected,
    };
    let error = unix_scan::scan_tree(&job, &RenameOptions::new()).unwrap_err();
    assert_eq!(error.kind(), SandboxErrorKind::Internal);
}
