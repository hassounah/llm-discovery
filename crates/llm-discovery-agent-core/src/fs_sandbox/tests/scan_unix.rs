//! Tests of the unix deny-diff scan of a folder move (`unix_scan.rs`, 0012, P1d).

use super::super::RenameOptions;
use super::super::error::SandboxErrorKind;
use super::super::unix_scan;

/// The seam fails closed until P1d writes the body.
#[test]
fn p0_the_unix_scan_stub_fails_closed() {
    let error = unix_scan::scan_tree(&RenameOptions::new()).unwrap_err();
    assert_eq!(error.kind(), SandboxErrorKind::Internal);
}
