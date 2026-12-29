//! Tests of the portable delete and move (`portable_change.rs`, 0012, P2). They run on every OS, like the other
//! portable rows.

use super::super::error::SandboxErrorKind;
use super::super::{RemoveOptions, RenameOptions, portable_change};

/// Every portable seam fails closed until P2 writes its body.
#[test]
fn p0_the_portable_manage_seams_fail_closed() {
    let remove = portable_change::remove("a", &RemoveOptions::new()).unwrap_err();
    let rename = portable_change::rename("a", "b", &RenameOptions::new()).unwrap_err();
    let scan = portable_change::scan_tree(&RenameOptions::new()).unwrap_err();
    for error in [remove, rename, scan] {
        assert_eq!(error.kind(), SandboxErrorKind::Internal);
    }
}
