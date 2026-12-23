//! Helpers shared by the tests of several modules.

use std::fs;

use tempfile::TempDir;

/// A temp folder where a wider-than-Once grant is possible: beside the test binary's build output, not
/// under `/tmp`, which is on the never-always list (Δ9). A row that needs one asserts
/// `wide_grant_eligible` first.
///
/// # Panics
///
/// When the test binary's own path or the folder cannot be made. This is test-only code.
#[allow(dead_code)] // STUB(0009): used in A2
pub fn eligible_tmp() -> TempDir {
    let exe =
        std::env::current_exe().expect("the test binary's own path is needed for a temp folder");
    let base = exe
        .parent()
        .and_then(|deps| deps.parent())
        .expect("the test binary is expected under target/<profile>/deps")
        .join("tui-test-tmp");
    fs::create_dir_all(&base).expect("could not make the test temp base folder");
    tempfile::tempdir_in(base).expect("could not make a temp folder next to the build output")
}
