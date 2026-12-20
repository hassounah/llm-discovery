//! The fold (D138): the comparison form of a name.
//!
//! `fold(s) = nfc(s).to_lowercase().to_uppercase().to_lowercase()`, which is a fixpoint: `fold(fold(s)) ==
//! fold(s)`. (With upper then lower, `U+1E9E` gave `ß` and `ß` gave `ss`: two names that one folder holds.)
//! The allow side matches folded names only on macOS and Windows ([`allow_side`]); the deny side folds on every
//! platform. This file does no I/O. Owner of the body: step 2.

use unicode_normalization::UnicodeNormalization;

/// The comparison form of `s`: NFC, then lower, upper and lower case. The first lower case maps `U+1E9E` to `ß`
/// before the upper case turns it into `SS`, so one more round never changes the result (S-L1).
pub(super) fn fold(s: &str) -> String {
    s.nfc()
        .collect::<String>()
        .to_lowercase()
        .to_uppercase()
        .to_lowercase()
}

/// Whether the allow-side match (entries, grants, protected dirs) folds: true on macOS (and other Apple
/// targets) and Windows, whose file systems compare names case-insensitively.
pub(super) fn allow_side() -> bool {
    cfg!(any(target_vendor = "apple", windows))
}
