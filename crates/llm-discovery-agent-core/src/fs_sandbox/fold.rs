//! The fold (D138): the comparison form of a name.
//!
//! `fold(s) = nfc(s).to_uppercase().to_lowercase()`. The allow side matches folded names only on macOS and
//! Windows ([`allow_side`]); the deny side folds on every platform. This file does no I/O. Owner of the body:
//! step 2.

use unicode_normalization::UnicodeNormalization;

/// The comparison form of `s`: NFC, then upper case, then lower case.
pub(super) fn fold(s: &str) -> String {
    // The one-line body is in the skeleton so that the `unicode-normalization` dependency is used from step 1;
    // step 2 owns its tests (the fold cases of K U+212A, U+017F and NFD e-acute).
    s.nfc().collect::<String>().to_uppercase().to_lowercase()
}

/// Whether the allow-side match (entries, grants, protected dirs) folds: true on macOS (and other Apple
/// targets) and Windows, whose file systems compare names case-insensitively.
pub(super) fn allow_side() -> bool {
    cfg!(any(target_vendor = "apple", windows))
}
