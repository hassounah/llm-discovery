//! The grant key of the fs policy and the one eligibility rule (TRD 4.3, 4.8, D221, D248). B4 writes the
//! bodies. Until then every function is at its fail-closed value.

use std::path::{Path, PathBuf};

use crate::fs_sandbox::{Access, CanonicalDir, Sandbox};
use crate::policy::{Grant, GrantKey};

/// The toolkit name.
pub const TOOLKIT: &str = "fs";

/// The grant-key owner of the fs policy (D221).
pub const KEY_OWNER: &str = "fs";

/// The key kind: a covering dir, as its canonical path (non-UTF-8 bytes percent-encoded, `%` as `%25`).
pub const KEY_DIR: &str = "dir";

/// The grant key the fs policy uses for `dir` (for a `GrantSink` that writes `allowed-dirs.json`, or a UI).
#[must_use]
pub fn dir_key(dir: &CanonicalDir) -> GrantKey {
    // STUB(0008): B4 writes the lossless percent-encoding. Fail closed: a key for the root, which
    // `wide_grant_eligible` never accepts and no policy answer uses until B4.
    let _ = dir;
    GrantKey::raw(KEY_OWNER, KEY_DIR, "/")
}

/// The dir and access an `fs/dir` grant stands for; `None` for another key or an undecodable value. B3's sink
/// turns it into an `allowed-dirs.json` entry (Read, or ReadWrite for a Write action).
#[must_use]
pub fn entry_of(grant: &Grant) -> Option<(PathBuf, Access)> {
    // STUB(0008): B4 writes the decoder. Fail closed: no entry.
    let _ = grant;
    None
}

/// The one rule for a wider-than-Once `fs/dir` grant (S-H3, D248): `sandbox.path_always_eligible(dir)` and not
/// on the never-always list. Used by the offer, by `check`, by the tool's grant search and by `accept_grant`.
/// Lexical only (no I/O), on a canonical absolute path.
#[must_use]
pub fn wide_grant_eligible(sandbox: &Sandbox, dir: &Path) -> bool {
    // STUB(0008): B4 writes the rule. Fail closed: nothing is eligible.
    let _ = (sandbox, dir);
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    mod rows {
        use super::*;

        #[test]
        fn k20_constants_are_valid_key_parts() {
            assert!(GrantKey::new(KEY_OWNER, KEY_DIR, "/srv/p").is_ok());
            assert_eq!(dir_key_stub_value(), "/");
        }

        fn dir_key_stub_value() -> String {
            GrantKey::raw(KEY_OWNER, KEY_DIR, "/").value().to_owned()
        }
    }
}
