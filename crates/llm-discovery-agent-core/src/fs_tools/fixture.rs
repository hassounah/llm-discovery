//! A temp tree and a sandbox over it, for the unit rows of the tools.

use std::fs;
use std::path::PathBuf;

use tempfile::TempDir;

use super::access::FsLimits;
use super::run::Stop;
use crate::fs_sandbox::{Access, Sandbox};

/// A temp folder `root` with the sandbox anchored in it.
pub(super) struct Tree {
    _tmp: TempDir,
    pub(super) root: PathBuf,
    pub(super) sandbox: Sandbox,
}

impl Tree {
    /// An empty tree the sandbox may read and write.
    pub(super) fn new() -> Self {
        Self::with_access(Access::ReadWrite)
    }

    /// An empty tree the sandbox may only read.
    pub(super) fn read_only() -> Self {
        Self::with_access(Access::Read)
    }

    fn with_access(access: Access) -> Self {
        let tmp = tempfile::tempdir().unwrap();
        let root = canonical(tmp.path()).join("root");
        fs::create_dir(&root).unwrap();
        let sandbox = Sandbox::for_dir(&root, access).unwrap();
        Self {
            _tmp: tmp,
            root,
            sandbox,
        }
    }

    /// A file with `content`, and the folders above it.
    pub(super) fn put(&self, rel: &str, content: impl AsRef<[u8]>) {
        let path = self.root.join(rel);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, content).unwrap();
    }

    /// A file of one byte.
    pub(super) fn file(&self, rel: &str) {
        self.put(rel, b"x");
    }

    /// What a file holds now.
    pub(super) fn read(&self, rel: &str) -> Vec<u8> {
        fs::read(self.root.join(rel)).unwrap()
    }
}

/// The canonical form of `path` as a model would write it: Windows' `canonicalize` returns a verbatim `\\?\` path,
/// which the sandbox refuses as a device path, so the prefix is dropped (a no-op elsewhere).
pub(super) fn canonical(path: &std::path::Path) -> PathBuf {
    let real = fs::canonicalize(path).unwrap();
    let text = real.to_str().unwrap();
    PathBuf::from(text.strip_prefix(r"\\?\").unwrap_or(text))
}

/// A temp folder where a wider-than-Once grant is possible: under the build's own folder, not under `/tmp`, which
/// is on the never-always list.
pub(super) fn eligible_tmp() -> TempDir {
    let exe =
        std::env::current_exe().expect("the test binary's own path is needed for a temp folder");
    let base = exe
        .ancestors()
        .nth(2)
        .expect("the test binary is expected under target/<profile>/deps");
    tempfile::tempdir_in(base).expect("could not make a temp folder next to the build output")
}

/// The default limits.
pub(super) fn limits() -> FsLimits {
    FsLimits::new()
}

/// A stop that nothing sets.
pub(super) fn never() -> Stop {
    Stop::never()
}
