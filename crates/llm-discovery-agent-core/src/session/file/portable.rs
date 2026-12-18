//! The non-unix root (D106, security L5): `std::fs` through the path, with a check before the open. It is
//! best-effort, not race-free: a symlink swapped in between the check and the open is not caught, and there are
//! no owner or mode checks. Session files inherit the directory's ACL.

use std::fs::{self, File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};

use super::OpenHow;
use crate::error::StoreError;

/// The session directory.
pub(super) struct Root {
    path: PathBuf,
}

impl Root {
    /// Creates `path` when it is missing and refuses a symlink or a non-directory.
    pub(super) fn open(path: &Path) -> Result<Self, StoreError> {
        if fs::symlink_metadata(path).is_err() {
            fs::create_dir_all(path).map_err(|e| StoreError::io("create the root", path, e))?;
        }
        let meta =
            fs::symlink_metadata(path).map_err(|e| StoreError::io("inspect the root", path, e))?;
        if !meta.file_type().is_dir() {
            return Err(StoreError::unsafe_path(
                path,
                "the root is not a real directory",
            ));
        }
        Ok(Self {
            path: path.to_owned(),
        })
    }

    pub(super) fn path(&self) -> &Path {
        &self.path
    }

    pub(super) fn file_path(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }

    /// Opens `name` under the root, after refusing a symlink or a file that is not regular.
    pub(super) fn open_file(&self, name: &str, how: OpenHow) -> Result<File, StoreError> {
        let path = self.file_path(name);
        match fs::symlink_metadata(&path) {
            Ok(meta) if meta.file_type().is_symlink() => {
                return Err(StoreError::unsafe_path(&path, "it is a symbolic link"));
            }
            Ok(meta) if !meta.file_type().is_file() => {
                return Err(StoreError::unsafe_path(&path, "it is not a regular file"));
            }
            _ => {}
        }
        let mut options = OpenOptions::new();
        match how {
            OpenHow::Read => options.read(true),
            OpenHow::Append => options.append(true).create(true),
            OpenHow::CreateNew => options.write(true).create_new(true),
            OpenHow::Lock => options.read(true).write(true).create(true),
        };
        options
            .open(&path)
            .map_err(|e| StoreError::io("open", &path, e))
    }

    pub(super) fn rename(&self, from: &str, to: &str) -> Result<(), StoreError> {
        fs::rename(self.file_path(from), self.file_path(to))
            .map_err(|e| StoreError::io("rename", self.file_path(to), e))
    }

    /// Removes `name`; a missing file is fine.
    pub(super) fn remove(&self, name: &str) -> Result<(), StoreError> {
        match fs::remove_file(self.file_path(name)) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(StoreError::io("remove", self.file_path(name), e)),
        }
    }

    /// A directory cannot be synced portably; the rename is the commit point.
    #[allow(clippy::unused_self)]
    pub(super) fn sync_dir(&self) -> Result<(), StoreError> {
        Ok(())
    }

    /// The names in the root.
    pub(super) fn names(&self) -> Result<Vec<String>, StoreError> {
        let entries =
            fs::read_dir(&self.path).map_err(|e| StoreError::io("list the root", &self.path, e))?;
        let mut names = Vec::new();
        for entry in entries {
            let entry = entry.map_err(|e| StoreError::io("list the root", &self.path, e))?;
            if let Ok(name) = entry.file_name().into_string() {
                names.push(name);
            }
        }
        Ok(names)
    }
}
