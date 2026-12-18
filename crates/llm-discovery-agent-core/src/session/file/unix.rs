//! The unix root (D47, D106): one directory fd, checked once, and every file opened relative to it with
//! `openat`, `O_NOFOLLOW | O_CLOEXEC` and mode 0600, then `fstat`ed.

use std::fs::{DirBuilder, File};
use std::io;
use std::os::fd::OwnedFd;
use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};

use rustix::fs::{AtFlags, Dir, FileType, Mode, OFlags};
use rustix::io::Errno;

use super::OpenHow;
use crate::error::StoreError;

/// The checked session directory.
pub(super) struct Root {
    path: PathBuf,
    dir: OwnedFd,
}

fn euid() -> u32 {
    rustix::process::geteuid().as_raw()
}

fn io_error(error: Errno) -> io::Error {
    io::Error::from(error)
}

fn is_symlink_refusal(error: Errno) -> bool {
    // O_NOFOLLOW on a symlink: ELOOP on Linux and macOS, EMLINK on the BSDs.
    error == Errno::LOOP || error == Errno::MLINK
}

impl Root {
    /// Creates `path` with mode 0700 when it is missing, opens it without following a symlink, and checks it:
    /// a directory owned by the effective user that neither the group nor the world can write.
    pub(super) fn open(path: &Path) -> Result<Self, StoreError> {
        let flags = OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC;
        let mut opened = rustix::fs::open(path, flags, Mode::empty());
        if matches!(opened, Err(Errno::NOENT)) {
            DirBuilder::new()
                .recursive(true)
                .mode(0o700)
                .create(path)
                .map_err(|e| StoreError::io("create the root", path, e))?;
            opened = rustix::fs::open(path, flags, Mode::empty());
        }
        let dir = opened.map_err(|e| {
            if is_symlink_refusal(e) || e == Errno::NOTDIR {
                StoreError::unsafe_path(path, "the root is not a real directory")
            } else {
                StoreError::io("open the root", path, io_error(e))
            }
        })?;
        let stat = rustix::fs::fstat(&dir)
            .map_err(|e| StoreError::io("inspect the root", path, io_error(e)))?;
        if stat.st_uid != euid() {
            return Err(StoreError::unsafe_path(
                path,
                "the root belongs to another user",
            ));
        }
        if stat.st_mode & 0o022 != 0 {
            return Err(StoreError::unsafe_path(
                path,
                "the root is writable by its group or by everyone",
            ));
        }
        Ok(Self {
            path: path.to_owned(),
            dir,
        })
    }

    pub(super) fn path(&self) -> &Path {
        &self.path
    }

    pub(super) fn file_path(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }

    /// Opens `name` under the root and checks the open file.
    pub(super) fn open_file(&self, name: &str, how: OpenHow) -> Result<File, StoreError> {
        let path = self.file_path(name);
        let flags = OFlags::CLOEXEC
            | OFlags::NOFOLLOW
            // so that a FIFO cannot block the open; a regular file is unaffected
            | OFlags::NONBLOCK
            | match how {
                OpenHow::Read => OFlags::RDONLY,
                OpenHow::Append => OFlags::WRONLY | OFlags::APPEND | OFlags::CREATE,
                OpenHow::CreateNew => OFlags::WRONLY | OFlags::CREATE | OFlags::EXCL,
                OpenHow::Lock => OFlags::RDWR | OFlags::CREATE,
            };
        let fd =
            rustix::fs::openat(&self.dir, name, flags, Mode::RUSR | Mode::WUSR).map_err(|e| {
                if is_symlink_refusal(e) {
                    StoreError::unsafe_path(&path, "it is a symbolic link")
                } else {
                    StoreError::io("open", &path, io_error(e))
                }
            })?;
        let stat =
            rustix::fs::fstat(&fd).map_err(|e| StoreError::io("inspect", &path, io_error(e)))?;
        if FileType::from_raw_mode(stat.st_mode) != FileType::RegularFile {
            return Err(StoreError::unsafe_path(&path, "it is not a regular file"));
        }
        if stat.st_uid != euid() {
            return Err(StoreError::unsafe_path(&path, "it belongs to another user"));
        }
        if stat.st_mode & 0o077 != 0 {
            return Err(StoreError::unsafe_path(
                &path,
                "its group or world can read or write it",
            ));
        }
        if stat.st_nlink != 1 {
            return Err(StoreError::unsafe_path(&path, "it has more than one link"));
        }
        Ok(File::from(fd))
    }

    pub(super) fn rename(&self, from: &str, to: &str) -> Result<(), StoreError> {
        rustix::fs::renameat(&self.dir, from, &self.dir, to)
            .map_err(|e| StoreError::io("rename", self.file_path(to), io_error(e)))
    }

    /// Unlinks `name`; a missing file is fine.
    pub(super) fn remove(&self, name: &str) -> Result<(), StoreError> {
        match rustix::fs::unlinkat(&self.dir, name, AtFlags::empty()) {
            Ok(()) | Err(Errno::NOENT) => Ok(()),
            Err(e) => Err(StoreError::io("remove", self.file_path(name), io_error(e))),
        }
    }

    pub(super) fn sync_dir(&self) -> Result<(), StoreError> {
        rustix::fs::fsync(&self.dir)
            .map_err(|e| StoreError::io("sync the root", &self.path, io_error(e)))
    }

    /// The names in the root.
    pub(super) fn names(&self) -> Result<Vec<String>, StoreError> {
        let fail = |e: Errno| StoreError::io("list the root", &self.path, io_error(e));
        let dir = Dir::read_from(&self.dir).map_err(fail)?;
        let mut names = Vec::new();
        for entry in dir {
            let entry = entry.map_err(fail)?;
            if let Ok(name) = entry.file_name().to_str()
                && name != "."
                && name != ".."
            {
                names.push(name.to_owned());
            }
        }
        Ok(names)
    }
}
