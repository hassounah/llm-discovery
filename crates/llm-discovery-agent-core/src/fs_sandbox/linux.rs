//! Linux and Android: `openat2` with `BENEATH | NO_SYMLINKS | NO_MAGICLINKS`, the `fstatfs` magic numbers and
//! the post-open real path from `/proc/self/fd`. Owner of the body: step 4 (a write adds `renameat_with` in
//! step 5).
//!
//! There is never a path-based fallback: when `openat2` is not usable the caller walks the path on held fds.
//! The latch below is process-wide and only production code writes it (B-M7).

use std::ffi::OsString;
use std::io;
use std::os::fd::{AsRawFd, BorrowedFd, OwnedFd};
use std::os::unix::ffi::OsStringExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU8, Ordering};

use rustix::fs::{Mode, OFlags, RenameFlags, ResolveFlags};
use rustix::io::Errno;

use super::error::SandboxErrorKind;
use super::unix::{Beneath, Fail};

/// What a file may be opened with as an intermediate directory of a walk: `O_PATH` needs only `x` on the
/// directory, as `openat2` does (S-M4, H71).
pub(super) const INTERMEDIATE: OFlags = OFlags::PATH;

/// The latch value before the first call.
const UNKNOWN: u8 = 0;
/// `openat2` works.
const AVAILABLE: u8 = 1;
/// `openat2` is blocked (an old kernel, seccomp, an LSM); every open walks.
const UNAVAILABLE: u8 = 2;

static OPENAT2: AtomicU8 = AtomicU8::new(UNKNOWN);

/// What an `openat2` failure means (S-M4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Action {
    /// A refusal of this kind.
    Map(SandboxErrorKind),
    /// Try once more, then walk.
    Retry,
    /// The syscall is not usable: set the latch, then walk.
    Latch,
    /// An operating-system error.
    Io,
}

/// The errno map of `openat2`, as a pure function so that a table test pins it.
pub(super) fn openat2_errno(errno: Errno) -> Action {
    match errno {
        // `EXDEV`: an escape cannot happen with no `..`, so it is a link.
        Errno::LOOP | Errno::XDEV => Action::Map(SandboxErrorKind::Symlink),
        Errno::NOTDIR => Action::Map(SandboxErrorKind::NotADirectory),
        Errno::NOENT => Action::Map(SandboxErrorKind::NotFound),
        // A socket cannot be opened for reading.
        Errno::NXIO => Action::Map(SandboxErrorKind::NotRegular),
        Errno::AGAIN => Action::Retry,
        Errno::NOSYS | Errno::PERM | Errno::INVAL | Errno::TOOBIG => Action::Latch,
        _ => Action::Io,
    }
}

/// Whether the latch says `openat2` is blocked.
pub(super) fn openat2_blocked() -> bool {
    OPENAT2.load(Ordering::Relaxed) == UNAVAILABLE
}

/// One `openat2` call on `rel` below `dir`, with `flags`.
pub(super) fn open_beneath(dir: BorrowedFd<'_>, rel: &str, flags: OFlags) -> Beneath {
    if openat2_blocked() {
        return Beneath::Walk;
    }
    let resolve = ResolveFlags::BENEATH | ResolveFlags::NO_SYMLINKS | ResolveFlags::NO_MAGICLINKS;
    for attempt in 0..2 {
        match rustix::fs::openat2(dir, rel, flags | OFlags::CLOEXEC, Mode::empty(), resolve) {
            Ok(fd) => {
                OPENAT2.store(AVAILABLE, Ordering::Relaxed);
                return Beneath::Opened(fd);
            }
            Err(errno) => match openat2_errno(errno) {
                Action::Map(kind) => return Beneath::Failed(Fail::Kind(kind)),
                Action::Retry if attempt == 0 => {}
                Action::Retry => return Beneath::Walk,
                Action::Latch => {
                    OPENAT2.store(UNAVAILABLE, Ordering::Relaxed);
                    return Beneath::Walk;
                }
                Action::Io => return Beneath::Failed(Fail::Io(io::Error::from(errno))),
            },
        }
    }
    Beneath::Walk
}

/// Renames `from` below `from_dir` to `to` below `to_dir`, and fails with `EEXIST` when `to` exists (S-M1, D158,
/// D402). The two dirs are one for a write.
pub(super) fn rename_noreplace_at(
    from_dir: BorrowedFd<'_>,
    from: &str,
    to_dir: BorrowedFd<'_>,
    to: &str,
) -> Result<(), Errno> {
    rustix::fs::renameat_with(from_dir, from, to_dir, to, RenameFlags::NOREPLACE)
}

/// The kernel and device file systems that are never readable (S-H4), by `f_type` magic number.
pub(super) const SPECIAL_MAGIC: [i128; 25] = [
    0x9fa0,      // proc
    0x6265_6572, // sysfs
    0x6462_6720, // debugfs
    0x7472_6163, // tracefs
    0x7363_6673, // securityfs
    0x0027_e0eb, // cgroup
    0x6367_7270, // cgroup2
    0xcafe_4a11, // bpf
    0x6265_6570, // configfs
    0xde5e_81e4, // efivarfs
    0x6165_676c, // pstore
    0x6573_5543, // fusectl
    0x4249_4e4d, // binfmt_misc
    0xf97c_ff8c, // selinuxfs
    0x4341_5d53, // smackfs
    0x6e66_7364, // nfsd
    0x6759_6969, // rpc_pipefs
    0x0187,      // autofs
    0x0765_5821, // resctrl
    0xabba_1974, // xenfs
    0x6e73_6673, // nsfs
    0x9584_58f6, // hugetlbfs
    0x6c6f_6f70, // binderfs
    0x1cd1,      // devpts
    0x1980_0202, // mqueue
];

/// Whether the `f_type` of an `fstatfs` is one of [`SPECIAL_MAGIC`]. `f_type` is a signed 32-bit number on some
/// targets, so a magic with bit 31 set arrives negative: only the low 32 bits are compared.
pub(super) fn is_special_magic(f_type: i128) -> bool {
    SPECIAL_MAGIC.contains(&(f_type & 0xffff_ffff))
}

/// Whether `fd` is on a kernel or device file system.
pub(super) fn is_special_fs(fd: BorrowedFd<'_>) -> io::Result<bool> {
    let stat = rustix::fs::fstatfs(fd)?;
    Ok(is_special_magic(i128::from(stat.f_type)))
}

/// The real path of the open file `fd`, from `/proc/self/fd/<n>`. `None` when `/proc` is not mounted or the
/// link cannot be read: on unix that passes (defence in depth; the fd walk is the authority).
pub(super) fn real_path(fd: &OwnedFd) -> Option<PathBuf> {
    let link = format!("/proc/self/fd/{}", fd.as_raw_fd());
    let target = rustix::fs::readlink(&link, Vec::new()).ok()?;
    Some(PathBuf::from(OsString::from_vec(target.into_bytes())))
}
