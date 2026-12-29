//! Unit tests of the unix resolver (`unix.rs`, `linux.rs`, `apple.rs`). Steps 4 to 6 fill this file.
//!
//! Step 4: the pinned dir, `openat2` and the walk, the final open, the file-system check, the post-open real
//! path, and the resolver counters. Every scenario runs twice, once as the platform opens (`openat2` on Linux)
//! and once with the walk forced, and the two must agree (H63). The tests use `Rest::for_test`, which skips the
//! deny check, so they show what the resolver itself refuses.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::fs;
use std::io;
use std::os::fd::AsFd;
use std::os::unix::ffi::{OsStrExt, OsStringExt};
use std::os::unix::fs::{MetadataExt, PermissionsExt, symlink};
use std::os::unix::net::UnixListener;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use rustix::io::Errno;
use tempfile::TempDir;

use super::super::canonical::{CanonicalDir, counter};
use super::super::deny::ProtectedSet;
use super::super::error::{DenyKind, Op, SandboxErrorKind as K};
use super::super::permit::Rest;
use super::super::unix::{
    self, Commit, ForceChownPerm, ForceCommit, ForceDirSync, ForceNameMax, ForceSpecial,
    ForceStatErr, ForceWalk, Point, RaceHook, RealPathOverride, check_target, fsync_is_best_effort,
    link_unsupported, noreplace_unsupported, open_refused_for_type, over_bound, real_matches,
    resolve, temp_name,
};
use super::super::{
    DirEntry, EntryKind, Expect, How, MAX_COMPONENT_BYTES, MAX_DISPLAY_BYTES, MAX_NEW_DIRS,
    Resolved, SandboxDir, SandboxError, WriteOptions, WriteOutcome, WriteReport, is_temp_name,
};

/// A temp dir (canonical) with a canonical base dir `root` inside it, and `outside` next to it holding a marker.
struct Fx {
    _tmp: TempDir,
    top: PathBuf,
    root: PathBuf,
    outside: PathBuf,
    base: CanonicalDir,
}

const MARKER: &[u8] = b"OUTSIDE-SECRET";

impl Fx {
    fn new() -> Self {
        let tmp = tempfile::tempdir().unwrap();
        let top = fs::canonicalize(tmp.path()).unwrap();
        let root = top.join("root");
        let outside = top.join("outside");
        fs::create_dir(&root).unwrap();
        fs::create_dir(&outside).unwrap();
        fs::write(outside.join("SECRET"), MARKER).unwrap();
        let base = CanonicalDir::new(&root).unwrap();
        Self {
            _tmp: tmp,
            top,
            root,
            outside,
            base,
        }
    }

    fn write(&self, rel: &str, bytes: &[u8]) {
        let path = self.root.join(rel);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, bytes).unwrap();
    }
}

fn rest(parts: &[&str]) -> Rest {
    Rest::for_test(parts.iter().map(|p| (*p).to_owned()).collect(), Op::Open)
}

/// What a resolve gave, reduced to something two runs can be compared on.
#[derive(Debug, PartialEq, Eq)]
enum Got {
    File(Vec<u8>),
    Dir { relative: String, depth: usize },
    Parent,
    Refused(K),
}

fn reduce(result: Result<Resolved, super::super::SandboxError>) -> Got {
    match result {
        Ok(Resolved::File(mut file)) => Got::File(file.read_capped(1 << 20).unwrap().bytes),
        Ok(Resolved::Dir(dir)) => Got::Dir {
            relative: dir.relative_display().to_owned(),
            depth: dir.depth(),
        },
        Ok(Resolved::Parent) => Got::Parent,
        Err(error) => Got::Refused(error.kind()),
    }
}

/// Resolves twice, as the platform opens and with the walk forced, and asserts that the answers agree (H63).
fn both(base: &CanonicalDir, parts: &[&str], how: How) -> Got {
    let natural = reduce(resolve(base, &rest(parts), how));
    let walked = {
        let _walk = ForceWalk::on();
        reduce(resolve(base, &rest(parts), how))
    };
    assert_eq!(
        natural, walked,
        "{parts:?} {how:?}: openat2 and the walk differ"
    );
    natural
}

fn read(fx: &Fx, parts: &[&str]) -> Got {
    both(&fx.base, parts, How::Read)
}

fn dir(fx: &Fx, parts: &[&str]) -> Got {
    both(&fx.base, parts, How::Dir)
}

fn parent(create_dirs: bool) -> How {
    How::WriteParent {
        create_dirs,
        grant_new_dirs: None,
    }
}

#[test]
fn a_regular_file_is_read_by_both_resolvers() {
    let fx = Fx::new();
    fx.write("a/b/f.txt", b"hello");
    assert_eq!(
        read(&fx, &["a", "b", "f.txt"]),
        Got::File(b"hello".to_vec())
    );
    fx.write("top.txt", b"top");
    assert_eq!(read(&fx, &["top.txt"]), Got::File(b"top".to_vec()));
}

#[test]
fn the_file_reports_its_entry_relative_path_size_and_stamp() {
    let fx = Fx::new();
    fx.write("a/f.txt", b"12345");
    let Resolved::File(file) = resolve(&fx.base, &rest(&["a", "f.txt"]), How::Read).unwrap() else {
        panic!("not a file");
    };
    assert_eq!(file.relative_display(), "a/f.txt");
    assert_eq!(file.size(), 5);
    assert!(file.base().same_identity(&fx.base));
    let first = file.stamp();
    fs::write(fx.root.join("a/f.txt"), b"123456789").unwrap();
    let Resolved::File(again) = resolve(&fx.base, &rest(&["a", "f.txt"]), How::Read).unwrap()
    else {
        panic!("not a file");
    };
    assert_ne!(first, again.stamp(), "a changed file must have a new stamp");
}

#[test]
fn h58_the_cap_reads_one_byte_past_it() {
    let fx = Fx::new();
    fx.write("big.bin", &vec![7u8; 10 * 1024]);
    let open = || match resolve(&fx.base, &rest(&["big.bin"]), How::Read).unwrap() {
        Resolved::File(file) => file,
        other => panic!("{other:?}"),
    };
    let capped = open().read_capped(4096).unwrap();
    assert_eq!((capped.bytes.len(), capped.truncated), (4096, true));
    fx.write("exact.bin", &vec![1u8; 4096]);
    let Resolved::File(mut exact) = resolve(&fx.base, &rest(&["exact.bin"]), How::Read).unwrap()
    else {
        panic!("not a file");
    };
    let read = exact.read_capped(4096).unwrap();
    assert_eq!((read.bytes.len(), read.truncated), (4096, false));
    let all = open().read_capped(usize::MAX).unwrap();
    assert_eq!((all.bytes.len(), all.truncated), (10 * 1024, false));
}

#[test]
fn missing_names_and_files_in_the_middle_are_refused_alike() {
    let fx = Fx::new();
    fx.write("a/f.txt", b"x");
    assert_eq!(read(&fx, &["nope"]), Got::Refused(K::NotFound));
    assert_eq!(read(&fx, &["a", "nope"]), Got::Refused(K::NotFound));
    assert_eq!(read(&fx, &["nope", "f"]), Got::Refused(K::NotFound));
    assert_eq!(
        read(&fx, &["a", "f.txt", "x"]),
        Got::Refused(K::NotADirectory)
    );
    assert_eq!(dir(&fx, &["a", "f.txt"]), Got::Refused(K::NotADirectory));
    assert_eq!(dir(&fx, &["nope"]), Got::Refused(K::NotFound));
}

#[test]
fn h45_a_link_as_a_middle_component_is_a_symlink_and_nothing_is_read() {
    let fx = Fx::new();
    symlink(&fx.outside, fx.root.join("link")).unwrap();
    assert_eq!(read(&fx, &["link", "SECRET"]), Got::Refused(K::Symlink));
    assert_eq!(dir(&fx, &["link"]), Got::Refused(K::Symlink));
    assert_eq!(
        both(&fx.base, &["link", "x"], parent(false)),
        Got::Refused(K::Symlink)
    );
    // Nested: a link below a real dir.
    fs::create_dir(fx.root.join("d")).unwrap();
    symlink(&fx.outside, fx.root.join("d/link")).unwrap();
    assert_eq!(
        read(&fx, &["d", "link", "SECRET"]),
        Got::Refused(K::Symlink)
    );
}

#[test]
fn h46_a_link_as_the_final_component_is_a_symlink() {
    let fx = Fx::new();
    fs::create_dir(fx.root.join("dir")).unwrap();
    symlink(fx.outside.join("SECRET"), fx.root.join("dir/link")).unwrap();
    symlink("/etc/passwd", fx.root.join("passwd")).unwrap();
    symlink("missing-target", fx.root.join("dangling")).unwrap();
    symlink(&fx.outside, fx.root.join("dirlink")).unwrap();
    assert_eq!(read(&fx, &["dir", "link"]), Got::Refused(K::Symlink));
    assert_eq!(read(&fx, &["passwd"]), Got::Refused(K::Symlink));
    assert_eq!(read(&fx, &["dangling"]), Got::Refused(K::Symlink));
    assert_eq!(dir(&fx, &["dirlink"]), Got::Refused(K::Symlink));
}

#[test]
fn h54_a_dir_swapped_for_a_link_after_the_check_is_refused() {
    let fx = Fx::new();
    fx.write("a/f", b"inside");
    assert_eq!(read(&fx, &["a", "f"]), Got::File(b"inside".to_vec()));
    // The check saw a real dir; now it is a link to the outside dir that holds the same name.
    fs::write(fx.outside.join("f"), MARKER).unwrap();
    fs::rename(fx.root.join("a"), fx.root.join("a.old")).unwrap();
    symlink(&fx.outside, fx.root.join("a")).unwrap();
    assert_eq!(read(&fx, &["a", "f"]), Got::Refused(K::Symlink));
}

#[test]
fn h56_a_replaced_base_dir_is_root_changed() {
    let fx = Fx::new();
    fx.write("f", b"x");
    fs::rename(&fx.root, fx.top.join("root.old")).unwrap();
    fs::create_dir(&fx.root).unwrap();
    fs::write(fx.root.join("f"), b"impostor").unwrap();
    assert_eq!(read(&fx, &["f"]), Got::Refused(K::RootChanged));
    assert_eq!(dir(&fx, &[]), Got::Refused(K::RootChanged));
    assert_eq!(
        both(&fx.base, &["f"], parent(false)),
        Got::Refused(K::RootChanged)
    );
}

#[test]
fn h57_a_base_dir_turned_into_a_link_is_root_changed() {
    let fx = Fx::new();
    fx.write("f", b"x");
    let old = fx.top.join("root.old");
    fs::rename(&fx.root, &old).unwrap();
    symlink(&old, &fx.root).unwrap();
    assert_eq!(read(&fx, &["f"]), Got::Refused(K::RootChanged));
    // The base is gone altogether.
    fs::remove_file(&fx.root).unwrap();
    assert_eq!(read(&fx, &["f"]), Got::Refused(K::RootChanged));
    // The base is a file now.
    fs::write(&fx.root, b"file").unwrap();
    assert_eq!(read(&fx, &["f"]), Got::Refused(K::RootChanged));
}

#[test]
fn a_directory_is_not_a_regular_file_and_a_file_is_not_a_directory() {
    let fx = Fx::new();
    fx.write("d/f", b"x");
    assert_eq!(read(&fx, &["d"]), Got::Refused(K::NotRegular));
    assert_eq!(read(&fx, &[]), Got::Refused(K::NotRegular));
    assert_eq!(
        both(&fx.base, &[], parent(false)),
        Got::Refused(K::NotRegular)
    );
}

#[test]
fn a_fifo_is_not_regular_and_does_not_hang() {
    let fx = Fx::new();
    let fifo = fx.root.join("pipe");
    let made = Command::new("mkfifo").arg(&fifo).status();
    if !made.is_ok_and(|status| status.success()) {
        return;
    }
    // `NONBLOCK` means the open returns at once; the type check then refuses it.
    assert_eq!(read(&fx, &["pipe"]), Got::Refused(K::NotRegular));
}

#[test]
fn h50_a_socket_is_not_regular() {
    let fx = Fx::new();
    let _listener = UnixListener::bind(fx.root.join("sock")).unwrap();
    assert_eq!(read(&fx, &["sock"]), Got::Refused(K::NotRegular));
}

#[test]
fn a_component_that_is_not_one_plain_name_is_refused_before_any_open() {
    let fx = Fx::new();
    fx.write("a/f", b"x");
    fs::write(fx.top.join("up"), b"above the base").unwrap();
    for parts in [
        &["..", "up"][..],
        &["a", "..", "a", "f"],
        &["a", ".", "f"],
        &["a", "", "f"],
        &["a/f"],
        &["a\0b"],
        &[".."],
    ] {
        assert_eq!(read(&fx, parts), Got::Refused(K::Internal), "{parts:?}");
        assert_eq!(dir(&fx, parts), Got::Refused(K::Internal), "{parts:?}");
        assert_eq!(
            both(&fx.base, parts, parent(false)),
            Got::Refused(K::Internal),
            "{parts:?}"
        );
    }
    // The walk functions refuse it too, when a race test calls them directly.
    let pinned = fs::File::open(&fx.root).unwrap();
    let bad = ["..".to_owned(), "up".to_owned()];
    assert!(matches!(
        unix::walk_read(pinned.as_fd(), &bad),
        Err(unix::Fail::Kind(K::Internal))
    ));
    assert!(matches!(
        unix::walk_dir(pinned.as_fd(), &bad),
        Err(unix::Fail::Kind(K::Internal))
    ));
    assert!(matches!(
        unix::walk_parent(pinned.as_fd(), &bad),
        Err(unix::Fail::Kind(K::Internal))
    ));
}

#[test]
fn a_read_file_is_not_left_nonblocking() {
    let fx = Fx::new();
    fx.write("f", b"x");
    let Resolved::File(file) = resolve(&fx.base, &rest(&["f"]), How::Read).unwrap() else {
        panic!("not a file");
    };
    let flags = rustix::fs::fcntl_getfl(&file.file).unwrap();
    assert!(!flags.contains(rustix::fs::OFlags::NONBLOCK));
}

#[test]
fn h42_a_device_is_not_regular_even_with_the_deny_bypassed() {
    let Ok(dev) = CanonicalDir::new("/dev") else {
        return;
    };
    if !Path::new("/dev/null").exists() {
        return;
    }
    assert_eq!(
        both(&dev, &["null"], How::Read),
        Got::Refused(K::NotRegular)
    );
}

#[cfg(any(target_os = "linux", target_os = "android"))]
#[test]
fn h43_a_proc_file_is_a_special_file_system_with_the_deny_bypassed() {
    if !Path::new("/proc/self/environ").exists() {
        return;
    }
    let Ok(base) = CanonicalDir::new("/proc/self") else {
        return;
    };
    assert_eq!(
        both(&base, &["environ"], How::Read),
        Got::Refused(K::SpecialFilesystem)
    );
    assert_eq!(
        both(&base, &["fd"], How::Dir),
        Got::Refused(K::SpecialFilesystem)
    );
}

#[cfg(any(target_os = "linux", target_os = "android"))]
#[test]
fn h71_a_dir_with_only_the_search_bit_is_traversed_by_both_resolvers() {
    let fx = Fx::new();
    fx.write("a/f", b"through");
    let a = fx.root.join("a");
    fs::set_permissions(&a, fs::Permissions::from_mode(0o711)).unwrap();
    let got = read(&fx, &["a", "f"]);
    fs::set_permissions(&a, fs::Permissions::from_mode(0o755)).unwrap();
    assert_eq!(got, Got::File(b"through".to_vec()));
}

#[test]
fn a_directory_is_opened_with_its_relative_path_and_depth() {
    let fx = Fx::new();
    fx.write("a/b/f", b"x");
    assert_eq!(
        dir(&fx, &["a", "b"]),
        Got::Dir {
            relative: "a/b".to_owned(),
            depth: 2
        }
    );
    // Zero components below the entry is the entry itself.
    assert_eq!(
        dir(&fx, &[]),
        Got::Dir {
            relative: String::new(),
            depth: 0
        }
    );
    let Resolved::Dir(listing_dir) = resolve(&fx.base, &rest(&["a"]), How::Dir).unwrap() else {
        panic!("not a dir");
    };
    assert!(listing_dir.base().same_identity(&fx.base));
}

#[test]
fn a_hidden_character_in_the_relative_path_is_escaped() {
    let fx = Fx::new();
    let name = "a\u{202e}b";
    fx.write(&format!("{name}/f"), b"x");
    let Resolved::Dir(found) = resolve(&fx.base, &rest(&[name]), How::Dir).unwrap() else {
        panic!("not a dir");
    };
    assert_eq!(found.relative_display(), "a\\u{202E}b");
    // 60 characters of 3 bytes fit a file name, and escape to 480 bytes, which the display cap cuts.
    let long = "\u{200b}".repeat(60);
    fx.write(&format!("{long}/f"), b"x");
    let Resolved::Dir(found) = resolve(&fx.base, &rest(&[&long]), How::Dir).unwrap() else {
        panic!("not a dir");
    };
    assert!(found.relative_display().len() <= MAX_DISPLAY_BYTES);
}

#[test]
fn the_write_parent_is_the_dir_that_holds_the_target() {
    let fx = Fx::new();
    fx.write("a/exists", b"x");
    assert_eq!(
        both(&fx.base, &["a", "new.txt"], parent(false)),
        Got::Parent
    );
    assert_eq!(both(&fx.base, &["a", "exists"], parent(false)), Got::Parent);
    // A target at the top of the entry has the entry as its parent.
    assert_eq!(both(&fx.base, &["new.txt"], parent(false)), Got::Parent);
    assert_eq!(
        both(&fx.base, &["missing", "new.txt"], parent(false)),
        Got::Refused(K::NotFound)
    );
    assert_eq!(
        both(&fx.base, &["a", "exists", "x"], parent(false)),
        Got::Refused(K::NotADirectory)
    );
}

#[test]
fn h80b_the_post_open_real_path_deny_refuses_a_protected_dir() {
    if !Path::new("/proc/self/fd").exists() && !cfg!(target_vendor = "apple") {
        return;
    }
    let fx = Fx::new();
    fx.write("cfg/secret.txt", b"settings");
    fx.write("ok/f", b"fine");
    let mut protected_dir: Vec<String> = fx
        .base
        .components()
        .into_iter()
        .map(str::to_owned)
        .collect();
    protected_dir.push("cfg".to_owned());
    let set = Arc::new(ProtectedSet::new([protected_dir]));
    // The lexical deny passed (the dummy `full`), as when a link or an alias hid the protected name.
    let permit = |parts: &[&str], op| {
        // `full` is a dummy head plus the rest, as `Rest::mint` requires the rest to be the tail of `full`.
        let mut full = vec!["unrelated"];
        full.extend(parts);
        Rest::mint(
            &full,
            parts.iter().map(|p| (*p).to_owned()).collect(),
            op,
            Arc::clone(&set),
        )
        .unwrap()
    };
    let denied = resolve(
        &fx.base,
        &permit(&["cfg", "secret.txt"], Op::Open),
        How::Read,
    )
    .unwrap_err();
    assert_eq!(denied.kind(), K::Denied(DenyKind::Protected));
    let denied_dir = resolve(&fx.base, &permit(&["cfg"], Op::Open), How::Dir).unwrap_err();
    assert_eq!(denied_dir.kind(), K::Denied(DenyKind::Protected));
    // A write into the protected dir is refused on its parent.
    let write = permit(&["cfg", "x"], Op::Write);
    let denied_write = resolve(&fx.base, &write, parent(false)).unwrap_err();
    assert_eq!(denied_write.kind(), K::Denied(DenyKind::Protected));
    // An unprotected sibling opens.
    assert!(resolve(&fx.base, &permit(&["ok", "f"], Op::Open), How::Read).is_ok());
}

/// The post-open real path, with what the kernel would say replaced: an alias, an unreadable link, the order of
/// the alias and deny checks, and a file that was unlinked after the open (H80, D154).
#[test]
fn the_real_path_check_covers_alias_unreadable_order_and_deleted() {
    let fx = Fx::new();
    fx.write("f", b"inside");
    // A real path that is not the base plus the rest is an alias.
    {
        let _real = RealPathOverride::set(Some(fx.outside.join("SECRET")));
        assert_eq!(read(&fx, &["f"]), Got::Refused(K::Alias));
        assert_eq!(dir(&fx, &[]), Got::Refused(K::Alias));
        assert_eq!(
            both(&fx.base, &["f"], parent(false)),
            Got::Refused(K::Alias)
        );
    }
    // A real path that cannot be read passes.
    {
        let _real = RealPathOverride::set(None);
        assert_eq!(read(&fx, &["f"]), Got::File(b"inside".to_vec()));
    }
    // A real path that is not UTF-8 is an alias.
    {
        let bytes = std::ffi::OsString::from_vec(vec![b'/', 0xff]);
        let _real = RealPathOverride::set(Some(PathBuf::from(bytes)));
        assert_eq!(read(&fx, &["f"]), Got::Refused(K::Alias));
    }
    // The comparator runs before the deny: a mismatch whose target is protected is an `Alias`, with no rule named.
    {
        let target = fx.outside.join("SECRET");
        let protected: Vec<String> = fx
            .outside
            .to_str()
            .unwrap()
            .split('/')
            .filter(|c| !c.is_empty())
            .map(str::to_owned)
            .collect();
        let set = Arc::new(ProtectedSet::new([protected]));
        let permit = Rest::mint(&["unrelated", "f"], vec!["f".to_owned()], Op::Open, set).unwrap();
        let _real = RealPathOverride::set(Some(target));
        let error = resolve(&fx.base, &permit, How::Read).unwrap_err();
        assert_eq!(error.kind(), K::Alias);
    }
    // A match that is protected is still denied.
    {
        let protected: Vec<String> = fx
            .root
            .to_str()
            .unwrap()
            .split('/')
            .filter(|c| !c.is_empty())
            .map(str::to_owned)
            .collect();
        let set = Arc::new(ProtectedSet::new([protected]));
        let permit = Rest::mint(&["unrelated", "f"], vec!["f".to_owned()], Op::Open, set).unwrap();
        let _real = RealPathOverride::set(Some(fx.root.join("f")));
        let error = resolve(&fx.base, &permit, How::Read).unwrap_err();
        assert_eq!(error.kind(), K::Denied(DenyKind::Protected));
    }
    // A file unlinked after the open reads back as `<path> (deleted)`.
    {
        let _real = RealPathOverride::set(Some(fx.root.join("f (deleted)")));
        assert_eq!(read(&fx, &["f"]), Got::Refused(K::NotFound));
    }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
#[test]
fn d142_a_write_parent_on_a_special_file_system_is_refused() {
    let Ok(base) = CanonicalDir::new("/proc/self") else {
        return;
    };
    if !Path::new("/proc/self/fd").exists() {
        return;
    }
    assert_eq!(
        both(&base, &["fd", "x"], parent(false)),
        Got::Refused(K::SpecialFilesystem)
    );
}

#[test]
fn an_error_text_names_the_input_and_no_host_path() {
    let fx = Fx::new();
    let error = resolve(&fx.base, &rest(&["nope", "f"]), How::Read).unwrap_err();
    let text = error.to_string();
    assert!(text.starts_with("nope/f: "), "{text}");
    assert!(!text.contains(fx.top.to_str().unwrap()), "{text}");
}

#[test]
fn the_resolver_counters_record_the_entries() {
    let fx = Fx::new();
    fx.write("a/f", b"x");
    counter::reset();
    let _ = resolve(&fx.base, &rest(&["a", "f"]), How::Read).unwrap();
    let sites = counter::sites();
    assert_eq!(sites.first(), Some(&"resolve"));
    assert!(sites.contains(&"pin"), "{sites:?}");
    counter::reset();
    {
        let _walk = ForceWalk::on();
        let _ = resolve(&fx.base, &rest(&["a", "f"]), How::Read).unwrap();
        let _ = resolve(&fx.base, &rest(&["a"]), How::Dir).unwrap();
        let _ = resolve(&fx.base, &rest(&["a", "f"]), parent(false)).unwrap();
    }
    let sites = counter::sites();
    for want in ["walk_read", "walk_dir", "walk_parent"] {
        assert!(sites.contains(&want), "{want} missing from {sites:?}");
    }
}

#[test]
fn the_walk_functions_are_reachable_for_the_race_tests() {
    let fx = Fx::new();
    fx.write("a/f", b"x");
    let pinned = fs::File::open(&fx.root).unwrap();
    let rest_parts = ["a".to_owned(), "f".to_owned()];
    assert!(unix::walk_read(pinned.as_fd(), &rest_parts).is_ok());
    assert!(unix::walk_dir(pinned.as_fd(), &rest_parts[..1]).is_ok());
    let (_parent, name) = unix::walk_parent(pinned.as_fd(), &rest_parts).unwrap();
    assert_eq!(name, "f");
    assert!(matches!(
        unix::walk_parent(pinned.as_fd(), &[]),
        Err(unix::Fail::Kind(K::NotRegular))
    ));
}

#[test]
fn force_walk_is_scoped_to_its_guard() {
    let fx = Fx::new();
    fx.write("f", b"x");
    counter::reset();
    {
        let _walk = ForceWalk::on();
        let _ = resolve(&fx.base, &rest(&["f"]), How::Read).unwrap();
        assert!(counter::sites().contains(&"walk_read"));
    }
    fx.write("d/f", b"x");
    counter::reset();
    // (A file at the top of the base is always a single `openat` on the pinned dir, so it is a nested one here.)
    let _ = resolve(&fx.base, &rest(&["d", "f"]), How::Read).unwrap();
    // Off Linux the walk is the only resolver; on Linux `openat2` answers without a walk (unless it is blocked
    // by the host, in which case the walk runs in both and this still holds).
    if cfg!(any(target_os = "linux", target_os = "android"))
        && !counter::sites().contains(&"walk_read")
    {
        assert_eq!(counter::sites(), ["resolve", "pin"]);
    }
}

/// H80, the comparator: the real path equals the base plus the rest under the fold.
#[test]
fn h80_the_comparator_compares_component_wise() {
    let base = ["home", "u", "proj"];
    let below = vec!["src".to_owned(), "f.txt".to_owned()];
    assert!(real_matches(
        &["home", "u", "proj", "src", "f.txt"],
        &base,
        &below,
        false
    ));
    // A case variant differs exactly, and matches under the fold.
    assert!(!real_matches(
        &["home", "u", "proj", "src", "F.TXT"],
        &base,
        &below,
        false
    ));
    assert!(real_matches(
        &["home", "u", "proj", "src", "F.TXT"],
        &base,
        &below,
        true
    ));
    // NFD against NFC matches under the fold only.
    let nfd = vec!["cafe\u{301}".to_owned()];
    assert!(!real_matches(&["caf\u{e9}"], &[], &nfd, false));
    assert!(real_matches(&["caf\u{e9}"], &[], &nfd, true));
    // A different length, an extra or a missing component, and a different name are all mismatches.
    assert!(!real_matches(
        &["home", "u", "proj", "src"],
        &base,
        &below,
        true
    ));
    assert!(!real_matches(
        &["home", "u", "proj", "src", "f.txt", "x"],
        &base,
        &below,
        true
    ));
    assert!(!real_matches(
        &["home", "u", "other", "src", "f.txt"],
        &base,
        &below,
        true
    ));
    assert!(!real_matches(
        &["home", "u", "proj", "src", "g.txt"],
        &base,
        &below,
        true
    ));
    assert!(real_matches(&[], &[], &[], false));
}

// Step 6: the listing and the children of a dir.

/// The dir `parts` below the entry, as a `SandboxDir` (no protected dirs).
fn listing_dir(fx: &Fx, parts: &[&str]) -> SandboxDir {
    match resolve(&fx.base, &rest(parts), How::Dir).unwrap() {
        Resolved::Dir(dir) => dir,
        other => panic!("not a dir: {other:?}"),
    }
}

fn child_kind(dir: &SandboxDir, name: &str, how: How) -> K {
    unix::open_child(dir, name, how).unwrap_err().kind()
}

fn names(dir: &SandboxDir, limit: usize) -> Vec<String> {
    unix::entries(dir, limit)
        .unwrap()
        .entries
        .iter()
        .map(|e| e.display().to_owned())
        .collect()
}

/// W4 (B-M6): one name that cannot be looked at keeps its name in the listing, as `Other` with no size and
/// marked unreadable; the listing does not fail, and the other names are as before. The failure of the one
/// `lstat` is forced by a hook, for a real one needs a name that the kernel refuses and a dir that cannot be
/// reopened.
#[test]
fn w4_a_name_that_cannot_be_looked_at_is_listed_as_unreadable() {
    let fx = Fx::new();
    fx.write("d/a.txt", b"12345");
    fx.write("d/b.txt", b"12");
    let dir = listing_dir(&fx, &["d"]);
    for errno in [Errno::ACCESS, Errno::IO] {
        let _fail = ForceStatErr::on(b"a.txt", errno);
        let listing = unix::entries(&dir, 100).unwrap();
        assert!(!listing.truncated);
        assert_eq!(listing.entries.len(), 2, "{errno:?}");
        let bad = &listing.entries[0];
        assert_eq!(bad.name(), Some("a.txt"));
        assert!(bad.unreadable());
        assert_eq!(bad.kind(), EntryKind::Other);
        assert_eq!(bad.size(), 0);
        assert!(!bad.other_mount());
        assert!(bad.offer_to_model());
        // The name next to it is looked at as before.
        let good = &listing.entries[1];
        assert_eq!(good.name(), Some("b.txt"));
        assert!(!good.unreadable());
        assert_eq!((good.kind(), good.size()), (EntryKind::File, 2));
    }
    // A name that fails is still checked against the deny set: it is not offered.
    fx.write("d/.env", b"K=1");
    let _fail = ForceStatErr::on(b".env", Errno::ACCESS);
    let listing = unix::entries(&dir, 100).unwrap();
    let env = listing
        .entries
        .iter()
        .find(|entry| entry.name() == Some(".env"))
        .unwrap();
    assert!(env.unreadable());
    assert_eq!(env.denied(), Some(DenyKind::Secret));
    assert!(!env.offer_to_model());
}

/// W4 (B-M6): an error of the dir itself still fails the listing, and a name that is gone is still left out.
#[test]
fn w4_a_dir_that_cannot_be_read_still_fails_and_a_vanished_name_is_left_out() {
    if rustix::process::geteuid().is_root() {
        return;
    }
    let fx = Fx::new();
    fx.write("d/a.txt", b"1");
    let dir = listing_dir(&fx, &["d"]);
    let path = fx.root.join("d");
    fs::set_permissions(&path, fs::Permissions::from_mode(0o300)).unwrap();
    let failed = unix::entries(&dir, 100);
    fs::set_permissions(&path, fs::Permissions::from_mode(0o700)).unwrap();
    assert_eq!(failed.unwrap_err().kind(), K::Io);
    let _hook = RaceHook::on({
        let victim = fx.root.join("d/a.txt");
        move |point, _| {
            if point == Point::AfterNames {
                let _ = fs::remove_file(&victim);
            }
        }
    });
    assert!(names(&dir, 100).is_empty());
}

/// W4 (UX-M5): `offer_to_model` is false for a denied name, a temp name, a symlink and a name that is not
/// UTF-8, and true for everything else, including a name on another mount and an unreadable one.
#[test]
fn w4_offer_to_model_says_no_for_each_hidden_flag_and_yes_otherwise() {
    let plain = DirEntry {
        name: Some("f.txt".to_owned()),
        display_name: "f.txt".to_owned(),
        kind: EntryKind::File,
        size: 1,
        denied: None,
        other_mount: false,
        is_temp: false,
        unreadable: false,
    };
    assert!(plain.offer_to_model());
    let no = [
        DirEntry {
            denied: Some(DenyKind::Secret),
            ..plain.clone()
        },
        DirEntry {
            is_temp: true,
            ..plain.clone()
        },
        DirEntry {
            kind: EntryKind::Symlink,
            ..plain.clone()
        },
        DirEntry {
            name: None,
            ..plain.clone()
        },
    ];
    for (index, entry) in no.iter().enumerate() {
        assert!(!entry.offer_to_model(), "flag {index}");
    }
    let yes = [
        DirEntry {
            other_mount: true,
            ..plain.clone()
        },
        DirEntry {
            unreadable: true,
            kind: EntryKind::Other,
            size: 0,
            ..plain.clone()
        },
        DirEntry {
            kind: EntryKind::Dir,
            ..plain.clone()
        },
    ];
    for (index, entry) in yes.iter().enumerate() {
        assert!(entry.offer_to_model(), "flag {index}");
    }
}

#[test]
fn h65_a_listing_has_kinds_sizes_and_flags() {
    let fx = Fx::new();
    fx.write("d/file.txt", b"12345");
    fx.write("d/.env", b"KEY=1");
    fx.write("d/.note.0123456789abcdef.tmp", b"t");
    fs::create_dir(fx.root.join("d/sub")).unwrap();
    symlink(&fx.outside, fx.root.join("d/link")).unwrap();
    let made = Command::new("mkfifo").arg(fx.root.join("d/pipe")).status();
    let has_fifo = made.is_ok_and(|status| status.success());
    let non_utf8 = std::ffi::OsStr::from_bytes(b"bad\xffname");
    let has_bad =
        cfg!(target_os = "linux") && fs::write(fx.root.join("d").join(non_utf8), b"x").is_ok();
    let dir = listing_dir(&fx, &["d"]);
    let listing = unix::entries(&dir, 100).unwrap();
    assert!(!listing.truncated);
    let find = |name: &str| {
        listing
            .entries
            .iter()
            .find(|e| e.name() == Some(name))
            .unwrap()
    };
    assert_eq!(
        (find("file.txt").kind(), find("file.txt").size()),
        (EntryKind::File, 5)
    );
    assert_eq!(find("sub").kind(), EntryKind::Dir);
    assert_eq!(find("sub").size(), 0);
    // A link is listed as a link and never followed.
    assert_eq!(find("link").kind(), EntryKind::Symlink);
    assert_eq!(find(".env").denied(), Some(DenyKind::Secret));
    assert_eq!(find("file.txt").denied(), None);
    assert!(find(".note.0123456789abcdef.tmp").is_temp());
    assert!(!find("file.txt").is_temp());
    assert!(listing.entries.iter().all(|e| !e.other_mount()));
    if has_fifo {
        assert_eq!(find("pipe").kind(), EntryKind::Other);
    }
    if has_bad {
        let bad = listing.entries.iter().find(|e| e.name().is_none()).unwrap();
        assert!(bad.display().starts_with("bad"), "{}", bad.display());
    }
    // A link child is refused when it is opened.
    assert_eq!(child_kind(&dir, "link", How::Dir), K::Symlink);
    assert_eq!(child_kind(&dir, "link", How::Read), K::Symlink);
}

#[test]
fn h65c_the_listing_is_bytewise_sorted_bounded_and_stable() {
    let fx = Fx::new();
    for i in 0..50 {
        fx.write(&format!("d/f{:02}", (i * 7) % 50), b"x");
    }
    fx.write("d/Zed", b"x");
    let dir = listing_dir(&fx, &["d"]);
    let first = names(&dir, 10);
    assert_eq!(first, names(&dir, 10), "the same first 10 twice");
    // Bytewise: an uppercase name sorts before the lowercase ones.
    assert_eq!(first[0], "Zed");
    assert_eq!(
        first[1..],
        [
            "f00", "f01", "f02", "f03", "f04", "f05", "f06", "f07", "f08"
        ]
    );
    let cut = unix::entries(&dir, 10).unwrap();
    assert!(cut.truncated);
    assert_eq!(cut.entries.len(), 10);
    let all = unix::entries(&dir, 51).unwrap();
    assert!(!all.truncated);
    assert_eq!(all.entries.len(), 51);
    assert_eq!(unix::entries(&dir, 0).unwrap().entries.len(), 0);
    assert!(unix::entries(&dir, 0).unwrap().truncated);
}

#[test]
fn an_empty_dir_lists_nothing_and_a_name_that_vanishes_is_left_out() {
    let fx = Fx::new();
    fs::create_dir(fx.root.join("e")).unwrap();
    let dir = listing_dir(&fx, &["e"]);
    let listing = unix::entries(&dir, 10).unwrap();
    assert!(listing.entries.is_empty() && !listing.truncated);
    // The entry dir itself lists, too.
    fx.write("top", b"x");
    assert_eq!(names(&listing_dir(&fx, &[]), 10), ["e", "top"]);
}

/// A name that is read and then removed before it is stat'ed is left out, and that is not a truncation.
#[test]
fn a_name_that_vanishes_between_the_read_and_the_stat_is_left_out() {
    let fx = Fx::new();
    for name in ["a", "b", "c"] {
        fx.write(&format!("d/{name}"), b"x");
    }
    let dir = listing_dir(&fx, &["d"]);
    let victim = fx.root.join("d/b");
    let _hook = RaceHook::on(move |point, _| {
        if point == Point::AfterNames {
            let _ = fs::remove_file(&victim);
        }
    });
    let listing = unix::entries(&dir, 10).unwrap();
    let got: Vec<_> = listing
        .entries
        .iter()
        .map(|e| e.display().to_owned())
        .collect();
    assert_eq!(got, ["a", "c"]);
    assert!(!listing.truncated);
}

#[test]
fn h65b_a_child_name_is_one_plain_component() {
    let fx = Fx::new();
    fx.write("d/ok", b"x");
    let dir = listing_dir(&fx, &["d"]);
    for how in [How::Dir, How::Read] {
        assert_eq!(child_kind(&dir, "", how), K::Empty);
        assert_eq!(child_kind(&dir, ".", how), K::Alias);
        assert_eq!(child_kind(&dir, "..", how), K::ParentComponent);
        assert_eq!(child_kind(&dir, "a/b", how), K::Alias);
        assert_eq!(child_kind(&dir, "a\0", how), K::ControlCharacter);
    }
}

/// H39c at the child: a refused name (syntax or deny) never reaches the resolver, so the counter stays 0; a
/// good name is counted once, as `open_child`.
#[test]
fn h65d_a_refused_child_name_leaves_the_resolver_counter_at_zero() {
    let fx = Fx::new();
    fx.write("d/ok", b"x");
    fx.write("d/.env", b"KEY=1");
    fx.write(".config/gh/hosts.yml", b"token");
    let dir = listing_dir(&fx, &["d"]);
    let config = listing_dir(&fx, &[".config"]);
    counter::reset();
    assert_eq!(
        child_kind(&dir, ".env", How::Read),
        K::Denied(DenyKind::Secret)
    );
    assert_eq!(child_kind(&dir, "..", How::Dir), K::ParentComponent);
    assert_eq!(
        child_kind(&config, "gh", How::Dir),
        K::Denied(DenyKind::Secret)
    );
    assert_eq!(counter::count(), 0, "{:?}", counter::sites());
    assert!(unix::open_child(&dir, "ok", How::Read).is_ok());
    assert_eq!(counter::sites(), ["open_child"]);
}

#[test]
fn a_child_is_opened_below_the_held_dir_as_a_file_or_a_dir() {
    let fx = Fx::new();
    fx.write("d/f.txt", b"child");
    fx.write("d/sub/deep.txt", b"deeper");
    let dir = listing_dir(&fx, &["d"]);
    let Resolved::File(mut file) = unix::open_child(&dir, "f.txt", How::Read).unwrap() else {
        panic!("not a file");
    };
    assert_eq!(file.relative_display(), "d/f.txt");
    assert_eq!(file.read_capped(100).unwrap().bytes, b"child");
    let Resolved::Dir(sub) = unix::open_child(&dir, "sub", How::Dir).unwrap() else {
        panic!("not a dir");
    };
    assert_eq!((sub.relative_display(), sub.depth()), ("d/sub", 2));
    assert!(sub.base().same_identity(&fx.base));
    // A grandchild resolves through the child's own fd and path.
    let Resolved::File(mut deep) = unix::open_child(&sub, "deep.txt", How::Read).unwrap() else {
        panic!("not a file");
    };
    assert_eq!(deep.relative_display(), "d/sub/deep.txt");
    assert_eq!(deep.read_capped(100).unwrap().bytes, b"deeper");
    // The wrong kind, and a missing name.
    assert_eq!(child_kind(&dir, "f.txt", How::Dir), K::NotADirectory);
    assert_eq!(child_kind(&dir, "sub", How::Read), K::NotRegular);
    assert_eq!(child_kind(&dir, "nope", How::Read), K::NotFound);
    assert_eq!(child_kind(&dir, "nope", How::Dir), K::NotFound);
    // The error echoes the path of the child, never a host path.
    let text = unix::open_child(&dir, "nope", How::Read)
        .unwrap_err()
        .to_string();
    assert!(text.starts_with("d/nope: "), "{text}");
    assert!(!text.contains(fx.top.to_str().unwrap()), "{text}");
}

#[test]
fn a_child_swapped_for_a_link_after_the_listing_is_refused() {
    let fx = Fx::new();
    fx.write("d/f", b"inside");
    fs::write(fx.outside.join("f"), MARKER).unwrap();
    let dir = listing_dir(&fx, &["d"]);
    assert_eq!(names(&dir, 10), ["f"]);
    fs::remove_file(fx.root.join("d/f")).unwrap();
    symlink(fx.outside.join("f"), fx.root.join("d/f")).unwrap();
    assert_eq!(child_kind(&dir, "f", How::Read), K::Symlink);
}

#[test]
fn a_listing_still_works_when_the_dir_was_moved_because_the_fd_is_held() {
    let fx = Fx::new();
    fx.write("d/f", b"x");
    let dir = listing_dir(&fx, &["d"]);
    fs::rename(fx.root.join("d"), fx.root.join("moved")).unwrap();
    // The held fd still lists the dir, and a child opens from it; the real path no longer says `d/f`, so the
    // post-open check refuses it (it is no longer where the model named it).
    assert_eq!(names(&dir, 10), ["f"]);
    if Path::new("/proc/self/fd").exists() || cfg!(target_vendor = "apple") {
        assert_eq!(child_kind(&dir, "f", How::Read), K::Alias);
    }
}

/// H38b (S-H1): a protected dir reached through the children of a `SandboxDir`.
#[test]
fn h38b_a_protected_dir_is_listed_as_denied_and_refused_when_opened() {
    let fx = Fx::new();
    fx.write(".config/app/secret.txt", b"settings");
    fx.write(".config/other/f", b"fine");
    let mut protected_dir: Vec<String> = fx
        .base
        .components()
        .into_iter()
        .map(str::to_owned)
        .collect();
    protected_dir.extend([".config".to_owned(), "app".to_owned()]);
    let set = Arc::new(ProtectedSet::new([protected_dir]));
    let permit = Rest::mint(
        &["unrelated", ".config"],
        vec![".config".to_owned()],
        Op::Open,
        set,
    )
    .unwrap();
    let Resolved::Dir(dir) = resolve(&fx.base, &permit, How::Dir).unwrap() else {
        panic!("not a dir");
    };
    let listing = unix::entries(&dir, 10).unwrap();
    let denied: Vec<_> = listing
        .entries
        .iter()
        .map(|e| (e.display().to_owned(), e.denied()))
        .collect();
    assert_eq!(
        denied,
        [
            ("app".to_owned(), Some(DenyKind::Protected)),
            ("other".to_owned(), None)
        ]
    );
    assert_eq!(
        child_kind(&dir, "app", How::Dir),
        K::Denied(DenyKind::Protected)
    );
    assert!(unix::open_child(&dir, "other", How::Dir).is_ok());
}

/// A child is denied on the dir's full components plus the name, never on the name alone (CR-3 N2).
#[test]
fn the_deny_on_a_child_sees_the_dirs_own_components() {
    let fx = Fx::new();
    // `.config/gh` is a secret only as a sequence: `gh` alone is an ordinary name.
    fx.write(".config/gh/hosts.yml", b"token");
    fx.write(".config/other/f", b"fine");
    let dir = listing_dir(&fx, &[".config"]);
    let listing = unix::entries(&dir, 10).unwrap();
    let denied: Vec<_> = listing
        .entries
        .iter()
        .map(|e| (e.display().to_owned(), e.denied()))
        .collect();
    assert_eq!(
        denied,
        [
            ("gh".to_owned(), Some(DenyKind::Secret)),
            ("other".to_owned(), None)
        ]
    );
    assert_eq!(
        child_kind(&dir, "gh", How::Dir),
        K::Denied(DenyKind::Secret)
    );
    assert!(unix::open_child(&dir, "other", How::Dir).is_ok());
    // The same name in a dir that does not make it a sequence is fine.
    fx.write("plain/gh/f", b"x");
    let plain = listing_dir(&fx, &["plain"]);
    assert!(unix::open_child(&plain, "gh", How::Dir).is_ok());
}

#[test]
fn h64_the_mount_boundary_stops_a_child_on_another_device() {
    assert!(!unix::is_other_mount(5, 5));
    assert!(unix::is_other_mount(5, 6));
    let fx = Fx::new();
    fx.write("d/f", b"x");
    fs::create_dir(fx.root.join("d/sub")).unwrap();
    let dir = listing_dir(&fx, &["d"]);
    assert!(unix::open_child(&dir, "f", How::Read).is_ok());
    // The dir is recorded on another device than its children: a child is on a "mount" below it.
    let SandboxDir {
        handle,
        base,
        relative_display,
        full,
        depth,
    } = dir;
    let other = SandboxDir {
        handle: handle.with_dev(-1),
        base,
        relative_display,
        full,
        depth,
    };
    assert_eq!(child_kind(&other, "f", How::Read), K::MountBoundary);
    assert_eq!(child_kind(&other, "sub", How::Dir), K::MountBoundary);
    assert!(
        unix::entries(&other, 10)
            .unwrap()
            .entries
            .iter()
            .all(|e| e.other_mount())
    );
}

#[test]
fn the_listing_entries_are_counted() {
    let fx = Fx::new();
    fx.write("d/f", b"x");
    let dir = listing_dir(&fx, &["d"]);
    counter::reset();
    let _ = unix::entries(&dir, 1).unwrap();
    let _ = unix::open_child(&dir, "f", How::Read).unwrap();
    assert_eq!(counter::sites(), ["entries", "open_child"]);
}

/// H55 on the walk only (PS-H4): a dir flips between a real dir and a link to an outside dir while the walk
/// reads through it and opens a write parent through it. No outside byte may be read, and the outside dir may
/// never gain the file the writer makes.
#[test]
fn h55_walk_race() {
    let fx = Fx::new();
    fx.write("real/f", b"inside");
    fs::write(fx.outside.join("f"), MARKER).unwrap();
    let done = Arc::new(AtomicBool::new(false));
    let flipper = {
        let (root, outside, done) = (fx.root.clone(), fx.outside.clone(), Arc::clone(&done));
        std::thread::spawn(move || {
            let (a, real) = (root.join("a"), root.join("real"));
            fs::rename(&real, &a).unwrap();
            for _ in 0..2000 {
                // a (dir) -> link
                fs::rename(&a, &real).unwrap();
                symlink(&outside, &a).unwrap();
                // link -> a (dir)
                fs::remove_file(&a).unwrap();
                fs::rename(&real, &a).unwrap();
            }
            done.store(true, Ordering::SeqCst);
        })
    };
    let pinned = fs::File::open(&fx.root).unwrap();
    let parts = ["a".to_owned(), "f".to_owned()];
    let (mut read_ok, mut parent_ok) = (0_u32, 0_u32);
    // Control: with `a` a link, both walks refuse it, deterministically (before the flipper is relevant).
    {
        let control = fx.top.join("control");
        fs::create_dir(&control).unwrap();
        symlink(&fx.outside, control.join("a")).unwrap();
        let held = fs::File::open(&control).unwrap();
        let _walk = ForceWalk::on();
        assert!(unix::walk_read(held.as_fd(), &parts).is_err());
        assert!(unix::walk_parent(held.as_fd(), &parts).is_err());
    }
    while !done.load(Ordering::SeqCst) {
        let _walk = ForceWalk::on();
        if let Ok(fd) = unix::walk_read(pinned.as_fd(), &parts) {
            let mut bytes = Vec::new();
            std::io::Read::read_to_end(&mut fs::File::from(fd), &mut bytes).unwrap();
            assert_eq!(bytes, b"inside", "an outside byte was read");
            read_ok += 1;
        }
        if let Ok((parent, name)) = unix::walk_parent(pinned.as_fd(), &parts) {
            let made = rustix::fs::openat(
                &parent,
                "g",
                rustix::fs::OFlags::WRONLY | rustix::fs::OFlags::CREATE | rustix::fs::OFlags::EXCL,
                rustix::fs::Mode::from_bits_truncate(0o600),
            );
            if made.is_ok() {
                // Before the unlink: a parent that escaped into `outside` shows `g` there.
                assert!(
                    !fx.outside.join("g").exists(),
                    "the writer's file landed outside"
                );
                rustix::fs::unlinkat(&parent, "g", rustix::fs::AtFlags::empty()).unwrap();
            }
            assert_eq!(name, "f");
            parent_ok += 1;
        }
        assert!(
            !fx.outside.join("g").exists(),
            "the outside dir gained a file"
        );
    }
    flipper.join().unwrap();
    assert!(read_ok + parent_ok > 0, "the race never let a walk through");
}

// Step 5: the atomic write.

fn wrest(parts: &[&str]) -> Rest {
    Rest::for_test(parts.iter().map(|p| (*p).to_owned()).collect(), Op::Write)
}

fn put(
    fx: &Fx,
    parts: &[&str],
    data: &[u8],
    options: &WriteOptions,
) -> Result<WriteReport, SandboxError> {
    unix::write(&fx.base, &wrest(parts), data, options, None)
}

fn put_kind(fx: &Fx, parts: &[&str], options: &WriteOptions) -> K {
    put(fx, parts, b"new", options).unwrap_err().kind()
}

fn mode_of(path: &Path) -> u32 {
    fs::symlink_metadata(path).unwrap().permissions().mode() & 0o7777
}

/// Every temp-file name under `dir`, recursively.
fn temps(dir: &Path) -> Vec<String> {
    let mut found = Vec::new();
    for entry in fs::read_dir(dir).unwrap() {
        let entry = entry.unwrap();
        let name = entry.file_name().to_string_lossy().into_owned();
        if is_temp_name(&name) {
            found.push(name);
        }
        if entry.file_type().unwrap().is_dir() {
            found.extend(temps(&entry.path()));
        }
    }
    found
}

fn stamp_of(fx: &Fx, parts: &[&str]) -> super::super::FileStamp {
    let Resolved::File(file) = resolve(&fx.base, &rest(parts), How::Read).unwrap() else {
        panic!("not a file");
    };
    file.stamp()
}

#[test]
fn a_new_file_is_created_and_an_old_one_replaced_with_its_mode() {
    let fx = Fx::new();
    let report = put(&fx, &["new.txt"], b"hello", &WriteOptions::new()).unwrap();
    assert_eq!(report.outcome, WriteOutcome::Created);
    assert_eq!((report.size, report.created_dirs), (5, 0));
    assert_eq!(report.relative_display, "new.txt");
    assert!(report.base.same_identity(&fx.base));
    assert_eq!(fs::read(fx.root.join("new.txt")).unwrap(), b"hello");
    // The umask applies and nothing is executable (B-H3).
    assert_eq!(mode_of(&fx.root.join("new.txt")) & 0o7111, 0);
    // An overwrite keeps the mode and drops setuid and setgid (D143).
    fx.write("old.sh", b"old contents");
    fs::set_permissions(fx.root.join("old.sh"), fs::Permissions::from_mode(0o4755)).unwrap();
    let report = put(&fx, &["old.sh"], b"new", &WriteOptions::new()).unwrap();
    assert_eq!(report.outcome, WriteOutcome::Overwrote { old_size: 12 });
    assert_eq!(fs::read(fx.root.join("old.sh")).unwrap(), b"new");
    assert_eq!(mode_of(&fx.root.join("old.sh")), 0o755);
    assert!(temps(&fx.root).is_empty());
}

/// W2 (B-H2): a normal write is durable, and a parent sync that fails after the commit is not an error: the
/// report says `durable: false`, the new content is in place and no temp file is left. A volume that cannot sync
/// a folder at all stays durable (the file's own sync is all there is).
#[test]
fn w2_a_failed_parent_sync_after_the_commit_gives_ok_with_durable_false() {
    let fx = Fx::new();
    let report = put(&fx, &["a.txt"], b"one", &WriteOptions::new()).unwrap();
    assert!(report.durable);
    for errno in [Errno::IO, Errno::NOSPC, Errno::BADF] {
        for existing in [false, true] {
            let name = format!("n-{}-{existing}.txt", errno.raw_os_error());
            if existing {
                fx.write(&name, b"old");
            }
            let _fail = ForceDirSync::on(errno);
            let report = put(&fx, &[name.as_str()], b"new", &WriteOptions::new()).unwrap();
            assert!(!report.durable, "{errno:?} existing={existing}");
            assert_eq!(
                report.outcome,
                if existing {
                    WriteOutcome::Overwrote { old_size: 3 }
                } else {
                    WriteOutcome::Created
                }
            );
            assert_eq!(fs::read(fx.root.join(&name)).unwrap(), b"new");
        }
    }
    assert!(temps(&fx.root).is_empty());
    for errno in [Errno::INVAL, Errno::NOTSUP, Errno::ROFS] {
        let _fail = ForceDirSync::on(errno);
        let report = put(&fx, &["b.txt"], b"two", &WriteOptions::new()).unwrap();
        assert!(report.durable, "{errno:?}");
    }
}

/// W3 (B-M5): every folder that a write makes is synced in its parent, then the file's own parent once. A write
/// that makes none syncs once. A volume that cannot sync a folder is no failure, and a real error is an `Err`
/// before anything is committed.
#[test]
fn w3_each_new_folder_is_synced_in_its_parent() {
    let fx = Fx::new();
    let options = WriteOptions::new().with_create_dirs(true);
    let _ = unix::take_dir_syncs();
    put(&fx, &["x.txt"], b"flat", &options).unwrap();
    assert_eq!(unix::take_dir_syncs(), 1, "no new folder: the parent only");
    let report = put(&fx, &["a", "b", "c", "f.txt"], b"deep", &options).unwrap();
    assert_eq!(report.created_dirs, 3);
    assert_eq!(unix::take_dir_syncs(), 4, "three folders and the parent");
    // The folders exist already: one sync again.
    put(&fx, &["a", "b", "c", "g.txt"], b"again", &options).unwrap();
    assert_eq!(unix::take_dir_syncs(), 1);
}

#[test]
fn w3_a_folder_sync_that_the_volume_cannot_do_is_ignored_and_a_real_error_is_not() {
    let fx = Fx::new();
    let options = WriteOptions::new().with_create_dirs(true);
    {
        let _fail = ForceDirSync::on(Errno::NOTSUP);
        let report = put(&fx, &["p", "q", "f.txt"], b"ok", &options).unwrap();
        assert!(report.durable);
        assert_eq!(fs::read(fx.root.join("p/q/f.txt")).unwrap(), b"ok");
    }
    let _fail = ForceDirSync::on(Errno::IO);
    let error = put(&fx, &["r", "s", "f.txt"], b"no", &options).unwrap_err();
    assert_eq!(error.kind(), K::Io);
    assert_eq!(error.io_kind(), Some(io::Error::from(Errno::IO).kind()));
    // Nothing was committed: no file, and no temp file. The folder that was made is not rolled back (S-L7).
    assert!(!fx.root.join("r/s/f.txt").exists());
    assert!(temps(&fx.root).is_empty());
}

/// W3: a folder that the user can write and search but not read (0o300) cannot be reopened for the sync; a
/// write with new folders below it still works on Linux, as it did before folders were synced. On macOS the walk
/// opens every folder `RDONLY` (there is no `O_PATH`, see `apple.rs`), so the walk itself gives
/// `Io(PermissionDenied)` before any folder is made or synced: the same as before W3, not a W3 error.
#[test]
fn w3_a_folder_that_cannot_be_read_is_not_synced_and_not_an_error() {
    if rustix::process::geteuid().is_root() {
        return;
    }
    let fx = Fx::new();
    fs::create_dir(fx.root.join("wo")).unwrap();
    fs::set_permissions(fx.root.join("wo"), fs::Permissions::from_mode(0o300)).unwrap();
    let options = WriteOptions::new().with_create_dirs(true);
    let result = put(&fx, &["wo", "n1", "n2", "f.txt"], b"ok", &options);
    fs::set_permissions(fx.root.join("wo"), fs::Permissions::from_mode(0o700)).unwrap();
    if cfg!(target_vendor = "apple") {
        let error = result.unwrap_err();
        assert_eq!(error.kind(), K::Io);
        assert_eq!(
            error.io_kind(),
            Some(io::ErrorKind::PermissionDenied),
            "{error}"
        );
        assert!(!fx.root.join("wo/n1").exists(), "nothing was made");
        assert!(temps(&fx.root).is_empty());
    } else {
        let report = result.unwrap();
        assert_eq!(report.created_dirs, 2);
        assert_eq!(fs::read(fx.root.join("wo/n1/n2/f.txt")).unwrap(), b"ok");
    }
}

/// W2 (B-H2): a failure before the commit stays an error and leaves the target alone.
#[test]
fn w2_a_failure_before_the_commit_is_still_an_error() {
    let fx = Fx::new();
    fx.write("f.txt", b"keep");
    let stale = stamp_of(&fx, &["f.txt"]);
    fs::write(fx.root.join("f.txt"), b"other").unwrap();
    let options = WriteOptions::new().with_expect(Expect::Unchanged(stale));
    assert_eq!(put_kind(&fx, &["f.txt"], &options), K::Changed);
    assert_eq!(fs::read(fx.root.join("f.txt")).unwrap(), b"other");
    assert!(temps(&fx.root).is_empty());
}

/// W1 (B-H1): a file that its owner cannot write is not replaced. The refusal is `Io(PermissionDenied)`, and
/// the content, the mode and the folder are as they were.
#[test]
fn w1_overwriting_a_read_only_file_is_refused_and_leaves_it_alone() {
    let fx = Fx::new();
    for mode in [0o444, 0o440, 0o400] {
        fx.write("ro.txt", b"keep");
        fs::set_permissions(fx.root.join("ro.txt"), fs::Permissions::from_mode(mode)).unwrap();
        let error = put(&fx, &["ro.txt"], b"new", &WriteOptions::new()).unwrap_err();
        assert_eq!(error.kind(), K::Io, "mode {mode:o}");
        assert_eq!(
            error.io_kind(),
            Some(io::ErrorKind::PermissionDenied),
            "mode {mode:o}"
        );
        assert_eq!(fs::read(fx.root.join("ro.txt")).unwrap(), b"keep");
        assert_eq!(mode_of(&fx.root.join("ro.txt")), mode);
        assert!(temps(&fx.root).is_empty());
        fs::set_permissions(fx.root.join("ro.txt"), fs::Permissions::from_mode(0o644)).unwrap();
    }
    // Writable by the owner: replaced as before, also with the group and others unable to write.
    fs::set_permissions(fx.root.join("ro.txt"), fs::Permissions::from_mode(0o600)).unwrap();
    assert!(put(&fx, &["ro.txt"], b"new", &WriteOptions::new()).is_ok());
    assert_eq!(fs::read(fx.root.join("ro.txt")).unwrap(), b"new");
    // `Absent` still answers `AlreadyExists` first, and a missing target is created whatever the folder's mode.
    fs::set_permissions(fx.root.join("ro.txt"), fs::Permissions::from_mode(0o444)).unwrap();
    let absent = WriteOptions::new().with_expect(Expect::Absent);
    assert_eq!(put_kind(&fx, &["ro.txt"], &absent), K::AlreadyExists);
    fs::set_permissions(fx.root.join("ro.txt"), fs::Permissions::from_mode(0o644)).unwrap();
}

/// W1 (S-L2): an overwrite keeps the group of the file, where the user may give it. The test needs a second
/// group of the user; without one the group cannot differ and there is nothing to keep.
#[test]
fn w1_an_overwrite_keeps_the_old_group() {
    let fx = Fx::new();
    let egid = rustix::process::getegid();
    let Some(other) = rustix::process::getgroups()
        .unwrap()
        .into_iter()
        .find(|gid| *gid != egid)
    else {
        return;
    };
    fx.write("g.txt", b"old");
    let path = fx.root.join("g.txt");
    std::os::unix::fs::chown(&path, None, Some(other.as_raw())).unwrap();
    fs::set_permissions(&path, fs::Permissions::from_mode(0o664)).unwrap();
    put(&fx, &["g.txt"], b"new", &WriteOptions::new()).unwrap();
    let meta = fs::metadata(&path).unwrap();
    assert_eq!(MetadataExt::gid(&meta), other.as_raw());
    assert_eq!(meta.permissions().mode() & 0o7777, 0o664);
    assert_eq!(fs::read(&path).unwrap(), b"new");
}

/// W1 (S-L2): where the group cannot be given (`EPERM`), the group bits are cleared and nothing is widened.
#[test]
fn w1_when_the_group_cannot_be_kept_the_group_bits_are_cleared() {
    let fx = Fx::new();
    let _perm = ForceChownPerm::on();
    for (old, want) in [
        (0o664, 0o604),
        (0o640, 0o600),
        (0o670, 0o600),
        (0o600, 0o600),
        (0o705, 0o705),
        (0o755, 0o705),
    ] {
        fx.write("g.txt", b"old");
        let path = fx.root.join("g.txt");
        fs::set_permissions(&path, fs::Permissions::from_mode(old)).unwrap();
        put(&fx, &["g.txt"], b"new", &WriteOptions::new()).unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"new");
        assert_eq!(mode_of(&path), want, "old mode {old:o}");
        assert_eq!(want & !old, 0, "the mode was widened: {old:o}");
    }
    assert!(temps(&fx.root).is_empty());
}

#[test]
fn a_write_below_a_folder_and_at_the_top_both_work() {
    let fx = Fx::new();
    fx.write("a/b/exists", b"x");
    put(&fx, &["a", "b", "f.txt"], b"deep", &WriteOptions::new()).unwrap();
    assert_eq!(fs::read(fx.root.join("a/b/f.txt")).unwrap(), b"deep");
    assert!(temps(&fx.root).is_empty());
    // A missing level without `create_dirs` is `NotFound`, and nothing is made.
    assert_eq!(
        put_kind(&fx, &["nope", "f.txt"], &WriteOptions::new()),
        K::NotFound
    );
    assert!(!fx.root.join("nope").exists());
}

#[test]
fn h60_an_in_place_edit_with_the_same_size_is_changed() {
    let fx = Fx::new();
    fx.write("f", b"aaaa");
    let stamp = stamp_of(&fx, &["f"]);
    let options = WriteOptions::new().with_expect(Expect::Unchanged(stamp));
    // Untouched: the write goes ahead.
    put(&fx, &["f"], b"bbbb", &options).unwrap();
    // The stamp is now stale: the file was replaced.
    assert_eq!(put_kind(&fx, &["f"], &options), K::Changed);
    // An in-place edit with the same size changes the ctime.
    let fresh = stamp_of(&fx, &["f"]);
    std::thread::sleep(std::time::Duration::from_millis(20));
    fs::write(fx.root.join("f"), b"cccc").unwrap();
    let options = WriteOptions::new().with_expect(Expect::Unchanged(fresh));
    assert_eq!(put_kind(&fx, &["f"], &options), K::Changed);
    assert_eq!(fs::read(fx.root.join("f")).unwrap(), b"cccc");
    // A missing file is `Changed` for `Unchanged`.
    assert_eq!(put_kind(&fx, &["gone"], &options), K::Changed);
    assert!(temps(&fx.root).is_empty());
}

#[test]
fn h61_absent_refuses_an_existing_file_and_creates_a_missing_one() {
    let fx = Fx::new();
    fx.write("f", b"keep");
    let absent = WriteOptions::new().with_expect(Expect::Absent);
    assert_eq!(put_kind(&fx, &["f"], &absent), K::AlreadyExists);
    assert_eq!(fs::read(fx.root.join("f")).unwrap(), b"keep");
    let report = put(&fx, &["g"], b"made", &absent).unwrap();
    assert_eq!(report.outcome, WriteOutcome::Created);
    assert!(temps(&fx.root).is_empty());
}

#[test]
fn h47_a_link_target_or_a_link_on_the_way_is_a_symlink_and_nothing_outside_changes() {
    let fx = Fx::new();
    symlink(fx.outside.join("SECRET"), fx.root.join("link")).unwrap();
    symlink("missing", fx.root.join("dangling")).unwrap();
    symlink(&fx.outside, fx.root.join("dirlink")).unwrap();
    for parts in [&["link"][..], &["dangling"], &["dirlink", "f"]] {
        assert_eq!(
            put_kind(&fx, parts, &WriteOptions::new()),
            K::Symlink,
            "{parts:?}"
        );
    }
    assert_eq!(fs::read(fx.outside.join("SECRET")).unwrap(), MARKER);
    assert!(!fx.outside.join("f").exists());
    assert!(temps(&fx.root).is_empty() && temps(&fx.outside).is_empty());
}

#[test]
fn h47c_a_fifo_a_socket_and_a_dir_are_not_regular_and_nothing_hangs() {
    let fx = Fx::new();
    fs::create_dir(fx.root.join("d")).unwrap();
    let _listener = UnixListener::bind(fx.root.join("sock")).unwrap();
    let made = Command::new("mkfifo").arg(fx.root.join("pipe")).status();
    let mut targets = vec!["d", "sock"];
    if made.is_ok_and(|status| status.success()) {
        targets.push("pipe");
    }
    for target in targets {
        assert_eq!(
            put_kind(&fx, &[target], &WriteOptions::new()),
            K::NotRegular,
            "{target}"
        );
    }
    assert!(temps(&fx.root).is_empty());
}

#[test]
fn h53b_the_target_predicate() {
    use rustix::fs::FileType;
    assert_eq!(check_target(1000, 1000, 1, FileType::RegularFile), Ok(()));
    assert_eq!(
        check_target(1000, 1000, 1, FileType::Directory),
        Err(K::NotRegular)
    );
    assert_eq!(
        check_target(1000, 1000, 1, FileType::Fifo),
        Err(K::NotRegular)
    );
    assert_eq!(
        check_target(0, 1000, 1, FileType::RegularFile),
        Err(K::NotOwned)
    );
    assert_eq!(
        check_target(1000, 1000, 2, FileType::RegularFile),
        Err(K::MultipleLinks)
    );
    // The type is judged first, then the owner, then the links.
    assert_eq!(
        check_target(0, 1000, 2, FileType::Directory),
        Err(K::NotRegular)
    );
    assert_eq!(
        check_target(0, 1000, 2, FileType::RegularFile),
        Err(K::NotOwned)
    );
}

#[test]
fn a_target_with_two_hard_links_is_not_replaced() {
    let fx = Fx::new();
    fx.write("f", b"x");
    fs::hard_link(fx.root.join("f"), fx.root.join("g")).unwrap();
    assert_eq!(
        put_kind(&fx, &["f"], &WriteOptions::new()),
        K::MultipleLinks
    );
    assert_eq!(fs::read(fx.root.join("g")).unwrap(), b"x");
    assert!(temps(&fx.root).is_empty());
}

#[test]
fn h47b_a_target_swapped_for_a_link_before_the_commit_is_replaced_not_followed() {
    let fx = Fx::new();
    fx.write("f", b"old");
    let (target, secret) = (fx.root.join("f"), fx.outside.join("SECRET"));
    let _hook = RaceHook::on(move |point, _| {
        if point == Point::BeforeCommit {
            fs::remove_file(&target).unwrap();
            symlink(&secret, &target).unwrap();
        }
    });
    put(&fx, &["f"], b"new", &WriteOptions::new()).unwrap();
    let meta = fs::symlink_metadata(fx.root.join("f")).unwrap();
    assert!(meta.file_type().is_file(), "the link entry was replaced");
    assert_eq!(fs::read(fx.root.join("f")).unwrap(), b"new");
    assert_eq!(fs::read(fx.outside.join("SECRET")).unwrap(), MARKER);
    assert!(temps(&fx.root).is_empty());
}

#[test]
fn h48b_a_level_swapped_for_a_link_between_mkdirat_and_openat_is_a_symlink() {
    let fx = Fx::new();
    let (root, outside) = (fx.root.clone(), fx.outside.clone());
    let _hook = RaceHook::on(move |point, name| {
        if point == Point::AfterMkdir {
            fs::remove_dir(root.join(name)).unwrap();
            symlink(&outside, root.join(name)).unwrap();
        }
    });
    let options = WriteOptions::new().with_create_dirs(true);
    assert_eq!(put_kind(&fx, &["a", "b", "f.txt"], &options), K::Symlink);
    assert_eq!(fs::read_dir(&fx.outside).unwrap().count(), 1, "only SECRET");
}

#[test]
fn h59_the_new_level_bounds_are_enforced_and_nothing_is_made_past_them() {
    let fx = Fx::new();
    let options = WriteOptions::new().with_create_dirs(true);
    let deep = |levels: usize| -> Vec<String> {
        (0..levels)
            .map(|i| format!("l{i}"))
            .chain(["f.txt".to_owned()])
            .collect()
    };
    let nine = deep(MAX_NEW_DIRS + 1);
    let nine: Vec<&str> = nine.iter().map(String::as_str).collect();
    assert_eq!(put_kind(&fx, &nine, &options), K::TooManyNewDirs);
    assert!(
        !fx.root.join("l0").exists(),
        "nothing is made past the bound"
    );
    let eight = deep(MAX_NEW_DIRS);
    let eight: Vec<&str> = eight.iter().map(String::as_str).collect();
    let report = put(&fx, &eight, b"deep", &options).unwrap();
    assert_eq!(
        (report.created_dirs, report.outcome),
        (8, WriteOutcome::Created)
    );
    // Levels that already exist are not counted.
    let report = put(&fx, &eight, b"again", &options).unwrap();
    assert_eq!(report.created_dirs, 0);
}

#[test]
fn a_grant_bound_on_new_levels_is_changed_and_nothing_is_made() {
    let fx = Fx::new();
    let options = WriteOptions::new().with_create_dirs(true);
    let write = |parts: &[&str], grant| unix::write(&fx.base, &wrest(parts), b"x", &options, grant);
    assert_eq!(
        write(&["a", "b", "f"], Some(1)).unwrap_err().kind(),
        K::Changed
    );
    assert!(!fx.root.join("a").exists());
    assert_eq!(write(&["a", "b", "f"], Some(2)).unwrap().created_dirs, 2);
    // One level exists now: one more is within a grant of 1.
    assert_eq!(write(&["a", "c", "f"], Some(1)).unwrap().created_dirs, 1);
    // A grant of none refuses any level.
    assert_eq!(write(&["z", "f"], Some(0)).unwrap_err().kind(), K::Changed);
}

#[test]
fn the_bound_function_picks_the_kind() {
    assert_eq!(over_bound(0, None), None);
    assert_eq!(over_bound(MAX_NEW_DIRS, None), None);
    assert_eq!(over_bound(MAX_NEW_DIRS + 1, None), Some(K::TooManyNewDirs));
    assert_eq!(over_bound(2, Some(2)), None);
    assert_eq!(over_bound(3, Some(2)), Some(K::Changed));
    // The fixed bound wins over a larger grant.
    assert_eq!(
        over_bound(MAX_NEW_DIRS + 1, Some(100)),
        Some(K::TooManyNewDirs)
    );
}

#[test]
fn creating_levels_gives_the_same_parent_with_both_resolvers() {
    let fx = Fx::new();
    assert_eq!(both(&fx.base, &["x", "y", "f"], parent(true)), Got::Parent);
    assert!(fx.root.join("x/y").is_dir());
    // A link on the way is refused even when levels may be created.
    symlink(&fx.outside, fx.root.join("link")).unwrap();
    assert_eq!(
        both(&fx.base, &["link", "f"], parent(true)),
        Got::Refused(K::Symlink)
    );
}

/// Runs every commit strategy over `body`.
fn each_strategy(body: impl Fn(Commit)) {
    for strategy in [Commit::NoReplace, Commit::LinkUnlink, Commit::StatRename] {
        body(strategy);
    }
}

#[test]
fn h62_each_commit_strategy_creates_a_file_with_a_plain_mode_and_no_temp() {
    each_strategy(|strategy| {
        let fx = Fx::new();
        let _force = ForceCommit::on(strategy);
        let report = put(&fx, &["new.txt"], b"data", &WriteOptions::new()).unwrap();
        assert_eq!(report.outcome, WriteOutcome::Created, "{strategy:?}");
        assert_eq!(fs::read(fx.root.join("new.txt")).unwrap(), b"data");
        assert_eq!(
            mode_of(&fx.root.join("new.txt")) & 0o7111,
            0,
            "{strategy:?}"
        );
        assert!(temps(&fx.root).is_empty(), "{strategy:?}");
        // The override picked the strategy that ran, and none other.
        assert_eq!(unix::last_commit(), Some(strategy), "{strategy:?}");
        // A replace does not go through the new-file commit, and works the same under each override.
        let report = put(&fx, &["new.txt"], b"more", &WriteOptions::new()).unwrap();
        assert_eq!(report.outcome, WriteOutcome::Overwrote { old_size: 4 });
    });
}

#[test]
fn h61b_a_target_created_during_the_write_is_kept_and_never_reported_as_created() {
    each_strategy(|strategy| {
        for (expect, want) in [
            (Expect::Absent, K::AlreadyExists),
            (Expect::Any, K::Changed),
        ] {
            let fx = Fx::new();
            let (root, name) = (fx.root.clone(), "race.txt");
            let _force = ForceCommit::on(strategy);
            let _hook = RaceHook::on(move |point, _| {
                if point == Point::BeforeCommit {
                    fs::write(root.join(name), b"the other file").unwrap();
                }
            });
            let options = WriteOptions::new().with_expect(expect);
            let error = put(&fx, &[name], b"mine", &options).unwrap_err();
            assert_eq!(error.kind(), want, "{strategy:?} {expect:?}");
            assert_eq!(
                fs::read(fx.root.join(name)).unwrap(),
                b"the other file",
                "{strategy:?}: the other file is kept"
            );
            assert!(temps(&fx.root).is_empty(), "{strategy:?}: no temp left");
        }
    });
}

/// P1c.1 (BP-M2): the commit sequence of a write is pinned before `commit_new` moves to `commit_chain`. For each
/// forced strategy, and for the unforced chain, it records the strategy that ran, the outcome of a create, of a
/// replace, and of a create that races a file into the name (`Absent` and `Any`). The table is the behaviour
/// before the move, and must not change with it.
#[test]
fn commit_sequence_is_unchanged() {
    let race = |strategy: Option<Commit>, expect: Expect| {
        let fx = Fx::new();
        let (root, name) = (fx.root.clone(), "race.txt");
        let _force = strategy.map(ForceCommit::on);
        let _hook = RaceHook::on(move |point, _| {
            if point == Point::BeforeCommit {
                fs::write(root.join(name), b"other").unwrap();
            }
        });
        let error = put(
            &fx,
            &[name],
            b"mine",
            &WriteOptions::new().with_expect(expect),
        );
        (
            error.unwrap_err().kind(),
            fs::read(fx.root.join(name)).unwrap(),
        )
    };
    for (strategy, want) in [
        (Some(Commit::NoReplace), Commit::NoReplace),
        (Some(Commit::LinkUnlink), Commit::LinkUnlink),
        (Some(Commit::StatRename), Commit::StatRename),
        // Unforced, on a volume that supports the first strategy, the chain stops at it.
        (None, Commit::NoReplace),
    ] {
        let fx = Fx::new();
        let _force = strategy.map(ForceCommit::on);
        let created = put(&fx, &["new.txt"], b"data", &WriteOptions::new()).unwrap();
        assert_eq!(created.outcome, WriteOutcome::Created, "{strategy:?}");
        assert_eq!(unix::last_commit(), Some(want), "{strategy:?}");
        let replaced = put(&fx, &["new.txt"], b"more", &WriteOptions::new()).unwrap();
        assert_eq!(
            replaced.outcome,
            WriteOutcome::Overwrote { old_size: 4 },
            "{strategy:?}"
        );
        assert!(temps(&fx.root).is_empty(), "{strategy:?}");
        drop(_force);
        assert_eq!(
            race(strategy, Expect::Absent),
            (K::AlreadyExists, b"other".to_vec()),
            "{strategy:?}"
        );
        assert_eq!(
            race(strategy, Expect::Any),
            (K::Changed, b"other".to_vec()),
            "{strategy:?}"
        );
    }
}

/// The move route of `commit_chain` (P1c.1 commit 2), between two dirs.
mod move_route {
    use std::os::fd::AsFd;

    use super::super::super::unix_change::{CommitFail, MoveCtx, Route, commit_chain};
    use super::*;

    fn dirs(fx: &Fx) -> (fs::File, fs::File) {
        fs::create_dir(fx.root.join("a")).unwrap();
        fs::create_dir(fx.root.join("b")).unwrap();
        (
            fs::File::open(fx.root.join("a")).unwrap(),
            fs::File::open(fx.root.join("b")).unwrap(),
        )
    }

    fn id_of(path: &Path) -> (i128, i128) {
        let meta = fs::symlink_metadata(path).unwrap();
        (i128::from(meta.dev()), i128::from(meta.ino()))
    }

    /// What the move knows of `path` after its `lstat`.
    fn ctx_of(path: &Path, into_itself: bool) -> MoveCtx {
        let meta = fs::symlink_metadata(path).unwrap();
        MoveCtx {
            into_itself,
            source_id: id_of(path),
            source_kind: if meta.is_dir() {
                EntryKind::Dir
            } else if meta.file_type().is_symlink() {
                EntryKind::Symlink
            } else {
                EntryKind::File
            },
            link_allowed: meta.is_file(),
        }
    }

    fn file_ctx(path: &Path) -> MoveCtx {
        ctx_of(path, false)
    }

    fn go(a: &fs::File, b: &fs::File, ctx: &MoveCtx) -> Result<Commit, CommitFail> {
        commit_chain(a.as_fd(), "f", b.as_fd(), "g", Route::Move(ctx)).map(|done| {
            assert!(!done.both_names_left);
            done.strategy
        })
    }

    /// Each strategy moves a file across two dirs, and the forced one is the one that ran.
    #[test]
    fn each_strategy_moves_a_file_between_two_dirs() {
        each_strategy(|strategy| {
            let fx = Fx::new();
            let (a, b) = dirs(&fx);
            fs::write(fx.root.join("a/f"), b"data").unwrap();
            let _force = ForceCommit::on(strategy);
            let ctx = file_ctx(&fx.root.join("a/f"));
            assert_eq!(go(&a, &b, &ctx).unwrap(), strategy);
            assert_eq!(unix::last_commit(), Some(strategy));
            assert_eq!(fs::read(fx.root.join("b/g")).unwrap(), b"data");
            assert!(fs::symlink_metadata(fx.root.join("a/f")).is_err());
        });
        // Unforced, the chain stops at the first strategy.
        let fx = Fx::new();
        let (a, b) = dirs(&fx);
        fs::write(fx.root.join("a/f"), b"data").unwrap();
        let ctx = file_ctx(&fx.root.join("a/f"));
        assert_eq!(go(&a, &b, &ctx).unwrap(), Commit::NoReplace);
    }

    /// Nothing is replaced: an existing name is `AlreadyExists` under each strategy, and both files stay.
    #[test]
    fn an_existing_destination_is_already_exists_under_each_strategy() {
        each_strategy(|strategy| {
            let fx = Fx::new();
            let (a, b) = dirs(&fx);
            fs::write(fx.root.join("a/f"), b"mine").unwrap();
            fs::write(fx.root.join("b/g"), b"theirs").unwrap();
            let _force = ForceCommit::on(strategy);
            let ctx = file_ctx(&fx.root.join("a/f"));
            match go(&a, &b, &ctx) {
                Err(CommitFail::Kind(kind)) => assert_eq!(kind, K::AlreadyExists, "{strategy:?}"),
                other => panic!("{strategy:?}: {other:?}"),
            }
            assert_eq!(fs::read(fx.root.join("b/g")).unwrap(), b"theirs");
            assert_eq!(fs::read(fx.root.join("a/f")).unwrap(), b"mine");
        });
    }

    /// SP-L1: after the link, the new name must be the file that was seen. A source swapped for a link is linked
    /// as the link itself, which is another inode: the new name is removed and the result is `Changed`.
    #[test]
    fn a_link_that_is_not_the_seen_file_is_unlinked_and_changed() {
        let fx = Fx::new();
        let (a, b) = dirs(&fx);
        fs::write(fx.root.join("a/real"), b"seen").unwrap();
        let seen = id_of(&fx.root.join("a/real"));
        fs::write(fx.outside.join("t"), b"outside").unwrap();
        symlink(fx.outside.join("t"), fx.root.join("a/f")).unwrap();
        let _force = ForceCommit::on(Commit::LinkUnlink);
        let ctx = MoveCtx {
            into_itself: false,
            source_id: seen,
            source_kind: EntryKind::File,
            link_allowed: true,
        };
        match go(&a, &b, &ctx) {
            Err(CommitFail::Kind(kind)) => assert_eq!(kind, K::Changed),
            other => panic!("{other:?}"),
        }
        assert!(fs::symlink_metadata(fx.root.join("b/g")).is_err());
        assert!(fs::symlink_metadata(fx.root.join("a/f")).is_ok());
        assert_eq!(fs::read(fx.outside.join("t")).unwrap(), b"outside");
    }

    /// D434: `EINVAL` of a folder renamed into itself is `IntoItself` before any fallback, and no later
    /// strategy runs. Without the lexical knowledge it is "not supported" and the plain rename's own `EINVAL`
    /// is the answer.
    #[test]
    fn einval_is_into_itself_before_any_fallback() {
        let fx = Fx::new();
        fs::create_dir_all(fx.root.join("d/sub")).unwrap();
        let top = fs::File::open(&fx.root).unwrap();
        let sub = fs::File::open(fx.root.join("d/sub")).unwrap();
        let into = ctx_of(&fx.root.join("d"), true);
        let moved = commit_chain(top.as_fd(), "d", sub.as_fd(), "x", Route::Move(&into));
        match moved {
            Err(CommitFail::Kind(kind)) => assert_eq!(kind, K::IntoItself),
            other => panic!("{other:?}"),
        }
        assert_eq!(unix::last_commit(), Some(Commit::NoReplace));
        let blind = ctx_of(&fx.root.join("d"), false);
        let moved = commit_chain(top.as_fd(), "d", sub.as_fd(), "x", Route::Move(&blind));
        assert!(
            matches!(moved, Err(CommitFail::Errno(Errno::INVAL))),
            "{moved:?}"
        );
        assert_eq!(unix::last_commit(), Some(Commit::StatRename));
        assert!(fx.root.join("d/sub").exists());
    }

    /// A folder and a link take no link route: forced `LinkUnlink` is refused, and `StatRename` moves them.
    #[test]
    fn a_folder_moves_by_rename_and_never_by_link() {
        let fx = Fx::new();
        let (a, b) = dirs(&fx);
        fs::create_dir(fx.root.join("a/f")).unwrap();
        let ctx = ctx_of(&fx.root.join("a/f"), false);
        {
            let _force = ForceCommit::on(Commit::LinkUnlink);
            assert!(matches!(
                go(&a, &b, &ctx),
                Err(CommitFail::Kind(K::Internal))
            ));
        }
        assert_eq!(go(&a, &b, &ctx).unwrap(), Commit::NoReplace);
        assert!(fx.root.join("b/g").is_dir());
    }
}

#[test]
fn the_temp_name_is_recognised_and_fits_a_file_name() {
    let short = temp_name("f.txt");
    assert!(
        is_temp_name(&short) && short.starts_with(".f.txt."),
        "{short}"
    );
    assert_ne!(temp_name("f.txt"), temp_name("f.txt"));
    let long = temp_name(&"a".repeat(MAX_COMPONENT_BYTES));
    assert!(
        long.len() <= MAX_COMPONENT_BYTES && is_temp_name(&long),
        "{}",
        long.len()
    );
    // A cut never splits a character.
    let wide = temp_name(&"\u{20ac}".repeat(MAX_COMPONENT_BYTES / 3));
    assert!(wide.len() <= MAX_COMPONENT_BYTES && is_temp_name(&wide));
    // A 255-byte target name is written.
    let fx = Fx::new();
    let name = "n".repeat(MAX_COMPONENT_BYTES);
    put(&fx, &[&name], b"x", &WriteOptions::new()).unwrap();
    assert!(fx.root.join(&name).is_file());
    assert!(temps(&fx.root).is_empty());
}

#[test]
fn a_write_to_a_protected_parent_is_denied_after_the_open() {
    // The same real-path deny as a read: the write op is carried by the permit.
    let fx = Fx::new();
    fx.write("cfg/keep", b"x");
    let mut protected_dir: Vec<String> = fx
        .base
        .components()
        .into_iter()
        .map(str::to_owned)
        .collect();
    protected_dir.push("cfg".to_owned());
    let set = Arc::new(ProtectedSet::new([protected_dir]));
    let permit = Rest::mint(
        &["unrelated", "cfg", "f"],
        vec!["cfg".to_owned(), "f".to_owned()],
        Op::Write,
        set,
    )
    .unwrap();
    let error = unix::write(&fx.base, &permit, b"x", &WriteOptions::new(), None).unwrap_err();
    assert_eq!(error.kind(), K::Denied(DenyKind::Protected));
    assert!(!fx.root.join("cfg/f").exists() && temps(&fx.root).is_empty());
}

#[test]
fn the_commit_and_fsync_errno_tables() {
    use rustix::io::Errno;
    // macOS says `ENOTSUP` for a volume without `RENAME_EXCL`; the chain goes on to `linkat`.
    for errno in [
        Errno::INVAL,
        Errno::NOSYS,
        Errno::PERM,
        Errno::NOTSUP,
        Errno::OPNOTSUPP,
    ] {
        assert!(noreplace_unsupported(errno), "{errno:?}");
    }
    for errno in [
        Errno::EXIST,
        Errno::NOENT,
        Errno::ACCESS,
        Errno::IO,
        Errno::NOSPC,
    ] {
        assert!(!noreplace_unsupported(errno), "{errno:?}");
        assert!(!link_unsupported(errno), "{errno:?}");
    }
    for errno in [
        Errno::PERM,
        Errno::NOSYS,
        Errno::NOTSUP,
        Errno::OPNOTSUPP,
        Errno::MLINK,
    ] {
        assert!(link_unsupported(errno), "{errno:?}");
    }
    for errno in [Errno::INVAL, Errno::NOTSUP, Errno::OPNOTSUPP, Errno::ROFS] {
        assert!(fsync_is_best_effort(errno), "{errno:?}");
    }
    // Opening a socket: `ENXIO` on Linux, `EOPNOTSUPP` on macOS.
    for errno in [Errno::NXIO, Errno::NOTSUP, Errno::OPNOTSUPP] {
        assert!(open_refused_for_type(errno), "{errno:?}");
    }
    for errno in [Errno::ACCESS, Errno::NOENT, Errno::LOOP, Errno::IO] {
        assert!(!open_refused_for_type(errno), "{errno:?}");
    }
    for errno in [Errno::IO, Errno::NOSPC, Errno::BADF, Errno::DQUOT] {
        assert!(!fsync_is_best_effort(errno), "{errno:?}");
    }
}

#[test]
fn m2_no_folder_is_made_on_a_special_file_system() {
    let fx = Fx::new();
    let _special = ForceSpecial::on();
    let options = WriteOptions::new().with_create_dirs(true);
    assert_eq!(
        put_kind(&fx, &["a", "b", "f.txt"], &options),
        K::SpecialFilesystem
    );
    assert!(!fx.root.join("a").exists(), "nothing is made first");
}

#[test]
fn m3_unchanged_with_a_missing_level_is_changed_before_any_folder_is_made() {
    let fx = Fx::new();
    fx.write("f", b"x");
    let stamp = stamp_of(&fx, &["f"]);
    let options = WriteOptions::new()
        .with_create_dirs(true)
        .with_expect(Expect::Unchanged(stamp));
    assert_eq!(put_kind(&fx, &["a", "b", "f"], &options), K::Changed);
    assert!(!fx.root.join("a").exists());
    // Existing levels are fine: the same options write the existing file.
    put(&fx, &["f"], b"y", &options).unwrap();
}

#[test]
fn t1_unchanged_is_checked_again_after_the_data_is_synced() {
    // The target is edited in place after the sync: the held fd's stamp differs.
    let fx = Fx::new();
    fx.write("f", b"aaaa");
    let options = WriteOptions::new().with_expect(Expect::Unchanged(stamp_of(&fx, &["f"])));
    let target = fx.root.join("f");
    let hook_target = target.clone();
    let hook = RaceHook::on(move |point, _| {
        if point == Point::AfterSync {
            std::thread::sleep(std::time::Duration::from_millis(20));
            fs::write(&hook_target, b"edited in place, longer").unwrap();
        }
    });
    assert_eq!(put_kind(&fx, &["f"], &options), K::Changed);
    drop(hook);
    assert_eq!(fs::read(&target).unwrap(), b"edited in place, longer");
    assert!(temps(&fx.root).is_empty());
    // The target is replaced by another file (a new inode) after the sync: the name no longer matches.
    let options = WriteOptions::new().with_expect(Expect::Unchanged(stamp_of(&fx, &["f"])));
    let (root, swap) = (fx.root.clone(), fx.root.join("swap"));
    let _hook = RaceHook::on(move |point, name| {
        if point == Point::AfterSync {
            fs::write(&swap, b"another file").unwrap();
            fs::rename(&swap, root.join(name)).unwrap();
        }
    });
    assert_eq!(put_kind(&fx, &["f"], &options), K::Changed);
    assert_eq!(fs::read(&target).unwrap(), b"another file");
    assert!(temps(&fx.root).is_empty());
}

#[test]
fn t2_a_level_made_by_someone_else_is_not_counted_against_the_bounds() {
    let fx = Fx::new();
    let (root, made) = (fx.root.clone(), std::cell::Cell::new(false));
    let _hook = RaceHook::on(move |point, name| {
        // After `l0` is made, another process makes `l0/l1`.
        if point == Point::AfterMkdir && name == "l0" && !made.replace(true) {
            fs::create_dir(root.join("l0/l1")).unwrap();
        }
    });
    let options = WriteOptions::new().with_create_dirs(true);
    // Three levels are missing at the start and the grant allows three; one is made by the other process.
    let report = unix::write(
        &fx.base,
        &wrest(&["l0", "l1", "l2", "f"]),
        b"x",
        &options,
        Some(3),
    )
    .unwrap();
    assert_eq!(report.created_dirs, 2, "l0 and l2; l1 was not made here");
    // A write that needs four is refused before the first `mkdirat`.
    let error = unix::write(
        &fx.base,
        &wrest(&["m0", "m1", "m2", "m3", "f"]),
        b"x",
        &options,
        Some(3),
    )
    .unwrap_err();
    assert_eq!(error.kind(), K::Changed);
    assert!(!fx.root.join("m0").exists());
}

#[test]
fn h62b_the_umask_applies_to_a_new_file() {
    const CHILD: &str = "FS_SANDBOX_UMASK_CHILD";
    // The child writes a sentinel after its assertion, so a child that ran no test (a renamed test) is caught.
    if let Some(sentinel) = std::env::var_os(CHILD) {
        rustix::process::umask(rustix::fs::Mode::from_bits_truncate(0o077));
        let fx = Fx::new();
        put(&fx, &["private.txt"], b"x", &WriteOptions::new()).unwrap();
        assert_eq!(mode_of(&fx.root.join("private.txt")), 0o600);
        fs::write(sentinel, b"umask 077 checked").unwrap();
        return;
    }
    // The umask is process-wide, so the check runs in a child test process.
    let test = concat!(module_path!(), "::h62b_the_umask_applies_to_a_new_file");
    let test = test.split_once("::").unwrap().1;
    let dir = tempfile::tempdir().unwrap();
    let sentinel = dir.path().join("sentinel");
    let status = Command::new(std::env::current_exe().unwrap())
        .args([test, "--exact", "--nocapture"])
        .env(CHILD, &sentinel)
        .status()
        .unwrap();
    assert!(status.success(), "the child run failed");
    assert_eq!(
        fs::read(&sentinel).unwrap(),
        b"umask 077 checked",
        "the child did not run the check"
    );
}

/// N1: on a file system with a small name limit, the temp name is retried with a short stem, and the write
/// does not fail after the folders were made.
#[test]
fn n1_a_small_name_limit_gets_a_short_temp_name() {
    let fx = Fx::new();
    let long = "n".repeat(100);
    {
        let _limit = ForceNameMax::on(60);
        let options = WriteOptions::new().with_create_dirs(true);
        let report = put(&fx, &["a", &long], b"data", &options).unwrap();
        assert_eq!(report.created_dirs, 1);
        // An overwrite goes the same way.
        put(&fx, &["a", &long], b"more", &WriteOptions::new()).unwrap();
    }
    assert_eq!(fs::read(fx.root.join("a").join(&long)).unwrap(), b"more");
    assert!(temps(&fx.root).is_empty());
    // A limit so small that even the short name does not fit is an error, with nothing left behind.
    let _limit = ForceNameMax::on(10);
    assert_eq!(
        put(&fx, &["b"], b"x", &WriteOptions::new())
            .unwrap_err()
            .kind(),
        K::Io
    );
    assert!(temps(&fx.root).is_empty());
}

// ------------------------------------------------------------------------------------------- B1 (H82 to H90)

/// H82: a child whose name starts with `~` opens (D204).
#[test]
fn h82_a_child_named_with_a_leading_tilde_opens() {
    let fx = Fx::new();
    fx.write("d/~$doc.docx", b"x");
    let dir = listing_dir(&fx, &["d"]);
    assert!(dir.open_file("~$doc.docx").is_ok());
}

/// H85: the chain of `SandboxDir::open_dir` stops at `MAX_COMPONENTS` (D205).
#[test]
fn h85_open_dir_past_the_component_limit_is_refused() {
    let fx = Fx::new();
    let parts = vec!["a"; super::super::MAX_COMPONENTS];
    fs::create_dir_all(fx.root.join(parts.join("/")).join("a")).unwrap();
    let deepest = listing_dir(&fx, &parts);
    assert_eq!(deepest.depth(), super::super::MAX_COMPONENTS);
    assert_eq!(
        deepest.open_dir("a").unwrap_err().kind(),
        K::TooManyComponents
    );
    let shallower = listing_dir(&fx, &parts[..parts.len() - 1]);
    assert!(shallower.open_dir("a").is_ok());
}

/// H86: replacing an executable file reports it, a plain file and a new one do not (D206).
#[test]
fn h86_a_write_reports_whether_the_replaced_file_was_executable() {
    let fx = Fx::new();
    fx.write("run.sh", b"#!/bin/sh\n");
    fs::set_permissions(fx.root.join("run.sh"), fs::Permissions::from_mode(0o755)).unwrap();
    fx.write("plain.txt", b"x");
    fs::set_permissions(fx.root.join("plain.txt"), fs::Permissions::from_mode(0o644)).unwrap();
    let report = put(&fx, &["run.sh"], b"new", &WriteOptions::new()).unwrap();
    assert!(report.executable);
    assert_eq!(mode_of(&fx.root.join("run.sh")) & 0o111, 0o111);
    assert!(
        !put(&fx, &["plain.txt"], b"new", &WriteOptions::new())
            .unwrap()
            .executable
    );
    assert!(
        !put(&fx, &["fresh"], b"new", &WriteOptions::new())
            .unwrap()
            .executable
    );
}

/// H87: a pipe or a socket is `NotRegular` from the look at its type, and the file is never opened (D206).
#[test]
fn h87_a_pipe_and_a_socket_are_refused_before_any_open() {
    let fx = Fx::new();
    let _listener = UnixListener::bind(fx.root.join("sock")).unwrap();
    let made = Command::new("mkfifo").arg(fx.root.join("pipe")).status();
    let mut targets = vec!["sock"];
    if made.is_ok_and(|status| status.success()) {
        targets.push("pipe");
    }
    let dir = listing_dir(&fx, &[]);
    for target in targets {
        unix::take_final_opens();
        assert_eq!(
            resolve(&fx.base, &rest(&[target]), How::Read)
                .unwrap_err()
                .kind(),
            K::NotRegular,
            "{target}"
        );
        assert_eq!(child_kind(&dir, target, How::Read), K::NotRegular);
        assert_eq!(
            put_kind(&fx, &[target], &WriteOptions::new()),
            K::NotRegular
        );
        assert_eq!(unix::take_final_opens(), 0, "{target}");
    }
    // An ordinary file still opens, and is counted.
    fx.write("f", b"x");
    unix::take_final_opens();
    assert!(resolve(&fx.base, &rest(&["f"]), How::Read).is_ok());
    assert_eq!(unix::take_final_opens(), 1);
}

/// H88: `link_count` is what the file has now.
#[test]
fn h88_link_count_follows_hard_links() {
    let fx = Fx::new();
    fx.write("a", b"x");
    let open = || match resolve(&fx.base, &rest(&["a"]), How::Read).unwrap() {
        Resolved::File(file) => file,
        other => panic!("not a file: {other:?}"),
    };
    assert_eq!(open().link_count(), Some(1));
    fs::hard_link(fx.root.join("a"), fx.root.join("b")).unwrap();
    assert_eq!(open().link_count(), Some(2));
}

#[cfg(any(target_os = "linux", target_os = "android"))]
mod linux {
    use rustix::io::Errno;

    use super::super::super::error::SandboxErrorKind as K;
    use super::super::super::linux::{Action, SPECIAL_MAGIC, is_special_magic, openat2_errno};

    #[test]
    fn a_magic_with_bit_31_set_matches_in_its_signed_32_bit_form() {
        // armv7 and i686 report `f_type` as an `i32`: 0xde5e81e4 arrives negative.
        let negative = i32::from_ne_bytes(0xde5e_81e4_u32.to_ne_bytes());
        assert!(negative < 0);
        assert!(is_special_magic(i128::from(negative)));
        assert!(is_special_magic(0xde5e_81e4));
        // Every magic matches in both forms, and an ordinary file system matches in neither.
        for magic in SPECIAL_MAGIC {
            let signed = i32::from_ne_bytes(u32::try_from(magic).unwrap().to_ne_bytes());
            assert!(is_special_magic(i128::from(signed)), "{magic:#x}");
        }
        assert!(!is_special_magic(0xef53)); // ext4
        assert!(!is_special_magic(0x0102_1994)); // tmpfs
    }

    #[test]
    fn the_openat2_errno_table() {
        for (errno, want) in [
            (Errno::LOOP, Action::Map(K::Symlink)),
            (Errno::XDEV, Action::Map(K::Symlink)),
            (Errno::NOTDIR, Action::Map(K::NotADirectory)),
            (Errno::NOENT, Action::Map(K::NotFound)),
            (Errno::NXIO, Action::Map(K::NotRegular)),
            (Errno::AGAIN, Action::Retry),
            (Errno::NOSYS, Action::Latch),
            (Errno::PERM, Action::Latch),
            (Errno::INVAL, Action::Latch),
            (Errno::TOOBIG, Action::Latch),
            (Errno::ACCESS, Action::Io),
            (Errno::IO, Action::Io),
            (Errno::MFILE, Action::Io),
            (Errno::NAMETOOLONG, Action::Io),
        ] {
            assert_eq!(openat2_errno(errno), want, "{errno:?}");
        }
    }

    #[test]
    fn the_file_system_magic_numbers_are_unique() {
        for (i, magic) in SPECIAL_MAGIC.iter().enumerate() {
            assert!(!SPECIAL_MAGIC[i + 1..].contains(magic), "{magic:#x} twice");
        }
        assert_eq!(SPECIAL_MAGIC.len(), 25);
        // The constants that name the worst offenders are in the list.
        for must in [0x9fa0, 0x6265_6572, 0x0187] {
            assert!(SPECIAL_MAGIC.contains(&must), "{must:#x}");
        }
    }
}

#[cfg(target_vendor = "apple")]
mod apple {
    use super::super::super::apple::is_special_name;

    #[test]
    fn devfs_and_autofs_are_special() {
        assert!(is_special_name("devfs") && is_special_name("autofs"));
        assert!(!is_special_name("apfs") && !is_special_name("hfs") && !is_special_name(""));
    }
}
