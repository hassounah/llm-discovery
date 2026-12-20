//! Unit tests of the unix resolver (`unix.rs`, `linux.rs`, `apple.rs`). Steps 4 to 6 fill this file.
//!
//! Step 4: the pinned dir, `openat2` and the walk, the final open, the file-system check, the post-open real
//! path, and the resolver counters. Every scenario runs twice, once as the platform opens (`openat2` on Linux)
//! and once with the walk forced, and the two must agree (H63). The tests use `Rest::for_test`, which skips the
//! deny check, so they show what the resolver itself refuses.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::fs;
use std::os::fd::AsFd;
use std::os::unix::ffi::OsStringExt;
use std::os::unix::fs::{PermissionsExt, symlink};
use std::os::unix::net::UnixListener;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use tempfile::TempDir;

use super::super::canonical::{CanonicalDir, counter};
use super::super::deny::ProtectedSet;
use super::super::error::{DenyKind, Op, SandboxErrorKind as K};
use super::super::permit::Rest;
use super::super::unix::{self, ForceWalk, RealPathOverride, real_matches, resolve};
use super::super::{How, MAX_DISPLAY_BYTES, Resolved};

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
            relative: dir.relative().to_owned(),
            depth: dir.depth(),
        },
        Ok(Resolved::Parent(_)) => Got::Parent,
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
    assert_eq!(file.relative(), "a/f.txt");
    assert_eq!(file.size(), 5);
    assert!(file.entry().same_identity(&fx.base));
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
    assert!(listing_dir.entry().same_identity(&fx.base));
}

#[test]
fn a_hidden_character_in_the_relative_path_is_escaped() {
    let fx = Fx::new();
    let name = "a\u{202e}b";
    fx.write(&format!("{name}/f"), b"x");
    let Resolved::Dir(found) = resolve(&fx.base, &rest(&[name]), How::Dir).unwrap() else {
        panic!("not a dir");
    };
    assert_eq!(found.relative(), "a\\u{202E}b");
    // 60 characters of 3 bytes fit a file name, and escape to 480 bytes, which the display cap cuts.
    let long = "\u{200b}".repeat(60);
    fx.write(&format!("{long}/f"), b"x");
    let Resolved::Dir(found) = resolve(&fx.base, &rest(&[&long]), How::Dir).unwrap() else {
        panic!("not a dir");
    };
    assert!(found.relative().len() <= MAX_DISPLAY_BYTES);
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
fn the_post_open_real_path_deny_refuses_a_protected_dir() {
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
    assert!(text.starts_with("nope/f: refused"), "{text}");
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
    counter::reset();
    let _ = resolve(&fx.base, &rest(&["f"]), How::Read).unwrap();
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
