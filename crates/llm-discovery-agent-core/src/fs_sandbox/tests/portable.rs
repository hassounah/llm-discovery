//! Unit tests of the Windows best-effort resolver (`portable.rs`, step 7).
//!
//! The resolver is written on `std::fs`, so these run on every OS, with the two Windows-only attribute reads
//! standing in on unix (a symlink is the link case; the reparse attribute is covered by the pure `classify`,
//! H73). They use `Rest::for_test`, which skips the lexical deny, so they show what the resolver itself refuses.
//! The race hooks (H61b) and the no-hard-links fallback are `cfg(test)` thread-locals.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::fmt::Debug;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use tempfile::TempDir;

use super::super::canonical::{CanonicalDir, counter};
use super::super::error::{DenyKind, Op, SandboxErrorKind as K};
use super::super::fold;
use super::super::permit::Rest;
use super::super::portable::{
    self, Fail, Opened, check_real, classify, hooks, link_unsupported, pin, real_matches,
    temp_name, valid_component,
};
use super::super::{
    EntryKind, Expect, How, MAX_NEW_DIRS, WriteOptions, WriteOutcome, is_temp_name,
};

/// A canonical base dir inside a temp dir.
struct Fx {
    tmp: TempDir,
    root: PathBuf,
    base: CanonicalDir,
}

impl Fx {
    fn new() -> Self {
        let tmp = tempfile::tempdir().unwrap();
        let root = fs::canonicalize(tmp.path()).unwrap().join("root");
        fs::create_dir(&root).unwrap();
        let base = CanonicalDir::new(&root).unwrap();
        Fx { tmp, root, base }
    }

    fn write(&self, rel: &str, bytes: &[u8]) {
        let path = self.root.join(rel);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, bytes).unwrap();
    }

    fn dir(&self, rel: &str) {
        fs::create_dir_all(self.root.join(rel)).unwrap();
    }

    fn rest(parts: &[&str], op: Op) -> Rest {
        Rest::for_test(parts.iter().map(|p| (*p).to_owned()).collect(), op)
    }

    fn open(&self, parts: &[&str], how: How) -> Result<Opened, Fail> {
        portable::open(&self.base, &Self::rest(parts, Op::Read), how)
    }

    fn read(&self, parts: &[&str]) -> Result<Opened, Fail> {
        self.open(parts, How::Read)
    }

    fn handle(&self, parts: &[&str]) -> portable::DirHandle {
        match self.open(parts, How::Dir).unwrap() {
            Opened::Dir(handle) => handle,
            other => panic!("not a dir: {other:?}"),
        }
    }

    /// The folded entry components plus `below`, as a `SandboxDir::full` holds them.
    fn full(&self, below: &[&str]) -> Vec<String> {
        self.base
            .components()
            .into_iter()
            .map(fold::fold)
            .chain(below.iter().map(|c| fold::fold(c)))
            .collect()
    }

    fn put(
        &self,
        parts: &[&str],
        data: &[u8],
        options: &WriteOptions,
    ) -> Result<WriteOutcomeAndSize, K> {
        let rest = Self::rest(parts, Op::Write);
        portable::write(&self.base, &rest, data, options, None)
            .map(|report| (report.outcome, report.size, report.created_dirs))
            .map_err(|error| error.kind())
    }

    /// Every file name directly in `rel`.
    fn names(&self, rel: &str) -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(self.root.join(rel))
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort();
        names
    }
}

type WriteOutcomeAndSize = (WriteOutcome, u64, usize);

/// The refusal of a failed step; an operating-system error is a test failure.
fn refused<T: Debug>(result: Result<T, Fail>) -> K {
    match result.unwrap_err() {
        Fail::Kind(kind) => kind,
        Fail::Io(source) | Fail::IoAt(_, source) => {
            panic!("an I/O error, not a refusal: {source}")
        }
    }
}

fn contents(opened: Opened) -> Vec<u8> {
    match opened {
        Opened::File { mut file, size, .. } => {
            let mut bytes = Vec::new();
            std::io::Read::read_to_end(&mut file, &mut bytes).unwrap();
            assert_eq!(size, bytes.len() as u64);
            bytes
        }
        other => panic!("not a file: {other:?}"),
    }
}

// ---- the pure parts (H73 and the helpers) ----

#[test]
fn h73_a_link_is_a_symlink_and_any_other_reparse_point_is_a_reparse_point() {
    assert_eq!(classify(0, false), None);
    assert_eq!(classify(0x20, false), None, "ARCHIVE alone is plain");
    assert_eq!(classify(0x10, false), None, "DIRECTORY alone is plain");
    assert_eq!(classify(0x400, false), Some(K::ReparsePoint));
    assert_eq!(classify(0x400 | 0x10, false), Some(K::ReparsePoint));
    assert_eq!(classify(0x1000 | 0x400, false), Some(K::ReparsePoint));
    // A symlink or junction carries the reparse attribute too, and is still a `Symlink`.
    assert_eq!(classify(0x400, true), Some(K::Symlink));
    assert_eq!(classify(0, true), Some(K::Symlink));
}

#[test]
fn a_component_is_one_plain_name() {
    for good in ["a", "a b", "..a", "a..", ".hidden", "é"] {
        assert!(valid_component(good), "{good}");
    }
    for bad in ["", ".", "..", "a/b", "a\0b", "/x"] {
        assert!(!valid_component(bad), "{bad:?}");
    }
    // `\` and `:` are name characters on unix, and a drive or a separator on Windows.
    assert_eq!(valid_component("C:"), !cfg!(windows));
    assert_eq!(valid_component("a\\b"), !cfg!(windows));
}

#[test]
fn the_real_path_equals_the_expected_one_component_by_component() {
    let expected = ["c", "base", "sub"];
    assert!(real_matches(&["c", "base", "sub"], &expected, false));
    assert!(!real_matches(&["c", "base"], &expected, false));
    assert!(!real_matches(&["c", "base", "sub", "x"], &expected, false));
    assert!(!real_matches(&["c", "Base", "sub"], &expected, false));
    assert!(real_matches(&["c", "Base", "SUB"], &expected, true));
    assert!(!real_matches(&["c", "other", "sub"], &expected, true));
}

#[test]
fn a_temp_name_is_recognised_and_fits_a_file_name() {
    let name = temp_name("notes.txt", 0xabc);
    assert_eq!(name, ".notes.txt.0000000000000abc.tmp");
    assert!(is_temp_name(&name));
    let long = "x".repeat(300);
    let cut = temp_name(&long, u64::MAX);
    assert!(cut.len() <= 255, "{}", cut.len());
    assert!(is_temp_name(&cut));
    // A cut never lands inside a character.
    let wide = "é".repeat(200);
    let cut = temp_name(&wide, 1);
    assert!(cut.len() <= 255 && is_temp_name(&cut), "{}", cut.len());
}

// ---- reading ----

#[test]
fn a_file_is_read_with_its_size_and_a_stamp() {
    let fx = Fx::new();
    fx.write("a/b.txt", b"hello");
    let Opened::File { stamp, size, .. } = fx.read(&["a", "b.txt"]).unwrap() else {
        panic!("not a file");
    };
    assert_eq!(size, 5);
    assert_eq!(stamp, {
        let Opened::File { stamp, .. } = fx.read(&["a", "b.txt"]).unwrap() else {
            panic!("not a file");
        };
        stamp
    });
    assert_eq!(contents(fx.read(&["a", "b.txt"]).unwrap()), b"hello");
}

#[test]
fn a_changed_file_has_another_stamp() {
    let fx = Fx::new();
    fx.write("f", b"one");
    let Opened::File { stamp: before, .. } = fx.read(&["f"]).unwrap() else {
        panic!("not a file");
    };
    fx.write("f", b"three");
    let Opened::File { stamp: after, .. } = fx.read(&["f"]).unwrap() else {
        panic!("not a file");
    };
    assert_ne!(before, after);
}

#[test]
fn what_is_not_there_or_not_a_file_is_refused() {
    let fx = Fx::new();
    fx.write("a/f", b"x");
    assert_eq!(refused(fx.read(&["nope"])), K::NotFound);
    assert_eq!(refused(fx.read(&["nope", "f"])), K::NotFound);
    assert_eq!(refused(fx.read(&["a"])), K::NotRegular);
    assert_eq!(refused(fx.read(&["a", "f", "g"])), K::NotADirectory);
    assert_eq!(refused(fx.read(&[])), K::NotRegular);
    assert_eq!(refused(fx.open(&["a", "f"], How::Dir)), K::NotADirectory);
    assert_eq!(refused(fx.open(&["nope"], How::Dir)), K::NotFound);
}

#[test]
fn a_component_that_is_not_a_plain_name_is_an_internal_error() {
    let fx = Fx::new();
    fx.write("f", b"x");
    for parts in [&["..", "f"][..], &["."], &["a/b"], &[""]] {
        assert_eq!(refused(fx.read(parts)), K::Internal, "{parts:?}");
        assert_eq!(refused(fx.open(parts, How::Dir)), K::Internal, "{parts:?}");
    }
    let rest = Fx::rest(&["..", "x"], Op::Write);
    let how = How::WriteParent {
        create_dirs: true,
        grant_new_dirs: None,
    };
    assert_eq!(refused(portable::open(&fx.base, &rest, how)), K::Internal);
    assert!(!fx.tmp.path().join("x").exists());
}

#[cfg(unix)]
#[test]
fn a_link_in_the_way_is_refused_wherever_it_is() {
    use std::os::unix::fs::symlink;
    let fx = Fx::new();
    fx.write("real/f", b"secret");
    symlink(fx.root.join("real"), fx.root.join("dirlink")).unwrap();
    symlink(fx.root.join("real/f"), fx.root.join("filelink")).unwrap();
    assert_eq!(refused(fx.read(&["dirlink", "f"])), K::Symlink);
    assert_eq!(refused(fx.read(&["filelink"])), K::Symlink);
    assert_eq!(refused(fx.open(&["dirlink"], How::Dir)), K::Symlink);
    let rest = Fx::rest(&["dirlink", "new"], Op::Write);
    let how = How::WriteParent {
        create_dirs: false,
        grant_new_dirs: None,
    };
    assert_eq!(refused(portable::open(&fx.base, &rest, how)), K::Symlink);
    assert_eq!(
        fx.put(&["filelink"], b"x", &WriteOptions::new()),
        Err(K::Symlink)
    );
    assert_eq!(fs::read(fx.root.join("real/f")).unwrap(), b"secret");
}

#[test]
fn the_base_dir_is_pinned_by_identity() {
    let fx = Fx::new();
    fx.write("f", b"x");
    assert!(pin(&fx.base).is_ok());
    assert!(fx.read(&["f"]).is_ok());
    fs::remove_dir_all(&fx.root).unwrap();
    assert_eq!(refused(pin(&fx.base)), K::RootChanged);
    assert_eq!(refused(fx.read(&["f"])), K::RootChanged);
    // A plain file where the dir was.
    fs::write(&fx.root, b"x").unwrap();
    assert_eq!(refused(pin(&fx.base)), K::RootChanged);
}

#[cfg(unix)]
#[test]
fn a_base_dir_replaced_by_a_link_is_a_changed_root() {
    use std::os::unix::fs::symlink;
    let fx = Fx::new();
    let elsewhere = fx.tmp.path().join("elsewhere");
    fs::create_dir(&elsewhere).unwrap();
    fs::remove_dir(&fx.root).unwrap();
    symlink(&elsewhere, &fx.root).unwrap();
    assert_eq!(refused(pin(&fx.base)), K::RootChanged);
}

#[test]
fn the_deny_runs_on_the_real_path_before_the_equality() {
    let fx = Fx::new();
    fx.write(".ssh/id", b"k");
    let path = fx.root.join(".ssh/id");
    let protected = Default::default();
    let base = fx.base.components();
    // Right place, secret name: denied.
    let mut expected = base.clone();
    expected.extend([".ssh", "id"]);
    assert_eq!(
        refused(check_real(&path, &expected, None, Op::Read, &protected)),
        K::Denied(DenyKind::Secret)
    );
    // Wrong expectation as well: still the deny first (S-L5), never `Alias`.
    let mut wrong = base.clone();
    wrong.extend(["elsewhere", "id"]);
    assert_eq!(
        refused(check_real(&path, &wrong, None, Op::Read, &protected)),
        K::Denied(DenyKind::Secret)
    );
    // A plain name with the wrong expectation is an alias.
    fx.write("plain/id", b"k");
    assert_eq!(
        refused(check_real(
            &fx.root.join("plain/id"),
            &wrong,
            None,
            Op::Read,
            &protected
        )),
        K::Alias
    );
    // The tail (a write target's name) is part of the deny.
    let mut parent = base;
    parent.push(".ssh");
    assert!(check_real(&fx.root.join(".ssh"), &parent, None, Op::Read, &protected).is_err());
    fx.dir("plain2");
    let mut parent = fx.base.components();
    parent.push("plain2");
    assert_eq!(
        refused(check_real(
            &fx.root.join("plain2"),
            &parent,
            Some(".aws"),
            Op::Read,
            &protected
        )),
        K::Denied(DenyKind::Secret)
    );
}

#[test]
fn a_path_that_cannot_be_read_back_is_refused_not_passed() {
    let fx = Fx::new();
    let base = fx.base.components();
    let gone = fx.root.join("gone");
    let protected = Default::default();
    assert_eq!(
        refused(check_real(&gone, &base, None, Op::Read, &protected)),
        K::NotFound
    );
}

/// H66 (the unit half): with the shape rule bypassed, the 8.3 name of a deny file opens, and the real path read
/// back (the long name) is `Denied(Secret)`. A volume with 8.3 names off cannot open it, and the row passes
/// without a check (the integration row, which needs no 8.3 support, still runs).
#[cfg(windows)]
#[test]
fn h66_an_8_3_name_is_denied_on_the_real_path() {
    let fx = Fx::new();
    fx.write("credentials.json", b"k");
    match fx.read(&["CREDEN~1.JSO"]) {
        Err(Fail::Kind(K::NotFound)) => {}
        other => assert_eq!(refused(other), K::Denied(DenyKind::Secret)),
    }
}

#[test]
fn the_resolver_counts_its_entries() {
    let fx = Fx::new();
    fx.write("f", b"x");
    counter::reset();
    fx.read(&["f"]).unwrap();
    assert!(counter::count() >= 1);
}

#[test]
fn h39c_a_denied_child_leaves_the_resolver_counter_at_zero() {
    let fx = Fx::new();
    fx.write("d/.ssh/id", b"k");
    fx.write("d/ok", b"x");
    let handle = fx.handle(&["d"]);
    let full = fx.full(&["d"]);
    counter::reset();
    for name in [".ssh", "..", "", "a/b"] {
        portable::child(&handle, &full, &fx.base, name, How::Dir).unwrap_err();
    }
    assert_eq!(counter::count(), 0);
    portable::child(&handle, &full, &fx.base, "ok", How::Read).unwrap();
    assert_eq!(counter::sites(), ["open_child"]);
}

// ---- directories and listing ----

#[test]
fn a_dir_is_opened_and_its_names_are_listed_sorted_and_bounded() {
    let fx = Fx::new();
    // No two names differ only in case: macOS and Windows file systems would make them one file.
    for name in ["b", "a", "c", "Z"] {
        fx.write(&format!("d/{name}"), b"xy");
    }
    fx.dir("d/sub");
    let handle = fx.handle(&["d"]);
    assert_eq!(handle.below, ["d"]);
    let listing = portable::list(&handle, &fx.full(&["d"]), 100).unwrap();
    let names: Vec<_> = listing.entries.iter().map(|e| e.display_name()).collect();
    assert_eq!(names, ["Z", "a", "b", "c", "sub"], "bytewise order");
    assert!(!listing.truncated);
    let kinds: Vec<_> = listing.entries.iter().map(|e| e.kind()).collect();
    assert_eq!(kinds[0], EntryKind::File);
    assert_eq!(kinds[4], EntryKind::Dir);
    assert_eq!(listing.entries[0].size(), 2);
    assert_eq!(listing.entries[4].size(), 0);
    assert!(listing.entries.iter().all(|e| !e.other_mount()));
    let cut = portable::list(&handle, &fx.full(&["d"]), 2).unwrap();
    assert_eq!(cut.entries.len(), 2);
    assert!(cut.truncated);
    assert_eq!(cut.entries[0].name(), Some("Z"));
    let exact = portable::list(&handle, &fx.full(&["d"]), 5).unwrap();
    assert!(!exact.truncated);
}

#[test]
fn the_entry_dir_itself_can_be_opened_and_listed() {
    let fx = Fx::new();
    fx.write("f", b"x");
    let handle = fx.handle(&[]);
    assert!(handle.below.is_empty());
    let listing = portable::list(&handle, &fx.full(&[]), 10).unwrap();
    assert_eq!(listing.entries.len(), 1);
}

#[test]
fn a_listing_marks_temp_names_and_denied_names() {
    let fx = Fx::new();
    fx.write(".notes.0123456789abcdef.tmp", b"x");
    fx.write(".ssh/id", b"x");
    fx.write("plain", b"x");
    let handle = fx.handle(&[]);
    let listing = portable::list(&handle, &fx.full(&[]), 10).unwrap();
    let by_name = |name: &str| {
        listing
            .entries
            .iter()
            .find(|e| e.name() == Some(name))
            .unwrap()
    };
    assert!(by_name(".notes.0123456789abcdef.tmp").is_temp());
    assert!(!by_name("plain").is_temp());
    assert_eq!(by_name(".ssh").denied(), Some(DenyKind::Secret));
    assert_eq!(by_name("plain").denied(), None);
}

#[cfg(unix)]
#[test]
fn a_link_in_a_listing_is_a_symlink_that_is_never_followed() {
    use std::os::unix::fs::symlink;
    let fx = Fx::new();
    fx.write("target", b"x");
    symlink(fx.root.join("target"), fx.root.join("link")).unwrap();
    let handle = fx.handle(&[]);
    let listing = portable::list(&handle, &fx.full(&[]), 10).unwrap();
    let link = listing
        .entries
        .iter()
        .find(|e| e.name() == Some("link"))
        .unwrap();
    assert_eq!(link.kind(), EntryKind::Symlink);
    assert_eq!(link.size(), 0);
}

#[test]
fn a_dir_that_changed_since_it_was_opened_is_not_listed() {
    let fx = Fx::new();
    fx.dir("d");
    let handle = fx.handle(&["d"]);
    fs::remove_dir(fx.root.join("d")).unwrap();
    assert!(matches!(
        portable::list(&handle, &fx.full(&["d"]), 10),
        Err(Fail::Kind(K::RootChanged))
    ));
}

#[test]
fn a_child_is_opened_below_a_dir_as_a_file_or_a_dir() {
    let fx = Fx::new();
    fx.write("d/f", b"inner");
    fx.dir("d/sub");
    let handle = fx.handle(&["d"]);
    let full = fx.full(&["d"]);
    let file = portable::child(&handle, &full, &fx.base, "f", How::Read).unwrap();
    assert_eq!(contents(file), b"inner");
    let Opened::Dir(sub) = portable::child(&handle, &full, &fx.base, "sub", How::Dir).unwrap()
    else {
        panic!("not a dir");
    };
    assert_eq!(sub.below, ["d", "sub"]);
    assert_eq!(
        refused(portable::child(&handle, &full, &fx.base, "f", How::Dir)),
        K::NotADirectory
    );
    assert_eq!(
        refused(portable::child(&handle, &full, &fx.base, "sub", How::Read)),
        K::NotRegular
    );
    assert_eq!(
        refused(portable::child(&handle, &full, &fx.base, "nope", How::Read)),
        K::NotFound
    );
}

#[test]
fn a_child_that_is_denied_is_refused_before_it_is_touched() {
    let fx = Fx::new();
    fx.write("d/.ssh/id", b"k");
    fx.write("d/.aws", b"k");
    let handle = fx.handle(&["d"]);
    let full = fx.full(&["d"]);
    for (name, how) in [(".ssh", How::Dir), (".aws", How::Read)] {
        assert_eq!(
            refused(portable::child(&handle, &full, &fx.base, name, how)),
            K::Denied(DenyKind::Secret),
            "{name}"
        );
    }
    // The secret dir cannot be opened as a dir either, so there is no handle to read `id` through.
    assert_eq!(
        refused(fx.open(&["d", ".ssh"], How::Dir)),
        K::Denied(DenyKind::Secret)
    );
    assert_eq!(
        refused(fx.read(&["d", ".ssh", "id"])),
        K::Denied(DenyKind::Secret)
    );
}

#[test]
fn a_child_name_that_is_not_plain_and_a_write_parent_are_internal_errors() {
    let fx = Fx::new();
    fx.dir("d");
    let handle = fx.handle(&["d"]);
    let full = fx.full(&["d"]);
    for name in ["..", ".", "", "a/b"] {
        assert_eq!(
            refused(portable::child(&handle, &full, &fx.base, name, How::Read)),
            K::Internal,
            "{name:?}"
        );
    }
    let how = How::WriteParent {
        create_dirs: false,
        grant_new_dirs: None,
    };
    assert_eq!(
        refused(portable::child(&handle, &full, &fx.base, "x", how)),
        K::Internal
    );
}

#[cfg(unix)]
#[test]
fn a_child_that_is_a_link_is_refused() {
    use std::os::unix::fs::symlink;
    let fx = Fx::new();
    fx.write("d/real", b"x");
    symlink(fx.root.join("d/real"), fx.root.join("d/link")).unwrap();
    let handle = fx.handle(&["d"]);
    let full = fx.full(&["d"]);
    assert_eq!(
        refused(portable::child(&handle, &full, &fx.base, "link", How::Read)),
        K::Symlink
    );
}

#[test]
fn a_child_of_a_dir_that_was_replaced_is_refused() {
    let fx = Fx::new();
    fx.write("d/f", b"x");
    let handle = fx.handle(&["d"]);
    let full = fx.full(&["d"]);
    fs::remove_dir_all(fx.root.join("d")).unwrap();
    assert_eq!(
        refused(portable::child(&handle, &full, &fx.base, "f", How::Read)),
        K::RootChanged
    );
}

// ---- writing ----

#[test]
fn a_new_file_is_created_and_an_existing_one_is_replaced() {
    let fx = Fx::new();
    assert_eq!(
        fx.put(&["f.txt"], b"one", &WriteOptions::new()),
        Ok((WriteOutcome::Created, 3, 0))
    );
    assert_eq!(fs::read(fx.root.join("f.txt")).unwrap(), b"one");
    assert_eq!(
        fx.put(&["f.txt"], b"three", &WriteOptions::new()),
        Ok((WriteOutcome::Overwrote { old_size: 3 }, 5, 0))
    );
    assert_eq!(fs::read(fx.root.join("f.txt")).unwrap(), b"three");
    assert_eq!(fx.names(""), ["f.txt"], "no temp file is left");
}

#[test]
fn an_empty_write_creates_an_empty_file() {
    let fx = Fx::new();
    assert_eq!(
        fx.put(&["e"], b"", &WriteOptions::new()),
        Ok((WriteOutcome::Created, 0, 0))
    );
    assert_eq!(fs::read(fx.root.join("e")).unwrap(), b"");
}

#[test]
fn expect_absent_refuses_an_existing_target_and_keeps_it() {
    let fx = Fx::new();
    fx.write("f", b"keep");
    let options = WriteOptions::new().with_expect(Expect::Absent);
    assert_eq!(fx.put(&["f"], b"new", &options), Err(K::AlreadyExists));
    assert_eq!(fs::read(fx.root.join("f")).unwrap(), b"keep");
    assert_eq!(fx.names(""), ["f"]);
    assert!(fx.put(&["g"], b"new", &options).is_ok());
}

#[test]
fn expect_unchanged_needs_the_same_stamp() {
    let fx = Fx::new();
    fx.write("f", b"one");
    let Opened::File { stamp, .. } = fx.read(&["f"]).unwrap() else {
        panic!("not a file");
    };
    let options = WriteOptions::new().with_expect(Expect::Unchanged(stamp));
    assert!(fx.put(&["f"], b"two", &options).is_ok());
    // The write changed the file, so the same stamp is now stale.
    assert_eq!(fx.put(&["f"], b"three", &options), Err(K::Changed));
    assert_eq!(fs::read(fx.root.join("f")).unwrap(), b"two");
    // A target that is gone is changed too.
    assert_eq!(fx.put(&["missing"], b"x", &options), Err(K::Changed));
    assert!(!fx.root.join("missing").exists());
    assert_eq!(fx.names(""), ["f"]);
}

/// A replace of the same size always changes the stamp, with no help from the clock: the replaced file's
/// last-write time is an hour ahead, so a fresh temp file's own time is earlier, and on NTFS the creation time
/// can be the old one (tunneling) and the time the same tick. The stamp from before the write must be stale
/// after it (CI a218dfb: the Windows test failed on a tick).
#[test]
fn a_same_size_replace_always_changes_the_stamp() {
    let fx = Fx::new();
    fx.write("f", b"one");
    let future = SystemTime::now() + Duration::from_secs(3600);
    fs::OpenOptions::new()
        .write(true)
        .open(fx.root.join("f"))
        .unwrap()
        .set_modified(future)
        .unwrap();
    let Opened::File { stamp: before, .. } = fx.read(&["f"]).unwrap() else {
        panic!("not a file");
    };
    let options = WriteOptions::new().with_expect(Expect::Unchanged(before));
    assert!(fx.put(&["f"], b"two", &options).is_ok());
    let Opened::File {
        stamp: after, size, ..
    } = fx.read(&["f"]).unwrap()
    else {
        panic!("not a file");
    };
    assert_eq!(size, 3);
    assert_ne!(after, before);
    assert!(fs::metadata(fx.root.join("f")).unwrap().modified().unwrap() > future);
    assert_eq!(fx.put(&["f"], b"six", &options), Err(K::Changed));
    assert_eq!(fs::read(fx.root.join("f")).unwrap(), b"two");
}

/// Without the future time: two same-size replaces in a row never give the same stamp twice.
#[test]
fn consecutive_same_size_replaces_give_distinct_stamps() {
    let fx = Fx::new();
    fx.write("f", b"aaa");
    let mut seen = Vec::new();
    for data in [b"bbb", b"ccc", b"ddd", b"eee"] {
        let Opened::File { stamp, .. } = fx.read(&["f"]).unwrap() else {
            panic!("not a file");
        };
        assert!(!seen.contains(&stamp), "a stamp came back after a replace");
        seen.push(stamp);
        let options = WriteOptions::new().with_expect(Expect::Unchanged(stamp));
        assert!(fx.put(&["f"], data, &options).is_ok());
    }
}

#[test]
fn a_write_to_a_dir_or_through_a_file_is_refused() {
    let fx = Fx::new();
    fx.write("a/f", b"x");
    assert_eq!(
        fx.put(&["a"], b"x", &WriteOptions::new()),
        Err(K::NotRegular)
    );
    assert_eq!(
        fx.put(&["a", "f", "g"], b"x", &WriteOptions::new()),
        Err(K::NotADirectory)
    );
    assert_eq!(fx.put(&[], b"x", &WriteOptions::new()), Err(K::NotRegular));
    assert_eq!(
        fx.put(&["nope", "g"], b"x", &WriteOptions::new()),
        Err(K::NotFound)
    );
    assert!(!fx.root.join("nope").exists());
}

#[test]
fn missing_folders_are_created_only_when_asked_and_counted() {
    let fx = Fx::new();
    let make = WriteOptions::new().with_create_dirs(true);
    assert_eq!(
        fx.put(&["a", "b", "c", "f"], b"x", &make),
        Ok((WriteOutcome::Created, 1, 3))
    );
    assert!(fx.root.join("a/b/c/f").is_file());
    // The existing levels are not counted.
    assert_eq!(
        fx.put(&["a", "b", "d", "f"], b"x", &make),
        Ok((WriteOutcome::Created, 1, 1))
    );
}

#[test]
fn too_many_new_folders_are_refused_before_the_first_is_made() {
    let fx = Fx::new();
    let make = WriteOptions::new().with_create_dirs(true);
    let deep: Vec<String> = (0..=MAX_NEW_DIRS).map(|i| format!("d{i}")).collect();
    let mut parts: Vec<&str> = deep.iter().map(String::as_str).collect();
    parts.push("f");
    assert_eq!(fx.put(&parts, b"x", &make), Err(K::TooManyNewDirs));
    assert!(fx.names("").is_empty(), "nothing was created");
    // Exactly the maximum is fine.
    let ok: Vec<String> = (0..MAX_NEW_DIRS).map(|i| format!("d{i}")).collect();
    let mut parts: Vec<&str> = ok.iter().map(String::as_str).collect();
    parts.push("f");
    assert_eq!(
        fx.put(&parts, b"x", &make),
        Ok((WriteOutcome::Created, 1, MAX_NEW_DIRS))
    );
}

#[test]
fn a_target_grant_bounds_the_new_folders() {
    let fx = Fx::new();
    let make = WriteOptions::new().with_create_dirs(true);
    let rest = Fx::rest(&["a", "b", "f"], Op::Write);
    let refused_kind = portable::write(&fx.base, &rest, b"x", &make, Some(1))
        .unwrap_err()
        .kind();
    assert_eq!(refused_kind, K::Changed);
    assert!(fx.names("").is_empty(), "the pre-count refuses first");
    let report = portable::write(&fx.base, &rest, b"x", &make, Some(2)).unwrap();
    assert_eq!(report.created_dirs, 2);
    // With no create_dirs a grant bound never matters.
    let rest = Fx::rest(&["c", "f"], Op::Write);
    let plain = WriteOptions::new();
    assert_eq!(
        portable::write(&fx.base, &rest, b"x", &plain, Some(0))
            .unwrap_err()
            .kind(),
        K::NotFound
    );
}

#[test]
fn the_write_parent_is_opened_for_the_resolver_seam() {
    let fx = Fx::new();
    fx.dir("p");
    let rest = Fx::rest(&["p", "f"], Op::Write);
    let how = How::WriteParent {
        create_dirs: false,
        grant_new_dirs: None,
    };
    let Opened::Parent(handle) = portable::open(&fx.base, &rest, how).unwrap() else {
        panic!("not a parent");
    };
    assert_eq!(handle.below, ["p"]);
    let rest = Fx::rest(&["new", "f"], Op::Write);
    let how = How::WriteParent {
        create_dirs: true,
        grant_new_dirs: None,
    };
    assert!(portable::open(&fx.base, &rest, how).is_ok());
    assert!(fx.root.join("new").is_dir());
}

#[test]
fn the_write_is_denied_on_the_real_path_with_the_target_name() {
    let fx = Fx::new();
    fx.dir("p");
    assert_eq!(
        fx.put(&["p", ".git"], b"x", &WriteOptions::new()),
        Err(K::Denied(DenyKind::AutoRun)),
        "an auto-run name is denied for a write"
    );
    assert!(!fx.root.join("p/.git").exists());
    assert!(fx.names("p").is_empty());
}

#[test]
fn h61b_a_file_that_appears_before_the_commit_is_kept_and_never_reported_created() {
    for strategy in ["hard_link", "no_hard_links"] {
        for (expect, wanted) in [
            (Expect::Absent, K::AlreadyExists),
            (Expect::Any, K::Changed),
        ] {
            let fx = Fx::new();
            let _fallback = (strategy == "no_hard_links").then(hooks::NoHardLinks::on);
            let _race = hooks::BeforeCommit::set(|target: &Path| {
                fs::write(target, b"theirs").unwrap();
            });
            let options = WriteOptions::new().with_expect(expect);
            assert_eq!(
                fx.put(&["f"], b"mine", &options),
                Err(wanted),
                "{strategy} {expect:?}"
            );
            assert_eq!(fs::read(fx.root.join("f")).unwrap(), b"theirs");
            assert_eq!(fx.names(""), ["f"], "the temp file is removed");
        }
    }
}

#[test]
fn a_volume_without_hard_links_falls_back_to_a_rename() {
    let fx = Fx::new();
    let _fallback = hooks::NoHardLinks::on();
    assert_eq!(
        fx.put(&["f"], b"one", &WriteOptions::new()),
        Ok((WriteOutcome::Created, 3, 0))
    );
    assert_eq!(fs::read(fx.root.join("f")).unwrap(), b"one");
    assert_eq!(fx.names(""), ["f"]);
}

#[test]
fn only_a_missing_feature_falls_back_from_hard_link_to_rename() {
    use std::io::{Error, ErrorKind};
    assert!(link_unsupported(&Error::from(ErrorKind::Unsupported)));
    assert!(!link_unsupported(&Error::from(ErrorKind::PermissionDenied)));
    assert!(!link_unsupported(&Error::from(ErrorKind::InvalidInput)));
    // The Windows codes count only on Windows (1 and 50 are other errors on unix).
    assert_eq!(
        link_unsupported(&Error::from_raw_os_error(1)),
        cfg!(windows)
    );
    assert_eq!(
        link_unsupported(&Error::from_raw_os_error(50)),
        cfg!(windows)
    );
}

#[test]
fn a_hard_link_error_that_is_not_a_missing_feature_fails_the_write() {
    let fx = Fx::new();
    let _denied = hooks::NoHardLinks::failing(std::io::ErrorKind::PermissionDenied);
    let result = fx.put(&["f"], b"x", &WriteOptions::new());
    assert_eq!(result.unwrap_err(), K::Io);
    assert!(!fx.root.join("f").exists(), "the target stays absent");
    assert!(fx.names("").is_empty(), "and no temp file is left");
}

#[test]
fn m1_unchanged_with_a_missing_level_is_changed_before_any_folder_is_made() {
    let fx = Fx::new();
    fx.write("f", b"x");
    let Opened::File { stamp, .. } = fx.read(&["f"]).unwrap() else {
        panic!("not a file");
    };
    let options = WriteOptions::new()
        .with_create_dirs(true)
        .with_expect(Expect::Unchanged(stamp));
    assert_eq!(fx.put(&["a", "b", "f"], b"y", &options), Err(K::Changed));
    assert_eq!(fx.names(""), ["f"], "no folder was made");
    // Existing levels are fine: the stamp is then checked at the target.
    fx.write("d/g", b"1");
    let Opened::File { stamp, .. } = fx.read(&["d", "g"]).unwrap() else {
        panic!("not a file");
    };
    let options = WriteOptions::new()
        .with_create_dirs(true)
        .with_expect(Expect::Unchanged(stamp));
    assert!(fx.put(&["d", "g"], b"2", &options).is_ok());
}

#[test]
fn t1_unchanged_is_checked_again_after_the_data_is_synced() {
    // Edited in place after the open-time check: the size (and so the stamp) moves.
    let fx = Fx::new();
    fx.write("f", b"one");
    let Opened::File { stamp, .. } = fx.read(&["f"]).unwrap() else {
        panic!("not a file");
    };
    let options = WriteOptions::new().with_expect(Expect::Unchanged(stamp));
    {
        let _race = hooks::BeforeRecheck::set(|target: &Path| {
            fs::write(target, b"someone else wrote more").unwrap();
        });
        assert_eq!(fx.put(&["f"], b"mine", &options), Err(K::Changed));
    }
    assert_eq!(
        fs::read(fx.root.join("f")).unwrap(),
        b"someone else wrote more"
    );
    assert_eq!(fx.names(""), ["f"], "no temp file is left");
    // Replaced by another file: the stamp differs too, and the other file is kept.
    let fx = Fx::new();
    fx.write("f", b"one");
    let Opened::File { stamp, .. } = fx.read(&["f"]).unwrap() else {
        panic!("not a file");
    };
    let options = WriteOptions::new().with_expect(Expect::Unchanged(stamp));
    let _race = hooks::BeforeRecheck::set(|target: &Path| {
        fs::remove_file(target).unwrap();
        fs::write(target, b"a replacement that is longer").unwrap();
    });
    assert_eq!(fx.put(&["f"], b"mine", &options), Err(K::Changed));
    assert_eq!(
        fs::read(fx.root.join("f")).unwrap(),
        b"a replacement that is longer"
    );
    assert_eq!(fx.names(""), ["f"]);
}

#[test]
fn a_failed_write_leaves_no_temp_file() {
    let fx = Fx::new();
    fx.write("f", b"keep");
    let options = WriteOptions::new().with_expect(Expect::Absent);
    let _ = fx.put(&["f"], b"x", &options);
    // The overwrite path: the target is replaced by a directory before the commit.
    let _race = hooks::BeforeCommit::set(|target: &Path| {
        fs::remove_file(target).unwrap();
        fs::create_dir(target).unwrap();
    });
    assert!(fx.put(&["f"], b"new", &WriteOptions::new()).is_err());
    assert_eq!(fx.names(""), ["f"]);
    assert!(fx.root.join("f").is_dir());
}
