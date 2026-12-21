//! The tool rows (step 8): `open_file`, `open_dir`, `write_file` and the `SandboxDir` methods, through the
//! public API only. The rows that need a link, a FIFO or a unix mode are in `unix_tools`. The resolvers have
//! more detailed unit rows; these show what an app sees.

use std::io::Write;

use super::*;
use llm_discovery_agent_core::fs_sandbox::{
    DenyKind, EntryKind, ErrorClass, Expect, MAX_WRITE_BYTES, WriteOptions, WriteOutcome,
};

/// What the outside file holds. No error text may show it.
const MARKER: &str = "SECRETMARK-3b9e";

/// A dir next to the root, with the marker file in it.
fn outside(fx: &Fixture) -> PathBuf {
    let dir = fx.home.path().join("outside");
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("SECRET"), MARKER).unwrap();
    dir
}

/// A fixture with a file `rel` below the root.
fn put_file(fx: &Fixture, rel: &str, bytes: &[u8]) {
    let path = fx.root.path().join(rel);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, bytes).unwrap();
}

/// The names in `dir`, sorted, as the file system shows them.
fn names_in(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

/// W5 (UX-M10): `read_range` reads a part of the file at an absolute offset. A range in the middle, a range that
/// ends exactly at the end, one that crosses the end, one past the end and an empty one.
#[test]
fn w5_read_range_reads_a_part_at_an_offset() {
    let fx = Fixture::new();
    put_file(&fx, "r.txt", b"0123456789");
    let sandbox = fx.sandbox(Access::Read);
    let file = sandbox.open_file("r.txt").unwrap();
    // (offset, len, bytes, truncated)
    let rows: [(u64, usize, &[u8], bool); 8] = [
        (3, 4, b"3456", true),
        (6, 4, b"6789", false),
        (8, 10, b"89", false),
        (0, 10, b"0123456789", false),
        (0, 9, b"012345678", true),
        (10, 5, b"", false),
        (20, 5, b"", false),
        (0, 0, b"", true),
    ];
    for (offset, len, want, truncated) in rows {
        let range = file.read_range(offset, len).unwrap();
        assert_eq!(range.bytes, want, "offset {offset}, len {len}");
        assert_eq!(range.truncated, truncated, "offset {offset}, len {len}");
    }
    // A huge length allocates nothing beyond the file.
    let all = file.read_range(2, usize::MAX).unwrap();
    assert_eq!(
        (all.bytes.as_slice(), all.truncated),
        (&b"23456789"[..], false)
    );
}

/// W5 (B-L2): the range does not depend on the position of an earlier `read_capped`; on unix it does not move
/// that position either (on Windows `seek_read` does).
#[test]
fn w5_read_range_is_not_affected_by_the_cursor() {
    let fx = Fixture::new();
    put_file(&fx, "r.txt", b"0123456789");
    let sandbox = fx.sandbox(Access::Read);
    let mut file = sandbox.open_file("r.txt").unwrap();
    assert_eq!(file.read_capped(3).unwrap().bytes, b"012");
    assert_eq!(file.read_range(0, 2).unwrap().bytes, b"01");
    assert_eq!(file.read_range(5, 2).unwrap().bytes, b"56");
    if cfg!(unix) {
        // The positional reads left the cursor where `read_capped` put it: it reads one byte past its cap to
        // know whether the file goes on, so the cursor is at 4 and not at 3.
        assert_eq!(file.read_capped(3).unwrap().bytes, b"456");
    }
}

#[test]
fn h44_the_entry_itself_is_a_dir_and_never_a_file_or_a_write_target() {
    let fx = Fixture::new();
    let sandbox = fx.sandbox(Access::ReadWrite);
    let root = fx.root.display().trim_start_matches(r"\\?\").to_owned();
    let error = sandbox.open_file(&root).unwrap_err();
    assert_eq!(error.kind(), SandboxErrorKind::NotRegular);
    assert_template(&error, &root, &fx);
    let error = sandbox
        .write_file(&root, b"x", &WriteOptions::new())
        .unwrap_err();
    assert_eq!(error.kind(), SandboxErrorKind::NotRegular);
    let dir = sandbox.open_dir(&root).unwrap();
    assert_eq!(dir.depth(), 0);
    assert_eq!(dir.relative_display(), "");
    // The relative forms of the same dir: the entry itself is a dir, never a file or a write target.
    for input in [".", "./", &format!("{root}/")] {
        assert_eq!(
            sandbox.open_file(input).unwrap_err().kind(),
            SandboxErrorKind::NotRegular,
            "{input:?}"
        );
        assert_eq!(
            sandbox
                .write_file(input, b"x", &WriteOptions::new())
                .unwrap_err()
                .kind(),
            SandboxErrorKind::NotRegular,
            "{input:?}"
        );
    }
    assert_eq!(sandbox.open_dir(".").unwrap().depth(), 0);
    // Nothing was made or renamed.
    assert_eq!(names_in(fx.root.path()), Vec::<String>::new());
    assert_eq!(
        names_in(fx.root.path().parent().unwrap()),
        ["HOMEMARK91c2", "ROOTMARK7f3a"]
    );
}

#[test]
fn h58_the_cap_reads_one_byte_past_it() {
    let fx = Fx::new_with_file("big", &vec![b'z'; 10 * 1024]);
    let mut file = fx.0.sandbox(Access::Read).open_file("big").unwrap();
    assert_eq!(file.size(), 10 * 1024);
    let capped = file.read_capped(4096).unwrap();
    assert_eq!(capped.bytes.len(), 4096);
    assert!(capped.truncated);

    let fx = Fx::new_with_file("exact", &vec![b'z'; 4096]);
    let mut file = fx.0.sandbox(Access::Read).open_file("exact").unwrap();
    let capped = file.read_capped(4096).unwrap();
    assert_eq!(capped.bytes.len(), 4096);
    assert!(!capped.truncated);
    // The cap plus one saturates instead of overflowing.
    let mut file = fx.0.sandbox(Access::Read).open_file("exact").unwrap();
    let capped = file.read_capped(usize::MAX).unwrap();
    assert_eq!(capped.bytes.len(), 4096);
    assert!(!capped.truncated);
}

/// A fixture with one file in it.
struct Fx(Fixture);

impl Fx {
    fn new_with_file(rel: &str, bytes: &[u8]) -> Self {
        let fx = Fixture::new();
        put_file(&fx, rel, bytes);
        Self(fx)
    }
}

#[test]
fn h59_new_levels_are_bounded_and_nothing_is_made_past_the_bound() {
    let fx = Fixture::new();
    let sandbox = fx.sandbox(Access::ReadWrite);
    let options = WriteOptions::new().with_create_dirs(true);
    let error = sandbox
        .write_file("a/b/c/d/e/f/g/h/i/f.txt", b"x", &options)
        .unwrap_err();
    assert_eq!(error.kind(), SandboxErrorKind::TooManyNewDirs);
    assert_eq!(names_in(fx.root.path()), Vec::<String>::new());
    let report = sandbox
        .write_file("a/b/c/d/e/f/g/h/f.txt", b"x", &options)
        .unwrap();
    assert_eq!(report.created_dirs, 8);
    assert_eq!(report.outcome, WriteOutcome::Created);
    assert_eq!(report.relative_display, "a/b/c/d/e/f/g/h/f.txt");
    assert_eq!(report.size, 1);
}

/// W6 (B-M4): a write over the cap is `TooLarge` before any folder or temp file is made, with the default cap
/// and with `with_max_bytes`; at the cap it goes through, and an override can raise the default.
#[test]
fn w6_a_write_over_the_cap_leaves_nothing_on_disk() {
    let fx = Fixture::new();
    put_file(&fx, "old.txt", b"old");
    let sandbox = fx.sandbox(Access::ReadWrite);
    let options = WriteOptions::new().with_create_dirs(true).with_max_bytes(4);
    let error = sandbox
        .write_file("new/dir/f.txt", b"12345", &options)
        .unwrap_err();
    assert_eq!(error.kind(), SandboxErrorKind::TooLarge);
    assert_eq!(error.class(), ErrorClass::Refusal);
    // No folder was made, no temp file, and an existing file is as it was.
    assert_eq!(names_in(fx.root.path()), ["old.txt"]);
    let error = sandbox
        .write_file("old.txt", b"12345", &options)
        .unwrap_err();
    assert_eq!(error.kind(), SandboxErrorKind::TooLarge);
    assert_eq!(fs::read(fx.root.path().join("old.txt")).unwrap(), b"old");
    assert_eq!(names_in(fx.root.path()), ["old.txt"]);
    // At the cap it goes through.
    let report = sandbox.write_file("new/f.txt", b"1234", &options).unwrap();
    assert_eq!(report.size, 4);
}

#[test]
fn w6_the_default_cap_is_max_write_bytes_and_an_override_raises_it() {
    let fx = Fixture::new();
    let sandbox = fx.sandbox(Access::ReadWrite);
    let size = usize::try_from(MAX_WRITE_BYTES).unwrap();
    let big = vec![b'x'; size + 1];
    let error = sandbox
        .write_file("big.bin", &big, &WriteOptions::new())
        .unwrap_err();
    assert_eq!(error.kind(), SandboxErrorKind::TooLarge);
    assert!(names_in(fx.root.path()).is_empty());
    let raised = WriteOptions::new().with_max_bytes(MAX_WRITE_BYTES + 1);
    let report = sandbox.write_file("big.bin", &big, &raised).unwrap();
    assert_eq!(report.size, MAX_WRITE_BYTES + 1);
    // Exactly the default cap is fine.
    let report = sandbox
        .write_file("at.bin", &big[..size], &WriteOptions::new())
        .unwrap();
    assert_eq!(report.size, MAX_WRITE_BYTES);
}

#[test]
fn h59b_a_missing_level_needs_create_dirs() {
    let fx = Fixture::new();
    let error = fx
        .sandbox(Access::ReadWrite)
        .write_file("a/f.txt", b"x", &WriteOptions::new())
        .unwrap_err();
    assert_eq!(error.kind(), SandboxErrorKind::NotFound);
    assert_eq!(names_in(fx.root.path()), Vec::<String>::new());
}

#[test]
fn h60_an_in_place_edit_with_the_same_size_is_changed() {
    let fx = Fixture::new();
    put_file(&fx, "f", b"aaaa");
    let sandbox = fx.sandbox(Access::ReadWrite);
    let stamp = sandbox.open_file("f").unwrap().stamp();
    // Nothing changed: the write goes ahead.
    let options = WriteOptions::new().with_expect(Expect::Unchanged(stamp));
    let report = sandbox.write_file("f", b"bbbb", &options).unwrap();
    assert!(matches!(
        report.outcome,
        WriteOutcome::Overwrote { old_size: 4, .. }
    ));
    // The next stamp is the new file's.
    let path = fx.root.path().join("f");
    let stamp = sandbox.open_file("f").unwrap().stamp();
    let modified = fs::metadata(&path).unwrap().modified().unwrap();
    // An edit in place with the same size, and the old mtime put back: only the ctime tells. Windows has no
    // ctime in its stamp, so the edit is not seen there (documented).
    // Older kernels stamp ctime with a coarse clock, so wait for it to tick before the in-place write.
    std::thread::sleep(std::time::Duration::from_millis(20));
    let mut file = fs::File::options().write(true).open(&path).unwrap();
    file.write_all(b"cccc").unwrap();
    file.set_modified(modified).unwrap();
    drop(file);
    let options = WriteOptions::new().with_expect(Expect::Unchanged(stamp));
    if cfg!(windows) {
        let _ = sandbox.write_file("f", b"dddd", &options);
    } else {
        let error = sandbox.write_file("f", b"dddd", &options).unwrap_err();
        assert_eq!(error.kind(), SandboxErrorKind::Changed);
        assert_eq!(fs::read(&path).unwrap(), b"cccc", "the edit is untouched");
        assert_eq!(names_in(fx.root.path()), ["f"], "no temp file is left");
    }
    // An edit that moves the mtime is seen on every platform.
    fs::write(&path, b"eeee").unwrap();
    let stamp = sandbox.open_file("f").unwrap().stamp();
    let later = std::time::SystemTime::now() + std::time::Duration::from_secs(5);
    let file = fs::File::options().write(true).open(&path).unwrap();
    file.set_modified(later).unwrap();
    drop(file);
    let options = WriteOptions::new().with_expect(Expect::Unchanged(stamp));
    let error = sandbox.write_file("f", b"ffff", &options).unwrap_err();
    assert_eq!(error.kind(), SandboxErrorKind::Changed);
    assert_eq!(fs::read(&path).unwrap(), b"eeee");
    assert_eq!(names_in(fx.root.path()), ["f"], "no temp file is left");
}

#[test]
fn h61_absent_refuses_an_existing_file_and_creates_a_missing_one() {
    let fx = Fixture::new();
    put_file(&fx, "there", b"old");
    let sandbox = fx.sandbox(Access::ReadWrite);
    let options = WriteOptions::new().with_expect(Expect::Absent);
    let error = sandbox.write_file("there", b"new", &options).unwrap_err();
    assert_eq!(error.kind(), SandboxErrorKind::AlreadyExists);
    assert_eq!(fs::read(fx.root.path().join("there")).unwrap(), b"old");
    let report = sandbox.write_file("fresh", b"new", &options).unwrap();
    assert_eq!(report.outcome, WriteOutcome::Created);
    assert_eq!(names_in(fx.root.path()), ["fresh", "there"]);
}

#[test]
fn n2_a_write_may_not_name_a_file_the_listing_hides() {
    let fx = Fixture::new();
    let sandbox = fx.sandbox(Access::ReadWrite);
    for target in [
        ".plan.0123456789abcdef.tmp",
        "notes/.plan.0123456789abcdef.tmp",
        ".x.0123456789abcdef.tmp/inner.txt",
    ] {
        let options = WriteOptions::new().with_create_dirs(true);
        let error = sandbox.write_file(target, b"x", &options).unwrap_err();
        assert_eq!(error.kind(), SandboxErrorKind::ReservedName, "{target}");
        assert_template(&error, target, &fx);
    }
    assert_eq!(names_in(fx.root.path()), Vec::<String>::new());
    // A name that only looks close is fine, and a read of such a name is not a write.
    for target in [".plan.0123456789abcde.tmp", ".plan.0123456789abcdeg.tmp"] {
        sandbox
            .write_file(target, b"x", &WriteOptions::new())
            .unwrap();
    }
}

#[test]
fn h38_a_protected_dir_below_an_entry_is_denied_for_every_tool() {
    let fx = Fixture::new();
    put_file(&fx, "cfg/allowed.txt", b"x");
    let sandbox = Sandbox::builder(fx.root.clone())
        .entry(AllowedEntry::new(fx.root.clone(), Access::ReadWrite))
        .home(fx.home.path())
        .protect(fx.root.path().join("cfg"))
        .build()
        .unwrap();
    let denied = SandboxErrorKind::Denied(DenyKind::Protected);
    assert_eq!(
        sandbox.open_file("cfg/allowed.txt").unwrap_err().kind(),
        denied
    );
    assert_eq!(sandbox.open_dir("cfg").unwrap_err().kind(), denied);
    assert_eq!(
        sandbox
            .write_file("cfg/new.txt", b"x", &WriteOptions::new())
            .unwrap_err()
            .kind(),
        denied
    );
    // H38b: through a held dir, the name is listed as denied and refused when opened.
    let dir = sandbox
        .open_dir(fx.root.display().trim_start_matches(r"\\?\"))
        .unwrap();
    let listing = dir.entries(10).unwrap();
    let cfg = listing
        .entries
        .iter()
        .find(|e| e.name() == Some("cfg"))
        .unwrap();
    assert_eq!(cfg.denied(), Some(DenyKind::Protected));
    assert_eq!(dir.open_dir("cfg").unwrap_err().kind(), denied);
    assert_eq!(names_in(&fx.root.path().join("cfg")), ["allowed.txt"]);
}

/// H38b at depth 2: the protected dir sits two levels down, reached through `open_dir(".config")`, and the
/// held dir carries its depth, so its children are denied by the full path, for a dir and for a file.
#[test]
fn h38b_a_protected_dir_two_levels_down_is_denied_through_a_held_dir() {
    let fx = Fixture::new();
    put_file(&fx, ".config/app/state.json", b"x");
    put_file(&fx, ".config/other.txt", b"x");
    let sandbox = Sandbox::builder(fx.root.clone())
        .entry(AllowedEntry::new(fx.root.clone(), Access::ReadWrite))
        .home(fx.home.path())
        .protect(fx.root.path().join(".config").join("app"))
        .build()
        .unwrap();
    let denied = SandboxErrorKind::Denied(DenyKind::Protected);
    let dir = sandbox.open_dir(".config").unwrap();
    assert_eq!(dir.depth(), 1);
    let listing = dir.entries(10).unwrap();
    let app = listing
        .entries
        .iter()
        .find(|e| e.name() == Some("app"))
        .unwrap();
    assert_eq!(app.denied(), Some(DenyKind::Protected));
    assert_eq!(dir.open_dir("app").unwrap_err().kind(), denied);
    assert_eq!(dir.open_file("app").unwrap_err().kind(), denied);
    assert!(dir.open_file("other.txt").is_ok());
}

#[test]
fn h65_a_listing_has_kinds_sizes_and_flags() {
    let fx = Fixture::new();
    put_file(&fx, "d/file.txt", b"12345");
    put_file(&fx, "d/.env", b"KEY=1");
    put_file(&fx, "d/.note.0123456789abcdef.tmp", b"t");
    fs::create_dir(fx.root.path().join("d/sub")).unwrap();
    let sandbox = fx.sandbox(Access::Read);
    let dir = sandbox.open_dir("d").unwrap();
    assert_eq!((dir.relative_display(), dir.depth()), ("d", 1));
    let listing = dir.entries(100).unwrap();
    assert!(!listing.truncated);
    let find = |name: &str| {
        listing
            .entries
            .iter()
            .find(|e| e.name() == Some(name))
            .unwrap()
    };
    assert_eq!(find("file.txt").kind(), EntryKind::File);
    assert_eq!(find("file.txt").size(), 5);
    assert_eq!(find("sub").kind(), EntryKind::Dir);
    assert_eq!(find(".env").denied(), Some(DenyKind::Secret));
    assert!(find(".note.0123456789abcdef.tmp").is_temp());
    assert!(listing.entries.iter().all(|e| !e.other_mount()));
    // A denied name is refused when it is opened, and so is a bad child name.
    assert_eq!(
        dir.open_file(".env").unwrap_err().kind(),
        SandboxErrorKind::Denied(DenyKind::Secret)
    );
    let mut file = dir.open_file("file.txt").unwrap();
    assert_eq!(file.read_capped(100).unwrap().bytes, b"12345");
    assert_eq!(dir.open_dir("sub").unwrap().depth(), 2);
    assert_eq!(
        dir.open_dir("file.txt").unwrap_err().kind(),
        SandboxErrorKind::NotADirectory
    );
}

#[test]
fn h65b_a_child_name_is_one_plain_component() {
    let fx = Fixture::new();
    put_file(&fx, "d/f", b"x");
    let dir = fx.sandbox(Access::Read).open_dir("d").unwrap();
    let mut bad = vec![
        ("", SandboxErrorKind::Empty),
        (".", SandboxErrorKind::Alias),
        ("..", SandboxErrorKind::ParentComponent),
        ("a/b", SandboxErrorKind::Alias),
        ("a\0", SandboxErrorKind::ControlCharacter),
        ("~x", SandboxErrorKind::Tilde),
    ];
    if cfg!(windows) {
        bad.extend([
            ("a\\b", SandboxErrorKind::Alias),
            ("C:", SandboxErrorKind::DriveRelative),
            ("x:y", SandboxErrorKind::DriveRelative),
        ]);
    }
    for (name, kind) in bad {
        let error = dir.open_file(name).expect_err("open_file refuses");
        assert_eq!(error.kind(), kind, "open_file {name:?}");
        let error = dir.open_dir(name).expect_err("open_dir refuses");
        assert_eq!(error.kind(), kind, "open_dir {name:?}");
        assert!(!error.to_string().contains("ROOTMARK"), "{name:?}: {error}");
    }
    assert!(dir.open_file("f").is_ok());
}

#[test]
fn h65c_the_listing_is_bytewise_sorted_bounded_and_stable() {
    let fx = Fixture::new();
    for i in 0..50 {
        put_file(&fx, &format!("d/f{:02}", (i * 7) % 50), b"x");
    }
    put_file(&fx, "d/Zed", b"x");
    let dir = fx.sandbox(Access::Read).open_dir("d").unwrap();
    let names = |limit: usize| -> Vec<String> {
        dir.entries(limit)
            .unwrap()
            .entries
            .iter()
            .map(|e| e.name().unwrap().to_owned())
            .collect()
    };
    let first = names(10);
    assert_eq!(first, names(10), "the same first 10 twice");
    assert_eq!(first[0], "Zed");
    assert_eq!(first[1], "f00");
    assert_eq!(first[9], "f08");
    assert!(dir.entries(10).unwrap().truncated);
    let all = dir.entries(51).unwrap();
    assert!(!all.truncated);
    assert_eq!(all.entries.len(), 51);
}

#[test]
fn a_write_creates_then_replaces_and_leaves_no_temp_file() {
    let fx = Fixture::new();
    let sandbox = fx.sandbox(Access::ReadWrite);
    let report = sandbox
        .write_file("f.txt", b"one", &WriteOptions::new())
        .unwrap();
    assert_eq!(report.outcome, WriteOutcome::Created);
    let report = sandbox
        .write_file("f.txt", b"three", &WriteOptions::new())
        .unwrap();
    assert!(matches!(
        report.outcome,
        WriteOutcome::Overwrote { old_size: 3, .. }
    ));
    assert_eq!(report.size, 5);
    assert_eq!(names_in(fx.root.path()), ["f.txt"]);
    assert_eq!(fs::read(fx.root.path().join("f.txt")).unwrap(), b"three");
    let error = Fixture::new()
        .sandbox(Access::Read)
        .write_file("f.txt", b"x", &WriteOptions::new())
        .unwrap_err();
    assert_eq!(error.kind(), SandboxErrorKind::ReadOnly);
}

/// H31b, H34, H35: the deny names through the tools, not only through `check`.
#[test]
fn h31b_h34_h35_the_deny_names_are_refused_by_the_tools() {
    let fx = Fixture::new();
    let sandbox = fx.sandbox(Access::ReadWrite);
    let options = WriteOptions::new().with_create_dirs(true);
    // The templates are readable and writable.
    for name in [".env.example", ".ENV.Sample", ".env.template", ".env.dist"] {
        sandbox.write_file(name, b"KEY=", &options).unwrap();
        assert!(sandbox.open_file(name).is_ok(), "{name}");
    }
    // Secret dirs, in any spelling that folds to them, for a read and for a write.
    for name in [".ssh/config", ".SSH/x", ".\u{17F}sh/x"] {
        let denied = SandboxErrorKind::Denied(DenyKind::Secret);
        assert_eq!(
            sandbox.open_file(name).unwrap_err().kind(),
            denied,
            "{name}"
        );
        assert_eq!(
            sandbox.write_file(name, b"x", &options).unwrap_err().kind(),
            denied,
            "{name}"
        );
    }
    assert!(!fx.root.path().join(".ssh").exists());
    // `.git`: a read is allowed, a write is not.
    put_file(&fx, ".git/config", b"[core]");
    assert!(sandbox.open_file(".git/config").is_ok());
    for name in [".git/config", ".GIT/hooks/x"] {
        let error = sandbox.write_file(name, b"x", &options).unwrap_err();
        assert_eq!(
            error.kind(),
            SandboxErrorKind::Denied(DenyKind::AutoRun),
            "{name}"
        );
    }
    assert_eq!(
        fs::read(fx.root.path().join(".git/config")).unwrap(),
        b"[core]"
    );
}

/// H36: the auto-run names are refused for a write and allowed for a read.
#[test]
fn h36_auto_run_names_are_write_denied_and_readable_through_the_tools() {
    let fx = Fixture::new();
    let sandbox = fx.sandbox(Access::ReadWrite);
    let options = WriteOptions::new().with_create_dirs(true);
    let names = [
        "Makefile",
        "GNUmakefile",
        "BUILD.RS",
        ".envrc",
        ".vscode/t.json",
        ".cargo/config.toml",
        "a.desktop",
        ".config/autostart/x",
        ".bashrc",
        "rust-toolchain.toml",
        "x.pth",
    ];
    for name in names {
        put_file(&fx, name, b"x");
        let error = sandbox.write_file(name, b"y", &options).unwrap_err();
        assert_eq!(
            error.kind(),
            SandboxErrorKind::Denied(DenyKind::AutoRun),
            "{name}"
        );
        assert_template(&error, name, &fx);
        assert_eq!(fs::read(fx.root.path().join(name)).unwrap(), b"x", "{name}");
        assert!(sandbox.open_file(name).is_ok(), "read {name}");
    }
}

/// H35b: the entry itself sits under a `.git` dir. A write is still refused, a read is fine.
#[test]
fn h35b_an_entry_path_with_a_git_part_is_not_writable() {
    let fx = Fixture::new();
    let sub = fx.root.path().join(".git").join("sub");
    fs::create_dir_all(&sub).unwrap();
    fs::write(sub.join("r"), b"x").unwrap();
    let entry = CanonicalDir::new(&sub).unwrap();
    let sandbox = Sandbox::builder(fx.root.clone())
        .entry(AllowedEntry::new(entry, Access::ReadWrite))
        .home(fx.home.path())
        .protect(&fx.protected)
        .build()
        .unwrap();
    let input = abs(&CanonicalDir::new(&sub).unwrap(), "x");
    let error = sandbox
        .write_file(&input, b"x", &WriteOptions::new())
        .unwrap_err();
    assert_eq!(error.kind(), SandboxErrorKind::Denied(DenyKind::AutoRun));
    assert_template(&error, &input, &fx);
    assert!(!sub.join("x").exists());
    assert!(
        sandbox
            .open_file(&abs(&CanonicalDir::new(&sub).unwrap(), "r"))
            .is_ok()
    );
}

/// H80, on a case-insensitive file system: the real path of `f.txt`, opened as `F.TXT`, matches under the fold.
#[test]
fn h80_a_case_variant_opens_where_the_fold_matches() {
    if !cfg!(target_vendor = "apple") {
        skip!("H80", "macOS only");
    }
    let fx = Fixture::new();
    put_file(&fx, "f.txt", b"x");
    let mut file = fx.sandbox(Access::Read).open_file("F.TXT").unwrap();
    assert_eq!(file.read_capped(10).unwrap().bytes, b"x");
}

/// The rows that need a unix link, a special file or a mode.
#[cfg(unix)]
mod unix_tools {
    use super::*;
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::{MetadataExt, PermissionsExt, symlink};
    use std::process::Command;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, Instant};

    /// An entry dir `tmp/...` for a sandbox with `access`, plus the outside dir.
    fn pair(access: Access) -> (Fixture, Sandbox, PathBuf) {
        let fx = Fixture::new();
        let outside = outside(&fx);
        let sandbox = fx.sandbox(access);
        (fx, sandbox, outside)
    }

    #[test]
    fn h45_h46_a_link_in_the_middle_or_at_the_end_is_a_symlink() {
        let (fx, sandbox, outside) = pair(Access::Read);
        symlink(&outside, fx.root.path().join("link")).unwrap();
        fs::create_dir(fx.root.path().join("dir")).unwrap();
        symlink(&outside, fx.root.path().join("dir/link")).unwrap();
        symlink(outside.join("SECRET"), fx.root.path().join("flink")).unwrap();
        for input in ["link/SECRET", "dir/link", "flink"] {
            let error = sandbox.open_file(input).unwrap_err();
            assert_eq!(error.kind(), SandboxErrorKind::Symlink, "{input}");
            assert!(!error.to_string().contains(MARKER));
            assert_template(&error, input, &fx);
        }
        for input in ["link", "dir/link"] {
            assert_eq!(
                sandbox.open_dir(input).unwrap_err().kind(),
                SandboxErrorKind::Symlink,
                "{input}"
            );
        }
    }

    #[test]
    fn h47_h48_a_write_through_a_link_is_refused_and_the_outside_is_untouched() {
        let (fx, sandbox, outside) = pair(Access::ReadWrite);
        symlink(outside.join("SECRET"), fx.root.path().join("flink")).unwrap();
        symlink(outside.join("new"), fx.root.path().join("dangling")).unwrap();
        symlink(&outside, fx.root.path().join("dlink")).unwrap();
        let options = WriteOptions::new().with_create_dirs(true);
        for target in ["flink", "dangling", "dlink/new", "dlink/b/c.txt"] {
            let error = sandbox
                .write_file(target, b"overwritten", &options)
                .unwrap_err();
            assert_eq!(error.kind(), SandboxErrorKind::Symlink, "{target}");
        }
        assert_eq!(names_in(&outside), ["SECRET"], "nothing new, no temp file");
        assert_eq!(fs::read_to_string(outside.join("SECRET")).unwrap(), MARKER);
        // H48: a link among the levels that `create_dirs` would walk.
        fs::create_dir(fx.root.path().join("a")).unwrap();
        symlink(&outside, fx.root.path().join("a/link")).unwrap();
        let error = sandbox
            .write_file("a/link/b/c.txt", b"x", &options)
            .unwrap_err();
        assert_eq!(error.kind(), SandboxErrorKind::Symlink);
        assert_eq!(names_in(&outside), ["SECRET"]);
    }

    /// Runs `f` on another thread and fails when it does not finish in 5 s (a FIFO open would block).
    fn guarded<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(f());
        });
        rx.recv_timeout(Duration::from_secs(5))
            .expect("the call did not return in 5 s")
    }

    #[test]
    fn h49_a_fifo_is_not_regular_and_never_blocks() {
        let fx = Fixture::new();
        let fifo = fx.root.path().join("pipe");
        #[cfg(target_os = "linux")]
        rustix::fs::mknodat(
            rustix::fs::CWD,
            &fifo,
            rustix::fs::FileType::Fifo,
            rustix::fs::Mode::from_bits_truncate(0o600),
            0,
        )
        .unwrap();
        #[cfg(not(target_os = "linux"))]
        assert!(
            Command::new("mkfifo")
                .arg(&fifo)
                .status()
                .unwrap()
                .success()
        );
        let sandbox = fx.sandbox(Access::ReadWrite);
        let read = guarded({
            let sandbox = sandbox.clone();
            move || sandbox.open_file("pipe").unwrap_err().kind()
        });
        assert_eq!(read, SandboxErrorKind::NotRegular);
        let write = guarded(move || {
            sandbox
                .write_file("pipe", b"x", &WriteOptions::new())
                .unwrap_err()
                .kind()
        });
        assert_eq!(write, SandboxErrorKind::NotRegular);
    }

    #[test]
    fn h50_a_socket_is_not_regular() {
        // `sun_path` is short, so the dir is made under /tmp.
        let dir = tempfile::Builder::new()
            .prefix("fssbx-")
            .tempdir_in("/tmp")
            .unwrap();
        let _listener = std::os::unix::net::UnixListener::bind(dir.path().join("s")).unwrap();
        let sandbox = Sandbox::for_dir(dir.path(), Access::ReadWrite).unwrap();
        assert_eq!(
            sandbox.open_file("s").unwrap_err().kind(),
            SandboxErrorKind::NotRegular
        );
        assert_eq!(
            sandbox
                .write_file("s", b"x", &WriteOptions::new())
                .unwrap_err()
                .kind(),
            SandboxErrorKind::NotRegular
        );
    }

    #[test]
    fn h52_a_file_with_several_links_is_not_replaced() {
        let (fx, sandbox, outside) = pair(Access::ReadWrite);
        put_file(&fx, "a", b"inside");
        fs::hard_link(fx.root.path().join("a"), fx.root.path().join("b")).unwrap();
        fs::hard_link(outside.join("SECRET"), fx.root.path().join("c")).unwrap();
        for target in ["a", "b", "c"] {
            let error = sandbox
                .write_file(target, b"overwritten", &WriteOptions::new())
                .unwrap_err();
            assert_eq!(error.kind(), SandboxErrorKind::MultipleLinks, "{target}");
        }
        assert_eq!(fs::read_to_string(outside.join("SECRET")).unwrap(), MARKER);
        assert_eq!(fs::read(fx.root.path().join("a")).unwrap(), b"inside");
        assert_eq!(names_in(fx.root.path()), ["a", "b", "c"], "no temp file");
        // Reads are fine (documented): a hard link is a file of this entry.
        for name in ["a", "b", "c"] {
            assert!(sandbox.open_file(name).is_ok(), "{name}");
        }
    }

    #[test]
    fn h54_a_dir_swapped_for_a_link_after_the_check_is_refused() {
        let (fx, sandbox, outside) = pair(Access::Read);
        put_file(&fx, "a/SECRET", b"inside");
        sandbox.check("a/SECRET", Access::Read).unwrap();
        fs::rename(fx.root.path().join("a"), fx.root.path().join("a.old")).unwrap();
        symlink(&outside, fx.root.path().join("a")).unwrap();
        let error = sandbox.open_file("a/SECRET").unwrap_err();
        assert_eq!(error.kind(), SandboxErrorKind::Symlink);
        assert!(!error.to_string().contains(MARKER));
    }

    /// H55: a dir flips between a real dir and a link to the outside dir while files are read and written
    /// through it. An open may fail, but it never reads the outside file, and the outside dir never gains `g`.
    /// The asserts run after the flipper has stopped, so a failure is a red test and not a hung job.
    /// The race runs at least `MIN_ROUNDS` rounds and then until an open and a write have each won once,
    /// bounded by `RACE_BUDGET`: a write does several syscalls, so on a slow runner a fixed round count
    /// could end before any write won.
    #[test]
    fn h55_a_flipping_dir_never_gives_the_outside_file() {
        let (fx, sandbox, outside) = pair(Access::ReadWrite);
        fs::write(outside.join("f"), MARKER).unwrap();
        put_file(&fx, "d/f", b"inside");
        let d = fx.root.path().join("d");
        let real = fx.root.path().join("d.real");
        let stop = AtomicBool::new(false);
        let (mut opened, mut leaked, mut written) = (0_u32, 0_u32, 0_u32);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let mut linked = false;
                while !stop.load(Ordering::Relaxed) {
                    if linked {
                        fs::remove_file(&d).unwrap();
                        fs::rename(&real, &d).unwrap();
                    } else {
                        fs::rename(&d, &real).unwrap();
                        symlink(&outside, &d).unwrap();
                    }
                    linked = !linked;
                }
                if linked {
                    fs::remove_file(&d).unwrap();
                    fs::rename(&real, &d).unwrap();
                }
            });
            const MIN_ROUNDS: u32 = 2000;
            const RACE_BUDGET: Duration = Duration::from_secs(30);
            let started = Instant::now();
            let mut round = 0_u32;
            while round < MIN_ROUNDS
                || ((opened == 0 || written == 0) && started.elapsed() < RACE_BUDGET)
            {
                round += 1;
                if let Ok(mut file) = sandbox.open_file("d/f") {
                    opened += 1;
                    // A failed read must not unwind before `stop` is set, or the scope would never join.
                    if file
                        .read_capped(100)
                        .is_ok_and(|read| read.bytes != b"inside")
                    {
                        leaked += 1;
                    }
                }
                if round.is_multiple_of(4)
                    && sandbox
                        .write_file("d/g", b"written", &WriteOptions::new())
                        .is_ok()
                {
                    written += 1;
                }
            }
            stop.store(true, Ordering::Relaxed);
        });
        assert_eq!(leaked, 0, "the outside file was read");
        assert!(
            opened > 0,
            "no open ever won the race, so the row proved nothing"
        );
        assert!(written > 0, "no write ever won the race");
        assert!(!outside.join("g").exists(), "the outside dir gained a file");
        assert_eq!(names_in(&outside), ["SECRET", "f"]);
        assert_eq!(fs::read_to_string(outside.join("f")).unwrap(), MARKER);
    }

    #[test]
    fn h56_h57_a_replaced_entry_dir_is_a_changed_root() {
        let fx = Fixture::new();
        put_file(&fx, "f", b"x");
        let sandbox = fx.sandbox(Access::Read);
        sandbox.open_file("f").unwrap();
        let old = fx.root.path().with_extension("old");
        fs::rename(fx.root.path(), &old).unwrap();
        fs::create_dir(fx.root.path()).unwrap();
        fs::write(fx.root.path().join("f"), "x").unwrap();
        assert_eq!(
            sandbox.open_file("f").unwrap_err().kind(),
            SandboxErrorKind::RootChanged
        );
        // H57: the entry dir becomes a link to the old one.
        fs::remove_dir_all(fx.root.path()).unwrap();
        symlink(&old, fx.root.path()).unwrap();
        assert_eq!(
            sandbox.open_file("f").unwrap_err().kind(),
            SandboxErrorKind::RootChanged
        );
        assert_eq!(
            sandbox.open_dir("f").unwrap_err().kind(),
            SandboxErrorKind::RootChanged
        );
    }

    #[test]
    fn h62_a_new_file_is_never_executable_and_an_overwrite_keeps_the_mode() {
        let fx = Fixture::new();
        let sandbox = fx.sandbox(Access::ReadWrite);
        let mode = |name: &str| fs::metadata(fx.root.path().join(name)).unwrap().mode() & 0o7777;
        sandbox
            .write_file("new", b"x", &WriteOptions::new())
            .unwrap();
        assert_eq!(mode("new") & 0o111, 0);
        assert_eq!(mode("new") & 0o600, 0o600);
        put_file(&fx, "private", b"x");
        fs::set_permissions(
            fx.root.path().join("private"),
            fs::Permissions::from_mode(0o640),
        )
        .unwrap();
        sandbox
            .write_file("private", b"y", &WriteOptions::new())
            .unwrap();
        assert_eq!(mode("private"), 0o640);
        // The exec bits stay and the set-id bits go (D143).
        put_file(&fx, "script", b"#!/bin/sh\n");
        fs::set_permissions(
            fx.root.path().join("script"),
            fs::Permissions::from_mode(0o4755),
        )
        .unwrap();
        sandbox
            .write_file("script", b"#!/bin/sh\necho\n", &WriteOptions::new())
            .unwrap();
        assert_eq!(mode("script"), 0o755);
        // A write that is refused leaves no temp file and the old bytes.
        let options = WriteOptions::new().with_expect(Expect::Absent);
        let error = sandbox.write_file("script", b"x", &options).unwrap_err();
        assert_eq!(error.kind(), SandboxErrorKind::AlreadyExists);
        assert_eq!(
            fs::read(fx.root.path().join("script")).unwrap(),
            b"#!/bin/sh\necho\n"
        );
        assert_eq!(names_in(fx.root.path()), ["new", "private", "script"]);
    }

    /// H62b: the umask is process-wide, so the check runs in a child test process (`--exact`), and the child
    /// writes a sentinel so that a child that ran no test is caught.
    #[test]
    fn h62b_the_umask_applies_to_a_new_file() {
        const CHILD: &str = "FS_SANDBOX_UMASK_CHILD";
        if let Some(sentinel) = std::env::var_os(CHILD) {
            rustix::process::umask(rustix::fs::Mode::from_bits_truncate(0o077));
            let fx = Fixture::new();
            fx.sandbox(Access::ReadWrite)
                .write_file("private.txt", b"x", &WriteOptions::new())
                .unwrap();
            let mode = fs::metadata(fx.root.path().join("private.txt"))
                .unwrap()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600);
            fs::write(sentinel, b"umask 077 checked").unwrap();
            return;
        }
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
        assert_eq!(fs::read(&sentinel).unwrap(), b"umask 077 checked");
    }

    #[test]
    fn h65_a_listing_shows_links_pipes_and_odd_names_without_following() {
        let (fx, sandbox, outside) = pair(Access::Read);
        put_file(&fx, "d/file.txt", b"x");
        symlink(&outside, fx.root.path().join("d/link")).unwrap();
        let made = Command::new("mkfifo")
            .arg(fx.root.path().join("d/pipe"))
            .status()
            .expect("mkfifo runs (H49 needs it too)");
        assert!(made.success());
        let dir = sandbox.open_dir("d").unwrap();
        let listing = dir.entries(100).unwrap();
        let find = |name: &str| {
            listing
                .entries
                .iter()
                .find(|e| e.name() == Some(name))
                .unwrap()
        };
        assert_eq!(find("link").kind(), EntryKind::Symlink);
        assert_eq!(find("pipe").kind(), EntryKind::Other);
        // Linux file systems keep any bytes in a name; macOS refuses a name that is not UTF-8.
        if cfg!(target_os = "linux") {
            let bad = std::ffi::OsStr::from_bytes(b"bad\xffname");
            fs::write(fx.root.path().join("d").join(bad), b"x").unwrap();
            let listing = dir.entries(100).unwrap();
            let entry = listing.entries.iter().find(|e| e.name().is_none()).unwrap();
            assert!(entry.display().starts_with("bad"));
        }
        assert_eq!(
            dir.open_dir("link").unwrap_err().kind(),
            SandboxErrorKind::Symlink
        );
        assert_eq!(
            dir.open_file("link").unwrap_err().kind(),
            SandboxErrorKind::Symlink
        );
        assert!(
            !dir.open_file("link")
                .unwrap_err()
                .to_string()
                .contains(MARKER)
        );
    }

    /// H74: a dir with unusual characters in its name is listed escaped, and cannot be named by the model.
    #[test]
    fn h74_a_dir_with_an_unusual_name_is_listed_escaped() {
        let fx = Fixture::new();
        put_file(&fx, "a\u{202E}b/f", b"x");
        let sandbox = fx.sandbox(Access::Read);
        let dir = sandbox.open_dir(fx.root.display()).unwrap();
        let listing = dir.entries(10).unwrap();
        let entry = &listing.entries[0];
        assert_eq!(entry.kind(), EntryKind::Dir);
        assert!(entry.display().contains("\\u{202E}"), "{}", entry.display());
        let error = sandbox.open_file("a\u{202E}b/f").unwrap_err();
        assert_eq!(error.kind(), SandboxErrorKind::ControlCharacter);
        assert!(
            !sandbox
                .always_eligible(&CanonicalDir::new(fx.root.path().join("a\u{202E}b")).unwrap())
        );
    }

    /// H39 and H40: with `/` as an entry, the kernel and device trees are still denied.
    #[test]
    fn h39_h40_system_roots_are_denied_even_with_the_root_as_an_entry() {
        let root = CanonicalDir::new("/").unwrap();
        let sandbox = Sandbox::builder(root.clone())
            .entry(AllowedEntry::new(root, Access::Read))
            .no_protected_dirs()
            .build()
            .unwrap();
        let mut inputs = vec!["/dev/null", "/dev/tty"];
        if cfg!(target_os = "linux") {
            inputs.extend(["/proc/self/environ", "/run/user/1000/bus"]);
        }
        for input in inputs {
            let error = sandbox.open_file(input).unwrap_err();
            assert_eq!(
                error.kind(),
                SandboxErrorKind::Denied(DenyKind::SystemDir),
                "{input}"
            );
        }
    }

    /// H64, on the real mount of the CI job: a listing child on another file system is refused.
    #[cfg(target_os = "linux")]
    #[test]
    fn h64_a_child_on_another_mount_is_refused() {
        let Some(mount) = std::env::var_os("FS_SANDBOX_TEST_MOUNT") else {
            skip!("H64", "FS_SANDBOX_TEST_MOUNT is not set");
        };
        let sandbox = Sandbox::for_dir(&mount, Access::Read).unwrap();
        let dir = sandbox.open_dir(mount.to_str().unwrap()).unwrap();
        let listing = dir.entries(100).unwrap();
        let sub = listing
            .entries
            .iter()
            .find(|e| e.name() == Some("sub"))
            .expect("the mount dir holds `sub`");
        assert!(sub.other_mount());
        assert_eq!(
            dir.open_dir("sub").unwrap_err().kind(),
            SandboxErrorKind::MountBoundary
        );
        // D145: only a child of a held dir stops at a mount; a path may cross it.
        let path = format!("{}/sub", mount.to_str().unwrap().trim_end_matches('/'));
        assert!(sandbox.open_dir(&path).is_ok(), "{path}");
    }
}
