//! Unit tests of `fs_sandbox`. Each area has its own file; this one declares them and holds the tests of the
//! skeleton types of `mod.rs` (step 1).

mod change;
mod deny;
mod docs;
mod lexical;
mod manage_portable;
#[cfg(unix)]
mod manage_unix;
mod message;
mod portable;
mod scan;
#[cfg(unix)]
mod scan_unix;
mod shape;
mod syntax;
#[cfg(unix)]
mod unix;
mod wiring;

use std::fs;

use super::*;

#[test]
fn access_covers_follows_the_order_read_below_read_write() {
    assert!(Access::Read.covers(Access::Read));
    assert!(!Access::Read.covers(Access::ReadWrite));
    assert!(Access::ReadWrite.covers(Access::Read));
    assert!(Access::ReadWrite.covers(Access::ReadWrite));
}

#[test]
fn access_has_stable_names_and_serde_form() {
    assert_eq!(Access::Read.as_str(), "read");
    assert_eq!(Access::ReadWrite.as_str(), "read_write");
    for access in [Access::Read, Access::ReadWrite] {
        let json = serde_json::to_string(&access).unwrap();
        assert_eq!(json, format!("\"{}\"", access.as_str()));
        assert_eq!(serde_json::from_str::<Access>(&json).unwrap(), access);
    }
}

#[test]
fn temp_names_are_exactly_the_write_pattern() {
    assert!(is_temp_name(".notes.txt.0123456789abcdef.tmp"));
    assert!(is_temp_name(".a.ffffffffffffffff.tmp"));
    for not in [
        "notes.txt",
        ".notes.txt.tmp",
        ".notes.txt.0123456789abcde.tmp",
        ".notes.txt.0123456789abcdef0.tmp",
        ".notes.txt.0123456789ABCDEF.tmp",
        ".notes.txt.0123456789abcdeg.tmp",
        "..0123456789abcdef.tmp",
        ".notes.txt.0123456789abcdef.tmp.bak",
        "notes.txt.0123456789abcdef.tmp",
        "",
        ".",
        ".tmp",
    ] {
        assert!(!is_temp_name(not), "{not}");
    }
}

#[test]
fn the_constants_are_the_trd_values() {
    assert_eq!(
        (
            MAX_PATH_BYTES,
            MAX_COMPONENT_BYTES,
            MAX_COMPONENTS,
            MAX_NEW_DIRS
        ),
        (4096, 255, 64, 8)
    );
    assert_eq!(
        (MAX_ENTRIES, MAX_DIR_NAMES, MAX_DISPLAY_BYTES),
        (256, 100_000, 256)
    );
}

#[test]
fn every_public_type_has_the_documented_thread_bounds() {
    use static_assertions::assert_impl_all;
    assert_impl_all!(Sandbox: Send, Sync, Clone);
    assert_impl_all!(SandboxBuilder: Send, Sync);
    assert_impl_all!(CanonicalDir: Send, Sync, Clone);
    assert_impl_all!(AllowedEntry: Send, Sync, Clone);
    assert_impl_all!(Checked: Send, Sync, Clone);
    assert_impl_all!(Grant: Send, Sync, Clone);
    assert_impl_all!(SandboxFile: Send);
    assert_impl_all!(SandboxDir: Send, Sync);
    assert_impl_all!(Listing: Send, Sync, Clone);
    assert_impl_all!(DirEntry: Send, Sync, Clone);
    assert_impl_all!(WriteOptions: Send, Sync, Clone);
    assert_impl_all!(WriteReport: Send, Sync, Clone);
    assert_impl_all!(FileStamp: Send, Sync, Copy);
    assert_impl_all!(SandboxError: Send, Sync, Clone);
}

fn read_only_file(contents: &[u8]) -> (tempfile::TempDir, SandboxFile) {
    let dir = tempfile::tempdir().unwrap();
    let real = fs::canonicalize(dir.path()).unwrap();
    fs::write(real.join("f.txt"), contents).unwrap();
    let entry = CanonicalDir::new(&real).unwrap();
    let file = fs::File::open(real.join("f.txt")).unwrap();
    let file = SandboxFile::new(
        file,
        FileStamp::from_parts([1, 2, 3, 4, 5]),
        contents.len() as u64,
        entry,
        "f.txt".to_owned(),
    );
    (dir, file)
}

#[test]
fn read_capped_stops_one_byte_past_the_cap() {
    let (_guard, mut file) = read_only_file(b"0123456789");
    let read = file.read_capped(4).unwrap();
    assert_eq!(read.bytes, b"0123");
    assert!(read.truncated);
}

#[test]
fn read_capped_reports_no_truncation_at_or_below_the_cap() {
    for cap in [10, 11, 1000] {
        let (_guard, mut file) = read_only_file(b"0123456789");
        let read = file.read_capped(cap).unwrap();
        assert_eq!(read.bytes, b"0123456789", "cap {cap}");
        assert!(!read.truncated, "cap {cap}");
    }
}

#[test]
fn read_capped_with_cap_zero_and_with_the_maximum() {
    let (_guard, mut file) = read_only_file(b"abc");
    let read = file.read_capped(0).unwrap();
    assert!(read.bytes.is_empty() && read.truncated);
    let (_guard, mut file) = read_only_file(b"abc");
    let read = file.read_capped(usize::MAX).unwrap();
    assert_eq!(read.bytes, b"abc");
    assert!(!read.truncated);
    let (_guard, mut empty) = read_only_file(b"");
    let read = empty.read_capped(0).unwrap();
    assert!(read.bytes.is_empty() && !read.truncated);
}

#[test]
fn a_sandbox_file_shows_its_entry_relative_path_and_stamp() {
    let (_guard, file) = read_only_file(b"abc");
    assert_eq!(file.relative_display(), "f.txt");
    assert_eq!(file.size(), 3);
    assert_eq!(file.stamp(), FileStamp::from_parts([1, 2, 3, 4, 5]));
    assert_ne!(file.stamp(), FileStamp::from_parts([1, 2, 3, 4, 6]));
    assert!(file.base().display().len() <= MAX_DISPLAY_BYTES);
}

#[test]
fn the_relative_path_of_a_file_is_escaped_for_display() {
    let dir = tempfile::tempdir().unwrap();
    let entry = CanonicalDir::new(dir.path()).unwrap();
    fs::write(dir.path().join("f"), b"x").unwrap();
    let file = SandboxFile::new(
        fs::File::open(dir.path().join("f")).unwrap(),
        FileStamp::from_parts([0; 5]),
        1,
        entry,
        "a\u{202e}b".to_owned(),
    );
    assert_eq!(file.relative_display(), "a\\u{202E}b");
}

#[test]
fn write_options_default_and_builders() {
    let defaults = WriteOptions::new();
    assert!(!defaults.create_dirs);
    assert_eq!(defaults.expect, Expect::Any);
    let stamp = FileStamp::from_parts([9; 5]);
    let set = WriteOptions::new()
        .with_create_dirs(true)
        .with_expect(Expect::Unchanged(stamp));
    assert!(set.create_dirs);
    assert_eq!(set.expect, Expect::Unchanged(stamp));
}

fn skeleton() -> (tempfile::TempDir, Sandbox) {
    let dir = tempfile::tempdir().unwrap();
    let anchor = CanonicalDir::new(dir.path()).unwrap();
    let inner = Inner {
        id: next_sandbox_id(),
        anchor: anchor.clone(),
        entries: Arc::from(vec![AllowedEntry::new(anchor, Access::ReadWrite)]),
        grants: Arc::from(Vec::new()),
        protected: Arc::from(Vec::new()),
        protected_set: Arc::default(),
        home: None,
        guarded: Arc::from(Vec::new()),
        guarded_forms: Arc::from(Vec::new()),
    };
    (
        dir,
        Sandbox {
            inner: Arc::new(inner),
        },
    )
}

#[test]
fn the_builder_keeps_the_anchor_and_the_accessors_read_the_inner_state() {
    let (_guard, sandbox) = skeleton();
    assert_eq!(sandbox.entries().len(), 1);
    assert_eq!(sandbox.entries()[0].access(), Access::ReadWrite);
    assert_eq!(sandbox.anchor(), sandbox.entries()[0].dir());
    let builder = Sandbox::builder(sandbox.anchor().clone())
        .entry(sandbox.entries()[0].clone())
        .protect("/x/y")
        .no_protected_dirs()
        .home("/h");
    assert_eq!(builder.entries.len(), 1);
    assert_eq!(builder.protect.len(), 1);
    assert!(builder.no_protected);
    assert_eq!(builder.home.as_deref(), Some(std::path::Path::new("/h")));
}

#[test]
fn sandbox_ids_are_unique() {
    let (a, b) = (next_sandbox_id(), next_sandbox_id());
    assert_ne!(a, b);
}

fn checked(sandbox: &Sandbox, always_eligible: bool) -> Checked {
    Checked {
        standing: Standing::Outside,
        need: Access::ReadWrite,
        entry: None,
        dir: sandbox.anchor().clone(),
        display: "/x/new/f.md".to_owned(),
        created_dirs: 1,
        target_exists: false,
        always_eligible,
        suggestion: None,
        lexical: vec!["x".to_owned(), "new".to_owned(), "f.md".to_owned()],
        canonical_rest: vec!["new".to_owned(), "f.md".to_owned()],
        owner: sandbox.inner.id,
        target_kind: None,
        op: super::grant::GrantOp::Access,
    }
}

#[test]
fn the_new_option_builders_set_their_fields() {
    let stop = Arc::new(AtomicBool::new(false));
    let options = RenameOptions::new()
        .with_overwrite(true)
        .with_create_dirs(true)
        .with_max_tree_entries(3)
        .with_stop(Arc::clone(&stop));
    assert!(options.overwrite && options.create_dirs);
    assert_eq!(options.max_tree_entries, Some(3));
    assert!(options.stop.is_some());
    let plain = RenameOptions::new();
    assert!(!plain.overwrite && !plain.create_dirs);
    assert!(plain.max_tree_entries.is_none() && plain.stop.is_none());
    assert!(
        RemoveOptions::new()
            .with_stop(stop)
            .stop
            .is_some_and(|flag| !flag.load(Ordering::Relaxed))
    );
    assert!(RemoveOptions::new().stop.is_none());
}

#[test]
fn checked_move_holds_both_halves_and_the_case_flag() {
    let (_guard, sandbox) = skeleton();
    let moved = CheckedMove::new(checked(&sandbox, true), checked(&sandbox, false), true);
    assert!(moved.source().always_eligible());
    assert!(!moved.destination().always_eligible());
    assert!(moved.case_only());
    assert_eq!(moved.source().target_kind(), None);
}

#[test]
fn with_guarded_adds_dirs_once_and_keeps_the_id() {
    let (_guard, sandbox) = skeleton();
    let other = tempfile::tempdir().unwrap();
    let dir = CanonicalDir::new(other.path()).unwrap();
    let guarded = sandbox.clone().with_guarded([dir.clone(), dir.clone()]);
    assert_eq!(guarded.inner.guarded.len(), 1);
    assert_eq!(guarded.inner.id, sandbox.inner.id);
    assert_eq!(guarded.with_guarded([dir]).inner.guarded.len(), 1);
    assert!(sandbox.inner.guarded.is_empty());
}

#[test]
fn the_move_cap_is_ten_thousand() {
    assert_eq!(MAX_MOVE_TREE_ENTRIES, 10_000);
}

#[test]
fn grant_once_binds_the_target_and_grant_dir_needs_eligibility() {
    let (_guard, sandbox) = skeleton();
    let eligible = checked(&sandbox, true);
    let once = eligible.grant_once();
    assert_eq!(once.scope(), GrantScope::Target);
    assert_eq!(once.access(), Access::ReadWrite);
    assert_eq!(once.display(), "/x/new/f.md");
    assert_eq!(once.dir(), sandbox.anchor());
    assert!(once.to_entry().is_none());
    assert_eq!(once.new_dirs, 1);
    assert_eq!(once.canonical_rest, ["new", "f.md"]);

    let dir = eligible.grant_dir().unwrap();
    assert_eq!(dir.scope(), GrantScope::Dir);
    assert_eq!(dir.display(), sandbox.anchor().display());
    let entry = dir.to_entry().unwrap();
    assert_eq!(entry.access(), Access::ReadWrite);
    assert_eq!(entry.dir(), sandbox.anchor());

    assert!(checked(&sandbox, false).grant_dir().is_none());
}

#[test]
fn with_grant_adds_the_grant_to_a_new_sandbox_and_leaves_the_old_one_alone() {
    let (_guard, sandbox) = skeleton();
    let grant = checked(&sandbox, true).grant_once();
    let with = sandbox.with_grant(&grant).unwrap();
    assert_eq!(sandbox.inner.grants.len(), 0);
    assert_eq!(with.inner.grants.len(), 1);
    assert_eq!(with.inner.id, sandbox.inner.id);
}

#[test]
fn the_error_display_is_wired_to_the_message() {
    let error = SandboxError::input(SandboxErrorKind::Tilde, "~/x");
    assert_eq!(error.to_string(), error.message());
    assert!(error.to_string().starts_with("~/x"));
    assert!(
        SandboxError::path(SandboxErrorKind::Empty)
            .to_string()
            .starts_with("the path")
    );
}
