//! File store integration tests (step 3.2): the envelope, crash recovery, sequences, locks, generations, `remove`,
//! safety (unix), the format fixtures, the T11 file cases and the 3.1 scenarios on a `FileStore`.

#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use llm_discovery_agent_core::mock::MockChatModel;
use llm_discovery_agent_core::session::file::{Durability, FileStore, Recovery, Retention};
use llm_discovery_agent_core::{
    CompactionStats, HistoryStore, IdempotencyKey, LoadReport, MemoryStore, Message, NewRecord,
    Provenance, Record, RecordFinish, Redactor, Seq, Session, SessionId, SessionState, SkillName,
    SkipReason, SkippedLine, StopReason, StoreError, StoreErrorKind, Timestamp, ToolCall, TurnId,
    UsageTotals,
};
use tempfile::TempDir;

use common::session_scenarios as scenarios;

// ------------------------------------------------------------------------------------------ helpers

struct Dir {
    _tmp: TempDir,
    root: PathBuf,
}

/// A fresh root path that does not exist yet (the store creates it, mode 0700 on unix).
fn dir() -> Dir {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("sessions");
    Dir { _tmp: tmp, root }
}

/// A fresh root that exists, so that a test can lay files out before opening a store.
fn laid_dir() -> Dir {
    let d = dir();
    make_root(&d.root);
    d
}

fn make_root(root: &Path) {
    fs::create_dir_all(root).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(root, fs::Permissions::from_mode(0o700)).unwrap();
    }
}

fn id(name: &str) -> SessionId {
    SessionId::new(name).unwrap()
}

fn store_in(root: &Path) -> FileStore {
    FileStore::builder(root).build().unwrap()
}

fn turn() -> TurnId {
    TurnId::from_string("t1")
}

fn human(text: &str) -> NewRecord {
    NewRecord::message(turn(), Message::human(text))
}

async fn put(store: &FileStore, session: &SessionId, text: &str) -> Record {
    store.append(session, human(text)).await.unwrap()
}

fn record(seq: u64, text: &str) -> Record {
    human(text).into_record(Seq(seq), Timestamp::from_millis(1_700_000_000_000 + seq))
}

/// Frames `rec` the way the store does: a CRC-32 over the exact bytes.
fn frame(rec: &str) -> String {
    format!(
        r#"{{"crc32":"{:08x}","rec":{rec}}}"#,
        crc32fast::hash(rec.as_bytes())
    )
}

fn rec_json(record: &Record) -> String {
    serde_json::to_string(record).unwrap()
}

/// The framed line of a message record.
fn line(seq: u64, text: &str) -> String {
    frame(&rec_json(&record(seq, text)))
}

fn header(session: &str, generation: u32, cause: &str, prev_last_seq: u64) -> String {
    format!(
        r#"{{"format":"llm-discovery-agent/session","version":1,"session":"{session}","generation":{generation},"cause":"{cause}","prev_last_seq":{prev_last_seq},"created_ms":1700000000000}}"#
    )
}

fn head(session: &str, generation: u32) -> String {
    let body = format!(
        r#"{{"format":"llm-discovery-agent/head","version":1,"session":"{session}","generation":{generation}"#
    );
    format!(
        r#"{body},"crc32":"{:08x}"}}"#,
        crc32fast::hash(body.as_bytes())
    )
}

/// A head line as this version writes it: the generation, the incarnation token, then the CRC.
fn head_with_token(session: &str, generation: u32, token: &str) -> String {
    let body = format!(
        r#"{{"format":"llm-discovery-agent/head","version":1,"session":"{session}","generation":{generation},"incarnation":"{token}""#
    );
    format!(
        r#"{body},"crc32":"{:08x}"}}"#,
        crc32fast::hash(body.as_bytes())
    )
}

fn tombstone(session: &str) -> String {
    let body = format!(
        r#"{{"format":"llm-discovery-agent/head","version":1,"session":"{session}","generation":0,"removed":true"#
    );
    format!(
        r#"{body},"crc32":"{:08x}"}}"#,
        crc32fast::hash(body.as_bytes())
    )
}

/// Writes a file the way the store would: mode 0600 on unix.
fn write_private(path: &Path, bytes: &[u8]) {
    #[cfg(unix)]
    {
        use std::io::Write as _;
        use std::os::unix::fs::OpenOptionsExt;
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(path)
            .unwrap();
        file.write_all(bytes).unwrap();
    }
    #[cfg(not(unix))]
    fs::write(path, bytes).unwrap();
}

fn gen_path(root: &Path, session: &str, generation: u32) -> PathBuf {
    root.join(format!("{session}.g{generation:06}.jsonl"))
}

fn head_path(root: &Path, session: &str) -> PathBuf {
    root.join(format!("{session}.head"))
}

/// Writes generation `generation` of `session` from its lines (each gets a newline) and points the head at it.
fn lay_out(root: &Path, session: &str, generation: u32, lines: &[String]) {
    let mut text = String::new();
    for l in lines {
        text.push_str(l);
        text.push('\n');
    }
    write_private(&gen_path(root, session, generation), text.as_bytes());
    write_private(
        &head_path(root, session),
        format!("{}\n", head(session, generation)).as_bytes(),
    );
}

/// Header plus message lines for seqs `1..=count`.
fn simple_lines(session: &str, count: u64) -> Vec<String> {
    let mut lines = vec![header(session, 1, "create", 0)];
    lines.extend((1..=count).map(|n| line(n, &format!("m{n}"))));
    lines
}

async fn load(store: &FileStore, session: &str) -> (SessionState, LoadReport) {
    store.load(&id(session)).await.unwrap()
}

fn seqs(state: &SessionState) -> Vec<u64> {
    state.records.iter().map(|r| r.seq().0).collect()
}

/// Nothing was damaged or repaired. (`is_clean` is also false for a session whose last turn is open.)
fn undamaged(report: &LoadReport) -> bool {
    !report.torn_tail
        && report.skipped.is_empty()
        && report.orphans.is_empty()
        && !report.head_recovered
}

fn why(report: &LoadReport) -> Vec<SkipReason> {
    report.skipped.iter().map(|s| s.why).collect()
}

/// Every file under the root except the `.lock` files, which any use of a session leaves behind.
fn files(root: &Path) -> Vec<String> {
    let mut names = all_files(root);
    names.retain(|name| !name.ends_with(".lock"));
    names
}

fn all_files(root: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(root)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    names
}

// ------------------------------------------------------------------------------------------ 3.2-A1

#[tokio::test]
async fn every_record_variant_round_trips_through_the_file() {
    let d = dir();
    let store = store_in(&d.root);
    let s = id("variants");
    let mut written = Vec::new();
    written.push(
        store
            .append(
                &s,
                human("hello \"quoted\" \\ and\nnewline")
                    .with_provenance(Provenance::scheduled("nightly"))
                    .with_idempotency_key(IdempotencyKey::new("key-1").unwrap())
                    .with_finish(RecordFinish::Interrupted)
                    .with_skill(SkillName::new("review").unwrap()),
            )
            .await
            .unwrap(),
    );
    written.push(
        store
            .append(
                &s,
                NewRecord::turn_end(turn(), StopReason::Completed, UsageTotals::new())
                    .with_recovered(true),
            )
            .await
            .unwrap(),
    );
    let (state, report) = store.load(&s).await.unwrap();
    assert!(report.is_clean());
    assert_eq!(state.records, written);
    assert_eq!(state.generation, 1);
    assert_eq!(state.last_seq, Seq(2));

    let compaction = store
        .append(
            &s,
            NewRecord::compaction("summary", Seq(2), CompactionStats::new(1, 10, 3)),
        )
        .await
        .unwrap();
    let reset = store.append(&s, NewRecord::Reset).await.unwrap();
    let (state, report) = store.load(&s).await.unwrap();
    assert!(report.is_clean());
    assert_eq!(state.records, vec![reset.clone()]);
    assert_eq!(state.generation, 3);

    // the compaction generation kept record 2 and ended with the summary
    let on_disk = fs::read_to_string(gen_path(&d.root, "variants", 2)).unwrap();
    let kept: Vec<&str> = on_disk.lines().collect();
    assert_eq!(kept.len(), 3, "header, the kept record, the compaction");
    assert!(kept[1].contains(r#""type":"turn_end""#));
    assert!(kept[2].contains(&format!(r#""seq":{}"#, compaction.seq().0)));
}

#[tokio::test]
async fn the_line_is_a_crc_envelope_around_the_record() {
    let d = dir();
    let store = store_in(&d.root);
    let r = put(&store, &id("shape"), "hi").await;
    let text = fs::read_to_string(gen_path(&d.root, "shape", 1)).unwrap();
    let mut lines = text.lines();
    let first = lines.next().unwrap();
    assert!(first.starts_with(r#"{"format":"llm-discovery-agent/session","version":1,"session":"shape","generation":1,"cause":"create","prev_last_seq":0,"created_ms":"#));
    let second = lines.next().unwrap();
    assert_eq!(second, frame(&rec_json(&r)));
    assert!(lines.next().is_none());
    let head_text = fs::read_to_string(head_path(&d.root, "shape")).unwrap();
    let token = incarnation_of(&d.root, "shape").expect("a created session has a token");
    assert_eq!(
        head_text,
        format!("{}\n", head_with_token("shape", 1, &token))
    );
}

#[tokio::test]
async fn a_record_over_one_mebibyte_is_refused_and_nothing_is_written() {
    let d = dir();
    let store = store_in(&d.root);
    let s = id("big");
    put(&store, &s, "before").await;
    let path = gen_path(&d.root, "big", 1);
    let before = fs::read(&path).unwrap();
    let error = store
        .append(&s, human(&"a".repeat(1 << 20)))
        .await
        .unwrap_err();
    assert_eq!(error.kind(), StoreErrorKind::TooLarge);
    assert!(matches!(error, StoreError::TooLarge { limit, .. } if limit == 1 << 20));
    assert_eq!(fs::read(&path).unwrap(), before);
    // the session still works, and the refused record took no seq
    assert_eq!(put(&store, &s, "after").await.seq(), Seq(2));
}

#[tokio::test]
async fn a_too_large_first_record_creates_no_files() {
    let d = dir();
    let store = store_in(&d.root);
    let error = store
        .append(&id("huge"), human(&"a".repeat(2 << 20)))
        .await
        .unwrap_err();
    assert_eq!(error.kind(), StoreErrorKind::TooLarge);
    assert!(files(&d.root).is_empty(), "{:?}", files(&d.root));
}

#[tokio::test]
async fn a_missing_session_loads_empty_and_clean() {
    let d = dir();
    let store = store_in(&d.root);
    let (state, report) = store.load(&id("nobody")).await.unwrap();
    assert!(state.records.is_empty());
    assert_eq!((state.last_seq, state.generation), (Seq(0), 0));
    assert!(report.is_clean());
    assert!(
        files(&d.root).is_empty(),
        "a load of a missing session creates nothing"
    );
}

#[tokio::test]
async fn a_second_store_over_the_same_directory_sees_the_records() {
    let d = dir();
    let first = store_in(&d.root);
    let s = id("shared");
    put(&first, &s, "one").await;
    let second = store_in(&d.root);
    let (state, report) = second.load(&s).await.unwrap();
    assert!(undamaged(&report));
    assert_eq!(seqs(&state), vec![1]);
    assert_eq!(put(&second, &s, "two").await.seq(), Seq(2));
}

// ------------------------------------------------------------------------------------------ 3.2-A2

#[tokio::test]
async fn a_torn_tail_at_every_byte_offset_is_skipped_and_the_next_append_starts_a_new_line() {
    let last = line(3, "third message with some length to it");
    let full = last.len() + 1;
    let prefix = {
        let mut p = String::new();
        for l in &simple_lines("torn", 2) {
            p.push_str(l);
            p.push('\n');
        }
        p
    };
    for cut in 1..full {
        let d = laid_dir();
        let mut bytes = prefix.clone().into_bytes();
        bytes.extend_from_slice(&last.as_bytes()[..cut.min(last.len())]);
        write_private(&gen_path(&d.root, "torn", 1), &bytes);
        write_private(
            &head_path(&d.root, "torn"),
            format!("{}\n", head("torn", 1)).as_bytes(),
        );
        let store = store_in(&d.root);
        let (state, report) = store.load(&id("torn")).await.unwrap();
        assert!(report.torn_tail, "cut {cut}");
        if cut == last.len() {
            // only the newline is missing: the record is whole, so it is kept
            assert!(report.skipped.is_empty(), "cut {cut}");
            assert_eq!(seqs(&state), vec![1, 2, 3], "cut {cut}");
        } else {
            assert_eq!(
                report.skipped,
                vec![SkippedLine::new(4, None, SkipReason::TornTail)],
                "cut {cut}"
            );
            assert_eq!(seqs(&state), vec![1, 2], "cut {cut}");
        }
        // nothing was truncated: the old bytes are a prefix of the file, and one newline was added
        let after = fs::read(gen_path(&d.root, "torn", 1)).unwrap();
        assert!(after.starts_with(&bytes), "cut {cut}");
        assert_eq!(after.len(), bytes.len() + 1, "cut {cut}");
        assert_eq!(after.last(), Some(&b'\n'));

        let next = put(&store, &id("torn"), "after").await;
        let (again, report) = store.load(&id("torn")).await.unwrap();
        assert!(
            !report.torn_tail,
            "cut {cut}: the repaired file is whole lines"
        );
        assert_eq!(again.records.last().unwrap(), &next, "cut {cut}");
        assert_eq!(
            next.seq(),
            Seq(if cut == last.len() { 4 } else { 3 }),
            "cut {cut}"
        );
    }
}

#[tokio::test]
async fn a_flipped_byte_is_a_checksum_skip_and_nothing_is_rewritten() {
    let d = laid_dir();
    let mut lines = simple_lines("flip", 3);
    lines[2] = lines[2].replace("m2", "mX");
    lay_out(&d.root, "flip", 1, &lines);
    let before = fs::read(gen_path(&d.root, "flip", 1)).unwrap();
    let store = store_in(&d.root);
    let (state, report) = load(&store, "flip").await;
    assert_eq!(
        report.skipped,
        vec![SkippedLine::new(3, None, SkipReason::Checksum)]
    );
    assert_eq!(seqs(&state), vec![1, 3]);
    assert!(!report.is_clean());
    assert_eq!(
        fs::read(gen_path(&d.root, "flip", 1)).unwrap(),
        before,
        "a load changes nothing when there is no torn tail"
    );
}

// ------------------------------------------------------------------------------------------ 3.2-A3

#[tokio::test]
async fn a_bad_crc_mid_file_does_not_hide_the_fifty_lines_after_it() {
    let d = laid_dir();
    let mut lines = simple_lines("fifty", 51);
    lines[2] = lines[2].replace("m2", "mX");
    lay_out(&d.root, "fifty", 1, &lines);
    let (state, report) = load(&store_in(&d.root), "fifty").await;
    assert_eq!(state.records.len(), 50);
    assert_eq!(why(&report), vec![SkipReason::Checksum]);
    assert_eq!(state.last_seq, Seq(51));
    assert_eq!(report.gaps.len(), 1, "seq 2 is missing, a trustworthy jump");
}

#[tokio::test]
async fn an_unknown_type_mid_file_is_skipped_but_its_seq_counts() {
    let d = laid_dir();
    let unknown = frame(r#"{"type":"hologram","seq":3,"at_ms":1,"x":[1,2]}"#);
    let lines = vec![
        header("unknown", 1, "create", 0),
        line(1, "a"),
        line(2, "b"),
        unknown.clone(),
        line(4, "d"),
    ];
    lay_out(&d.root, "unknown", 1, &lines);
    let store = store_in(&d.root);
    let (state, report) = load(&store, "unknown").await;
    assert_eq!(seqs(&state), vec![1, 2, 4]);
    assert_eq!(
        report.skipped,
        vec![SkippedLine::new(4, Some(Seq(3)), SkipReason::UnknownType)]
    );
    assert!(report.gaps.is_empty(), "the unknown line fills the gap");
    // the unknown line at the end still counts for the next seq
    let d2 = laid_dir();
    let lines = vec![
        header("tail", 1, "create", 0),
        line(1, "a"),
        frame(r#"{"type":"hologram","seq":7,"at_ms":1}"#),
    ];
    lay_out(&d2.root, "tail", 1, &lines);
    let store = store_in(&d2.root);
    assert_eq!(put(&store, &id("tail"), "next").await.seq(), Seq(8));
}

#[tokio::test]
async fn a_known_type_that_does_not_parse_keeps_its_seq() {
    let d = laid_dir();
    let lines = vec![
        header("broken", 1, "create", 0),
        line(1, "a"),
        frame(r#"{"type":"message","seq":2,"at_ms":1}"#),
        line(3, "c"),
    ];
    lay_out(&d.root, "broken", 1, &lines);
    let store = store_in(&d.root);
    let (state, report) = load(&store, "broken").await;
    assert_eq!(seqs(&state), vec![1, 3]);
    assert_eq!(
        report.skipped,
        vec![SkippedLine::new(3, Some(Seq(2)), SkipReason::Parse)]
    );
    assert!(report.gaps.is_empty(), "a damaged record is not a gap");
}

#[tokio::test]
async fn a_gap_is_accepted_and_reported() {
    let d = laid_dir();
    let lines = vec![
        header("gappy", 1, "create", 0),
        line(1, "a"),
        line(2, "b"),
        line(9, "c"),
        line(10, "d"),
    ];
    lay_out(&d.root, "gappy", 1, &lines);
    let store = store_in(&d.root);
    let (state, report) = load(&store, "gappy").await;
    assert_eq!(seqs(&state), vec![1, 2, 9, 10]);
    assert_eq!(
        report.gaps,
        vec![llm_discovery_agent_core::SeqGap::new(Seq(2), Seq(9))]
    );
    assert!(report.skipped.is_empty());
    assert!(undamaged(&report), "a gap alone is informational");
    assert_eq!(put(&store, &id("gappy"), "e").await.seq(), Seq(11));
}

#[tokio::test]
async fn a_duplicate_and_a_regression_are_skipped_as_out_of_order() {
    let d = laid_dir();
    let lines = vec![
        header("order", 1, "create", 0),
        line(1, "a"),
        line(2, "b"),
        line(2, "dup"),
        line(1, "back"),
        line(3, "c"),
    ];
    lay_out(&d.root, "order", 1, &lines);
    let (state, report) = load(&store_in(&d.root), "order").await;
    assert_eq!(seqs(&state), vec![1, 2, 3]);
    assert_eq!(
        report.skipped,
        vec![
            SkippedLine::new(4, Some(Seq(2)), SkipReason::SeqOutOfOrder),
            SkippedLine::new(5, Some(Seq(1)), SkipReason::SeqOutOfOrder),
        ]
    );
}

#[tokio::test]
async fn an_over_long_line_is_skipped_as_too_long_and_the_rest_survives() {
    let d = laid_dir();
    let long = "x".repeat(8 << 20);
    let lines = vec![
        header("long", 1, "create", 0),
        line(1, "a"),
        long,
        line(2, "b"),
    ];
    lay_out(&d.root, "long", 1, &lines);
    let (state, report) = load(&store_in(&d.root), "long").await;
    assert_eq!(seqs(&state), vec![1, 2]);
    assert_eq!(
        report.skipped,
        vec![SkippedLine::new(3, None, SkipReason::TooLong)]
    );
}

#[tokio::test]
async fn strict_makes_every_skip_but_a_torn_tail_an_error_and_accepts_gaps() {
    let strict = |root: &Path| {
        FileStore::builder(root)
            .recovery(Recovery::Strict)
            .build()
            .unwrap()
    };
    let cases: Vec<(&str, Vec<String>, SkipReason, u64)> = vec![
        (
            "crc",
            vec![
                header("crc", 1, "create", 0),
                line(1, "a"),
                line(2, "b").replace("\"b", "\"c"),
            ],
            SkipReason::Checksum,
            3,
        ),
        (
            "parse",
            vec![header("parse", 1, "create", 0), "garbage".to_owned()],
            SkipReason::Parse,
            2,
        ),
        (
            "unknown",
            vec![
                header("unknown", 1, "create", 0),
                frame(r#"{"type":"x","seq":1,"at_ms":1}"#),
            ],
            SkipReason::UnknownType,
            2,
        ),
        (
            "order",
            vec![header("order", 1, "create", 0), line(2, "a"), line(1, "b")],
            SkipReason::SeqOutOfOrder,
            3,
        ),
        (
            "toolong",
            vec![header("toolong", 1, "create", 0), "y".repeat(5 << 20)],
            SkipReason::TooLong,
            2,
        ),
    ];
    for (name, lines, reason, at) in cases {
        let d = laid_dir();
        lay_out(&d.root, name, 1, &lines);
        let error = strict(&d.root).load(&id(name)).await.unwrap_err();
        match error {
            StoreError::Corrupt { why, line, .. } => {
                assert_eq!((why, line), (reason, at), "{name}");
            }
            other => panic!("{name}: {other:?}"),
        }
        // Tolerant takes the same file
        assert!(store_in(&d.root).load(&id(name)).await.is_ok(), "{name}");
    }

    // a gap and a torn tail are fine under Strict
    let d = laid_dir();
    let mut bytes = String::new();
    for l in [header("fine", 1, "create", 0), line(1, "a"), line(5, "b")] {
        bytes.push_str(&l);
        bytes.push('\n');
    }
    bytes.push_str("{\"crc32\":\"00");
    write_private(&gen_path(&d.root, "fine", 1), bytes.as_bytes());
    write_private(
        &head_path(&d.root, "fine"),
        format!("{}\n", head("fine", 1)).as_bytes(),
    );
    let (state, report) = strict(&d.root).load(&id("fine")).await.unwrap();
    assert_eq!(seqs(&state), vec![1, 5]);
    assert!(report.torn_tail);
    assert_eq!(report.gaps.len(), 1);
}

#[cfg(feature = "__test-support")]
#[tokio::test]
async fn a_dropped_append_still_lands_and_the_next_one_waits_for_it() {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::mpsc;

    let d = dir();
    let calls = Arc::new(AtomicUsize::new(0));
    let (entered_tx, entered_rx) = mpsc::channel::<()>();
    let (go_tx, go_rx) = mpsc::channel::<()>();
    let go_rx = Mutex::new(go_rx);
    let entered_tx = Mutex::new(entered_tx);
    let first_on_disk_at_second_hook = Arc::new(Mutex::new(None));
    let seen = Arc::clone(&first_on_disk_at_second_hook);
    let path = gen_path(&d.root, "dropped", 1);
    let counter = Arc::clone(&calls);
    let store = Arc::new(
        FileStore::builder(&d.root)
            .before_write(move || {
                let n = counter.fetch_add(1, Ordering::SeqCst);
                if n == 0 {
                    entered_tx.lock().unwrap().send(()).unwrap();
                    go_rx.lock().unwrap().recv().unwrap();
                } else {
                    let text = fs::read_to_string(&path).unwrap_or_default();
                    *seen.lock().unwrap() = Some(text.contains("first"));
                }
            })
            .build()
            .unwrap(),
    );
    let s = id("dropped");

    let first = {
        let (store, s) = (Arc::clone(&store), s.clone());
        tokio::spawn(async move { store.append(&s, human("first")).await })
    };
    tokio::task::spawn_blocking(move || entered_rx.recv().unwrap())
        .await
        .unwrap();
    first.abort();
    assert!(first.await.unwrap_err().is_cancelled());

    let second = {
        let (store, s) = (Arc::clone(&store), s.clone());
        tokio::spawn(async move { store.append(&s, human("second")).await })
    };
    // the second append is queued behind the first write, which has not been released
    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "the second write has not started"
    );
    go_tx.send(()).unwrap();
    let second = second.await.unwrap().unwrap();
    assert_eq!(second.seq(), Seq(2));
    assert_eq!(
        *first_on_disk_at_second_hook.lock().unwrap(),
        Some(true),
        "the dropped append was on disk before the next one started"
    );
    let (state, report) = store.load(&s).await.unwrap();
    assert!(undamaged(&report));
    assert_eq!(seqs(&state), vec![1, 2]);
}

// ------------------------------------------------------------------------------------------ 3.2-A4

const CHILD_ENV: &str = "LLM_DISCOVERY_AGENT_LOCK_CHILD";

/// The child side of `lock_second_process_gets_locked`: the test binary runs it again with the env var set.
/// Without the variable it does nothing.
#[test]
fn lock_child_probe() {
    let Some(root) = std::env::var_os(CHILD_ENV) else {
        return;
    };
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let code = runtime.block_on(async {
        let store: Arc<dyn HistoryStore> =
            Arc::new(FileStore::builder(PathBuf::from(root)).build().unwrap());
        match Session::open(store, id("shared-lock")).await {
            Err(StoreError::Locked { .. }) => 3,
            Err(_) => 4,
            Ok(_) => 5,
        }
    });
    std::process::exit(code);
}

fn run_child(root: &Path) -> Option<i32> {
    std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "lock_child_probe", "--test-threads=1"])
        .env(CHILD_ENV, root)
        .stdout(std::process::Stdio::null())
        .status()
        .unwrap()
        .code()
}

#[tokio::test]
async fn lock_second_process_gets_locked() {
    let d = dir();
    let store = Arc::new(store_in(&d.root));
    put(&store, &id("shared-lock"), "written").await;
    let held = Session::open(
        Arc::clone(&store) as Arc<dyn HistoryStore>,
        id("shared-lock"),
    )
    .await
    .unwrap();

    let started = std::time::Instant::now();
    assert_eq!(run_child(&d.root), Some(3), "the child got Locked");
    assert!(
        started.elapsed() < std::time::Duration::from_secs(30),
        "it returned at once, with no wait"
    );

    drop(held);
    assert_eq!(
        run_child(&d.root),
        Some(5),
        "after the release the child opens it"
    );
}

#[tokio::test]
async fn a_second_open_in_the_same_process_gets_locked_at_once() {
    let d = dir();
    let store: Arc<dyn HistoryStore> = Arc::new(store_in(&d.root));
    let s = id("locked");
    let first = Session::open_or_create(Arc::clone(&store), s.clone())
        .await
        .unwrap()
        .into_session();
    let started = std::time::Instant::now();
    let error = Session::open_or_create(Arc::clone(&store), s.clone())
        .await
        .unwrap_err();
    assert_eq!(error.kind(), StoreErrorKind::Locked);
    assert!(started.elapsed() < std::time::Duration::from_secs(5));

    // a second store over the same directory is the same as a second process, for the lock
    let other: Arc<dyn HistoryStore> = Arc::new(store_in(&d.root));
    let error = Session::open_or_create(other, s.clone()).await.unwrap_err();
    assert_eq!(error.kind(), StoreErrorKind::Locked);

    drop(first);
    Session::open_or_create(store, s).await.unwrap();
}

#[tokio::test]
async fn the_lock_file_is_never_unlinked_remove_included() {
    let d = dir();
    let store = store_in(&d.root);
    let s = id("keeplock");
    put(&store, &s, "x").await;
    drop(store.lock(&s).await.unwrap());
    assert!(d.root.join("keeplock.lock").exists());
    store.remove(&s).await.unwrap();
    assert!(d.root.join("keeplock.lock").exists());
    assert_eq!(all_files(&d.root), vec!["keeplock.lock".to_owned()]);
}

// ------------------------------------------------------------------------------------------ 3.2-A5

/// A session in generation 1 with three messages, written by the store.
async fn three_messages(root: &Path, session: &str) -> FileStore {
    let store = store_in(root);
    for text in ["m1", "m2", "m3"] {
        put(&store, &id(session), text).await;
    }
    store
}

#[tokio::test]
async fn a_crash_after_each_switch_step_recovers_to_the_right_generation() {
    let reset_line = |seq: u64| {
        frame(&rec_json(
            &NewRecord::Reset.into_record(Seq(seq), Timestamp::from_millis(5)),
        ))
    };
    let g2 = |prev: u64| {
        format!(
            "{}\n{}\n",
            header("crash", 2, "reset", prev),
            reset_line(prev + 1)
        )
    };

    // step 1 done: an orphan g2 on disk, the head still names g1
    let d = dir();
    three_messages(&d.root, "crash").await;
    write_private(&gen_path(&d.root, "crash", 2), g2(3).as_bytes());
    let (state, report) = load(&store_in(&d.root), "crash").await;
    assert_eq!((state.generation, seqs(&state)), (1, vec![1, 2, 3]));
    assert_eq!(report.orphans, vec![2]);
    assert!(
        !gen_path(&d.root, "crash", 2).exists(),
        "the orphan is deleted"
    );
    assert!(!report.is_clean());
    // the next load is clean, apart from the open turn
    let (_, again) = load(&store_in(&d.root), "crash").await;
    assert!(again.orphans.is_empty());

    // step 2 done: the head temp file is written but not renamed
    let d = dir();
    three_messages(&d.root, "crash").await;
    write_private(&gen_path(&d.root, "crash", 2), g2(3).as_bytes());
    write_private(
        &d.root.join("crash.head.tmp"),
        format!("{}\n", head("crash", 2)).as_bytes(),
    );
    let (state, report) = load(&store_in(&d.root), "crash").await;
    assert_eq!(state.generation, 1);
    assert_eq!(report.orphans, vec![2]);
    assert!(!d.root.join("crash.head.tmp").exists());

    // step 3 done: the head is renamed, the old generation is still there (Retention::All)
    let d = dir();
    three_messages(&d.root, "crash").await;
    write_private(&gen_path(&d.root, "crash", 2), g2(3).as_bytes());
    write_private(
        &head_path(&d.root, "crash"),
        format!("{}\n", head("crash", 2)).as_bytes(),
    );
    let store = store_in(&d.root);
    let (state, report) = load(&store, "crash").await;
    assert_eq!((state.generation, seqs(&state)), (2, vec![4]));
    assert!(report.orphans.is_empty());
    assert!(gen_path(&d.root, "crash", 1).exists());
    assert_eq!(put(&store, &id("crash"), "after").await.seq(), Seq(5));
}

#[tokio::test]
async fn a_leftover_orphan_is_replaced_by_the_next_switch() {
    let d = dir();
    let store = three_messages(&d.root, "left").await;
    write_private(
        &gen_path(&d.root, "left", 2),
        b"garbage that is not a generation\n",
    );
    let reset = store.append(&id("left"), NewRecord::Reset).await.unwrap();
    assert_eq!(reset.seq(), Seq(4));
    let (state, report) = load(&store_in(&d.root), "left").await;
    assert_eq!((state.generation, seqs(&state)), (2, vec![4]));
    assert!(undamaged(&report));
}

#[tokio::test]
async fn an_orphan_with_a_torn_or_empty_header_is_deleted_too() {
    let d = dir();
    three_messages(&d.root, "tornorphan").await;
    write_private(&gen_path(&d.root, "tornorphan", 2), b"");
    write_private(
        &gen_path(&d.root, "tornorphan", 3),
        b"{\"format\":\"llm-disc",
    );
    let (state, report) = load(&store_in(&d.root), "tornorphan").await;
    assert_eq!(state.generation, 1);
    assert_eq!(report.orphans, vec![2, 3]);
}

#[tokio::test]
async fn a_corrupt_head_takes_the_highest_valid_generation_when_tolerant_and_fails_when_strict() {
    let d = dir();
    let store = three_messages(&d.root, "badhead").await;
    store
        .append(&id("badhead"), NewRecord::Reset)
        .await
        .unwrap();
    put(&store, &id("badhead"), "later").await;
    let head_file = head_path(&d.root, "badhead");
    let good = fs::read(&head_file).unwrap();
    for bad in [
        b"not a head\n".to_vec(),
        good.iter()
            .map(|b| if *b == b'2' { b'3' } else { *b })
            .collect(),
        Vec::new(),
    ] {
        write_private(&head_file, &bad);
        let strict = FileStore::builder(&d.root)
            .recovery(Recovery::Strict)
            .build()
            .unwrap();
        match strict.load(&id("badhead")).await.unwrap_err() {
            StoreError::Corrupt { why, .. } => assert_eq!(why, SkipReason::Head),
            other => panic!("{other:?}"),
        }
        let (state, report) = load(&store_in(&d.root), "badhead").await;
        assert!(report.head_recovered);
        assert_eq!((state.generation, seqs(&state)), (2, vec![4, 5]));
        // the head is rewritten from the files, with a new incarnation token (a store that cached a writer under
        // the old head opens the session again)
        let token = incarnation_of(&d.root, "badhead").expect("a rewritten head has a token");
        assert_eq!(
            fs::read_to_string(&head_file).unwrap(),
            format!("{}\n", head_with_token("badhead", 2, &token)),
            "the head is rewritten"
        );
        assert_ne!(
            fs::read(&head_file).unwrap(),
            good,
            "and the token is a new one"
        );
        let (_, again) = load(&store_in(&d.root), "badhead").await;
        assert!(!again.head_recovered);
    }
}

#[tokio::test]
async fn a_missing_head_with_generations_is_recovered_or_refused_by_mode() {
    let d = dir();
    three_messages(&d.root, "nohead").await;
    fs::remove_file(head_path(&d.root, "nohead")).unwrap();
    let strict = FileStore::builder(&d.root)
        .recovery(Recovery::Strict)
        .build()
        .unwrap();
    assert!(matches!(
        strict.load(&id("nohead")).await.unwrap_err(),
        StoreError::Corrupt {
            why: SkipReason::Head,
            ..
        }
    ));
    let (state, report) = load(&store_in(&d.root), "nohead").await;
    assert!(report.head_recovered);
    assert_eq!(seqs(&state), vec![1, 2, 3]);
}

#[tokio::test]
async fn a_first_generation_torn_before_its_head_was_written_is_a_new_session() {
    for debris in [&b""[..], b"{\"format\":\"llm-disc", b"not even json\n"] {
        let d = laid_dir();
        write_private(&gen_path(&d.root, "fresh", 1), debris);
        let store = store_in(&d.root);
        let (state, report) = load(&store, "fresh").await;
        assert!(state.records.is_empty() && report.is_clean());
        assert_eq!(state.generation, 0);
        // the next append replaces the debris
        assert_eq!(put(&store, &id("fresh"), "hello").await.seq(), Seq(1));
        let (state, report) = load(&store_in(&d.root), "fresh").await;
        assert!(undamaged(&report));
        assert_eq!(seqs(&state), vec![1]);
    }
    // but a head that exists and is damaged, over debris only, is not forgiven
    let d = laid_dir();
    write_private(&gen_path(&d.root, "fresh", 1), b"");
    write_private(&head_path(&d.root, "fresh"), b"damaged\n");
    assert!(matches!(
        store_in(&d.root).load(&id("fresh")).await.unwrap_err(),
        StoreError::Corrupt {
            why: SkipReason::MissingGeneration,
            ..
        }
    ));
}

#[tokio::test]
async fn a_missing_current_generation_fails_in_both_modes_and_never_falls_back() {
    let d = dir();
    let store = three_messages(&d.root, "gone").await;
    store.append(&id("gone"), NewRecord::Reset).await.unwrap();
    fs::remove_file(gen_path(&d.root, "gone", 2)).unwrap();
    for recovery in [Recovery::Tolerant, Recovery::Strict] {
        let store = FileStore::builder(&d.root)
            .recovery(recovery)
            .build()
            .unwrap();
        match store.load(&id("gone")).await.unwrap_err() {
            StoreError::Corrupt { why, .. } => assert_eq!(why, SkipReason::MissingGeneration),
            other => panic!("{other:?}"),
        }
        assert!(store.append(&id("gone"), human("x")).await.is_err());
    }
    assert!(gen_path(&d.root, "gone", 1).exists(), "nothing was deleted");
}

/// Security review M3: on a filesystem that does not tell `Demo` from `demo`, the head of `demo` is what `Demo`
/// reads. That is a hard error in every recovery mode for a load, an append and a remove, and nothing of `demo` is
/// touched. (Here the second head is a copy under the other name; on such a filesystem it is the same file.)
#[tokio::test]
async fn an_id_that_differs_only_by_case_never_overwrites_the_other_session() {
    let d = dir();
    let store = store_in(&d.root);
    put(&store, &id("demo"), "mine").await;
    // a copy keeps the file's private mode, which the store insists on
    let alias = d.root.join("Demo.head");
    if !alias.exists() {
        fs::copy(d.root.join("demo.head"), &alias).unwrap();
    }
    let before = fs::read(gen_path(&d.root, "demo", 1)).unwrap();
    for recovery in [Recovery::Tolerant, Recovery::Strict] {
        let store = FileStore::builder(&d.root)
            .recovery(recovery)
            .build()
            .unwrap();
        let other = id("Demo");
        for error in [
            store.load(&other).await.unwrap_err(),
            store.append(&other, human("theirs")).await.unwrap_err(),
            store.remove(&other).await.unwrap_err(),
        ] {
            match error {
                StoreError::Corrupt { why, .. } => {
                    assert_eq!(why, SkipReason::Head, "{recovery:?}")
                }
                other => panic!("{recovery:?}: {other:?}"),
            }
        }
    }
    assert_eq!(fs::read(gen_path(&d.root, "demo", 1)).unwrap(), before);
    let (state, _) = store_in(&d.root).load(&id("demo")).await.unwrap();
    assert_eq!(state.records.len(), 1, "demo is as it was");
}

/// A head that names another session by case (a rename on a case-insensitive filesystem leaves one) is skipped
/// by `list`, like an unsafe head: it must not fail the listing of every other session.
#[tokio::test]
async fn list_skips_a_head_that_clashes_by_case_and_lists_the_rest() {
    let d = dir();
    let store = store_in(&d.root);
    put(&store, &id("demo"), "mine").await;
    put(&store, &id("other"), "also mine").await;
    let alias = d.root.join("Demo.head");
    if !alias.exists() {
        fs::copy(d.root.join("demo.head"), &alias).unwrap();
    }
    let listed = store.list().await.unwrap();
    assert_eq!(listed, vec![id("demo"), id("other")]);
}

#[tokio::test]
async fn a_head_naming_a_generation_with_the_wrong_header_is_corrupt() {
    for (case, header_line) in [
        ("other-generation", header("wrong", 5, "create", 0)),
        (
            "newer-version",
            header("wrong", 1, "create", 0).replace("\"version\":1", "\"version\":2"),
        ),
        ("other-session", header("elsewhere", 1, "create", 0)),
        (
            "other-format",
            header("wrong", 1, "create", 0).replace("agent/session", "agent/other"),
        ),
    ] {
        let d = laid_dir();
        lay_out(&d.root, "wrong", 1, &[header_line, line(1, "a")]);
        match store_in(&d.root).load(&id("wrong")).await.unwrap_err() {
            StoreError::Corrupt { why, line, .. } => {
                assert_eq!((why, line), (SkipReason::MissingGeneration, 1), "{case}");
            }
            other => panic!("{case}: {other:?}"),
        }
    }
    // an empty or torn header is the same, because the head names the file
    for torn in ["", "{\"format\":\"llm-disc"] {
        let d = laid_dir();
        lay_out(&d.root, "wrong", 1, &[torn.to_owned()]);
        assert!(matches!(
            store_in(&d.root).load(&id("wrong")).await.unwrap_err(),
            StoreError::Corrupt {
                why: SkipReason::MissingGeneration,
                ..
            }
        ));
    }
}

#[tokio::test]
async fn a_reset_never_resurrects_older_records_even_when_its_generation_is_corrupt() {
    let d = dir();
    let store = three_messages(&d.root, "hidden").await;
    store.append(&id("hidden"), NewRecord::Reset).await.unwrap();
    put(&store, &id("hidden"), "after reset").await;
    // damage every line of the reset generation
    let path = gen_path(&d.root, "hidden", 2);
    let text = fs::read_to_string(&path).unwrap();
    let damaged: String = text
        .lines()
        .enumerate()
        .map(|(n, l)| {
            if n == 0 {
                format!("{l}\n")
            } else {
                format!("{}\n", l.replacen("crc32\":\"", "crc32\":\"0", 1))
            }
        })
        .collect();
    write_private(&path, damaged.as_bytes());
    let (state, report) = load(&store_in(&d.root), "hidden").await;
    assert_eq!(state.generation, 2);
    assert!(state.records.is_empty(), "{:?}", seqs(&state));
    assert_eq!(why(&report), vec![SkipReason::Checksum; 2]);
    // the numbers of lines whose checksum failed are not trusted (D86), but the header still carries the
    // last number of the generation before
    assert_eq!(state.last_seq, Seq(3));

    // and with the head gone, the highest generation still wins
    fs::remove_file(head_path(&d.root, "hidden")).unwrap();
    let (state, report) = load(&store_in(&d.root), "hidden").await;
    assert!(report.head_recovered);
    assert_eq!(state.generation, 2);
    assert!(state.records.is_empty());
}

// ------------------------------------------------------------------------------------ 3.2 security fixes

#[tokio::test]
async fn m1_a_damaged_head_with_a_damaged_newest_header_is_corrupt_and_deletes_nothing() {
    for head_missing in [false, true] {
        let d = dir();
        let store = three_messages(&d.root, "hidden").await;
        store.append(&id("hidden"), NewRecord::Reset).await.unwrap();
        drop(store);
        // the newest generation's header is unreadable but the file is not empty: it may be the reset
        write_private(&gen_path(&d.root, "hidden", 2), b"{\"format\":\"llm-disc\n");
        if head_missing {
            fs::remove_file(head_path(&d.root, "hidden")).unwrap();
        } else {
            write_private(&head_path(&d.root, "hidden"), b"not a head\n");
        }
        let before = files(&d.root);
        let error = store_in(&d.root).load(&id("hidden")).await.unwrap_err();
        assert!(
            matches!(
                error,
                StoreError::Corrupt {
                    why: SkipReason::MissingGeneration,
                    ..
                }
            ),
            "{error:?}"
        );
        assert_eq!(files(&d.root), before, "nothing is deleted or written");
    }
}

#[tokio::test]
async fn m1_an_empty_newest_generation_is_a_dead_creation_and_is_skipped() {
    let d = dir();
    let store = three_messages(&d.root, "dead").await;
    drop(store);
    write_private(&gen_path(&d.root, "dead", 2), b"");
    fs::remove_file(head_path(&d.root, "dead")).unwrap();
    let (state, report) = load(&store_in(&d.root), "dead").await;
    assert_eq!(state.generation, 1);
    assert!(report.head_recovered);
    assert_eq!(seqs(&state), vec![1, 2, 3]);
}

#[tokio::test]
async fn m2_a_load_while_another_store_holds_the_lock_repairs_nothing() {
    let d = dir();
    let s = id("busy");
    let store = three_messages(&d.root, "busy").await;
    drop(store);
    // debris a repair would remove: an orphan generation and a head temp file
    let mut orphan = header("busy", 2, "reset", 3);
    orphan.push('\n');
    write_private(&gen_path(&d.root, "busy", 2), orphan.as_bytes());
    write_private(&d.root.join("busy.head.tmp"), b"half a head");
    // a torn tail: the repair that ends the line must not run either (L-6)
    let current = gen_path(&d.root, "busy", 1);
    let mut torn = fs::read(&current).unwrap();
    torn.extend_from_slice(b"{\"crc32\":\"00");
    write_private(&current, &torn);
    let head_before = fs::read(d.root.join("busy.head")).unwrap();
    let holder = store_in(&d.root);
    let guard = holder.lock(&s).await.unwrap();

    let reader = store_in(&d.root);
    let (state, report) = reader.load(&s).await.unwrap();
    assert_eq!(seqs(&state), vec![1, 2, 3]);
    assert!(report.orphans.is_empty(), "no deletion without the lock");
    assert!(gen_path(&d.root, "busy", 2).exists());
    assert!(d.root.join("busy.head.tmp").exists());
    assert_eq!(
        fs::read(&current).unwrap(),
        torn,
        "the torn line is left as it was"
    );
    assert_eq!(fs::read(d.root.join("busy.head")).unwrap(), head_before);
    let error = reader.append(&s, human("no")).await.unwrap_err();
    assert_eq!(error.kind(), StoreErrorKind::Locked);

    drop(guard);
    let (_, report) = reader.load(&s).await.unwrap();
    assert_eq!(report.orphans, vec![2]);
    assert!(!gen_path(&d.root, "busy", 2).exists());
    assert!(!d.root.join("busy.head.tmp").exists());
}

#[tokio::test]
async fn m2_a_cached_writer_notices_that_another_store_switched_generations() {
    let d = dir();
    let s = id("moved");
    let first = store_in(&d.root);
    put(&first, &s, "one").await;
    let second = store_in(&d.root);
    second.append(&s, NewRecord::Reset).await.unwrap();
    // `first` still caches generation 1; the head now names generation 2
    let next = put(&first, &s, "two").await;
    assert_eq!(next.seq(), Seq(3));
    let (state, report) = load(&store_in(&d.root), "moved").await;
    assert!(undamaged(&report));
    assert_eq!(state.generation, 2);
    let text = fs::read_to_string(gen_path(&d.root, "moved", 2)).unwrap();
    assert!(text.contains("two"));
    assert!(
        !fs::read_to_string(gen_path(&d.root, "moved", 1))
            .unwrap()
            .contains("two")
    );
}

#[tokio::test]
async fn m3_retention_current_deletes_every_generation_below_the_head_on_open() {
    let d = dir();
    let store = three_messages(&d.root, "prune").await;
    store.append(&id("prune"), NewRecord::Reset).await.unwrap();
    store.append(&id("prune"), NewRecord::Reset).await.unwrap();
    drop(store);
    assert_eq!(files(&d.root).len(), 4);
    let current = FileStore::builder(&d.root)
        .retention(Retention::Current)
        .build()
        .unwrap();
    let (state, _) = load(&current, "prune").await;
    assert_eq!(state.generation, 3);
    assert_eq!(files(&d.root), vec!["prune.g000003.jsonl", "prune.head"]);
}

#[tokio::test]
async fn m4_every_string_field_is_scrubbed_not_only_the_message() {
    let redactor = Arc::new(Redactor::new().with_secret(SECRET).unwrap());
    let d = dir();
    let store = FileStore::builder(&d.root)
        .redactor(redactor)
        .build()
        .unwrap();
    let stop: StopReason = serde_json::from_value(serde_json::json!({
        "type": "hook",
        "code": "stop",
        "message": format!("refused: {SECRET}"),
    }))
    .unwrap();
    store
        .append(
            &id("stop"),
            NewRecord::turn_end(turn(), stop, UsageTotals::default()),
        )
        .await
        .unwrap();
    let all = bytes_of_all_files(&d.root);
    assert!(!all.contains(SECRET), "the stop text leaked");
    assert!(all.contains("[redacted]"));
}

#[tokio::test]
async fn l1_a_line_with_an_absurd_seq_is_not_believed() {
    let d = laid_dir();
    let mut lines = simple_lines("big", 1);
    lines.push(line((1 << 53) + 5, "huge seq"));
    lay_out(&d.root, "big", 1, &lines);
    write_private(
        &head_path(&d.root, "big"),
        format!("{}\n", head("big", 1)).as_bytes(),
    );
    let store = store_in(&d.root);
    let (state, report) = load(&store, "big").await;
    assert_eq!(seqs(&state), vec![1]);
    assert_eq!(why(&report), vec![SkipReason::SeqOutOfOrder]);
    assert_eq!(put(&store, &id("big"), "next").await.seq(), Seq(2));
}

#[tokio::test]
async fn l5_a_session_can_be_used_again_after_remove() {
    let d = dir();
    let store = three_messages(&d.root, "again").await;
    store.remove(&id("again")).await.unwrap();
    assert_eq!(put(&store, &id("again"), "fresh").await.seq(), Seq(1));
    let (state, report) = load(&store, "again").await;
    assert!(undamaged(&report));
    assert_eq!((state.generation, seqs(&state)), (1, vec![1]));
}

/// L-5: appends racing a `remove` on one store share the session's slot, so whatever order they take, the
/// directory ends consistent and the sequence numbers stay consecutive.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn l5_appends_racing_a_remove_leave_a_consistent_session() {
    let d = dir();
    let store = three_messages(&d.root, "race").await;
    let s = id("race");
    let mut tasks = Vec::new();
    for i in 0..8 {
        let (store, s) = (store.clone(), s.clone());
        tasks.push(tokio::spawn(async move {
            let _ = store.append(&s, human(&format!("racer {i}"))).await;
        }));
    }
    let remover = {
        let (store, s) = (store.clone(), s.clone());
        tokio::spawn(async move {
            let _ = store.remove(&s).await;
        })
    };
    for task in tasks {
        task.await.unwrap();
    }
    remover.await.unwrap();
    let (state, report) = load(&store_in(&d.root), "race").await;
    assert!(undamaged(&report), "{report:?}");
    let all = seqs(&state);
    let expected: Vec<u64> = (all.first().copied().unwrap_or(1)..)
        .take(all.len())
        .collect();
    assert_eq!(all, expected, "consecutive");
}

/// Gate 3, backend M2: an append whose caller is dropped after it started finishes before the next load, and one
/// dropped before it started (still waiting its turn) is never written, so no write lands after the load that
/// came next and leaves a session cache behind the disk.
#[cfg(feature = "__test-support")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn m2_a_dropped_append_never_lands_after_the_load_that_came_next() {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::mpsc;
    use std::time::Duration;

    let d = dir();
    let (entered_tx, entered_rx) = mpsc::channel::<()>();
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let (entered_tx, release_rx) = (Mutex::new(entered_tx), Mutex::new(release_rx));
    let calls = AtomicUsize::new(0);
    let store = FileStore::builder(&d.root)
        .before_write(move || {
            // the first append stops inside the store until the test lets it go
            if calls.fetch_add(1, Ordering::SeqCst) == 0 {
                entered_tx.lock().unwrap().send(()).unwrap();
                release_rx.lock().unwrap().recv().unwrap();
            }
        })
        .build()
        .unwrap();
    let s = id("dropped");

    let first = {
        let (store, s) = (store.clone(), s.clone());
        tokio::spawn(async move { store.append(&s, human("one")).await })
    };
    tokio::task::spawn_blocking(move || entered_rx.recv().unwrap())
        .await
        .unwrap();
    // a second append waits behind the first, and its caller gives up
    let second = {
        let (store, s) = (store.clone(), s.clone());
        tokio::spawn(async move { store.append(&s, human("two")).await })
    };
    tokio::time::sleep(Duration::from_millis(50)).await;
    second.abort();
    assert!(second.await.unwrap_err().is_cancelled());
    // the caller of the first gives up too, while its write is under way
    first.abort();
    assert!(first.await.unwrap_err().is_cancelled());
    // a load that comes next waits for the write under way
    let next = {
        let (store, s) = (store.clone(), s.clone());
        tokio::spawn(async move { store.load(&s).await })
    };
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(!next.is_finished(), "the load waits for the append");
    release_tx.send(()).unwrap();
    let (state, _) = next.await.unwrap().unwrap();
    assert_eq!(seqs(&state), vec![1], "the first landed, before the load");
    // nothing lands late: the second was never written
    tokio::time::sleep(Duration::from_millis(200)).await;
    let (state, _) = load(&store, "dropped").await;
    assert_eq!(
        seqs(&state),
        vec![1],
        "a dropped append that had not started stays unwritten"
    );
}

#[cfg(feature = "__test-support")]
#[tokio::test]
async fn l7_a_panic_inside_an_append_leaves_the_store_usable() {
    let d = dir();
    // The hook panics on the second append, while the cached writer is open (not Unopened): the slot's mutex is
    // poisoned with a live writer in it, and the next use must reset it and recover (L-5).
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let store = FileStore::builder(&d.root)
        .before_write(move || {
            let n = calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            assert!(n != 1, "hook panics on the second call");
        })
        .build()
        .unwrap();
    let s = id("poison");
    assert_eq!(put(&store, &s, "first").await.seq(), Seq(1));
    assert!(store.append(&s, human("lost")).await.is_err());
    assert_eq!(put(&store, &s, "kept").await.seq(), Seq(2));
    let (state, report) = load(&store, "poison").await;
    assert!(undamaged(&report));
    assert_eq!(seqs(&state), vec![1, 2]);
}

#[tokio::test]
async fn l9_only_canonical_generation_names_count() {
    let d = dir();
    let store = three_messages(&d.root, "names").await;
    drop(store);
    let mut stray = header("names", 2, "reset", 3);
    stray.push('\n');
    // seven digits: not the name the store writes, so not a generation and not an orphan to delete
    let odd = d.root.join("names.g0000002.jsonl");
    write_private(&odd, stray.as_bytes());
    let (state, report) = load(&store_in(&d.root), "names").await;
    assert!(undamaged(&report));
    assert_eq!(state.generation, 1);
    assert!(odd.exists());
}

#[tokio::test]
async fn l9_generation_zero_is_not_a_generation_file() {
    let d = dir();
    let store = three_messages(&d.root, "zero").await;
    drop(store);
    let mut stray = header("zero", 1, "create", 0);
    stray.push('\n');
    let zero = d.root.join("zero.g000000.jsonl");
    write_private(&zero, stray.as_bytes());
    let (state, report) = load(&store_in(&d.root), "zero").await;
    assert!(undamaged(&report));
    assert_eq!(state.generation, 1);
    assert!(
        zero.exists(),
        "not a generation, so not an orphan to delete"
    );
}

/// M1: two stores on one root, each with a cached writer, appending in turn. Each append must see the other's.
#[tokio::test]
async fn m1_two_stores_alternating_appends_never_lose_a_record() {
    let d = dir();
    let (a, b) = (store_in(&d.root), store_in(&d.root));
    let s = id("shared");
    assert_eq!(put(&a, &s, "a1").await.seq(), Seq(1));
    assert_eq!(put(&b, &s, "b2").await.seq(), Seq(2));
    assert_eq!(put(&a, &s, "a3").await.seq(), Seq(3));
    assert_eq!(put(&b, &s, "b4").await.seq(), Seq(4));
    let (state, report) = load(&store_in(&d.root), "shared").await;
    assert!(undamaged(&report));
    assert_eq!(seqs(&state), vec![1, 2, 3, 4]);
}

/// M2: a session removed by another store and created again must not be written through the old, unlinked file.
#[tokio::test]
async fn m2_a_removed_and_recreated_session_is_not_written_through_a_stale_writer() {
    let d = dir();
    let (a, b) = (store_in(&d.root), store_in(&d.root));
    let s = id("again2");
    put(&a, &s, "old1").await;
    put(&a, &s, "old2").await;
    b.remove(&s).await.unwrap();
    assert_eq!(put(&b, &s, "new1").await.seq(), Seq(1));
    // a still caches the writer of the first incarnation
    assert_eq!(put(&a, &s, "new2").await.seq(), Seq(2));
    let (state, report) = load(&store_in(&d.root), "again2").await;
    assert!(undamaged(&report));
    assert_eq!(seqs(&state), vec![1, 2]);
}

/// The incarnation token of a session's head, as written (16 hex digits), or none.
fn incarnation_of(root: &Path, session: &str) -> Option<String> {
    let head = fs::read_to_string(head_path(root, session)).unwrap();
    let rest = head.split(r#""incarnation":""#).nth(1)?;
    Some(rest.split('"').next().unwrap().to_owned())
}

/// A new session gets a token; appends, a compaction and a reset (new generations of the same session) keep it;
/// a session removed and created again gets another.
#[tokio::test]
async fn the_incarnation_token_is_minted_on_create_and_kept_through_generations() {
    let d = dir();
    let store = store_in(&d.root);
    let s = id("inc");
    put(&store, &s, "one").await;
    let token = incarnation_of(&d.root, "inc").expect("a created session has a token");
    assert_eq!(token.len(), 16);
    assert!(token.bytes().all(|b| b.is_ascii_hexdigit()));
    put(&store, &s, "two").await;
    assert_eq!(
        incarnation_of(&d.root, "inc").as_deref(),
        Some(token.as_str())
    );
    store
        .append(
            &s,
            NewRecord::compaction("summary", Seq(2), CompactionStats::new(1, 10, 3)),
        )
        .await
        .unwrap();
    assert!(
        d.root.join("inc.g000002.jsonl").exists(),
        "a new generation"
    );
    assert_eq!(
        incarnation_of(&d.root, "inc").as_deref(),
        Some(token.as_str())
    );
    store.append(&s, NewRecord::Reset).await.unwrap();
    assert!(
        d.root.join("inc.g000003.jsonl").exists(),
        "another generation"
    );
    assert_eq!(
        incarnation_of(&d.root, "inc").as_deref(),
        Some(token.as_str())
    );
    // another store, and a load, change nothing
    put(&store_in(&d.root), &s, "three").await;
    assert_eq!(
        incarnation_of(&d.root, "inc").as_deref(),
        Some(token.as_str())
    );
    // removed and created again: a different session
    store.remove(&s).await.unwrap();
    put(&store, &s, "again").await;
    let again = incarnation_of(&d.root, "inc").expect("the new session has a token");
    assert_ne!(again, token);
}

/// A caller that writes a `Reset` or a `Compaction` first (the agent never does, a `HistoryStore` caller can)
/// creates the session with that record, and it gets a token like any other new session.
#[tokio::test]
async fn a_session_whose_first_record_is_a_reset_or_a_compaction_gets_a_token() {
    let d = dir();
    let store = store_in(&d.root);
    store.append(&id("rfirst"), NewRecord::Reset).await.unwrap();
    let token =
        incarnation_of(&d.root, "rfirst").expect("a session created by a reset has a token");
    assert_eq!(token.len(), 16);
    store
        .append(
            &id("cfirst"),
            NewRecord::compaction("summary", Seq(1), CompactionStats::new(1, 10, 3)),
        )
        .await
        .unwrap();
    assert!(incarnation_of(&d.root, "cfirst").is_some());
    // and the token stays through the next generation
    store.append(&id("rfirst"), NewRecord::Reset).await.unwrap();
    assert_eq!(
        incarnation_of(&d.root, "rfirst").as_deref(),
        Some(token.as_str())
    );
}

/// A session an older version wrote (a head with no token) loads and appends, across two stores and a new
/// generation, and stays without a token: the old checks judge it.
#[tokio::test]
async fn a_head_without_a_token_still_loads_and_appends() {
    let d = laid_dir();
    lay_out(&d.root, "legacy", 1, &simple_lines("legacy", 2));
    assert_eq!(incarnation_of(&d.root, "legacy"), None);
    let (a, b) = (store_in(&d.root), store_in(&d.root));
    let s = id("legacy");
    assert_eq!(put(&a, &s, "a3").await.seq(), Seq(3));
    assert_eq!(put(&b, &s, "b4").await.seq(), Seq(4));
    assert_eq!(put(&a, &s, "a5").await.seq(), Seq(5));
    assert_eq!(incarnation_of(&d.root, "legacy"), None);
    a.append(&s, NewRecord::Reset).await.unwrap();
    assert_eq!(
        incarnation_of(&d.root, "legacy"),
        None,
        "a new generation carries no token it never had"
    );
    let (state, report) = load(&store_in(&d.root), "legacy").await;
    assert!(undamaged(&report));
    assert_eq!(state.records.len(), 1, "the reset hides what came before");
}

/// M3: `remove` and `HistoryStore::lock` ride out a lock that is gone a moment later, and a dropped lock can be
/// taken again at once.
#[tokio::test]
async fn m3_a_dropped_session_lock_can_be_taken_again_at_once() {
    let d = dir();
    let store = store_in(&d.root);
    let s = id("relock");
    for _ in 0..50 {
        let lock = store.lock(&s).await.unwrap();
        drop(lock);
    }
    put(&store, &s, "x").await;
    store.remove(&s).await.unwrap();
}

/// L-3: the store's scrub keeps numbers as numbers and still scrubs strings and keys.
#[tokio::test]
async fn l3_the_scrub_keeps_numbers_and_scrubs_strings() {
    let d = dir();
    let redactor = Arc::new(Redactor::new().with_secret("12345678").unwrap());
    let store = FileStore::builder(&d.root)
        .redactor(redactor)
        .build()
        .unwrap();
    let s = id("scrub");
    let call = ToolCall::new(
        "c1",
        "t",
        serde_json::json!({"n": 12345678, "k": "key 12345678"}),
    );
    let mut message = llm_discovery_agent_core::AiMessage::new("says 12345678");
    message.tool_calls = vec![call];
    store
        .append(&s, NewRecord::message(turn(), Message::Ai(message)))
        .await
        .unwrap();
    let text = fs::read_to_string(d.root.join("scrub.g000001.jsonl")).unwrap();
    assert!(text.contains("\"n\":12345678"), "{text}");
    assert!(
        !text.contains("says 12345678") && !text.contains("key 12345678"),
        "{text}"
    );
    let (state, report) = load(&store, "scrub").await;
    assert!(undamaged(&report));
    assert_eq!(seqs(&state), vec![1]);
}

/// L-4: no sequence number past the trusted bound is ever written.
#[tokio::test]
async fn l4_a_session_at_the_sequence_bound_refuses_the_next_append() {
    let d = dir();
    let s = id("bound");
    drop(three_messages(&d.root, "bound").await);
    let top = format!(
        "{}\n{}\n",
        header("bound", 1, "create", 0),
        line(1 << 53, "last")
    );
    write_private(&d.root.join("bound.g000001.jsonl"), top.as_bytes());
    let store = store_in(&d.root);
    assert!(store.append(&s, human("one too many")).await.is_err());
}

#[tokio::test]
async fn retention_all_keeps_old_generations_and_current_deletes_them() {
    let all = dir();
    let store = three_messages(&all.root, "keep").await;
    store.append(&id("keep"), NewRecord::Reset).await.unwrap();
    store
        .append(
            &id("keep"),
            NewRecord::compaction("s", Seq(5), CompactionStats::new(0, 1, 1)),
        )
        .await
        .unwrap();
    assert_eq!(
        files(&all.root),
        vec![
            "keep.g000001.jsonl",
            "keep.g000002.jsonl",
            "keep.g000003.jsonl",
            "keep.head"
        ]
    );

    let current = dir();
    let store = FileStore::builder(&current.root)
        .retention(Retention::Current)
        .build()
        .unwrap();
    for text in ["m1", "m2", "m3"] {
        put(&store, &id("prune"), text).await;
    }
    store.append(&id("prune"), NewRecord::Reset).await.unwrap();
    assert_eq!(
        files(&current.root),
        vec!["prune.g000002.jsonl", "prune.head"]
    );
    store
        .append(
            &id("prune"),
            NewRecord::compaction("s", Seq(4), CompactionStats::new(0, 1, 1)),
        )
        .await
        .unwrap();
    assert_eq!(
        files(&current.root),
        vec!["prune.g000003.jsonl", "prune.head"]
    );
    let (state, report) = load(&store, "prune").await;
    assert!(undamaged(&report));
    assert_eq!((state.generation, seqs(&state)), (3, vec![4, 5]));
}

#[tokio::test]
async fn an_append_of_reset_or_compaction_returns_only_after_the_head_names_the_new_generation() {
    let d = dir();
    let store = three_messages(&d.root, "atomic").await;
    let token = incarnation_of(&d.root, "atomic").expect("a created session has a token");
    let reset = store.append(&id("atomic"), NewRecord::Reset).await.unwrap();
    // the new generation is named by the head, which carries the same incarnation token
    assert_eq!(
        fs::read_to_string(head_path(&d.root, "atomic")).unwrap(),
        format!("{}\n", head_with_token("atomic", 2, &token))
    );
    let on_disk = fs::read_to_string(gen_path(&d.root, "atomic", 2)).unwrap();
    assert!(on_disk.contains(&frame(&rec_json(&reset))));
    let compaction = store
        .append(
            &id("atomic"),
            NewRecord::compaction("kept", Seq(4), CompactionStats::new(0, 1, 1)),
        )
        .await
        .unwrap();
    assert_eq!(
        fs::read_to_string(head_path(&d.root, "atomic")).unwrap(),
        format!("{}\n", head_with_token("atomic", 3, &token))
    );
    let (state, _) = load(&store, "atomic").await;
    assert_eq!(state.records, vec![reset, compaction]);
    assert_eq!(state.summary.as_deref(), Some("kept"));
}

#[tokio::test]
async fn a_compaction_keeps_records_from_kept_from_with_their_seqs_and_sums_the_usage_of_its_generation()
 {
    let d = dir();
    let store = store_in(&d.root);
    let s = id("compact");
    let mut usage = UsageTotals::new();
    usage.add(&UsageTotals::new());
    put(&store, &s, "m1").await;
    store
        .append(
            &s,
            NewRecord::turn_end(turn(), StopReason::Completed, UsageTotals::new()),
        )
        .await
        .unwrap();
    put(&store, &s, "m3").await;
    store
        .append(
            &s,
            NewRecord::turn_end(turn(), StopReason::Completed, UsageTotals::new()),
        )
        .await
        .unwrap();
    let compaction = store
        .append(
            &s,
            NewRecord::compaction("sum", Seq(3), CompactionStats::new(2, 9, 2)),
        )
        .await
        .unwrap();
    let (state, report) = load(&store, "compact").await;
    assert!(report.is_clean());
    assert_eq!(seqs(&state), vec![3, 4, 5]);
    assert_eq!(state.records.last().unwrap(), &compaction);
    assert_eq!(state.last_seq, Seq(5));
    // new appends continue after the compaction
    assert_eq!(put(&store, &s, "m6").await.seq(), Seq(6));
    let header_line = fs::read_to_string(gen_path(&d.root, "compact", 2)).unwrap();
    assert!(
        header_line
            .lines()
            .next()
            .unwrap()
            .contains(r#""cause":"compaction","prev_last_seq":4"#)
    );
}

#[tokio::test]
async fn a_failed_append_is_recovered_by_the_next_operation() {
    // A line half written by a crashed writer is ended by the next open, and the writer carries on.
    let d = dir();
    let store = three_messages(&d.root, "half").await;
    let path = gen_path(&d.root, "half", 1);
    let mut bytes = fs::read(&path).unwrap();
    bytes.extend_from_slice(b"{\"crc32\":\"1234");
    write_private(&path, &bytes);
    // the store still holds its cached writer; a fresh load repairs, and the append after it is whole
    let (state, report) = load(&store, "half").await;
    assert!(report.torn_tail);
    assert_eq!(seqs(&state), vec![1, 2, 3]);
    assert_eq!(put(&store, &id("half"), "next").await.seq(), Seq(4));
    let (state, report) = load(&store, "half").await;
    assert_eq!(seqs(&state), vec![1, 2, 3, 4]);
    assert_eq!(why(&report), vec![SkipReason::Parse]);
}

// ------------------------------------------------------------------------------------------ 3.2-A6

#[tokio::test]
async fn remove_deletes_every_generation_and_the_head_but_not_the_lock() {
    let d = dir();
    let store = three_messages(&d.root, "gone").await;
    store.append(&id("gone"), NewRecord::Reset).await.unwrap();
    put(&store, &id("other"), "stays").await;
    store.remove(&id("gone")).await.unwrap();
    assert_eq!(files(&d.root), vec!["other.g000001.jsonl", "other.head"]);
    assert!(all_files(&d.root).contains(&"gone.lock".to_string()));
    assert_eq!(store.list().await.unwrap(), vec![id("other")]);
    let (state, report) = load(&store, "gone").await;
    assert!(state.records.is_empty() && report.is_clean());
    // the id can start over
    assert_eq!(put(&store, &id("gone"), "again").await.seq(), Seq(1));
    assert_eq!(load(&store, "gone").await.0.generation, 1);
    store.remove(&id("never-existed")).await.unwrap();
}

#[tokio::test]
async fn remove_gives_locked_when_another_holder_has_the_session() {
    let d = dir();
    let store: Arc<dyn HistoryStore> = Arc::new(store_in(&d.root));
    let file_store = store_in(&d.root);
    let s = id("busy");
    put(&file_store, &s, "x").await;
    let held = Session::open(Arc::clone(&store), s.clone()).await.unwrap();
    let error = file_store.remove(&s).await.unwrap_err();
    assert_eq!(error.kind(), StoreErrorKind::Locked);
    assert!(gen_path(&d.root, "busy", 1).exists());
    drop(held);
    file_store.remove(&s).await.unwrap();
    assert!(!gen_path(&d.root, "busy", 1).exists());
}

#[tokio::test]
async fn an_interrupted_remove_is_finished_by_the_next_open() {
    let d = laid_dir();
    lay_out(&d.root, "dying", 1, &simple_lines("dying", 2));
    let mut g2 = header("dying", 2, "reset", 2);
    g2.push('\n');
    write_private(&gen_path(&d.root, "dying", 2), g2.as_bytes());
    write_private(&d.root.join("dying.head.tmp"), b"half a head");
    write_private(
        &head_path(&d.root, "dying"),
        format!("{}\n", tombstone("dying")).as_bytes(),
    );
    let store = store_in(&d.root);
    assert!(
        store.list().await.unwrap().is_empty(),
        "a tombstone is not listed"
    );
    let (state, report) = load(&store, "dying").await;
    assert!(state.records.is_empty());
    assert_eq!((state.last_seq, state.generation), (Seq(0), 0));
    assert!(report.is_clean());
    assert!(files(&d.root).is_empty(), "{:?}", files(&d.root));
}

#[tokio::test]
async fn list_returns_live_sessions_in_order() {
    let d = dir();
    let store = store_in(&d.root);
    assert!(store.list().await.unwrap().is_empty());
    for name in ["zeta", "alpha", "mid-1"] {
        put(&store, &id(name), "x").await;
    }
    store.remove(&id("mid-1")).await.unwrap();
    write_private(&d.root.join("stray.txt"), b"not a session");
    assert_eq!(store.list().await.unwrap(), vec![id("alpha"), id("zeta")]);
}

// ------------------------------------------------------------------------------------------ 3.2-A7

#[cfg(unix)]
mod safety {
    use std::os::unix::fs::{MetadataExt, PermissionsExt, symlink};

    use super::*;

    fn mode(path: &Path) -> u32 {
        fs::metadata(path).unwrap().permissions().mode() & 0o777
    }

    fn chmod(path: &Path, mode: u32) {
        fs::set_permissions(path, fs::Permissions::from_mode(mode)).unwrap();
    }

    fn unsafe_error(error: &StoreError) -> bool {
        matches!(error, StoreError::Unsafe { .. })
    }

    #[tokio::test]
    async fn new_files_are_0600_and_a_new_root_and_directories_are_0700() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("a").join("b").join("sessions");
        let store: Arc<dyn HistoryStore> = Arc::new(FileStore::builder(&root).build().unwrap());
        assert_eq!(mode(&root), 0o700);
        assert_eq!(mode(&tmp.path().join("a")), 0o700);
        let s = id("modes");
        let session = Session::open_or_create(Arc::clone(&store), s.clone())
            .await
            .unwrap()
            .into_session();
        store.append(&s, human("x")).await.unwrap();
        store.append(&s, NewRecord::Reset).await.unwrap();
        for name in [
            "modes.g000001.jsonl",
            "modes.g000002.jsonl",
            "modes.head",
            "modes.lock",
        ] {
            assert_eq!(mode(&root.join(name)), 0o600, "{name}");
            assert_eq!(fs::metadata(root.join(name)).unwrap().nlink(), 1, "{name}");
        }
        drop(session);
    }

    #[tokio::test]
    async fn a_group_or_world_writable_root_is_refused() {
        for bad in [0o770, 0o707, 0o777, 0o720] {
            let d = laid_dir();
            chmod(&d.root, bad);
            let error = FileStore::builder(&d.root).build().unwrap_err();
            assert!(unsafe_error(&error), "{bad:o}: {error:?}");
        }
        // group-readable is fine: only writes matter for the directory
        let d = laid_dir();
        chmod(&d.root, 0o750);
        assert!(FileStore::builder(&d.root).build().is_ok());
    }

    #[tokio::test]
    async fn a_symlinked_root_and_a_root_that_is_a_file_are_refused() {
        let real = laid_dir();
        let tmp = tempfile::tempdir().unwrap();
        let link = tmp.path().join("link");
        symlink(&real.root, &link).unwrap();
        assert!(unsafe_error(
            &FileStore::builder(&link).build().unwrap_err()
        ));

        let file = tmp.path().join("file");
        write_private(&file, b"x");
        assert!(unsafe_error(
            &FileStore::builder(&file).build().unwrap_err()
        ));
    }

    #[tokio::test]
    async fn a_symlinked_session_file_and_a_symlinked_lock_file_are_refused() {
        let d = dir();
        let store = store_in(&d.root);
        let s = id("linked");
        put(&store, &s, "x").await;
        let outside = tempfile::tempdir().unwrap();

        // the generation file
        let moved = outside.path().join("g1");
        fs::rename(gen_path(&d.root, "linked", 1), &moved).unwrap();
        symlink(&moved, gen_path(&d.root, "linked", 1)).unwrap();
        let error = store_in(&d.root).load(&s).await.unwrap_err();
        assert!(unsafe_error(&error), "{error:?}");
        fs::remove_file(gen_path(&d.root, "linked", 1)).unwrap();
        fs::rename(&moved, gen_path(&d.root, "linked", 1)).unwrap();

        // the head
        let moved = outside.path().join("head");
        fs::rename(head_path(&d.root, "linked"), &moved).unwrap();
        symlink(&moved, head_path(&d.root, "linked")).unwrap();
        let error = store_in(&d.root).load(&s).await.unwrap_err();
        assert!(unsafe_error(&error), "{error:?}");
        fs::remove_file(head_path(&d.root, "linked")).unwrap();
        fs::rename(&moved, head_path(&d.root, "linked")).unwrap();

        // the lock file
        let target = outside.path().join("lock");
        write_private(&target, b"");
        fs::remove_file(d.root.join("linked.lock")).unwrap();
        symlink(&target, d.root.join("linked.lock")).unwrap();
        let error = store_in(&d.root).lock(&s).await.unwrap_err();
        assert!(unsafe_error(&error), "{error:?}");
        assert!(store_in(&d.root).remove(&s).await.is_err());
    }

    #[tokio::test]
    async fn list_skips_an_unsafe_head_instead_of_failing() {
        let d = dir();
        let store = store_in(&d.root);
        put(&store, &id("good"), "x").await;
        put(&store, &id("bad"), "x").await;
        let outside = tempfile::tempdir().unwrap();
        let moved = outside.path().join("head");
        fs::rename(head_path(&d.root, "bad"), &moved).unwrap();
        symlink(&moved, head_path(&d.root, "bad")).unwrap();
        assert_eq!(store.list().await.unwrap(), vec![id("good")]);
    }

    #[tokio::test]
    async fn an_existing_group_readable_file_is_refused() {
        for name in ["perm.g000001.jsonl", "perm.head"] {
            let d = dir();
            let store = store_in(&d.root);
            put(&store, &id("perm"), "x").await;
            chmod(&d.root.join(name), 0o640);
            let error = store_in(&d.root).load(&id("perm")).await.unwrap_err();
            assert!(unsafe_error(&error), "{name}: {error:?}");
            chmod(&d.root.join(name), 0o606);
            let error = store_in(&d.root).load(&id("perm")).await.unwrap_err();
            assert!(unsafe_error(&error), "{name}: {error:?}");
        }
    }

    #[tokio::test]
    async fn a_file_with_two_links_is_refused() {
        let d = dir();
        let store = store_in(&d.root);
        put(&store, &id("links"), "x").await;
        let elsewhere = tempfile::tempdir().unwrap();
        fs::hard_link(gen_path(&d.root, "links", 1), elsewhere.path().join("copy")).unwrap();
        let error = store_in(&d.root).load(&id("links")).await.unwrap_err();
        assert!(unsafe_error(&error), "{error:?}");
        // the check runs when a file is opened, so a store that has not opened it yet is refused too
        let fresh = store_in(&d.root);
        assert!(unsafe_error(
            &fresh.append(&id("links"), human("y")).await.unwrap_err()
        ));
    }

    /// Linux only: `rustix` has no `mknodat` on macOS. The refusal itself is the same code path on every unix
    /// (the open is non-blocking and the file type is checked), and the symlink and hard-link tests above cover
    /// that path on macOS.
    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn a_fifo_in_place_of_a_session_file_is_refused_without_blocking() {
        use rustix::fs::{CWD, FileType, Mode, mknodat};
        for name in ["fifo.head", "fifo.lock"] {
            let d = laid_dir();
            mknodat(
                CWD,
                d.root.join(name),
                FileType::Fifo,
                Mode::RUSR | Mode::WUSR,
                0,
            )
            .unwrap();
            let store = store_in(&d.root);
            let error = if name.ends_with("head") {
                store.load(&id("fifo")).await.unwrap_err()
            } else {
                store.lock(&id("fifo")).await.unwrap_err()
            };
            assert!(unsafe_error(&error), "{name}: {error:?}");
        }
    }

    #[tokio::test]
    async fn a_failed_check_leaves_the_files_alone() {
        let d = dir();
        put(&store_in(&d.root), &id("safe"), "x").await;
        chmod(&d.root.join("safe.g000001.jsonl"), 0o644);
        let before = fs::read(d.root.join("safe.g000001.jsonl")).unwrap();
        let fresh = store_in(&d.root);
        assert!(unsafe_error(
            &fresh.append(&id("safe"), human("y")).await.unwrap_err()
        ));
        assert_eq!(fs::read(d.root.join("safe.g000001.jsonl")).unwrap(), before);
    }
}

// ------------------------------------------------------------------------------------------ 3.2-A8

const FIXTURE_ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/sessions");

fn fixture_record(seq: u64, new: NewRecord) -> String {
    frame(&rec_json(&new.into_record(
        Seq(seq),
        Timestamp::from_millis(1_765_612_800_000 + seq * 1000),
    )))
}

fn human_at(seq: u64, text: &str) -> String {
    fixture_record(
        seq,
        NewRecord::message(TurnId::from_string("t_1"), Message::human(text)),
    )
}

fn ai_at(seq: u64, text: &str) -> String {
    fixture_record(
        seq,
        NewRecord::message(
            TurnId::from_string("t_1"),
            Message::Ai(llm_discovery_agent_core::AiMessage::new(text)),
        ),
    )
}

fn end_at(seq: u64) -> String {
    fixture_record(
        seq,
        NewRecord::turn_end(
            TurnId::from_string("t_1"),
            StopReason::Completed,
            UsageTotals::new(),
        ),
    )
}

fn join_lines(lines: &[String]) -> Vec<u8> {
    let mut text = String::new();
    for l in lines {
        text.push_str(l);
        text.push('\n');
    }
    text.into_bytes()
}

/// A fixture: a directory name and the files in it (name and bytes).
type Fixture = (&'static str, Vec<(String, Vec<u8>)>);

/// Every fixture. Dates are fixed, so the bytes are stable.
fn fixture_cases() -> Vec<Fixture> {
    let head1 = format!("{}\n", head("demo", 1)).into_bytes();
    let gen1 = |lines: Vec<String>| join_lines(&lines);
    let h1 = header("demo", 1, "create", 0).replace("1700000000000", "1765612800000");
    let clean_lines = vec![
        h1.clone(),
        human_at(1, "Weather in Oslo?"),
        ai_at(2, "Rainy, 7 degrees."),
        end_at(3),
    ];

    let mut torn = gen1(clean_lines.clone());
    torn.extend_from_slice(&human_at(4, "And tomorrow?").as_bytes()[..40]);

    let mut crc_lines = clean_lines.clone();
    crc_lines[2] = crc_lines[2].replace("Rainy", "Sunny");

    let gap_lines = vec![
        h1.clone(),
        human_at(1, "first"),
        ai_at(2, "second"),
        human_at(7, "after a gap"),
        ai_at(8, "reply"),
        end_at(9),
    ];

    let g1_two = vec![
        h1.clone(),
        human_at(1, "before the reset"),
        ai_at(2, "ok"),
        end_at(3),
    ];
    let g2_two = vec![
        header("demo", 2, "reset", 3).replace("1700000000000", "1765612801000"),
        fixture_record(4, NewRecord::Reset),
        human_at(5, "after the reset"),
    ];

    let skill_lines = vec![
        h1.clone(),
        fixture_record(
            1,
            NewRecord::message(
                TurnId::from_string("t_1"),
                Message::Tool(llm_discovery_agent_core::ToolMessage::new(
                    "call_1",
                    llm_discovery_agent_core::ToolOutput::text("Check the diff."),
                )),
            )
            .with_skill(SkillName::new("review").unwrap())
            .with_idempotency_key(IdempotencyKey::new("msg-42").unwrap())
            .with_finish(RecordFinish::Truncated),
        ),
        end_at(2),
    ];

    let file = |name: &str, bytes: Vec<u8>| (name.to_owned(), bytes);
    vec![
        (
            "clean",
            vec![
                file("demo.g000001.jsonl", gen1(clean_lines.clone())),
                file("demo.head", head1.clone()),
            ],
        ),
        (
            "torn_tail",
            vec![
                file("demo.g000001.jsonl", torn),
                file("demo.head", head1.clone()),
            ],
        ),
        (
            "crc_failure",
            vec![
                file("demo.g000001.jsonl", gen1(crc_lines)),
                file("demo.head", head1.clone()),
            ],
        ),
        (
            "seq_gap",
            vec![
                file("demo.g000001.jsonl", gen1(gap_lines)),
                file("demo.head", head1.clone()),
            ],
        ),
        (
            "two_generations",
            vec![
                file("demo.g000001.jsonl", gen1(g1_two)),
                file("demo.g000002.jsonl", gen1(g2_two)),
                file("demo.head", format!("{}\n", head("demo", 2)).into_bytes()),
            ],
        ),
        (
            "skill",
            vec![
                file("demo.g000001.jsonl", gen1(skill_lines)),
                file("demo.head", head1.clone()),
            ],
        ),
        (
            "tombstone",
            vec![
                file("demo.g000001.jsonl", gen1(clean_lines)),
                file("demo.head", format!("{}\n", tombstone("demo")).into_bytes()),
            ],
        ),
    ]
}

/// Writes the fixtures. Run by hand after a deliberate format change:
/// `cargo test -p llm-discovery-agent-core --test file_store regenerate_fixtures -- --ignored`.
#[test]
#[ignore = "writes the committed fixtures"]
fn regenerate_fixtures() {
    for (case, files) in fixture_cases() {
        let dir = Path::new(FIXTURE_ROOT).join(case);
        fs::create_dir_all(&dir).unwrap();
        for (name, bytes) in files {
            fs::write(dir.join(name), bytes).unwrap();
        }
    }
}

#[test]
fn the_committed_fixtures_are_byte_exact() {
    for (case, files) in fixture_cases() {
        let dir = Path::new(FIXTURE_ROOT).join(case);
        let mut expected_names: Vec<String> = files.iter().map(|(n, _)| n.clone()).collect();
        expected_names.sort();
        assert_eq!(files_in(&dir), expected_names, "{case}");
        for (name, bytes) in files {
            assert_eq!(
                fs::read(dir.join(&name)).unwrap(),
                bytes,
                "{case}/{name}: run regenerate_fixtures if the format changed on purpose"
            );
        }
    }
}

fn files_in(dir: &Path) -> Vec<String> {
    files(dir)
}

#[tokio::test]
async fn each_fixture_loads_to_its_snapshot() {
    for (case, _) in fixture_cases() {
        let d = laid_dir();
        for entry in fs::read_dir(Path::new(FIXTURE_ROOT).join(case)).unwrap() {
            let entry = entry.unwrap();
            // a checkout does not keep the 0600 mode, so the copy sets it
            write_private(
                &d.root.join(entry.file_name()),
                &fs::read(entry.path()).unwrap(),
            );
        }
        let store = store_in(&d.root);
        let (state, report) = store.load(&id("demo")).await.unwrap();
        insta::assert_json_snapshot!(
            format!("fixture_{case}"),
            serde_json::json!({ "state": state, "report": report })
        );
    }
}

#[test]
fn the_gitattributes_rule_keeps_the_fixtures_byte_exact() {
    let attributes =
        fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../.gitattributes")).unwrap();
    assert!(
        attributes
            .lines()
            .any(|l| l.trim() == "crates/llm-discovery-agent-core/tests/fixtures/sessions/** -text"),
        "{attributes}"
    );
}

// ------------------------------------------------------------------------------------------ 3.2-A9

const SECRET: &str = "s3cr3t-token-value-4711";
const QUOTED: &str = "pa\"ss\\word-1234";

fn bytes_of_all_files(root: &Path) -> String {
    let mut all = String::new();
    for entry in fs::read_dir(root).unwrap() {
        let path = entry.unwrap().path();
        // `<id>.lock` is the lock file: it holds nothing, and on Windows a held lock makes it unreadable
        if path.extension().is_some_and(|ext| ext == "lock") {
            assert_eq!(
                fs::metadata(&path).unwrap().len(),
                0,
                "a lock file holds no data"
            );
            continue;
        }
        all.push_str(&String::from_utf8_lossy(&fs::read(path).unwrap()));
    }
    all
}

#[tokio::test]
async fn the_store_scrubs_every_string_before_it_serializes() {
    let redactor = Arc::new(
        Redactor::new()
            .with_secret(SECRET)
            .unwrap()
            .with_secret(QUOTED)
            .unwrap(),
    );
    let d = dir();
    let store = FileStore::builder(&d.root)
        .redactor(redactor)
        .build()
        .unwrap();
    let s = id("t11");
    let arguments = serde_json::json!({
        "query": format!("find {SECRET}"),
        "nested": [{ "key": QUOTED }],
    });
    let call = ToolCall::new("c1", "lookup", arguments);
    let appended = [
        NewRecord::message(turn(), Message::human(format!("my token is {SECRET}"))),
        NewRecord::message(
            turn(),
            Message::Ai(
                llm_discovery_agent_core::AiMessage::new(format!("using {QUOTED}"))
                    .with_reasoning(format!("thinking about {SECRET}"))
                    .with_tool_call(call),
            ),
        ),
        NewRecord::message(
            turn(),
            Message::human("config api_key=sk_live_ABCDEF0123456789 here"),
        ),
        NewRecord::compaction(
            format!("the user shared {SECRET} and {QUOTED}"),
            Seq(1),
            CompactionStats::new(1, 2, 1),
        ),
    ];
    let mut returned = Vec::new();
    for new in appended {
        returned.push(store.append(&s, new).await.unwrap());
    }
    let all = bytes_of_all_files(&d.root);
    assert!(!all.contains(SECRET), "the literal leaked");
    assert!(
        !all.contains("pa\\\"ss"),
        "the JSON-escaped quoted secret leaked"
    );
    assert!(
        !all.contains("sk_live_ABCDEF0123456789"),
        "the pattern match leaked"
    );
    assert!(all.contains("[redacted]"));
    // what append returns is what was stored
    let (state, _) = load(&store, "t11").await;
    assert_eq!(state.records.last().unwrap(), returned.last().unwrap());
    let summary = state.summary.unwrap();
    assert!(!summary.contains(SECRET) && summary.contains("[redacted]"));
    let carried = serde_json::to_string(&state.records).unwrap();
    assert!(!carried.contains(SECRET));
    // a call keeps its id and name, and loses the secret in its arguments
    assert!(
        fs::read_to_string(gen_path(&d.root, "t11", 1))
            .unwrap()
            .contains(r#""id":"c1""#)
    );
}

#[tokio::test]
async fn without_a_redactor_nothing_is_scrubbed() {
    let d = dir();
    let store = store_in(&d.root);
    put(&store, &id("plain"), &format!("token {SECRET}")).await;
    assert!(bytes_of_all_files(&d.root).contains(SECRET));
}

#[tokio::test]
async fn a_turn_through_an_agent_keeps_the_canary_out_of_the_file_and_the_trace() {
    let (capture, _guard) = common::capture::Capture::install();
    let (_, b) = common::builder(
        MockChatModel::new("m")
            .reply(common::said(&format!("noted, {SECRET} and {QUOTED}")))
            .reply(common::said("ok")),
    );
    let agent = b
        .redact(SECRET)
        .redact(QUOTED)
        .redact_content(true)
        .build()
        .unwrap();
    let d = dir();
    let store: Arc<dyn HistoryStore> = Arc::new(
        FileStore::builder(&d.root)
            .redactor(agent.redactor())
            .build()
            .unwrap(),
    );
    let session = Session::open_or_create(Arc::clone(&store), id("t11-agent"))
        .await
        .unwrap()
        .into_session();
    common::drain(agent.chat(&session, format!("keep {SECRET} and {QUOTED} secret"))).await;
    common::drain(agent.chat(&session, "again api_key=ABCDEFGH12345678")).await;
    let all = bytes_of_all_files(&d.root);
    assert!(!all.contains(SECRET), "{all}");
    assert!(!all.contains("pa\\\"ss") && !all.contains(QUOTED));
    assert!(!all.contains("ABCDEFGH12345678"));
    session.reset().await.unwrap();
    for entry in capture.all() {
        assert!(!entry.text.contains(SECRET), "leaked: {entry:?}");
    }
}

#[tokio::test]
async fn a_store_error_does_not_carry_content() {
    let d = laid_dir();
    let lines = vec![
        header("err", 1, "create", 0),
        format!("{} {SECRET}", "garbage"),
    ];
    lay_out(&d.root, "err", 1, &lines);
    let strict = FileStore::builder(&d.root)
        .recovery(Recovery::Strict)
        .build()
        .unwrap();
    let error = strict.load(&id("err")).await.unwrap_err();
    let shown = format!("{error} {error:?}");
    assert!(!shown.contains(SECRET), "{shown}");
}

// ------------------------------------------------------------------------------------------ 3.2-A10

#[test]
fn the_debug_output_shows_the_root_and_the_settings_and_no_secret() {
    let d = dir();
    let redactor = Arc::new(Redactor::new().with_secret(SECRET).unwrap());
    let builder = FileStore::builder(&d.root)
        .durability(Durability::Flush)
        .recovery(Recovery::Strict)
        .retention(Retention::Current)
        .redactor(redactor);
    let shown_builder = format!("{builder:?}");
    let store = builder.build().unwrap();
    let shown = format!("{store:?}");
    for text in [&shown, &shown_builder] {
        assert!(!text.contains(SECRET), "{text}");
        assert!(
            text.contains("Flush") && text.contains("Strict") && text.contains("Current"),
            "{text}"
        );
        // `Debug` escapes a Windows path's backslashes, so compare with the path's own `Debug` form
        let root = format!("{:?}", d.root);
        assert!(text.contains(root.trim_matches('"')), "{text}");
    }
}

// ------------------------------------------------------------------------------------------ 3.2-A11

fn on_a_file_store() -> (Dir, Arc<dyn HistoryStore>) {
    let d = dir();
    let store: Arc<dyn HistoryStore> = Arc::new(store_in(&d.root));
    (d, store)
}

#[tokio::test]
async fn scenario_two_turns_give_the_same_records_as_the_memory_store() {
    let (_d, store) = on_a_file_store();
    let labels = scenarios::two_turns_persist_in_order(store).await;
    let memory = scenarios::two_turns_persist_in_order(Arc::new(MemoryStore::new())).await;
    assert_eq!(labels, memory, "the same records as the in-memory store");
}

#[tokio::test]
async fn scenario_a_tool_round_is_persisted() {
    let (_d, store) = on_a_file_store();
    scenarios::a_tool_round_is_persisted_with_its_result(store).await;
}

#[tokio::test]
async fn scenario_an_open_turn_is_closed_once() {
    let (_d, store) = on_a_file_store();
    scenarios::an_open_turn_is_closed_exactly_once(store).await;
}

#[tokio::test]
async fn scenario_idempotency_and_retry() {
    let (_d, store) = on_a_file_store();
    scenarios::idempotency_and_retry(store).await;
}

#[tokio::test]
async fn scenario_fences_hold_on_projected_history() {
    let (_d, store) = on_a_file_store();
    scenarios::fences_hold_on_projected_history(store).await;
}

#[tokio::test]
async fn scenario_reset_and_compaction_are_atomic() {
    let (_d, store) = on_a_file_store();
    scenarios::reset_and_compaction_are_atomic(store).await;
}

#[tokio::test]
async fn scenario_a_failed_stream_closes_the_turn() {
    let (_d, store) = on_a_file_store();
    scenarios::a_failed_stream_closes_the_turn(store).await;
}

#[tokio::test]
async fn scenario_the_loop_scenarios_run_on_a_session() {
    let (_d, store) = on_a_file_store();
    scenarios::the_loop_scenarios_run_on_a_session(store).await;
}

// ------------------------------------------------------------------------------------------ 3.2-A12

#[test]
fn the_format_page_covers_every_documented_point() {
    let page = fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/docs/session-format.md"
    ))
    .unwrap();
    for needle in [
        "crc32",
        "generation",
        "head",
        "tombstone",
        "incarnation",
        "0600",
        "0700",
        "symbolic link",
        "best-effort",
        "tampering",
        "not secrets",
        "plain text",
        "redact_content",
        "ACL",
        "advisory",
        "Solaris",
        "network",
        "TornTail",
        "SeqOutOfOrder",
        "MissingGeneration",
        "Retention",
        "UnknownType",
        "version",
    ] {
        assert!(
            page.contains(needle),
            "docs/session-format.md does not mention {needle:?}"
        );
    }
}

// ------------------------------------------------------------------------------------------ 3.2-A13

#[tokio::test]
async fn both_durability_modes_write_and_read_back() {
    for durability in [Durability::Fsync, Durability::Flush] {
        let d = dir();
        let store = FileStore::builder(&d.root)
            .durability(durability)
            .build()
            .unwrap();
        let s = id("durable");
        put(&store, &s, "a").await;
        store.append(&s, NewRecord::Reset).await.unwrap();
        put(&store, &s, "b").await;
        let (state, report) = load(&store_in(&d.root), "durable").await;
        assert!(undamaged(&report), "{durability:?}");
        assert_eq!(seqs(&state), vec![2, 3], "{durability:?}");
    }
}

#[tokio::test]
async fn a_session_opens_and_runs_on_a_file_store_with_a_reset() {
    let d = dir();
    let store: Arc<dyn HistoryStore> = Arc::new(store_in(&d.root));
    store.append(&id("chat"), human("hello")).await.unwrap();
    let session = Session::open(Arc::clone(&store), id("chat"))
        .await
        .unwrap()
        .into_session();
    let before = session.state().await;
    assert_eq!(before.records.len(), 1);
    session.reset().await.unwrap();
    assert!(session.history().await.unwrap().is_empty());
    assert_eq!(session.state().await.generation, 2);
    drop(session);
    let reopened = Session::open(store, id("chat")).await.unwrap();
    assert!(reopened.report.is_clean());
    assert!(reopened.session.history().await.unwrap().is_empty());
}
