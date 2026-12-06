use std::cell::Cell;
use std::future::{pending, ready};

use serde_json::{Value, json};
use tokio::sync::mpsc;

use super::*;

#[test]
fn the_default_scope_is_announced_only_without_targets() {
    let note = default_scope_note(false).expect("a note without targets");
    assert!(note.contains("no targets given") && note.contains("every network"));
    assert!(!note.contains('\n'));
    assert_eq!(default_scope_note(true), None);
}

fn event(value: Value) -> ScanEvent {
    serde_json::from_value(value).expect("event")
}

fn started() -> ScanEvent {
    event(
        json!({"event": "started", "scan_id": "s1", "targets": ["10.0.0.0/24"], "hosts": 1,
        "ports": [1], "capabilities": ["identify"], "permits": {"connect": 1, "http": 1}}),
    )
}

fn model(id: &str) -> ScanEvent {
    let ep = json!({
        "base_url": "http://10.0.0.5:11434", "host": {"ip": "10.0.0.5"}, "port": 11434,
        "provider": "ollama", "provider_name": "Ollama",
        "identification": {"confidence": "confirmed"}, "auth": "not_required",
        "tls": {"kind": "none"}, "source": "target"});
    event(
        json!({"event": "model_found", "model": {"schema_version": 1, "endpoint": ep,
        "card": {"id": id, "load_state": "unknown", "enriched": false}}}),
    )
}

fn progress() -> ScanEvent {
    event(json!({"event": "progress", "stage": "port_sweep", "done": 1, "total": 2}))
}

fn warning() -> ScanEvent {
    event(json!({"event": "warning", "kind": "icmp_unavailable", "reason": "no\nraw\u{1b}[31m"}))
}

fn finished(extra: Value) -> ScanEvent {
    let mut summary = json!({"event": "finished", "scan_id": "s1", "duration_ms": 1, "hosts": 1,
        "ports_probed": 1, "ports_open": 0, "endpoints": 0, "endpoints_auth_required": 0,
        "endpoints_tls_failed": 0, "models": 0, "warnings": 0, "cancelled": false,
        "deadline_exceeded": false, "permits": {"connect": 1, "http": 1}});
    if let (Some(base), Some(more)) = (summary.as_object_mut(), extra.as_object()) {
        base.extend(more.clone());
    }
    event(summary)
}

fn source(events: Vec<ScanEvent>) -> mpsc::Receiver<ScanEvent> {
    let (tx, rx) = mpsc::channel(events.len().max(1));
    for e in events {
        tx.try_send(e).expect("send");
    }
    rx
}

struct Run {
    code: i32,
    out: String,
    err: String,
}

async fn run(events: Vec<ScanEvent>, mode: JsonMode, progress: bool) -> Run {
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let code = drive(
        source(events),
        || {},
        pending(),
        mode,
        progress,
        &mut out,
        &mut err,
    )
    .await;
    Run {
        code,
        out: String::from_utf8(out).expect("utf8"),
        err: String::from_utf8(err).expect("utf8"),
    }
}

#[test]
fn the_usage_codes_exit_2_and_everything_else_exits_1() {
    for code in [
        "options",
        "target",
        "no_hosts",
        "out_of_scope",
        "too_many_hosts",
        "identify_required",
    ] {
        assert_eq!(exit_for_failure(code), EXIT_USAGE, "{code}");
    }
    for code in ["http_client", "no_runtime", "cancelled", "something_new"] {
        assert_eq!(exit_for_failure(code), EXIT_RUNTIME, "{code}");
    }
}

#[tokio::test]
async fn events_mode_writes_one_json_object_per_line_without_progress() {
    let r = run(
        vec![started(), progress(), model("llama3"), finished(json!({}))],
        JsonMode::Events,
        false,
    )
    .await;
    assert_eq!(r.code, EXIT_OK);
    let lines: Vec<Value> = r
        .out
        .lines()
        .map(|l| serde_json::from_str(l).expect("json line"))
        .collect();
    let kinds: Vec<&str> = lines.iter().filter_map(|l| l["event"].as_str()).collect();
    assert_eq!(kinds, ["started", "model_found", "finished"]);
    assert_eq!(r.err, "");
}

#[tokio::test]
async fn the_progress_flag_keeps_progress_events() {
    let r = run(
        vec![started(), progress(), finished(json!({}))],
        JsonMode::Events,
        true,
    )
    .await;
    assert!(r.out.lines().any(|l| l.contains("\"event\":\"progress\"")));
}

#[tokio::test]
async fn models_mode_writes_one_array_when_the_scan_ends() {
    let r = run(
        vec![
            started(),
            model("b"),
            model("a"),
            model("a"),
            finished(json!({})),
        ],
        JsonMode::Models,
        false,
    )
    .await;
    assert_eq!(r.code, EXIT_OK);
    assert_eq!(r.out.lines().count(), 1, "{}", r.out);
    let array: Value = serde_json::from_str(&r.out).expect("array");
    let ids: Vec<&str> = array
        .as_array()
        .expect("array")
        .iter()
        .filter_map(|m| m["card"]["id"].as_str())
        .collect();
    assert_eq!(ids, ["a", "b"]);
}

#[tokio::test]
async fn zero_models_is_an_empty_array_and_exit_0() {
    let r = run(
        vec![started(), finished(json!({}))],
        JsonMode::Models,
        false,
    )
    .await;
    assert_eq!((r.code, r.out.as_str()), (EXIT_OK, "[]\n"));
}

#[tokio::test]
async fn a_failure_before_started_ends_with_finished_error_and_exits_2() {
    let failure = json!({"error": {"code": "out_of_scope", "message": "all targets are outside"}});
    let r = run(vec![finished(failure)], JsonMode::Events, false).await;
    assert_eq!(r.code, EXIT_USAGE);
    let last: Value = serde_json::from_str(r.out.lines().last().expect("a line")).expect("json");
    assert_eq!(last["event"], "finished");
    assert_eq!(last["error"]["code"], "out_of_scope");
    assert!(
        r.err
            .starts_with("error[out_of_scope]: all targets are outside · pass --allow-public"),
        "{}",
        r.err
    );
    assert!(
        r.err.ends_with("troubleshooting.md#out_of_scope\n"),
        "{}",
        r.err
    );
    assert_eq!(r.err.lines().count(), 1);
}

#[tokio::test]
async fn a_runtime_failure_exits_1() {
    let failure = json!({"error": {"code": "http_client", "message": "no TLS"}});
    let r = run(vec![finished(failure)], JsonMode::Models, false).await;
    assert_eq!(r.code, EXIT_RUNTIME);
    assert!(r.err.starts_with("error[http_client]: "), "{}", r.err);
}

#[tokio::test]
async fn a_cancelled_or_late_scan_exits_1() {
    let r = run(
        vec![started(), finished(json!({"cancelled": true}))],
        JsonMode::Events,
        false,
    )
    .await;
    assert_eq!(r.code, EXIT_RUNTIME);
    let r = run(
        vec![started(), finished(json!({"deadline_exceeded": true}))],
        JsonMode::Events,
        false,
    )
    .await;
    assert_eq!(r.code, EXIT_RUNTIME);
    assert!(r.err.starts_with("error[deadline_exceeded]: "), "{}", r.err);
}

#[tokio::test]
async fn warnings_are_one_sanitized_line_on_stderr() {
    let r = run(
        vec![started(), warning(), finished(json!({}))],
        JsonMode::Events,
        false,
    )
    .await;
    assert_eq!(r.err.lines().count(), 1, "{}", r.err);
    assert!(
        r.err.starts_with("warning[icmp_unavailable]: "),
        "{}",
        r.err
    );
    assert!(!r.err.contains('\u{1b}'), "{:?}", r.err);
    // Readable text, not the JSON of the warning.
    assert!(r.err.contains("ICMP is unavailable"), "{}", r.err);
    assert!(!r.err.contains('{'), "{}", r.err);
    // The event itself stays on stdout as JSON.
    assert!(r.out.contains("\"event\":\"warning\""));
}

#[test]
fn diagnostic_lines_cannot_forge_a_second_line() {
    let line = error_line("code\n", "bad\r\nerror[x]: forged\u{2028}more\u{1b}[2J");
    assert_eq!(line.lines().count(), 1, "{line:?}");
    assert!(!line.chars().any(char::is_control), "{line:?}");
}

#[tokio::test]
async fn sigint_cancels_flushes_the_rest_and_exits_1() {
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let cancelled = Cell::new(0);
    // The scan reacts to the cancel by finishing as cancelled with one model already found.
    let code = drive(
        source(vec![
            started(),
            model("a"),
            finished(json!({"cancelled": true})),
        ]),
        || cancelled.set(cancelled.get() + 1),
        ready(()),
        JsonMode::Models,
        false,
        &mut out,
        &mut err,
    )
    .await;
    assert_eq!(code, EXIT_RUNTIME);
    assert_eq!(cancelled.get(), 1);
    let err = String::from_utf8(err).expect("utf8");
    assert!(err.contains(CANCELLED_LINE), "{err}");
    let array: Value = serde_json::from_slice(&out).expect("the partial array");
    assert_eq!(array.as_array().map(Vec::len), Some(1));
}

#[tokio::test]
async fn sigint_in_events_mode_still_emits_finished() {
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let code = drive(
        source(vec![started(), finished(json!({"cancelled": true}))]),
        || {},
        ready(()),
        JsonMode::Events,
        false,
        &mut out,
        &mut err,
    )
    .await;
    assert_eq!(code, EXIT_RUNTIME);
    let out = String::from_utf8(out).expect("utf8");
    assert!(out.lines().last().is_some_and(|l| l.contains("finished")));
}

/// A writer that fails like a closed pipe.
struct Closed(io::ErrorKind);

impl Write for Closed {
    fn write(&mut self, _: &[u8]) -> io::Result<usize> {
        Err(self.0.into())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[tokio::test]
async fn a_closed_pipe_cancels_the_scan_quietly_and_exits_1() {
    let mut err = Vec::new();
    let cancelled = Cell::new(false);
    let code = drive(
        source(vec![started(), finished(json!({}))]),
        || cancelled.set(true),
        pending(),
        JsonMode::Events,
        false,
        &mut Closed(ErrorKind::BrokenPipe),
        &mut err,
    )
    .await;
    assert_eq!(code, EXIT_RUNTIME);
    assert!(cancelled.get());
    assert!(err.is_empty());
}

#[tokio::test]
async fn another_write_error_is_reported() {
    let mut err = Vec::new();
    let code = drive(
        source(vec![started(), finished(json!({}))]),
        || {},
        pending(),
        JsonMode::Models,
        false,
        &mut Closed(ErrorKind::PermissionDenied),
        &mut err,
    )
    .await;
    assert_eq!(code, EXIT_RUNTIME);
    let err = String::from_utf8(err).expect("utf8");
    assert!(
        err.starts_with("error[io]: cannot write the output"),
        "{err}"
    );
}
