//! Headless mode, end to end: the real binary with its stdout and stderr on pipes (so it is never
//! on a terminal), against loopback only (plan 4.5, TRD 3.7.1).

#![allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]

use std::collections::BTreeSet;
use std::process::{Command, Output, Stdio};

use serde_json::Value;

fn command(args: &[&str], env: &[(&str, &str)]) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_llm-discovery-tui"));
    cmd.args(args)
        // An isolated home, so no cache of the machine running the test is read.
        .env("HOME", std::env::temp_dir())
        .env("LOCALAPPDATA", std::env::temp_dir())
        .env("XDG_CACHE_HOME", std::env::temp_dir())
        .stdin(Stdio::null());
    // Not `env_clear`: Windows needs `SystemRoot` for sockets. Only a credential of the machine
    // running the test must not leak in.
    for (name, _) in std::env::vars() {
        if name.to_ascii_uppercase().starts_with("LLM_DISCOVERY") {
            cmd.env_remove(name);
        }
    }
    for (k, v) in env {
        cmd.env(k, v);
    }
    cmd
}

fn run(args: &[&str], env: &[(&str, &str)]) -> Output {
    command(args, env).output().expect("run the binary")
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8(bytes.to_vec()).expect("utf8")
}

fn last_json_line(out: &str) -> Value {
    let line = out.lines().last().expect("at least one line");
    serde_json::from_str(line).expect("the last line is JSON")
}

#[test]
fn a_scan_of_loopback_completes_with_exit_0_and_ndjson() {
    let o = run(&["127.0.0.1", "--no-cache", "--json"], &[]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o.stderr));
    let out = text(&o.stdout);
    let events: Vec<Value> = out
        .lines()
        .map(|l| serde_json::from_str(l).expect("every line is JSON"))
        .collect();
    assert_eq!(
        events.first().map(|e| e["event"].clone()),
        Some("started".into())
    );
    assert_eq!(
        events.last().map(|e| e["event"].clone()),
        Some("finished".into())
    );
    assert!(events.iter().all(|e| e["event"] != "progress"));
    assert_eq!(text(&o.stderr), "", "--json given: no note");
}

#[test]
fn without_json_the_non_terminal_note_is_printed_to_stderr() {
    let o = run(&["127.0.0.1", "--no-cache"], &[]);
    assert_eq!(o.status.code(), Some(0));
    assert_eq!(
        text(&o.stderr),
        "note: stdout is not a terminal; writing NDJSON events (use --json models for one array)\n"
    );
    assert_eq!(last_json_line(&text(&o.stdout))["event"], "finished");
}

#[test]
fn json_models_is_a_single_array_even_with_no_models() {
    let o = run(&["127.0.0.1", "--no-cache", "--json", "models"], &[]);
    assert_eq!(o.status.code(), Some(0));
    assert_eq!(text(&o.stdout), "[]\n");
}

#[test]
fn an_out_of_scope_target_exits_2_with_finished_error_as_the_last_line() {
    let o = run(&["8.8.8.8", "--no-cache", "--json"], &[]);
    assert_eq!(o.status.code(), Some(2));
    let last = last_json_line(&text(&o.stdout));
    assert_eq!(last["event"], "finished");
    assert_eq!(last["error"]["code"], "out_of_scope");
    assert!(
        text(&o.stderr).starts_with("error[out_of_scope]: "),
        "{}",
        text(&o.stderr)
    );
}

#[test]
fn usage_errors_exit_2() {
    for args in [
        &["--bogus-flag"][..],
        &["--provider", "ollma", "--json"],
        &["not a target!", "--json"],
        &["127.0.0.1", "--add-port", "ollama", "--json"],
        &["127.0.0.1", "--json", "csv"],
    ] {
        let o = run(args, &[]);
        assert_eq!(o.status.code(), Some(2), "{args:?}: {}", text(&o.stderr));
        assert_eq!(text(&o.stdout), "", "{args:?}");
    }
}

#[test]
fn credentials_without_targets_are_a_usage_error_and_never_printed() {
    let canary = "canary-5f3a9c71d2e84b06";
    for var in ["LLM_DISCOVERY_TOKEN", "LLM_DISCOVERY_TOKEN_OLLAMA"] {
        let o = run(&["--json"], &[(var, canary)]);
        assert_eq!(o.status.code(), Some(2), "{var}");
        let (out, err) = (text(&o.stdout), text(&o.stderr));
        assert!(err.starts_with("error[usage]: "), "{err}");
        assert!(!out.contains(canary) && !err.contains(canary), "{var}");
        assert_eq!(out, "", "nothing is scanned");
    }
}

#[test]
fn the_headless_canary_is_absent_from_stdout_and_stderr() {
    let canary = "canary-0b8e44a7c1d95f23";
    let envs = [
        ("LLM_DISCOVERY_TOKEN", canary),
        ("LLM_DISCOVERY_TOKEN_OLLAMA", canary),
    ];
    for mode in ["events", "models"] {
        let o = run(&["127.0.0.1", "--no-cache", "--json", mode], &envs);
        assert_eq!(o.status.code(), Some(0), "{mode}");
        let (out, err) = (text(&o.stdout), text(&o.stderr));
        assert!(!out.contains(canary) && !err.contains(canary), "{mode}");
        // Nor the Basic form of it.
        assert!(!out.contains("Basic ") && !err.contains("Basic "), "{mode}");
    }
}

#[test]
fn list_providers_matches_the_library_port_plan_and_the_generated_table() {
    let o = run(&["--list-providers"], &[]);
    assert_eq!(o.status.code(), Some(0));
    let out = text(&o.stdout);
    let providers = llm_discovery::Providers::builtin();

    let mut ports = BTreeSet::new();
    let mut ids = Vec::new();
    for line in out.lines() {
        let mut cols = line.split_whitespace();
        ids.push(cols.next().expect("id").to_owned());
        // A provider with no default ports has only its id and name on the line.
        let last = cols.last().unwrap_or("");
        if last.chars().all(|c| c.is_ascii_digit() || c == ',') && !last.is_empty() {
            for port in last.split(',') {
                ports.insert(port.parse::<u16>().expect("a port"));
            }
        }
    }
    let plan: BTreeSet<u16> = providers.port_plan().ports().iter().copied().collect();
    assert_eq!(ports, plan);
    let want: Vec<String> = providers.enabled().map(|d| d.id().to_string()).collect();
    assert_eq!(ids, want);

    // Every id has a row in the table the docs generator writes.
    let table = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../llm-discovery/docs/providers.md"),
    )
    .expect("providers.md");
    for id in &ids {
        assert!(
            table.contains(&format!("| `{id}` |")),
            "{id} is not in providers.md"
        );
    }
}

/// A stable version, so the snapshot does not change on a release, and the program name without
/// the `.exe` that Windows adds to the usage line.
fn without_version(s: &str) -> String {
    s.replace(env!("CARGO_PKG_VERSION"), "<version>")
        .replace("llm-discovery-tui.exe", "llm-discovery-tui")
}

#[test]
fn help_and_version_are_stable() {
    let help = text(&run(&["--help"], &[]).stdout);
    insta::assert_snapshot!("help", without_version(&help));
    let version = run(&["--version"], &[]);
    assert_eq!(version.status.code(), Some(0));
    insta::assert_snapshot!("version", without_version(&text(&version.stdout)));
}

#[cfg(unix)]
#[test]
fn sigint_flushes_the_rest_prints_scan_cancelled_and_exits_1() {
    use std::io::{BufRead, BufReader, Read};
    use std::net::TcpListener;
    use std::thread;
    use std::time::{Duration, Instant};

    // A server that accepts and never answers, so the scan is still running when SIGINT arrives.
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let port = listener.local_addr().expect("addr").port().to_string();
    thread::spawn(move || {
        let mut held = Vec::new();
        for stream in listener.incoming().flatten() {
            held.push(stream);
        }
    });
    let spec = format!("ollama={port}");
    let mut child = command(
        &[
            "127.0.0.1",
            "--no-cache",
            "--json",
            "--provider",
            "ollama",
            "--add-port",
            &spec,
        ],
        &[],
    )
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .spawn()
    .expect("spawn");
    let mut stdout = BufReader::new(child.stdout.take().expect("stdout"));
    let mut seen = String::new();
    // Bounded: the line count and the clock.
    let start = Instant::now();
    for _ in 0..200 {
        let mut line = String::new();
        if stdout.read_line(&mut line).expect("read") == 0 {
            break;
        }
        seen.push_str(&line);
        if line.contains("\"port_open\"") || start.elapsed() > Duration::from_secs(20) {
            break;
        }
    }
    assert!(
        seen.contains("\"port_open\""),
        "never saw the open port:\n{seen}"
    );
    let kill = Command::new("kill")
        .args(["-INT", &child.id().to_string()])
        .status()
        .expect("kill");
    assert!(kill.success());
    let mut rest = String::new();
    stdout.read_to_string(&mut rest).expect("the rest");
    let mut err = String::new();
    child
        .stderr
        .take()
        .expect("stderr")
        .read_to_string(&mut err)
        .expect("stderr");
    let status = child.wait().expect("wait");
    assert_eq!(status.code(), Some(1), "{err}");
    assert!(err.contains("scan cancelled"), "{err}");
    let finished = last_json_line(&rest);
    assert_eq!(finished["event"], "finished");
    assert_eq!(finished["cancelled"], true);
}
