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
        "note: stdout is not a terminal; writing NDJSON events (use --json=models for one array)\n"
    );
    assert_eq!(last_json_line(&text(&o.stdout))["event"], "finished");
}

#[test]
fn json_models_is_a_single_array_even_with_no_models() {
    let o = run(&["127.0.0.1", "--no-cache", "--json=models"], &[]);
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
        &["127.0.0.1", "--json=csv"],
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

/// Standard base64, for the forms a credential takes inside an `Authorization` header.
fn base64(input: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for chunk in input.chunks(3) {
        let n = chunk
            .iter()
            .enumerate()
            .fold(0u32, |acc, (i, b)| acc | (u32::from(*b) << (16 - 8 * i)));
        for i in 0..4 {
            if i <= chunk.len() {
                out.push(char::from(ALPHABET[((n >> (18 - 6 * i)) & 63) as usize]));
            } else {
                out.push('=');
            }
        }
    }
    out
}

/// A loopback server that challenges every request without an `Authorization` header (401 with a
/// `WWW-Authenticate: Basic` challenge) and answers 404 to one that has it. Returns its port and a
/// flag that turns true once a credential has been seen.
fn challenging_server() -> (u16, std::sync::Arc<std::sync::atomic::AtomicBool>) {
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::thread;

    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let port = listener.local_addr().expect("addr").port();
    let seen = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&seen);
    thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let flag = Arc::clone(&flag);
            thread::spawn(move || {
                let mut stream = stream;
                let mut head = Vec::new();
                let mut buf = [0u8; 1024];
                while !head.windows(4).any(|w| w == b"\r\n\r\n") && head.len() < 16 * 1024 {
                    match stream.read(&mut buf) {
                        Ok(0) | Err(_) => return,
                        Ok(n) => head.extend_from_slice(&buf[..n]),
                    }
                }
                let lower = String::from_utf8_lossy(&head).to_ascii_lowercase();
                let reply = if lower.contains("\r\nauthorization:") {
                    flag.store(true, Ordering::SeqCst);
                    "HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
                } else {
                    "HTTP/1.1 401 Unauthorized\r\nwww-authenticate: Basic realm=\"x\"\r\n\
                     content-length: 0\r\nconnection: close\r\n\r\n"
                };
                let _ = stream.write_all(reply.as_bytes());
            });
        }
    });
    (port, seen)
}

#[test]
fn the_headless_canary_is_absent_from_stdout_and_stderr() {
    let canary = "canary-0b8e44a7c1d95f23";
    let envs = [
        ("LLM_DISCOVERY_TOKEN", canary),
        ("LLM_DISCOVERY_TOKEN_OLLAMA", canary),
    ];
    // Every shape the credential can take on the wire or in a log line.
    let forms = [
        canary.to_owned(),
        base64(canary.as_bytes()),
        base64(format!(":{canary}").as_bytes()),
        base64(format!("{canary}:").as_bytes()),
        base64(format!("user:{canary}").as_bytes()),
    ];
    for mode in ["events", "models"] {
        let (port, seen) = challenging_server();
        let spec = format!("ollama={port}");
        let json = format!("--json={mode}");
        let o = run(
            &[
                "127.0.0.1",
                "--no-cache",
                "--provider",
                "ollama",
                "--add-port",
                &spec,
                &json,
            ],
            &envs,
        );
        let (out, err) = (text(&o.stdout), text(&o.stderr));
        // The test only means something if the credential really was presented.
        assert!(
            seen.load(std::sync::atomic::Ordering::SeqCst),
            "{mode}: the server never saw a credential\n{out}\n{err}"
        );
        if mode == "events" {
            assert!(
                out.contains("\"credential_presented\""),
                "no credential_presented event:\n{out}"
            );
        }
        for form in &forms {
            assert!(!out.contains(form.as_str()), "{mode}: stdout has {form}");
            assert!(!err.contains(form.as_str()), "{mode}: stderr has {form}");
        }
        assert!(!out.contains("Basic ") && !err.contains("Basic "), "{mode}");
        assert!(
            !out.contains("Bearer ") && !err.contains("Bearer "),
            "{mode}"
        );
    }
}

/// Scans a server that challenges every path (so SGLang on its port is only a port guess) with the
/// given environment, and says whether the server saw a credential and whether the events carry a
/// `credential_presented` warning.
fn scan_port_guess(env: &[(&str, &str)]) -> (bool, bool) {
    let (port, seen) = challenging_server();
    let spec = format!("sglang={port}");
    let o = run(
        &[
            "127.0.0.1",
            "--no-cache",
            "--provider",
            "sglang",
            "--add-port",
            &spec,
            "--json",
        ],
        env,
    );
    let out = text(&o.stdout);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o.stderr));
    let presented = out.contains("\"credential_presented\"");
    (seen.load(std::sync::atomic::Ordering::SeqCst), presented)
}

/// A provider's own token is also the request to try it on a port guess: a server that 401s every
/// path, so only its port suggests SGLang, gets `LLM_DISCOVERY_TOKEN_SGLANG`.
#[test]
fn a_provider_token_is_offered_to_a_port_guessed_server_that_asks() {
    let (seen, presented) = scan_port_guess(&[("LLM_DISCOVERY_TOKEN_SGLANG", "k")]);
    assert!(seen, "the server never saw the SGLang key");
    assert!(presented, "no credential_presented warning");
}

#[test]
fn another_providers_token_is_not_offered_to_a_port_guess() {
    let (seen, presented) = scan_port_guess(&[("LLM_DISCOVERY_TOKEN_VLLM", "k")]);
    assert!(!seen, "the vLLM key reached an SGLang guess");
    assert!(!presented);
}

#[test]
fn without_a_token_a_port_guess_gets_nothing() {
    let (seen, presented) = scan_port_guess(&[]);
    assert!(!seen);
    assert!(!presented);
}

#[test]
fn list_providers_with_a_closed_stdout_ends_quietly() {
    let mut child = command(&["--list-providers"], &[])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn");
    // The reader goes away before the program writes: every write fails with a broken pipe.
    drop(child.stdout.take());
    let o = child.wait_with_output().expect("wait");
    assert_eq!(o.status.code(), Some(0));
    assert_eq!(text(&o.stderr), "", "no panic message");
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

/// A stable version, so the snapshot does not change on a release. Line endings are normalised so a
/// Windows checkout of the snapshot cannot differ.
fn without_version(s: &str) -> String {
    s.replace(env!("CARGO_PKG_VERSION"), "<version>")
        .replace("\r\n", "\n")
}

#[test]
fn help_and_version_are_stable() {
    let help = text(&run(&["--help"], &[]).stdout);
    insta::assert_snapshot!("help", without_version(&help));
    // The example's jq path must exist in a model: the id is nested under `card`. A model's JSON
    // shape is checked by the unit tests of the models output (`m["card"]["id"]`).
    assert!(help.contains("jq '.[].card.id'"), "{help}");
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

/// The allow flags (0009 A2): checked before anything starts, warned about when there is no chat.
#[cfg(feature = "chat")]
mod rows {
    use super::*;

    /// A folder where a wide grant is possible (not under `/tmp`), made for one row.
    fn eligible_dir() -> tempfile::TempDir {
        tempfile::tempdir_in(env!("CARGO_TARGET_TMPDIR")).expect("a temp folder")
    }

    /// HL01: a folder that cannot be allowed, a missing one and a file each exit 2 with the text of the
    /// check on stderr and nothing on stdout; `--no-tools` with an allow flag is clap's conflict error.
    #[cfg(feature = "chat")]
    #[test]
    fn hl01_a_bad_allow_flag_exits_2_with_its_text_and_an_empty_stdout() {
        let file = env!("CARGO_BIN_EXE_llm-discovery-tui");
        // a system folder and a missing one that exist or not on this platform: `/etc` is no folder on Windows
        let (system, missing) = if cfg!(windows) {
            (r"C:\Windows", r"C:\definitely\not\here")
        } else {
            ("/etc", "/definitely/not/here")
        };
        let system_text = format!("--allow-dir: {system} cannot be allowed as a whole");
        let missing_text = format!("--allow-dir: {missing} does not exist.");
        let cases: [(&str, &str); 3] = [
            (system, &system_text),
            (missing, &missing_text),
            (file, "is a file; give its folder."),
        ];
        for (arg, expected) in cases {
            for headless in [true, false] {
                let mut args = vec!["--no-cache", "--allow-dir", arg];
                if headless {
                    args.push("--json");
                }
                let o = run(&args, &[]);
                assert_eq!(o.status.code(), Some(2), "{arg}: {}", text(&o.stderr));
                assert_eq!(text(&o.stdout), "", "{arg}");
                assert!(
                    text(&o.stderr).contains(expected),
                    "{arg}: {}",
                    text(&o.stderr)
                );
            }
        }
        let dir = eligible_dir();
        let path = dir.path().to_str().expect("utf8 path");
        let o = run(&["--allow-dir", path, "--no-tools"], &[]);
        assert_eq!(o.status.code(), Some(2));
        assert_eq!(text(&o.stdout), "");
        assert!(
            text(&o.stderr).contains("cannot be used with"),
            "{}",
            text(&o.stderr)
        );
    }

    /// HL02: a headless run with an allow flag says once that the flag is only for the chat and goes on with
    /// exit 0; the same folder given twice also prints the merge note.
    #[cfg(feature = "chat")]
    #[test]
    fn hl02_headless_runs_warn_once_and_merge_notes_are_printed() {
        let dir = eligible_dir();
        let path = std::fs::canonicalize(dir.path()).expect("canonical");
        // the note shows the folder as `D:\x`, not as the verbatim `\\?\D:\x` that `canonicalize` gives on Windows
        let path = path.to_str().expect("utf8 path");
        let path = path.strip_prefix(r"\\?\").unwrap_or(path);
        let o = run(
            &["127.0.0.1", "--no-cache", "--json", "--allow-dir", path],
            &[],
        );
        assert_eq!(o.status.code(), Some(0), "{}", text(&o.stderr));
        assert_eq!(
            text(&o.stderr),
            "--allow-dir and --allow-dir-read-only do nothing without the chat (this run is headless or this build has no chat)\n",
            "exactly one line"
        );
        assert_eq!(last_json_line(&text(&o.stdout))["event"], "finished");

        let o = run(
            &[
                "127.0.0.1",
                "--no-cache",
                "--json",
                "--allow-dir",
                path,
                "--allow-dir-read-only",
                path,
            ],
            &[],
        );
        assert_eq!(o.status.code(), Some(0), "{}", text(&o.stderr));
        let err = text(&o.stderr);
        assert_eq!(
            err.matches("do nothing without the chat").count(),
            1,
            "{err}"
        );
        assert!(
            err.contains(&format!(
                "{path} was given as read-only and as read+write; using read+write"
            )),
            "{err}"
        );
        assert_eq!(err.lines().count(), 2, "{err}");
    }
}
