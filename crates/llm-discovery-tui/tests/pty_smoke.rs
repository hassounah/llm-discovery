//! Smoke test of the real binary in a pseudo-terminal (plan 4.6). Unix only: the Windows
//! checklist in CONTRIBUTING.md is run by hand.
#![cfg(unix)]
// A test that cannot set up its terminal should fail loudly.
#![allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]

use std::io::{Read, Write};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use portable_pty::{CommandBuilder, MasterPty, PtySize, native_pty_system};

const TIMEOUT: Duration = Duration::from_secs(20);
const ENTER_ALT_SCREEN: &[u8] = b"\x1b[?1049h";
const LEAVE_ALT_SCREEN: &[u8] = b"\x1b[?1049l";
const SHOW_CURSOR: &[u8] = b"\x1b[?25h";
const DISABLE_PASTE: &[u8] = b"\x1b[?2004l";
const DISABLE_FOCUS: &[u8] = b"\x1b[?1004l";
/// Long enough for the program to read a lone Esc as Esc and not as the start of Alt-<key>.
const ESC_GAP: Duration = Duration::from_millis(300);

/// Everything the program wrote: the raw bytes, and the screen they draw.
struct Capture {
    raw: Vec<u8>,
    screen: vt100::Parser,
}

struct Session {
    master: Box<dyn MasterPty + Send>,
    writer: Box<dyn Write + Send>,
    child: Box<dyn portable_pty::Child + Send + Sync>,
    capture: Arc<Mutex<Capture>>,
}

impl Session {
    fn spawn(env: &[(&str, &str)]) -> Self {
        Self::spawn_with_args(&[], env)
    }

    fn spawn_with_args(args: &[&str], env: &[(&str, &str)]) -> Self {
        Self::spawn_at(None, &std::env::temp_dir(), args, env)
    }

    /// Like `spawn_with_args`, with the program's working folder and `HOME` chosen by the test.
    #[cfg(feature = "chat")]
    fn spawn_in(cwd: &Path, home: &Path, args: &[&str], env: &[(&str, &str)]) -> Self {
        Self::spawn_at(Some(cwd), home, args, env)
    }

    fn spawn_at(cwd: Option<&Path>, home: &Path, args: &[&str], env: &[(&str, &str)]) -> Self {
        let pair = native_pty_system()
            .openpty(PtySize {
                rows: 30,
                cols: 100,
                pixel_width: 0,
                pixel_height: 0,
            })
            .expect("open a pty");
        let mut cmd = CommandBuilder::new(env!("CARGO_BIN_EXE_llm-discovery-tui"));
        cmd.args(args);
        cmd.env_clear();
        cmd.env("TERM", "xterm-256color");
        cmd.env("NO_COLOR", "1");
        // An isolated home, so no cache or config of the machine running the test is read.
        cmd.env("HOME", home);
        if let Some(cwd) = cwd {
            cmd.cwd(cwd);
        }
        for (k, v) in env {
            cmd.env(k, v);
        }
        let child = pair.slave.spawn_command(cmd).expect("spawn the binary");
        // Drop our copy of the slave so the reader sees EOF when the child exits.
        drop(pair.slave);
        let mut reader = pair.master.try_clone_reader().expect("clone the reader");
        let writer = pair.master.take_writer().expect("take the writer");
        let capture = Arc::new(Mutex::new(Capture {
            raw: Vec::new(),
            screen: vt100::Parser::new(30, 100, 0),
        }));
        let sink = Arc::clone(&capture);
        thread::spawn(move || {
            let mut chunk = [0u8; 4096];
            // An error (EIO on Linux once the child is gone) ends the capture like EOF.
            while let Ok(n) = reader.read(&mut chunk) {
                if n == 0 {
                    break;
                }
                if let Ok(mut c) = sink.lock() {
                    c.raw.extend_from_slice(&chunk[..n]);
                    c.screen.process(&chunk[..n]);
                }
            }
        });
        Self {
            master: pair.master,
            writer,
            child,
            capture,
        }
    }

    fn raw(&self) -> Vec<u8> {
        self.capture
            .lock()
            .map(|c| c.raw.clone())
            .unwrap_or_default()
    }

    fn screen(&self) -> String {
        self.capture
            .lock()
            .map(|c| c.screen.screen().contents())
            .unwrap_or_default()
    }

    fn send(&mut self, bytes: &[u8]) {
        self.writer.write_all(bytes).expect("write to the pty");
        self.writer.flush().expect("flush the pty");
    }

    /// Waits until `needle` is on the screen.
    fn expect(&self, needle: &str) {
        let start = Instant::now();
        while start.elapsed() < TIMEOUT {
            if self.screen().contains(needle) {
                return;
            }
            thread::sleep(Duration::from_millis(20));
        }
        panic!(
            "timed out waiting for {needle:?}; the screen is:\n{}",
            self.screen()
        );
    }

    /// Waits until `needle` is no longer on the screen.
    fn expect_gone(&self, needle: &str) {
        let start = Instant::now();
        while start.elapsed() < TIMEOUT {
            if !self.screen().contains(needle) {
                return;
            }
            thread::sleep(Duration::from_millis(20));
        }
        panic!(
            "timed out waiting for {needle:?} to go; the screen is:\n{}",
            self.screen()
        );
    }

    fn is_running(&mut self) -> bool {
        self.child.try_wait().expect("poll the child").is_none()
    }

    /// Waits for the process to exit and returns its exit code, then lets the reader drain.
    fn wait_exit(&mut self) -> u32 {
        let start = Instant::now();
        while start.elapsed() < TIMEOUT {
            if let Some(status) = self.child.try_wait().expect("poll the child") {
                thread::sleep(Duration::from_millis(200));
                return status.exit_code();
            }
            thread::sleep(Duration::from_millis(20));
        }
        let _ = self.child.kill();
        panic!(
            "the program did not exit; the screen is:\n{}",
            self.screen()
        );
    }

    fn resize(&self, rows: u16, cols: u16) {
        self.master
            .resize(PtySize {
                rows,
                cols,
                pixel_width: 0,
                pixel_height: 0,
            })
            .expect("resize the pty");
        if let Ok(mut c) = self.capture.lock() {
            c.screen.screen_mut().set_size(rows, cols);
        }
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        // A failed test must not leave the program running.
        let _ = self.child.kill();
    }
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn rfind(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).rposition(|w| w == needle)
}

/// The terminal was entered, then left again, with the cursor shown after entering.
fn assert_terminal_restored(output: &[u8]) {
    let text = String::from_utf8_lossy(output);
    let enter =
        find(output, ENTER_ALT_SCREEN).unwrap_or_else(|| panic!("no alt-screen enter:\n{text}"));
    let leave =
        rfind(output, LEAVE_ALT_SCREEN).unwrap_or_else(|| panic!("no alt-screen leave:\n{text}"));
    assert!(
        enter < leave,
        "left the alternate screen before entering it:\n{text}"
    );
    let show = rfind(output, SHOW_CURSOR).unwrap_or_else(|| panic!("no show-cursor:\n{text}"));
    assert!(
        show > enter,
        "cursor was never shown after entering:\n{text}"
    );
    // Paste and focus reporting are turned off again (PU-H5), or the shell gets stray escapes.
    for (name, off) in [("paste", DISABLE_PASTE), ("focus", DISABLE_FOCUS)] {
        let at = rfind(output, off).unwrap_or_else(|| panic!("{name} mode not reset:\n{text}"));
        assert!(
            at > enter,
            "{name} mode was reset before the terminal was entered:\n{text}"
        );
    }
}

#[test]
fn help_modal_opens_and_closes_and_q_quits_cleanly() {
    let mut s = Session::spawn(&[]);
    s.expect("Providers");
    s.expect("Press s to scan");
    s.send(b"?");
    s.expect("Esc to close");
    s.send(b"\x1b");
    // The modal closes on Esc and the program keeps running.
    s.expect_gone("Esc to close");
    assert!(s.is_running(), "Esc quit the program");
    thread::sleep(ESC_GAP);
    s.send(b"q");
    assert_eq!(s.wait_exit(), 0);
    assert_terminal_restored(&s.raw());
}

#[test]
fn ctrl_c_quits_from_edit_mode() {
    let mut s = Session::spawn(&[]);
    s.expect("Providers");
    s.send(b"e");
    s.expect("Targets (Enter to commit");
    // In edit mode `q` is literal text; only Ctrl-C leaves.
    s.send(b"q");
    s.expect("Targets (Enter to commit, Esc to cancel): q");
    assert!(s.is_running(), "q quit while editing");
    s.send(b"\x03");
    assert_eq!(s.wait_exit(), 0);
    assert_terminal_restored(&s.raw());
}

#[test]
fn resizing_switches_to_the_too_small_notice_and_back() {
    let mut s = Session::spawn(&[]);
    s.expect("Providers");
    s.resize(20, 60);
    s.expect("terminal too small");
    s.resize(30, 100);
    s.expect("Providers");
    s.expect_gone("terminal too small");
    s.send(b"q");
    assert_eq!(s.wait_exit(), 0);
    assert_terminal_restored(&s.raw());
}

#[test]
fn the_keys_for_moving_focus_and_presets_do_not_crash() {
    let mut s = Session::spawn(&[]);
    s.expect("Providers");
    for keys in [
        &b"\t"[..],
        b"\t",
        b"\x1b[Z",
        b"j",
        b"k",
        b" ",
        b"3",
        b"1",
        b"w",
    ] {
        s.send(keys);
        thread::sleep(Duration::from_millis(50));
    }
    s.expect("No warnings.");
    s.send(b"\x1b");
    s.expect_gone("No warnings.");
    thread::sleep(ESC_GAP);
    s.send(b"q");
    assert_eq!(s.wait_exit(), 0);
    assert_terminal_restored(&s.raw());
}

// The panic switch is compiled only into debug builds.
#[cfg(debug_assertions)]
#[test]
fn a_panic_restores_the_terminal_before_the_message_is_printed() {
    let mut s = Session::spawn(&[("LLM_DISCOVERY_TUI_TEST_PANIC", "1")]);
    let code = s.wait_exit();
    assert_ne!(code, 0, "a panic must not exit 0");
    let out = s.raw();
    let text = String::from_utf8_lossy(&out);
    assert_terminal_restored(&out);
    let message =
        find(&out, b"test panic requested").unwrap_or_else(|| panic!("no panic message:\n{text}"));
    let leave =
        rfind(&out[..message], LEAVE_ALT_SCREEN).unwrap_or_else(|| panic!("no leave:\n{text}"));
    let show =
        rfind(&out[..message], SHOW_CURSOR).unwrap_or_else(|| panic!("no show-cursor:\n{text}"));
    assert!(
        leave < message && show < message,
        "the message was printed on the alternate screen:\n{text}"
    );
}

/// A scan of loopback (an explicit target, so it starts by itself) runs to the end and the program
/// still quits cleanly. `--no-cache` keeps the test off the machine's cache.
#[test]
fn a_scan_runs_to_completion_and_quits_cleanly() {
    let mut s = Session::spawn_with_args(&["127.0.0.1", "--no-cache"], &[]);
    s.expect("Providers");
    s.expect("done");
    s.send(b"q");
    assert_eq!(s.wait_exit(), 0);
    assert_terminal_restored(&s.raw());
}

/// What the chat stub answers a chat request with: the first request streams "pong" and ends; every
/// later one streams a first word and then holds the connection open, so Esc has something to stop.
#[cfg(feature = "chat")]
fn chat_stub() -> u16 {
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const OK: &str = "HTTP/1.1 200 OK\r\nconnection: close\r\n";
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let port = listener.local_addr().expect("addr").port();
    let chats = Arc::new(AtomicUsize::new(0));
    thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let chats = Arc::clone(&chats);
            thread::spawn(move || {
                let mut stream = stream;
                let Some((path, body_len)) = read_head(&mut stream) else {
                    return;
                };
                let mut body = vec![0u8; body_len];
                let _ = stream.read_exact(&mut body);
                let json = |text: &str| {
                    format!(
                        "{OK}content-type: application/json\r\ncontent-length: {}\r\n\r\n{text}",
                        text.len()
                    )
                };
                if path == "/v1/models" {
                    let models = r#"{"object":"list","data":[{"id":"stub-model","object":"model","owned_by":"vllm","max_model_len":4096}]}"#;
                    let _ = stream.write_all(json(models).as_bytes());
                } else if path == "/v1/chat/completions" {
                    let sse = format!("{OK}content-type: text/event-stream\r\n\r\n");
                    let delta = |text: &str, finish: &str| {
                        format!(
                            "data: {{\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{text}\"}},\"finish_reason\":{finish}}}]}}\n\n"
                        )
                    };
                    let _ = stream.write_all(sse.as_bytes());
                    if chats.fetch_add(1, Ordering::SeqCst) == 0 {
                        let _ = stream.write_all(delta("pong", "null").as_bytes());
                        let _ = stream.write_all(delta("", "\"stop\"").as_bytes());
                        let _ = stream.write_all(b"data: [DONE]\n\n");
                    } else {
                        let _ = stream.write_all(delta("held", "null").as_bytes());
                        let _ = stream.flush();
                        // Bounded: the test never waits on this, and the thread ends on its own.
                        thread::sleep(Duration::from_secs(60));
                    }
                } else {
                    let _ = stream.write_all(
                        b"HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\nconnection: close\r\n\r\n",
                    );
                }
            });
        }
    });
    port
}

/// Reads a request head: the path, and how many body bytes follow.
#[cfg(feature = "chat")]
fn read_head(stream: &mut std::net::TcpStream) -> Option<(String, usize)> {
    let mut head = Vec::new();
    let mut byte = [0u8; 1];
    while !head.ends_with(b"\r\n\r\n") && head.len() < 16 * 1024 {
        stream.read_exact(&mut byte).ok()?;
        head.push(byte[0]);
    }
    let text = String::from_utf8_lossy(&head).into_owned();
    let path = text.lines().next()?.split_whitespace().nth(1)?.to_owned();
    let body_len = text
        .lines()
        .find_map(|l| {
            l.to_ascii_lowercase()
                .strip_prefix("content-length:")?
                .trim()
                .parse()
                .ok()
        })
        .unwrap_or(0);
    Some((path, body_len))
}

/// The file the tool stub asks the program to write, and what it puts in it.
#[cfg(feature = "chat")]
const STUB_FILE: &str = "hello.txt";
#[cfg(feature = "chat")]
const STUB_CONTENT: &str = "hi";
/// What the tool stub answers with once the request carries the tool result.
#[cfg(feature = "chat")]
const STUB_FINAL: &str = "all written";

/// A stub that looks like Ollama and says its model can call tools. It picks a chat reply by the request:
/// a `write_file` call while the request has no tool result, the final text once it has one.
#[cfg(feature = "chat")]
fn tool_stub() -> u16 {
    use std::net::TcpListener;

    const OK: &str = "HTTP/1.1 200 OK\r\nconnection: close\r\n";
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let port = listener.local_addr().expect("addr").port();
    thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            thread::spawn(move || {
                let mut stream = stream;
                let Some((path, body_len)) = read_head(&mut stream) else {
                    return;
                };
                let mut body = vec![0u8; body_len];
                let _ = stream.read_exact(&mut body);
                let json = |text: &str| {
                    format!(
                        "{OK}content-type: application/json\r\ncontent-length: {}\r\n\r\n{text}",
                        text.len()
                    )
                };
                // Ollama's own chat answers with one JSON object per line.
                let ndjson = |lines: &[String]| {
                    let mut out = format!("{OK}content-type: application/x-ndjson\r\n\r\n");
                    for line in lines {
                        out.push_str(line);
                        out.push('\n');
                    }
                    out
                };
                let reply = match path.as_str() {
                    "/" => format!(
                        "{OK}content-type: text/plain\r\ncontent-length: 17\r\n\r\nOllama is running"
                    ),
                    "/api/version" => json(r#"{"version":"0.5.0"}"#),
                    "/api/tags" => json(
                        r#"{"models":[{"name":"stub-model","size":1,"details":{"family":"stub","parameter_size":"1B","quantization_level":"Q4","format":"gguf"}}]}"#,
                    ),
                    "/api/ps" => json(r#"{"models":[]}"#),
                    "/api/show" => json(
                        r#"{"capabilities":["completion","tools"],"model_info":{"stub.context_length":32768}}"#,
                    ),
                    "/api/chat" => {
                        // Spaces are dropped so the check does not depend on the client's JSON layout.
                        let compact: String = String::from_utf8_lossy(&body)
                            .chars()
                            .filter(|c| !c.is_whitespace())
                            .collect();
                        if compact.contains(r#""role":"tool""#) {
                            ndjson(&[format!(
                                r#"{{"model":"stub-model","message":{{"role":"assistant","content":"{STUB_FINAL}"}},"done":true,"done_reason":"stop"}}"#
                            )])
                        } else {
                            ndjson(&[format!(
                                r#"{{"model":"stub-model","message":{{"role":"assistant","content":"","tool_calls":[{{"function":{{"name":"write_file","arguments":{{"path":"{STUB_FILE}","content":"{STUB_CONTENT}"}}}}}}]}},"done":true,"done_reason":"stop"}}"#
                            )])
                        }
                    }
                    _ => "HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
                        .to_owned(),
                };
                let _ = stream.write_all(reply.as_bytes());
            });
        }
    });
    port
}

/// Two fresh folders under `CARGO_TARGET_TMPDIR`: a `HOME` and a working folder. Neither holds the other,
/// so the home is not an ancestor of the folder the tools are asked to write in.
#[cfg(feature = "chat")]
fn tool_folders() -> (tempfile::TempDir, tempfile::TempDir) {
    let make = || tempfile::tempdir_in(env!("CARGO_TARGET_TMPDIR")).expect("a temp folder");
    (make(), make())
}

/// The arguments that point the program at the tool stub with the cwd allowed.
#[cfg(feature = "chat")]
fn tool_args(spec: &str, extra: &[&str]) -> Vec<String> {
    let mut args: Vec<String> = [
        "127.0.0.1",
        "--provider",
        "ollama",
        "--add-port",
        spec,
        "--no-cache",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    args.extend(extra.iter().map(|a| (*a).to_owned()));
    args
}

/// The folder passes the program's own check with this `HOME`: a refused `--allow-dir` exits 2 before
/// any scan, so the run below is not a test of a refusal.
#[cfg(feature = "chat")]
fn assert_eligible(cwd: &Path, home: &Path, spec: &str) {
    let folder = cwd.to_str().expect("a UTF-8 folder");
    let status = std::process::Command::new(env!("CARGO_BIN_EXE_llm-discovery-tui"))
        .args(tool_args(spec, &["--json=models", "--allow-dir", folder]))
        .env_clear()
        .env("HOME", home)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .expect("run the program");
    assert!(
        status.success(),
        "the folder is not eligible with this HOME: {status}"
    );
}

/// Opens the chat on the stub's only model: the model is the second row (the endpoint is the first).
#[cfg(feature = "chat")]
fn open_chat(s: &mut Session) {
    s.expect("done: 1 endpoint, 1 model");
    s.send(b"\x1b[B");
    s.send(b"\x1b[B");
    thread::sleep(Duration::from_millis(100));
    s.send(b"\r");
    s.expect("Type a message and press Enter");
}

/// P01: a write the user approves once is done, and the terminal comes back clean.
#[cfg(feature = "chat")]
#[test]
fn an_approved_write_is_done_and_the_terminal_is_restored() {
    let (home, cwd) = tool_folders();
    let spec = format!("ollama={}", tool_stub());
    assert_eligible(cwd.path(), home.path(), &spec);
    // No `--allow-dir`: a write in an allowed read-write folder asks nothing, so the working folder is left
    // as the anchor, and a write there asks.
    let args = tool_args(&spec, &[]);
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let mut s = Session::spawn_in(cwd.path(), home.path(), &args, &[]);
    open_chat(&mut s);
    s.send(b"write it\r");
    s.expect("Approval needed");
    // The keys do nothing while the prompt arms; wait for the notice to go.
    s.expect_gone("keys ready");
    // The temp folder's path is long, so the prompt cannot show it whole and holds the approve keys back
    // until the details are open (M4): open them, let the prompt arm again, then approve there.
    s.send(b"v");
    s.expect("Approval details");
    // Any key restarts the quiet period, and the viewer draws no sign that the keys are live. So close it (the
    // details were seen, which lifts the gate and re-arms the prompt) and wait for the prompt's own "keys
    // ready in 1 s" to appear and go, then approve.
    s.send(b"\x1b");
    s.expect("keys ready");
    s.expect_gone("keys ready");
    s.send(b"o");
    // The line says how the call ended, from the library's exchange only (D345): the written file's size.
    s.expect("ok \u{b7}");
    s.expect(STUB_FINAL);
    let written =
        std::fs::read_to_string(cwd.path().join(STUB_FILE)).expect("the file was written");
    assert_eq!(written, STUB_CONTENT);
    s.send(b"\x03");
    assert_eq!(s.wait_exit(), 0);
    assert_terminal_restored(&s.raw());
}

/// P02: in a folder that can never be saved as Always only "once" is offered, with the reason, and a
/// refusal writes nothing and leaves the program running.
#[cfg(feature = "chat")]
#[test]
fn a_denied_write_in_a_temp_folder_offers_only_once_and_writes_nothing() {
    let home = tempfile::tempdir_in(env!("CARGO_TARGET_TMPDIR")).expect("a temp folder");
    let cwd = tempfile::tempdir_in("/tmp").expect("a /tmp folder");
    let spec = format!("ollama={}", tool_stub());
    let args = tool_args(&spec, &[]);
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let mut s = Session::spawn_in(cwd.path(), home.path(), &args, &[]);
    open_chat(&mut s);
    s.send(b"write it\r");
    s.expect("Approval needed");
    s.expect_gone("keys ready");
    s.expect("[o/Enter]");
    assert!(
        !s.screen().contains("[a]"),
        "Always is offered for a /tmp folder:\n{}",
        s.screen()
    );
    thread::sleep(ESC_GAP);
    s.send(b"\x1b");
    // the tool row wraps when the folder is long (macOS: /private/tmp/...), so the phrase can split across lines
    s.expect("declined");
    assert!(
        !cwd.path().join(STUB_FILE).exists(),
        "the denied write was done"
    );
    assert!(s.is_running(), "Esc quit the program");
    s.send(b"\x03");
    assert_eq!(s.wait_exit(), 0);
    assert_terminal_restored(&s.raw());
}

#[cfg(feature = "chat")]
#[test]
fn a_chat_streams_a_reply_and_esc_stops_a_held_one() {
    let port = chat_stub();
    let spec = format!("vllm={port}");
    let mut s = Session::spawn_with_args(
        &[
            "127.0.0.1",
            "--provider",
            "vllm",
            "--add-port",
            &spec,
            "--no-cache",
            // So the run never writes a config folder under the shared temp HOME.
            "--no-tools",
        ],
        &[],
    );
    s.expect("done: 1 endpoint, 1 model");
    // The model is the second row of the results (the endpoint is the first).
    s.send(b"\x1b[B");
    s.send(b"\x1b[B");
    thread::sleep(Duration::from_millis(100));
    s.send(b"\r");
    s.expect("Type a message and press Enter");
    // The first turn streams "pong" and ends.
    s.send(b"hi\r");
    s.expect("AI: pong");
    s.expect_gone("generating");
    // The second turn is held open after its first word: Esc stops it.
    s.send(b"again\r");
    s.expect("AI: held");
    s.expect("generating");
    thread::sleep(ESC_GAP);
    s.send(b"\x1b");
    s.expect("stopped");
    s.expect_gone("generating");
    assert!(s.is_running(), "Esc quit the program");
    // Alt-A runs the last message again (held again), and Esc stops that one too.
    s.send(b"\x1ba");
    s.expect("generating");
    thread::sleep(ESC_GAP);
    s.send(b"\x1b");
    s.expect_gone("generating");
    assert!(s.is_running(), "Esc quit the program");
    s.send(b"\x03");
    assert_eq!(s.wait_exit(), 0);
    assert_terminal_restored(&s.raw());
}
