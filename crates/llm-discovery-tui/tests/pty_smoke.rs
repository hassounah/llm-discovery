//! Smoke test of the real binary in a pseudo-terminal (plan 4.6). Unix only: the Windows
//! checklist in CONTRIBUTING.md is run by hand.
#![cfg(unix)]
// A test that cannot set up its terminal should fail loudly.
#![allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]

use std::io::{Read, Write};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use portable_pty::{CommandBuilder, MasterPty, PtySize, native_pty_system};

const TIMEOUT: Duration = Duration::from_secs(20);
const ENTER_ALT_SCREEN: &[u8] = b"\x1b[?1049h";
const LEAVE_ALT_SCREEN: &[u8] = b"\x1b[?1049l";
const SHOW_CURSOR: &[u8] = b"\x1b[?25h";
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
        cmd.env("HOME", std::env::temp_dir());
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
