//! Headless mode (plan 4.5, TRD 3.7.1): NDJSON events or one array of models on stdout, one
//! sanitized line per diagnostic on stderr, and an exit code a script can rely on.
//!
//! - `events`: one `ScanEvent` per line, `Progress` only with `--progress`.
//! - `models`: one JSON array of `DiscoveredModel` when the scan ends.
//! - stderr: `error[<code>]: <message>` and `warning[<kind>]: <message>`, never a credential.
//! - Exit codes: 0 completed (even with zero models), 2 usage errors, 1 runtime errors, cancellation
//!   and SIGINT.
//! - SIGINT: the scan is cancelled and the rest is flushed (the remaining events and `Finished` in
//!   `events`, the partial array in `models`), `scan cancelled` goes to stderr, and the exit code is 1.

use std::collections::BTreeMap;
use std::future::Future;
use std::io::{self, ErrorKind, Write, stderr, stdout};
use std::pin::pin;

use llm_discovery::{ModelAccumulator, ScanEvent};

use crate::advice;
use crate::app::App;
use crate::cli::{Cli, JsonMode};
use crate::forwarder::EventSource;
use crate::session;
use crate::startup::{Start, StartInputs, TokenInfo, configure, decide};
use crate::view;

/// The scan completed, including with zero models.
pub const EXIT_OK: i32 = 0;
/// A runtime error, a cancellation or SIGINT.
pub const EXIT_RUNTIME: i32 = 1;
/// A usage error.
pub const EXIT_USAGE: i32 = 2;

/// Printed to stderr when headless mode was chosen only because stdout is not a terminal.
pub const NOT_A_TERMINAL_NOTE: &str =
    "note: stdout is not a terminal; writing NDJSON events (use --json=models for one array)";

/// Printed to stderr when no targets were given, so the scope of the scan is never a surprise.
pub const DEFAULT_SCOPE_NOTE: &str =
    "note: no targets given; scanning loopback and every network this host is attached to";

/// The note for a run with (`explicit_targets`) or without targets on the command line.
#[must_use]
pub fn default_scope_note(explicit_targets: bool) -> Option<&'static str> {
    (!explicit_targets).then_some(DEFAULT_SCOPE_NOTE)
}

/// Printed to stderr on SIGINT.
pub const CANCELLED_LINE: &str = "scan cancelled";

/// The error codes that mean the command was wrong, not the environment.
const USAGE_CODES: [&str; 6] = [
    "options",
    "target",
    "no_hosts",
    "out_of_scope",
    "too_many_hosts",
    "identify_required",
];

/// The exit code for a scan that failed with the library's stable `code`.
#[must_use]
pub fn exit_for_failure(code: &str) -> i32 {
    if USAGE_CODES.contains(&code) {
        EXIT_USAGE
    } else {
        EXIT_RUNTIME
    }
}

/// `error[<code>]: <message>`, with the command-line advice and the troubleshooting URL for the
/// code, sanitized to one line.
#[must_use]
pub fn error_line(code: &str, message: &str) -> String {
    one_line(&advice::failure_text(&one_line(code), &one_line(message)))
}

/// `warning[<kind>]: <text>`, sanitized to one line.
#[must_use]
pub fn warning_line(w: &llm_discovery::ScanWarning) -> String {
    let kind = serde_json::to_value(w)
        .ok()
        .and_then(|v| v.get("kind").and_then(|k| k.as_str().map(str::to_owned)))
        .unwrap_or_else(|| "unknown".to_owned());
    format!("warning[{}]: {}", one_line(&kind), view::warning_text(w))
}

/// Control characters (newlines included) and format characters become nothing, so a diagnostic is
/// always exactly one line.
fn one_line(s: &str) -> String {
    view::render_safe(s)
        .chars()
        .filter(|c| !c.is_control())
        .collect()
}

/// Writes `line` and a newline, then flushes so a pipe sees it at once.
fn write_line(out: &mut impl Write, line: &str) -> io::Result<()> {
    out.write_all(line.as_bytes())?;
    out.write_all(b"\n")?;
    out.flush()
}

/// Consumes `source` until it ends, writing what the mode asks for. `cancel` stops the scan, and
/// `interrupt` completing means SIGINT. Returns the exit code.
///
/// A write that fails (a closed pipe, for example) cancels the scan and ends with code 1.
pub async fn drive<S: EventSource>(
    mut source: S,
    cancel: impl Fn(),
    interrupt: impl Future<Output = ()>,
    mode: JsonMode,
    progress: bool,
    out: &mut impl Write,
    err: &mut impl Write,
) -> i32 {
    let mut interrupt = pin!(interrupt);
    let mut interrupted = false;
    let mut exit = EXIT_OK;
    let mut models = ModelAccumulator::default();
    let mut write_failed = false;
    loop {
        // Biased: a pending SIGINT is handled before the next event, whatever the stream has ready.
        let event = tokio::select! {
            biased;
            () = &mut interrupt, if !interrupted => {
                interrupted = true;
                cancel();
                // A failed stderr write must not stop the flush.
                let _ = write_line(err, CANCELLED_LINE);
                continue;
            }
            event = source.next_event() => event,
        };
        let Some(event) = event else { break };
        if let ScanEvent::Warning(w) = &event {
            let _ = write_line(err, &warning_line(w));
        }
        if let ScanEvent::Finished(summary) = &event {
            if let Some(failure) = &summary.error {
                let _ = write_line(err, &error_line(&failure.code, &failure.message));
                exit = exit_for_failure(&failure.code);
            } else if summary.deadline_exceeded {
                let _ = write_line(
                    err,
                    &error_line("deadline_exceeded", "scan deadline exceeded"),
                );
                exit = EXIT_RUNTIME;
            } else if summary.cancelled {
                exit = EXIT_RUNTIME;
            }
        }
        match mode {
            JsonMode::Events => {
                if matches!(event, ScanEvent::Progress(_)) && !progress {
                    continue;
                }
                let written = serde_json::to_string(&event)
                    .map_err(io::Error::other)
                    .and_then(|line| write_line(out, &line));
                if let Err(e) = written {
                    report_write_error(err, &e);
                    write_failed = true;
                    break;
                }
            }
            JsonMode::Models => {
                models.push(&event);
            }
        }
    }
    if write_failed {
        cancel();
        return EXIT_RUNTIME;
    }
    if mode == JsonMode::Models {
        let written = serde_json::to_string(&models.models())
            .map_err(io::Error::other)
            .and_then(|array| write_line(out, &array));
        if let Err(e) = written {
            report_write_error(err, &e);
            return EXIT_RUNTIME;
        }
    }
    if interrupted { EXIT_RUNTIME } else { exit }
}

/// A closed pipe is the reader's choice (`| head`), so it is silent; anything else is reported.
fn report_write_error(err: &mut impl Write, e: &io::Error) {
    if e.kind() != ErrorKind::BrokenPipe {
        let _ = write_line(
            err,
            &error_line("io", &format!("cannot write the output: {e}")),
        );
    }
}

/// Runs a headless scan from the command line and returns the exit code.
///
/// No hint cache is read or written. Must run inside the tokio runtime.
pub async fn run(cli: &Cli, vars: &BTreeMap<String, String>) -> i32 {
    let mut err = stderr();
    let mut app = App::new(80, 24);
    if let Err(message) = configure(&mut app, cli, vars) {
        let _ = write_line(&mut err, &error_line("usage", &message));
        return EXIT_USAGE;
    }
    let inputs = StartInputs {
        explicit_targets: cli.targets_text().is_some(),
        scan_flag: cli.scan,
        headless: true,
        yes: cli.yes,
        tokens: TokenInfo::from_vars(vars),
    };
    if decide(&inputs) == Start::UsageError {
        let _ = write_line(
            &mut err,
            &error_line(
                "usage",
                "credentials are set in the environment and no targets were given, so they would \
                 be offered to servers on every local network; pass targets, or --yes to allow it",
            ),
        );
        return EXIT_USAGE;
    }
    if let Some(note) = default_scope_note(inputs.explicit_targets) {
        let _ = write_line(&mut err, note);
    }
    if cli.json.is_none() {
        let _ = write_line(&mut err, NOT_A_TERMINAL_NOTE);
    }
    let mode = cli.json.unwrap_or(JsonMode::Events);
    let stream = match session::open_stream(&app, cli) {
        Ok(stream) => stream,
        Err(e) => {
            let _ = write_line(&mut err, &error_line(&e.code, &e.message));
            return exit_for_failure(&e.code);
        }
    };
    let token = stream.cancel_token();
    let interrupt = async {
        // If the signal handler cannot be installed, the scan simply cannot be interrupted.
        if tokio::signal::ctrl_c().await.is_err() {
            std::future::pending::<()>().await;
        }
    };
    drive(
        stream,
        move || token.cancel(),
        interrupt,
        mode,
        cli.progress,
        &mut stdout().lock(),
        &mut err,
    )
    .await
}

#[cfg(test)]
mod tests;
