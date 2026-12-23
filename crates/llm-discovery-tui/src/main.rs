//! Terminal UI demo for the `llm-discovery` crate.

#![forbid(unsafe_code)]

mod advice;
mod app;
mod cache;
// Without the `chat` feature only `DisabledBackend` is used, and the rest of the pane's model is idle.
#[cfg_attr(not(feature = "chat"), allow(dead_code))]
mod chat;
mod cli;
mod clipboard;
mod clock;
#[cfg(feature = "chat")]
mod config;
mod event_loop;
mod forwarder;
mod groups;
mod headless;
mod input;
mod keymap;
mod layout;
mod msg;
mod session;
mod startup;
mod style;
mod terminal;
#[cfg(test)]
mod test_chat;
#[cfg(test)]
mod test_render;
#[cfg(test)]
mod test_results;
#[cfg(test)]
mod test_support;
mod ui;
mod view;

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::io::{IsTerminal, Write, stdout};
use std::process::ExitCode;
#[cfg(feature = "chat")]
use std::sync::Arc;

use anyhow::Context;
use clap::{CommandFactory, Parser, error::ErrorKind};
use crossterm::event::EventStream;
use crossterm::terminal::size;
use llm_discovery::Providers;

use crate::app::App;
#[cfg(feature = "chat")]
use crate::chat::tools::{CliDirs, HubInput, ToolsHub};
use crate::cli::Cli;
use crate::clock::SystemClock;
use crate::event_loop::Starter;
use crate::session::Session;
use crate::startup::{Start, configure};
use crate::style::{Styles, resolve_color};
use crate::terminal::{TerminalGuard, install_panic_hook};

/// `--list-providers`: the id table.
///
/// A closed pipe (`| head`) is the reader's choice and ends quietly with exit code 0. Any other
/// write error is reported on stderr and gives exit code 1.
fn list_providers() -> ExitCode {
    let mut out = stdout().lock();
    for def in Providers::builtin().enabled() {
        let ports: Vec<String> = def.default_ports().iter().map(u16::to_string).collect();
        let line = format!(
            "{:<20} {:<24} {}",
            def.id(),
            def.display_name(),
            ports.join(",")
        );
        if let Err(e) = writeln!(out, "{}", line.trim_end()) {
            if e.kind() == std::io::ErrorKind::BrokenPipe {
                return ExitCode::SUCCESS;
            }
            eprintln!("error[io]: cannot write the output: {e}");
            return ExitCode::FAILURE;
        }
    }
    ExitCode::SUCCESS
}

/// `--clear-cache`: removes the hint cache and the last copied JSON, then the program ends.
fn clear_cache() -> anyhow::Result<()> {
    let Some(dir) = cache::default_dir() else {
        println!("no cache directory on this system; nothing to clear");
        return Ok(());
    };
    cache::clear(&dir).with_context(|| format!("clearing {}", dir.display()))?;
    println!("cleared the hint cache in {}", dir.display());
    Ok(())
}

/// The environment as text. `std::env::vars` panics on a name or value that is not Unicode, and an
/// unrelated variable must not take the program down, so such pairs are skipped.
fn utf8_vars<I>(pairs: I) -> BTreeMap<String, String>
where
    I: IntoIterator<Item = (OsString, OsString)>,
{
    pairs
        .into_iter()
        .filter_map(|(name, value)| Some((name.into_string().ok()?, value.into_string().ok()?)))
        .collect()
}

/// Whether any `--allow-dir` flag was given.
fn has_allow_flags(cli: &Cli) -> bool {
    !cli.allow_dirs.is_empty() || !cli.allow_dirs_read_only.is_empty()
}

/// Checks the allow flags (D338) before anything starts: a folder that is missing, is a file or cannot be
/// allowed whole is a usage error, so a headless run refuses it too.
#[cfg(feature = "chat")]
fn check_allow_flags(cli: &Cli) -> Result<CliDirs, String> {
    let cwd = std::env::current_dir().unwrap_or_default();
    chat::tools::validate_flags(&cwd, &cli.allow_dirs, &cli.allow_dirs_read_only)
}

/// The one file-tools hub of this process (D275), or `None` with `--no-tools` or when no folder can anchor it.
#[cfg(feature = "chat")]
fn build_tools(cli: &Cli, dirs: CliDirs) -> Option<Arc<ToolsHub>> {
    if cli.no_tools {
        return None;
    }
    let cwd = std::env::current_dir().unwrap_or_default();
    ToolsHub::build(HubInput::from_env(cwd, dirs))
}

/// The hooks with the chat agent behind them: `--insecure`, `--ca-file`, `--context-length` and the file-tools
/// hub reach it, nothing else does.
#[cfg(feature = "chat")]
fn with_chat_backend(
    hooks: Session<SystemClock>,
    cli: &Cli,
    tools: Option<Arc<ToolsHub>>,
) -> Session<SystemClock> {
    hooks.with_chat(Box::new(
        chat::agent_backend::AgentBackend::new(
            cli.insecure,
            cli.ca_file.clone(),
            cli.context_length,
            tools,
        )
        .with_no_tools_flag(cli.no_tools),
    ))
}

/// Without the `chat` feature the hooks keep their `DisabledBackend`.
#[cfg(not(feature = "chat"))]
fn with_chat_backend(hooks: Session<SystemClock>, _cli: &Cli) -> Session<SystemClock> {
    hooks
}

#[tokio::main]
async fn main() -> anyhow::Result<ExitCode> {
    let cli = Cli::parse();
    if cli.list_providers {
        return Ok(list_providers());
    }
    if cli.clear_cache {
        clear_cache()?;
        return Ok(ExitCode::SUCCESS);
    }
    // The allow flags are checked before the headless branch, so a bad folder exits 2 there too (HL01).
    #[cfg(feature = "chat")]
    let dirs = match check_allow_flags(&cli) {
        Ok(dirs) => dirs,
        Err(message) => Cli::command()
            .error(ErrorKind::ValueValidation, message)
            .exit(),
    };
    let headless = !stdout().is_terminal() || cli.json.is_some();
    // The flags mean nothing without a chat: say so once and go on (PU-H3).
    if has_allow_flags(&cli) && (headless || cfg!(not(feature = "chat"))) {
        eprintln!("{}", chat::copy::headless_tools_ignored());
    }
    #[cfg(feature = "chat")]
    if headless {
        for note in &dirs.merged {
            eprintln!("{note}");
        }
    }
    let vars = utf8_vars(std::env::vars_os());
    if headless {
        let code = headless::run(&cli, &vars).await;
        return Ok(ExitCode::from(u8::try_from(code).unwrap_or(1)));
    }
    let styles = Styles::new(resolve_color(&vars, cli.no_color));

    let (width, height) = size().context("reading the terminal size")?;
    let mut app = App::new(width, height);
    let start = match configure(&mut app, &cli, &vars) {
        Ok(start) => start,
        // Usage errors exit with code 2, like clap's own.
        Err(message) => Cli::command()
            .error(ErrorKind::ValueValidation, message)
            .exit(),
    };
    // After `configure`, so the cached rows know whether Hints is on. A cache that cannot be used is
    // a footer notice, not an error: the scan does not need it.
    let clock = SystemClock;
    if let Some(notice) = session::setup(&mut app, &cli, &clock) {
        app.status = Some(view::render_safe(&notice).into_owned());
    }

    install_panic_hook();
    let mut guard = TerminalGuard::enter().context("preparing the terminal")?;
    // Test switch for the pty smoke test (plan 4.6): a panic with the terminal in raw mode on the
    // alternate screen. Read from the same env snapshot as everything else, and not compiled into
    // release builds.
    #[cfg(debug_assertions)]
    if vars.contains_key("LLM_DISCOVERY_TUI_TEST_PANIC") {
        panic!("test panic requested by LLM_DISCOVERY_TUI_TEST_PANIC");
    }
    let mut starter: Box<Starter<'_>> =
        Box::new(|app, tx, generation| session::start_scan(app, &cli, tx, generation));
    #[cfg(feature = "chat")]
    let mut hooks = with_chat_backend(Session::new(clock), &cli, build_tools(&cli, dirs));
    #[cfg(not(feature = "chat"))]
    let mut hooks = with_chat_backend(Session::new(clock), &cli);
    let result = event_loop::run_with(
        guard.terminal(),
        &mut app,
        styles,
        EventStream::new(),
        &mut *starter,
        &mut hooks,
        start == Start::Auto,
    )
    .await;
    drop(guard);
    result.context("running the interface")?;
    Ok(ExitCode::SUCCESS)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utf8_vars_keeps_text_pairs() {
        let vars = utf8_vars([(OsString::from("A"), OsString::from("1"))]);
        assert_eq!(vars.get("A").map(String::as_str), Some("1"));
    }

    #[cfg(unix)]
    #[test]
    fn utf8_vars_skips_pairs_that_are_not_unicode() {
        use std::os::unix::ffi::OsStringExt;

        let bad = OsString::from_vec(vec![0x66, 0xff, 0x6f]);
        let vars = utf8_vars([
            (bad.clone(), OsString::from("v")),
            (OsString::from("BAD_VALUE"), bad),
            (OsString::from("GOOD"), OsString::from("ok")),
        ]);
        assert_eq!(vars.len(), 1);
        assert_eq!(vars.get("GOOD").map(String::as_str), Some("ok"));
    }
}
