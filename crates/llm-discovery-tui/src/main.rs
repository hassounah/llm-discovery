//! Terminal UI demo for the `llm-discovery` crate.

#![forbid(unsafe_code)]

mod advice;
mod app;
mod cache;
mod cli;
mod clipboard;
mod clock;
mod event_loop;
mod forwarder;
mod groups;
mod headless;
mod input;
mod keymap;
mod layout;
#[allow(dead_code)]
mod msg;
mod session;
mod startup;
mod style;
mod terminal;
#[cfg(test)]
mod test_render;
#[cfg(test)]
mod test_results;
mod ui;
mod view;

use std::collections::BTreeMap;
use std::io::{IsTerminal, Write, stdout};
use std::process::ExitCode;

use anyhow::Context;
use clap::{CommandFactory, Parser, error::ErrorKind};
use crossterm::event::EventStream;
use crossterm::terminal::size;
use llm_discovery::Providers;

use crate::app::App;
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
    let vars: BTreeMap<String, String> = std::env::vars().collect();
    if !stdout().is_terminal() || cli.json.is_some() {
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
    let mut hooks = Session::new(clock);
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
