//! Terminal UI demo for the `llm-discovery` crate.

#![forbid(unsafe_code)]

mod advice;
mod app;
// The cache is wired into the app and the startup in the next slice of plan step 4.4.
#[allow(dead_code)]
mod cache;
mod cli;
// The copy key calls this once the selection's JSON is wired (plan step 4.4, next slice).
#[allow(dead_code)]
mod clipboard;
mod clock;
mod event_loop;
mod groups;
// The forwarder is spawned by the scan starter, which waits for the library driver (plan step 3.3).
#[allow(dead_code)]
mod forwarder;
mod input;
mod keymap;
mod layout;
#[allow(dead_code)]
mod msg;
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
use std::io::{IsTerminal, stdout};

use anyhow::{Context, bail};
use clap::{CommandFactory, Parser, error::ErrorKind};
use crossterm::event::EventStream;
use crossterm::terminal::size;
use llm_discovery::Providers;

use crate::app::App;
use crate::cli::Cli;
use crate::event_loop::Starter;
use crate::startup::{Start, configure};
use crate::style::{Styles, resolve_color};
use crate::terminal::{TerminalGuard, install_panic_hook};

/// `--list-providers`: the id table.
fn list_providers() {
    for def in Providers::builtin().enabled() {
        let ports: Vec<String> = def.default_ports().iter().map(u16::to_string).collect();
        println!(
            "{:<20} {:<24} {}",
            def.id(),
            def.display_name(),
            ports.join(",")
        );
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    if cli.list_providers {
        list_providers();
        return Ok(());
    }
    if !stdout().is_terminal() || cli.json.is_some() {
        bail!("headless mode is not available yet");
    }
    let vars: BTreeMap<String, String> = std::env::vars().collect();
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

    install_panic_hook();
    let mut guard = TerminalGuard::enter().context("preparing the terminal")?;
    // Test switch for the pty smoke test (plan 4.6): a panic with the terminal in raw mode on the
    // alternate screen. Read from the same env snapshot as everything else, and not compiled into
    // release builds.
    #[cfg(debug_assertions)]
    if vars.contains_key("LLM_DISCOVERY_TUI_TEST_PANIC") {
        panic!("test panic requested by LLM_DISCOVERY_TUI_TEST_PANIC");
    }
    // Starting a scan is wired once the library driver exists (plan step 3.3).
    let mut starter: Box<Starter<'_>> =
        Box::new(|_, _, _| Err("starting a scan is not wired yet".to_owned()));
    let result = event_loop::run(
        guard.terminal(),
        &mut app,
        styles,
        EventStream::new(),
        &mut *starter,
        start == Start::Auto,
    )
    .await;
    drop(guard);
    result.context("running the interface")?;
    Ok(())
}
