//! Terminal UI demo for the `llm-discovery` crate.

#![forbid(unsafe_code)]

mod app;
mod cli;
// The clock is used by the cached-row text in plan step 4.4.
#[allow(dead_code)]
mod clock;
mod event_loop;
// The forwarder is spawned by the scan starter, wired in plan step 4.2.
#[allow(dead_code)]
mod forwarder;
mod input;
mod keymap;
mod layout;
#[allow(dead_code)]
mod msg;
mod style;
mod terminal;
#[cfg(test)]
mod test_render;
mod ui;
mod view;

use std::collections::BTreeMap;
use std::io::{IsTerminal, stdout};

use anyhow::{Context, bail};
use clap::Parser;
use crossterm::event::EventStream;
use crossterm::terminal::size;

use crate::app::App;
use crate::cli::Cli;
use crate::event_loop::Starter;
use crate::style::{Styles, resolve_color};
use crate::terminal::{TerminalGuard, install_panic_hook};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    if !stdout().is_terminal() || cli.json.is_some() {
        bail!("headless mode is not available yet");
    }
    let vars: BTreeMap<String, String> = std::env::vars().collect();
    let styles = Styles::new(resolve_color(&vars, cli.no_color));

    install_panic_hook();
    let (width, height) = size().context("reading the terminal size")?;
    let mut app = App::new(width, height);
    let mut guard = TerminalGuard::enter().context("preparing the terminal")?;
    // Starting a scan is wired in plan step 4.2, once the library driver exists.
    let mut starter: Box<Starter<'_>> =
        Box::new(|_, _| Err("starting a scan is not wired yet".to_owned()));
    let result = event_loop::run(
        guard.terminal(),
        &mut app,
        styles,
        EventStream::new(),
        &mut *starter,
    )
    .await;
    drop(guard);
    result.context("running the interface")?;
    Ok(())
}
