//! Terminal setup and restore. The terminal is restored on drop, on error and on panic.

use std::io::{self, Stdout, stdout};
use std::panic;

use crossterm::cursor::Show;
use crossterm::event::{
    DisableBracketedPaste, DisableFocusChange, EnableBracketedPaste, EnableFocusChange,
};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;

/// The terminal type of the interactive mode.
pub type Tui = Terminal<CrosstermBackend<Stdout>>;

/// Leaves raw mode, bracketed paste, focus reporting and the alternate screen, and shows the cursor.
/// Safe to call more than once.
///
/// # Errors
///
/// Returns the first terminal error; every step is attempted regardless.
pub fn restore() -> io::Result<()> {
    let raw = disable_raw_mode();
    let paste = execute!(stdout(), DisableBracketedPaste);
    let focus = execute!(stdout(), DisableFocusChange);
    let screen = execute!(stdout(), LeaveAlternateScreen, Show);
    raw.and(paste).and(focus).and(screen)
}

/// Installs a panic hook that restores the terminal before the message is printed, so the message
/// is readable and the shell is usable.
pub fn install_panic_hook() {
    let previous = panic::take_hook();
    panic::set_hook(Box::new(move |info| {
        let _ = restore();
        previous(info);
    }));
}

/// Owns the terminal and restores it when dropped.
pub struct TerminalGuard {
    terminal: Tui,
}

impl TerminalGuard {
    /// Enters raw mode and the alternate screen.
    ///
    /// # Errors
    ///
    /// Returns terminal errors; a partial setup is undone first.
    pub fn enter() -> io::Result<Self> {
        enable_raw_mode()?;
        let setup = execute!(stdout(), EnterAlternateScreen)
            .and_then(|()| Terminal::new(CrosstermBackend::new(stdout())));
        match setup {
            Ok(terminal) => {
                // Best effort: without them a paste arrives as fast keys, and the approval prompt's
                // quiet period still holds (PU-H5). Each has its own call, so one failing skips no other.
                let _ = execute!(stdout(), EnableBracketedPaste);
                let _ = execute!(stdout(), EnableFocusChange);
                Ok(Self { terminal })
            }
            Err(e) => {
                let _ = restore();
                Err(e)
            }
        }
    }

    /// The terminal.
    pub fn terminal(&mut self) -> &mut Tui {
        &mut self.terminal
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        let _ = restore();
    }
}
