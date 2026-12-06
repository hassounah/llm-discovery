//! Copying the selection (plan 4.4, TRD 3.7).
//!
//! The chain is tried in order and stops at the first that works:
//!
//! 1. the system clipboard (`arboard`), toast `Copied <id> (<size>) to clipboard`;
//! 2. an OSC 52 escape written to the terminal, toast `Sent via OSC 52 (terminal may ignore it)`.
//!    A terminal does not say whether it took the text, so this counts as done once the bytes are
//!    written;
//! 3. a file, `last-copied.json` in the cache directory (mode `0600`), toast
//!    `Clipboard unavailable; wrote <path>`. That toast is sticky.
//!
//! The text copied is the selection's JSON, which holds no credential. The OSC 52 sequence is the
//! framing (`ESC ] 52 ; c ;` and `BEL`) around base64, and base64 holds neither ESC nor BEL, so what
//! is copied can never end the sequence early or start another one.

use std::io::{self, Write};
use std::path::PathBuf;

use crate::cache::{self, Cache};

/// The OSC 52 start: `ESC ] 52 ; c ;` (`c` is the clipboard selection).
const OSC52_START: &[u8] = b"\x1b]52;c;";
/// The OSC 52 end: `BEL`.
const OSC52_END: u8 = 0x07;
/// The largest text sent through OSC 52. Many terminals drop a longer sequence, and a sequence they
/// drop mid-way would leave the rest on the screen.
pub const OSC52_MAX_BYTES: usize = 74_994;

const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Standard base64 with padding.
#[must_use]
pub fn base64(data: &[u8]) -> String {
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b = [
            chunk.first().copied().unwrap_or(0),
            chunk.get(1).copied().unwrap_or(0),
            chunk.get(2).copied().unwrap_or(0),
        ];
        let n = (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2]);
        let sextet = |shift: u32| {
            char::from(
                ALPHABET
                    .get(((n >> shift) & 63) as usize)
                    .copied()
                    .unwrap_or(b'='),
            )
        };
        out.push(sextet(18));
        out.push(sextet(12));
        out.push(if chunk.len() > 1 { sextet(6) } else { '=' });
        out.push(if chunk.len() > 2 { sextet(0) } else { '=' });
    }
    out
}

/// The OSC 52 sequence that sets the clipboard to `text`, or `None` when `text` is too long.
#[must_use]
pub fn osc52(text: &str) -> Option<Vec<u8>> {
    if text.len() > OSC52_MAX_BYTES {
        return None;
    }
    let mut out = Vec::with_capacity(OSC52_START.len() + text.len() * 4 / 3 + 5);
    out.extend_from_slice(OSC52_START);
    out.extend_from_slice(base64(text.as_bytes()).as_bytes());
    out.push(OSC52_END);
    Some(out)
}

/// Where the system clipboard is, behind a seam so the chain can be tested.
pub trait Clipboard {
    /// Puts `text` on the clipboard.
    ///
    /// # Errors
    ///
    /// A description of why it could not.
    fn set_text(&mut self, text: &str) -> Result<(), String>;
}

/// The system clipboard, opened when first needed. There is none on a headless machine.
#[derive(Default)]
pub struct System(Option<arboard::Clipboard>);

impl Clipboard for System {
    fn set_text(&mut self, text: &str) -> Result<(), String> {
        if self.0.is_none() {
            self.0 = Some(arboard::Clipboard::new().map_err(|e| e.to_string())?);
        }
        match self.0.as_mut() {
            Some(clipboard) => clipboard.set_text(text).map_err(|e| e.to_string()),
            None => Err("no clipboard".to_owned()),
        }
    }
}

/// How a copy ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Copied {
    /// On the system clipboard.
    Clipboard,
    /// Written as OSC 52.
    Osc52,
    /// Written to this file.
    File(PathBuf),
    /// Nowhere: the reason.
    Failed(String),
}

/// What the copy tells the user.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Toast {
    /// The message.
    pub text: String,
    /// Whether it stays until dismissed.
    pub sticky: bool,
}

/// Copies `text` through the chain and says what happened. `label` names what was copied and `size`
/// is its size as shown (for example `1.2 KB`). `cache` is where the file fallback goes; without
/// one the chain ends at OSC 52.
pub fn copy(
    text: &str,
    label: &str,
    size: &str,
    clipboard: &mut dyn Clipboard,
    terminal: &mut dyn Write,
    cache: Option<&Cache>,
) -> (Copied, Toast) {
    if clipboard.set_text(text).is_ok() {
        return (
            Copied::Clipboard,
            Toast {
                text: format!("Copied {label} ({size}) to clipboard"),
                sticky: false,
            },
        );
    }
    if let Some(sequence) = osc52(text)
        && write_all(terminal, &sequence).is_ok()
    {
        return (
            Copied::Osc52,
            Toast {
                text: "Sent via OSC 52 (terminal may ignore it)".to_owned(),
                sticky: false,
            },
        );
    }
    match cache.map(|c| c.write_private(cache::COPIED, text.as_bytes())) {
        Some(Ok(path)) => {
            let toast = Toast {
                text: format!("Clipboard unavailable; wrote {}", path.display()),
                sticky: true,
            };
            (Copied::File(path), toast)
        }
        Some(Err(e)) => failed(&format!("cannot write the file: {e}")),
        None => failed("no cache directory"),
    }
}

fn failed(why: &str) -> (Copied, Toast) {
    (
        Copied::Failed(why.to_owned()),
        Toast {
            text: format!("Clipboard unavailable; {why}"),
            sticky: true,
        },
    )
}

fn write_all(out: &mut dyn Write, bytes: &[u8]) -> io::Result<()> {
    out.write_all(bytes)?;
    out.flush()
}

#[cfg(test)]
mod tests;
