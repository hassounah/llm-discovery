//! The single source of truth for key bindings (UX H-3).
//!
//! [`BINDINGS`] is a data table of `(mode, key, action, help)`. It drives dispatch
//! ([`dispatch`]) and the help modal, and a test checks the Normal-mode rows against the key table
//! in the README, so the three cannot drift apart.

use crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers};

/// The input mode a key is read in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Mode {
    /// Keys are commands.
    Normal,
    /// Editing the targets text: keys are literal.
    EditTargets,
    /// Editing the filter text: keys are literal.
    Filter,
    /// A modal is open.
    Modal,
    /// The chat pane: plain keys are typed text, and exactly-Alt chords are commands (D58).
    Chat,
    /// The details viewer of an approval prompt: it scrolls, and plain letters are the prompt's answer
    /// keys (they are not text here).
    AskDetails,
    /// The allowed-folders modal (`/dirs`): `d`, `m`, `s` and Esc are its commands. Plain letters are not text
    /// there, and nothing falls back to `Insert`.
    Dirs,
    /// Bindings that apply in every mode (Ctrl-C).
    Any,
}

/// A preset of capabilities.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Preset {
    /// PortSweep and Identify.
    Quick,
    /// PortSweep, Identify and Enrich.
    Standard,
    /// Everything.
    All,
    /// The user's own selection.
    Custom,
}

/// What a key does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    /// Quit, cancelling any scan.
    Quit,
    /// Move focus to the next pane.
    FocusNext,
    /// Move focus to the previous pane.
    FocusPrev,
    /// Open or close the left panel overlay (Narrow layout).
    ToggleOverlay,
    /// Move up one row.
    Up,
    /// Move down one row.
    Down,
    /// Move up one page.
    PageUp,
    /// Move down one page.
    PageDown,
    /// Jump to the first row.
    Home,
    /// Jump to the last row.
    End,
    /// Expand or collapse the endpoint group.
    ToggleGroup,
    /// Expand the endpoint group.
    Expand,
    /// Collapse the endpoint group.
    Collapse,
    /// Toggle a provider or capability checkbox.
    ToggleCheck,
    /// Select every provider.
    SelectAll,
    /// Select no provider.
    SelectNone,
    /// Edit the targets.
    EditTargets,
    /// Choose a preset.
    SetPreset(Preset),
    /// Start a scan.
    StartScan,
    /// Cancel the running scan.
    CancelScan,
    /// Copy the selection as JSON.
    Copy,
    /// Edit the filter.
    EnterFilter,
    /// Open the warnings modal.
    ShowWarnings,
    /// Open the help modal.
    ShowHelp,
    /// Close the modal.
    CloseModal,
    /// Commit the text being edited.
    Commit,
    /// Abandon the text being edited.
    Cancel,
    /// Delete the character before the cursor.
    Backspace,
    /// Delete the character at the cursor.
    Delete,
    /// Move the text cursor left.
    CursorLeft,
    /// Move the text cursor right.
    CursorRight,
    /// Move the text cursor to the start.
    CursorHome,
    /// Move the text cursor to the end.
    CursorEnd,
    /// Insert a literal character (edit, filter and chat modes only; not in the table).
    Insert(char),
    /// Open the chat for the selected model. Not in the table: the app takes it from Enter on a model row.
    #[allow(dead_code)] // The app raises it in step 3.2b.
    OpenChat,
    /// Send the chat input.
    ChatSend,
    /// Stop the running reply. Does nothing when idle.
    ChatStop,
    /// Close the chat on an empty input; with text, delete the character under the cursor (Ctrl-D).
    ChatClose,
    /// Show or hide the model's reasoning.
    ChatReasoning,
    /// Send the last message again.
    ChatRetry,
    /// Start a new conversation, after asking.
    ChatNew,
    /// Open the help modal from the chat.
    ChatHelp,
    /// Open the allowed folders (`/dirs`, Alt-W).
    ChatDirs,
    /// Turn the file tools on or off for the model (`/tools`, typed only).
    #[allow(dead_code)] // STUB(0010): B2 adds `/tools` to COMMANDS
    ChatTools,
    /// In the folders modal: stage the removal of the selected folder, or take it back.
    DirsRemove,
    /// In the folders modal: stage the other mode for the selected folder, or take it back.
    DirsMode,
    /// In the folders modal: preview, then apply, the staged changes.
    DirsApply,
    /// In the folders modal: yes, to the question that is open.
    DirsYes,
}

/// One key and the modifiers that must be held with it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Chord {
    /// The key.
    pub code: KeyCode,
    /// The modifiers, without Shift for character keys.
    pub mods: KeyModifiers,
}

const fn key(code: KeyCode) -> Chord {
    Chord {
        code,
        mods: KeyModifiers::NONE,
    }
}

const fn ch(c: char) -> Chord {
    key(KeyCode::Char(c))
}

const fn ctrl(c: char) -> Chord {
    Chord {
        code: KeyCode::Char(c),
        mods: KeyModifiers::CONTROL,
    }
}

/// An Alt chord. Matches only when Alt is the one modifier (Shift is removed by [`normalise`]).
const fn alt(c: char) -> Chord {
    Chord {
        code: KeyCode::Char(c),
        mods: KeyModifiers::ALT,
    }
}

/// One row of the table: the keys as displayed, the help text, and each key's action.
#[derive(Debug, Clone, Copy)]
pub struct Binding {
    /// The mode it applies in.
    pub mode: Mode,
    /// The keys as shown in the help modal and in the README table.
    pub keys: &'static str,
    /// The help text.
    pub help: &'static str,
    /// Each chord and what it does.
    pub entries: &'static [(Chord, Action)],
}

use Action as A;
use Preset as P;

/// Every key binding. The Normal rows are also the README key table.
pub static BINDINGS: &[Binding] = &[
    Binding {
        mode: Mode::Any,
        keys: "Ctrl-C",
        help: "Quit, in every mode",
        entries: &[(ctrl('c'), A::Quit)],
    },
    Binding {
        mode: Mode::Normal,
        keys: "Tab / Shift-Tab",
        help: "Cycle focus",
        entries: &[
            (key(KeyCode::Tab), A::FocusNext),
            (key(KeyCode::BackTab), A::FocusPrev),
        ],
    },
    Binding {
        mode: Mode::Normal,
        keys: "p",
        help: "Toggle the left overlay (narrow layout)",
        entries: &[(ch('p'), A::ToggleOverlay)],
    },
    Binding {
        mode: Mode::Normal,
        keys: "↑/↓ k/j, PgUp/PgDn, Home/End",
        help: "Move",
        entries: &[
            (key(KeyCode::Up), A::Up),
            (key(KeyCode::Down), A::Down),
            (ch('k'), A::Up),
            (ch('j'), A::Down),
            (key(KeyCode::PageUp), A::PageUp),
            (key(KeyCode::PageDown), A::PageDown),
            (key(KeyCode::Home), A::Home),
            (key(KeyCode::End), A::End),
        ],
    },
    Binding {
        mode: Mode::Normal,
        keys: "Enter / → / ←",
        help: "Expand or collapse the endpoint group",
        entries: &[
            (key(KeyCode::Enter), A::ToggleGroup),
            (key(KeyCode::Right), A::Expand),
            (key(KeyCode::Left), A::Collapse),
        ],
    },
    Binding {
        mode: Mode::Normal,
        keys: "Space",
        help: "Toggle a provider or capability checkbox",
        entries: &[(ch(' '), A::ToggleCheck)],
    },
    Binding {
        mode: Mode::Normal,
        keys: "a / n (Providers)",
        help: "All / none",
        entries: &[(ch('a'), A::SelectAll), (ch('n'), A::SelectNone)],
    },
    Binding {
        mode: Mode::Normal,
        keys: "e (Targets)",
        help: "Edit the targets",
        entries: &[(ch('e'), A::EditTargets)],
    },
    Binding {
        mode: Mode::Normal,
        keys: "1 / 2 / 3 / 4",
        help: "Preset Quick / Standard / All / Custom",
        entries: &[
            (ch('1'), A::SetPreset(P::Quick)),
            (ch('2'), A::SetPreset(P::Standard)),
            (ch('3'), A::SetPreset(P::All)),
            (ch('4'), A::SetPreset(P::Custom)),
        ],
    },
    Binding {
        mode: Mode::Normal,
        keys: "s",
        help: "Start scan (Enrich without Identify shows the error inline)",
        entries: &[(ch('s'), A::StartScan)],
    },
    Binding {
        mode: Mode::Normal,
        keys: "x",
        help: "Cancel the scan",
        entries: &[(ch('x'), A::CancelScan)],
    },
    Binding {
        mode: Mode::Normal,
        keys: "c",
        help: "Copy the selection as pretty JSON (the only copy key; cached rows are refused)",
        entries: &[(ch('c'), A::Copy)],
    },
    Binding {
        mode: Mode::Normal,
        keys: "/",
        help: "Edit the filter",
        entries: &[(ch('/'), A::EnterFilter)],
    },
    Binding {
        mode: Mode::Normal,
        keys: "w / ?",
        help: "Warnings / help window (↑/↓ PgUp/PgDn scroll)",
        entries: &[(ch('w'), A::ShowWarnings), (ch('?'), A::ShowHelp)],
    },
    Binding {
        mode: Mode::Normal,
        keys: "q",
        help: "Quit (cancels the scan and restores the terminal)",
        entries: &[(ch('q'), A::Quit)],
    },
    // Edit and filter modes: every other key is literal text.
    Binding {
        mode: Mode::EditTargets,
        keys: "Enter",
        help: "Commit the targets",
        entries: &[(key(KeyCode::Enter), A::Commit)],
    },
    Binding {
        mode: Mode::EditTargets,
        keys: "Esc",
        help: "Cancel editing",
        entries: &[(key(KeyCode::Esc), A::Cancel)],
    },
    Binding {
        mode: Mode::EditTargets,
        keys: "Backspace, Delete, ←/→, Home/End",
        help: "Edit the text",
        entries: &[
            (key(KeyCode::Backspace), A::Backspace),
            (key(KeyCode::Delete), A::Delete),
            (key(KeyCode::Left), A::CursorLeft),
            (key(KeyCode::Right), A::CursorRight),
            (key(KeyCode::Home), A::CursorHome),
            (key(KeyCode::End), A::CursorEnd),
        ],
    },
    Binding {
        mode: Mode::Filter,
        keys: "Enter",
        help: "Apply the filter",
        entries: &[(key(KeyCode::Enter), A::Commit)],
    },
    Binding {
        mode: Mode::Filter,
        keys: "Esc",
        help: "Cancel editing",
        entries: &[(key(KeyCode::Esc), A::Cancel)],
    },
    Binding {
        mode: Mode::Filter,
        keys: "Backspace, Delete, ←/→, Home/End",
        help: "Edit the text",
        entries: &[
            (key(KeyCode::Backspace), A::Backspace),
            (key(KeyCode::Delete), A::Delete),
            (key(KeyCode::Left), A::CursorLeft),
            (key(KeyCode::Right), A::CursorRight),
            (key(KeyCode::Home), A::CursorHome),
            (key(KeyCode::End), A::CursorEnd),
        ],
    },
    Binding {
        mode: Mode::Modal,
        keys: "↑/↓ k/j, PgUp/PgDn, Home/End",
        help: "Scroll the modal",
        entries: &[
            (key(KeyCode::Up), A::Up),
            (key(KeyCode::Down), A::Down),
            (ch('k'), A::Up),
            (ch('j'), A::Down),
            (key(KeyCode::PageUp), A::PageUp),
            (key(KeyCode::PageDown), A::PageDown),
            (key(KeyCode::Home), A::Home),
            (key(KeyCode::End), A::End),
        ],
    },
    Binding {
        mode: Mode::Modal,
        keys: "Esc, q, Enter, ?, w",
        help: "Close the modal",
        entries: &[
            (key(KeyCode::Esc), A::CloseModal),
            (ch('q'), A::CloseModal),
            (key(KeyCode::Enter), A::CloseModal),
            (ch('?'), A::CloseModal),
            (ch('w'), A::CloseModal),
        ],
    },
    // The approval viewer (B3): Esc goes back to the prompt, never a deny. The answer keys (o t s n x) are
    // the prompt's own and arrive as `Insert`; they are not rows here (PU-M2).
    Binding {
        mode: Mode::AskDetails,
        keys: "↑/↓ k/j, PgUp/PgDn, Home/End",
        help: "Scroll the details",
        entries: &[
            (key(KeyCode::Up), A::Up),
            (key(KeyCode::Down), A::Down),
            (ch('k'), A::Up),
            (ch('j'), A::Down),
            (key(KeyCode::PageUp), A::PageUp),
            (key(KeyCode::PageDown), A::PageDown),
            (key(KeyCode::Home), A::Home),
            (key(KeyCode::End), A::End),
        ],
    },
    Binding {
        mode: Mode::AskDetails,
        keys: "Esc",
        help: "Back to the prompt, which is still waiting",
        entries: &[(key(KeyCode::Esc), A::CloseModal)],
    },
    // The allowed folders (B4): plain letters are commands here, never text (Δ7, PU-M2).
    Binding {
        mode: Mode::Dirs,
        keys: "↑/↓ k/j",
        help: "Select a folder",
        entries: &[
            (key(KeyCode::Up), A::Up),
            (key(KeyCode::Down), A::Down),
            (ch('k'), A::Up),
            (ch('j'), A::Down),
        ],
    },
    Binding {
        mode: Mode::Dirs,
        keys: "d",
        help: "Remove the selected folder (staged until s)",
        entries: &[(ch('d'), A::DirsRemove)],
    },
    Binding {
        mode: Mode::Dirs,
        keys: "m",
        help: "Switch the selected folder between read and read+write (staged until s)",
        entries: &[(ch('m'), A::DirsMode)],
    },
    Binding {
        mode: Mode::Dirs,
        keys: "s",
        help: "Apply the staged changes (a second s confirms what else would be removed)",
        entries: &[(ch('s'), A::DirsApply)],
    },
    Binding {
        mode: Mode::Dirs,
        keys: "y, n",
        help: "Answer the question that is open",
        entries: &[(ch('y'), A::DirsYes), (ch('n'), A::Cancel)],
    },
    Binding {
        mode: Mode::Dirs,
        keys: "Esc",
        help: "Close (asks first when changes are staged)",
        entries: &[(key(KeyCode::Esc), A::CloseModal)],
    },
    // Chat (D58): plain keys are text. No function keys, and no Ctrl or Alt letter that readline binds.
    Binding {
        mode: Mode::Chat,
        keys: "Enter",
        help: "Send the message",
        entries: &[(key(KeyCode::Enter), A::ChatSend)],
    },
    Binding {
        mode: Mode::Chat,
        keys: "Esc",
        help: "Stop the reply (does nothing when idle)",
        entries: &[(key(KeyCode::Esc), A::ChatStop)],
    },
    Binding {
        mode: Mode::Chat,
        keys: "Ctrl-D",
        help: "Close the chat on an empty input (the transcript is kept); otherwise delete a character",
        entries: &[(ctrl('d'), A::ChatClose)],
    },
    Binding {
        mode: Mode::Chat,
        keys: "Alt-S",
        help: "Show or hide the reasoning",
        entries: &[(alt('s'), A::ChatReasoning)],
    },
    Binding {
        mode: Mode::Chat,
        keys: "Alt-A",
        help: "Retry the last message",
        entries: &[(alt('a'), A::ChatRetry)],
    },
    Binding {
        mode: Mode::Chat,
        keys: "Alt-X",
        help: "New conversation (asks first)",
        entries: &[(alt('x'), A::ChatNew)],
    },
    Binding {
        mode: Mode::Chat,
        keys: "Alt-H",
        help: "This help",
        entries: &[(alt('h'), A::ChatHelp)],
    },
    Binding {
        mode: Mode::Chat,
        keys: "Alt-W",
        help: "The folders the model may use (/dirs)",
        entries: &[(alt('w'), A::ChatDirs)],
    },
    Binding {
        mode: Mode::Chat,
        keys: "PgUp/PgDn, End",
        help: "Scroll the transcript; End follows the newest text",
        entries: &[
            (key(KeyCode::PageUp), A::PageUp),
            (key(KeyCode::PageDown), A::PageDown),
            (key(KeyCode::End), A::End),
        ],
    },
    Binding {
        mode: Mode::Chat,
        keys: "Backspace, Delete, ←/→, Home",
        help: "Edit the message",
        entries: &[
            (key(KeyCode::Backspace), A::Backspace),
            (key(KeyCode::Delete), A::Delete),
            (key(KeyCode::Left), A::CursorLeft),
            (key(KeyCode::Right), A::CursorRight),
            (key(KeyCode::Home), A::CursorHome),
        ],
    },
];

/// A key reduced to what the table compares: Shift is ignored on character keys, where it only
/// changes the character (and some terminals report it for `?`).
fn normalise(event: &KeyEvent) -> Chord {
    let mods = match event.code {
        KeyCode::Char(_) | KeyCode::BackTab => event.modifiers - KeyModifiers::SHIFT,
        _ => event.modifiers,
    };
    // Alt-S and Alt-s are one chord: terminals report the shifted letter when Caps Lock is on.
    let code = match event.code {
        KeyCode::Char(c) if mods == KeyModifiers::ALT => KeyCode::Char(c.to_ascii_lowercase()),
        other => other,
    };
    Chord { code, mods }
}

fn lookup(mode: Mode, chord: Chord) -> Option<Action> {
    BINDINGS
        .iter()
        .filter(|b| b.mode == mode)
        .flat_map(|b| b.entries.iter())
        .find(|(c, _)| *c == chord)
        .map(|(_, action)| *action)
}

/// Whether a character key with these modifiers is typed text. Shift is already removed by
/// [`normalise`]. Windows reports AltGr as Control+Alt, and the characters typed with it are text.
fn is_text_modifiers(mods: KeyModifiers) -> bool {
    mods.is_empty() || mods == (KeyModifiers::CONTROL | KeyModifiers::ALT)
}

/// Maps a key event to an action in `mode`.
///
/// Only `KeyEventKind::Press` counts, so Release and Repeat events (Windows, and terminals with the
/// kitty keyboard protocol) never act twice (UX H-5). Ctrl-C quits in every mode. In the edit and
/// filter modes every other plain character is literal text, so `q`, `s` and `x` insert themselves.
#[must_use]
pub fn dispatch(mode: Mode, event: &KeyEvent) -> Option<Action> {
    if event.kind != KeyEventKind::Press {
        return None;
    }
    let chord = normalise(event);
    if let Some(action) = lookup(Mode::Any, chord) {
        return Some(action);
    }
    if let Some(action) = lookup(mode, chord) {
        return Some(action);
    }
    match (mode, chord.code) {
        (Mode::EditTargets | Mode::Filter | Mode::Chat | Mode::AskDetails, KeyCode::Char(c))
            if is_text_modifiers(chord.mods) && !c.is_control() =>
        {
            Some(Action::Insert(c))
        }
        _ => None,
    }
}

/// The mode after `action` was taken in `mode`.
///
/// `ChatClose` is bound to Ctrl-D whatever the input holds, so the chat state decides whether it closed
/// (empty input) or deleted a character; the caller applies the `Chat` to `Normal` step only when it closed.
#[must_use]
pub fn next_mode(mode: Mode, action: Action) -> Mode {
    match (mode, action) {
        (Mode::Normal, A::EditTargets) => Mode::EditTargets,
        (Mode::Normal, A::EnterFilter) => Mode::Filter,
        (Mode::Normal, A::ShowHelp | A::ShowWarnings) => Mode::Modal,
        (Mode::EditTargets | Mode::Filter, A::Commit | A::Cancel) => Mode::Normal,
        (Mode::Modal, A::CloseModal) => Mode::Normal,
        // The viewer sits over a chat that has an open prompt: Esc goes back to it.
        (Mode::AskDetails, A::CloseModal) => Mode::Chat,
        (Mode::Normal, A::OpenChat) => Mode::Chat,
        (Mode::Chat, A::ChatClose) => Mode::Normal,
        (Mode::Chat, A::ChatHelp) => Mode::Modal,
        (Mode::Chat, A::ChatDirs) => Mode::Dirs,
        // Esc with changes staged asks first; the app keeps the modal open then (a state the keymap cannot see).
        (Mode::Dirs, A::CloseModal) => Mode::Chat,
        (mode, _) => mode,
    }
}

/// The rows the help modal shows for `mode`, then the global ones.
pub fn help_rows(mode: Mode) -> impl Iterator<Item = &'static Binding> {
    BINDINGS
        .iter()
        .filter(move |b| b.mode == mode || b.mode == Mode::Any)
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::fs;
    use std::path::Path;

    use crossterm::event::KeyEventState;

    use super::*;

    fn press(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    fn with_kind(code: KeyCode, kind: KeyEventKind) -> KeyEvent {
        KeyEvent {
            code,
            modifiers: KeyModifiers::NONE,
            kind,
            state: KeyEventState::NONE,
        }
    }

    const MODES: [Mode; 7] = [
        Mode::Normal,
        Mode::EditTargets,
        Mode::Filter,
        Mode::Modal,
        Mode::Chat,
        Mode::AskDetails,
        Mode::Dirs,
    ];

    fn alt_key(c: char, extra: KeyModifiers) -> KeyEvent {
        KeyEvent::new(KeyCode::Char(c), KeyModifiers::ALT | extra)
    }

    /// Letters readline binds with Ctrl or Alt (D58). No chat binding may use them, except Ctrl-D, which
    /// keeps its readline meaning, and the four Alt letters the TRD chose because readline leaves them free.
    const READLINE_CTRL: &str = "abefghklnoprstuvwxyz_";
    const READLINE_ALT: &str = "bcdfgilnoprtuy";

    #[test]
    fn chat_dispatch_table() {
        use Action::*;
        let chat = |event: KeyEvent| dispatch(Mode::Chat, &event);
        let cases: Vec<(KeyEvent, Option<Action>)> = vec![
            (press(KeyCode::Enter), Some(ChatSend)),
            (press(KeyCode::Esc), Some(ChatStop)),
            (
                KeyEvent::new(KeyCode::Char('d'), KeyModifiers::CONTROL),
                Some(ChatClose),
            ),
            (alt_key('s', KeyModifiers::NONE), Some(ChatReasoning)),
            (alt_key('a', KeyModifiers::NONE), Some(ChatRetry)),
            (alt_key('x', KeyModifiers::NONE), Some(ChatNew)),
            (alt_key('h', KeyModifiers::NONE), Some(ChatHelp)),
            // Shift makes no difference (and neither does Caps Lock reporting a capital).
            (alt_key('s', KeyModifiers::SHIFT), Some(ChatReasoning)),
            (alt_key('S', KeyModifiers::NONE), Some(ChatReasoning)),
            (alt_key('H', KeyModifiers::SHIFT), Some(ChatHelp)),
            // Plain letters and the Normal-mode command keys are text.
            (press(KeyCode::Char('s')), Some(Insert('s'))),
            (press(KeyCode::Char('a')), Some(Insert('a'))),
            (press(KeyCode::Char('x')), Some(Insert('x'))),
            (press(KeyCode::Char('h')), Some(Insert('h'))),
            (press(KeyCode::Char('?')), Some(Insert('?'))),
            (press(KeyCode::Char('q')), Some(Insert('q'))),
            (press(KeyCode::Char('/')), Some(Insert('/'))),
            (press(KeyCode::Char(' ')), Some(Insert(' '))),
            (
                KeyEvent::new(KeyCode::Char('S'), KeyModifiers::SHIFT),
                Some(Insert('S')),
            ),
            // AltGr is Ctrl+Alt on Windows: text, never a command, and the letter keeps its case.
            (alt_key('s', KeyModifiers::CONTROL), Some(Insert('s'))),
            (alt_key('S', KeyModifiers::CONTROL), Some(Insert('S'))),
            // An Alt letter that is not bound does nothing (macOS types a symbol instead, which is text).
            (alt_key('z', KeyModifiers::NONE), None),
            // Ctrl letters other than Ctrl-D and Ctrl-C do nothing.
            (
                KeyEvent::new(KeyCode::Char('a'), KeyModifiers::CONTROL),
                None,
            ),
            (
                KeyEvent::new(KeyCode::Char('n'), KeyModifiers::CONTROL),
                None,
            ),
            (press(KeyCode::PageUp), Some(PageUp)),
            (press(KeyCode::PageDown), Some(PageDown)),
            (press(KeyCode::End), Some(End)),
            (press(KeyCode::Home), Some(CursorHome)),
            (press(KeyCode::Left), Some(CursorLeft)),
            (press(KeyCode::Right), Some(CursorRight)),
            (press(KeyCode::Backspace), Some(Backspace)),
            (press(KeyCode::Delete), Some(Delete)),
            (press(KeyCode::Tab), None),
            (press(KeyCode::F(1)), None),
            (press(KeyCode::Char('\u{1b}')), None),
        ];
        for (event, expected) in cases {
            assert_eq!(chat(event), expected, "{event:?}");
        }
        for kind in [KeyEventKind::Release, KeyEventKind::Repeat] {
            for code in [KeyCode::Enter, KeyCode::Esc, KeyCode::Char('s')] {
                assert_eq!(dispatch(Mode::Chat, &with_kind(code, kind)), None);
            }
            let released_alt = KeyEvent {
                kind,
                ..alt_key('s', KeyModifiers::NONE)
            };
            assert_eq!(dispatch(Mode::Chat, &released_alt), None);
        }
    }

    #[test]
    fn chat_mode_transitions() {
        use Action::*;
        assert_eq!(next_mode(Mode::Normal, OpenChat), Mode::Chat);
        assert_eq!(next_mode(Mode::Chat, ChatClose), Mode::Normal);
        assert_eq!(next_mode(Mode::Chat, ChatHelp), Mode::Modal);
        assert_eq!(next_mode(Mode::Modal, CloseModal), Mode::Normal);
        for action in [
            ChatSend,
            ChatStop,
            ChatReasoning,
            ChatRetry,
            ChatNew,
            Insert('a'),
        ] {
            assert_eq!(next_mode(Mode::Chat, action), Mode::Chat, "{action:?}");
        }
        // The chat actions do nothing outside the chat.
        for mode in [
            Mode::Normal,
            Mode::EditTargets,
            Mode::Filter,
            Mode::Modal,
            Mode::AskDetails,
        ] {
            for action in [ChatSend, ChatStop, ChatClose, ChatHelp] {
                assert_eq!(next_mode(mode, action), mode, "{mode:?} {action:?}");
            }
        }
    }

    #[test]
    fn no_function_key_is_bound_in_any_mode() {
        for (chord, _) in BINDINGS.iter().flat_map(|b| b.entries) {
            assert!(!matches!(chord.code, KeyCode::F(_)), "{chord:?}");
        }
    }

    #[test]
    fn no_chat_binding_uses_a_readline_letter() {
        let chat_chords = BINDINGS
            .iter()
            .filter(|b| b.mode == Mode::Chat)
            .flat_map(|b| b.entries.iter().map(|(c, _)| *c));
        for chord in chat_chords {
            let KeyCode::Char(c) = chord.code else {
                continue;
            };
            if chord.mods == KeyModifiers::CONTROL {
                assert!(
                    c == 'd' || !READLINE_CTRL.contains(c),
                    "Ctrl-{c} is bound in readline"
                );
            }
            if chord.mods == KeyModifiers::ALT {
                assert!(!READLINE_ALT.contains(c), "Alt-{c} is bound in readline");
            }
        }
    }

    #[test]
    fn chat_bindings_are_exactly_the_documented_ones() {
        let keys: Vec<_> = BINDINGS
            .iter()
            .filter(|b| b.mode == Mode::Chat)
            .map(|b| b.keys)
            .collect();
        for expected in [
            "Enter",
            "Esc",
            "Ctrl-D",
            "Alt-S",
            "Alt-A",
            "Alt-X",
            "Alt-H",
            "PgUp/PgDn, End",
        ] {
            assert!(keys.contains(&expected), "{expected} is missing: {keys:?}");
        }
        // Every row has help text and shows in the help modal.
        assert!(
            BINDINGS
                .iter()
                .filter(|b| b.mode == Mode::Chat)
                .all(|b| !b.help.is_empty())
        );
        assert!(help_rows(Mode::Chat).any(|b| b.keys == "Alt-H"));
        assert!(help_rows(Mode::Chat).any(|b| b.keys == "Ctrl-C"));
    }

    #[test]
    fn viewer_bindings_are_exactly_the_documented_ones() {
        let keys: Vec<_> = BINDINGS
            .iter()
            .filter(|b| b.mode == Mode::AskDetails)
            .map(|b| b.keys)
            .collect();
        assert_eq!(keys, ["↑/↓ k/j, PgUp/PgDn, Home/End", "Esc"]);
        assert!(
            BINDINGS
                .iter()
                .filter(|b| b.mode == Mode::AskDetails)
                .all(|b| !b.help.is_empty())
        );
        // No answer letter is a row: they are the prompt's keys (PU-M2).
        for c in ['o', 't', 's', 'a', 'n', 'x', 'y', 'v'] {
            let event = press(KeyCode::Char(c));
            assert_eq!(
                dispatch(Mode::AskDetails, &event),
                Some(Action::Insert(c)),
                "{c}"
            );
        }
    }

    #[test]
    fn no_key_is_bound_twice_in_a_mode() {
        for mode in MODES.into_iter().chain([Mode::Any]) {
            let mut seen = HashSet::new();
            for (chord, _) in BINDINGS
                .iter()
                .filter(|b| b.mode == mode)
                .flat_map(|b| b.entries)
            {
                assert!(
                    seen.insert((format!("{:?}", chord.code), chord.mods.bits())),
                    "{chord:?} is bound twice in {mode:?}"
                );
            }
        }
    }

    #[test]
    fn global_keys_never_collide_with_a_mode_key() {
        let any: Vec<_> = BINDINGS
            .iter()
            .filter(|b| b.mode == Mode::Any)
            .flat_map(|b| b.entries.iter().map(|(c, _)| *c))
            .collect();
        for binding in BINDINGS.iter().filter(|b| b.mode != Mode::Any) {
            for (chord, _) in binding.entries {
                assert!(!any.contains(chord), "{chord:?} shadows a global key");
            }
        }
    }

    /// (mode, key) -> (action, new mode).
    #[test]
    fn dispatch_table() {
        use Action::*;
        let shift = |c: char| KeyEvent::new(KeyCode::Char(c), KeyModifiers::SHIFT);
        let cases: Vec<(Mode, KeyEvent, Option<Action>, Mode)> = vec![
            (
                Mode::Normal,
                press(KeyCode::Char('q')),
                Some(Quit),
                Mode::Normal,
            ),
            (
                Mode::Normal,
                press(KeyCode::Char('s')),
                Some(StartScan),
                Mode::Normal,
            ),
            (
                Mode::Normal,
                press(KeyCode::Char('x')),
                Some(CancelScan),
                Mode::Normal,
            ),
            (
                Mode::Normal,
                press(KeyCode::Char('e')),
                Some(EditTargets),
                Mode::EditTargets,
            ),
            (
                Mode::Normal,
                press(KeyCode::Char('/')),
                Some(EnterFilter),
                Mode::Filter,
            ),
            (
                Mode::Normal,
                press(KeyCode::Char('?')),
                Some(ShowHelp),
                Mode::Modal,
            ),
            (Mode::Normal, shift('?'), Some(ShowHelp), Mode::Modal),
            (
                Mode::Normal,
                press(KeyCode::Char('w')),
                Some(ShowWarnings),
                Mode::Modal,
            ),
            (
                Mode::Normal,
                press(KeyCode::Tab),
                Some(FocusNext),
                Mode::Normal,
            ),
            (
                Mode::Normal,
                press(KeyCode::BackTab),
                Some(FocusPrev),
                Mode::Normal,
            ),
            (Mode::Normal, shift('\t'), None, Mode::Normal),
            (
                Mode::Normal,
                press(KeyCode::Char('3')),
                Some(SetPreset(Preset::All)),
                Mode::Normal,
            ),
            (Mode::Normal, press(KeyCode::Char('z')), None, Mode::Normal),
            // In edit and filter modes q, s and x are literal; Esc cancels; Enter commits.
            (
                Mode::EditTargets,
                press(KeyCode::Char('q')),
                Some(Insert('q')),
                Mode::EditTargets,
            ),
            (
                Mode::EditTargets,
                press(KeyCode::Char('s')),
                Some(Insert('s')),
                Mode::EditTargets,
            ),
            (
                Mode::EditTargets,
                press(KeyCode::Char('x')),
                Some(Insert('x')),
                Mode::EditTargets,
            ),
            (
                Mode::EditTargets,
                shift('A'),
                Some(Insert('A')),
                Mode::EditTargets,
            ),
            (
                Mode::EditTargets,
                press(KeyCode::Esc),
                Some(Cancel),
                Mode::Normal,
            ),
            (
                Mode::EditTargets,
                press(KeyCode::Enter),
                Some(Commit),
                Mode::Normal,
            ),
            (
                Mode::Filter,
                press(KeyCode::Char('q')),
                Some(Insert('q')),
                Mode::Filter,
            ),
            (
                Mode::Filter,
                press(KeyCode::Char('s')),
                Some(Insert('s')),
                Mode::Filter,
            ),
            (
                Mode::Filter,
                press(KeyCode::Char('x')),
                Some(Insert('x')),
                Mode::Filter,
            ),
            (
                Mode::Filter,
                press(KeyCode::Esc),
                Some(Cancel),
                Mode::Normal,
            ),
            (
                Mode::Filter,
                press(KeyCode::Enter),
                Some(Commit),
                Mode::Normal,
            ),
            (
                Mode::Filter,
                press(KeyCode::Backspace),
                Some(Backspace),
                Mode::Filter,
            ),
            // A modal closes on Esc or q.
            (
                Mode::Modal,
                press(KeyCode::Esc),
                Some(CloseModal),
                Mode::Normal,
            ),
            (
                Mode::Modal,
                press(KeyCode::Char('q')),
                Some(CloseModal),
                Mode::Normal,
            ),
            (Mode::Modal, press(KeyCode::Char('s')), None, Mode::Modal),
            // A modal scrolls and stays open.
            (Mode::Modal, press(KeyCode::Down), Some(Down), Mode::Modal),
            (
                Mode::Modal,
                press(KeyCode::Char('k')),
                Some(Up),
                Mode::Modal,
            ),
            (
                Mode::Modal,
                press(KeyCode::PageUp),
                Some(PageUp),
                Mode::Modal,
            ),
            (
                Mode::Modal,
                press(KeyCode::PageDown),
                Some(PageDown),
                Mode::Modal,
            ),
            (Mode::Modal, press(KeyCode::Home), Some(Home), Mode::Modal),
            (Mode::Modal, press(KeyCode::End), Some(End), Mode::Modal),
            // The approval viewer: Esc goes back to the chat (never a deny); it scrolls; letters are the
            // prompt's answer keys, so they arrive as `Insert` and the mode does not change.
            (
                Mode::AskDetails,
                press(KeyCode::Esc),
                Some(CloseModal),
                Mode::Chat,
            ),
            (
                Mode::AskDetails,
                press(KeyCode::Down),
                Some(Down),
                Mode::AskDetails,
            ),
            (
                Mode::AskDetails,
                press(KeyCode::Char('j')),
                Some(Down),
                Mode::AskDetails,
            ),
            (
                Mode::AskDetails,
                press(KeyCode::PageUp),
                Some(PageUp),
                Mode::AskDetails,
            ),
            (
                Mode::AskDetails,
                press(KeyCode::Home),
                Some(Home),
                Mode::AskDetails,
            ),
            (
                Mode::AskDetails,
                press(KeyCode::End),
                Some(End),
                Mode::AskDetails,
            ),
            (
                Mode::AskDetails,
                press(KeyCode::Char('o')),
                Some(Insert('o')),
                Mode::AskDetails,
            ),
            (
                Mode::AskDetails,
                press(KeyCode::Char('x')),
                Some(Insert('x')),
                Mode::AskDetails,
            ),
            // Enter is not an answer in the viewer, and Alt-H is not bound there.
            (
                Mode::AskDetails,
                press(KeyCode::Enter),
                None,
                Mode::AskDetails,
            ),
            (
                Mode::AskDetails,
                KeyEvent::new(KeyCode::Char('h'), KeyModifiers::ALT),
                None,
                Mode::AskDetails,
            ),
        ];
        for (mode, event, want_action, want_mode) in cases {
            let got = dispatch(mode, &event);
            assert_eq!(got, want_action, "{mode:?} {event:?}");
            let next = got.map_or(mode, |a| next_mode(mode, a));
            assert_eq!(next, want_mode, "{mode:?} {event:?}");
        }
    }

    #[test]
    fn ctrl_c_quits_in_every_mode() {
        let event = KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL);
        for mode in MODES {
            assert_eq!(dispatch(mode, &event), Some(Action::Quit), "{mode:?}");
        }
        // Plain `c` is not Ctrl-C: it copies in Normal and is text in the edit modes.
        assert_eq!(
            dispatch(Mode::Normal, &press(KeyCode::Char('c'))),
            Some(Action::Copy)
        );
        assert_eq!(
            dispatch(Mode::Filter, &press(KeyCode::Char('c'))),
            Some(Action::Insert('c'))
        );
    }

    #[test]
    fn control_and_alt_chords_are_not_text() {
        for mods in [KeyModifiers::CONTROL, KeyModifiers::ALT] {
            let event = KeyEvent::new(KeyCode::Char('a'), mods);
            assert_eq!(dispatch(Mode::Filter, &event), None, "{mods:?}");
        }
    }

    /// Review S29 finding 3: AltGr arrives as Control+Alt on Windows.
    #[test]
    fn altgr_characters_are_text() {
        let altgr = KeyModifiers::CONTROL | KeyModifiers::ALT;
        let event = KeyEvent::new(KeyCode::Char('@'), altgr);
        assert_eq!(
            dispatch(Mode::EditTargets, &event),
            Some(Action::Insert('@'))
        );
        assert_eq!(dispatch(Mode::Filter, &event), Some(Action::Insert('@')));
        // Ctrl-Alt-C is not Ctrl-C, and nothing is bound to it in Normal mode.
        let ctrl_alt_c = KeyEvent::new(KeyCode::Char('c'), altgr);
        assert_eq!(dispatch(Mode::Normal, &ctrl_alt_c), None);
    }

    #[test]
    fn press_release_and_repeat_produce_one_action() {
        for mode in MODES {
            // Esc does nothing in Normal mode, so use `q` there.
            let code = if mode == Mode::Normal {
                KeyCode::Char('q')
            } else {
                KeyCode::Esc
            };
            let mut actions = 0;
            for kind in [
                KeyEventKind::Press,
                KeyEventKind::Release,
                KeyEventKind::Repeat,
            ] {
                if dispatch(mode, &with_kind(code, kind)).is_some() {
                    actions += 1;
                }
            }
            assert_eq!(actions, 1, "{mode:?}");
        }
        for kind in [KeyEventKind::Release, KeyEventKind::Repeat] {
            let ctrl_c = KeyEvent {
                code: KeyCode::Char('c'),
                modifiers: KeyModifiers::CONTROL,
                kind,
                state: KeyEventState::NONE,
            };
            assert_eq!(dispatch(Mode::Normal, &ctrl_c), None, "{kind:?}");
        }
    }

    #[test]
    fn help_rows_include_the_global_keys() {
        assert!(help_rows(Mode::Filter).any(|b| b.keys == "Ctrl-C"));
        assert!(help_rows(Mode::Normal).any(|b| b.keys == "q"));
        assert!(!help_rows(Mode::Normal).any(|b| b.keys == "Backspace, Delete, ←/→, Home/End"));
    }

    /// The README's key table under `heading`, read from the file next to Cargo.toml, matches the rows
    /// of `mode`.
    fn assert_readme_table_matches(heading: &str, mode: Mode) {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("README.md");
        let readme = fs::read_to_string(&path).expect("README.md");
        let table: Vec<(String, String)> = readme
            .lines()
            .skip_while(|l| l.trim() != heading)
            .skip(1)
            .take_while(|l| !l.starts_with('#'))
            .filter(|l| l.starts_with('|'))
            .skip(2) // header and separator
            .filter_map(|l| {
                let cells: Vec<&str> = l.trim().trim_matches('|').split(" | ").collect();
                match cells.as_slice() {
                    [keys, help] => Some(((*keys).trim().to_owned(), (*help).trim().to_owned())),
                    _ => None,
                }
            })
            .collect();
        let keymap: Vec<(String, String)> = BINDINGS
            .iter()
            .filter(|b| b.mode == mode)
            .map(|b| (b.keys.to_owned(), b.help.to_owned()))
            .collect();
        assert!(
            !table.is_empty(),
            "no key table under {heading} in README.md"
        );
        assert_eq!(table, keymap);
    }

    #[test]
    fn the_readme_key_table_matches_the_normal_mode_keymap() {
        assert_readme_table_matches("### Normal mode", Mode::Normal);
    }

    #[test]
    fn the_readme_chat_table_matches_the_chat_keymap() {
        assert_readme_table_matches("### Chat mode", Mode::Chat);
    }

    #[test]
    fn the_readme_dirs_table_matches_the_dirs_keymap() {
        assert_readme_table_matches("### /dirs modal", Mode::Dirs);
    }
}
