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
    /// Insert a literal character (edit and filter modes only; not in the table).
    Insert(char),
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
];

/// A key reduced to what the table compares: Shift is ignored on character keys, where it only
/// changes the character (and some terminals report it for `?`).
fn normalise(event: &KeyEvent) -> Chord {
    let mods = match event.code {
        KeyCode::Char(_) | KeyCode::BackTab => event.modifiers - KeyModifiers::SHIFT,
        _ => event.modifiers,
    };
    Chord {
        code: event.code,
        mods,
    }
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
        (Mode::EditTargets | Mode::Filter, KeyCode::Char(c))
            if is_text_modifiers(chord.mods) && !c.is_control() =>
        {
            Some(Action::Insert(c))
        }
        _ => None,
    }
}

/// The mode after `action` was taken in `mode`.
#[must_use]
pub fn next_mode(mode: Mode, action: Action) -> Mode {
    match (mode, action) {
        (Mode::Normal, A::EditTargets) => Mode::EditTargets,
        (Mode::Normal, A::EnterFilter) => Mode::Filter,
        (Mode::Normal, A::ShowHelp | A::ShowWarnings) => Mode::Modal,
        (Mode::EditTargets | Mode::Filter, A::Commit | A::Cancel) => Mode::Normal,
        (Mode::Modal, A::CloseModal) => Mode::Normal,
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

    const MODES: [Mode; 4] = [Mode::Normal, Mode::EditTargets, Mode::Filter, Mode::Modal];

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

    /// The README's key table, read from the file next to Cargo.toml, matches the Normal rows.
    #[test]
    fn the_readme_key_table_matches_the_normal_mode_keymap() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("README.md");
        let readme = fs::read_to_string(&path).expect("README.md");
        let table: Vec<(String, String)> = readme
            .lines()
            .skip_while(|l| l.trim() != "### Normal mode")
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
            .filter(|b| b.mode == Mode::Normal)
            .map(|b| (b.keys.to_owned(), b.help.to_owned()))
            .collect();
        assert!(!table.is_empty(), "no key table found in README.md");
        assert_eq!(table, keymap);
    }
}
