//! A single-line text field for the targets and filter edit modes.

use crate::keymap::Action;

/// Text with a cursor counted in characters.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TextInput {
    text: String,
    cursor: usize,
}

impl TextInput {
    /// A field holding `text`, with the cursor at the end.
    #[must_use]
    pub fn new(text: &str) -> Self {
        Self {
            text: text.to_owned(),
            cursor: text.chars().count(),
        }
    }

    /// The text.
    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }

    /// The cursor position in characters.
    #[must_use]
    pub fn cursor(&self) -> usize {
        self.cursor
    }

    fn byte_at(&self, chars: usize) -> usize {
        self.text
            .char_indices()
            .nth(chars)
            .map_or(self.text.len(), |(i, _)| i)
    }

    fn len(&self) -> usize {
        self.text.chars().count()
    }

    /// Applies an editing action. Returns `false` for actions that are not editing.
    pub fn apply(&mut self, action: Action) -> bool {
        match action {
            Action::Insert(c) => {
                let at = self.byte_at(self.cursor);
                self.text.insert(at, c);
                self.cursor += 1;
            }
            Action::Backspace => {
                if self.cursor > 0 {
                    self.cursor -= 1;
                    let at = self.byte_at(self.cursor);
                    self.text.remove(at);
                }
            }
            Action::Delete => {
                if self.cursor < self.len() {
                    let at = self.byte_at(self.cursor);
                    self.text.remove(at);
                }
            }
            Action::CursorLeft => self.cursor = self.cursor.saturating_sub(1),
            Action::CursorRight => self.cursor = (self.cursor + 1).min(self.len()),
            Action::CursorHome => self.cursor = 0,
            Action::CursorEnd => self.cursor = self.len(),
            _ => return false,
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn typing_and_editing_in_the_middle_with_multibyte_characters() {
        let mut t = TextInput::new("gpu");
        for a in [
            Action::Insert('é'),
            Action::CursorLeft,
            Action::CursorLeft,
            Action::Insert('-'),
        ] {
            assert!(t.apply(a));
        }
        assert_eq!((t.text(), t.cursor()), ("gp-ué", 3));
        t.apply(Action::Backspace);
        t.apply(Action::Delete);
        assert_eq!((t.text(), t.cursor()), ("gpé", 2));
        t.apply(Action::CursorHome);
        t.apply(Action::Backspace);
        t.apply(Action::CursorEnd);
        assert_eq!(t.cursor(), 3);
        t.apply(Action::Delete);
        t.apply(Action::CursorRight);
        assert_eq!((t.text(), t.cursor()), ("gpé", 3));
    }

    #[test]
    fn non_editing_actions_are_not_consumed() {
        let mut t = TextInput::new("x");
        assert!(!t.apply(Action::Quit));
        assert_eq!(t.text(), "x");
    }
}
