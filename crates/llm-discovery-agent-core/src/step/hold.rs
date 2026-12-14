//! The whitespace hold (D25.8): leading whitespace-only deltas are held until real text arrives.

/// Holds the start of a reply's text until it has something other than whitespace.
#[derive(Debug, Default, Clone)]
pub(crate) struct WhitespaceHold {
    held: String,
    released: bool,
}

impl WhitespaceHold {
    /// A hold at the start of a reply.
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Takes one text delta. Returns what can be shown now; the held whitespace goes out in front of the
    /// first real text.
    pub(crate) fn feed(&mut self, text: String) -> Option<String> {
        if self.released {
            return (!text.is_empty()).then_some(text);
        }
        self.held.push_str(&text);
        if self.held.trim().is_empty() {
            return None;
        }
        self.released = true;
        Some(std::mem::take(&mut self.held))
    }

    /// Forgets what is held: a reply that ended with only whitespace shows nothing.
    pub(crate) fn finish(&mut self) {
        self.held.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whitespace_only_deltas_are_held_until_text_arrives() {
        let mut hold = WhitespaceHold::new();
        assert_eq!(hold.feed("  ".into()), None);
        assert_eq!(hold.feed("\n".into()), None);
        assert_eq!(hold.feed("Hi".into()), Some("  \nHi".into()));
        assert_eq!(hold.feed(" there".into()), Some(" there".into()));
        assert_eq!(hold.feed(String::new()), None);
    }

    #[test]
    fn a_reply_of_only_whitespace_shows_nothing() {
        let mut hold = WhitespaceHold::new();
        assert_eq!(hold.feed("   ".into()), None);
        hold.finish();
        assert_eq!(hold.feed("x".into()), Some("x".into()));
    }
}
