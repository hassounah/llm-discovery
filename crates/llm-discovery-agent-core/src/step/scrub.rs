//! Scrubbing across stream deltas (D55, D104): a secret split over two or three deltas must not reach an event.
//! Each stream (text, reasoning, each tool call's arguments) keeps the tail that could still turn into a
//! match, scrubs what can no longer change and sends only that.

use std::collections::BTreeMap;

use crate::redact::Redactor;

/// One stream's pending tail.
#[derive(Debug, Default)]
pub(crate) struct DeltaScrubber {
    pending: String,
}

impl DeltaScrubber {
    /// Adds `text` and returns what is now safe to send (possibly nothing).
    pub(crate) fn feed(&mut self, redactor: &Redactor, text: &str) -> String {
        self.pending.push_str(text);
        let hold = redactor.hold_from(&self.pending);
        let out = redactor.scrub(&self.pending[..hold]).into_owned();
        self.pending.drain(..hold);
        out
    }

    /// The end of the stream: scrubs and returns everything that was held.
    pub(crate) fn finish(&mut self, redactor: &Redactor) -> String {
        let out = redactor.scrub(&self.pending).into_owned();
        self.pending.clear();
        out
    }
}

/// The scrubbers of one attempt. With `enabled` off nothing is held back and nothing is scrubbed.
#[derive(Debug)]
pub(crate) struct Scrubs {
    enabled: bool,
    pub(crate) text: DeltaScrubber,
    pub(crate) reasoning: DeltaScrubber,
    calls: BTreeMap<usize, DeltaScrubber>,
}

impl Scrubs {
    pub(crate) fn new(enabled: bool) -> Self {
        Self {
            enabled,
            text: DeltaScrubber::default(),
            reasoning: DeltaScrubber::default(),
            calls: BTreeMap::new(),
        }
    }

    pub(crate) fn enabled(&self) -> bool {
        self.enabled
    }

    /// Text that is safe to send now.
    pub(crate) fn text(&mut self, redactor: &Redactor, text: &str) -> String {
        if self.enabled {
            self.text.feed(redactor, text)
        } else {
            text.to_owned()
        }
    }

    /// Reasoning that is safe to send now.
    pub(crate) fn reasoning(&mut self, redactor: &Redactor, text: &str) -> String {
        if self.enabled {
            self.reasoning.feed(redactor, text)
        } else {
            text.to_owned()
        }
    }

    /// Argument text of call `index` that is safe to send now.
    pub(crate) fn arguments(&mut self, redactor: &Redactor, index: usize, text: &str) -> String {
        if self.enabled {
            self.calls.entry(index).or_default().feed(redactor, text)
        } else {
            text.to_owned()
        }
    }

    /// The held tail of call `index` (its end is near).
    pub(crate) fn finish_call(&mut self, redactor: &Redactor, index: usize) -> String {
        self.calls
            .remove(&index)
            .map(|mut s| s.finish(redactor))
            .unwrap_or_default()
    }

    /// The held tail of the text stream.
    pub(crate) fn finish_text(&mut self, redactor: &Redactor) -> String {
        self.text.finish(redactor)
    }

    /// The held tail of the reasoning stream.
    pub(crate) fn finish_reasoning(&mut self, redactor: &Redactor) -> String {
        self.reasoning.finish(redactor)
    }

    /// The indexes of calls that still hold text.
    pub(crate) fn open_calls(&self) -> Vec<usize> {
        self.calls.keys().copied().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(redactor: &Redactor, chunks: &[&str]) -> String {
        let mut scrubber = DeltaScrubber::default();
        let mut out: String = chunks.iter().map(|c| scrubber.feed(redactor, c)).collect();
        out.push_str(&scrubber.finish(redactor));
        out
    }

    #[test]
    fn a_literal_split_over_two_and_three_deltas_is_scrubbed() {
        let r = Redactor::without_patterns()
            .with_secret("SECRET-VALUE-1")
            .unwrap();
        assert_eq!(run(&r, &["a SECRET-", "VALUE-1 b"]), "a [redacted] b");
        assert_eq!(run(&r, &["a SEC", "RET-VAL", "UE-1 b"]), "a [redacted] b");
        assert_eq!(run(&r, &["SECRET-VALUE-1"]), "[redacted]");
        assert_eq!(run(&r, &["nothing ", "here"]), "nothing here");
    }

    #[test]
    fn a_partial_literal_prefix_that_never_completes_is_released_at_the_end() {
        let r = Redactor::without_patterns()
            .with_secret("SECRET-VALUE-1")
            .unwrap();
        assert_eq!(run(&r, &["ends with SECRET-"]), "ends with SECRET-");
    }

    #[test]
    fn a_bearer_token_split_over_deltas_is_scrubbed() {
        let r = Redactor::new();
        assert_eq!(
            run(&r, &["auth: Bea", "rer abc", "def.ghi ok"]),
            "auth: [redacted] ok"
        );
        assert_eq!(
            run(&r, &["auth: Bearer ", "tok123 done"]),
            "auth: [redacted] done"
        );
    }

    #[test]
    fn key_value_and_sk_keys_split_over_deltas_are_scrubbed() {
        let r = Redactor::new();
        assert_eq!(run(&r, &["x pass", "word=hun", "ter2 y"]), "x [redacted] y");
        let key = format!("sk-{}", "a1B2".repeat(5));
        let (a, b) = key.split_at(9);
        assert_eq!(run(&r, &["k ", a, b, " e"]), "k [redacted] e");
    }

    #[test]
    fn plain_text_streams_with_a_word_of_delay_and_loses_nothing() {
        let r = Redactor::new();
        let mut scrubber = DeltaScrubber::default();
        assert_eq!(scrubber.feed(&r, "hello wor"), "hello ");
        assert_eq!(scrubber.feed(&r, "ld and"), "world ");
        assert_eq!(scrubber.finish(&r), "and");
    }

    #[test]
    fn multibyte_text_is_never_cut_inside_a_character() {
        let r = Redactor::without_patterns()
            .with_secret("héllo-wörld")
            .unwrap();
        assert_eq!(run(&r, &["a h", "éllo-w", "örld b"]), "a [redacted] b");
        assert_eq!(run(&r, &["é", "ü", "h"]), "éüh");
    }

    #[test]
    fn a_disabled_set_holds_nothing_back() {
        let r = Redactor::new().with_secret("SECRET-VALUE-1").unwrap();
        let mut scrubs = Scrubs::new(false);
        assert!(!scrubs.enabled());
        assert_eq!(scrubs.text(&r, "SECRET-"), "SECRET-");
        assert_eq!(scrubs.reasoning(&r, "Bearer"), "Bearer");
        assert_eq!(scrubs.arguments(&r, 0, "pass"), "pass");
        assert!(scrubs.open_calls().is_empty());
    }

    #[test]
    fn calls_are_scrubbed_per_index() {
        let r = Redactor::without_patterns()
            .with_secret("SECRET-VALUE-1")
            .unwrap();
        let mut scrubs = Scrubs::new(true);
        assert_eq!(scrubs.arguments(&r, 0, "SECRET-"), "");
        assert_eq!(scrubs.arguments(&r, 1, "plain"), "plain");
        assert_eq!(scrubs.open_calls(), [0, 1]);
        assert_eq!(scrubs.arguments(&r, 0, "VALUE-1"), "[redacted]");
        assert_eq!(scrubs.finish_call(&r, 0), "");
        assert_eq!(scrubs.finish_call(&r, 9), "");
        assert_eq!(scrubs.text(&r, "SEC"), "");
        assert_eq!(scrubs.finish_text(&r), "SEC");
        assert_eq!(scrubs.reasoning(&r, "SEC"), "");
        assert_eq!(scrubs.finish_reasoning(&r), "SEC");
    }
}

#[cfg(test)]
mod literal_with_breaks {
    use super::*;

    fn run(redactor: &Redactor, chunks: &[&str]) -> String {
        let mut scrubber = DeltaScrubber::default();
        let mut out: String = chunks.iter().map(|c| scrubber.feed(redactor, c)).collect();
        out.push_str(&scrubber.finish(redactor));
        out
    }

    #[test]
    fn literals_with_a_space_comma_or_quote_split_at_the_break_are_scrubbed() {
        for secret in [
            "hunter two pass",
            "alpha,beta-gamma",
            "it's-a-secret!",
            "a&b&c&d&e&f",
        ] {
            let r = Redactor::new().with_secret(secret).unwrap();
            let at = secret.find([' ', ',', '\'', '&']).unwrap();
            for cut in [at, at + 1] {
                let (a, b) = secret.split_at(cut);
                let text = format!("x {a}");
                let out = run(&r, &[&text, &format!("{b} y")]);
                assert_eq!(out, "x [redacted] y", "{secret:?} cut at {cut}");
                let mut s = DeltaScrubber::default();
                let first = s.feed(&r, &text);
                assert!(!first.contains(a) || a.is_empty(), "{first:?}");
            }
        }
    }

    #[test]
    fn a_quote_secret_in_json_escaped_argument_deltas_is_scrubbed() {
        let secret = "say \"hi\" there";
        let r = Redactor::new().with_secret(secret).unwrap();
        let escaped = serde_json::to_string(secret).unwrap();
        let escaped = escaped.trim_matches('"');
        let args = format!("{{\"q\":\"{escaped}\"}}");
        for cut in 1..args.len() {
            if !args.is_char_boundary(cut) {
                continue;
            }
            let (a, b) = args.split_at(cut);
            let mut scrubs = Scrubs::new(true);
            let mut out = scrubs.arguments(&r, 0, a);
            out.push_str(&scrubs.arguments(&r, 0, b));
            out.push_str(&scrubs.finish_call(&r, 0));
            assert_eq!(out, "{\"q\":\"[redacted]\"}", "cut {cut}");
        }
    }

    #[test]
    fn a_partial_literal_before_the_word_start_is_held_too() {
        let r = Redactor::new().with_secret("one two three").unwrap();
        let mut s = DeltaScrubber::default();
        assert_eq!(s.feed(&r, "go one two"), "go ");
        assert_eq!(s.feed(&r, " three now"), "[redacted] ");
        assert_eq!(s.finish(&r), "now");
    }
}
