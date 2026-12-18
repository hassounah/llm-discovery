//! Scrubbing across stream deltas (D55, D104): a secret split over two or three deltas must not reach an event.
//! Each stream (text, reasoning, each tool call's arguments) keeps the tail that could still turn into a
//! match, scrubs what can no longer change and sends only that.

use std::collections::BTreeMap;

use crate::redact::{HOLD_CAP, MASK, Redactor};

/// One stream's pending tail.
#[derive(Debug, Default)]
pub(crate) struct DeltaScrubber {
    pending: String,
    /// Set after a hold passed `HOLD_CAP`: the rest of that word is dropped up to the next break (H3).
    skipping: bool,
    /// While skipping: the last `longest literal - 1` bytes of what was masked and skipped, so that a literal
    /// that began before the cut (and may contain a break) is still matched (2.2-R1). Never sent.
    context: String,
}

/// The last `keep` bytes of `text`, moved forward to a char boundary.
fn suffix_of(text: &str, keep: usize) -> &str {
    let mut at = text.len().saturating_sub(keep);
    while !text.is_char_boundary(at) {
        at += 1;
    }
    &text[at..]
}

impl DeltaScrubber {
    /// Adds `text` and returns what is now safe to send (possibly nothing).
    ///
    /// A hold longer than `HOLD_CAP` is not kept: the mask is sent once for it and the rest of the word is
    /// skipped, so memory stays bounded and a stream that never breaks cannot starve the consumer.
    pub(crate) fn feed(&mut self, redactor: &Redactor, text: &str) -> String {
        let keep = redactor.longest_literal().saturating_sub(1);
        if self.skipping {
            let combined = format!("{}{text}", self.context);
            match redactor.skip_end(&combined, self.context.len()) {
                Some(at) => {
                    self.skipping = false;
                    self.context.clear();
                    self.pending.push_str(&combined[at..]);
                }
                None => {
                    self.context = suffix_of(&combined, keep).to_owned();
                    return String::new();
                }
            }
        } else {
            self.pending.push_str(text);
        }
        let hold = redactor.hold_from(&self.pending);
        if self.pending.len() - hold > HOLD_CAP {
            let mut out = redactor.scrub(&self.pending[..hold]).into_owned();
            out.push_str(MASK);
            self.context = suffix_of(&self.pending, keep).to_owned();
            self.pending.clear();
            self.skipping = true;
            return out;
        }
        let out = redactor.scrub(&self.pending[..hold]).into_owned();
        self.pending.drain(..hold);
        out
    }

    /// The end of the stream: scrubs and returns everything that was held.
    pub(crate) fn finish(&mut self, redactor: &Redactor) -> String {
        self.skipping = false;
        let out = redactor.scrub(&self.pending).into_owned();
        self.pending.clear();
        out
    }

    /// The stream failed or was cut: a held tail that is the start of a registered secret is dropped (a
    /// partial secret must not be shown); any other held text is scrubbed and returned.
    pub(crate) fn abandon(&mut self, redactor: &Redactor) -> String {
        let hold = redactor.literal_tail(&self.pending);
        let keep = self.pending.len() - hold;
        let out = redactor.scrub(&self.pending[..keep]).into_owned();
        self.pending.clear();
        self.skipping = false;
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

    /// The held tail of the text stream; `complete` is false when the stream failed or was cut, and a partial
    /// literal is then dropped.
    pub(crate) fn finish_text(&mut self, redactor: &Redactor, complete: bool) -> String {
        if complete {
            self.text.finish(redactor)
        } else {
            self.text.abandon(redactor)
        }
    }

    /// The held tail of the reasoning stream (see [`Scrubs::finish_text`]).
    pub(crate) fn finish_reasoning(&mut self, redactor: &Redactor, complete: bool) -> String {
        if complete {
            self.reasoning.finish(redactor)
        } else {
            self.reasoning.abandon(redactor)
        }
    }

    /// The held tail of every call whose stream did not end (see [`Scrubs::finish_text`]).
    pub(crate) fn abandon_calls(&mut self, redactor: &Redactor) -> Vec<(usize, String)> {
        std::mem::take(&mut self.calls)
            .into_iter()
            .map(|(index, mut scrubber)| (index, scrubber.abandon(redactor)))
            .collect()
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
        assert_eq!(scrubs.finish_text(&r, true), "SEC");
        assert_eq!(scrubs.reasoning(&r, "SEC"), "");
        assert_eq!(scrubs.finish_reasoning(&r, true), "SEC");
    }
}

#[cfg(test)]
mod bounded_and_hardened {
    use super::*;

    fn run(redactor: &Redactor, chunks: &[&str]) -> String {
        let mut scrubber = DeltaScrubber::default();
        let mut out: String = chunks.iter().map(|c| scrubber.feed(redactor, c)).collect();
        out.push_str(&scrubber.finish(redactor));
        out
    }

    #[test]
    fn a_bearer_after_a_non_break_character_is_held_and_scrubbed() {
        let r = Redactor::new();
        for before in [":", "(", "=", "-", "[", " "] {
            for cut in ["Bearer ", "Bear", "Bearer"] {
                let first = format!("Authorization{before}{cut}");
                let rest = &"Bearer abc123secrettoken"[cut.len()..];
                let out = run(&r, &[&first, rest, " done"]);
                assert!(!out.contains("abc123"), "{before:?} {cut:?}: {out}");
                assert!(out.contains("[redacted]"), "{before:?} {cut:?}: {out}");
            }
        }
        assert_eq!(
            run(&r, &["Authorization:Bearer ", "abc123secrettoken"]),
            "Authorization:[redacted]"
        );
    }

    #[test]
    fn key_value_with_a_dotted_value_is_held_to_its_break() {
        let r = Redactor::new();
        assert_eq!(
            run(&r, &["a token=abc.", "def.ghi", " z"]),
            "a [redacted] z"
        );
    }

    #[test]
    fn a_failed_stream_drops_a_held_partial_literal_of_four_bytes_or_more() {
        let r = Redactor::without_patterns()
            .with_secret("SECRET-VALUE-1")
            .unwrap();
        let mut s = DeltaScrubber::default();
        assert_eq!(s.feed(&r, "ends with SECRET-"), "ends with ");
        assert_eq!(s.abandon(&r), "");
        let mut s = DeltaScrubber::default();
        assert_eq!(s.feed(&r, "ends with SEC"), "ends with ");
        assert_eq!(s.abandon(&r), "SEC", "under 4 bytes shows no secret");
        let mut s = DeltaScrubber::default();
        s.feed(&r, "x SECRET-");
        assert_eq!(s.finish(&r), "SECRET-", "a finished stream releases it");
    }

    #[test]
    fn base64_hex_and_cjk_streams_are_shown_incrementally() {
        let r = Redactor::new();
        let base64 = "QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVo+/abc+/def==";
        let cjk = "\u{4f60}\u{597d}\u{4e16}\u{754c}".repeat(8);
        for stream in [base64.to_owned(), cjk] {
            let mut s = DeltaScrubber::default();
            let mut shown = 0;
            let chars: Vec<char> = stream.chars().collect();
            for chunk in chars.chunks(5) {
                let text: String = chunk.iter().collect();
                shown += s.feed(&r, &text).len();
            }
            assert!(shown > stream.len() / 2, "{shown} of {}", stream.len());
        }
    }

    #[test]
    fn a_word_that_never_ends_is_masked_once_at_the_cap_and_skipped_to_the_next_break() {
        let r = Redactor::new();
        let mut s = DeltaScrubber::default();
        let word = "a".repeat(crate::redact::HOLD_CAP + 10);
        let mut out = s.feed(&r, &word);
        assert_eq!(out, "[redacted]");
        out = s.feed(&r, &"b".repeat(50));
        assert_eq!(out, "", "still inside the skipped word");
        out = s.feed(&r, "ccccc next");
        assert_eq!(out, " ", "the skipped word ended at the space");
        assert_eq!(s.finish(&r), "next");
    }

    #[test]
    fn hold_from_is_linear_in_the_pending_text() {
        let r = Redactor::new();
        let text = "word ".repeat(40_000);
        let started = std::time::Instant::now();
        let at = r.hold_from(&text);
        assert!(at >= text.len() - 5);
        assert!(started.elapsed() < std::time::Duration::from_secs(2));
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
        // the messages name the case by index, never the secret or text that may hold part of it
        for (case, secret) in [
            "hunter two pass",
            "alpha,beta-gamma",
            "it's-a-secret!",
            "a&b&c&d&e&f",
        ]
        .into_iter()
        .enumerate()
        {
            let r = Redactor::new().with_secret(secret).unwrap();
            let at = secret.find([' ', ',', '\'', '&']).unwrap();
            for cut in [at, at + 1] {
                let (a, b) = secret.split_at(cut);
                let text = format!("x {a}");
                let out = run(&r, &[&text, &format!("{b} y")]);
                assert!(out == "x [redacted] y", "case {case} cut at {cut}");
                let mut s = DeltaScrubber::default();
                let first = s.feed(&r, &text);
                assert!(
                    !first.contains(a) || a.is_empty(),
                    "case {case} cut at {cut}: the first delta shows the head"
                );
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

    const SPACED: &str = "SECRETAA SECRETBB-tail";

    fn spaced() -> Redactor {
        Redactor::new().with_secret(SPACED).unwrap()
    }

    #[test]
    fn a_literal_with_a_break_that_crosses_the_hold_cap_is_masked_whole() {
        // 2.2-R1: the probe from the re-review
        let r = spaced();
        let run_of_a = "a".repeat(crate::redact::HOLD_CAP + 2);
        let out = run(&r, &[&run_of_a, "SECRETAA", " SECRETBB-tail and more"]);
        assert!(
            !out.contains("SECRETBB") && !out.contains("SECRETAA"),
            "{out:?}"
        );
        assert!(out.ends_with(" and more"), "{out:?}");
    }

    #[test]
    fn a_literal_starting_just_before_the_cap_is_masked_in_one_delta_and_in_two() {
        let r = spaced();
        let run_of_a = "a".repeat(5 * 1024);
        let one = format!("{run_of_a}{SPACED} end");
        let out = run(&r, &[&one]);
        assert!(
            !out.contains("SECRETBB") && out.ends_with(" end"),
            "{out:?}"
        );
        let first = format!("{run_of_a}SECRETAA");
        let out = run(&r, &[&first, " SECRETBB-tail end"]);
        assert!(
            !out.contains("SECRETBB") && out.ends_with(" end"),
            "{out:?}"
        );
        // a literal that begins 10 bytes before the end of the held run
        let near = format!("{}{SPACED}", "a".repeat(crate::redact::HOLD_CAP - 10));
        for cut in [10, 14, 20] {
            let (a, b) = near.split_at(near.len() - SPACED.len() + cut.min(SPACED.len()));
            let out = run(&r, &[a, b, " tail"]);
            assert!(
                !out.contains("SECRETBB") && !out.contains("SECRETAA"),
                "cut {cut}: {out:?}"
            );
        }
    }

    #[test]
    fn without_the_cap_the_same_literal_is_masked_too() {
        let r = spaced();
        let out = run(&r, &["x SECRETAA", " SECRETBB-tail y"]);
        assert_eq!(out, "x [redacted] y");
    }
}
