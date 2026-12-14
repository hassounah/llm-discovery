//! The `<think>` splitter (D5): a port of `llm/chunks.py:29-135` that moves inline reasoning out of the text.
//!
//! Where the Python filter drops the reasoning, this one returns it, so the loop can forward it as
//! `ReasoningDelta` events and keep it on `AiMessage::reasoning`.
//!
//! Rules, as in the port:
//! - an opener at the start of the stream (leading whitespace allowed, the tag possibly split across chunks)
//!   makes everything up to the matching closer reasoning;
//! - on a model that reports reasoning, a stream with no opener is held back until a closer arrives: the
//!   template put the opener in the prompt, so the text before the closer is reasoning (the orphan rule);
//! - otherwise text passes through, and an opener that never closes is reasoning to the end;
//! - whitespace right after a closer is dropped, in whichever chunk it arrives.

use crate::config::ThinkTags;

/// How many characters are held while the start of the stream could still become an opener.
const MAX_PREFIX_BUFFER: usize = 64;
/// How many bytes the orphan rule holds while it waits for a closer.
const MAX_ORPHAN_BUFFER: usize = 4096;

/// One piece of a split stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Piece {
    /// Visible reply text.
    Text(String),
    /// Reasoning text.
    Reasoning(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum State {
    /// The first characters are still being decided.
    Start,
    /// Plain text; nothing more to look for.
    Pass,
    /// Inside a reasoning block of the tag at this index of `tags`.
    Inside(usize),
    /// A reasoning model with no opener: everything is held until a closer.
    Orphan,
}

/// The splitter for one stream.
#[derive(Debug, Clone)]
pub(crate) struct ThinkSplitter {
    /// `(opener, closer)` pairs, lowercase.
    tags: Vec<(String, String)>,
    reasoning_model: bool,
    state: State,
    buffer: String,
    strip_leading: bool,
}

impl ThinkSplitter {
    /// A splitter for `tags`. `reasoning_model` turns on the orphan rule.
    pub(crate) fn new(tags: &ThinkTags, reasoning_model: bool) -> Self {
        let pairs: Vec<(String, String)> = match tags {
            ThinkTags::Split { tags } => tags
                .iter()
                .filter(|name| !name.is_empty())
                .map(|name| {
                    let lower = name.to_ascii_lowercase();
                    (format!("<{lower}>"), format!("</{lower}>"))
                })
                .collect(),
            _ => Vec::new(),
        };
        let state = if pairs.is_empty() {
            State::Pass
        } else {
            State::Start
        };
        Self {
            tags: pairs,
            reasoning_model,
            state,
            buffer: String::new(),
            strip_leading: false,
        }
    }

    /// Feeds one text delta and returns what can be shown now.
    pub(crate) fn feed(&mut self, text: &str) -> Vec<Piece> {
        let mut out = Vec::new();
        if text.is_empty() {
            return out;
        }
        match self.state {
            State::Pass => {
                let shown = self.strip(text);
                self.push_text(&mut out, shown);
            }
            State::Start => {
                self.buffer.push_str(text);
                self.decide_start(&mut out);
            }
            State::Inside(tag) => {
                let data = std::mem::take(&mut self.buffer) + text;
                self.discard(&mut out, tag, data);
            }
            State::Orphan => {
                self.buffer.push_str(text);
                self.orphan_check(&mut out);
                if matches!(self.state, State::Orphan) && self.buffer.len() > MAX_ORPHAN_BUFFER {
                    // no closer within the bound: it is plain text after all, and streaming resumes
                    self.release_orphan(&mut out);
                }
            }
        }
        out
    }

    /// The server sent a reasoning delta of its own, so the stream is not an opener-less template: the orphan
    /// rule is off from here on and any text it held is released.
    pub(crate) fn server_reasoning_seen(&mut self) -> Vec<Piece> {
        let mut out = Vec::new();
        self.reasoning_model = false;
        if matches!(self.state, State::Orphan) {
            self.release_orphan(&mut out);
        }
        out
    }

    fn release_orphan(&mut self, out: &mut Vec<Piece>) {
        let held = std::mem::take(&mut self.buffer);
        self.state = State::Pass;
        self.push_text(out, held);
    }

    /// What is still held at the end of the stream. An opener that never closed is reasoning.
    pub(crate) fn finish(&mut self) -> Vec<Piece> {
        let mut out = Vec::new();
        let held = std::mem::take(&mut self.buffer);
        let state = std::mem::replace(&mut self.state, State::Pass);
        match state {
            State::Inside(_) => push_reasoning(&mut out, held),
            State::Start | State::Orphan => self.push_text(&mut out, held),
            State::Pass => {}
        }
        out
    }

    fn strip(&mut self, text: &str) -> String {
        if self.strip_leading {
            let rest = text.trim_start();
            if !rest.is_empty() {
                self.strip_leading = false;
            }
            return rest.to_owned();
        }
        text.to_owned()
    }

    fn push_text(&self, out: &mut Vec<Piece>, text: String) {
        if !text.is_empty() {
            out.push(Piece::Text(text));
        }
    }

    fn could_be_opener(&self, candidate_lower: &str) -> bool {
        self.tags
            .iter()
            .any(|(open, _)| open.starts_with(candidate_lower))
    }

    fn decide_start(&mut self, out: &mut Vec<Piece>) {
        let lower = self.buffer.trim_start().to_ascii_lowercase();
        let opened = self
            .tags
            .iter()
            .position(|(open, _)| lower.starts_with(open.as_str()));
        if let Some(tag) = opened {
            let skip = self.buffer.len() - self.buffer.trim_start().len() + self.tags[tag].0.len();
            let rest = self.buffer.split_off(skip);
            self.buffer.clear();
            self.state = State::Inside(tag);
            self.discard(out, tag, rest);
            return;
        }
        if self.buffer.chars().count() <= MAX_PREFIX_BUFFER && self.could_be_opener(&lower) {
            return;
        }
        if self.reasoning_model {
            self.state = State::Orphan;
            self.orphan_check(out);
            if matches!(self.state, State::Orphan) && self.buffer.len() > MAX_ORPHAN_BUFFER {
                self.release_orphan(out);
            }
            return;
        }
        let held = std::mem::take(&mut self.buffer);
        self.state = State::Pass;
        self.push_text(out, held);
    }

    /// Inside a reasoning block: everything before the closer is reasoning; a tail that could be the start of
    /// a split closer is kept.
    fn discard(&mut self, out: &mut Vec<Piece>, tag: usize, data: String) {
        let closer = self.tags[tag].1.clone();
        let lower = data.to_ascii_lowercase();
        if let Some(end) = lower.find(&closer) {
            push_reasoning(out, data[..end].to_owned());
            self.buffer.clear();
            self.state = State::Pass;
            self.strip_leading = true;
            let rest = self.strip(&data[end + closer.len()..]);
            self.push_text(out, rest);
            return;
        }
        let mut keep_from = data.len().saturating_sub(closer.len() - 1);
        while !data.is_char_boundary(keep_from) {
            keep_from += 1;
        }
        push_reasoning(out, data[..keep_from].to_owned());
        self.buffer = data[keep_from..].to_owned();
        self.state = State::Inside(tag);
    }

    fn orphan_check(&mut self, out: &mut Vec<Piece>) {
        let lower = self.buffer.to_ascii_lowercase();
        let found = self
            .tags
            .iter()
            .filter_map(|(_, close)| lower.find(close.as_str()).map(|at| (at, close.len())))
            .min_by_key(|(at, _)| *at);
        let Some((at, len)) = found else {
            return;
        };
        let data = std::mem::take(&mut self.buffer);
        push_reasoning(out, data[..at].to_owned());
        self.state = State::Pass;
        self.strip_leading = true;
        let rest = self.strip(&data[at + len..]);
        self.push_text(out, rest);
    }
}

fn push_reasoning(out: &mut Vec<Piece>, text: String) {
    if !text.is_empty() {
        out.push(Piece::Reasoning(text));
    }
}

/// Splits a whole reply: `(text, reasoning)`. The text has its leading whitespace removed.
pub(crate) fn split_whole(
    text: &str,
    tags: &ThinkTags,
    reasoning_model: bool,
) -> (String, Option<String>) {
    let mut splitter = ThinkSplitter::new(tags, reasoning_model);
    let mut pieces = splitter.feed(text);
    pieces.extend(splitter.finish());
    let mut visible = String::new();
    let mut reasoning = String::new();
    for piece in pieces {
        match piece {
            Piece::Text(t) => visible.push_str(&t),
            Piece::Reasoning(r) => reasoning.push_str(&r),
        }
    }
    (
        visible.trim_start().to_owned(),
        (!reasoning.is_empty()).then_some(reasoning),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(chunks: &[&str], reasoning_model: bool) -> (String, String) {
        let mut splitter = ThinkSplitter::new(&ThinkTags::default(), reasoning_model);
        let mut pieces = Vec::new();
        for chunk in chunks {
            pieces.extend(splitter.feed(chunk));
        }
        pieces.extend(splitter.finish());
        let mut text = String::new();
        let mut reasoning = String::new();
        for piece in pieces {
            match piece {
                Piece::Text(t) => text.push_str(&t),
                Piece::Reasoning(r) => reasoning.push_str(&r),
            }
        }
        (text, reasoning)
    }

    #[test]
    fn an_opener_split_across_chunks_is_recognised() {
        let (text, reasoning) = run(
            &["<thi", "nk>plan the ", "answer</th", "ink>\n\nHello"],
            false,
        );
        assert_eq!(reasoning, "plan the answer");
        assert_eq!(text, "Hello", "whitespace after the closer is dropped");
    }

    #[test]
    fn plain_text_passes_through_and_leading_whitespace_may_precede_an_opener() {
        assert_eq!(
            run(&["Hello ", "world"], false),
            ("Hello world".into(), String::new())
        );
        let (text, reasoning) = run(&["  <think>x</think>y"], false);
        assert_eq!((text.as_str(), reasoning.as_str()), ("y", "x"));
    }

    #[test]
    fn a_short_prefix_of_the_opener_is_held_then_released_as_text() {
        let (text, reasoning) = run(&["<th", "ere is a mistake"], false);
        assert_eq!(text, "<there is a mistake");
        assert!(reasoning.is_empty());
        let (text, _) = run(&["<th"], false);
        assert_eq!(text, "<th", "the held prefix is released at the end");
    }

    #[test]
    fn an_opener_that_never_closes_is_reasoning_to_the_end() {
        let (text, reasoning) = run(&["<think>never ends", " and ends"], false);
        assert!(text.is_empty());
        assert_eq!(reasoning, "never ends and ends");
    }

    #[test]
    fn the_orphan_closer_rule_applies_to_a_reasoning_model_only() {
        let (text, reasoning) = run(&["thought about it</th", "ink>The answer"], true);
        assert_eq!(reasoning, "thought about it");
        assert_eq!(text, "The answer");
        let (text, reasoning) = run(&["no closer here at all"], true);
        assert_eq!(text, "no closer here at all");
        assert!(reasoning.is_empty());
        let (text, reasoning) = run(&["x</think>y"], false);
        assert_eq!(
            text, "x</think>y",
            "a model that does not report reasoning is left alone"
        );
        assert!(reasoning.is_empty());
    }

    #[test]
    fn the_orphan_hold_is_bounded_and_a_server_reasoning_delta_turns_it_off() {
        // no closer within the bound: the text streams again
        let mut splitter = ThinkSplitter::new(&ThinkTags::default(), true);
        let long = "word ".repeat(MAX_ORPHAN_BUFFER / 4);
        let pieces = splitter.feed(&long);
        assert_eq!(pieces, [Piece::Text(long.clone())]);
        assert_eq!(
            splitter.feed("more"),
            [Piece::Text("more".to_owned())],
            "text passes after the cap"
        );

        // the server sent reasoning itself: nothing is held, and held text is released
        let mut splitter = ThinkSplitter::new(&ThinkTags::default(), true);
        assert!(splitter.feed("held so far").is_empty());
        assert_eq!(
            splitter.server_reasoning_seen(),
            [Piece::Text("held so far".to_owned())]
        );
        assert_eq!(
            splitter.feed("plain text now"),
            [Piece::Text("plain text now".to_owned())]
        );
        let mut fresh = ThinkSplitter::new(&ThinkTags::default(), true);
        assert!(fresh.server_reasoning_seen().is_empty());
        assert_eq!(
            fresh.feed("a reply with no opener at all, long enough to leave the prefix check"),
            [Piece::Text(
                "a reply with no opener at all, long enough to leave the prefix check".to_owned()
            )]
        );
    }

    #[test]
    fn keep_turns_the_filter_off_and_custom_tags_work() {
        let mut keep = ThinkSplitter::new(&ThinkTags::Keep, true);
        assert_eq!(
            keep.feed("<think>x</think>"),
            vec![Piece::Text("<think>x</think>".into())]
        );
        assert!(keep.finish().is_empty());
        let tags = ThinkTags::split(["reason", "thought"]);
        let (text, reasoning) = split_whole("<Thought>hmm</THOUGHT> done", &tags, false);
        assert_eq!((text.as_str(), reasoning.as_deref()), ("done", Some("hmm")));
        let none = ThinkTags::split(Vec::<String>::new());
        assert_eq!(
            split_whole("<think>a</think>", &none, false).0,
            "<think>a</think>"
        );
    }

    #[test]
    fn multibyte_text_near_a_split_closer_is_cut_on_char_boundaries() {
        let (text, reasoning) = run(&["<think>日本語の思考", "です</think>答え"], false);
        assert_eq!(reasoning, "日本語の思考です");
        assert_eq!(text, "答え");
    }

    #[test]
    fn empty_feeds_do_nothing_and_split_whole_has_no_reasoning_for_plain_text() {
        let mut splitter = ThinkSplitter::new(&ThinkTags::default(), false);
        assert!(splitter.feed("").is_empty());
        assert_eq!(
            split_whole("  hi", &ThinkTags::default(), false),
            ("hi".into(), None)
        );
    }
}
