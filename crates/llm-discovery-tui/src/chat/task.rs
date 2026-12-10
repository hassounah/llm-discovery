//! The sanitisation boundary (D59).
//!
//! A backend yields [`RawEvent`]s: strings exactly as the server sent them. [`forward`] turns each one
//! into a [`ChatEnvelope`] whose strings are [`SafeText`], and that is the only way to get a `SafeText`
//! (its constructors sanitize), so nothing a server sent can reach `App` or the view unsanitized.

use llm_discovery::{sanitize_display, sanitize_multiline};
use tokio::sync::mpsc;

/// What replaces a control character, so the text still shows that something was there.
pub const CONTROL_MARK: char = '·';

/// Text that is safe to draw: no control, format, zero-width or line-separator characters, except the
/// `\n` and `\t` that [`SafeText::multiline`] keeps.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SafeText(String);

impl SafeText {
    /// Model text, reasoning and tool arguments. Each `Cc` character (ESC, BEL, CR, C1 controls) becomes
    /// `·`, except `\n` and `\t`, which stay. `Cf`, zero-width and line-separator characters are dropped.
    ///
    /// Each delta is sanitized on its own, so an ESC and the tail of its escape sequence may arrive in
    /// different deltas: the ESC is gone by then, and what is left of the tail is plain text.
    #[must_use]
    pub fn multiline(raw: &str) -> Self {
        let marked: String = raw
            .chars()
            .map(|c| {
                if c.is_control() && c != '\n' && c != '\t' {
                    CONTROL_MARK
                } else {
                    c
                }
            })
            .collect();
        Self(sanitize_multiline(&marked).into_owned())
    }

    /// One line: tool names, `FinishReason::Other`, error text, provider ids. Every `Cc` character,
    /// newlines included, becomes `·`. `Cf` and zero-width characters are dropped, and the result is
    /// capped at 1024 bytes.
    #[must_use]
    pub fn line(raw: &str) -> Self {
        let marked: String = raw
            .chars()
            .map(|c| if c.is_control() { CONTROL_MARK } else { c })
            .collect();
        Self(sanitize_display(&marked).into_owned())
    }

    /// Appends other safe text. Two safe strings joined are still safe: no character is created.
    pub fn push(&mut self, other: &SafeText) {
        self.0.push_str(&other.0);
    }

    /// Drops text from the front until at most `max` bytes are left, on a character boundary.
    pub fn trim_front(&mut self, max: usize) {
        if self.0.len() <= max {
            return;
        }
        let mut cut = self.0.len() - max;
        while !self.0.is_char_boundary(cut) {
            cut += 1;
        }
        self.0.drain(..cut);
    }

    /// The text.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// The length in bytes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Whether there is no text.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// Why a reply ended, as a backend reports it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RawFinish {
    /// The model finished.
    Stop,
    /// The reply hit the token limit.
    Length,
    /// The model asked for tool calls.
    ToolCalls,
    /// Anything else, as the server worded it.
    Other(String),
}

/// What a backend sends, unsanitized.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RawEvent {
    /// A piece of the answer.
    Text(String),
    /// A piece of the model's reasoning.
    Reasoning(String),
    /// A tool the model asked for. The pane does not run tools.
    ToolCall {
        /// The tool name.
        name: String,
        /// The arguments, as JSON text.
        arguments: String,
    },
    /// The reply ended.
    Done {
        /// Why.
        finish: RawFinish,
        /// Token counts, when the server gave them.
        usage: Option<Usage>,
    },
    /// The turn failed. The text is the error's `Display`.
    Error(String),
}

/// Token counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Usage {
    /// Tokens in the prompt.
    pub input: u64,
    /// Tokens in the reply.
    pub output: u64,
}

/// Why a reply ended, safe to draw.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Finish {
    /// The model finished.
    Stop,
    /// The reply hit the token limit.
    Length,
    /// The model asked for tool calls.
    ToolCalls,
    /// Anything else.
    Other(SafeText),
}

/// A message from a turn, safe to draw.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChatMsg {
    /// A piece of the answer.
    Text(SafeText),
    /// A piece of the model's reasoning.
    Reasoning(SafeText),
    /// A tool the model asked for.
    ToolCall {
        /// The tool name.
        name: SafeText,
        /// The arguments.
        arguments: SafeText,
    },
    /// The reply ended.
    Done {
        /// Why.
        finish: Finish,
        /// Token counts, when the server gave them.
        usage: Option<Usage>,
    },
    /// The turn failed.
    Error(SafeText),
}

/// A message and the generation of the turn it belongs to. The loop drops an envelope whose generation
/// is no longer the chat's (D35).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatEnvelope {
    /// The turn's generation.
    pub generation: u64,
    /// The message.
    pub msg: ChatMsg,
}

impl RawEvent {
    /// The same event, sanitized.
    #[must_use]
    pub fn sanitize(self) -> ChatMsg {
        match self {
            Self::Text(s) => ChatMsg::Text(SafeText::multiline(&s)),
            Self::Reasoning(s) => ChatMsg::Reasoning(SafeText::multiline(&s)),
            Self::ToolCall { name, arguments } => ChatMsg::ToolCall {
                name: SafeText::line(&name),
                arguments: SafeText::multiline(&arguments),
            },
            Self::Done { finish, usage } => ChatMsg::Done {
                finish: match finish {
                    RawFinish::Stop => Finish::Stop,
                    RawFinish::Length => Finish::Length,
                    RawFinish::ToolCalls => Finish::ToolCalls,
                    RawFinish::Other(s) => Finish::Other(SafeText::line(&s)),
                },
                usage,
            },
            Self::Error(s) => ChatMsg::Error(SafeText::line(&s)),
        }
    }
}

/// Moves a turn's events to `out`, sanitized and tagged with `generation`, until the turn ends, the
/// backend drops its end, or the receiver of `out` is gone.
pub async fn forward(
    generation: u64,
    mut events: mpsc::Receiver<RawEvent>,
    out: mpsc::Sender<ChatEnvelope>,
) {
    while let Some(event) = events.recv().await {
        let last = matches!(event, RawEvent::Done { .. } | RawEvent::Error(_));
        let envelope = ChatEnvelope {
            generation,
            msg: event.sanitize(),
        };
        if out.send(envelope).await.is_err() || last {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ESC: char = '\u{1b}';

    #[test]
    fn multiline_marks_controls_and_keeps_newline_and_tab() {
        let s = SafeText::multiline("a\nb\tc\u{7}d\re\u{9b}f");
        assert_eq!(s.as_str(), "a\nb\tc·d·e·f");
    }

    #[test]
    fn multiline_drops_format_and_zero_width_characters() {
        // ZWSP, ZWJ, BOM, a BiDi override, U+2028 and U+2029.
        let s = SafeText::multiline("a\u{200b}b\u{200d}c\u{feff}d\u{202e}e\u{2028}f\u{2029}g");
        assert_eq!(s.as_str(), "abcdefg");
    }

    #[test]
    fn line_marks_every_control_including_newline_and_tab() {
        assert_eq!(SafeText::line("a\nb\tc\u{1b}d").as_str(), "a·b·c·d");
        assert_eq!(SafeText::line("a\u{200b}b").as_str(), "ab");
    }

    #[test]
    fn line_is_capped() {
        let long = "x".repeat(5000);
        let s = SafeText::line(&long);
        assert!(s.len() <= 1024, "{}", s.len());
        assert!(s.as_str().ends_with('…'));
    }

    #[test]
    fn an_escape_sequence_split_across_deltas_leaves_no_escape() {
        // The ESC ends one delta and the rest of the CSI starts the next.
        let first = SafeText::multiline(&format!("hello {ESC}"));
        let second = SafeText::multiline("[31mred");
        let joined = format!("{}{}", first.as_str(), second.as_str());
        assert!(!joined.contains(ESC));
        assert!(!joined.chars().any(char::is_control));
        assert_eq!(joined, "hello ·[31mred");
    }

    #[test]
    fn osc_and_other_sequences_lose_their_introducer() {
        let s = SafeText::multiline(&format!("{ESC}]0;title\u{7}{ESC}P1$r{ESC}\\"));
        assert!(!s.as_str().chars().any(char::is_control));
    }

    #[test]
    fn the_empty_string_is_fine() {
        assert!(SafeText::multiline("").is_empty());
        assert!(SafeText::line("").is_empty());
    }

    #[test]
    fn every_raw_event_is_sanitized() {
        let hostile = format!("x{ESC}[2Jy\u{200b}");
        assert_eq!(
            RawEvent::Text(hostile.clone()).sanitize(),
            ChatMsg::Text(SafeText::multiline("x·[2Jy"))
        );
        assert_eq!(
            RawEvent::Reasoning(hostile.clone()).sanitize(),
            ChatMsg::Reasoning(SafeText::multiline("x·[2Jy"))
        );
        assert_eq!(
            RawEvent::ToolCall {
                name: format!("a\n{ESC}b"),
                arguments: format!("{{\"k\":\n\"{ESC}v\"}}"),
            }
            .sanitize(),
            ChatMsg::ToolCall {
                name: SafeText::line("a··b"),
                arguments: SafeText::multiline("{\"k\":\n\"·v\"}"),
            }
        );
        assert_eq!(
            RawEvent::Error(hostile.clone()).sanitize(),
            ChatMsg::Error(SafeText::line("x·[2Jy"))
        );
        let ChatMsg::Done { finish, usage } = (RawEvent::Done {
            finish: RawFinish::Other(hostile),
            usage: Some(Usage {
                input: 3,
                output: 4,
            }),
        })
        .sanitize() else {
            panic!("not a Done");
        };
        assert_eq!(finish, Finish::Other(SafeText::line("x·[2Jy")));
        assert_eq!(
            usage,
            Some(Usage {
                input: 3,
                output: 4
            })
        );
    }

    #[test]
    fn finish_reasons_map_one_to_one() {
        for (raw, safe) in [
            (RawFinish::Stop, Finish::Stop),
            (RawFinish::Length, Finish::Length),
            (RawFinish::ToolCalls, Finish::ToolCalls),
        ] {
            let msg = RawEvent::Done {
                finish: raw,
                usage: None,
            }
            .sanitize();
            assert_eq!(
                msg,
                ChatMsg::Done {
                    finish: safe,
                    usage: None
                }
            );
        }
    }

    #[tokio::test]
    async fn forward_sanitizes_tags_and_stops_after_the_last_event() {
        let (raw_tx, raw_rx) = mpsc::channel(8);
        let (out_tx, mut out_rx) = mpsc::channel(8);
        raw_tx
            .send(RawEvent::Text(format!("a{ESC}b")))
            .await
            .unwrap();
        raw_tx
            .send(RawEvent::Done {
                finish: RawFinish::Stop,
                usage: None,
            })
            .await
            .unwrap();
        // Sent after Done: never forwarded.
        raw_tx.send(RawEvent::Text("late".into())).await.unwrap();
        forward(7, raw_rx, out_tx).await;
        let first = out_rx.recv().await.unwrap();
        assert_eq!(first.generation, 7);
        assert_eq!(first.msg, ChatMsg::Text(SafeText::multiline("a·b")));
        assert!(matches!(
            out_rx.recv().await.unwrap().msg,
            ChatMsg::Done { .. }
        ));
        assert!(out_rx.recv().await.is_none());
    }

    #[tokio::test]
    async fn forward_ends_when_the_receiver_is_gone() {
        let (raw_tx, raw_rx) = mpsc::channel(8);
        let (out_tx, out_rx) = mpsc::channel(8);
        drop(out_rx);
        raw_tx.send(RawEvent::Text("x".into())).await.unwrap();
        forward(1, raw_rx, out_tx).await;
    }

    #[tokio::test]
    async fn forward_ends_when_the_backend_drops_its_end() {
        let (raw_tx, raw_rx) = mpsc::channel::<RawEvent>(8);
        let (out_tx, mut out_rx) = mpsc::channel(8);
        drop(raw_tx);
        forward(1, raw_rx, out_tx).await;
        assert!(out_rx.recv().await.is_none());
    }

    #[tokio::test]
    async fn an_error_ends_the_turn() {
        let (raw_tx, raw_rx) = mpsc::channel(8);
        let (out_tx, mut out_rx) = mpsc::channel(8);
        raw_tx.send(RawEvent::Error("boom".into())).await.unwrap();
        raw_tx.send(RawEvent::Text("late".into())).await.unwrap();
        forward(2, raw_rx, out_tx).await;
        assert!(matches!(
            out_rx.recv().await.unwrap().msg,
            ChatMsg::Error(_)
        ));
        assert!(out_rx.recv().await.is_none());
    }
}
