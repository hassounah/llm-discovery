//! The sanitisation boundary (D59).
//!
//! A backend yields [`RawEvent`]s: strings exactly as the server sent them. [`forward`] turns each one
//! into a [`ChatEnvelope`] whose strings are [`SafeText`], and that is the only way to get a `SafeText`
//! (its constructors sanitize), so nothing a server sent can reach `App` or the view unsanitized.

use llm_discovery::{sanitize_display, sanitize_multiline};
use tokio::sync::mpsc;

use super::ask::{
    AllowedBy, AskId, AskKind, AskSeverity, AskView, DeniedBy, GrantAction, ManageCase, Scope,
    SubjectRole, SubjectView, ToolOutcome,
};

/// What replaces a control character, so the text still shows that something was there.
pub const CONTROL_MARK: char = '·';

/// Text that is safe to draw: no control, format, zero-width or line-separator characters, except the
/// `\n` and `\t` that [`SafeText::multiline`] keeps.
///
/// Two texts are equal when their characters are: the hidden flag describes how the text was made, not what it
/// says.
#[derive(Debug, Clone, Default)]
pub struct SafeText(String, bool);

impl PartialEq for SafeText {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

impl Eq for SafeText {}

impl SafeText {
    /// Model text, reasoning and tool arguments. Each `Cc` character (ESC, BEL, CR, C1 controls) becomes
    /// `·`, except `\n` and `\t`, which stay. `Cf`, zero-width and line-separator characters are dropped.
    ///
    /// Each delta is sanitized on its own, so an ESC and the tail of its escape sequence may arrive in
    /// different deltas: the ESC is gone by then, and what is left of the tail is plain text.
    #[must_use]
    pub fn multiline(raw: &str) -> Self {
        let marked = mark_hidden(raw, true);
        let hid = raw.chars().any(|c| hides(c, true));
        Self(sanitize_multiline(&marked).into_owned(), hid)
    }

    /// One line: tool names, `FinishReason::Other`, error text, provider ids. Every `Cc` character,
    /// newlines included, becomes `·`. `Cf` and zero-width characters are dropped, and the result is
    /// capped at 1024 bytes.
    #[must_use]
    pub fn line(raw: &str) -> Self {
        let marked = mark_hidden(raw, false);
        let hid = raw.chars().any(|c| hides(c, false));
        Self(sanitize_display(&marked).into_owned(), hid)
    }

    /// A path or a folder name, drawn on one line. Every character that [`sanitize_display`] would strip or
    /// that is a control character (`Cc`, `Cf`, zero-width, line separators, newlines) is shown as
    /// `⟨U+XXXX⟩`, never dropped silently, so a name that hides something looks different from the plain one.
    /// There is no cap: the caller shortens the line for its width.
    #[must_use]
    pub fn path(raw: &str) -> Self {
        let mut out = String::with_capacity(raw.len());
        let mut escaped = false;
        for c in raw.chars() {
            if hides(c, false) {
                out.push_str(&format!("⟨U+{:04X}⟩", u32::from(c)));
                escaped = true;
            } else {
                out.push(c);
            }
        }
        Self(out, escaped)
    }

    /// Whether the text hid something: [`SafeText::path`] showed a character as `⟨U+XXXX⟩`, or `line` or
    /// `multiline` replaced a control character or dropped a format, zero-width or joiner character. A
    /// structured flag, so a caller does not have to look for the marker in the text, which a name can also
    /// contain literally.
    #[must_use]
    pub const fn has_hidden(&self) -> bool {
        self.1
    }

    /// Appends other safe text. Two safe strings joined are still safe: no character is created.
    pub fn push(&mut self, other: &SafeText) {
        self.0.push_str(&other.0);
        self.1 |= other.1;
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

/// The Unicode `Default_Ignorable_Code_Point` ranges (DerivedCoreProperties), sorted, which include the Hangul
/// fillers U+115F, U+1160, U+3164 and U+FFA0, U+034F, the Mongolian selectors, the joiners and variation
/// selectors, and the tag characters (ID28). Such a character is drawn as a blank, so it is never drawn as itself.
const DEFAULT_IGNORABLE: &[(u32, u32)] = &[
    (0x00AD, 0x00AD),
    (0x034F, 0x034F),
    (0x061C, 0x061C),
    (0x115F, 0x1160),
    (0x17B4, 0x17B5),
    (0x180B, 0x180F),
    (0x200B, 0x200F),
    (0x202A, 0x202E),
    (0x2060, 0x206F),
    (0x3164, 0x3164),
    (0xFE00, 0xFE0F),
    (0xFEFF, 0xFEFF),
    (0xFFA0, 0xFFA0),
    (0xFFF0, 0xFFF8),
    (0x1BCA0, 0x1BCA3),
    (0x1D173, 0x1D17A),
    (0xE0000, 0xE0FFF),
];

/// Whether `c` would be drawn as nothing, or as something that is not itself: a control character, a
/// line or paragraph separator, a format character, or a default-ignorable one (ID28).
fn is_hidden_in_display(c: char) -> bool {
    let code = u32::from(c);
    let listed = DEFAULT_IGNORABLE
        .binary_search_by(|&(lo, hi)| {
            if code < lo {
                std::cmp::Ordering::Greater
            } else if code > hi {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok();
    let mut one = [0_u8; 4];
    let shown: &str = c.encode_utf8(&mut one);
    c.is_control()
        || matches!(c, '\u{2028}' | '\u{2029}')
        || listed
        || sanitize_display(shown).is_empty()
}

/// [`is_hidden_in_display`], except that `\n` and `\t` stay when `keep_lines`.
fn hides(c: char, keep_lines: bool) -> bool {
    !(keep_lines && (c == '\n' || c == '\t')) && is_hidden_in_display(c)
}

/// `raw` with every control character turned into `·` (`\n` and `\t` stay when `keep_lines`) and every other
/// hidden character that the sanitizer does not drop shown as `⟨U+XXXX⟩`.
fn mark_hidden(raw: &str, keep_lines: bool) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut one = [0_u8; 4];
    for c in raw.chars() {
        if c.is_control() {
            out.push(if keep_lines && (c == '\n' || c == '\t') {
                c
            } else {
                CONTROL_MARK
            });
        } else if is_hidden_in_display(c) && !sanitize_display(c.encode_utf8(&mut one)).is_empty() {
            out.push_str(&format!("⟨U+{:04X}⟩", u32::from(c)));
        } else {
            out.push(c);
        }
    }
    out
}

/// How a turn ended, as a backend words it (§3.8). The strings are already the TUI's own wording, but
/// they can still hold server text, so [`forward`] sanitizes them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RawStop {
    /// The reply finished. Nothing to say beyond the usage.
    Completed,
    /// The turn was stopped on purpose.
    Stopped,
    /// The turn ended with something worth a line, but it is not an error.
    Note(String),
    /// The turn ended in a failure, drawn as an error.
    Failure(String),
}

/// What a backend sends, unsanitized.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RawEvent {
    /// A piece of the answer.
    Text(String),
    /// A piece of the model's reasoning.
    Reasoning(String),
    /// A model step begins: the pane marks where its output starts.
    StepStarted,
    /// The step's output is dropped and the step starts over.
    StepReset {
        /// Why, as a line for the transcript.
        note: String,
    },
    /// A line from the turn (a retry, a window fit, a warning).
    Note(String),
    /// The turn ended.
    Done {
        /// How.
        stop: RawStop,
        /// Token counts, when the server gave them.
        usage: Option<Usage>,
    },
    /// The turn failed. The text is the error's `Display`.
    Error(String),
    /// A tool call began.
    ToolStarted {
        /// The library's id of the call.
        call_id: String,
        /// The tool's name.
        tool: String,
        /// The call's `path` argument, as the model wrote it.
        target: Option<String>,
    },
    /// The library asks for approval.
    Ask(RawAskView),
    /// A tool call ended.
    ToolFinished {
        /// The library's id of the call.
        call_id: String,
        /// How it ended, from the library's exchange.
        outcome: RawToolOutcome,
    },
    /// A progress line from a running tool.
    ToolProgress {
        /// The library's id of the call.
        call_id: String,
        /// The progress text.
        text: String,
    },
    /// A line about a toolkit (loaded, or not usable).
    ToolkitNote(String),
    /// A line about a grant (recorded, removed, not saved).
    GrantNote(String),
}

/// One thing an ask is about, unsanitized.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawSubjectView {
    /// The part this path plays (a move's source or destination).
    pub role: SubjectRole,
    /// What the call touches.
    pub label: String,
    /// What the call does to it.
    pub action: GrantAction,
    /// The folder an approval would cover, when it differs from the label.
    pub covers: Option<String>,
    /// A line from the model or the file.
    pub untrusted: Option<String>,
    /// The label was cut by the library.
    pub truncated: bool,
    /// The target changed since the ask was made.
    pub changed: bool,
}

/// An approval request as the library sent it: strings, not yet safe to draw (D324).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawAskView {
    /// The id to answer with.
    pub id: String,
    /// The id of the tool call this ask belongs to.
    pub call_id: String,
    /// The tool's name.
    pub tool: String,
    /// The library's one-line summary.
    pub summary: String,
    /// What the call touches.
    pub subjects: Vec<RawSubjectView>,
    /// The scopes the user may choose.
    pub scopes: Vec<Scope>,
    /// How serious the ask is, when the library says.
    pub severity: Option<AskSeverity>,
    /// The call's arguments, one top-level key per row, at most 64 KiB.
    pub arguments: String,
    /// The arguments were cut at that cap.
    pub over_cap: bool,
    /// Why only "This call" is offered, when nothing wider can be granted (ID10).
    pub only_once_why: Option<String>,
    /// A subject of the ask comes from an untrusted source (ID10).
    pub tainted: bool,
    /// Which kind of tool asks.
    pub kind: AskKind,
    /// The library's summary of a delete or a move.
    pub what: Option<String>,
    /// The prompt case of a delete or a move.
    pub case: Option<ManageCase>,
    /// A move's `overwrite` flag (a decode failure counts as on).
    pub overwrite: bool,
    /// A move's `create_dirs` flag (a decode failure counts as on).
    pub create_dirs: bool,
}

/// Why a call was denied, unsanitized.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RawDeniedBy {
    /// The user declined.
    Declined,
    /// Too many asks this turn.
    Limit,
    /// The model asked again after a deny.
    Repeat,
    /// Another reason, in the library's words.
    Other(String),
}

/// How a tool call ended, unsanitized.
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(dead_code)] // `Allowed` and `Approved` are never built: the outcome comes from the library's exchange only (D345)
pub enum RawToolOutcome {
    /// It ran with no ask.
    Allowed(AllowedBy),
    /// It ran after the user approved.
    Approved(Scope),
    /// It was denied.
    Denied(RawDeniedBy),
    /// It was refused without an ask.
    Blocked(String),
    /// It failed.
    Error(String),
    /// It succeeded, with this many bytes of result.
    Ok {
        /// The size of the result.
        bytes: u64,
    },
    /// The reply stopped before it ended.
    Stopped,
}

/// Token counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Usage {
    /// Tokens in the prompt.
    pub input: u64,
    /// Tokens in the reply.
    pub output: u64,
}

/// How a turn ended, safe to draw.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Stop {
    /// The reply finished.
    Completed,
    /// The turn was stopped on purpose.
    Stopped,
    /// A line about how the turn ended.
    Note(SafeText),
    /// The turn failed.
    Failure(SafeText),
}

/// A message from a turn, safe to draw.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChatMsg {
    /// A piece of the answer.
    Text(SafeText),
    /// A piece of the model's reasoning.
    Reasoning(SafeText),
    /// A model step begins.
    StepStarted,
    /// The step's output is dropped and the step starts over, with this note.
    StepReset {
        /// Why.
        note: SafeText,
    },
    /// A line from the turn.
    Note(SafeText),
    /// The turn ended.
    Done {
        /// How.
        stop: Stop,
        /// Token counts, when the server gave them.
        usage: Option<Usage>,
    },
    /// The turn failed.
    Error(SafeText),
    /// A tool call began.
    ToolStarted {
        /// The library's id of the call.
        call_id: SafeText,
        /// The tool's name.
        tool: SafeText,
        /// The call's `path` argument, as model text.
        target: Option<SafeText>,
    },
    /// The library asks for approval.
    Ask(AskView),
    /// A tool call ended.
    ToolFinished {
        /// The library's id of the call.
        call_id: SafeText,
        /// How it ended.
        outcome: ToolOutcome,
    },
    /// A progress line from a running tool.
    ToolProgress {
        /// The library's id of the call.
        call_id: SafeText,
        /// The progress text.
        text: SafeText,
    },
    /// A line about a toolkit.
    ToolkitNote(SafeText),
    /// A line about a grant.
    GrantNote(SafeText),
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
            Self::StepStarted => ChatMsg::StepStarted,
            Self::StepReset { note } => ChatMsg::StepReset {
                note: SafeText::line(&note),
            },
            Self::Note(s) => ChatMsg::Note(SafeText::line(&s)),
            Self::Done { stop, usage } => ChatMsg::Done {
                stop: match stop {
                    RawStop::Completed => Stop::Completed,
                    RawStop::Stopped => Stop::Stopped,
                    RawStop::Note(s) => Stop::Note(SafeText::line(&s)),
                    RawStop::Failure(s) => Stop::Failure(SafeText::line(&s)),
                },
                usage,
            },
            Self::Error(s) => ChatMsg::Error(SafeText::line(&s)),
            Self::ToolStarted {
                call_id,
                tool,
                target,
            } => ChatMsg::ToolStarted {
                call_id: SafeText::line(&call_id),
                tool: SafeText::line(&tool),
                target: target.map(|t| SafeText::path(&t)),
            },
            Self::Ask(ask) => ChatMsg::Ask(ask.sanitize()),
            Self::ToolFinished { call_id, outcome } => ChatMsg::ToolFinished {
                call_id: SafeText::line(&call_id),
                outcome: outcome.sanitize(),
            },
            Self::ToolProgress { call_id, text } => ChatMsg::ToolProgress {
                call_id: SafeText::line(&call_id),
                text: SafeText::line(&text),
            },
            Self::ToolkitNote(s) => ChatMsg::ToolkitNote(SafeText::line(&s)),
            Self::GrantNote(s) => ChatMsg::GrantNote(SafeText::line(&s)),
        }
    }
}

impl RawAskView {
    /// The same ask with every text field a [`SafeText`]: labels and folders through [`SafeText::path`], prose
    /// through [`SafeText::line`], arguments through [`SafeText::multiline`] (D324).
    #[must_use]
    pub fn sanitize(self) -> AskView {
        AskView {
            id: AskId(self.id),
            call_id: SafeText::line(&self.call_id),
            tool: SafeText::line(&self.tool),
            summary: SafeText::line(&self.summary),
            subjects: self
                .subjects
                .into_iter()
                .map(|s| SubjectView {
                    role: s.role,
                    label: SafeText::path(&s.label),
                    action: s.action,
                    covers: s.covers.map(|c| SafeText::path(&c)),
                    untrusted: s.untrusted.map(|u| SafeText::line(&u)),
                    truncated: s.truncated,
                    changed: s.changed,
                })
                .collect(),
            scopes: self.scopes,
            severity: self.severity,
            arguments: SafeText::multiline(&self.arguments),
            over_cap: self.over_cap,
            only_once_why: self.only_once_why.map(|w| SafeText::line(&w)),
            tainted: self.tainted,
            kind: self.kind,
            what: self.what.map(|w| SafeText::line(&w)),
            case: self.case,
            overwrite: self.overwrite,
            create_dirs: self.create_dirs,
        }
    }
}

impl RawToolOutcome {
    /// The same outcome with every text a [`SafeText`].
    #[must_use]
    pub fn sanitize(self) -> ToolOutcome {
        match self {
            Self::Allowed(by) => ToolOutcome::Allowed(by),
            Self::Approved(scope) => ToolOutcome::Approved(scope),
            Self::Denied(by) => ToolOutcome::Denied(match by {
                RawDeniedBy::Declined => DeniedBy::Declined,
                RawDeniedBy::Limit => DeniedBy::Limit,
                RawDeniedBy::Repeat => DeniedBy::Repeat,
                RawDeniedBy::Other(s) => DeniedBy::Other(SafeText::line(&s)),
            }),
            Self::Blocked(s) => ToolOutcome::Blocked(SafeText::line(&s)),
            Self::Error(s) => ToolOutcome::Error(SafeText::line(&s)),
            Self::Ok { bytes } => ToolOutcome::Ok { bytes },
            Self::Stopped => ToolOutcome::Stopped,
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
        // No wildcard: a new variant does not compile until it is listed here and tested below.
        fn listed(event: &RawEvent) {
            match event {
                RawEvent::Text(_)
                | RawEvent::Reasoning(_)
                | RawEvent::StepStarted
                | RawEvent::StepReset { .. }
                | RawEvent::Note(_)
                | RawEvent::Done { .. }
                | RawEvent::Error(_)
                | RawEvent::ToolStarted { .. }
                | RawEvent::Ask(_)
                | RawEvent::ToolFinished { .. }
                | RawEvent::ToolProgress { .. }
                | RawEvent::ToolkitNote(_)
                | RawEvent::GrantNote(_) => {}
            }
        }
        listed(&RawEvent::StepStarted);
        let hostile = format!("x{ESC}[2Jy\u{200b}");
        let hidden = SafeText::path(&hostile);
        assert_eq!(hidden.as_str(), "x⟨U+001B⟩[2Jy⟨U+200B⟩");
        assert_eq!(
            RawEvent::ToolStarted {
                call_id: hostile.clone(),
                tool: hostile.clone(),
                target: Some(hostile.clone()),
            }
            .sanitize(),
            ChatMsg::ToolStarted {
                call_id: SafeText::line("x·[2Jy"),
                tool: SafeText::line("x·[2Jy"),
                target: Some(hidden.clone()),
            }
        );
        assert_eq!(
            RawEvent::ToolFinished {
                call_id: hostile.clone(),
                outcome: RawToolOutcome::Denied(RawDeniedBy::Other(hostile.clone())),
            }
            .sanitize(),
            ChatMsg::ToolFinished {
                call_id: SafeText::line("x·[2Jy"),
                outcome: ToolOutcome::Denied(DeniedBy::Other(SafeText::line("x·[2Jy"))),
            }
        );
        assert_eq!(
            RawEvent::ToolProgress {
                call_id: hostile.clone(),
                text: hostile.clone(),
            }
            .sanitize(),
            ChatMsg::ToolProgress {
                call_id: SafeText::line("x·[2Jy"),
                text: SafeText::line("x·[2Jy"),
            }
        );
        assert_eq!(
            RawEvent::ToolkitNote(hostile.clone()).sanitize(),
            ChatMsg::ToolkitNote(SafeText::line("x·[2Jy"))
        );
        assert_eq!(
            RawEvent::GrantNote(hostile.clone()).sanitize(),
            ChatMsg::GrantNote(SafeText::line("x·[2Jy"))
        );
        let ask = RawEvent::Ask(RawAskView {
            id: "a1".into(),
            call_id: hostile.clone(),
            tool: hostile.clone(),
            summary: hostile.clone(),
            subjects: vec![RawSubjectView {
                role: SubjectRole::From,
                label: hostile.clone(),
                action: GrantAction::Write,
                covers: Some(hostile.clone()),
                untrusted: Some(hostile.clone()),
                truncated: true,
                changed: false,
            }],
            scopes: vec![Scope::Once, Scope::Session],
            severity: Some(AskSeverity::High),
            arguments: format!("path: {hostile}\nline two"),
            over_cap: false,
            only_once_why: Some(hostile.clone()),
            tainted: true,
            kind: AskKind::Move,
            what: Some(hostile.clone()),
            case: Some(ManageCase::MoveFile),
            overwrite: true,
            create_dirs: false,
        })
        .sanitize();
        let ChatMsg::Ask(view) = ask else {
            panic!("an ask must stay an ask");
        };
        assert_eq!(view.id, AskId("a1".into()));
        assert_eq!(view.call_id, SafeText::line("x·[2Jy"));
        assert_eq!(view.subjects[0].role, SubjectRole::From);
        assert_eq!(view.what, Some(SafeText::line("x·[2Jy")));
        assert_eq!(view.case, Some(ManageCase::MoveFile));
        assert_eq!(view.kind, AskKind::Move);
        assert!(view.overwrite && !view.create_dirs);
        assert_eq!(view.subjects[0].label, hidden);
        assert_eq!(view.subjects[0].covers, Some(hidden));
        assert_eq!(view.subjects[0].untrusted, Some(SafeText::line("x·[2Jy")));
        assert_eq!(view.arguments.as_str(), "path: x·[2Jy\nline two");
        assert_eq!(view.scopes, [Scope::Once, Scope::Session]);
        assert_eq!(
            RawEvent::Text(hostile.clone()).sanitize(),
            ChatMsg::Text(SafeText::multiline("x·[2Jy"))
        );
        assert_eq!(
            RawEvent::Reasoning(hostile.clone()).sanitize(),
            ChatMsg::Reasoning(SafeText::multiline("x·[2Jy"))
        );
        assert_eq!(
            RawEvent::Error(hostile.clone()).sanitize(),
            ChatMsg::Error(SafeText::line("x·[2Jy"))
        );
        assert_eq!(
            RawEvent::Note(hostile.clone()).sanitize(),
            ChatMsg::Note(SafeText::line("x·[2Jy"))
        );
        assert_eq!(
            RawEvent::StepReset {
                note: hostile.clone()
            }
            .sanitize(),
            ChatMsg::StepReset {
                note: SafeText::line("x·[2Jy")
            }
        );
        assert_eq!(RawEvent::StepStarted.sanitize(), ChatMsg::StepStarted);
        let usage = Some(Usage {
            input: 3,
            output: 4,
        });
        for (raw, safe) in [
            (
                RawStop::Note(hostile.clone()),
                Stop::Note(SafeText::line("x·[2Jy")),
            ),
            (
                RawStop::Failure(hostile.clone()),
                Stop::Failure(SafeText::line("x·[2Jy")),
            ),
        ] {
            assert_eq!(
                RawEvent::Done { stop: raw, usage }.sanitize(),
                ChatMsg::Done { stop: safe, usage }
            );
        }
    }

    #[test]
    fn stops_map_one_to_one() {
        for (raw, safe) in [
            (RawStop::Completed, Stop::Completed),
            (RawStop::Stopped, Stop::Stopped),
            (RawStop::Note("n".into()), Stop::Note(SafeText::line("n"))),
            (
                RawStop::Failure("f".into()),
                Stop::Failure(SafeText::line("f")),
            ),
        ] {
            let msg = RawEvent::Done {
                stop: raw,
                usage: None,
            }
            .sanitize();
            assert_eq!(
                msg,
                ChatMsg::Done {
                    stop: safe,
                    usage: None
                }
            );
        }
    }

    #[tokio::test]
    async fn forward_passes_notes_and_steps_and_stops_after_a_done_failure() {
        let (raw_tx, raw_rx) = mpsc::channel(8);
        let (out_tx, mut out_rx) = mpsc::channel(8);
        for event in [
            RawEvent::StepStarted,
            RawEvent::Note("n".into()),
            RawEvent::StepReset { note: "r".into() },
            RawEvent::Done {
                stop: RawStop::Failure("f".into()),
                usage: None,
            },
            RawEvent::Text("late".into()),
        ] {
            raw_tx.send(event).await.unwrap();
        }
        forward(3, raw_rx, out_tx).await;
        let mut got = Vec::new();
        while let Some(envelope) = out_rx.recv().await {
            got.push(envelope.msg);
        }
        assert_eq!(
            got,
            [
                ChatMsg::StepStarted,
                ChatMsg::Note(SafeText::line("n")),
                ChatMsg::StepReset {
                    note: SafeText::line("r")
                },
                ChatMsg::Done {
                    stop: Stop::Failure(SafeText::line("f")),
                    usage: None
                },
            ]
        );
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
                stop: RawStop::Completed,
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

    /// L8: `has_hidden` is set by what `path` escaped, not by the text, which can hold the marker literally.
    #[test]
    fn path_sets_has_hidden_only_when_it_escaped_something() {
        assert!(SafeText::path("a\u{200b}b").has_hidden());
        assert!(!SafeText::path("plain/dir").has_hidden());
        let literal = SafeText::path("⟨U+200B⟩");
        assert!(!literal.has_hidden(), "typed text is not an escape");
        // every escape sets it, in line text and multiline text too: arguments are drawn from those
        assert!(SafeText::line("a\u{200b}b").has_hidden());
        assert!(SafeText::line("a\u{202e}b").has_hidden(), "a bidi override");
        assert!(
            SafeText::line(&format!("a{ESC}b")).has_hidden(),
            "a control"
        );
        assert!(SafeText::multiline(&format!("a{ESC}b")).has_hidden());
        assert!(SafeText::multiline("a\u{202e}b").has_hidden());
        assert!(!SafeText::line("plain text").has_hidden());
        assert!(
            !SafeText::multiline("two\nlines\tand a tab").has_hidden(),
            "newline and tab are kept, not hidden"
        );
        let mut joined = SafeText::path("ok");
        joined.push(&SafeText::path("a\u{200b}"));
        assert!(joined.has_hidden(), "pushing keeps the flag");
    }

    /// ID28: characters drawn as blanks are escaped in a path, never drawn as themselves in line or multiline
    /// text, and set `has_hidden` in all three.
    #[test]
    fn id28_default_ignorable_characters_are_never_drawn_as_blanks() {
        for code in [
            0x3164_u32, 0x115F, 0x1160, 0xFFA0, 0x034F, 0x180B, 0x180F, 0xE0000, 0xE0080, 0x200D,
            0xFE0F, 0x00AD, 0x2028,
        ] {
            let c = char::from_u32(code).unwrap();
            let raw = format!("a{c}b");
            let path = SafeText::path(&raw);
            assert_eq!(
                path.as_str(),
                format!("a⟨U+{code:04X}⟩b"),
                "path U+{code:04X}"
            );
            assert!(path.has_hidden(), "path U+{code:04X}");
            for text in [SafeText::line(&raw), SafeText::multiline(&raw)] {
                assert!(
                    !text.as_str().contains(c),
                    "text U+{code:04X} is not drawn raw"
                );
                assert!(text.has_hidden(), "text U+{code:04X}");
            }
        }
        // a character the sanitizer does not drop is shown escaped, not left as a blank
        let line = SafeText::line("a\u{3164}b");
        assert_eq!(line.as_str(), "a⟨U+3164⟩b");
        assert!(!SafeText::path("αβγ 日本語 é").has_hidden());
    }
}
