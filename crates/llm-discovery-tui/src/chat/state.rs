//! The chat pane's state: the transcript, the request history, the input, scrolling, and the small
//! state machines around them (D35, D58, D59). It is plain data driven by [`ChatState::apply`],
//! [`ChatState::on_msg`] and [`ChatState::tick`], with the time passed in, so tests need no clock.

use std::cell::Cell;
use std::time::{Duration, Instant};

use super::keys::{self, Line};
use super::task::{ChatEnvelope, ChatMsg, SafeText, Stop, Usage};
use super::{ChatTurn, Role};
use crate::input::TextInput;
use crate::keymap::Action;

/// The transcript is capped at this many bytes of rendered text. The request history is not.
pub const TRANSCRIPT_CAP: usize = 1024 * 1024;
/// Streamed text is applied once this much has built up, or at the next tick, whichever comes first.
pub const COALESCE_BYTES: usize = 4096;
/// With no first byte after this long, the label says the model is loading.
pub const LOADING_AFTER: Duration = Duration::from_secs(15);
/// How long a footer flash stays.
pub const FLASH_FOR: Duration = Duration::from_secs(3);
/// How far PgUp and PgDn scroll until the view says how tall it is.
pub const DEFAULT_PAGE: usize = 10;

/// What the footer says to do instead of Esc when nothing is running.
pub const FLASH_CLOSE: &str = "Ctrl-D to close";
/// The question Alt-X and `/new` ask.
pub const CONFIRM_NEW: &str = "Clear this conversation? y/n";
/// The flash when there is nothing to send again.
pub const FLASH_NO_RETRY: &str = "nothing to retry";
/// The flash when a message is sent while a reply is running.
pub const FLASH_BUSY: &str = "a reply is running: Esc to stop it";

/// One block of the transcript.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Entry {
    /// What the user sent.
    User(SafeText),
    /// What the model said.
    Assistant(SafeText),
    /// What the model reasoned.
    Reasoning(SafeText),
    /// A tool the model asked for. Tools are not run in this pane.
    Tool {
        /// The name.
        name: SafeText,
        /// The arguments.
        arguments: SafeText,
    },
    /// A line from the pane itself or about the reply: how it ended, usage.
    Note(SafeText),
    /// The turn failed or could not start. Drawn as an error.
    Error(SafeText),
}

impl Entry {
    fn len(&self) -> usize {
        match self {
            Self::User(t)
            | Self::Assistant(t)
            | Self::Reasoning(t)
            | Self::Note(t)
            | Self::Error(t) => t.len(),
            Self::Tool { name, arguments } => name.len() + arguments.len(),
        }
    }
}

/// What the spinner label says.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    /// Nothing is running.
    Idle,
    /// A reply is running.
    Generating,
    /// A reply is running and the first byte has not come for [`LOADING_AFTER`].
    Loading,
}

/// What the caller must do after an action. The state has already changed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    /// Nothing more.
    None,
    /// Start a turn from [`ChatState::history`] with this generation. When `cancel_previous` is set, a
    /// turn was running: stop it first.
    Start {
        /// The new turn's generation.
        generation: u64,
        /// Whether a running turn must be stopped first.
        cancel_previous: bool,
    },
    /// Stop the running turn.
    Stop,
    /// Close the chat. When `cancel` is set, stop the running turn.
    Close {
        /// Whether a running turn must be stopped.
        cancel: bool,
    },
    /// Open the help modal.
    Help,
    /// The conversation was cleared. When `cancel` is set, stop the running turn.
    Cleared {
        /// Whether a running turn must be stopped.
        cancel: bool,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Text,
    Reasoning,
}

/// Where the current model step's output starts, so a reset can drop exactly that (§3.10).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StepMark {
    /// The absolute index of the first entry of the step: it counts the entries trimmed from the
    /// front, so trimming does not move the mark.
    index: usize,
    /// How many bytes of the turn's reply text were there before the step.
    assistant_len: usize,
}

/// The chat for one model.
#[derive(Debug)]
pub struct ChatState {
    entries: Vec<Entry>,
    bytes: usize,
    trimmed: bool,
    /// The last message sent, for retry and for giving it back when a turn cannot start.
    last_user: Option<String>,
    /// What `last_user` was before the turn that is starting, to restore on a failed start.
    previous_user: Option<String>,
    /// Entries removed from the front of `entries` to stay under the cap.
    trimmed_entries: usize,
    step_mark: Option<StepMark>,
    /// Temporary: the client backend still reads the whole history until step 8 deletes it.
    history: Vec<ChatTurn>,
    input: TextInput,
    show_reasoning: bool,
    confirm_new: bool,
    generation: u64,
    streaming: bool,
    started: Option<Instant>,
    first_byte: Option<Instant>,
    pending: Option<(Kind, SafeText)>,
    assistant: String,
    // Lines up from the bottom. The view reads and corrects it while drawing, hence the cells.
    scroll: Cell<usize>,
    last_total: Cell<usize>,
    page: Cell<usize>,
    follow: bool,
    new_below: bool,
    flash: Option<(String, Instant)>,
    usage: Option<Usage>,
    notice: Option<SafeText>,
}

impl Default for ChatState {
    fn default() -> Self {
        Self::new()
    }
}

impl ChatState {
    /// An empty chat.
    #[must_use]
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
            bytes: 0,
            trimmed: false,
            last_user: None,
            previous_user: None,
            trimmed_entries: 0,
            step_mark: None,
            history: Vec::new(),
            input: TextInput::default(),
            show_reasoning: false,
            confirm_new: false,
            generation: 0,
            streaming: false,
            started: None,
            first_byte: None,
            pending: None,
            assistant: String::new(),
            scroll: Cell::new(0),
            last_total: Cell::new(0),
            page: Cell::new(DEFAULT_PAGE),
            follow: true,
            new_below: false,
            flash: None,
            usage: None,
            notice: None,
        }
    }

    // --- Reading ---

    /// The transcript.
    #[must_use]
    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    /// The last message sent: what retry runs again.
    #[must_use]
    pub fn last_user(&self) -> Option<&str> {
        self.last_user.as_deref()
    }

    /// The turns to send, oldest first. Temporary: only the client backend uses it, and it goes
    /// with that backend (step 8).
    #[must_use]
    pub fn history(&self) -> &[ChatTurn] {
        &self.history
    }

    /// The input line.
    #[must_use]
    pub fn input(&self) -> &TextInput {
        &self.input
    }

    /// Whether reasoning is shown.
    #[must_use]
    pub fn show_reasoning(&self) -> bool {
        self.show_reasoning
    }

    /// Whether "Clear this conversation? y/n" is waiting for an answer.
    #[must_use]
    pub fn confirming_new(&self) -> bool {
        self.confirm_new
    }

    /// The current generation. An envelope with another one is stale.
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Whether a reply is running.
    #[must_use]
    pub fn streaming(&self) -> bool {
        self.streaming
    }

    /// Whether the view follows the newest text.
    #[must_use]
    pub fn follow(&self) -> bool {
        self.follow
    }

    /// Lines scrolled up from the bottom.
    #[must_use]
    pub fn scroll(&self) -> usize {
        self.scroll.get()
    }

    /// The key notice (D34): why no key was sent, shown above the transcript.
    #[must_use]
    pub fn notice(&self) -> Option<&SafeText> {
        self.notice.as_ref()
    }

    /// Sets or clears the key notice.
    pub fn set_notice(&mut self, notice: Option<&str>) {
        self.notice = notice.map(SafeText::line);
    }

    /// A counter that advances about every 100 ms while a reply runs, for the spinner frame.
    #[must_use]
    pub fn spinner_phase(&self, now: Instant) -> usize {
        self.started.map_or(0, |s| {
            usize::try_from(now.saturating_duration_since(s).as_millis() / 100).unwrap_or(0)
        })
    }

    /// Whether text arrived below the part being read.
    #[must_use]
    pub fn new_below(&self) -> bool {
        self.new_below
    }

    /// Whether the oldest text was dropped to stay under the cap.
    #[must_use]
    pub fn trimmed(&self) -> bool {
        self.trimmed
    }

    /// The usage of the last finished reply.
    #[must_use]
    pub fn usage(&self) -> Option<Usage> {
        self.usage
    }

    /// Bytes of rendered transcript text.
    #[must_use]
    pub fn transcript_bytes(&self) -> usize {
        self.bytes
    }

    /// The spinner label state at `now`.
    #[must_use]
    pub fn status(&self, now: Instant) -> Status {
        if !self.streaming {
            return Status::Idle;
        }
        match (self.first_byte, self.started) {
            (None, Some(started)) if now.saturating_duration_since(started) >= LOADING_AFTER => {
                Status::Loading
            }
            _ => Status::Generating,
        }
    }

    /// The footer flash, while it lasts.
    #[must_use]
    pub fn flash(&self, now: Instant) -> Option<&str> {
        self.flash
            .as_ref()
            .filter(|(_, until)| now < *until)
            .map(|(text, _)| text.as_str())
    }

    // --- The view tells the state how big it is ---

    /// How many lines PgUp and PgDn move: the height of the transcript area.
    pub fn set_page(&self, rows: usize) {
        self.page.set(rows.max(1));
    }

    /// Keeps the scroll within what the view can show.
    pub fn clamp_scroll(&self, max: usize) {
        self.scroll.set(self.scroll.get().min(max));
    }

    /// Called by the view with the number of rendered rows and the rows it can show. Returns the first
    /// row to draw. While the user is reading older text, rows added below move the scroll offset
    /// with them so the text does not slide.
    #[must_use]
    pub fn window(&self, total: usize, height: usize) -> usize {
        let limit = total.saturating_sub(height);
        if self.follow {
            self.scroll.set(0);
        } else if total > self.last_total.get() {
            self.scroll
                .set(self.scroll.get() + (total - self.last_total.get()));
        }
        self.last_total.set(total);
        self.set_page(height);
        self.clamp_scroll(limit);
        limit - self.scroll.get()
    }

    // --- Input ---

    /// Takes an action in chat mode.
    pub fn apply(&mut self, action: Action, now: Instant) -> Outcome {
        if self.confirm_new {
            return self.answer_new(action, now);
        }
        match action {
            Action::Insert(_)
            | Action::Backspace
            | Action::Delete
            | Action::CursorLeft
            | Action::CursorRight
            | Action::CursorHome
            | Action::CursorEnd => {
                self.input.apply(action);
                Outcome::None
            }
            Action::ChatSend => self.send(now),
            Action::ChatStop => {
                if self.streaming {
                    self.halt(Some("stopped"));
                    Outcome::Stop
                } else {
                    self.set_flash(FLASH_CLOSE, now);
                    Outcome::None
                }
            }
            Action::ChatClose => {
                if self.input.text().is_empty() {
                    let cancel = self.streaming;
                    if cancel {
                        self.halt(Some("stopped: the chat was closed"));
                    }
                    Outcome::Close { cancel }
                } else {
                    self.input.apply(Action::Delete);
                    Outcome::None
                }
            }
            Action::ChatReasoning => {
                self.show_reasoning = !self.show_reasoning;
                Outcome::None
            }
            Action::ChatRetry => self.retry(now),
            Action::ChatNew => {
                self.confirm_new = true;
                Outcome::None
            }
            Action::ChatHelp => Outcome::Help,
            Action::PageUp => {
                self.scroll_up(self.page.get());
                Outcome::None
            }
            Action::PageDown => {
                self.scroll_down(self.page.get());
                Outcome::None
            }
            Action::End => {
                if self.input.text().is_empty() {
                    self.scroll.set(0);
                    self.follow = true;
                    self.new_below = false;
                } else {
                    self.input.apply(Action::CursorEnd);
                }
                Outcome::None
            }
            _ => Outcome::None,
        }
    }

    fn answer_new(&mut self, action: Action, now: Instant) -> Outcome {
        self.confirm_new = false;
        match action {
            Action::Insert('y' | 'Y') => {
                let cancel = self.streaming;
                if cancel {
                    self.halt(None);
                }
                self.entries.clear();
                self.history.clear();
                self.last_user = None;
                self.previous_user = None;
                self.trimmed_entries = 0;
                self.step_mark = None;
                self.bytes = 0;
                self.trimmed = false;
                self.pending = None;
                self.usage = None;
                self.scroll.set(0);
                self.follow = true;
                self.new_below = false;
                // Late text from the cleared turn must not land in the new conversation.
                self.generation += 1;
                Outcome::Cleared { cancel }
            }
            Action::Insert('n' | 'N') | Action::ChatStop => {
                self.set_flash("kept this conversation", now);
                Outcome::None
            }
            // Any other key answers "no" and is not acted on.
            _ => Outcome::None,
        }
    }

    fn send(&mut self, now: Instant) -> Outcome {
        let line = self.input.text().to_owned();
        match keys::parse(&line) {
            Line::Command(action) => {
                self.input = TextInput::default();
                self.apply(action, now)
            }
            Line::Send(text) => {
                if text.trim().is_empty() {
                    return Outcome::None;
                }
                if self.streaming {
                    self.set_flash(FLASH_BUSY, now);
                    return Outcome::None;
                }
                self.input = TextInput::default();
                self.history.push(ChatTurn::user(text.clone()));
                self.push_entry(Entry::User(SafeText::multiline(&text)));
                self.previous_user = self.last_user.replace(text);
                self.begin(now, false)
            }
        }
    }

    fn retry(&mut self, now: Instant) -> Outcome {
        let Some(last_user) = self.history.iter().rposition(|t| t.role == Role::User) else {
            self.set_flash(FLASH_NO_RETRY, now);
            return Outcome::None;
        };
        let cancel = self.streaming;
        if cancel {
            self.discard_partial();
        }
        self.previous_user.clone_from(&self.last_user);
        self.history.truncate(last_user + 1);
        if let Some(at) = self
            .entries
            .iter()
            .rposition(|e| matches!(e, Entry::User(_)))
        {
            for gone in self.entries.drain(at + 1..) {
                self.bytes = self.bytes.saturating_sub(gone.len());
            }
        }
        self.begin(now, cancel)
    }

    fn begin(&mut self, now: Instant, cancel_previous: bool) -> Outcome {
        self.generation += 1;
        self.streaming = true;
        self.started = Some(now);
        self.first_byte = None;
        self.step_mark = None;
        self.pending = None;
        self.assistant.clear();
        self.usage = None;
        self.scroll.set(0);
        self.follow = true;
        self.new_below = false;
        Outcome::Start {
            generation: self.generation,
            cancel_previous,
        }
    }

    /// The backend refused to start the turn. The message goes back to the input, and the reason is
    /// shown in the transcript.
    pub fn start_failed(&mut self, reason: &str) {
        if !self.streaming {
            return;
        }
        self.streaming = false;
        self.generation += 1;
        self.last_user = self.previous_user.take();
        if let Some(turn) = self.history.pop()
            && turn.role == Role::User
        {
            if let Some(at) = self
                .entries
                .iter()
                .rposition(|e| matches!(e, Entry::User(_)))
            {
                let gone = self.entries.remove(at);
                self.bytes = self.bytes.saturating_sub(gone.len());
            }
            self.input = TextInput::new(&turn.text);
        }
        let note = format!("could not start: {}", SafeText::line(reason).as_str());
        self.push_entry(Entry::Error(SafeText::line(&note)));
    }

    // --- Scrolling ---

    fn scroll_up(&mut self, lines: usize) {
        self.scroll.set(self.scroll.get().saturating_add(lines));
        self.follow = false;
    }

    fn scroll_down(&mut self, lines: usize) {
        self.scroll.set(self.scroll.get().saturating_sub(lines));
        if self.scroll.get() == 0 {
            self.follow = true;
            self.new_below = false;
        }
    }

    // --- Messages from the turn ---

    /// Takes a message from a turn. A message from another generation is dropped. Returns whether
    /// something visible changed.
    pub fn on_msg(&mut self, envelope: ChatEnvelope, now: Instant) -> bool {
        if envelope.generation != self.generation || !self.streaming {
            return false;
        }
        match envelope.msg {
            ChatMsg::Text(t) => {
                self.first_byte.get_or_insert(now);
                self.coalesce(Kind::Text, t)
            }
            ChatMsg::Reasoning(t) => {
                self.first_byte.get_or_insert(now);
                self.coalesce(Kind::Reasoning, t)
            }
            ChatMsg::ToolCall { name, arguments } => {
                self.flush();
                self.push_entry(Entry::Tool { name, arguments });
                true
            }
            ChatMsg::StepStarted => {
                self.flush();
                self.step_mark = Some(StepMark {
                    index: self.trimmed_entries + self.entries.len(),
                    assistant_len: self.assistant.len(),
                });
                false
            }
            ChatMsg::StepReset { note } => {
                self.reset_step();
                self.push_entry(Entry::Note(note));
                true
            }
            ChatMsg::Note(note) => {
                self.flush();
                self.push_entry(Entry::Note(note));
                true
            }
            ChatMsg::Done {
                stop: Stop::Failure(text),
                ..
            } => {
                self.flush();
                self.discard_partial();
                let note = format!("error: {}", text.as_str());
                self.push_entry(Entry::Error(SafeText::line(&note)));
                true
            }
            ChatMsg::Done { stop, usage } => {
                self.flush();
                self.finish_turn();
                match stop {
                    Stop::Completed | Stop::Failure(_) => {}
                    Stop::Stopped => self.push_entry(Entry::Note(SafeText::line("stopped"))),
                    Stop::Note(note) => self.push_entry(Entry::Note(note)),
                }
                if let Some(u) = usage {
                    self.usage = Some(u);
                    let note = format!("in {} · out {}", u.input, u.output);
                    self.push_entry(Entry::Note(SafeText::line(&note)));
                }
                true
            }
            ChatMsg::Error(text) => {
                self.flush();
                self.discard_partial();
                let note = format!("error: {}", text.as_str());
                self.push_entry(Entry::Error(SafeText::line(&note)));
                true
            }
        }
    }

    fn coalesce(&mut self, kind: Kind, text: SafeText) -> bool {
        let mut changed = false;
        if matches!(&self.pending, Some((k, _)) if *k != kind) {
            self.flush();
            changed = true;
        }
        match &mut self.pending {
            Some((_, buf)) => buf.push(&text),
            None => self.pending = Some((kind, text)),
        }
        if self
            .pending
            .as_ref()
            .is_some_and(|(_, b)| b.len() >= COALESCE_BYTES)
        {
            self.flush();
            changed = true;
        }
        changed
    }

    /// Moves what has been held back into the transcript. Called every tick and before anything that
    /// must see the transcript whole. Returns whether there was anything to move.
    fn flush(&mut self) -> bool {
        let Some((kind, text)) = self.pending.take() else {
            return false;
        };
        if text.is_empty() {
            return false;
        }
        if kind == Kind::Text {
            self.assistant.push_str(text.as_str());
        }
        self.bytes += text.len();
        let appended = match (self.entries.last_mut(), kind) {
            (Some(Entry::Assistant(last)), Kind::Text)
            | (Some(Entry::Reasoning(last)), Kind::Reasoning) => {
                last.push(&text);
                true
            }
            _ => false,
        };
        if !appended {
            self.entries.push(match kind {
                Kind::Text => Entry::Assistant(text),
                Kind::Reasoning => Entry::Reasoning(text),
            });
        }
        self.after_growth();
        true
    }

    /// The step starts over: drops what it held back, what it said and every entry from its mark on.
    /// With no mark (a reset before any step started), only what is held back goes.
    fn reset_step(&mut self) {
        self.pending = None;
        let Some(mark) = self.step_mark else {
            return;
        };
        self.assistant.truncate(mark.assistant_len);
        let from = mark.index.saturating_sub(self.trimmed_entries);
        if from < self.entries.len() {
            let mut notes = Vec::new();
            for gone in self.entries.drain(from..) {
                self.bytes = self.bytes.saturating_sub(gone.len());
                // A note the step itself raised ("no reply yet; trying again") says why it starts over:
                // the user keeps it.
                if matches!(gone, Entry::Note(_)) {
                    notes.push(gone);
                }
            }
            for note in notes {
                self.push_entry(note);
            }
        }
    }

    /// The reply ended well: its text becomes a history turn.
    fn finish_turn(&mut self) {
        if !self.assistant.is_empty() {
            let text = std::mem::take(&mut self.assistant);
            self.history.push(ChatTurn::assistant(text));
        }
        self.streaming = false;
    }

    /// The reply was cut short: what was said so far counts, because the user saw it.
    fn halt(&mut self, note: Option<&str>) {
        self.flush();
        self.finish_turn();
        self.generation += 1;
        if let Some(note) = note {
            self.push_entry(Entry::Note(SafeText::line(note)));
        }
    }

    /// The reply is thrown away: it is not history, and retry will ask again.
    fn discard_partial(&mut self) {
        self.pending = None;
        self.assistant.clear();
        self.streaming = false;
        self.generation += 1;
    }

    fn push_entry(&mut self, entry: Entry) {
        self.bytes += entry.len();
        self.entries.push(entry);
        self.after_growth();
    }

    fn after_growth(&mut self) {
        if !self.follow {
            self.new_below = true;
        }
        while self.bytes > TRANSCRIPT_CAP && self.entries.len() > 1 {
            let gone = self.entries.remove(0);
            self.bytes = self.bytes.saturating_sub(gone.len());
            self.trimmed_entries += 1;
            self.trimmed = true;
        }
        if self.bytes > TRANSCRIPT_CAP
            && let Some(last) = self.entries.last_mut()
        {
            let before = last.len();
            match last {
                Entry::User(t)
                | Entry::Assistant(t)
                | Entry::Reasoning(t)
                | Entry::Note(t)
                | Entry::Error(t) => {
                    t.trim_front(TRANSCRIPT_CAP);
                }
                Entry::Tool { arguments, .. } => arguments.trim_front(TRANSCRIPT_CAP / 2),
            }
            self.bytes = self.bytes.saturating_sub(before - last.len());
            self.trimmed = true;
        }
    }

    // --- Time ---

    fn set_flash(&mut self, text: &str, now: Instant) {
        self.flash = Some((text.to_owned(), now + FLASH_FOR));
    }

    /// Every tick: moves held-back text into the transcript and expires the flash. Returns whether
    /// anything changed on screen.
    pub fn tick(&mut self, now: Instant) -> bool {
        let mut dirty = self.flush();
        if matches!(&self.flash, Some((_, until)) if now >= *until) {
            self.flash = None;
            dirty = true;
        }
        dirty
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t0() -> Instant {
        Instant::now()
    }

    fn typed(chat: &mut ChatState, text: &str, now: Instant) {
        for c in text.chars() {
            chat.apply(Action::Insert(c), now);
        }
    }

    fn text(s: &str) -> ChatMsg {
        ChatMsg::Text(SafeText::multiline(s))
    }

    fn env(chat: &ChatState, msg: ChatMsg) -> ChatEnvelope {
        ChatEnvelope {
            generation: chat.generation(),
            msg,
        }
    }

    fn done(chat: &ChatState) -> ChatEnvelope {
        env(
            chat,
            ChatMsg::Done {
                stop: Stop::Completed,
                usage: None,
            },
        )
    }

    /// Sends "hi" and returns the generation.
    fn send(chat: &mut ChatState, msg: &str, now: Instant) -> u64 {
        typed(chat, msg, now);
        match chat.apply(Action::ChatSend, now) {
            Outcome::Start { generation, .. } => generation,
            other => panic!("not started: {other:?}"),
        }
    }

    fn notes(chat: &ChatState) -> Vec<&str> {
        chat.entries()
            .iter()
            .filter_map(|e| match e {
                Entry::Note(t) | Entry::Error(t) => Some(t.as_str()),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn typing_sending_and_a_streamed_reply() {
        let now = t0();
        let mut chat = ChatState::new();
        let generation = send(&mut chat, "hello", now);
        assert_eq!(generation, 1);
        assert!(chat.streaming());
        assert_eq!(chat.input().text(), "");
        assert_eq!(chat.history(), [ChatTurn::user("hello")]);
        assert!(
            !chat.on_msg(env(&chat, text("Hi ")), now),
            "held until the tick"
        );
        chat.on_msg(env(&chat, text("there")), now);
        assert!(chat.tick(now));
        assert_eq!(
            chat.entries(),
            [
                Entry::User(SafeText::multiline("hello")),
                Entry::Assistant(SafeText::multiline("Hi there")),
            ]
        );
        assert!(chat.on_msg(done(&chat), now));
        assert!(!chat.streaming());
        assert_eq!(
            chat.history(),
            [ChatTurn::user("hello"), ChatTurn::assistant("Hi there")]
        );
    }

    #[test]
    fn empty_and_blank_input_is_not_sent() {
        let now = t0();
        let mut chat = ChatState::new();
        assert_eq!(chat.apply(Action::ChatSend, now), Outcome::None);
        typed(&mut chat, "   ", now);
        assert_eq!(chat.apply(Action::ChatSend, now), Outcome::None);
        assert!(!chat.streaming());
        assert!(chat.history().is_empty());
    }

    #[test]
    fn sending_while_a_reply_runs_keeps_the_text_and_flashes() {
        let now = t0();
        let mut chat = ChatState::new();
        send(&mut chat, "one", now);
        typed(&mut chat, "two", now);
        assert_eq!(chat.apply(Action::ChatSend, now), Outcome::None);
        assert_eq!(chat.input().text(), "two");
        assert_eq!(chat.flash(now), Some(FLASH_BUSY));
        assert_eq!(chat.history().len(), 1);
    }

    #[test]
    fn deltas_are_held_until_the_tick_or_four_kib() {
        let now = t0();
        let mut chat = ChatState::new();
        send(&mut chat, "x", now);
        assert!(!chat.on_msg(env(&chat, text("abc")), now));
        assert_eq!(chat.entries().len(), 1, "held back");
        assert!(chat.tick(now));
        assert_eq!(chat.entries().len(), 2);
        assert!(!chat.tick(now), "nothing left to move");
        // A big delta goes in at once.
        let big = "y".repeat(COALESCE_BYTES);
        assert!(chat.on_msg(env(&chat, text(&big)), now));
        let Some(Entry::Assistant(a)) = chat.entries().last() else {
            panic!("no assistant entry");
        };
        assert_eq!(a.len(), 3 + COALESCE_BYTES);
        // Many small ones reach the threshold together.
        for _ in 0..COALESCE_BYTES {
            chat.on_msg(env(&chat, text("z")), now);
        }
        let Some(Entry::Assistant(a)) = chat.entries().last() else {
            panic!("no assistant entry");
        };
        assert_eq!(a.len(), 3 + 2 * COALESCE_BYTES);
    }

    #[test]
    fn reasoning_and_text_are_separate_entries_in_order() {
        let now = t0();
        let mut chat = ChatState::new();
        send(&mut chat, "x", now);
        chat.on_msg(
            env(&chat, ChatMsg::Reasoning(SafeText::multiline("think"))),
            now,
        );
        chat.on_msg(env(&chat, text("answer")), now);
        chat.on_msg(
            env(&chat, ChatMsg::Reasoning(SafeText::multiline("more"))),
            now,
        );
        chat.tick(now);
        let kinds: Vec<_> = chat
            .entries()
            .iter()
            .map(|e| match e {
                Entry::User(_) => "user",
                Entry::Assistant(_) => "assistant",
                Entry::Reasoning(_) => "reasoning",
                Entry::Tool { .. } => "tool",
                Entry::Note(_) => "note",
                Entry::Error(_) => "error",
            })
            .collect();
        assert_eq!(kinds, ["user", "reasoning", "assistant", "reasoning"]);
        chat.on_msg(done(&chat), now);
        // Reasoning is never history.
        assert_eq!(
            chat.history(),
            [ChatTurn::user("x"), ChatTurn::assistant("answer")]
        );
    }

    #[test]
    fn a_tool_call_is_shown_and_not_history() {
        let now = t0();
        let mut chat = ChatState::new();
        send(&mut chat, "x", now);
        chat.on_msg(
            env(
                &chat,
                ChatMsg::ToolCall {
                    name: SafeText::line("get_weather"),
                    arguments: SafeText::multiline("{\"city\":\"Oslo\"}"),
                },
            ),
            now,
        );
        chat.on_msg(
            env(
                &chat,
                ChatMsg::Done {
                    stop: Stop::Completed,
                    usage: None,
                },
            ),
            now,
        );
        assert!(matches!(chat.entries().last(), Some(Entry::Tool { .. })));
        assert_eq!(chat.history(), [ChatTurn::user("x")]);
        assert!(notes(&chat).is_empty());
    }

    #[test]
    fn how_a_reply_ended_is_noted() {
        let now = t0();
        for (stop, usage, want) in [
            (
                Stop::Note(SafeText::line("truncated (max tokens)")),
                None,
                vec!["truncated (max tokens)"],
            ),
            (
                Stop::Note(SafeText::line("finished: content_filter")),
                None,
                vec!["finished: content_filter"],
            ),
            (Stop::Stopped, None, vec!["stopped"]),
            (
                Stop::Completed,
                Some(Usage {
                    input: 1234,
                    output: 56,
                }),
                vec!["in 1234 · out 56"],
            ),
        ] {
            let mut chat = ChatState::new();
            send(&mut chat, "x", now);
            chat.on_msg(env(&chat, text("a")), now);
            chat.on_msg(env(&chat, ChatMsg::Done { stop, usage }), now);
            assert_eq!(notes(&chat), want);
            assert_eq!(chat.usage(), usage);
        }
    }

    #[test]
    fn an_error_ends_the_turn_and_drops_the_partial_reply_from_history() {
        let now = t0();
        let mut chat = ChatState::new();
        send(&mut chat, "x", now);
        chat.on_msg(env(&chat, text("partial")), now);
        assert!(chat.on_msg(env(&chat, ChatMsg::Error(SafeText::line("boom"))), now));
        assert!(!chat.streaming());
        assert_eq!(chat.history(), [ChatTurn::user("x")]);
        assert_eq!(notes(&chat), ["error: boom"]);
        // The partial text stays on screen: the user saw it.
        assert!(
            chat.entries()
                .iter()
                .any(|e| matches!(e, Entry::Assistant(_)))
        );
    }

    #[test]
    fn stale_generations_and_late_messages_are_dropped() {
        let now = t0();
        let mut chat = ChatState::new();
        let first = send(&mut chat, "x", now);
        let stale = ChatEnvelope {
            generation: first + 5,
            msg: text("stale"),
        };
        assert!(!chat.on_msg(stale, now));
        chat.apply(Action::ChatStop, now);
        // Same generation as before the stop: dropped, because stopping moved it on.
        let late = ChatEnvelope {
            generation: first,
            msg: text("late"),
        };
        assert!(!chat.on_msg(late, now));
        chat.tick(now);
        assert!(!chat.entries().iter().any(|e| matches!(e, Entry::Assistant(t) if t.as_str().contains("late") || t.as_str().contains("stale"))));
        // Nothing is accepted when no reply is running, even with the current generation.
        let idle = env(&chat, text("idle"));
        assert!(!chat.on_msg(idle, now));
    }

    #[test]
    fn esc_stops_a_running_reply_and_keeps_what_was_said() {
        let now = t0();
        let mut chat = ChatState::new();
        send(&mut chat, "x", now);
        chat.on_msg(env(&chat, text("half an ans")), now);
        assert_eq!(chat.apply(Action::ChatStop, now), Outcome::Stop);
        assert!(!chat.streaming());
        assert_eq!(
            chat.history(),
            [ChatTurn::user("x"), ChatTurn::assistant("half an ans")]
        );
        assert_eq!(notes(&chat), ["stopped"]);
    }

    #[test]
    fn esc_when_idle_does_nothing_but_flash_how_to_close() {
        let now = t0();
        let mut chat = ChatState::new();
        assert_eq!(chat.apply(Action::ChatStop, now), Outcome::None);
        assert_eq!(chat.flash(now), Some("Ctrl-D to close"));
        assert!(chat.entries().is_empty());
        // The flash expires on its own.
        assert_eq!(chat.flash(now + FLASH_FOR), None);
        assert!(!chat.tick(now + FLASH_FOR - Duration::from_millis(1)));
        assert!(chat.tick(now + FLASH_FOR));
        assert_eq!(chat.flash(now), None);
        assert!(!chat.tick(now + FLASH_FOR));
    }

    #[test]
    fn ctrl_d_closes_only_on_an_empty_input() {
        let now = t0();
        let mut chat = ChatState::new();
        typed(&mut chat, "abc", now);
        chat.apply(Action::CursorHome, now);
        assert_eq!(chat.apply(Action::ChatClose, now), Outcome::None);
        assert_eq!(chat.input().text(), "bc");
        chat.apply(Action::Delete, now);
        chat.apply(Action::Delete, now);
        assert_eq!(chat.input().text(), "");
        assert_eq!(
            chat.apply(Action::ChatClose, now),
            Outcome::Close { cancel: false }
        );
    }

    #[test]
    fn closing_while_a_reply_runs_stops_it() {
        let now = t0();
        let mut chat = ChatState::new();
        send(&mut chat, "x", now);
        chat.on_msg(env(&chat, text("part")), now);
        assert_eq!(
            chat.apply(Action::ChatClose, now),
            Outcome::Close { cancel: true }
        );
        assert!(!chat.streaming());
        assert_eq!(chat.history().len(), 2);
        // The transcript is kept for when the chat is reopened.
        assert!(chat.entries().len() >= 2);
    }

    #[test]
    fn the_reasoning_toggle_flips() {
        let now = t0();
        let mut chat = ChatState::new();
        assert!(!chat.show_reasoning());
        chat.apply(Action::ChatReasoning, now);
        assert!(chat.show_reasoning());
        chat.apply(Action::ChatReasoning, now);
        assert!(!chat.show_reasoning());
    }

    #[test]
    fn help_is_an_outcome_for_the_app() {
        assert_eq!(
            ChatState::new().apply(Action::ChatHelp, t0()),
            Outcome::Help
        );
    }

    #[test]
    fn retry_with_nothing_sent_flashes() {
        let now = t0();
        let mut chat = ChatState::new();
        assert_eq!(chat.apply(Action::ChatRetry, now), Outcome::None);
        assert_eq!(chat.flash(now), Some("nothing to retry"));
    }

    #[test]
    fn retry_asks_again_and_drops_the_old_answer() {
        let now = t0();
        let mut chat = ChatState::new();
        send(&mut chat, "first", now);
        chat.on_msg(env(&chat, text("A1")), now);
        chat.on_msg(done(&chat), now);
        send(&mut chat, "second", now);
        chat.on_msg(env(&chat, text("A2")), now);
        chat.on_msg(done(&chat), now);
        let before = chat.generation();
        let out = chat.apply(Action::ChatRetry, now);
        assert_eq!(
            out,
            Outcome::Start {
                generation: before + 1,
                cancel_previous: false
            }
        );
        assert_eq!(
            chat.history(),
            [
                ChatTurn::user("first"),
                ChatTurn::assistant("A1"),
                ChatTurn::user("second")
            ]
        );
        assert!(matches!(chat.entries().last(), Some(Entry::User(_))));
        assert!(chat.streaming());
    }

    #[test]
    fn retry_during_a_stream_cancels_then_resends() {
        let now = t0();
        let mut chat = ChatState::new();
        send(&mut chat, "q", now);
        chat.on_msg(env(&chat, text("part")), now);
        let before = chat.generation();
        let out = chat.apply(Action::ChatRetry, now);
        assert_eq!(
            out,
            Outcome::Start {
                generation: before + 2,
                cancel_previous: true
            }
        );
        // The partial answer is not history, and late text from the old turn is dropped.
        assert_eq!(chat.history(), [ChatTurn::user("q")]);
        let old = ChatEnvelope {
            generation: before,
            msg: text("late"),
        };
        assert!(!chat.on_msg(old, now));
    }

    #[test]
    fn new_asks_first_and_yes_clears() {
        let now = t0();
        let mut chat = ChatState::new();
        send(&mut chat, "x", now);
        chat.on_msg(env(&chat, text("a")), now);
        chat.on_msg(done(&chat), now);
        assert_eq!(chat.apply(Action::ChatNew, now), Outcome::None);
        assert!(chat.confirming_new());
        assert_eq!(
            chat.apply(Action::Insert('y'), now),
            Outcome::Cleared { cancel: false }
        );
        assert!(!chat.confirming_new());
        assert!(chat.entries().is_empty());
        assert!(chat.history().is_empty());
        assert_eq!(chat.transcript_bytes(), 0);
        // The answer was not typed into the input.
        assert_eq!(chat.input().text(), "");
    }

    #[test]
    fn new_and_no_keeps_everything() {
        let now = t0();
        for no in [Action::Insert('n'), Action::Insert('N'), Action::ChatStop] {
            let mut chat = ChatState::new();
            send(&mut chat, "x", now);
            chat.on_msg(done(&chat), now);
            chat.apply(Action::ChatNew, now);
            assert_eq!(chat.apply(no, now), Outcome::None);
            assert!(!chat.confirming_new());
            assert_eq!(chat.history().len(), 1);
            assert_eq!(chat.input().text(), "");
        }
    }

    #[test]
    fn any_other_key_answers_no_and_is_not_acted_on() {
        let now = t0();
        let mut chat = ChatState::new();
        send(&mut chat, "x", now);
        chat.on_msg(done(&chat), now);
        chat.apply(Action::ChatNew, now);
        assert_eq!(chat.apply(Action::Insert('q'), now), Outcome::None);
        assert!(!chat.confirming_new());
        assert_eq!(chat.input().text(), "");
        assert_eq!(chat.history().len(), 1);
    }

    #[test]
    fn new_while_streaming_cancels_and_clears_on_yes() {
        let now = t0();
        let mut chat = ChatState::new();
        send(&mut chat, "x", now);
        chat.on_msg(env(&chat, text("part")), now);
        let before = chat.generation();
        chat.apply(Action::ChatNew, now);
        assert!(chat.streaming(), "asking does not stop the reply");
        assert_eq!(
            chat.apply(Action::Insert('y'), now),
            Outcome::Cleared { cancel: true }
        );
        assert!(!chat.streaming());
        assert!(chat.history().is_empty());
        assert!(chat.generation() > before + 1);
    }

    #[test]
    fn typed_commands_run_instead_of_sending() {
        let now = t0();
        let mut chat = ChatState::new();
        typed(&mut chat, "/reasoning", now);
        assert_eq!(chat.apply(Action::ChatSend, now), Outcome::None);
        assert!(chat.show_reasoning());
        assert_eq!(chat.input().text(), "");
        typed(&mut chat, "/help", now);
        assert_eq!(chat.apply(Action::ChatSend, now), Outcome::Help);
        typed(&mut chat, "/retry", now);
        assert_eq!(chat.apply(Action::ChatSend, now), Outcome::None);
        assert_eq!(chat.flash(now), Some("nothing to retry"));
        typed(&mut chat, "/new", now);
        chat.apply(Action::ChatSend, now);
        assert!(chat.confirming_new());
    }

    #[test]
    fn a_typed_new_while_streaming_behaves_like_alt_x() {
        let now = t0();
        let mut chat = ChatState::new();
        send(&mut chat, "x", now);
        chat.on_msg(env(&chat, text("part")), now);
        typed(&mut chat, "/new", now);
        assert_eq!(chat.apply(Action::ChatSend, now), Outcome::None);
        assert!(chat.confirming_new());
        assert!(chat.streaming());
        assert_eq!(
            chat.apply(Action::Insert('y'), now),
            Outcome::Cleared { cancel: true }
        );
    }

    #[test]
    fn a_doubled_slash_is_sent_with_one_and_other_slashes_as_typed() {
        let now = t0();
        let mut chat = ChatState::new();
        send(&mut chat, "//new", now);
        assert_eq!(chat.history(), [ChatTurn::user("/new")]);
        let mut chat = ChatState::new();
        send(&mut chat, "/news today", now);
        assert_eq!(chat.history(), [ChatTurn::user("/news today")]);
    }

    #[test]
    fn the_label_changes_to_loading_after_fifteen_seconds_without_a_first_byte() {
        let now = t0();
        let mut chat = ChatState::new();
        assert_eq!(chat.status(now), Status::Idle);
        send(&mut chat, "x", now);
        assert_eq!(chat.status(now), Status::Generating);
        assert_eq!(
            chat.status(now + LOADING_AFTER - Duration::from_millis(1)),
            Status::Generating
        );
        assert_eq!(chat.status(now + LOADING_AFTER), Status::Loading);
        // Once a byte has come, it never says loading.
        chat.on_msg(env(&chat, text("a")), now + Duration::from_secs(20));
        assert_eq!(
            chat.status(now + Duration::from_secs(60)),
            Status::Generating
        );
        chat.on_msg(done(&chat), now);
        assert_eq!(chat.status(now + Duration::from_secs(60)), Status::Idle);
    }

    #[test]
    fn scrolling_up_stops_following_and_end_resumes() {
        let now = t0();
        let mut chat = ChatState::new();
        chat.set_page(5);
        send(&mut chat, "x", now);
        assert!(chat.follow());
        chat.apply(Action::PageUp, now);
        assert_eq!((chat.scroll(), chat.follow()), (5, false));
        chat.on_msg(env(&chat, text("new text")), now);
        chat.tick(now);
        assert!(chat.new_below());
        chat.apply(Action::PageDown, now);
        assert_eq!((chat.scroll(), chat.follow()), (0, true));
        assert!(!chat.new_below());
        chat.apply(Action::PageUp, now);
        chat.apply(Action::PageUp, now);
        chat.clamp_scroll(7);
        assert_eq!(chat.scroll(), 7);
        chat.apply(Action::End, now);
        assert_eq!(
            (chat.scroll(), chat.follow(), chat.new_below()),
            (0, true, false)
        );
    }

    #[test]
    fn end_with_text_in_the_input_moves_the_cursor_instead() {
        let now = t0();
        let mut chat = ChatState::new();
        chat.apply(Action::PageUp, now);
        typed(&mut chat, "abc", now);
        chat.apply(Action::CursorHome, now);
        chat.apply(Action::End, now);
        assert_eq!(chat.input().cursor(), 3);
        assert!(!chat.follow(), "the scroll position is untouched");
    }

    #[test]
    fn a_new_send_returns_to_the_bottom() {
        let now = t0();
        let mut chat = ChatState::new();
        chat.apply(Action::PageUp, now);
        send(&mut chat, "x", now);
        assert_eq!((chat.scroll(), chat.follow()), (0, true));
    }

    #[test]
    fn the_transcript_is_capped_but_the_history_is_not() {
        let now = t0();
        let mut chat = ChatState::new();
        let chunk = "x".repeat(300 * 1024);
        for i in 0..6 {
            send(&mut chat, &format!("q{i}"), now);
            chat.on_msg(env(&chat, text(&chunk)), now);
            chat.tick(now);
            chat.on_msg(done(&chat), now);
        }
        assert!(
            chat.transcript_bytes() <= TRANSCRIPT_CAP,
            "{}",
            chat.transcript_bytes()
        );
        assert!(chat.trimmed());
        assert_eq!(chat.history().len(), 12, "the request history is whole");
        let sum: usize = chat.entries().iter().map(Entry::len).sum();
        assert_eq!(sum, chat.transcript_bytes());
    }

    #[test]
    fn one_huge_reply_is_trimmed_from_the_front() {
        let now = t0();
        let mut chat = ChatState::new();
        send(&mut chat, "x", now);
        let big = "é".repeat(TRANSCRIPT_CAP);
        chat.on_msg(env(&chat, text(&big)), now);
        chat.tick(now);
        assert!(chat.transcript_bytes() <= TRANSCRIPT_CAP);
        assert!(chat.trimmed());
        let Some(Entry::Assistant(a)) = chat.entries().last() else {
            panic!("no assistant entry");
        };
        assert!(a.as_str().chars().all(|c| c == 'é'));
        // The history keeps the whole reply.
        chat.on_msg(done(&chat), now);
        assert_eq!(chat.history()[1].text.len(), big.len());
    }

    #[test]
    fn a_failed_start_gives_the_message_back_and_says_why() {
        let now = t0();
        let mut chat = ChatState::new();
        send(&mut chat, "keep me", now);
        chat.start_failed("chat is not built in (install with default features)\u{1b}[2J");
        assert!(!chat.streaming());
        assert!(chat.history().is_empty());
        assert_eq!(chat.input().text(), "keep me");
        assert_eq!(
            notes(&chat),
            ["could not start: chat is not built in (install with default features)·[2J"]
        );
        assert!(!chat.entries().iter().any(|e| matches!(e, Entry::User(_))));
        // Nothing is running, so a second call changes nothing.
        let len = chat.entries().len();
        chat.start_failed("again");
        assert_eq!(chat.entries().len(), len);
    }

    #[test]
    fn user_text_with_a_pasted_control_character_is_safe_in_the_transcript() {
        let now = t0();
        let mut chat = ChatState::new();
        // The keymap never inserts controls; the transcript copy is sanitized anyway.
        chat.input = TextInput::new("a\u{1b}[31mb");
        chat.apply(Action::ChatSend, now);
        let Some(Entry::User(u)) = chat.entries().first() else {
            panic!("no user entry");
        };
        assert!(!u.as_str().contains('\u{1b}'));
    }

    fn step_started(chat: &mut ChatState, now: Instant) {
        assert!(!chat.on_msg(env(chat, ChatMsg::StepStarted), now));
    }

    fn reset(chat: &mut ChatState, note: &str, now: Instant) {
        assert!(chat.on_msg(
            env(
                chat,
                ChatMsg::StepReset {
                    note: SafeText::line(note)
                }
            ),
            now
        ));
    }

    #[test]
    fn the_last_user_message_follows_send_retry_and_clear() {
        let now = t0();
        let mut chat = ChatState::new();
        assert_eq!(chat.last_user(), None);
        assert_eq!(chat.apply(Action::ChatRetry, now), Outcome::None);
        assert_eq!(chat.flash(now), Some(FLASH_NO_RETRY));
        send(&mut chat, "first", now);
        chat.on_msg(done(&chat), now);
        send(&mut chat, "second", now);
        assert_eq!(chat.last_user(), Some("second"));
        chat.on_msg(done(&chat), now);
        assert!(matches!(
            chat.apply(Action::ChatRetry, now),
            Outcome::Start {
                cancel_previous: false,
                ..
            }
        ));
        assert_eq!(chat.last_user(), Some("second"));
        chat.on_msg(done(&chat), now);
        chat.apply(Action::ChatNew, now);
        chat.apply(Action::Insert('y'), now);
        assert_eq!(chat.last_user(), None);
    }

    #[test]
    fn a_failed_start_puts_the_previous_last_user_back() {
        let now = t0();
        let mut chat = ChatState::new();
        send(&mut chat, "first", now);
        chat.on_msg(done(&chat), now);
        send(&mut chat, "second", now);
        chat.start_failed("no");
        assert_eq!(chat.last_user(), Some("first"));
        assert_eq!(chat.input().text(), "second");
        // A retry that cannot start keeps its message as the one to retry.
        chat.input = TextInput::default();
        chat.apply(Action::ChatRetry, now);
        chat.start_failed("no");
        assert_eq!(chat.last_user(), Some("first"));
    }

    #[test]
    fn a_step_reset_drops_the_step_and_keeps_what_came_before() {
        let now = t0();
        let mut chat = ChatState::new();
        send(&mut chat, "q", now);
        step_started(&mut chat, now);
        chat.on_msg(env(&chat, text("bad ")), now);
        chat.on_msg(env(&chat, ChatMsg::Reasoning(SafeText::line("hmm"))), now);
        chat.tick(now);
        reset(&mut chat, "the reply started over", now);
        let before = chat.transcript_bytes();
        let sum: usize = chat.entries().iter().map(Entry::len).sum();
        assert_eq!(before, sum);
        assert_eq!(chat.entries().len(), 2);
        assert!(matches!(chat.entries()[0], Entry::User(_)));
        assert_eq!(notes(&chat), ["the reply started over"]);
        // The new step's text is the whole reply.
        step_started(&mut chat, now);
        chat.on_msg(env(&chat, text("good")), now);
        chat.on_msg(done(&chat), now);
        assert_eq!(
            chat.history(),
            [ChatTurn::user("q"), ChatTurn::assistant("good")]
        );
    }

    #[test]
    fn a_retry_note_raised_inside_the_step_survives_its_reset() {
        let now = t0();
        let mut chat = ChatState::new();
        send(&mut chat, "q", now);
        step_started(&mut chat, now);
        chat.on_msg(env(&chat, text("partial")), now);
        chat.on_msg(
            env(
                &chat,
                ChatMsg::Note(SafeText::line("no reply yet; trying again")),
            ),
            now,
        );
        reset(&mut chat, "the reply started over", now);
        assert_eq!(
            notes(&chat),
            ["no reply yet; trying again", "the reply started over"]
        );
        assert!(
            !chat
                .entries()
                .iter()
                .any(|e| matches!(e, Entry::Assistant(_)))
        );
        let sum: usize = chat.entries().iter().map(Entry::len).sum();
        assert_eq!(sum, chat.transcript_bytes());
    }

    #[test]
    fn a_step_reset_keeps_the_reply_text_of_earlier_steps() {
        let now = t0();
        let mut chat = ChatState::new();
        send(&mut chat, "q", now);
        step_started(&mut chat, now);
        chat.on_msg(env(&chat, text("one ")), now);
        step_started(&mut chat, now);
        chat.on_msg(env(&chat, text("two")), now);
        reset(&mut chat, "again", now);
        chat.on_msg(env(&chat, text("three")), now);
        chat.on_msg(done(&chat), now);
        assert_eq!(chat.history()[1].text, "one three");
    }

    #[test]
    fn a_step_reset_with_no_step_started_only_drops_what_is_held_back() {
        let now = t0();
        let mut chat = ChatState::new();
        send(&mut chat, "q", now);
        chat.on_msg(env(&chat, text("held")), now);
        reset(&mut chat, "r", now);
        assert_eq!(chat.entries().len(), 2);
        assert!(matches!(chat.entries()[1], Entry::Note(_)));
    }

    #[test]
    fn the_step_mark_survives_trimming_from_the_front() {
        let now = t0();
        let mut chat = ChatState::new();
        send(&mut chat, "q", now);
        step_started(&mut chat, now);
        // Fill the cap with tool entries after the mark, so the front is trimmed past it.
        let line = "n".repeat(100 * 1024);
        for _ in 0..12 {
            chat.on_msg(
                env(
                    &chat,
                    ChatMsg::ToolCall {
                        name: SafeText::line("t"),
                        arguments: SafeText::multiline(&line),
                    },
                ),
                now,
            );
        }
        assert!(chat.trimmed());
        reset(&mut chat, "r", now);
        // Everything from the mark on is gone, and only the reset note is left.
        assert_eq!(notes(&chat), ["r"]);
        assert_eq!(chat.entries().len(), 1);
        let sum: usize = chat.entries().iter().map(Entry::len).sum();
        assert_eq!(sum, chat.transcript_bytes());
    }

    #[test]
    fn only_text_and_reasoning_end_the_loading_wait() {
        let now = t0();
        let mut chat = ChatState::new();
        send(&mut chat, "x", now);
        let later = now + LOADING_AFTER;
        step_started(&mut chat, later);
        chat.on_msg(env(&chat, ChatMsg::Note(SafeText::line("retrying"))), later);
        assert_eq!(chat.status(later), Status::Loading);
        chat.on_msg(env(&chat, ChatMsg::Reasoning(SafeText::line("t"))), later);
        assert_eq!(chat.status(later), Status::Generating);
    }

    #[test]
    fn a_stopped_done_says_stopped_and_a_failed_done_is_an_error() {
        let now = t0();
        let mut chat = ChatState::new();
        send(&mut chat, "x", now);
        chat.on_msg(env(&chat, text("part")), now);
        chat.on_msg(
            env(
                &chat,
                ChatMsg::Done {
                    stop: Stop::Failure(SafeText::line("boom")),
                    usage: None,
                },
            ),
            now,
        );
        assert!(!chat.streaming());
        assert!(
            matches!(chat.entries().last(), Some(Entry::Error(e)) if e.as_str() == "error: boom")
        );
        assert_eq!(chat.history(), [ChatTurn::user("x")]);
    }

    #[test]
    fn unrelated_actions_do_nothing() {
        let now = t0();
        let mut chat = ChatState::new();
        assert_eq!(chat.apply(Action::Quit, now), Outcome::None);
        assert_eq!(chat.apply(Action::StartScan, now), Outcome::None);
        assert!(chat.entries().is_empty());
    }
}
