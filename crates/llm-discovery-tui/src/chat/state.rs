//! The chat pane's state: the transcript, the last message sent, the input, scrolling, and the small
//! state machines around them (D35, D58, D59). It is plain data driven by [`ChatState::apply`],
//! [`ChatState::on_msg`] and [`ChatState::tick`], with the time passed in, so tests need no clock.

use std::cell::Cell;
use std::time::{Duration, Instant};

use super::ask::{
    AskAnswer, AskId, AskSeverity, AskView, OffReason, Scope, ToolOutcome, ToolsState,
};
use super::copy;
use super::keys::{self, Line};
use super::task::{ChatEnvelope, ChatMsg, SafeText, Stop, Usage};
use crate::input::TextInput;
use crate::keymap::Action;
use crate::ui::approval::{
    MIN_ROWS, args_fit, budget, confirm_fits, subjects_fit, write_note_dropped,
};

/// The transcript is capped at this many bytes of rendered text.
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
/// How long with no key, paste, focus or resize event before the approve keys act (D320, D358).
pub const ARM_AFTER: Duration = Duration::from_secs(1);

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
    /// A line from the pane itself or about the reply: how it ended, usage.
    Note(SafeText),
    /// The turn failed or could not start. Drawn as an error.
    Error(SafeText),
    /// A tool call, from its start to its outcome.
    Tool(ToolLine),
}

/// One tool call in the transcript (D298, D322).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolLine {
    /// The call's id, to match its later events.
    pub call_id: SafeText,
    /// The tool's name.
    pub tool: SafeText,
    /// The `path` argument, as model text, drawn in quotes (S-L3).
    pub target: Option<SafeText>,
    /// The library's subject label, drawn unquoted instead of `target` once an ask names it.
    pub label: Option<SafeText>,
    /// An ask for this call is waiting for the user.
    pub waiting: bool,
    /// The tool reported progress while it ran.
    pub progress: bool,
    /// How the call ended, or `None` while it is open.
    pub outcome: Option<ToolOutcome>,
}

impl ToolLine {
    fn len(&self) -> usize {
        let opt = |t: &Option<SafeText>| t.as_ref().map_or(0, SafeText::len);
        self.call_id.len() + self.tool.len() + opt(&self.target) + opt(&self.label)
    }
}

impl Entry {
    fn len(&self) -> usize {
        match self {
            Self::User(t)
            | Self::Assistant(t)
            | Self::Reasoning(t)
            | Self::Note(t)
            | Self::Error(t) => t.len(),
            Self::Tool(line) => line.len(),
        }
    }
}

/// The approval prompt that is open (D320, D358). The draft and the transcript are untouched while it is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AskPrompt {
    /// What the library asked, made safe to draw.
    pub view: AskView,
    /// The last key, paste, focus or resize event, or the open. The approve keys act 1 s after it.
    quiet_since: Instant,
    /// When the prompt was first drawn. The quiet period counts from there, never from the open: a key typed
    /// while nothing was on screen arms nothing (ID23, S27b).
    drawn_at: Cell<Option<Instant>>,
    /// The Always confirm is showing.
    confirm: bool,
    /// `v` was pressed for this ask: the cut-arguments gate stays open from then on (D359).
    viewer_opened: bool,
}

impl AskPrompt {
    /// Whether the prompt has been drawn and the quiet period is over at `now`.
    #[must_use]
    pub fn armed(&self, now: Instant) -> bool {
        self.drawn_at.get().is_some_and(|drawn| {
            now.saturating_duration_since(drawn.max(self.quiet_since)) >= ARM_AFTER
        })
    }

    /// Whether the Always confirm is showing.
    #[must_use]
    pub fn confirming(&self) -> bool {
        self.confirm
    }

    /// Whether the viewer was opened for this ask.
    #[must_use]
    pub fn viewer_opened(&self) -> bool {
        self.viewer_opened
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
    /// Start a turn from [`ChatState::last_user`] with this generation. When `cancel_previous` is set, a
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
    /// Open the allowed folders (`/dirs`, Alt-W).
    Dirs,
    /// Turn the file tools on or off for the model (`/tools`).
    Tools,
    /// The conversation was cleared. When `cancel` is set, stop the running turn.
    Cleared {
        /// Whether a running turn must be stopped.
        cancel: bool,
    },
    /// The ask was answered: the answer waits in [`ChatState::take_ask_answer`].
    Answer,
    /// Open the details viewer for the ask.
    Details,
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
    input: TextInput,
    show_reasoning: bool,
    confirm_new: bool,
    generation: u64,
    streaming: bool,
    started: Option<Instant>,
    first_byte: Option<Instant>,
    pending: Option<(Kind, SafeText)>,
    // Lines up from the bottom. The view reads and corrects it while drawing, hence the cells.
    scroll: Cell<usize>,
    last_total: Cell<usize>,
    page: Cell<usize>,
    follow: bool,
    new_below: bool,
    flash: Option<(String, Instant)>,
    usage: Option<Usage>,
    notice: Option<SafeText>,
    /// The prompt that is open, if any.
    ask: Option<AskPrompt>,
    /// The answer to the ask, waiting for the loop.
    ask_answer: Option<(AskId, AskAnswer)>,
    /// Whether the prompt was armed just before the key event being handled (the event itself restarts
    /// the period, so the answer keys must see the state from before it).
    ask_was_armed: bool,
    /// At the last draw: the inner width of the prompt and the inner height of the chat pane. The cut gate
    /// counts wrapped rows at this width, against half this height.
    pane: Cell<(u16, u16)>,
    /// At the last draw: the rows that were free for the prompt. Below [`MIN_ROWS`] only the fallback fits,
    /// and approving then goes through the viewer (D339).
    room: Cell<u16>,
    /// The key being handled came from the details viewer, which shows the Always question whole (ID12).
    viewing: bool,
    /// At the last draw: the pane could show the prompt. False while the too-small screen is up, when only the
    /// deny keys work (ID23).
    visible: Cell<bool>,
    /// The last render built the prompt; set by the render, taken by `note_frame_shown`.
    rendered: Cell<bool>,
    /// The viewer has had the last row of the Always question on screen since it opened or the pane changed
    /// (ID23, S28b). The viewer scrolls, so `y` there needs it.
    confirm_seen: Cell<bool>,
    /// The viewer is shorter than the Always question, so scrolling can never show it whole.
    confirm_too_tall: Cell<bool>,
    /// Why saved folders cannot change this run, when the store is read-only (D331).
    store_read_only: Option<String>,
    /// Whether the file tools are on for this chat, and with how many folders: the status line says it.
    tools: ToolsState,
    /// Whether the file tools were on when the current reply began. A reply keeps the toolkit it started with,
    /// so a `/tools` off during it takes effect only for the next message.
    reply_had_tools: bool,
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
            input: TextInput::default(),
            show_reasoning: false,
            confirm_new: false,
            generation: 0,
            streaming: false,
            started: None,
            first_byte: None,
            pending: None,
            scroll: Cell::new(0),
            last_total: Cell::new(0),
            page: Cell::new(DEFAULT_PAGE),
            follow: true,
            new_below: false,
            flash: None,
            usage: None,
            notice: None,
            ask: None,
            ask_answer: None,
            ask_was_armed: false,
            pane: Cell::new((76, 20)),
            room: Cell::new(20),
            viewing: false,
            visible: Cell::new(true),
            rendered: Cell::new(false),
            confirm_seen: Cell::new(false),
            confirm_too_tall: Cell::new(false),
            store_read_only: None,
            tools: ToolsState::Off(OffReason::NoBackend),
            reply_had_tools: false,
        }
    }

    /// Sets whether the file tools are on for this chat (the loop asks the backend when the chat opens and when
    /// the folders change).
    pub fn set_tools_state(&mut self, state: ToolsState) {
        self.tools = state;
    }

    /// Whether the file tools are on for this chat.
    #[must_use]
    pub fn tools_state(&self) -> &ToolsState {
        &self.tools
    }

    /// Whether the user turned the file tools off while a reply that started with them is still running: the
    /// reply keeps its tools, so the status line says the change comes after it.
    #[must_use]
    pub fn tools_off_after_reply(&self) -> bool {
        self.streaming && self.reply_had_tools && self.tools == ToolsState::Off(OffReason::ByUser)
    }

    // --- The approval prompt ---

    /// The answer to the ask, once.
    pub fn take_ask_answer(&mut self) -> Option<(AskId, AskAnswer)> {
        self.ask_answer.take()
    }

    /// The prompt that is open.
    #[must_use]
    pub fn ask(&self) -> Option<&AskPrompt> {
        self.ask.as_ref()
    }

    /// Whether a prompt is open.
    #[must_use]
    pub fn ask_open(&self) -> bool {
        self.ask.is_some()
    }

    /// Whether the approve keys would act at `now`: the quiet period is over and the cut gate is open.
    #[must_use]
    pub fn ask_ready(&self, now: Instant) -> bool {
        self.ask
            .as_ref()
            .is_some_and(|p| p.armed(now) && !self.gated(p))
    }

    /// A key event of any kind (press, release, repeat, bound or not) arrived: remember whether the prompt
    /// was armed, then restart the quiet period (D358, PS-M7).
    pub fn note_key_event(&mut self, now: Instant) {
        if let Some(prompt) = &mut self.ask {
            self.ask_was_armed = prompt.armed(now);
            prompt.quiet_since = now;
        }
    }

    /// A paste, a focus change or a resize arrived: restart the quiet period. Nothing is answered.
    pub fn restart_quiet(&mut self, now: Instant) {
        if let Some(prompt) = &mut self.ask {
            prompt.quiet_since = now;
        }
    }

    /// The view tells the state how big the pane is, so the cut gate counts wrapped rows at its width:
    /// the prompt's inner width, the pane's inner height, and the rows free for the prompt.
    pub fn set_pane(&self, width: u16, height: u16, room: u16) {
        if self.pane.get() != (width, height) || self.room.get() != room {
            // what the viewer showed was for another size
            self.confirm_seen.set(false);
        }
        self.pane.set((width, height));
        self.room.set(room);
        self.visible.set(true);
    }

    /// The too-small screen is up: the prompt is not on screen, so nothing but the deny keys works until it is
    /// drawn again (ID23).
    pub fn note_hidden(&self) {
        self.set_pane(0, 0, 0);
        self.visible.set(false);
        self.rendered.set(false);
    }

    /// The render built the prompt this frame. It counts as drawn only once the frame reached the terminal:
    /// the loop calls [`ChatState::note_frame_shown`] after `draw` returned Ok.
    pub fn note_prompt_rendered(&self) {
        self.rendered.set(true);
    }

    /// The frame reached the terminal at `now`: a prompt built in it was drawn (ID23, S27b).
    pub fn note_frame_shown(&self, now: Instant) {
        if self.rendered.replace(false) {
            self.note_drawn(now);
        }
    }

    /// The prompt was drawn at `now`. The first draw starts its quiet period (ID23, S27b).
    pub fn note_drawn(&self, now: Instant) {
        if let Some(prompt) = &self.ask
            && prompt.drawn_at.get().is_none()
        {
            prompt.drawn_at.set(Some(now));
        }
    }

    /// The viewer was drawn, and `seen_end` says the last row of the Always question was on screen.
    pub fn note_viewer_drawn(&self, seen_end: bool, too_tall: bool) {
        // from the current frame only: a question seen once and scrolled away is not seen (ID33)
        self.confirm_seen.set(seen_end);
        self.confirm_too_tall.set(too_tall);
    }

    /// The rows the prompt gets at the last draw, borders included (the render's own number).
    fn budget(&self) -> u16 {
        budget(self.pane.get().1, self.room.get())
    }

    /// Only the fallback fits at the last draw.
    fn fallback(&self) -> bool {
        self.room.get() < MIN_ROWS
    }

    /// Whether the Always question fits the prompt whole at the last draw (ID12). The same function the
    /// render uses, so the question is never accepted on the prompt with a row of it cut.
    fn confirm_fits(&self, prompt: &AskPrompt) -> bool {
        confirm_fits(
            &prompt.view,
            self.store_read_only.as_deref(),
            self.pane.get().0,
            self.budget(),
        )
    }

    /// A key from the details viewer: the same state machine as the prompt's, except that the Always question
    /// is whole there (ID12).
    pub fn apply_in_viewer(&mut self, action: Action, now: Instant) -> Outcome {
        self.viewing = true;
        let outcome = self.apply(action, now);
        self.viewing = false;
        outcome
    }

    /// The viewer closed: an Always question that is open and would not fit the prompt is cancelled, because
    /// the prompt would have to show it cut.
    pub fn leave_viewer(&mut self) {
        if self.confirm_cut() {
            self.ask_confirm(false);
        }
    }

    /// Whether the Always question is open and the prompt cannot show it whole at the last draw (ID12): it
    /// can only be read and answered in the viewer.
    #[must_use]
    pub fn confirm_cut(&self) -> bool {
        self.ask
            .as_ref()
            .is_some_and(|p| p.confirm && !self.confirm_fits(p))
    }

    /// Whether the quiet period of the open prompt started less than `ARM_AFTER` plus a tick ago: the
    /// title says "keys ready in 1 s" until then, so the loop keeps redrawing for that long.
    #[must_use]
    pub fn ask_arming(&self, now: Instant) -> bool {
        self.ask.as_ref().is_some_and(|p| {
            // not drawn yet: the title is not on screen, and the next draw starts the period
            p.drawn_at.get().is_none_or(|drawn| {
                now.saturating_duration_since(drawn.max(p.quiet_since))
                    < ARM_AFTER + Duration::from_millis(500)
            })
        })
    }

    /// Sets why saved folders cannot change this run, or `None` when they can.
    pub fn set_store_read_only(&mut self, why: Option<&str>) {
        self.store_read_only = why.map(str::to_owned);
    }

    /// Why saved folders cannot change this run, when the store is read-only.
    #[must_use]
    pub fn store_read_only(&self) -> Option<&str> {
        self.store_read_only.as_deref()
    }

    /// Whether the cut-arguments gate holds the approve keys: the arguments do not fit and the severity is
    /// high or unknown, and the viewer was not opened for this ask (D329, D359).
    fn gated(&self, prompt: &AskPrompt) -> bool {
        // Nothing is on screen (the too-small screen): only the deny keys work, even after `v` (ID23).
        if !self.visible.get() {
            return true;
        }
        if prompt.viewer_opened {
            return false;
        }
        // The fallback shows no approve buttons: approving goes through the viewer, whatever the severity.
        if self.fallback() || prompt.view.over_cap {
            return true;
        }
        let (width, _) = self.pane.get();
        if matches!(prompt.view.severity, Some(AskSeverity::Normal)) {
            // never gated by its arguments, but its folder must be on screen whole (M4)
            return !subjects_fit(&prompt.view, width, self.budget());
        }
        !args_fit(&prompt.view, width, self.budget())
    }

    /// Closes the prompt and marks every open tool line stopped. The one place that does it, for stop,
    /// `x`, close, clear, retry, a generation bump, `Done` and `Error` (D322).
    pub fn finalise_open(&mut self) {
        self.ask = None;
        self.ask_answer = None;
        for entry in &mut self.entries {
            if let Entry::Tool(line) = entry
                && line.outcome.is_none()
            {
                line.outcome = Some(ToolOutcome::Stopped);
                line.waiting = false;
            }
        }
    }

    fn answer(&mut self, answer: AskAnswer, now: Instant) -> Outcome {
        let Some(prompt) = self.ask.take() else {
            return Outcome::None;
        };
        match answer {
            AskAnswer::Deny => self.set_flash(copy::FLASH_DENIED_STOP, now),
            // the reply is already stopped: the flash must not tell the user to press `x` again (UX M5)
            AskAnswer::DenyAndStop => self.set_flash(copy::FLASH_DENY_STOPPED, now),
            AskAnswer::Scope(_) => {}
        }
        if answer == AskAnswer::DenyAndStop {
            // The loop ends the run; the state stops it too, so no event of this turn lands after.
            self.halt(Some(copy::NOTE_DENY_STOPPED));
        }
        // The question is answered: the tool line no longer says it waits for the user (it ran or was refused,
        // and `ToolFinished` says which).
        if let Some(line) = self.tool_line_mut(&prompt.view.call_id) {
            line.waiting = false;
        }
        self.ask_answer = Some((prompt.view.id, answer));
        Outcome::Answer
    }

    /// Whether `scope` can be chosen now: offered, the quiet period over, the gate open.
    fn approve(&mut self, scope: Scope, now: Instant) -> Outcome {
        let ok = self
            .ask
            .as_ref()
            .is_some_and(|p| self.ask_was_armed && p.view.offers(scope) && !self.gated(p));
        if ok {
            self.answer(AskAnswer::Scope(scope), now)
        } else {
            self.flash_if_gated(scope, now);
            Outcome::None
        }
    }

    /// An approve key was refused. When the only reason is the closed gate (armed, offered, gated), says so, so
    /// the key is not silently ignored (G3, UX H1). The same predicates as `approve` decide.
    fn flash_if_gated(&mut self, scope: Scope, now: Instant) {
        let refused_by_gate = self
            .ask
            .as_ref()
            .is_some_and(|p| self.ask_was_armed && p.view.offers(scope) && self.gated(p));
        if refused_by_gate {
            self.set_flash(copy::FLASH_READ_FIRST, now);
        }
    }

    /// Whether the cut-arguments gate holds the approve keys of the open prompt (the footer reads it).
    #[must_use]
    pub fn ask_gated(&self) -> bool {
        self.ask.as_ref().is_some_and(|p| self.gated(p))
    }

    /// Whether the open prompt dropped its write note for lack of room, so the footer says it in short.
    #[must_use]
    pub fn ask_note_dropped(&self) -> bool {
        self.ask
            .as_ref()
            .is_some_and(|p| write_note_dropped(&p.view, self.pane.get().0, self.budget()))
    }

    /// A key while a prompt is open. `None` means the key is not the prompt's and goes on as usual (chords
    /// like Alt-H, Alt-A and Ctrl-D keep their meaning).
    fn apply_ask(&mut self, action: Action, now: Instant) -> Option<Outcome> {
        let confirming = self.ask.as_ref().is_some_and(|p| p.confirm);
        let edit_key = matches!(
            action,
            Action::Backspace
                | Action::Delete
                | Action::CursorLeft
                | Action::CursorRight
                | Action::CursorHome
                | Action::CursorEnd
        );
        match action {
            Action::PageUp => {
                self.scroll_up(self.page.get());
                return Some(Outcome::None);
            }
            Action::PageDown => {
                self.scroll_down(self.page.get());
                return Some(Outcome::None);
            }
            Action::End => {
                self.scroll.set(0);
                self.follow = true;
                self.new_below = false;
                return Some(Outcome::None);
            }
            Action::Insert('x' | 'X') => return Some(self.answer(AskAnswer::DenyAndStop, now)),
            _ => {}
        }
        if confirming {
            // The question is accepted only when it is on screen whole: on the prompt when it fits, or in the
            // viewer (ID12).
            // In the viewer it scrolls: the question counts as seen once its last row was on screen (S28b).
            let whole = self.visible.get()
                && if self.viewing {
                    self.confirm_seen.get()
                } else {
                    self.ask.as_ref().is_some_and(|p| self.confirm_fits(p))
                };
            return match action {
                Action::Insert('y' | 'Y') if self.ask_was_armed && whole => {
                    self.ask_confirm(false);
                    Some(self.answer(AskAnswer::Scope(Scope::Always), now))
                }
                // The prompt shows it cut (a resize since it opened): `v` reads it whole, in the viewer.
                Action::Insert('v' | 'V') if !whole => {
                    if let Some(prompt) = &mut self.ask {
                        prompt.viewer_opened = true;
                    }
                    Some(Outcome::Details)
                }
                // `y` too early, or with the question cut: nothing happens, and nothing is accepted.
                Action::Insert('y' | 'Y') => {
                    // a viewer shorter than the question can never show it whole: say what to do
                    if self.viewing && self.confirm_too_tall.get() {
                        self.set_flash(copy::FLASH_TOO_TALL, now);
                    }
                    Some(Outcome::None)
                }
                // Any other key goes back to the prompt: Esc and Enter included, never a deny.
                Action::Insert(_) | Action::ChatStop | Action::ChatSend => {
                    self.ask_confirm(false);
                    Some(Outcome::None)
                }
                _ if edit_key => {
                    self.ask_confirm(false);
                    Some(Outcome::None)
                }
                _ => None,
            };
        }
        match action {
            Action::ChatStop | Action::Insert('n' | 'N') => Some(self.answer(AskAnswer::Deny, now)),
            Action::ChatSend | Action::Insert('o' | 'O') => Some(self.approve(Scope::Once, now)),
            Action::Insert('t' | 'T') => Some(self.approve(Scope::Turn, now)),
            Action::Insert('s' | 'S') => Some(self.approve(Scope::Session, now)),
            Action::Insert('a' | 'A') => {
                let open = self.ask.as_ref().is_some_and(|p| {
                    self.ask_was_armed && p.view.offers(Scope::Always) && !self.gated(p)
                });
                if !open {
                    self.flash_if_gated(Scope::Always, now);
                    return Some(Outcome::None);
                }
                self.ask_confirm(true);
                // The question that does not fit the prompt opens in the viewer, which shows it whole
                // (ID12, D339). Only `v` opens the cut-arguments gate, never this (M6).
                let fits = self.viewing || self.ask.as_ref().is_some_and(|p| self.confirm_fits(p));
                Some(if fits {
                    Outcome::None
                } else {
                    Outcome::Details
                })
            }
            Action::Insert('v' | 'V') => {
                if let Some(prompt) = &mut self.ask {
                    prompt.viewer_opened = true;
                }
                Some(Outcome::Details)
            }
            Action::Insert(_) => {
                self.set_flash(copy::ASK_KEY_HINT, now);
                Some(Outcome::None)
            }
            _ if edit_key => Some(Outcome::None),
            _ => None,
        }
    }

    fn ask_confirm(&mut self, on: bool) {
        if let Some(prompt) = &mut self.ask {
            prompt.confirm = on;
        }
        // a question that opens has not been read yet
        self.confirm_seen.set(false);
    }

    /// Pasted text, already made single-line. Dropped while a prompt or a question is open.
    pub fn paste(&mut self, text: &str) {
        if self.ask.is_some() || self.confirm_new {
            return;
        }
        for c in text.chars() {
            self.input.apply(Action::Insert(c));
        }
    }

    // --- Reading ---

    /// The transcript.
    #[must_use]
    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    /// Whether a tool returned text to the model since the last message the user sent: a write asked now
    /// may be steered by that text, so its prompt says so (D294).
    #[must_use]
    pub fn read_text_this_turn(&self) -> bool {
        self.entries
            .iter()
            .rev()
            .take_while(|e| !matches!(e, Entry::User(_)))
            .any(|e| matches!(e, Entry::Tool(line) if matches!(line.outcome, Some(ToolOutcome::Ok { .. }))))
    }

    /// The last message sent: what retry runs again.
    #[must_use]
    pub fn last_user(&self) -> Option<&str> {
        self.last_user.as_deref()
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
    #[cfg(test)]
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

    /// Adds a note to the transcript, such as why the conversation restarted.
    pub fn push_note(&mut self, note: &str) {
        self.push_entry(Entry::Note(SafeText::line(note)));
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
    #[cfg(test)]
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
        // The deny keys stay live over a "/new" question: they answer the prompt, and the question is dropped.
        if self.confirm_new
            && self.ask.is_some()
            && matches!(
                action,
                Action::Insert('x' | 'X' | 'n' | 'N') | Action::ChatStop
            )
        {
            self.confirm_new = false;
            if let Some(outcome) = self.apply_ask(action, now) {
                return outcome;
            }
        }
        if self.confirm_new {
            return self.answer_new(action, now);
        }
        if self.ask.is_some()
            && let Some(outcome) = self.apply_ask(action, now)
        {
            return outcome;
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
                    // With a prompt open the draft is not touched: the key is not the draft's (D320)
                    if self.ask.is_none() {
                        self.input.apply(Action::Delete);
                    }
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
            Action::ChatDirs => Outcome::Dirs,
            Action::ChatTools => Outcome::Tools,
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
                self.finalise_open();
                self.entries.clear();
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
                self.push_entry(Entry::User(SafeText::multiline(&text)));
                self.previous_user = self.last_user.replace(text);
                self.begin(now, false)
            }
        }
    }

    fn retry(&mut self, now: Instant) -> Outcome {
        if self.last_user.is_none() {
            self.set_flash(FLASH_NO_RETRY, now);
            return Outcome::None;
        }
        let cancel = self.streaming;
        if cancel {
            self.discard_partial();
        }
        self.previous_user.clone_from(&self.last_user);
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
        self.finalise_open();
        self.generation += 1;
        self.streaming = true;
        self.reply_had_tools = matches!(
            self.tools,
            ToolsState::On { .. } | ToolsState::OnByUser { .. }
        );
        self.started = Some(now);
        self.first_byte = None;
        self.step_mark = None;
        self.pending = None;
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
        let failed = std::mem::replace(&mut self.last_user, self.previous_user.take());
        if let Some(text) = failed {
            if let Some(at) = self
                .entries
                .iter()
                .rposition(|e| matches!(e, Entry::User(_)))
            {
                let gone = self.entries.remove(at);
                self.bytes = self.bytes.saturating_sub(gone.len());
            }
            self.input = TextInput::new(&text);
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
            ChatMsg::StepStarted => {
                self.flush();
                self.step_mark = Some(StepMark {
                    index: self.trimmed_entries + self.entries.len(),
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
            ChatMsg::ToolStarted {
                call_id,
                tool,
                target,
            } => {
                self.flush();
                self.push_entry(Entry::Tool(ToolLine {
                    call_id,
                    tool,
                    target,
                    label: None,
                    waiting: false,
                    progress: false,
                    outcome: None,
                }));
                true
            }
            ChatMsg::Ask(view) => {
                self.flush();
                if let Some(line) = self.tool_line_mut(&view.call_id) {
                    line.label = view.subjects.first().map(|s| s.label.clone());
                    line.waiting = true;
                }
                // A replacement prompt starts its own quiet period at the open (SD-L6), and nothing typed
                // before it counts as "armed". A "/new" question that was open is dropped: the prompt is the
                // question now.
                self.ask_was_armed = false;
                self.confirm_new = false;
                self.confirm_seen.set(false);
                self.ask = Some(AskPrompt {
                    view,
                    quiet_since: now,
                    drawn_at: Cell::new(None),
                    confirm: false,
                    viewer_opened: false,
                });
                true
            }
            ChatMsg::ToolFinished { call_id, outcome } => {
                let closes = self.ask.as_ref().is_some_and(|p| p.view.call_id == call_id);
                if closes {
                    self.ask = None;
                }
                let found = match self.tool_line_mut(&call_id) {
                    // the first outcome stands: a repeat (a late duplicate) changes nothing
                    Some(line) if line.outcome.is_none() => {
                        line.outcome = Some(outcome);
                        line.waiting = false;
                        true
                    }
                    Some(_) | None => false,
                };
                found || closes
            }
            ChatMsg::ToolProgress { call_id, .. } => match self.tool_line_mut(&call_id) {
                Some(line) if line.outcome.is_none() && !line.progress => {
                    line.progress = true;
                    true
                }
                _ => false,
            },
            ChatMsg::ToolkitNote(note) | ChatMsg::GrantNote(note) => {
                self.flush();
                self.push_entry(Entry::Note(note));
                true
            }
        }
    }

    /// The newest tool line with this call id. A late or unknown id finds none, and the caller does
    /// nothing (D322).
    fn tool_line_mut(&mut self, call_id: &SafeText) -> Option<&mut ToolLine> {
        self.entries.iter_mut().rev().find_map(|entry| match entry {
            Entry::Tool(line) if line.call_id == *call_id => Some(line),
            _ => None,
        })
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

    /// The step starts over: drops what it held back and every entry from its mark on. With no mark (a
    /// reset before any step started), only what is held back goes.
    fn reset_step(&mut self) {
        self.pending = None;
        let Some(mark) = self.step_mark else {
            return;
        };
        let from = mark.index.saturating_sub(self.trimmed_entries);
        if from < self.entries.len() {
            let mut notes = Vec::new();
            for gone in self.entries.drain(from..) {
                self.bytes = self.bytes.saturating_sub(gone.len());
                // A note the step itself raised ("no reply yet; trying again") says why it starts over:
                // the user keeps it. So does a tool line, including one of this step (D298 names the earlier
                // steps; a line of the step being reset is kept too, because the call has run or is running
                // and the user must still see what it did, ID21).
                if matches!(gone, Entry::Note(_) | Entry::Tool(_)) {
                    notes.push(gone);
                }
            }
            for note in notes {
                self.push_entry(note);
            }
        }
    }

    /// The reply ended.
    fn finish_turn(&mut self) {
        self.streaming = false;
        self.finalise_open();
    }

    /// The reply was cut short: what was said so far stays on screen, because the user saw it.
    fn halt(&mut self, note: Option<&str>) {
        self.flush();
        self.finish_turn();
        self.generation += 1;
        if let Some(note) = note {
            self.push_entry(Entry::Note(SafeText::line(note)));
        }
    }

    /// The reply is thrown away: retry will ask again.
    fn discard_partial(&mut self) {
        self.pending = None;
        self.streaming = false;
        self.generation += 1;
        self.finalise_open();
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
                // A tool line is small and never trimmed in place.
                Entry::Tool(_) => {}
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
        assert_eq!(chat.last_user(), Some("hello"));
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
        assert_eq!(chat.last_user(), Some("hello"));
    }

    #[test]
    fn empty_and_blank_input_is_not_sent() {
        let now = t0();
        let mut chat = ChatState::new();
        assert_eq!(chat.apply(Action::ChatSend, now), Outcome::None);
        typed(&mut chat, "   ", now);
        assert_eq!(chat.apply(Action::ChatSend, now), Outcome::None);
        assert!(!chat.streaming());
        assert_eq!(chat.last_user(), None);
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
        assert_eq!(chat.last_user(), Some("one"));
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
                Entry::Note(_) => "note",
                Entry::Error(_) => "error",
                Entry::Tool(_) => "tool",
            })
            .collect();
        assert_eq!(kinds, ["user", "reasoning", "assistant", "reasoning"]);
        chat.on_msg(done(&chat), now);
        assert!(!chat.streaming());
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
    fn an_error_ends_the_turn_and_keeps_the_message_to_retry() {
        let now = t0();
        let mut chat = ChatState::new();
        send(&mut chat, "x", now);
        chat.on_msg(env(&chat, text("partial")), now);
        assert!(chat.on_msg(env(&chat, ChatMsg::Error(SafeText::line("boom"))), now));
        assert!(!chat.streaming());
        assert_eq!(chat.last_user(), Some("x"));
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
        assert!(
            chat.entries()
                .iter()
                .any(|e| matches!(e, Entry::Assistant(t) if t.as_str() == "half an ans"))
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
        assert_eq!(chat.last_user(), Some("x"));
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
        assert_eq!(chat.last_user(), Some("second"));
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
        // The partial answer is gone, and late text from the old turn is dropped.
        assert_eq!(chat.last_user(), Some("q"));
        assert!(
            !chat
                .entries()
                .iter()
                .any(|e| matches!(e, Entry::Assistant(_)))
        );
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
        assert_eq!(chat.last_user(), None);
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
            assert_eq!(chat.last_user(), Some("x"));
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
        assert_eq!(chat.last_user(), Some("x"));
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
        assert_eq!(chat.last_user(), None);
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

    /// TU03: `/tools` is a command, never a message, and it works while a reply streams.
    #[test]
    fn a_typed_tools_asks_for_the_toggle_and_sends_nothing() {
        let now = t0();
        let mut chat = ChatState::new();
        typed(&mut chat, "/tools", now);
        assert_eq!(chat.apply(Action::ChatSend, now), Outcome::Tools);
        assert_eq!(chat.input().text(), "");
        assert!(!chat.entries().iter().any(|e| matches!(e, Entry::User(_))));
        assert_eq!(chat.last_user(), None);

        send(&mut chat, "hello", now);
        assert!(chat.streaming());
        typed(&mut chat, "/tools", now);
        assert_eq!(chat.apply(Action::ChatSend, now), Outcome::Tools);
        assert!(chat.streaming(), "the running reply is not stopped");
        assert_eq!(chat.flash(now), None, "no busy flash");
        assert_eq!(chat.input().text(), "");
        let users = chat
            .entries()
            .iter()
            .filter(|e| matches!(e, Entry::User(_)))
            .count();
        assert_eq!(users, 1);
    }

    /// A `/tools` off during a reply that started with the tools is "after this reply"; one that started
    /// without them, or no reply at all, is not.
    #[test]
    fn tools_turned_off_during_a_reply_say_after_this_reply() {
        let now = t0();
        let mut chat = ChatState::new();
        chat.set_tools_state(ToolsState::OnByUser {
            folders: 1,
            manage: true,
        });
        send(&mut chat, "hello", now);
        assert!(!chat.tools_off_after_reply(), "still on");
        chat.set_tools_state(ToolsState::Off(OffReason::ByUser));
        assert!(chat.tools_off_after_reply());

        let mut idle = ChatState::new();
        idle.set_tools_state(ToolsState::Off(OffReason::ByUser));
        assert!(!idle.tools_off_after_reply(), "no reply running");

        let mut without = ChatState::new();
        without.set_tools_state(ToolsState::Off(OffReason::ByUser));
        send(&mut without, "hello", now);
        assert!(
            !without.tools_off_after_reply(),
            "the reply never had the tools"
        );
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
        assert_eq!(chat.last_user(), Some("/new"));
        let mut chat = ChatState::new();
        send(&mut chat, "/news today", now);
        assert_eq!(chat.last_user(), Some("/news today"));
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
    fn the_transcript_is_capped_and_the_last_message_is_kept() {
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
        assert_eq!(chat.last_user(), Some("q5"));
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
        chat.on_msg(done(&chat), now);
        assert!(!chat.streaming());
    }

    #[test]
    fn a_failed_start_gives_the_message_back_and_says_why() {
        let now = t0();
        let mut chat = ChatState::new();
        send(&mut chat, "keep me", now);
        chat.start_failed("chat is not built in (install with default features)\u{1b}[2J");
        assert!(!chat.streaming());
        assert_eq!(chat.last_user(), None);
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
        assert!(matches!(chat.entries().last(), Some(Entry::Assistant(t)) if t.as_str() == "good"));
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
        // A note between the steps breaks the text into two entries.
        chat.on_msg(env(&chat, ChatMsg::Note(SafeText::line("n"))), now);
        step_started(&mut chat, now);
        chat.on_msg(env(&chat, text("two")), now);
        reset(&mut chat, "again", now);
        chat.on_msg(env(&chat, text("three")), now);
        chat.on_msg(done(&chat), now);
        let said: Vec<&str> = chat
            .entries()
            .iter()
            .filter_map(|e| match e {
                Entry::Assistant(t) => Some(t.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(said, ["one ", "three"]);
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
        // Fill the cap with entries after the mark (text and reasoning alternate, so each is its own
        // entry), so the front is trimmed past it.
        let line = "n".repeat(100 * 1024);
        for i in 0..12 {
            let msg = if i % 2 == 0 {
                text(&line)
            } else {
                ChatMsg::Reasoning(SafeText::multiline(&line))
            };
            chat.on_msg(env(&chat, msg), now);
        }
        chat.tick(now);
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
        assert_eq!(chat.last_user(), Some("x"));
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
