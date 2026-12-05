//! Application state and its transitions (TRD 3.7.4). Pure: no I/O, no terminal.

use std::collections::BTreeMap;
use std::net::IpAddr;

use crossterm::event::KeyEvent;
use llm_discovery::{
    Capability, DiscoveredEndpoint, ModelAccumulator, Progress, ScanEvent, ScanSummary,
    ScanWarning, Targets,
};

use crate::input::TextInput;
use crate::keymap::{self, Action, Mode, Preset};
use crate::layout::LayoutKind;
use crate::msg::AppMsg;
use crate::view;

/// Which pane has focus.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Focus {
    /// The providers list.
    Providers,
    /// The targets field.
    Targets,
    /// The mode (preset and capabilities) field.
    Mode,
    /// The results pane.
    Results,
}

impl Focus {
    const ORDER: [Self; 4] = [Self::Providers, Self::Targets, Self::Mode, Self::Results];

    fn step(self, forward: bool) -> Self {
        let n = Self::ORDER.len();
        let at = Self::ORDER.iter().position(|f| *f == self).unwrap_or(0);
        let next = if forward {
            (at + 1) % n
        } else {
            (at + n - 1) % n
        };
        Self::ORDER.get(next).copied().unwrap_or(self)
    }
}

/// A modal dialog.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Modal {
    /// The key list.
    Help,
    /// The scan's warnings.
    Warnings,
}

/// The input mode, carrying the text being edited.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InputMode {
    /// Keys are commands.
    Normal,
    /// Editing the targets.
    EditTargets(TextInput),
    /// Editing the filter.
    Filter(TextInput),
    /// A modal is open.
    Modal(Modal),
}

impl InputMode {
    /// The keymap mode.
    #[must_use]
    pub fn keymap_mode(&self) -> Mode {
        match self {
            Self::Normal => Mode::Normal,
            Self::EditTargets(_) => Mode::EditTargets,
            Self::Filter(_) => Mode::Filter,
            Self::Modal(_) => Mode::Modal,
        }
    }
}

/// The state of the scan.
#[derive(Debug, Clone)]
pub enum ScanState {
    /// No scan has run.
    Idle,
    /// A scan is running.
    Running {
        /// The latest progress of each stage.
        progress: BTreeMap<Capability, Progress>,
        /// Cancellation was requested.
        cancelling: bool,
    },
    /// The scan finished.
    Done(Box<ScanSummary>),
    /// The scan could not start or died.
    Failed(String),
}

/// What the event loop must do after a key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Effect {
    /// Nothing outside the state changed.
    None,
    /// Leave the loop.
    Quit,
    /// Start a scan.
    StartScan,
    /// Cancel the running scan.
    CancelScan,
}

/// The whole UI state.
#[derive(Debug)]
pub struct App {
    /// The input mode.
    pub mode: InputMode,
    /// The focused pane.
    pub focus: Focus,
    /// The layout for the current size.
    pub layout: LayoutKind,
    /// Whether the left overlay is open (Narrow layout).
    pub overlay_open: bool,
    /// The selected preset.
    pub preset: Preset,
    /// The committed targets text.
    pub targets_text: String,
    /// The scan state.
    pub scan: ScanState,
    /// Endpoints by (address, port).
    pub endpoints: BTreeMap<(IpAddr, u16), DiscoveredEndpoint>,
    /// Models, deduplicated.
    pub models: ModelAccumulator,
    /// Warnings of the scan.
    pub warnings: Vec<ScanWarning>,
    /// The applied filter.
    pub filter: Option<String>,
    /// A one-line message in the footer.
    pub status: Option<String>,
    /// Whether the screen must be redrawn.
    pub dirty: bool,
}

impl App {
    /// A fresh state for a terminal of `width` x `height`.
    #[must_use]
    pub fn new(width: u16, height: u16) -> Self {
        Self {
            mode: InputMode::Normal,
            focus: Focus::Results,
            layout: LayoutKind::for_size(width, height),
            overlay_open: false,
            preset: Preset::Standard,
            targets_text: String::new(),
            scan: ScanState::Idle,
            endpoints: BTreeMap::new(),
            models: ModelAccumulator::default(),
            warnings: Vec::new(),
            filter: None,
            status: None,
            dirty: true,
        }
    }

    /// The terminal was resized.
    pub fn resize(&mut self, width: u16, height: u16) {
        let layout = LayoutKind::for_size(width, height);
        if layout != self.layout {
            self.layout = layout;
            if layout != LayoutKind::Narrow {
                self.overlay_open = false;
            }
        }
        self.dirty = true;
    }

    /// Whether a scan is running.
    #[must_use]
    pub fn scanning(&self) -> bool {
        matches!(self.scan, ScanState::Running { .. })
    }

    /// Marks a scan as started.
    pub fn scan_started(&mut self) {
        self.scan = ScanState::Running {
            progress: BTreeMap::new(),
            cancelling: false,
        };
        self.endpoints.clear();
        self.models = ModelAccumulator::default();
        self.warnings.clear();
        self.status = None;
        self.dirty = true;
    }

    /// A scan could not be started.
    pub fn scan_failed(&mut self, message: &str) {
        self.scan = ScanState::Failed(view::render_safe(message).into_owned());
        self.dirty = true;
    }

    /// Applies a message from the forwarder.
    pub fn on_msg(&mut self, msg: AppMsg) {
        self.dirty = true;
        match msg {
            AppMsg::Progress(p) => {
                if let ScanState::Running { progress, .. } = &mut self.scan {
                    progress.insert(p.stage, p);
                }
            }
            AppMsg::Event(ev) => self.on_event(*ev),
            AppMsg::Closed => {
                if self.scanning() {
                    self.scan = ScanState::Failed("the scan ended without a summary".to_owned());
                }
            }
        }
    }

    fn on_event(&mut self, ev: ScanEvent) {
        self.models.push(&ev);
        match ev {
            ScanEvent::ProviderIdentified { endpoint } => {
                self.endpoints
                    .insert((endpoint.host.ip, endpoint.port), endpoint);
            }
            ScanEvent::Warning(w) => self.warnings.push(w),
            ScanEvent::Finished(summary) => {
                self.scan = match summary.error.as_ref() {
                    Some(failure) => ScanState::Failed(
                        view::render_safe(&format!("{}: {}", failure.code, failure.message))
                            .into_owned(),
                    ),
                    None => ScanState::Done(Box::new(summary)),
                };
            }
            _ => {}
        }
    }

    /// Handles a key event.
    pub fn on_key(&mut self, event: &KeyEvent) -> Effect {
        let Some(action) = keymap::dispatch(self.mode.keymap_mode(), event) else {
            return Effect::None;
        };
        self.dirty = true;
        self.apply(action)
    }

    fn apply(&mut self, action: Action) -> Effect {
        if action == Action::Quit {
            return Effect::Quit;
        }
        let before = self.mode.keymap_mode();
        let effect = match &mut self.mode {
            InputMode::EditTargets(input) | InputMode::Filter(input) => {
                if matches!(action, Action::Commit | Action::Cancel) {
                    self.finish_edit(action == Action::Commit);
                } else {
                    input.apply(action);
                }
                Effect::None
            }
            InputMode::Modal(_) => {
                if action == Action::CloseModal {
                    self.mode = InputMode::Normal;
                }
                Effect::None
            }
            InputMode::Normal => self.apply_normal(action),
        };
        debug_assert!(
            before == self.mode.keymap_mode()
                || keymap::next_mode(before, action) == self.mode.keymap_mode()
        );
        effect
    }

    fn finish_edit(&mut self, commit: bool) {
        let mode = std::mem::replace(&mut self.mode, InputMode::Normal);
        match (mode, commit) {
            (InputMode::EditTargets(input), true) => match Targets::parse(input.text()) {
                Ok(_) => {
                    self.targets_text = input.text().to_owned();
                    self.status = None;
                }
                Err(e) => {
                    self.status = Some(view::bad_targets(&view::render_safe(&e.to_string())));
                    self.mode = InputMode::EditTargets(input);
                }
            },
            (InputMode::Filter(input), true) => {
                self.filter = Some(input.text().to_owned()).filter(|t| !t.is_empty());
            }
            _ => {}
        }
    }

    fn apply_normal(&mut self, action: Action) -> Effect {
        match action {
            Action::FocusNext => self.focus = self.focus.step(true),
            Action::FocusPrev => self.focus = self.focus.step(false),
            Action::ToggleOverlay => {
                if self.layout == LayoutKind::Narrow {
                    self.overlay_open = !self.overlay_open;
                }
            }
            Action::EditTargets => {
                self.mode = InputMode::EditTargets(TextInput::new(&self.targets_text));
            }
            Action::EnterFilter => {
                self.mode = InputMode::Filter(TextInput::new(self.filter.as_deref().unwrap_or("")));
            }
            Action::ShowHelp => self.mode = InputMode::Modal(Modal::Help),
            Action::ShowWarnings => self.mode = InputMode::Modal(Modal::Warnings),
            Action::SetPreset(preset) => self.preset = preset,
            Action::StartScan if !self.scanning() => return Effect::StartScan,
            Action::CancelScan if self.scanning() => {
                if let ScanState::Running { cancelling, .. } = &mut self.scan {
                    *cancelling = true;
                }
                return Effect::CancelScan;
            }
            _ => {}
        }
        Effect::None
    }
}

#[cfg(test)]
mod tests {
    use crossterm::event::{KeyCode, KeyModifiers};

    use super::*;

    fn key(c: char) -> KeyEvent {
        KeyEvent::new(KeyCode::Char(c), KeyModifiers::NONE)
    }

    fn code(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    fn ndjson() -> Vec<ScanEvent> {
        include_str!("../tests/data/minimal.ndjson")
            .lines()
            .map(|l| serde_json::from_str(l).expect(l))
            .collect()
    }

    fn type_text(app: &mut App, text: &str) {
        for c in text.chars() {
            app.on_key(&key(c));
        }
    }

    #[test]
    fn q_s_and_x_are_literal_while_editing_targets_and_filter() {
        let mut app = App::new(120, 40);
        assert_eq!(app.on_key(&key('e')), Effect::None);
        type_text(&mut app, "qsx");
        assert!(matches!(&app.mode, InputMode::EditTargets(t) if t.text() == "qsx"));
        app.on_key(&code(KeyCode::Esc));
        assert_eq!(app.mode, InputMode::Normal);
        assert_eq!(app.targets_text, "", "Esc cancels");

        app.on_key(&key('/'));
        type_text(&mut app, "qsx");
        assert!(matches!(&app.mode, InputMode::Filter(t) if t.text() == "qsx"));
        app.on_key(&code(KeyCode::Enter));
        assert_eq!(app.mode, InputMode::Normal);
        assert_eq!(app.filter.as_deref(), Some("qsx"), "Enter commits");
    }

    #[test]
    fn committing_valid_targets_stores_them_and_invalid_ones_stay_in_edit_mode() {
        let mut app = App::new(120, 40);
        app.on_key(&key('e'));
        type_text(&mut app, "192.168.1.0/24,gpu1");
        app.on_key(&code(KeyCode::Enter));
        assert_eq!(app.targets_text, "192.168.1.0/24,gpu1");
        assert_eq!(app.mode, InputMode::Normal);

        app.on_key(&key('e'));
        type_text(&mut app, ",10.0.0.0/99");
        app.on_key(&code(KeyCode::Enter));
        assert!(
            matches!(app.mode, InputMode::EditTargets(_)),
            "stays editing"
        );
        assert!(
            app.status
                .as_deref()
                .is_some_and(|s| s.starts_with("invalid targets"))
        );
        assert_eq!(
            app.targets_text, "192.168.1.0/24,gpu1",
            "the old value is kept"
        );
    }

    #[test]
    fn ctrl_c_quits_in_every_mode() {
        let ctrl_c = KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL);
        for setup in ['e', '/', '?', 'w', 'a'] {
            let mut app = App::new(120, 40);
            app.on_key(&key(setup));
            assert_eq!(app.on_key(&ctrl_c), Effect::Quit, "after {setup}");
        }
    }

    #[test]
    fn q_quits_only_in_normal_mode_and_modals_close_first() {
        let mut app = App::new(120, 40);
        app.on_key(&key('?'));
        assert_eq!(app.mode, InputMode::Modal(Modal::Help));
        assert_eq!(
            app.on_key(&key('s')),
            Effect::None,
            "global keys are suppressed"
        );
        app.on_key(&code(KeyCode::Esc));
        assert_eq!(app.mode, InputMode::Normal);
        assert_eq!(app.on_key(&key('q')), Effect::Quit);
    }

    #[test]
    fn start_and_cancel_follow_the_scan_state() {
        let mut app = App::new(120, 40);
        assert_eq!(app.on_key(&key('x')), Effect::None, "nothing to cancel");
        assert_eq!(app.on_key(&key('s')), Effect::StartScan);
        app.scan_started();
        assert_eq!(app.on_key(&key('s')), Effect::None, "already running");
        assert_eq!(app.on_key(&key('x')), Effect::CancelScan);
        assert!(matches!(
            app.scan,
            ScanState::Running {
                cancelling: true,
                ..
            }
        ));
    }

    #[test]
    fn focus_cycles_both_ways_and_the_overlay_exists_only_when_narrow() {
        let mut app = App::new(120, 40);
        assert_eq!(app.focus, Focus::Results);
        app.on_key(&code(KeyCode::Tab));
        assert_eq!(app.focus, Focus::Providers);
        app.on_key(&code(KeyCode::BackTab));
        assert_eq!(app.focus, Focus::Results);
        app.on_key(&key('p'));
        assert!(!app.overlay_open, "Wide has no overlay");
        app.resize(90, 30);
        assert_eq!(app.layout, LayoutKind::Narrow);
        app.on_key(&key('p'));
        assert!(app.overlay_open);
        app.resize(120, 30);
        assert!(
            !app.overlay_open,
            "the overlay closes when the layout widens"
        );
        app.resize(60, 20);
        assert_eq!(app.layout, LayoutKind::TooSmall);
    }

    #[test]
    fn scan_events_update_the_state() {
        let mut app = App::new(120, 40);
        app.scan_started();
        for ev in ndjson() {
            if let ScanEvent::Progress(p) = ev {
                app.on_msg(AppMsg::Progress(p));
                assert!(
                    matches!(&app.scan, ScanState::Running { progress, .. } if progress.len() == 1)
                );
            } else {
                app.on_msg(AppMsg::Event(Box::new(ev)));
            }
        }
        assert_eq!(app.warnings.len(), 1);
        assert!(matches!(&app.scan, ScanState::Done(s) if s.scan_id == "s1"));
        app.on_msg(AppMsg::Closed);
        assert!(
            matches!(app.scan, ScanState::Done(_)),
            "Closed after Finished changes nothing"
        );
    }

    #[test]
    fn closing_without_a_summary_is_a_failure_and_finished_errors_surface() {
        let mut app = App::new(120, 40);
        app.scan_started();
        app.on_msg(AppMsg::Closed);
        assert!(matches!(app.scan, ScanState::Failed(_)));

        app.scan_started();
        let finished: ScanEvent = serde_json::from_value(serde_json::json!({
            "event": "finished", "scan_id": "s", "duration_ms": 1, "hosts": 0, "ports_probed": 0,
            "ports_open": 0, "endpoints": 0, "endpoints_auth_required": 0,
            "endpoints_tls_failed": 0, "models": 0, "warnings": 0, "cancelled": false,
            "deadline_exceeded": false, "permits": {"connect": 1, "http": 1},
            "error": {"code": "no_hosts", "message": "bad\u{1b}[31m"}
        }))
        .expect("finished");
        app.on_msg(AppMsg::Event(Box::new(finished)));
        assert!(matches!(&app.scan, ScanState::Failed(m) if m == "no_hosts: bad[31m"));
    }

    #[test]
    fn dirty_is_set_by_changes_and_not_by_ignored_keys() {
        let mut app = App::new(120, 40);
        app.dirty = false;
        app.on_key(&key('z'));
        assert!(!app.dirty, "an unbound key changes nothing");
        app.on_key(&key('1'));
        assert!(app.dirty);
        assert_eq!(app.preset, Preset::Quick);
    }
}
