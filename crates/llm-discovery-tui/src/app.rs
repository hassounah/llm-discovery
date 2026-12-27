//! Application state and its transitions (TRD 3.7.4). Pure: no I/O, no terminal.

use std::cell::Cell;
use std::collections::{BTreeMap, HashMap};
use std::net::IpAddr;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use crossterm::event::KeyEvent;
use llm_discovery::{
    Capabilities, Capability, DiscoveredEndpoint, DiscoveredModel, ModelAccumulator, Progress,
    ProviderId, Providers, ScanEvent, ScanOptions, ScanSummary, ScanWarning, StageStats, Target,
    Targets,
};

use crate::advice;
use crate::cache::{Cache, CacheEntry};
use crate::chat::DirsSnapshot;
use crate::chat::ask::{
    AncestorGrant, AskAnswer, AskId, DirChange, DirEdit, DirLifetime, DirRow, GrantAction,
    ToolsState,
};
use crate::chat::copy;
use crate::chat::state::{AskPrompt, ChatState, Outcome};
use crate::chat::task::ChatEnvelope;
use crate::clipboard::Toast;
use crate::groups;
use crate::input::TextInput;
use crate::keymap::{self, Action, Mode, Preset};
use crate::layout::LayoutKind;
use crate::msg::{AppMsg, Envelope};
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
    /// The allowed folders (`/dirs`).
    Dirs,
    /// The details of the approval prompt that is open.
    AskDetails,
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
    /// The chat pane is open. Its text lives in [`App::chat`].
    Chat,
}

impl InputMode {
    /// The keymap mode.
    #[must_use]
    pub fn keymap_mode(&self) -> Mode {
        match self {
            Self::Normal => Mode::Normal,
            Self::EditTargets(_) => Mode::EditTargets,
            Self::Filter(_) => Mode::Filter,
            Self::Modal(Modal::AskDetails) => Mode::AskDetails,
            Self::Modal(Modal::Dirs) => Mode::Dirs,
            Self::Modal(_) => Mode::Modal,
            Self::Chat => Mode::Chat,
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

/// What the user selected: an item's identity, never a row index, so streaming re-sorts cannot
/// move the selection to a different item.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SelectionKey {
    /// An endpoint header, by its origin URL.
    Endpoint(String),
    /// A model card, by its endpoint origin and model id (`DiscoveredModel::key`).
    Model(String, String),
}

/// What is known about an endpoint that came from the hint cache and was not confirmed (plan
/// step 4.4 fills this in).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CachedInfo {
    /// When it was last seen, in seconds since the Unix epoch.
    pub last_seen_unix: u64,
    /// Whether the Hints capability is on, so the scan re-checks it.
    pub rechecked: bool,
}

/// An endpoint row group.
#[derive(Debug, Clone)]
pub struct EndpointView {
    /// The endpoint.
    pub endpoint: DiscoveredEndpoint,
    /// Whether its models are hidden.
    pub collapsed: bool,
    /// Set for a cached, unconfirmed endpoint.
    pub cached: Option<CachedInfo>,
    /// A cached endpoint that a scan with Hints on did not find again.
    pub not_found: bool,
}

impl EndpointView {
    /// A fresh, expanded view of a confirmed endpoint.
    #[must_use]
    pub fn new(endpoint: DiscoveredEndpoint) -> Self {
        Self {
            endpoint,
            collapsed: false,
            cached: None,
            not_found: false,
        }
    }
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
    /// Copy the selection: the loop asks [`App::copy_payload`] what to copy.
    Copy,
    /// The chat was opened: the loop works out the key (D34, D128) and opens or reuses its conversation.
    OpenChat,
    /// Start a turn for the last user message ([`App::chat_last_user`]): the loop stops any running one
    /// first, then starts a turn with [`App::chat_generation`].
    SendChat,
    /// Same as `SendChat`, from the retry key: the turn runs the last message again.
    RetryChat,
    /// Stop the running turn.
    CancelChat,
    /// The chat was closed: stop any running turn. The conversation is kept.
    CloseChat,
    /// The conversation was cleared: drop the running turn and start a fresh session.
    ClearChat,
    /// Reasoning was shown or hidden. Nothing to do but redraw.
    ToggleReasoning,
    /// The user answered the open ask: the loop takes it with [`App::take_ask_answer`] and hands it to the
    /// conversation. A deny-and-stop answer also stops the turn.
    AnswerAsk,
    /// The `/dirs` modal opened: the loop loads its rows.
    LoadDirs,
    /// The first `s` in `/dirs`: the loop asks every conversation what else the edits would revoke, then
    /// calls [`App::dirs_preview`].
    PreviewDirs,
    /// Apply the staged `/dirs` edits ([`App::take_dir_edits`]).
    ApplyDirs,
    /// `/tools`: the loop asks the backend to flip the file tools for the chat's model.
    ToggleTools,
}

// `Effect` carries no payload, so passing it around never allocates (Δ3).
const _: fn() = || {
    fn is_copy<T: Copy>() {}
    is_copy::<Effect>();
};

/// What the copy key puts on the clipboard.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CopyPayload {
    /// What was copied, for the toast: a model id or an endpoint origin.
    pub label: String,
    /// The pretty JSON.
    pub json: String,
}

/// How long a toast that is not sticky stays in the footer.
pub const TOAST_LIFETIME: Duration = Duration::from_secs(4);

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
    pub endpoints: BTreeMap<(IpAddr, u16), EndpointView>,
    /// Open ports seen by the sweep, with their connect time in milliseconds.
    pub open_ports: BTreeMap<(IpAddr, u16), u32>,
    /// The capabilities the running or last scan was started with, from its `Started` event.
    pub scan_capabilities: Option<Capabilities>,
    /// The counters each finished stage reported.
    pub stage_stats: BTreeMap<Capability, StageStats>,
    /// The selected item.
    pub selection: Option<SelectionKey>,
    /// The first visible line of the results pane. Kept here so scrolling is stable between
    /// frames; drawing only reads the app, hence the cell.
    pub results_scroll: Cell<usize>,
    /// The first visible row of the open modal (help or warnings).
    pub modal_scroll: usize,
    /// The largest valid `modal_scroll` for the modal as last drawn; drawing knows the wrapped
    /// size, so it writes it here for the scroll keys to clamp against.
    pub modal_limit: Cell<usize>,
    /// The current time, in seconds since the Unix epoch, for "last seen N days ago".
    pub now_unix: u64,
    /// Where the hint cache lives, for the help modal. `None` when no cache is in use.
    pub cache_path: Option<String>,
    /// The checked cache directory, when the cache is in use (not `--no-cache`, and safe).
    pub cache: Option<Cache>,
    /// The entries read from the cache at start, the base the next save is merged into.
    pub cached_entries: Vec<CacheEntry>,
    /// When the footer toast was shown, if it is not sticky.
    pub toast_at: Option<Instant>,
    /// Models, deduplicated.
    pub models: ModelAccumulator,
    /// Warnings of the scan.
    pub warnings: Vec<ScanWarning>,
    /// The applied filter.
    pub filter: Option<String>,
    /// A one-line message in the footer.
    pub status: Option<String>,
    /// The providers list.
    pub providers: Vec<ProviderRow>,
    /// The cursor in the providers list.
    pub provider_cursor: usize,
    /// The capabilities a scan would run.
    pub capabilities: Capabilities,
    /// The cursor in the capability list.
    pub mode_cursor: usize,
    /// The last targets text that did not parse, with the library's suggestion.
    pub targets_error: Option<String>,
    /// What pressing `s` would scan, from `Targets::preview`.
    pub scope: Option<String>,
    /// The header banners.
    pub banners: Banners,
    /// Credentials exist and no targets were given: the scope warning line is shown.
    pub scope_warning: bool,
    /// Whether public addresses may be scanned (affects the scope preview).
    pub allow_public: bool,
    /// Extra ports to sweep for a provider (`--add-port ID=PORT`).
    pub extra_ports: Vec<(ProviderId, u16)>,
    /// How many warnings were dropped after [`MAX_WARNINGS`].
    pub warnings_dropped: u64,
    /// The generation of the current (or last) scan; messages from other generations are stale.
    pub generation: u64,
    /// Whether the screen must be redrawn.
    pub dirty: bool,
    /// The open chat, when there is one (also while a modal is open over it).
    pub chat: Option<ChatState>,
    /// The model the open chat talks to.
    pub chat_model: Option<DiscoveredModel>,
    /// The (origin, model id) of the open chat.
    chat_key: Option<(String, String)>,
    /// Closed chats, kept until the TUI exits so that reopening restores the transcript.
    chat_cache: HashMap<(String, String), ChatState>,
    /// The help modal was opened from the chat, so closing it returns there.
    pub chat_behind_modal: bool,
    /// The `/dirs` modal's state.
    pub dirs: DirsState,
    /// Notes from the tools that came while no chat was open, shown in the next chat (ID38).
    pending_notes: Vec<String>,
    /// Older notes were dropped from `pending_notes`.
    notes_dropped: bool,
    /// The time of the last tick, for the flash, the spinner and the loading label.
    pub now: Instant,
}

/// The most warnings kept; a noisy scan must not grow memory without bound.
pub const MAX_WARNINGS: usize = 1000;

/// How far PgUp and PgDn move.
const PAGE: usize = 5;

/// The most notes kept for the next chat while none is open (ID38).
const PENDING_NOTES_MAX: usize = 32;

/// The capabilities the mode panel lists, in execution order.
pub const CAPABILITY_ROWS: [Capability; 5] = [
    Capability::Hints,
    Capability::HostAlive,
    Capability::PortSweep,
    Capability::Identify,
    Capability::Enrich,
];

/// A provider checkbox.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProviderRow {
    /// The id.
    pub id: ProviderId,
    /// The display name.
    pub name: String,
    /// Whether a scan looks for it.
    pub enabled: bool,
}

/// The state of the `/dirs` modal (B4): the rows of the last load (kept between opens, shown as "checking…"
/// until the next load arrives), the staged edits, and where the two-phase apply is.
#[derive(Debug, Default)]
pub struct DirsState {
    rows: Vec<DirRow>,
    loading: bool,
    selected: usize,
    /// The staged edit of each row, by index.
    staged: Vec<Option<DirChange>>,
    /// The staged edits as the loop takes them, rebuilt on every change.
    edits: Vec<DirEdit>,
    read_only: Option<String>,
    cwd_refusal: Option<&'static str>,
    /// What the first `s` found the apply would also remove. Non-empty means the second `s` applies.
    also_removed: Vec<AncestorGrant>,
    previewed: bool,
    /// The read-only notice was shown for what is staged now (ID34).
    ro_noticed: bool,
    confirm_discard: bool,
    applying: bool,
    note: Option<String>,
    /// A load that arrived during a preview or an apply, held until it is safe to swap the rows (M4, M5).
    pending: Option<DirsSnapshot>,
}

impl DirsState {
    /// Replaces the rows. Edits staged on the old rows follow their folder; a preview, a discard question or
    /// a stale mark belong to the old rows, so they end (M2).
    fn install(&mut self, snapshot: DirsSnapshot) {
        self.previewed = false;
        self.also_removed.clear();
        self.confirm_discard = false;
        self.pending = None;
        let old: Vec<(PathBuf, Option<DirChange>)> = self
            .rows
            .iter()
            .zip(&self.staged)
            .map(|(row, change)| (row.raw.clone(), *change))
            .collect();
        self.staged = snapshot
            .rows
            .iter()
            .map(|row| {
                old.iter()
                    .find(|(path, _)| *path == row.raw)
                    .and_then(|(_, change)| *change)
            })
            .collect();
        self.rows = snapshot.rows;
        self.read_only = snapshot.read_only;
        self.cwd_refusal = snapshot.cwd_refusal;
        self.loading = false;
        self.selected = self.selected.min(self.rows.len().saturating_sub(1));
        self.rebuild();
    }

    /// Rebuilds `edits` from `staged`. An edit names the row's own folder (`raw`), never its display text
    /// (ID29): a lossy, capped or escaped name still removes the grant it shows.
    fn rebuild(&mut self) {
        self.edits = self
            .rows
            .iter()
            .zip(&self.staged)
            .filter_map(|(row, change)| {
                Some(DirEdit {
                    path: row.raw.clone(),
                    change: (*change)?,
                })
            })
            .collect();
        self.staged.resize(self.rows.len(), None);
    }

    /// A change of what is staged: the preview is stale, and so is the note.
    fn staged_changed(&mut self) {
        self.ro_noticed = false;
        self.previewed = false;
        self.also_removed.clear();
        self.note = None;
        self.rebuild();
    }

    /// Whether the store is read-only and an edit is staged on a saved row.
    fn read_only_saved_staged(&self) -> bool {
        self.read_only.is_some()
            && self
                .rows
                .iter()
                .zip(&self.staged)
                .any(|(row, change)| change.is_some() && row.lifetime == DirLifetime::Saved)
    }

    fn has_staged(&self) -> bool {
        self.staged.iter().any(Option::is_some)
    }

    /// What the modal draws.
    #[must_use]
    pub fn view<'a>(&'a self, tools_off: Option<&'a str>) -> crate::ui::dirs::DirsView<'a> {
        crate::ui::dirs::DirsView {
            rows: &self.rows,
            loading: self.loading,
            staged: &self.staged,
            selected: self.selected,
            read_only: self.read_only.as_deref(),
            cwd_refusal: self.cwd_refusal,
            tools_off,
            also_removed: &self.also_removed,
            confirm_discard: self.confirm_discard,
            applying: self.applying,
            note: self.note.as_deref(),
        }
    }

    /// Stages `change` on the selected row, or takes the staged one back when it is the same.
    fn stage(&mut self, change: impl Fn(&DirRow) -> DirChange) {
        if self.applying {
            self.note = Some(copy::APPLYING_NOTE.to_owned());
            return;
        }
        if self.loading {
            // the rows are old or stale: an edit now could name a folder the reload is about to change (M3)
            self.note = Some(copy::DIRS_STILL_CHECKING.to_owned());
            return;
        }
        let Some(row) = self.rows.get(self.selected) else {
            return;
        };
        let wanted = change(row);
        let slot = &mut self.staged[self.selected];
        *slot = if *slot == Some(wanted) {
            None
        } else {
            Some(wanted)
        };
        self.staged_changed();
    }
}

/// Banners in the header, as plain text.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Banners {
    /// `--insecure` is set.
    pub insecure: bool,
    /// The token banner text, when credentials are active.
    pub token: Option<String>,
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
            open_ports: BTreeMap::new(),
            scan_capabilities: None,
            stage_stats: BTreeMap::new(),
            selection: None,
            results_scroll: Cell::new(0),
            modal_scroll: 0,
            modal_limit: Cell::new(0),
            now_unix: 0,
            cache_path: None,
            cache: None,
            cached_entries: Vec::new(),
            toast_at: None,
            models: ModelAccumulator::default(),
            warnings: Vec::new(),
            filter: None,
            status: None,
            providers: Providers::builtin()
                .enabled()
                .map(|def| ProviderRow {
                    id: def.id().clone(),
                    name: def.display_name().to_owned(),
                    enabled: true,
                })
                .collect(),
            provider_cursor: 0,
            capabilities: Capabilities::STANDARD,
            mode_cursor: 0,
            targets_error: None,
            scope: None,
            banners: Banners::default(),
            scope_warning: false,
            allow_public: false,
            extra_ports: Vec::new(),
            warnings_dropped: 0,
            generation: 0,
            dirty: true,
            chat: None,
            chat_model: None,
            chat_key: None,
            chat_cache: HashMap::new(),
            chat_behind_modal: false,
            dirs: DirsState::default(),
            pending_notes: Vec::new(),
            notes_dropped: false,
            now: Instant::now(),
        }
    }

    /// Enables exactly `ids` in the providers list.
    pub fn select_providers(&mut self, ids: &[ProviderId]) {
        for row in &mut self.providers {
            row.enabled = ids.contains(&row.id);
        }
        self.dirty = true;
    }

    /// The enabled providers. The scan starter reads this once scans are wired (plan step 3.3).
    #[must_use]
    pub fn enabled_providers(&self) -> Vec<ProviderId> {
        self.providers
            .iter()
            .filter(|r| r.enabled)
            .map(|r| r.id.clone())
            .collect()
    }

    /// Chooses a preset. `Custom` keeps the current capabilities.
    pub fn set_preset(&mut self, preset: Preset) {
        self.preset = preset;
        match preset {
            Preset::Quick => self.capabilities = Capabilities::QUICK,
            Preset::Standard => self.capabilities = Capabilities::STANDARD,
            Preset::All => self.capabilities = Capabilities::ALL,
            Preset::Custom => {}
        }
        self.dirty = true;
    }

    /// The error that stops a scan from starting with the current capabilities, if any. Enrich
    /// without Identify is shown inline as soon as it is selected.
    #[must_use]
    pub fn capability_error(&self) -> Option<String> {
        self.capabilities.validate().err().map(|e| e.to_string())
    }

    /// Recomputes what pressing `s` would scan, with `Targets::preview` (no DNS, no traffic). With
    /// no targets the scope is this machine's networks and loopback.
    pub fn refresh_scope(&mut self) {
        let local = self.targets_text.trim().is_empty();
        // Credentials will be offered to whatever the scan finds when the user chose no targets.
        // Derived here so that editing the targets moves the warning in both directions.
        self.scope_warning = self.banners.token.is_some() && local;
        let targets = if local {
            Some(Targets::from(Target::local()))
        } else {
            Targets::parse(&self.targets_text).ok()
        };
        self.scope = targets.and_then(|t| {
            let options = ScanOptions::builder()
                .allow_public_targets(self.allow_public)
                .build()
                .ok()?;
            Some(view::scope_line(&t.preview(&options), local))
        });
        self.dirty = true;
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
        if let Some(chat) = self.chat.as_mut() {
            chat.restart_quiet(self.now);
        }
        self.dirty = true;
    }

    /// Whether a scan is running.
    #[must_use]
    pub fn scanning(&self) -> bool {
        matches!(self.scan, ScanState::Running { .. })
    }

    /// The generation the next scan will carry.
    #[must_use]
    pub fn next_generation(&self) -> u64 {
        self.generation + 1
    }

    /// Marks a scan as started. Messages from any other generation are ignored from now on.
    pub fn scan_started(&mut self, generation: u64) {
        self.generation = generation;
        self.warnings_dropped = 0;
        self.scan = ScanState::Running {
            progress: BTreeMap::new(),
            cancelling: false,
        };
        // Cached endpoints stay until the scan confirms them.
        self.endpoints.retain(|_, v| v.cached.is_some());
        let rechecked = self.rechecks_cached();
        for v in self.endpoints.values_mut() {
            v.not_found = false;
            if let Some(cached) = &mut v.cached {
                cached.rechecked = rechecked;
            }
        }
        self.open_ports.clear();
        self.stage_stats.clear();
        self.scan_capabilities = None;
        self.selection = None;
        self.results_scroll.set(0);
        self.models = ModelAccumulator::default();
        self.warnings.clear();
        self.status = None;
        self.dirty = true;
    }

    /// Whether a scan with the current capabilities re-checks cached endpoints.
    #[must_use]
    pub fn rechecks_cached(&self) -> bool {
        self.capabilities.contains(Capability::Hints)
    }

    /// Marks the cached endpoints a finished scan did not confirm. Only a scan with Hints on can
    /// say so: without it the cached rows were never looked at.
    pub fn mark_cached_not_found(&mut self) {
        let hints_ran = self
            .scan_capabilities
            .is_some_and(|c| c.contains(Capability::Hints));
        if !hints_ran {
            return;
        }
        for view in self.endpoints.values_mut().filter(|v| v.cached.is_some()) {
            view.not_found = true;
        }
        self.dirty = true;
    }

    /// What the copy key copies: the selected model (as the library's JSON) or the selected
    /// endpoint. A cached endpoint was not confirmed by this run, so it is refused.
    ///
    /// # Errors
    ///
    /// The message to show when nothing can be copied.
    pub fn copy_payload(&self) -> Result<CopyPayload, &'static str> {
        match self.selection.as_ref().ok_or(view::COPY_NOTHING)? {
            SelectionKey::Endpoint(origin) => {
                let view = self
                    .endpoints
                    .values()
                    .find(|v| &groups::origin(&v.endpoint) == origin)
                    .ok_or(view::COPY_NOTHING)?;
                if view.cached.is_some() {
                    return Err(view::COPY_CACHED);
                }
                Ok(CopyPayload {
                    label: origin.clone(),
                    json: serde_json::to_string_pretty(&view.endpoint)
                        .map_err(|_| view::COPY_FAILED)?,
                })
            }
            SelectionKey::Model(origin, id) => {
                let models = self.models.models();
                let model = models
                    .iter()
                    .find(|m| &groups::origin(&m.endpoint) == origin && m.id() == id)
                    .ok_or(view::COPY_NOTHING)?;
                Ok(CopyPayload {
                    label: id.clone(),
                    json: serde_json::to_string_pretty(model).map_err(|_| view::COPY_FAILED)?,
                })
            }
        }
    }

    /// Shows `toast` in the footer. A toast that is not sticky goes away after
    /// [`TOAST_LIFETIME`], see [`App::expire_toast`].
    pub fn set_toast(&mut self, toast: &Toast, now: Instant) {
        self.status = Some(view::render_safe(&toast.text).into_owned());
        self.toast_at = (!toast.sticky).then_some(now);
        self.dirty = true;
    }

    /// Clears a toast that has been up for [`TOAST_LIFETIME`].
    pub fn expire_toast(&mut self, now: Instant) {
        if self
            .toast_at
            .is_some_and(|at| now.saturating_duration_since(at) >= TOAST_LIFETIME)
        {
            self.toast_at = None;
            self.status = None;
            self.dirty = true;
        }
    }

    /// A scan could not be started, with the error's stable `code` and its `message`.
    pub fn scan_failed(&mut self, code: &str, message: &str) {
        self.scan = ScanState::Failed(advice::failure_text(code, message));
        self.dirty = true;
    }

    /// Applies a message from the forwarder. A message from an earlier scan is dropped.
    pub fn on_msg(&mut self, envelope: Envelope) {
        if envelope.generation != self.generation {
            return;
        }
        self.dirty = true;
        match envelope.msg {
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
            ScanEvent::Started { capabilities, .. } => self.scan_capabilities = Some(capabilities),
            ScanEvent::PortOpen { open } => {
                self.open_ports
                    .insert((open.host.ip, open.port), open.rtt_ms);
            }
            ScanEvent::ProviderIdentified { endpoint } => {
                // A confirmed endpoint replaces a cached one but keeps its fold state.
                let key = (endpoint.host.ip, endpoint.port);
                let collapsed = self.endpoints.get(&key).is_some_and(|v| v.collapsed);
                let mut view = EndpointView::new(endpoint);
                view.collapsed = collapsed;
                self.endpoints.insert(key, view);
            }
            ScanEvent::ModelFound { model } | ScanEvent::ModelEnriched { model } => {
                let key = (model.endpoint.host.ip, model.endpoint.port);
                self.endpoints
                    .entry(key)
                    .or_insert_with(|| EndpointView::new(model.endpoint.clone()));
            }
            ScanEvent::EndpointAliased { alias, .. } => {
                let alias = alias.as_str().trim_end_matches('/').to_owned();
                self.endpoints
                    .retain(|_, v| groups::origin(&v.endpoint) != alias);
            }
            ScanEvent::StageComplete { stage, stats } => {
                self.stage_stats.insert(stage, stats);
            }
            ScanEvent::Warning(w) => {
                if self.warnings.len() < MAX_WARNINGS {
                    self.warnings.push(w);
                } else {
                    self.warnings_dropped += 1;
                }
            }
            ScanEvent::Finished(summary) => {
                self.scan = match summary.error.as_ref() {
                    Some(failure) => {
                        ScanState::Failed(advice::failure_text(&failure.code, &failure.message))
                    }
                    None => ScanState::Done(Box::new(summary)),
                };
            }
            _ => {}
        }
    }

    /// Handles a key event.
    pub fn on_key(&mut self, event: &KeyEvent) -> Effect {
        // While an approval prompt is open, every key event of any kind (press, release, repeat, bound or
        // not) restarts its quiet period, whatever mode the key lands in (D358, PS-M7).
        if let Some(chat) = self.chat.as_mut() {
            chat.note_key_event(self.now);
        }
        let Some(action) = keymap::dispatch(self.mode.keymap_mode(), event) else {
            return Effect::None;
        };
        self.dirty = true;
        self.apply(action)
    }

    /// Handles pasted text (PU-H5). While an approval prompt is open it is dropped in every mode and only
    /// restarts the quiet period. Otherwise it goes into the targets editor, the filter or the chat draft,
    /// with every control character and newline turned into a space, so a pasted newline never submits.
    /// In any other mode it is dropped.
    pub fn on_paste(&mut self, text: &str) -> Effect {
        if let Some(chat) = self.chat.as_mut()
            && chat.ask_open()
        {
            chat.restart_quiet(self.now);
            return Effect::None;
        }
        let one_line: String = text
            .chars()
            .map(|c| if c.is_control() { ' ' } else { c })
            .collect();
        match &mut self.mode {
            InputMode::EditTargets(input) | InputMode::Filter(input) => {
                for c in one_line.chars() {
                    input.apply(Action::Insert(c));
                }
            }
            InputMode::Chat => {
                if let Some(chat) = self.chat.as_mut() {
                    chat.paste(&one_line);
                }
            }
            _ => return Effect::None,
        }
        self.dirty = true;
        Effect::None
    }

    /// The terminal gained focus: restarts the approval quiet period (D358).
    pub fn on_focus(&mut self) -> Effect {
        if let Some(chat) = self.chat.as_mut() {
            chat.restart_quiet(self.now);
        }
        Effect::None
    }

    /// Closes the prompt and marks every open tool line stopped. The loop calls it from `end_run`.
    pub fn finalise_open(&mut self) {
        if let Some(chat) = self.chat.as_mut() {
            chat.finalise_open();
            self.dirty = true;
        }
        self.sync_viewer();
    }

    /// The answer to the open ask, once.
    pub fn take_ask_answer(&mut self) -> Option<(AskId, AskAnswer)> {
        self.chat.as_mut().and_then(ChatState::take_ask_answer)
    }

    /// Tells the open chat why saved folders cannot change this run, or `None` when they can: the Always
    /// prompt says "this session only" while it is set (D331).
    pub fn set_store_read_only(&mut self, why: Option<String>) {
        if let Some(chat) = self.chat.as_mut() {
            chat.set_store_read_only(why.as_deref());
            self.dirty = true;
        }
    }

    /// Tells the open chat whether its file tools are on (the loop asks the backend when the chat opens, when a
    /// turn starts and after an apply), so the status line and `/dirs` can say so.
    pub fn set_tools_state(&mut self, state: ToolsState) {
        if let Some(chat) = self.chat.as_mut() {
            chat.set_tools_state(state);
            self.dirty = true;
        }
    }

    /// The staged `/dirs` edits, without taking them: the loop reads them for the preview (first `s`) and takes
    /// them for the apply (second `s`) (ID24).
    pub fn dir_edits(&self) -> &[DirEdit] {
        &self.dirs.edits
    }

    /// The staged `/dirs` edits, for the apply only. The modal keeps showing them as staged until
    /// [`App::dirs_applied`].
    pub fn take_dir_edits(&mut self) -> Vec<DirEdit> {
        self.dirs.edits.clone()
    }

    /// The rows for the `/dirs` modal arrived. Edits staged on the cached rows follow their folder.
    pub fn dirs_loaded(&mut self, snapshot: DirsSnapshot) {
        self.dirty = true;
        let d = &mut self.dirs;
        if d.applying || d.previewed {
            // never swap the rows under a preview or an apply (M4, M5): what the second `s` applies is what
            // the first `s` showed. The rows come when the preview is left; after an apply the loop reloads.
            d.pending = Some(snapshot);
            return;
        }
        d.install(snapshot);
    }

    /// The advisory preview of what an apply would also revoke. An empty list applies at once; a longer one
    /// is drawn, and the second `s` applies (PU-C1).
    pub fn dirs_preview(&mut self, list: Vec<AncestorGrant>) -> Effect {
        self.dirty = true;
        let d = &mut self.dirs;
        if d.applying || !d.has_staged() {
            return Effect::None;
        }
        if list.is_empty() {
            d.applying = true;
            return Effect::ApplyDirs;
        }
        d.also_removed = list;
        d.previewed = true;
        Effect::None
    }

    /// An apply that never started (tools off, no store, a job already running): the rows and the staged edits
    /// stay as they are, `applying` is cleared, and the note says why. Unlike [`App::dirs_applied`], it never
    /// draws a change that did not happen.
    pub fn dirs_not_applied(&mut self, note: String) {
        let d = &mut self.dirs;
        d.applying = false;
        d.note = Some(note);
        self.dirty = true;
    }

    /// The result note of a `/dirs` apply: the staged edits are done, and the rows show them.
    pub fn dirs_applied(&mut self, note: String) {
        let d = &mut self.dirs;
        d.applying = false;
        // The rows are never built from the staged edits: an edit that failed live or in the store must stay
        // listed (ID32). They are marked stale, and the loop reloads them from the hub, which replaces them.
        d.staged = vec![None; d.rows.len()];
        d.staged_changed();
        d.confirm_discard = false;
        // a load held during the apply is older than the apply: the loop reloads
        d.pending = None;
        d.loading = true;
        d.note = Some(note);
        self.dirty = true;
    }

    /// Opens the `/dirs` modal at its top with the cached rows, which say "checking…" until the load comes.
    fn open_dirs(&mut self) -> Effect {
        let d = &mut self.dirs;
        d.loading = true;
        d.selected = d.selected.min(d.rows.len().saturating_sub(1));
        d.confirm_discard = false;
        d.previewed = false;
        d.also_removed.clear();
        d.note = None;
        self.open_modal(Modal::Dirs);
        Effect::LoadDirs
    }

    /// A key in the `/dirs` modal.
    fn apply_dirs(&mut self, action: Action) -> Effect {
        self.dirty = true;
        let d = &mut self.dirs;
        if d.confirm_discard {
            // the discard question: y discards and closes; anything else goes back
            d.confirm_discard = false;
            if action == Action::DirsYes {
                d.staged = vec![None; d.rows.len()];
                d.staged_changed();
                self.close_dirs();
            }
            return Effect::None;
        }
        match action {
            Action::Up => d.selected = d.selected.saturating_sub(1),
            Action::Down => d.selected = (d.selected + 1).min(d.rows.len().saturating_sub(1)),
            Action::DirsRemove => d.stage(|_| DirChange::Remove),
            Action::DirsMode => d.stage(|row| {
                DirChange::SetMode(match row.mode {
                    GrantAction::Write => GrantAction::Read,
                    GrantAction::Read => GrantAction::Write,
                })
            }),
            Action::DirsApply => {
                if d.applying {
                    d.note = Some(copy::APPLYING_NOTE.to_owned());
                } else if d.loading {
                    d.note = Some(copy::DIRS_STILL_CHECKING.to_owned());
                } else if !d.has_staged() {
                    d.note = Some(copy::DIRS_NOTHING_STAGED.to_owned());
                } else if d.previewed {
                    d.applying = true;
                    return Effect::ApplyDirs;
                } else if !d.ro_noticed && d.read_only_saved_staged() {
                    // The user can always take access away, but with a read-only store a saved folder comes
                    // back at the next start: say so before the preview (ID34).
                    d.ro_noticed = true;
                    let why = d.read_only.clone().unwrap_or_default();
                    d.note = Some(copy::dirs_read_only_notice(&why));
                } else {
                    return Effect::PreviewDirs;
                }
            }
            Action::CloseModal => {
                if d.previewed {
                    // Esc goes back from the preview to the staging
                    d.previewed = false;
                    d.also_removed.clear();
                    // a load that came meanwhile can be shown now
                    if let Some(held) = d.pending.take() {
                        d.install(held);
                    }
                } else if d.applying {
                    // Esc never looks like a cancel: the apply goes on (L6)
                    d.note = Some(copy::DIRS_APPLY_CONTINUES.to_owned());
                } else if d.has_staged() {
                    d.confirm_discard = true;
                } else {
                    self.close_dirs();
                }
            }
            _ => {}
        }
        Effect::None
    }

    /// Closes the `/dirs` modal for the chat behind it. A prompt that was open is quiet again from the key
    /// that closed it: every key restarts the period before it is handled (row s12k).
    fn close_dirs(&mut self) {
        self.mode = if self.chat.is_some() {
            InputMode::Chat
        } else {
            InputMode::Normal
        };
        self.chat_behind_modal = false;
    }

    fn apply(&mut self, action: Action) -> Effect {
        if action == Action::Quit {
            return Effect::Quit;
        }
        let before = self.mode.keymap_mode();
        let had_chat_behind = self.chat_behind_modal;
        let effect = match &mut self.mode {
            InputMode::EditTargets(input) | InputMode::Filter(input) => {
                if matches!(action, Action::Commit | Action::Cancel) {
                    self.finish_edit(action == Action::Commit);
                } else {
                    input.apply(action);
                }
                Effect::None
            }
            InputMode::Chat => self.apply_chat(action),
            InputMode::Modal(Modal::AskDetails) => self.apply_viewer(action),
            InputMode::Modal(Modal::Dirs) => self.apply_dirs(action),
            InputMode::Modal(_) => {
                match action {
                    Action::CloseModal => {
                        // Closing a modal over an approval prompt re-arms it (D303).
                        if let Some(chat) = self.chat.as_mut() {
                            chat.restart_quiet(self.now);
                        }
                        // Help opened from the chat returns to it, draft and scroll untouched.
                        self.mode = if self.chat_behind_modal && self.chat.is_some() {
                            InputMode::Chat
                        } else {
                            InputMode::Normal
                        };
                        self.chat_behind_modal = false;
                    }
                    Action::Up
                    | Action::Down
                    | Action::PageUp
                    | Action::PageDown
                    | Action::Home
                    | Action::End => self.scroll_modal(action),
                    _ => {}
                }
                Effect::None
            }
            InputMode::Normal => self.apply_normal(action),
        };
        debug_assert!(
            before == self.mode.keymap_mode()
                || keymap::next_mode(before, action) == self.mode.keymap_mode()
                // Two moves the keymap cannot know, because they depend on state: Enter on a model
                // opens the chat, and closing the help modal returns to a chat only when one is behind it.
                || (before == Mode::Normal
                    && self.mode.keymap_mode() == Mode::Chat
                    && effect == Effect::OpenChat)
                || (before == Mode::Modal
                    && self.mode.keymap_mode() == Mode::Chat
                    && had_chat_behind)
                // `v` on an approval prompt opens its viewer: the key is a prompt key, not a binding.
                || (before == Mode::Chat && self.mode == InputMode::Modal(Modal::AskDetails))
                // `y` on the discard question closes the folders and goes back to the chat.
                || (before == Mode::Dirs
                    && self.mode.keymap_mode() == Mode::Chat
                    && action == Action::DirsYes)
                // `/dirs` typed and sent opens the folders modal, as Alt-W does.
                || (before == Mode::Chat && self.mode == InputMode::Modal(Modal::Dirs))
                // An answer key inside the viewer answers the prompt, which closes the viewer.
                || (before == Mode::AskDetails && self.mode.keymap_mode() == Mode::Chat)
        );
        effect
    }

    /// A key in the approval viewer. Esc goes back to the prompt and re-arms it; it never denies. Scroll
    /// keys move the viewer. The answer keys go to the prompt's own state machine, with its arming and
    /// scope rules; every other key does nothing.
    fn apply_viewer(&mut self, action: Action) -> Effect {
        if !self.chat.as_ref().is_some_and(ChatState::ask_open) {
            self.close_viewer();
            return Effect::None;
        }
        match action {
            Action::CloseModal => {
                if let Some(chat) = self.chat.as_mut() {
                    chat.leave_viewer();
                    chat.restart_quiet(self.now);
                }
                self.close_viewer();
                Effect::None
            }
            Action::Up
            | Action::Down
            | Action::PageUp
            | Action::PageDown
            | Action::Home
            | Action::End => {
                self.scroll_modal(action);
                // what was on screen is not any more: the next frame says what is
                if let Some(chat) = self.chat.as_ref() {
                    chat.note_viewer_drawn(false, false);
                }
                Effect::None
            }
            // `a` and `y` are the Always question, which the viewer shows whole (ID12).
            Action::Insert(c)
                if matches!(
                    c.to_ascii_lowercase(),
                    'o' | 't' | 's' | 'a' | 'y' | 'n' | 'x'
                ) =>
            {
                let outcome = self
                    .chat
                    .as_mut()
                    .map_or(Outcome::None, |chat| chat.apply_in_viewer(action, self.now));
                if outcome == Outcome::Answer {
                    self.close_viewer();
                    Effect::AnswerAsk
                } else {
                    // a question that just opened is the first thing to read
                    if matches!(action, Action::Insert('a' | 'A'))
                        && self
                            .chat
                            .as_ref()
                            .and_then(ChatState::ask)
                            .is_some_and(AskPrompt::confirming)
                    {
                        self.modal_scroll = 0;
                    }
                    Effect::None
                }
            }
            _ => Effect::None,
        }
    }

    /// Leaves the viewer for the chat behind it.
    fn close_viewer(&mut self) {
        self.mode = if self.chat.is_some() {
            InputMode::Chat
        } else {
            InputMode::Normal
        };
        self.chat_behind_modal = false;
        self.dirty = true;
    }

    /// The prompt closed under an open viewer (the call finished, or the reply was stopped), or a new ask
    /// replaced it (the viewer was opened for the old one only): the viewer goes back to the chat.
    fn sync_viewer(&mut self) {
        let opened_for_this_ask = self
            .chat
            .as_ref()
            .and_then(ChatState::ask)
            .is_some_and(AskPrompt::viewer_opened);
        if self.mode == InputMode::Modal(Modal::AskDetails) && !opened_for_this_ask {
            self.close_viewer();
        }
    }

    // --- Chat ---

    /// Whether the chat pane is on screen: open, or behind the help modal.
    #[must_use]
    pub fn chat_visible(&self) -> bool {
        self.chat.is_some() && (matches!(self.mode, InputMode::Chat) || self.chat_behind_modal)
    }

    /// The generation of the open chat's current turn.
    #[must_use]
    pub fn chat_generation(&self) -> u64 {
        self.chat.as_ref().map_or(0, ChatState::generation)
    }

    /// The (origin, model id) of the open chat: what the loop keys its conversations by.
    #[must_use]
    pub fn chat_key(&self) -> Option<&(String, String)> {
        self.chat_key.as_ref()
    }

    /// The last message sent in the open chat: what a turn starts from.
    #[must_use]
    pub fn chat_last_user(&self) -> Option<&str> {
        self.chat.as_ref().and_then(ChatState::last_user)
    }

    /// Applies a message from the chat turn. A message from another generation, or for a chat that is
    /// closed, is dropped.
    pub fn on_chat_msg(&mut self, envelope: ChatEnvelope) {
        if let Some(chat) = &mut self.chat
            && chat.on_msg(envelope, self.now)
        {
            self.dirty = true;
        }
        self.sync_viewer();
    }

    /// Sets the key notice of the open chat (D34).
    pub fn set_chat_notice(&mut self, notice: Option<&str>) {
        if let Some(chat) = &mut self.chat {
            chat.set_notice(notice);
            self.dirty = true;
        }
    }

    /// Adds a note to the open chat's transcript.
    ///
    /// With no chat open the note is kept and shown in the next chat that opens, once (ID38): the tools hand
    /// their notes over only once, so a note dropped here would be lost. The list is capped.
    pub fn push_chat_note(&mut self, note: &str) {
        if let Some(chat) = &mut self.chat {
            chat.push_note(note);
            self.dirty = true;
        } else {
            if self.pending_notes.len() >= PENDING_NOTES_MAX {
                self.pending_notes.remove(0);
                self.notes_dropped = true;
            }
            self.pending_notes.push(note.to_owned());
        }
    }

    /// The backend cannot chat at all: drops the pane just opened, without keeping it, and says why in
    /// the footer.
    pub fn chat_unavailable(&mut self, reason: &str) {
        self.chat = None;
        self.chat_key = None;
        self.chat_model = None;
        self.chat_behind_modal = false;
        self.mode = InputMode::Normal;
        self.toast_text(reason);
        self.dirty = true;
    }

    /// The backend could not start the turn.
    pub fn chat_start_failed(&mut self, reason: &str) {
        if let Some(chat) = &mut self.chat {
            chat.start_failed(reason);
            self.dirty = true;
        }
    }

    /// Moves the clock the arming reads to `now`. It never moves back, so a stale stamp cannot make an old
    /// quiet period look longer. The loop stamps every input and chat event as it takes it, so that after a
    /// stall an ask and the keys queued behind it get the time they really arrived, not the last tick's (ID9).
    pub fn stamp(&mut self, now: Instant) {
        if now > self.now {
            self.now = now;
        }
    }

    /// The loop calls this right after `terminal.draw` returned Ok, with the time then: a prompt that frame
    /// showed starts its quiet period. A frame that failed, or the too-small screen, starts nothing.
    pub fn note_frame_shown(&self, now: Instant) {
        if let Some(chat) = &self.chat {
            chat.note_frame_shown(now);
        }
    }

    /// Every tick: moves the clock, lets held-back text into the transcript, and keeps the spinner and
    /// the loading label moving while a reply runs.
    pub fn chat_tick(&mut self, now: Instant) {
        self.stamp(now);
        if let Some(chat) = &mut self.chat
            && (chat.tick(now) || chat.streaming() || chat.ask_arming(now))
        {
            self.dirty = true;
        }
    }

    fn apply_chat(&mut self, action: Action) -> Effect {
        let Some(chat) = self.chat.as_mut() else {
            self.mode = InputMode::Normal;
            return Effect::None;
        };
        match chat.apply(action, self.now) {
            Outcome::None if action == Action::ChatReasoning => Effect::ToggleReasoning,
            Outcome::None => Effect::None,
            Outcome::Start { .. } if action == Action::ChatRetry => Effect::RetryChat,
            Outcome::Start { .. } => Effect::SendChat,
            Outcome::Stop => Effect::CancelChat,
            Outcome::Close { .. } => {
                self.close_chat();
                Effect::CloseChat
            }
            Outcome::Dirs => self.open_dirs(),
            Outcome::Tools => Effect::ToggleTools,
            Outcome::Help => {
                self.open_modal(Modal::Help);
                Effect::None
            }
            Outcome::Cleared { .. } => Effect::ClearChat,
            Outcome::Answer => Effect::AnswerAsk,
            Outcome::Details => {
                self.open_modal(Modal::AskDetails);
                Effect::None
            }
        }
    }

    /// Opens the chat for the selected model, or says why it cannot be.
    fn open_chat(&mut self) -> Effect {
        let Some(SelectionKey::Model(origin, id)) = self.selection.clone() else {
            return Effect::None;
        };
        let cached = self
            .endpoints
            .values()
            .any(|v| groups::origin(&v.endpoint) == origin && v.cached.is_some());
        if cached {
            self.toast_text(view::CHAT_CACHED);
            return Effect::None;
        }
        let found = self
            .models
            .models()
            .iter()
            .find(|m| groups::origin(&m.endpoint) == origin && m.id() == id)
            .cloned();
        let Some(model) = found else {
            self.toast_text(view::CHAT_NO_MODEL);
            return Effect::None;
        };
        let key = (origin, id);
        let mut chat = self.chat_cache.remove(&key).unwrap_or_default();
        // notes that came while no chat was open show now, once
        if std::mem::take(&mut self.notes_dropped) {
            chat.push_note(copy::NOTES_DROPPED);
        }
        for note in self.pending_notes.drain(..) {
            chat.push_note(&note);
        }
        self.chat = Some(chat);
        self.chat_model = Some(model);
        self.chat_key = Some(key);
        self.overlay_open = false;
        self.status = None;
        self.mode = InputMode::Chat;
        Effect::OpenChat
    }

    /// Closes the chat and keeps its transcript for when it is opened again.
    fn close_chat(&mut self) {
        if let (Some(chat), Some(key)) = (self.chat.take(), self.chat_key.take()) {
            self.chat_cache.insert(key, chat);
        }
        self.chat_model = None;
        self.chat_behind_modal = false;
        self.mode = InputMode::Normal;
    }

    /// Shows `text` in the footer for the usual toast time.
    fn toast_text(&mut self, text: &str) {
        self.status = Some(view::render_safe(text).into_owned());
        self.toast_at = Some(self.now);
    }

    /// Moves the open modal's first visible row, staying within what the last draw reported.
    fn scroll_modal(&mut self, action: Action) {
        let limit = self.modal_limit.get();
        let at = self.modal_scroll.min(limit);
        self.modal_scroll = match action {
            Action::Up => at.saturating_sub(1),
            Action::Down => (at + 1).min(limit),
            Action::PageUp => at.saturating_sub(PAGE),
            Action::PageDown => (at + PAGE).min(limit),
            Action::Home => 0,
            Action::End => limit,
            _ => at,
        };
        self.dirty = true;
    }

    /// Opens `modal` at its top.
    fn open_modal(&mut self, modal: Modal) {
        self.modal_scroll = 0;
        self.modal_limit.set(0);
        self.chat_behind_modal = matches!(self.mode, InputMode::Chat);
        self.mode = InputMode::Modal(modal);
    }

    fn finish_edit(&mut self, commit: bool) {
        let mode = std::mem::replace(&mut self.mode, InputMode::Normal);
        match (mode, commit) {
            (InputMode::EditTargets(input), true) => {
                // Empty text means "this machine", like giving no targets. The library's error
                // already carries its "did you mean" suggestion.
                match Targets::parse(input.text()) {
                    Ok(_) => {
                        self.targets_text = input.text().trim().to_owned();
                        self.targets_error = None;
                        self.refresh_scope();
                    }
                    Err(e) if !input.text().trim().is_empty() => {
                        self.targets_error =
                            Some(view::bad_targets(&view::render_safe(&e.to_string())));
                        self.mode = InputMode::EditTargets(input);
                    }
                    Err(_) => {
                        self.targets_text.clear();
                        self.targets_error = None;
                        self.refresh_scope();
                    }
                }
            }
            (InputMode::EditTargets(_), false) => self.targets_error = None,
            (InputMode::Filter(input), true) => {
                self.filter = Some(input.text().to_owned()).filter(|t| !t.is_empty());
            }
            _ => {}
        }
    }

    /// Checks that a scan can start. The reason it cannot is shown inline.
    pub fn request_start(&mut self) -> Effect {
        if let Some(error) = self.capability_error() {
            self.status = Some(view::render_safe(&error).into_owned());
            return Effect::None;
        }
        if !self.providers.iter().any(|r| r.enabled) {
            self.status = Some(view::NO_PROVIDER.to_owned());
            return Effect::None;
        }
        self.status = None;
        Effect::StartScan
    }

    /// Moves the results selection. The selection is an identity, so it follows its item when
    /// streaming changes the order; with none selected, any move lands on the first item (End on
    /// the last).
    fn move_selection(&mut self, action: Action) {
        let keys = groups::selectable(&groups::groups(self));
        let Some(last) = keys.len().checked_sub(1) else {
            self.selection = None;
            return;
        };
        let at = self
            .selection
            .as_ref()
            .and_then(|s| keys.iter().position(|k| k == s));
        let next = match (at, action) {
            (_, Action::Home) | (None, Action::Up | Action::Down) => 0,
            (_, Action::End) => last,
            (None, _) => PAGE.saturating_sub(1).min(last),
            (Some(i), Action::Up) => i.saturating_sub(1),
            (Some(i), Action::Down) => (i + 1).min(last),
            (Some(i), Action::PageUp) => i.saturating_sub(PAGE),
            (Some(i), _) => (i + PAGE).min(last),
        };
        self.selection = keys.get(next).cloned();
    }

    /// Expands, collapses or toggles the group of the selection. Collapsing from a model moves the
    /// selection to the group header, which stays visible.
    fn fold_selection(&mut self, action: Action) {
        let origin = match &self.selection {
            Some(SelectionKey::Endpoint(o) | SelectionKey::Model(o, _)) => o.clone(),
            None => return,
        };
        let on_model = matches!(self.selection, Some(SelectionKey::Model(..)));
        let Some(view) = self
            .endpoints
            .values_mut()
            .find(|v| groups::origin(&v.endpoint) == origin)
        else {
            return;
        };
        let collapse = match action {
            Action::Expand => false,
            Action::Collapse => true,
            _ => !view.collapsed,
        };
        view.collapsed = collapse;
        if collapse && on_model {
            self.selection = Some(SelectionKey::Endpoint(origin));
        }
    }

    fn move_cursor(&mut self, action: Action) {
        let (cursor, len) = match self.focus {
            Focus::Providers => (&mut self.provider_cursor, self.providers.len()),
            Focus::Mode => (&mut self.mode_cursor, CAPABILITY_ROWS.len()),
            Focus::Results => return self.move_selection(action),
            _ => return,
        };
        let last = len.saturating_sub(1);
        *cursor = match action {
            Action::Up => cursor.saturating_sub(1),
            Action::Down => (*cursor + 1).min(last),
            Action::PageUp => cursor.saturating_sub(PAGE),
            Action::PageDown => (*cursor + PAGE).min(last),
            Action::Home => 0,
            _ => last,
        };
    }

    fn toggle_at_cursor(&mut self) {
        match self.focus {
            Focus::Providers => {
                if let Some(row) = self.providers.get_mut(self.provider_cursor) {
                    row.enabled = !row.enabled;
                }
            }
            Focus::Mode => {
                if let Some(c) = CAPABILITY_ROWS.get(self.mode_cursor) {
                    self.capabilities = if self.capabilities.contains(*c) {
                        self.capabilities.without(*c)
                    } else {
                        self.capabilities.with(*c)
                    };
                    self.preset = Preset::Custom;
                }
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
                self.focus = Focus::Targets;
                self.mode = InputMode::EditTargets(TextInput::new(&self.targets_text));
            }
            Action::Up
            | Action::Down
            | Action::PageUp
            | Action::PageDown
            | Action::Home
            | Action::End => self.move_cursor(action),
            Action::ToggleCheck => self.toggle_at_cursor(),
            // Enter on a model opens its chat; on a group header it folds the group.
            Action::ToggleGroup
                if self.focus == Focus::Results
                    && matches!(self.selection, Some(SelectionKey::Model(..))) =>
            {
                return self.open_chat();
            }
            Action::ToggleGroup | Action::Expand | Action::Collapse
                if self.focus == Focus::Results =>
            {
                self.fold_selection(action);
            }
            Action::SelectAll | Action::SelectNone if self.focus == Focus::Providers => {
                let on = action == Action::SelectAll;
                for row in &mut self.providers {
                    row.enabled = on;
                }
            }
            Action::EnterFilter => {
                self.mode = InputMode::Filter(TextInput::new(self.filter.as_deref().unwrap_or("")));
            }
            Action::ShowHelp => self.open_modal(Modal::Help),
            Action::ShowWarnings => self.open_modal(Modal::Warnings),
            Action::SetPreset(preset) => self.set_preset(preset),
            Action::StartScan if !self.scanning() => return self.request_start(),
            Action::CancelScan if self.scanning() => {
                if let ScanState::Running { cancelling, .. } = &mut self.scan {
                    *cancelling = true;
                }
                return Effect::CancelScan;
            }
            Action::Copy => return Effect::Copy,
            _ => {}
        }
        Effect::None
    }
}

#[cfg(test)]
mod tests {
    use crossterm::event::{KeyCode, KeyModifiers};
    use llm_discovery::Capabilities;

    use super::*;

    fn key(c: char) -> KeyEvent {
        KeyEvent::new(KeyCode::Char(c), KeyModifiers::NONE)
    }

    fn code(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    fn env(app: &App, msg: AppMsg) -> Envelope {
        Envelope {
            generation: app.generation,
            msg,
        }
    }

    fn ndjson() -> Vec<ScanEvent> {
        include_str!("test_data/minimal.ndjson")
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
            app.targets_error
                .as_deref()
                .is_some_and(|s| s.starts_with("invalid targets"))
        );
        assert_eq!(
            app.targets_text, "192.168.1.0/24,gpu1",
            "the old value is kept"
        );
        app.on_key(&code(KeyCode::Esc));
        assert_eq!(app.targets_error, None, "Esc drops the error");
    }

    #[test]
    fn the_library_suggestion_is_kept_in_the_inline_error() {
        let mut app = App::new(120, 40);
        app.on_key(&key('e'));
        type_text(&mut app, "10.0.0.0/33");
        app.on_key(&code(KeyCode::Enter));
        let error = app.targets_error.expect("error");
        assert!(error.contains("10.0.0.0/33"), "{error}");
    }

    #[test]
    fn empty_targets_mean_the_local_networks() {
        let mut app = App::new(120, 40);
        app.targets_text = "10.0.0.5".to_owned();
        app.on_key(&key('e'));
        for _ in 0..8 {
            app.on_key(&code(KeyCode::Backspace));
        }
        app.on_key(&code(KeyCode::Enter));
        assert_eq!(app.mode, InputMode::Normal);
        assert_eq!(app.targets_text, "");
        assert_eq!(app.targets_error, None);
    }

    #[test]
    fn the_scope_preview_comes_from_targets_preview() {
        let mut app = App::new(120, 40);
        app.targets_text = "192.168.1.0/24".to_owned();
        app.allow_public = false;
        app.refresh_scope();
        assert_eq!(app.scope.as_deref(), Some("Press s to scan 254 hosts"));
        app.targets_text = "10.1.2.3".to_owned();
        app.refresh_scope();
        assert_eq!(app.scope.as_deref(), Some("Press s to scan 1 host"));
        // No targets: this machine's networks, ending with loopback.
        app.targets_text.clear();
        app.refresh_scope();
        let scope = app.scope.expect("local scope");
        assert!(scope.starts_with("Press s to scan "), "{scope}");
        assert!(scope.ends_with("loopback 127.0.0.1, ::1"), "{scope}");
    }

    #[test]
    fn providers_have_checkboxes_with_all_and_none() {
        let mut app = App::new(120, 40);
        let total = app.providers.len();
        assert!(total >= 11, "{total}");
        assert_eq!(app.enabled_providers().len(), total);
        app.focus = Focus::Providers;
        app.on_key(&key('n'));
        assert!(app.enabled_providers().is_empty());
        app.on_key(&key('j'));
        app.on_key(&key(' '));
        assert_eq!(app.enabled_providers().len(), 1);
        assert_eq!(app.enabled_providers()[0], app.providers[1].id);
        app.on_key(&key('a'));
        assert_eq!(app.enabled_providers().len(), total);
        // `a` and `n` mean nothing outside the Providers list.
        app.focus = Focus::Results;
        app.on_key(&key('n'));
        assert_eq!(app.enabled_providers().len(), total);
        // The cursor stays inside the list.
        app.focus = Focus::Providers;
        app.on_key(&code(KeyCode::End));
        assert_eq!(app.provider_cursor, total - 1);
        app.on_key(&code(KeyCode::Down));
        assert_eq!(app.provider_cursor, total - 1);
        app.on_key(&code(KeyCode::Home));
        app.on_key(&code(KeyCode::Up));
        assert_eq!(app.provider_cursor, 0);
    }

    #[test]
    fn starting_with_no_provider_is_refused_inline() {
        let mut app = App::new(120, 40);
        app.focus = Focus::Providers;
        app.on_key(&key('n'));
        assert_eq!(app.on_key(&key('s')), Effect::None);
        assert_eq!(app.status.as_deref(), Some("select at least one provider"));
    }

    #[test]
    fn presets_set_the_capabilities_and_custom_follows_the_checkboxes() {
        let mut app = App::new(120, 40);
        for (k, caps, preset) in [
            ('1', Capabilities::QUICK, Preset::Quick),
            ('2', Capabilities::STANDARD, Preset::Standard),
            ('3', Capabilities::ALL, Preset::All),
        ] {
            app.on_key(&key(k));
            assert_eq!((app.capabilities, app.preset), (caps, preset));
        }
        app.focus = Focus::Mode;
        app.on_key(&key(' ')); // Hints is the first row
        assert_eq!(app.preset, Preset::Custom);
        assert!(!app.capabilities.contains(Capability::Hints));
        app.on_key(&key('4')); // Custom keeps what is selected
        assert!(!app.capabilities.contains(Capability::Hints));
        assert!(app.capabilities.contains(Capability::Enrich));
    }

    #[test]
    fn enrich_without_identify_shows_an_error_and_blocks_the_scan() {
        let mut app = App::new(120, 40);
        app.focus = Focus::Mode;
        app.on_key(&key('1'));
        app.on_key(&key('3'));
        for _ in 0..3 {
            app.on_key(&key('j'));
        }
        app.on_key(&key(' ')); // Identify off, Enrich still on
        assert!(!app.capabilities.contains(Capability::Identify));
        assert!(app.capabilities.contains(Capability::Enrich));
        let error = app.capability_error().expect("error");
        assert!(error.to_lowercase().contains("identify"), "{error}");
        assert_eq!(app.on_key(&key('s')), Effect::None);
        assert_eq!(app.status.as_deref(), Some(error.as_str()));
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
        app.scan_started(app.next_generation());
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
        app.scan_started(1);
        for ev in ndjson() {
            if let ScanEvent::Progress(p) = ev {
                app.on_msg(env(&app, AppMsg::Progress(p)));
                assert!(
                    matches!(&app.scan, ScanState::Running { progress, .. } if progress.len() == 1)
                );
            } else {
                app.on_msg(env(&app, AppMsg::Event(Box::new(ev))));
            }
        }
        assert_eq!(app.warnings.len(), 1);
        assert!(matches!(&app.scan, ScanState::Done(s) if s.scan_id == "s1"));
        app.on_msg(env(&app, AppMsg::Closed));
        assert!(
            matches!(app.scan, ScanState::Done(_)),
            "Closed after Finished changes nothing"
        );
    }

    #[test]
    fn closing_without_a_summary_is_a_failure_and_finished_errors_surface() {
        let mut app = App::new(120, 40);
        app.scan_started(1);
        app.on_msg(env(&app, AppMsg::Closed));
        assert!(matches!(app.scan, ScanState::Failed(_)));

        app.scan_started(2);
        let finished: ScanEvent = serde_json::from_value(serde_json::json!({
            "event": "finished", "scan_id": "s", "duration_ms": 1, "hosts": 0, "ports_probed": 0,
            "ports_open": 0, "endpoints": 0, "endpoints_auth_required": 0,
            "endpoints_tls_failed": 0, "models": 0, "warnings": 0, "cancelled": false,
            "deadline_exceeded": false, "permits": {"connect": 1, "http": 1},
            "error": {"code": "no_hosts", "message": "bad\u{1b}[31m"}
        }))
        .expect("finished");
        app.on_msg(env(&app, AppMsg::Event(Box::new(finished))));
        // The server's text is sanitized, and the code gets the command-line advice and guide link.
        assert!(matches!(
            &app.scan,
            ScanState::Failed(m) if m.starts_with("error[no_hosts]: bad[31m")
                && m.contains("pass targets")
                && m.ends_with("troubleshooting.md#no_hosts")
        ));
    }

    /// Review S29 finding 2: a `Closed` that a finished scan's forwarder sends after the user has
    /// started the next scan must not fail the new one.
    #[test]
    fn a_stale_closed_cannot_fail_a_restarted_scan() {
        let mut app = App::new(120, 40);
        app.scan_started(1);
        for ev in ndjson()
            .into_iter()
            .filter(|e| !matches!(e, ScanEvent::Progress(_)))
        {
            app.on_msg(Envelope {
                generation: 1,
                msg: AppMsg::Event(Box::new(ev)),
            });
        }
        assert!(matches!(app.scan, ScanState::Done(_)));
        // The user presses `s` before the first forwarder has sent its `Closed`.
        assert_eq!(app.next_generation(), 2);
        app.scan_started(2);
        app.dirty = false;
        app.on_msg(Envelope {
            generation: 1,
            msg: AppMsg::Closed,
        });
        assert!(
            matches!(app.scan, ScanState::Running { .. }),
            "{:?}",
            app.scan
        );
        assert!(!app.dirty, "a stale message changes nothing");
        // The same goes for stale events: they cannot add warnings to the new scan.
        for ev in ndjson()
            .into_iter()
            .filter(|e| matches!(e, ScanEvent::Warning(_)))
        {
            app.on_msg(Envelope {
                generation: 1,
                msg: AppMsg::Event(Box::new(ev)),
            });
        }
        assert!(app.warnings.is_empty());
        // The new scan's own messages still count.
        app.on_msg(Envelope {
            generation: 2,
            msg: AppMsg::Closed,
        });
        assert!(matches!(app.scan, ScanState::Failed(_)));
    }

    /// PR #18 review M9: the modal keys move a clamped scroll offset and reset on open.
    #[test]
    fn modal_scroll_keys_move_within_the_drawn_limit() {
        let mut app = App::new(120, 40);
        app.on_key(&key('w'));
        app.modal_limit.set(12);
        app.on_key(&code(KeyCode::Down));
        assert_eq!(app.modal_scroll, 1);
        app.on_key(&code(KeyCode::PageDown));
        assert_eq!(app.modal_scroll, 1 + PAGE);
        app.on_key(&code(KeyCode::End));
        assert_eq!(app.modal_scroll, 12);
        app.on_key(&code(KeyCode::Down));
        assert_eq!(app.modal_scroll, 12, "no scrolling past the end");
        app.on_key(&code(KeyCode::PageUp));
        assert_eq!(app.modal_scroll, 12 - PAGE);
        app.on_key(&code(KeyCode::Up));
        assert_eq!(app.modal_scroll, 12 - PAGE - 1);
        app.on_key(&code(KeyCode::Home));
        assert_eq!(app.modal_scroll, 0);
        app.on_key(&code(KeyCode::Up));
        assert_eq!(app.modal_scroll, 0, "no scrolling before the start");
        assert_eq!(app.mode, InputMode::Modal(Modal::Warnings), "still open");
    }

    #[test]
    fn a_shrunken_limit_pulls_the_scroll_back() {
        let mut app = App::new(120, 40);
        app.on_key(&key('w'));
        app.modal_limit.set(30);
        app.on_key(&code(KeyCode::End));
        // The window grew, so there is less to scroll.
        app.modal_limit.set(4);
        app.on_key(&code(KeyCode::Up));
        assert_eq!(app.modal_scroll, 3);
    }

    #[test]
    fn opening_a_modal_starts_at_the_top() {
        let mut app = App::new(120, 40);
        app.on_key(&key('w'));
        app.modal_limit.set(9);
        app.on_key(&code(KeyCode::End));
        app.on_key(&code(KeyCode::Esc));
        app.on_key(&key('?'));
        assert_eq!(app.modal_scroll, 0);
        assert_eq!(app.modal_limit.get(), 0);
    }

    /// PR #18 review M10: the credentials-scope warning follows the targets in both directions.
    #[test]
    fn the_scope_warning_follows_target_edits() {
        let mut app = App::new(120, 40);
        app.banners.token = Some("[TOKEN: global]".to_owned());
        app.refresh_scope();
        assert!(app.scope_warning, "a token and no targets");

        app.on_key(&key('e'));
        type_text(&mut app, "10.0.0.5");
        app.on_key(&code(KeyCode::Enter));
        assert!(!app.scope_warning, "targets were chosen");

        app.on_key(&key('e'));
        for _ in 0.."10.0.0.5".len() {
            app.on_key(&code(KeyCode::Backspace));
        }
        app.on_key(&code(KeyCode::Enter));
        assert_eq!(app.targets_text, "");
        assert!(app.scope_warning, "the targets were cleared again");

        app.banners.token = None;
        app.refresh_scope();
        assert!(!app.scope_warning, "no token, nothing to warn about");
    }

    #[test]
    fn warnings_are_capped() {
        let mut app = App::new(120, 40);
        app.scan_started(1);
        let warning = ndjson()
            .into_iter()
            .find(|e| matches!(e, ScanEvent::Warning(_)))
            .expect("fixture has a warning");
        for _ in 0..MAX_WARNINGS + 5 {
            app.on_msg(env(&app, AppMsg::Event(Box::new(warning.clone()))));
        }
        assert_eq!(app.warnings.len(), MAX_WARNINGS);
        assert_eq!(app.warnings_dropped, 5);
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
