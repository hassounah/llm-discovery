//! The chat backend over `llm-discovery-agent` (TRD §3.5, §3.6, §3.9), behind the `chat` feature.
//!
//! One [`AgentConversation`] holds one agent and one transient session per chat. Each turn is polled by
//! a task of its own (D119), which maps the agent's events with [`agent_events`] and sends them to the
//! loop. Nothing here draws or sanitizes: [`forward`](super::task::forward) is the one place that makes
//! text safe to draw (D59). The key arrives from [`key_choice`](super::key_choice), is wrapped in an
//! `ApiKey` here and registered with `.redact()`; it is never logged, and this module installs no
//! tracing subscriber (D31).

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use llm_discovery::{DiscoveredModel, Identification, ModelFeature, ProviderId, TlsStatus};
use llm_discovery_agent::fs_tools::{MANAGE_TOOLKIT, TOOLKIT, entry_of};
use llm_discovery_agent::{
    Agent, AgentConfig, AgentError, ApiKey, CancelReason, ClientOptions, Grant, GrantScope,
    Message, ModelPool, Notices, Record, RunContext, Seq, Session as AgentSession, SlotOptions,
    StopHandle, ToolkitConfig, ToolkitCost, ToolkitName, TurnInput,
};
use tokio::sync::{mpsc, watch};
use tokio::task::JoinHandle;

use super::agent_events::{self, Ctx};
use super::ask::{
    AncestorGrant, AskAnswer, AskId, DirChange, DirEdit, DirLifetime, DirRow, GrantAction,
    OffReason, ToggleRefusal, ToolsState, ToolsToggle,
};
use super::task::{RawEvent, SafeText};
use super::tools::{AskBook, ToolsHub, TuiApprover, TuiSink, related};
use super::{
    ApplyFuture, ApplyResult, ApplyTicket, BoxFut, ChatBackend, ChatHandle, Conversation,
    DirsFuture, DirsSnapshot, Rebound, RevokeFuture, RevokeReport, RunEnd, StoreError, TurnRequest,
    copy,
};

/// The cap on one streamed reply, smaller than the library's default: a pane has no use for 32 MiB.
const MAX_STREAM_BYTES: usize = 8 * 1024 * 1024;
/// How long a request may wait for its first byte: a big model can take minutes to load (D121).
const FIRST_BYTE_TIMEOUT: Duration = Duration::from_secs(600);
/// How long a stream may stay silent once it has begun (D121).
const STREAM_IDLE_TIMEOUT: Duration = Duration::from_secs(300);
/// Events buffered between a turn's task and the loop.
const CHANNEL_DEPTH: usize = 64;
/// How long a new turn waits for the previous one to finish stopping before it aborts it (§3.9).
const STOP_GRACE: Duration = Duration::from_secs(3);

/// The agent type of this pane. Phase B changes it in this one place.
type ChatAgent = Agent<()>;

/// Which file toolkits a chat preloads (D429, D433).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ToolSet {
    /// `fs` and, where the hub offers it, `fs_manage`.
    Both,
    /// `fs` alone. `fs_manage` stays catalogued, so the model can load it.
    FsOnly,
    /// No file tools: the window cannot hold even `fs` (D292).
    Off,
}

/// Picks the [`ToolSet`] from the costs of a probe build that preloaded everything the hub offers (D433).
///
/// **What `room` is (BP-M4).** `toolkit_costs` (`agent.rs`, `toolkit/budget.rs`) computes one figure, the window's
/// effective schema budget less the base tools, the two meta tools and the skill loader, and puts the same
/// number in every `ToolkitCost`. It is not reduced by the toolkits before it. So the preloaded set fits when the
/// sum of its `tokens` is at most that one `room`: `Both` when `fs + fs_manage <= room`, `FsOnly` when only
/// `fs <= room`, `Off` otherwise. An unknown window (`room` is `None`) never turns a toolkit off, as before.
fn pick_tool_set(costs: &[ToolkitCost]) -> ToolSet {
    let tokens_of = |name: &str| {
        costs
            .iter()
            .find(|cost| cost.name.as_str() == name)
            .map_or(0, |cost| cost.tokens)
    };
    let room = costs
        .iter()
        .find(|cost| cost.name.as_str() == TOOLKIT)
        .and_then(|cost| cost.room);
    pick_by_tokens(tokens_of(TOOLKIT), tokens_of(MANAGE_TOOLKIT), room)
}

/// The rule of [`pick_tool_set`] on its numbers: `manage` is 0 where the hub offers no `fs_manage`.
fn pick_by_tokens(fs: u64, manage: u64, room: Option<u64>) -> ToolSet {
    let Some(room) = room else {
        return ToolSet::Both;
    };
    if fs.saturating_add(manage) <= room {
        ToolSet::Both
    } else if fs <= room {
        ToolSet::FsOnly
    } else {
        ToolSet::Off
    }
}

/// Builds the model for a record. Only tests replace it, to script the server.
#[cfg(test)]
type ModelFactory =
    Arc<dyn Fn(&DiscoveredModel) -> Arc<dyn llm_discovery_agent::ChatModel> + Send + Sync>;

/// Opens conversations over the agent, with the TLS and window choices the command line made.
#[derive(Clone, Default)]
pub struct AgentBackend {
    insecure: bool,
    ca_file: Option<PathBuf>,
    context_length: Option<u64>,
    /// The process's file tools, or `None` with `--no-tools` or when no folder can anchor them.
    tools: Option<Arc<ToolsHub>>,
    /// Whether `--no-tools` is why `tools` is `None`.
    no_tools_flag: bool,
    /// The models whose window was too small for the file tools' schemas, with that window (D292, U-M9).
    window_off: Arc<Mutex<HashMap<String, u64>>>,
    /// The models whose window held the `fs` toolkit but not `fs_manage` too, so only `fs` is preloaded (D433).
    fs_only: Arc<Mutex<HashSet<String>>>,
    /// What `/tools` chose per model, for this process only and never written anywhere (D368). A model is
    /// absent while it follows its card; an entry always differs from what the card reports.
    choices: Arc<Mutex<HashMap<String, Choice>>>,
    #[cfg(test)]
    models: Option<ModelFactory>,
}

/// What a server's trust rests on: an opt-in made for one server is not carried to another (D368).
#[derive(Debug, Clone, PartialEq)]
struct TrustFacts {
    tls_verified: bool,
    provider: Option<ProviderId>,
    identification: Identification,
}

impl TrustFacts {
    fn of(model: &DiscoveredModel) -> Self {
        Self {
            tls_verified: model.endpoint.tls == TlsStatus::Verified,
            provider: model.endpoint.provider.clone(),
            identification: model.endpoint.identification.clone(),
        }
    }

    /// Whether `now` is not the server these facts were taken from: the certificate was verified and is not
    /// now, or another provider or identification answers.
    fn differ_from(&self, now: &Self) -> bool {
        (self.tls_verified && !now.tls_verified)
            || self.provider != now.provider
            || self.identification != now.identification
    }
}

/// What `/tools` chose for a model, with the facts it was chosen under.
#[derive(Debug, Clone)]
struct Choice {
    on: bool,
    facts: TrustFacts,
}

impl std::fmt::Debug for AgentBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AgentBackend")
            .field("insecure", &self.insecure)
            .field("ca_file", &self.ca_file)
            .field("context_length", &self.context_length)
            .finish_non_exhaustive()
    }
}

impl AgentBackend {
    /// A backend. `insecure` is `--insecure`: it accepts an invalid certificate only for a record whose
    /// scan did not verify one. `ca_file` is `--ca-file`. `context_length` is `--context-length`: the
    /// model's window in tokens, for a server that does not report it (D129). `tools` is the process's one
    /// file-tools hub (PB-L5).
    #[must_use]
    pub fn new(
        insecure: bool,
        ca_file: Option<PathBuf>,
        context_length: Option<u64>,
        tools: Option<Arc<ToolsHub>>,
    ) -> Self {
        Self {
            insecure,
            ca_file,
            context_length,
            tools,
            no_tools_flag: false,
            window_off: Arc::default(),
            fs_only: Arc::default(),
            choices: Arc::default(),
            #[cfg(test)]
            models: None,
        }
    }

    /// Says that `--no-tools` is why there is no hub, so the status line can say so.
    #[must_use]
    pub fn with_no_tools_flag(mut self, flag: bool) -> Self {
        self.no_tools_flag = flag;
        self
    }

    /// A backend whose models come from `models` instead of the network.
    #[cfg(test)]
    pub fn with_models(
        models: impl Fn(&DiscoveredModel) -> Arc<dyn llm_discovery_agent::ChatModel>
        + Send
        + Sync
        + 'static,
    ) -> Self {
        Self {
            models: Some(Arc::new(models)),
            ..Self::default()
        }
    }

    /// The same backend with a file-tools hub, for tests that start from `with_models`.
    #[cfg(test)]
    #[must_use]
    pub fn with_tools(mut self, tools: Arc<ToolsHub>) -> Self {
        self.tools = Some(tools);
        self
    }

    /// The window of `model` for the status line, and the key `window_off` keeps it under.
    fn window_key(model: &DiscoveredModel) -> String {
        format!("{}\u{0}{}", model.endpoint.base_url, model.card.id)
    }

    /// Whether the card of `model` reports tool support.
    fn reported(model: &DiscoveredModel) -> bool {
        model.card.features.contains(&ModelFeature::Tools)
    }

    /// Whether a chat with `model` is to get file tools: the user's choice, else the card (D368).
    fn wanted(&self, model: &DiscoveredModel) -> bool {
        self.choice(model).unwrap_or_else(|| Self::reported(model))
    }

    /// What the user chose for `model` and is still in force. An opt-out always holds. An opt-in made for a
    /// server that is no longer the same (D368), and an entry that now equals the card, are dropped here.
    fn choice(&self, model: &DiscoveredModel) -> Option<bool> {
        let mut choices = self.choices.lock().unwrap_or_else(PoisonError::into_inner);
        Self::honoured(&mut choices, model)
    }

    fn honoured(choices: &mut HashMap<String, Choice>, model: &DiscoveredModel) -> Option<bool> {
        let key = Self::window_key(model);
        let choice = choices.get(&key)?;
        let stale = choice.on && choice.facts.differ_from(&TrustFacts::of(model));
        // an opt-in the card now reports says nothing more; an opt-out is kept whatever the card says
        if stale || (choice.on && Self::reported(model)) {
            choices.remove(&key);
            return None;
        }
        Some(choice.on)
    }

    /// The hub when this chat gets file tools: the user's choice for the model, else the card (D368).
    fn tools_hub_for(&self, model: &DiscoveredModel) -> Option<&Arc<ToolsHub>> {
        self.wanted(model).then_some(self.tools.as_ref()).flatten()
    }

    /// The client options for `model`: the timers, the stream cap, `--ca-file`, and `--insecure` only
    /// where the scan did not verify the certificate. `send_key_over_unverified_tls` is never set, so a
    /// key cannot go over an unchecked connection.
    fn client_options(&self, model: &DiscoveredModel) -> Result<ClientOptions, AgentError> {
        let mut builder = ClientOptions::builder()
            .max_stream_bytes(MAX_STREAM_BYTES)
            .first_byte_timeout(Some(FIRST_BYTE_TIMEOUT))
            .stream_idle_timeout(Some(STREAM_IDLE_TIMEOUT))
            .request_timeout(None);
        if let Some(path) = &self.ca_file {
            builder = builder.ca_file(path.clone());
        }
        if self.insecure && model.endpoint.tls != TlsStatus::Verified {
            builder = builder.accept_invalid_certs(true);
        }
        Ok(builder.build()?)
    }

    fn slot_options(&self) -> SlotOptions {
        match self.context_length {
            Some(window) => SlotOptions::new().with_window(window),
            None => SlotOptions::new(),
        }
    }

    /// The pool of the one model of `model`.
    fn pool(&self, model: &DiscoveredModel, key: Option<&str>) -> Result<ModelPool, AgentError> {
        #[cfg(test)]
        if let Some(models) = &self.models {
            return ModelPool::builder()
                .model_with(models(model), Some(model.card.clone()), self.slot_options())
                .build();
        }
        let key = key.map(ApiKey::new).transpose().map_err(|error| {
            // The error names the problem, never the key.
            AgentError::from(llm_discovery_agent::ClientError::from(error))
        })?;
        ModelPool::builder()
            .client_options(self.client_options(model)?)
            .record_with(model, key, self.slot_options())?
            .build()
    }

    /// The agent for `model`, with `key` registered so that no text the library writes holds it. With file
    /// tools, `book` is where its approvals wait.
    ///
    /// The first build preloads every toolkit the hub offers and is the probe (D433): its costs choose a
    /// [`ToolSet`]. `Both` keeps it. `FsOnly` builds once more with `fs` alone preloaded, and `Off` builds once
    /// more without tools and keeps the window for the status line (D292). So a model change costs at most two
    /// builds. The revoke path (`record == false`) picks by the same rule and records nothing (L4), so a revoke
    /// never changes the model's tools mid-session.
    fn build_agent(
        &self,
        model: &DiscoveredModel,
        key: Option<&str>,
        book: &Arc<AskBook>,
        record: bool,
    ) -> Result<(ChatAgent, bool), AgentError> {
        let Some(hub) = self.tools_hub_for(model) else {
            return Ok((self.assemble(model, key, None)?, false));
        };
        let probe = self.assemble(model, key, Some((hub, book, ToolSet::Both)))?;
        let set = pick_tool_set(&probe.toolkit_costs());
        let (agent, on) = match set {
            ToolSet::Both => (probe, true),
            ToolSet::FsOnly => (
                self.assemble(model, key, Some((hub, book, ToolSet::FsOnly)))?,
                true,
            ),
            ToolSet::Off => (self.assemble(model, key, None)?, false),
        };
        if record {
            self.record_tool_set(model, set);
        }
        Ok((agent, on))
    }

    /// Keeps what the status line and `/tools` read about `model`'s build: the window it was too small with, or
    /// that only `fs` was preloaded.
    fn record_tool_set(&self, model: &DiscoveredModel, set: ToolSet) {
        let key = Self::window_key(model);
        let mut off = self
            .window_off
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let mut fs_only = self.fs_only.lock().unwrap_or_else(PoisonError::into_inner);
        if set == ToolSet::Off {
            let window = self
                .context_length
                .or(model.card.served_context_length)
                .or(model.card.trained_context_length)
                .unwrap_or(0);
            off.insert(key.clone(), window);
        } else {
            off.remove(&key);
        }
        if set == ToolSet::FsOnly {
            fs_only.insert(key);
        } else {
            fs_only.remove(&key);
        }
    }

    /// One agent: with the file tools when `tools` is given, preloading what its [`ToolSet`] says.
    fn assemble(
        &self,
        model: &DiscoveredModel,
        key: Option<&str>,
        tools: Option<(&Arc<ToolsHub>, &Arc<AskBook>, ToolSet)>,
    ) -> Result<ChatAgent, AgentError> {
        let mut builder = Agent::builder(self.pool(model, key)?);
        if let Some(key) = key {
            builder = builder.redact(key);
        }
        if let Some((hub, book, set)) = tools {
            let mut config = AgentConfig::default();
            // `fs_manage` is only registered when the hub's access opted in, and a preload of a toolkit that is
            // not there is a build error, so it is named only then. With `FsOnly` it stays catalogued.
            let manage = set == ToolSet::Both && hub.access().delete_and_move();
            let preload: Vec<ToolkitName> = [Some(TOOLKIT), manage.then_some(MANAGE_TOOLKIT)]
                .into_iter()
                .flatten()
                .filter_map(|name| ToolkitName::new(name).ok())
                .collect();
            config.toolkits = ToolkitConfig::default().with_preload(preload);
            config.notices = Notices::default()
                .with_denied_repeat(copy::MODEL_REPEAT)
                .with_denied_approval_limit(copy::MODEL_LIMIT);
            builder = builder
                .config(config)
                .fs_tools(hub.access().clone())
                .approver(TuiApprover::new(Arc::clone(book)))
                .grant_sink(TuiSink::new(Arc::clone(hub)))
                .approval_timeout(None);
        }
        builder.build()
    }
}

/// The rows of a load. A lost task is `load_failed`, so the loop keeps the last good rows and says so, and does
/// not show an empty list (G3, backend L3).
fn snapshot_of(joined: Result<DirsSnapshot, tokio::task::JoinError>) -> DirsSnapshot {
    joined.unwrap_or_else(|_| DirsSnapshot {
        load_failed: true,
        ..DirsSnapshot::default()
    })
}

/// The hub's notes. A lost task must not hide a note the user needs, so it becomes one fixed line (G3,
/// backend L4).
fn notes_of(joined: Result<Vec<String>, tokio::task::JoinError>) -> Vec<String> {
    joined.unwrap_or_else(|_| vec![copy::NOTE_NOTES_LOST.to_owned()])
}

impl ChatBackend for AgentBackend {
    fn open(&self, model: &DiscoveredModel, key: Option<String>) -> Box<dyn Conversation> {
        Box::new(AgentConversation::new(self.clone(), model.clone(), key))
    }

    fn dirs(&self) -> Option<DirsFuture> {
        let hub = Arc::clone(self.tools.as_ref()?);
        Some(Box::pin(async move {
            snapshot_of(tokio::task::spawn_blocking(move || hub.dirs_snapshot()).await)
        }))
    }

    fn begin_apply(&self, edits: &[DirEdit]) -> Option<ApplyTicket> {
        let hub = self.tools.as_ref()?;
        let guard = hub.begin_apply()?;
        let fence_hub = Arc::clone(hub);
        let edits = edits.to_vec();
        // lazy: the fence is spawned when the job polls it
        let fence = Box::pin(async move {
            // false: the fence task failed, so no tombstone or epoch is there and the job says so (ID37)
            fence_hub.fence(edits).await.is_ok()
        });
        Some(ApplyTicket::new(Box::new(guard), fence))
    }

    fn apply_dirs(&self, _ticket: &ApplyTicket, edits: &[DirEdit]) -> ApplyFuture {
        let Some(hub) = self.tools.as_ref().map(Arc::clone) else {
            return Box::pin(std::future::ready(ApplyResult::failed(
                StoreError::Unavailable,
            )));
        };
        let edits = edits.to_vec();
        Box::pin(async move {
            // set now, cleared by the live part: a step lost anywhere in between leaves it set, and `start` then
            // gives no conversation a turn with file tools (G3b)
            hub.mark_live_unconfirmed(&edits);
            let first = {
                let hub = Arc::clone(&hub);
                let edits = edits.clone();
                tokio::task::spawn_blocking(move || hub.apply_blocking(&edits)).await
            };
            match first {
                Ok(result) => result,
                // a panicked or lost closure may have changed the live hub before it died (G3, security M1): the
                // live part again, once; if that cannot be confirmed, the flag stays and the result is unknown
                Err(_) => {
                    let retry = tokio::task::spawn_blocking(move || hub.retry_apply(&edits)).await;
                    retry.unwrap_or_else(|_| ApplyResult::unknown())
                }
            }
        })
    }

    fn take_notes(&self) -> BoxFut<Vec<String>> {
        let Some(hub) = self.tools.as_ref().map(Arc::clone) else {
            return Box::pin(std::future::ready(Vec::new()));
        };
        Box::pin(
            async move { notes_of(tokio::task::spawn_blocking(move || hub.take_notes()).await) },
        )
    }

    fn tools_state(&self, model: &DiscoveredModel) -> ToolsState {
        let Some(hub) = &self.tools else {
            return ToolsState::Off(if self.no_tools_flag {
                OffReason::Flag
            } else {
                OffReason::CwdUnreadable
            });
        };
        if !self.wanted(model) {
            return ToolsState::Off(if self.choice(model) == Some(false) {
                OffReason::ByUser
            } else {
                OffReason::NotReported
            });
        }
        if let Some(window) = self.window_of(model) {
            return ToolsState::Off(OffReason::Window {
                tokens: usize::try_from(window).unwrap_or(usize::MAX),
            });
        }
        let folders = hub.live_folders();
        let manage = !self.fs_only_of(model);
        if Self::reported(model) {
            ToolsState::On { folders, manage }
        } else {
            ToolsState::OnByUser { folders, manage }
        }
    }

    fn toggle_tools(&self, model: &DiscoveredModel) -> ToolsToggle {
        if self.tools.is_none() {
            return ToolsToggle::Refused(ToggleRefusal::NoTools(if self.no_tools_flag {
                OffReason::Flag
            } else {
                OffReason::CwdUnreadable
            }));
        }
        // a window that cannot hold the schemas leaves the tools off whatever is chosen, so the toggle
        // would change nothing the user could see: it is refused both ways, and the choice is left alone (D371)
        if let Some(window) = self.window_of(model) {
            return ToolsToggle::Refused(ToggleRefusal::Window {
                tokens: usize::try_from(window).unwrap_or(usize::MAX),
            });
        }
        let key = Self::window_key(model);
        let reported = Self::reported(model);
        let mut choices = self.choices.lock().unwrap_or_else(PoisonError::into_inner);
        let turn_on = !Self::honoured(&mut choices, model).unwrap_or(reported);
        if turn_on == reported {
            choices.remove(&key);
        } else {
            choices.insert(
                key,
                Choice {
                    on: turn_on,
                    facts: TrustFacts::of(model),
                },
            );
        }
        if turn_on && reported {
            ToolsToggle::TurnedOnAgain
        } else if turn_on {
            ToolsToggle::TurnedOn
        } else {
            ToolsToggle::TurnedOff
        }
    }
}

impl AgentBackend {
    /// Whether the last build for `model` preloaded `fs` alone because its window could not hold `fs_manage` too.
    fn fs_only_of(&self, model: &DiscoveredModel) -> bool {
        self.fs_only
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .contains(&Self::window_key(model))
    }

    /// The window `model` was found too small with, if it was.
    fn window_of(&self, model: &DiscoveredModel) -> Option<u64> {
        self.window_off
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&Self::window_key(model))
            .copied()
    }
}

/// One chat: the agent (built on the first turn), its transient session, and the previous turn's task.
pub struct AgentConversation {
    backend: AgentBackend,
    model: DiscoveredModel,
    key: Option<String>,
    agent: Option<ChatAgent>,
    /// Every record of the conversation, in memory until Alt-X or quit. It is not capped: the agent
    /// trims each request to the window, so only memory grows, by the text of the chat itself, and
    /// the session API has no way to drop old records (a retry reads them all to find one message).
    session: AgentSession,
    ctx: Arc<Ctx>,
    /// The latest turn's task. A new turn waits for it, because a session runs one turn at a time.
    last: Option<JoinHandle<()>>,
    /// Where this conversation's approvals wait (D323).
    book: Arc<AskBook>,
    /// The end of the latest run, and the means to abort it (PS-H2). It lives here, next to `last`, so a stop
    /// that drops the turn's handle cannot drop it.
    run_end: Option<RunEnd>,
    /// Whether the agent was built with the file tools.
    tools_on: bool,
    /// What the backend wanted for the model when the agent was built: a `/tools` toggle since then makes
    /// the next turn build it again, keeping the session (D369).
    built_wanted: bool,
}

impl AgentConversation {
    fn new(backend: AgentBackend, model: DiscoveredModel, key: Option<String>) -> Self {
        let ctx = Arc::new(ctx_for(&backend, &model, key.is_some()));
        Self {
            backend,
            model,
            key,
            agent: None,
            session: AgentSession::transient(),
            ctx,
            last: None,
            book: AskBook::new(),
            run_end: None,
            tools_on: false,
            built_wanted: false,
        }
    }

    /// Points the conversation at a changed record or key (after a rescan, D115): the agent is rebuilt
    /// on the next turn. The session, with its history, is kept unless the server's trust facts
    /// changed: then the history is not sent to it, and a fresh session starts.
    pub fn rebind(&mut self, model: &DiscoveredModel, key: Option<String>) -> Rebound {
        let restart = trust_changed(&self.model, model);
        self.model = model.clone();
        self.key = key;
        // an opt-in made for another server is dropped when the choice is next read (D368), so a
        // restart needs nothing more here
        self.ctx = Arc::new(ctx_for(&self.backend, model, self.key.is_some()));
        self.agent = None;
        if restart {
            self.clear();
            Rebound::Restarted
        } else {
            Rebound::Kept
        }
    }

    /// The agent, built on first use. A build error is the turn's start error, worded for the pane.
    fn agent(&mut self) -> Result<ChatAgent, String> {
        let wanted = self.backend.wanted(&self.model);
        if let Some(agent) = &self.agent
            && self.built_wanted == wanted
        {
            return Ok(agent.clone());
        }
        // A build, whether the first or after a `/tools` change (D369): the wording context is made with it, so
        // it never describes a toolkit the agent does not have. The session and its grants are kept.
        self.agent = None;
        self.ctx = Arc::new(ctx_for(&self.backend, &self.model, self.key.is_some()));
        let (agent, tools_on) = self
            .backend
            .build_agent(&self.model, self.key.as_deref(), &self.book, true)
            .map_err(|error| agent_events::describe_error(&error, &self.ctx))?;
        // the build may have found the window too small for the tools: the wording follows what was built
        self.ctx = Arc::new(ctx_for(&self.backend, &self.model, self.key.is_some()));
        self.agent = Some(agent.clone());
        self.tools_on = tools_on;
        self.built_wanted = wanted;
        Ok(agent)
    }

    /// The grants that name a folder, with where each lives: this conversation's Session grants and the
    /// agent's standing (Always) grants (TRD §3.8).
    fn folder_grants(&self) -> Vec<(Grant, PathBuf, bool)> {
        folder_grants(&self.session, self.agent.as_ref())
    }
}

/// The folder grants of a session and an agent: `(grant, folder, can write)`.
fn folder_grants(session: &AgentSession, agent: Option<&ChatAgent>) -> Vec<(Grant, PathBuf, bool)> {
    let standing = agent.map(ChatAgent::standing_grants).unwrap_or_default();
    session
        .grants()
        .into_iter()
        .chain(standing)
        .filter_map(|grant| {
            let (folder, access) = entry_of(&grant)?;
            let write = access == llm_discovery_agent::fs_sandbox::Access::ReadWrite;
            Some((grant, folder, write))
        })
        .collect()
}

/// One grant a `/dirs` apply revokes, and the edited folder it is related to.
struct Related {
    grant: Grant,
    folder: PathBuf,
    write: bool,
    edited: PathBuf,
}

/// The grants an apply of `edits` revokes (D347): a grant on an edited folder, below it, or above it. A removal
/// takes every action; a downgrade takes Write only; an upgrade takes nothing.
fn related_grants(grants: Vec<(Grant, PathBuf, bool)>, edits: &[DirEdit]) -> Vec<Related> {
    let mut out: Vec<Related> = Vec::new();
    for (grant, folder, write) in grants {
        for edit in edits {
            let takes = match edit.change {
                DirChange::Remove => true,
                DirChange::SetMode(GrantAction::Read) => write,
                DirChange::SetMode(GrantAction::Write) => false,
            };
            if takes && related(&folder, &edit.path) {
                out.push(Related {
                    grant,
                    folder,
                    write,
                    edited: edit.path.clone(),
                });
                break;
            }
        }
    }
    out
}

impl Related {
    /// Whether the grant is on a folder above the edited one (the note names those).
    fn is_ancestor(&self) -> bool {
        self.folder != self.edited && self.edited.starts_with(&self.folder)
    }

    fn lifetime(&self) -> DirLifetime {
        if self.grant.scope() == GrantScope::Always {
            DirLifetime::Saved
        } else {
            DirLifetime::Session
        }
    }

    fn ancestor(&self) -> AncestorGrant {
        AncestorGrant {
            folder: SafeText::path(&self.folder.to_string_lossy()),
            covers: SafeText::path(&self.edited.to_string_lossy()),
            lifetime: self.lifetime(),
            action: if self.write {
                GrantAction::Write
            } else {
                GrantAction::Read
            },
        }
    }
}

/// Whether the record changed in a way the earlier conversation should not follow: the certificate
/// was verified and is not now (a MITM signal), or another provider or identification answers at the
/// origin (a different host on a reused address). A new key, card or version is the same server.
fn trust_changed(before: &DiscoveredModel, after: &DiscoveredModel) -> bool {
    let (before, after) = (&before.endpoint, &after.endpoint);
    (before.tls == TlsStatus::Verified && after.tls != TlsStatus::Verified)
        || before.provider != after.provider
        || before.identification != after.identification
}

/// The wording context of a conversation with `model`: with the file tools' access when the chat has them.
fn ctx_for(backend: &AgentBackend, model: &DiscoveredModel, key_sent: bool) -> Ctx {
    Ctx::new(
        model,
        key_sent,
        AgentConfig::default().retry.max_attempts.get(),
    )
    .with_access(backend.tools_hub_for(model).map(|hub| hub.access().clone()))
    .with_by_user(
        backend.tools.is_some()
            && !AgentBackend::reported(model)
            && backend.choice(model) == Some(true)
            && backend.window_of(model).is_none(),
    )
}

impl Conversation for AgentConversation {
    fn start(&mut self, turn: TurnRequest) -> Result<ChatHandle, String> {
        // Δ1 (D352): no turn starts while a `/dirs` apply runs, and the book is left as it is
        if let Some(hub) = &self.backend.tools
            && hub.applying()
        {
            return Err(copy::APPLYING_NOTE.to_owned());
        }
        // a lost apply that was not confirmed: a folder the user removed may still be live (G3b)
        if let Some(hub) = &self.backend.tools
            && hub.live_unconfirmed()
        {
            return Err(copy::APPLY_UNCONFIRMED_NOTE.to_owned());
        }
        let agent = self.agent()?;
        let generation = self.book.reopen();
        let first_note = match (&self.backend.tools, self.tools_on) {
            (Some(hub), true) => hub.first_run_note(),
            _ => None,
        };
        let (tx, rx) = mpsc::channel(CHANNEL_DEPTH);
        let (end_tx, end_rx) = watch::channel(false);
        let stopper = Arc::new(Mutex::new(Stopper::default()));
        let task = tokio::spawn(drive(Turn {
            agent,
            session: self.session.clone(),
            ctx: Arc::clone(&self.ctx),
            previous: self.last.take(),
            request: turn,
            tx,
            stopper: Arc::clone(&stopper),
            ended: RunEndGuard {
                tx: end_tx,
                book: Arc::clone(&self.book),
                generation,
            },
            first_note,
        }));
        let abort = task.abort_handle();
        self.last = Some(task);
        self.run_end = Some(RunEnd {
            rx: end_rx,
            abort: Some(abort.clone()),
        });
        Ok(ChatHandle::with_stop(
            rx,
            Box::new(move || request_stop(&stopper)),
            Some(abort),
        ))
    }

    /// A fresh session. It is not `Session::reset`, which answers `SessionBusy` while the old turn is
    /// still finishing: the old session is thrown away, and its turn with it (D117). The book is closed, so
    /// an approval still waiting is denied.
    fn clear(&mut self) {
        if let Some(task) = self.last.take() {
            task.abort();
        }
        self.book.close();
        self.session = AgentSession::transient();
    }

    fn answer(&mut self, id: &AskId, answer: AskAnswer) {
        self.book.answer(&id.0, answer);
    }

    fn close_book(&mut self) {
        self.book.close();
    }

    fn dir_rows(&self) -> Vec<DirRow> {
        self.folder_grants()
            .into_iter()
            .map(|(grant, folder, write)| DirRow {
                raw: folder.clone(),
                path: SafeText::path(&folder.to_string_lossy()),
                mode: if write {
                    GrantAction::Write
                } else {
                    GrantAction::Read
                },
                lifetime: if grant.scope() == GrantScope::Always {
                    DirLifetime::Saved
                } else {
                    DirLifetime::Session
                },
                status: Vec::new(),
            })
            .collect()
    }

    fn related_grants(&self, edits: &[DirEdit]) -> Vec<AncestorGrant> {
        related_grants(self.folder_grants(), edits)
            .iter()
            .filter(|r| r.is_ancestor())
            .map(Related::ancestor)
            .collect()
    }

    /// Lazy: the related set is computed when the future is polled, so a round built after the run ended sees
    /// the grants the run recorded (D351).
    fn revoke_dir(&self, edits: &[DirEdit]) -> RevokeFuture {
        let session = self.session.clone();
        let agent = self.agent.clone();
        let rebuild = (self.backend.clone(), self.model.clone(), self.key.clone());
        let book = Arc::clone(&self.book);
        let edits = edits.to_vec();
        Box::pin(async move {
            let mut report = RevokeReport::default();
            // After a rebind that kept the session the agent is gone, but the session's grants are not, and only an
            // agent can revoke them. Nothing to revoke needs no agent; otherwise one is built for the purpose, and
            // if it cannot be built the grants stay and the report says so (ID16, D351).
            let agent = match agent {
                Some(agent) => agent,
                None => {
                    if related_grants(folder_grants(&session, None), &edits).is_empty() {
                        return report;
                    }
                    let (backend, model, key) = rebuild;
                    match backend.build_agent(&model, key.as_deref(), &book, false) {
                        Ok((agent, _)) => agent,
                        Err(_) => {
                            report.errors += 1;
                            return report;
                        }
                    }
                }
            };
            for related in related_grants(folder_grants(&session, Some(&agent)), &edits) {
                let id = related.grant.id();
                let result = if related.grant.scope() == GrantScope::Always {
                    agent.revoke_standing(id).await
                } else {
                    agent.revoke_session_grant(&session, id).await
                };
                match result {
                    Ok(true) => {
                        report.revoked += 1;
                        if related.is_ancestor() {
                            report.ancestors.push(related.ancestor());
                        }
                    }
                    Ok(false) => {}
                    Err(_) => report.errors += 1,
                }
            }
            report
        })
    }

    fn run_end(&self) -> Option<RunEnd> {
        self.run_end.clone()
    }

    fn matches(&self, model: &DiscoveredModel, key: Option<&str>) -> bool {
        self.model == *model && self.key.as_deref() == key
    }

    fn rebind(&mut self, model: &DiscoveredModel, key: Option<String>) -> Rebound {
        AgentConversation::rebind(self, model, key)
    }
}

/// How a cooperative stop reaches a turn whose run does not exist yet: the request is remembered, and
/// the task cancels the run as soon as it has one.
#[derive(Default)]
struct Stopper {
    requested: bool,
    handle: Option<StopHandle>,
}

fn request_stop(stopper: &Mutex<Stopper>) {
    let mut stopper = stopper.lock().unwrap_or_else(PoisonError::into_inner);
    stopper.requested = true;
    if let Some(handle) = &stopper.handle {
        handle.cancel(CancelReason::User);
    }
}

fn attach_stop(stopper: &Mutex<Stopper>, handle: StopHandle) {
    let mut stopper = stopper.lock().unwrap_or_else(PoisonError::into_inner);
    if stopper.requested {
        handle.cancel(CancelReason::User);
    }
    stopper.handle = Some(handle);
}

/// What a turn's task needs.
struct Turn {
    agent: ChatAgent,
    session: AgentSession,
    ctx: Arc<Ctx>,
    previous: Option<JoinHandle<()>>,
    request: TurnRequest,
    tx: mpsc::Sender<RawEvent>,
    stopper: Arc<Mutex<Stopper>>,
    /// Fires on every way out of the turn's task (PS-H2).
    ended: RunEndGuard,
    /// The first-run note, sent before anything else.
    first_note: Option<String>,
}

/// Tells the conversation that the run is over, on every exit of its task: it returns, it is aborted, or it
/// panics. The ask book is cleared with it, so no approval outlives its run.
struct RunEndGuard {
    tx: watch::Sender<bool>,
    book: Arc<AskBook>,
    /// The run this guard ends: a late drop must not clear a newer run's asks (ID26).
    generation: u64,
}

impl Drop for RunEndGuard {
    fn drop(&mut self) {
        self.book.clear(self.generation);
        self.tx.send_replace(true);
    }
}

/// The `seq` of the last human message the session stored, when that message is `text`.
///
/// A turn that stopped before storing its message leaves an earlier one last; retrying that would
/// answer the wrong question, so `None` makes the retry send `text` as a new message.
fn last_human(records: &[Record], text: &str) -> Option<Seq> {
    let expected = Message::human(text);
    records
        .iter()
        .rev()
        .find_map(|record| match record {
            Record::Message {
                seq,
                message: message @ Message::Human(_),
                ..
            } => Some((*seq, message)),
            _ => None,
        })
        .filter(|(_, message)| **message == expected)
        .map(|(seq, _)| seq)
}

/// Runs one turn: waits for the previous one, starts the run, and sends its events until the run ends.
/// It keeps polling to the end even when the receiver is gone, so the session always records how the
/// turn ended (D119).
async fn drive(turn: Turn) {
    let Turn {
        agent,
        session,
        ctx,
        previous,
        request,
        tx,
        stopper,
        ended: _ended,
        first_note,
    } = turn;
    if let Some(note) = first_note {
        let _ = tx.send(RawEvent::ToolkitNote(note)).await;
    }
    if let Some(mut previous) = previous
        && tokio::time::timeout(STOP_GRACE, &mut previous)
            .await
            .is_err()
    {
        // Dropping the aborted task's run frees the session; the new run closes its open turn.
        previous.abort();
        let _ = previous.await;
    }
    let input = match request {
        TurnRequest::Send(text) => TurnInput::text(text),
        TurnRequest::Retry { text } => match last_human(&session.state().await.records, &text) {
            Some(of) => TurnInput::retry(of),
            // The failed try never stored its message: send it as a new one.
            None => TurnInput::text(text),
        },
    };
    let mut run = agent.run_in(&session, input, RunContext::default());
    attach_stop(&stopper, run.stop_handle());
    let mut receiving = true;
    while let Some(event) = run.next().await {
        // the hint is a line of its own, ahead of the error it explains
        if let Some(hint) = agent_events::failure_hint(&event, &ctx)
            && receiving
            && tx.send(RawEvent::Note(hint.to_owned())).await.is_err()
        {
            receiving = false;
        }
        if let Some(raw) = agent_events::raw_event(event, &ctx)
            && receiving
            && tx.send(raw).await.is_err()
        {
            receiving = false;
        }
    }
}

#[cfg(test)]
#[path = "agent_backend_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "agent_backend_rows.rs"]
mod rows;
