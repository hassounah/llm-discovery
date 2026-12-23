//! The chat backend over `llm-discovery-agent` (TRD §3.5, §3.6, §3.9), behind the `chat` feature.
//!
//! One [`AgentConversation`] holds one agent and one transient session per chat. Each turn is polled by
//! a task of its own (D119), which maps the agent's events with [`agent_events`] and sends them to the
//! loop. Nothing here draws or sanitizes: [`forward`](super::task::forward) is the one place that makes
//! text safe to draw (D59). The key arrives from [`key_choice`](super::key_choice), is wrapped in an
//! `ApiKey` here and registered with `.redact()`; it is never logged, and this module installs no
//! tracing subscriber (D31).

use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use llm_discovery::{DiscoveredModel, TlsStatus};
use llm_discovery_agent::{
    Agent, AgentConfig, AgentError, ApiKey, CancelReason, ClientOptions, Message, ModelCard,
    ModelPool, Record, RunContext, Seq, Session as AgentSession, SlotOptions, StopHandle, ToolSet,
    TurnInput,
};
use tokio::sync::mpsc;
use tokio::task::JoinHandle;

use super::agent_events::{self, Ctx};
use super::task::RawEvent;
use super::tools::ToolsHub;
use super::{ChatBackend, ChatHandle, Conversation, Rebound, TurnRequest};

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
    #[allow(dead_code)] // STUB(0009): used in A3
    tools: Option<Arc<ToolsHub>>,
    #[cfg(test)]
    models: Option<ModelFactory>,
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
            #[cfg(test)]
            models: None,
        }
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

    /// The agent for `model`, with `key` registered so that no text the library writes holds it.
    fn build_agent(
        &self,
        model: &DiscoveredModel,
        key: Option<&str>,
    ) -> Result<ChatAgent, AgentError> {
        let mut builder = Agent::builder(self.pool(model, key)?);
        if let Some(key) = key {
            builder = builder.redact(key);
        }
        if let Some(set) = tool_set(&model.card) {
            builder = builder.tools(set);
        }
        builder.build()
    }
}

/// The tools this pane offers `card`: none in Phase A, because the pane runs no tools. Phase B fills
/// this in (D122).
fn tool_set(_card: &ModelCard) -> Option<ToolSet<()>> {
    None
}

impl ChatBackend for AgentBackend {
    fn open(&self, model: &DiscoveredModel, key: Option<String>) -> Box<dyn Conversation> {
        Box::new(AgentConversation::new(self.clone(), model.clone(), key))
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
}

impl AgentConversation {
    fn new(backend: AgentBackend, model: DiscoveredModel, key: Option<String>) -> Self {
        let ctx = Arc::new(ctx_for(&model, key.is_some()));
        Self {
            backend,
            model,
            key,
            agent: None,
            session: AgentSession::transient(),
            ctx,
            last: None,
        }
    }

    /// Points the conversation at a changed record or key (after a rescan, D115): the agent is rebuilt
    /// on the next turn. The session, with its history, is kept unless the server's trust facts
    /// changed: then the history is not sent to it, and a fresh session starts.
    pub fn rebind(&mut self, model: &DiscoveredModel, key: Option<String>) -> Rebound {
        let restart = trust_changed(&self.model, model);
        self.model = model.clone();
        self.key = key;
        self.ctx = Arc::new(ctx_for(model, self.key.is_some()));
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
        if let Some(agent) = &self.agent {
            return Ok(agent.clone());
        }
        let agent = self
            .backend
            .build_agent(&self.model, self.key.as_deref())
            .map_err(|error| agent_events::describe_error(&error, &self.ctx))?;
        self.agent = Some(agent.clone());
        Ok(agent)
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

/// The wording context of a conversation with `model`.
fn ctx_for(model: &DiscoveredModel, key_sent: bool) -> Ctx {
    Ctx::new(
        model,
        key_sent,
        AgentConfig::default().retry.max_attempts.get(),
    )
}

impl Conversation for AgentConversation {
    fn start(&mut self, turn: TurnRequest) -> Result<ChatHandle, String> {
        let agent = self.agent()?;
        let (tx, rx) = mpsc::channel(CHANNEL_DEPTH);
        let stopper = Arc::new(Mutex::new(Stopper::default()));
        let task = tokio::spawn(drive(Turn {
            agent,
            session: self.session.clone(),
            ctx: Arc::clone(&self.ctx),
            previous: self.last.take(),
            request: turn,
            tx,
            stopper: Arc::clone(&stopper),
        }));
        let abort = task.abort_handle();
        self.last = Some(task);
        Ok(ChatHandle::with_stop(
            rx,
            Box::new(move || request_stop(&stopper)),
            Some(abort),
        ))
    }

    /// A fresh session. It is not `Session::reset`, which answers `SessionBusy` while the old turn is
    /// still finishing: the old session is thrown away, and its turn with it (D117).
    fn clear(&mut self) {
        if let Some(task) = self.last.take() {
            task.abort();
        }
        self.session = AgentSession::transient();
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
    } = turn;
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
