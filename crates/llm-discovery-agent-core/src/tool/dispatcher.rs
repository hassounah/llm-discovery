//! The real dispatcher (step 2.3, D111): turn setup, the offered set, and one step's calls in the §4.9 order.
//! The interface and the stub are in `crate::dispatch`.
//!
//! Order of one call: repeat-denied, then `check` (raised to at least `Ask` for a marked tool, D78), then the
//! approval limit and the approver (D79), then the `BeforeTool` checkpoint, then execution under the clamped
//! timeout and the cancel grace, then the cap, the output fence, `after_tool` and `ToolFinished`. Every call
//! into app code is wrapped, and a panic fails closed (D90).
//!
//! Redaction (D55): with `redact_content`, the approver and the events see scrubbed arguments, but the tool runs
//! with the arguments the model sent. Error text is scrubbed always. Error text the constructors cut at the cap
//! also loses a trailing start of a registered secret.

use std::collections::{BTreeMap, HashSet};
use std::future::Future;
use std::panic::AssertUnwindSafe;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use futures_util::stream::{FuturesUnordered, StreamExt};
use llm_discovery::CancelToken;
use llm_discovery_client::{ToolCall, ToolOutput, ToolSpec};
use tokio::time::Instant;

use super::cap::{apply_cap, effective_cap, effective_timeout, fence_output};
use super::fn_tool::TOOL_FAILED;
use super::{
    CallAdmission, SourceTrust, Tool, ToolContext, ToolError, ToolExchange, ToolResult, ToolSet,
    ToolSource, ToolTraits,
};
use crate::agent::TurnContext;
use crate::config::{AgentConfig, Notices, OutputCap, ToolExecution};
use crate::dispatch::{
    ActiveSkills, Dispatched, Dispatcher, EventSink, Offered, Prepared, PreparedToolkit, ToolEntry,
    ToolOrigin, TurnState, stricter_limit,
};
use crate::event::{AgentEvent, Warning};
use crate::fence::strip_json;
use crate::ids::{ApprovalId, BoxFuture, CallId, ToolName};
use crate::obs::{self, HookPoint, ToolSeam};
use crate::policy::{
    Added, ApprovalConfig, ApprovalDecision, ApprovalRequest, Approver, AskDetail, Checkpoint,
    Decision, DenyReason, Grant, GrantKey, GrantScope, GrantState, Hook, HookAction, RepeatDenied,
    SinkBudget, Subject, SubjectAction, ToolPolicy, Verdict,
};
use crate::redact::Redactor;
use crate::skill::{Skill, SkillTrust, ToolGating};
use crate::step::{guarded, scrub_value};
use crate::toolkit::load::{INVALID_NAME, not_loaded_text, requested_name};
use crate::toolkit::store::{NotLoaded, ReservationGuard};
use crate::toolkit::{Toolkit, ToolkitInfo};

/// The most tools one source may list per turn (D80).
pub(crate) const MAX_SOURCE_TOOLS: usize = 128;

/// The reason text of the approval floor (D78).
const FLOOR_REASON: &str = "this tool requires approval";

/// The reason of the ask that replaces a `Granted` that no live grant backs (D222).
const STALE_GRANT_REASON: &str = "the earlier approval is no longer valid";

/// Why a call that never started has no result.
const STOPPED_BY_HOOK: &str = "the turn was stopped by a hook";
const CANCELLED: &str = "the turn was cancelled";

/// The longest a source may take to list its tools for a turn.
const SOURCE_LIST_TIMEOUT: Duration = Duration::from_secs(10);

/// What a source tool reports when `get` has nothing for a name it listed (D80).
const SOURCE_TOOL_GONE: &str = "the tool is not available from its source";

/// The code and message of a stop caused by a panicking hook (D90).
const HOOK_PANIC_CODE: &str = "panic";
const HOOK_PANIC_MESSAGE: &str = "a hook panicked";

/// The options of the agent that dispatch reads.
#[derive(Debug, Clone)]
pub(crate) struct DispatchConfig {
    execution: ToolExecution,
    tool_timeout: Option<Duration>,
    max_tool_timeout: Option<Duration>,
    cancel_grace: Duration,
    output_cap: OutputCap,
    max_output_cap: OutputCap,
    approval: ApprovalConfig,
    loader: String,
    /// The toolkit loader's name (`ToolkitConfig::loader_name`).
    toolkit_loader: String,
    /// The search tool's name (`ToolkitConfig::search_name`).
    toolkit_search: String,
    gating: ToolGating,
    notices: Arc<Notices>,
    redact_content: bool,
}

impl DispatchConfig {
    /// The options of `config`; `redact_content` is the builder's flag (D55).
    pub(crate) fn new(config: &AgentConfig, redact_content: bool) -> Self {
        Self {
            execution: config.tool_execution.clone(),
            tool_timeout: config.tool_timeout,
            max_tool_timeout: config.max_tool_timeout,
            cancel_grace: config.tool_cancel_grace,
            output_cap: config.tool_output_cap,
            max_output_cap: config.max_tool_output_cap,
            approval: config.approval.clone(),
            loader: config.skills.tool_name.as_str().to_owned(),
            toolkit_loader: config.toolkits.loader_name.as_str().to_owned(),
            toolkit_search: config.toolkits.search_name.as_str().to_owned(),
            gating: config.skills.gating.clone(),
            notices: Arc::new(config.notices.clone()),
            redact_content,
        }
    }
}

struct SourceBinding<C> {
    prefix: String,
    source: Arc<dyn ToolSource<C>>,
    trust: SourceTrust,
}

/// The tool handling of an agent: implements the loop's `Dispatcher` over a `ToolSet`, a policy, an approver and
/// the hooks.
pub(crate) struct ToolDispatcher<C> {
    tools: Vec<Arc<dyn Tool<C>>>,
    sources: Vec<SourceBinding<C>>,
    policy: Arc<dyn ToolPolicy<C>>,
    approver: Option<Arc<dyn Approver<C>>>,
    hooks: Vec<Arc<dyn Hook<C>>>,
    redactor: Arc<Redactor>,
    config: DispatchConfig,
    toolkits: Vec<Toolkit<C>>,
    /// The agent's grants; `None` for a dispatcher built without them (unit tests).
    grants: Option<Arc<GrantState>>,
}

/// A tool a source listed but could not give (D80).
struct MissingTool {
    spec: ToolSpec,
}

impl<C> Tool<C> for MissingTool {
    fn spec(&self) -> ToolSpec {
        self.spec.clone()
    }

    fn call(
        &self,
        _call: ToolCall,
        _cx: ToolContext<C>,
    ) -> BoxFuture<'_, Result<ToolOutput, ToolError>> {
        Box::pin(std::future::ready(Err(ToolError::failed(SOURCE_TOOL_GONE))))
    }
}

/// Runs `f`, and logs and returns `None` when it panics (D90).
fn guard_sync<T>(seam: ToolSeam, f: impl FnOnce() -> T) -> Option<T> {
    match std::panic::catch_unwind(AssertUnwindSafe(f)) {
        Ok(value) => Some(value),
        Err(_) => {
            obs::tool_seam_panicked(seam);
            None
        }
    }
}

/// Awaits the future `make` builds, and logs and returns `None` when building or polling it panics (D90).
async fn guard_async<T, F: Future<Output = T>>(
    seam: ToolSeam,
    make: impl FnOnce() -> F,
) -> Option<T> {
    let out = guarded(make).await;
    if out.is_none() {
        obs::tool_seam_panicked(seam);
    }
    out
}

/// Sleeps for `after`, or never when there is no limit.
async fn sleep_or_never(after: Option<Duration>) {
    match after {
        Some(after) => tokio::time::sleep(after).await,
        None => std::future::pending().await,
    }
}

/// The time left before the turn's deadline, read now. The absolute deadline wins over the per-step snapshot in
/// `remaining().time`, which is stale for a tool that starts late in a step (D84).
fn time_left<C>(cx: &TurnContext<C>) -> Option<Duration> {
    match cx.deadline() {
        Some(at) => Some(at.saturating_duration_since(Instant::now())),
        None => cx.remaining().time,
    }
}

/// The shorter of two optional limits; `None` is no limit.
fn shorter(a: Option<Duration>, b: Option<Duration>) -> Option<Duration> {
    match (a, b) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    }
}

/// JSON text with object keys in order, so `{"a":1,"b":2}` and `{"b":2,"a":1}` are the same text (D79).
fn canonical_json(value: &serde_json::Value, out: &mut String) {
    match value {
        serde_json::Value::Object(map) => {
            let mut entries: Vec<(&String, &serde_json::Value)> = map.iter().collect();
            entries.sort_by(|a, b| a.0.cmp(b.0));
            out.push('{');
            for (n, (key, item)) in entries.into_iter().enumerate() {
                if n > 0 {
                    out.push(',');
                }
                out.push_str(&serde_json::to_string(key).unwrap_or_default());
                out.push(':');
                canonical_json(item, out);
            }
            out.push('}');
        }
        serde_json::Value::Array(items) => {
            out.push('[');
            for (n, item) in items.iter().enumerate() {
                if n > 0 {
                    out.push(',');
                }
                canonical_json(item, out);
            }
            out.push(']');
        }
        other => out.push_str(&other.to_string()),
    }
}

/// The key of a call for the repeat-denied rule: the tool and its canonical arguments (D79). Argument text that
/// holds JSON counts as that JSON.
fn repeat_key(call: &ToolCall) -> String {
    let parsed;
    let arguments = match &call.arguments {
        serde_json::Value::String(text) => match serde_json::from_str::<serde_json::Value>(text) {
            Ok(value) => {
                parsed = value;
                &parsed
            }
            Err(_) => &call.arguments,
        },
        other => other,
    };
    let mut key = format!("{}\u{0}", call.name);
    canonical_json(arguments, &mut key);
    key
}

/// The traits a source tool runs under (D80).
fn source_traits(trust: &SourceTrust, own: ToolTraits) -> ToolTraits {
    match trust {
        SourceTrust::Trusted => own,
        SourceTrust::Override { traits, .. } => traits.clone(),
        // `Untrusted` and any trust a later version adds: the conservative reading
        _ => {
            let mut traits = own;
            traits.requires_approval = true;
            traits.parallel_safe = false;
            traits.read_only = false;
            traits.untrusted_output = true;
            traits
        }
    }
}

impl<C> ToolEntry<C> {
    /// Whether the tool comes from a source the app did not vouch for (D80): neither `Trusted` nor `Override`.
    fn untrusted_source(&self) -> bool {
        matches!(
            &self.origin,
            ToolOrigin::Source { trust, .. }
                if !matches!(trust, SourceTrust::Trusted | SourceTrust::Override { .. })
        )
    }
}

/// The tool name and the call id that may go in the log for `call`. Both are text the model chose: the name is
/// kept only when the call named a tool that was offered, and both go through the redactor first, so a text that
/// held a secret no longer has the shape of a name or an id and is left out.
fn logged_identity(
    redactor: &Redactor,
    offered: bool,
    call: &ToolCall,
) -> (Option<ToolName>, Option<CallId>) {
    let name = redactor.scrub(&call.name);
    let id = redactor.scrub(&call.id);
    (
        offered.then(|| ToolName::new(name.as_ref()).ok()).flatten(),
        CallId::of(&id),
    )
}

/// Drops the start of a registered secret from the end of an error text that was cut at the cap (it ends in `…`):
/// the constructors cap before the scrub runs, so the cut half no longer matches the secret (D55, D85).
fn trim_cut_secret(redactor: &Redactor, text: &mut String) {
    redactor.trim_cut_secret(text);
}

/// A call that never started: refused, with the reason as its result.
fn unrun(call: ToolCall, reason: DenyReason) -> ToolExchange {
    ToolExchange::new(
        call,
        Decision::denied(reason.clone()),
        ToolResult::error(ToolError::denied(reason)),
        Duration::ZERO,
    )
}

/// What dispatch of one step shares between its calls.
struct Env<'a, C> {
    cx: &'a TurnContext<C>,
    sink: &'a EventSink,
    state: &'a Arc<TurnState>,
    offered: &'a Offered<C>,
    /// The first hook stop of the step (D28).
    stop: Mutex<Option<(String, String)>>,
}

impl<C> Env<'_, C> {
    fn stop_with(&self, code: &str, message: &str) {
        let mut slot = self.stop.lock().unwrap_or_else(PoisonError::into_inner);
        if slot.is_none() {
            *slot = Some((code.to_owned(), message.to_owned()));
        }
    }

    fn stopped(&self) -> bool {
        self.stop
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_some()
    }
}

/// A call that passed admission and is ready to run.
struct Job<'a, C> {
    index: usize,
    call: ToolCall,
    run_arguments: serde_json::Value,
    decision: Decision,
    /// How the call was admitted, and the grants that admitted it, for the tool's `ToolContext` (G1, D217).
    admission: CallAdmission,
    /// Releases a load reservation when the job is dropped unless `call()` consumed it (P-BE-H4). Set at
    /// `Admission::Run` construction for a `load_toolkit` call.
    #[allow(dead_code)] // held for its `Drop`
    reservation: Option<ReservationGuard>,
    entry: &'a ToolEntry<C>,
}

enum Admission<'a, C> {
    /// Finished without running.
    Done(ToolExchange),
    /// Ready to run.
    Run(Job<'a, C>),
}

/// How a raced future ended.
enum Raced<T> {
    Done(T),
    TimedOut,
    Cancelled,
    /// The turn's deadline passed while the tool ran.
    Deadline,
}

impl<C: Send + Sync + 'static> ToolDispatcher<C> {
    /// A dispatcher over the agent's tools, policy, approver and hooks. `config` is the agent's configuration
    /// and `redact_content` the builder's flag (D55).
    pub(crate) fn new(
        set: &ToolSet<C>,
        policy: Arc<dyn ToolPolicy<C>>,
        approver: Option<Arc<dyn Approver<C>>>,
        hooks: &[Arc<dyn Hook<C>>],
        config: &AgentConfig,
        redactor: Arc<Redactor>,
        redact_content: bool,
    ) -> Self {
        Self {
            tools: set.tools.clone(),
            sources: set
                .sources
                .iter()
                .map(|entry| SourceBinding {
                    prefix: entry.prefix.clone(),
                    source: Arc::clone(&entry.source),
                    trust: entry.trust.clone(),
                })
                .collect(),
            policy,
            approver,
            hooks: hooks.to_vec(),
            redactor,
            config: DispatchConfig::new(config, redact_content),
            toolkits: Vec::new(),
            grants: None,
        }
    }

    /// Gives admission the agent's grant state (§5): the live sets, the sink and the caps. Without it a
    /// `Granted` verdict asks and an `ApproveFor` answer approves this call only, as on 0.1.3.
    #[must_use]
    pub(crate) fn with_grants(mut self, grants: Arc<GrantState>) -> Self {
        self.grants = Some(grants);
        self
    }

    /// Registers the toolkits whose tools `prepare` pins (§3.4). They are checked at `build()` first.
    #[must_use]
    pub(crate) fn with_toolkits(mut self, toolkits: Vec<Toolkit<C>>) -> Self {
        self.toolkits = toolkits;
        self
    }

    /// Whether a skill may be catalogued this turn; a panic gives `false` (D74, D90).
    pub(crate) fn skill_visible(
        &self,
        skill: &Skill,
        trust: SkillTrust,
        cx: &TurnContext<C>,
    ) -> bool {
        guard_sync(ToolSeam::SkillGate, || {
            self.policy.skill_visible(skill, trust, cx)
        })
        .unwrap_or(false)
    }

    fn visible(&self, spec: &ToolSpec, cx: &TurnContext<C>) -> bool {
        guard_sync(ToolSeam::Visible, || self.policy.visible(spec, cx)).unwrap_or(false)
    }

    /// The traits a tool runs under: timeout and cap resolved against the defaults and clamped to the ceilings,
    /// except for the skill loader (D53, D80).
    fn pin_traits(&self, mut traits: ToolTraits, exempt: bool) -> ToolTraits {
        let config = &self.config;
        traits.timeout = effective_timeout(
            traits.timeout,
            config.tool_timeout,
            config.max_tool_timeout,
            exempt,
        );
        traits.output_cap = Some(effective_cap(
            traits.output_cap,
            config.output_cap,
            config.max_output_cap,
            exempt,
        ));
        traits
    }

    async fn prepare_all(&self, cx: &TurnContext<C>) -> Prepared<C> {
        let mut specs = Vec::new();
        let mut entries: BTreeMap<String, ToolEntry<C>> = BTreeMap::new();
        let mut warnings = Vec::new();
        let mut hidden = Vec::new();
        for tool in &self.tools {
            let Some((spec, traits)) =
                guard_sync(ToolSeam::ToolSpec, || (tool.spec(), tool.traits()))
            else {
                continue;
            };
            if entries.contains_key(&spec.name) {
                continue;
            }
            if !self.visible(&spec, cx) {
                hidden.push(spec.name);
                continue;
            }
            let exempt = spec.name == self.config.loader;
            specs.push(spec.clone());
            entries.insert(
                spec.name.clone(),
                ToolEntry::new(
                    spec,
                    self.pin_traits(traits, exempt),
                    ToolOrigin::Local,
                    Arc::clone(tool),
                ),
            );
        }
        for binding in &self.sources {
            // a source that hangs must not hold the turn: `list` is bounded by the cap, the deadline and cancel
            let wait = shorter(Some(SOURCE_LIST_TIMEOUT), time_left(cx));
            let listed = tokio::select! {
                out = guard_async(ToolSeam::SourceList, || binding.source.list()) => out,
                () = sleep_or_never(wait) => None,
                () = cx.cancel().cancelled() => None,
            };
            let Some(listed) = listed else {
                warnings.push(Warning::source_failed(&binding.prefix));
                continue;
            };
            let mut dropped = listed.len().saturating_sub(MAX_SOURCE_TOOLS);
            for listed_spec in listed.into_iter().take(MAX_SOURCE_TOOLS) {
                let native = listed_spec.name.clone();
                let name = format!("{}__{native}", binding.prefix);
                if ToolName::new(name.as_str()).is_err() || entries.contains_key(&name) {
                    dropped += 1;
                    continue;
                }
                let mut spec = listed_spec;
                spec.name = name.clone();
                if !self.visible(&spec, cx) {
                    hidden.push(name);
                    continue;
                }
                // `get` is called for a listed, visible name only, and its answer is pinned for the turn
                let tool = match guard_sync(ToolSeam::SourceGet, || binding.source.get(&native)) {
                    Some(Some(tool)) => tool,
                    _ => Arc::new(MissingTool { spec: spec.clone() }),
                };
                // a tool whose traits panic is dropped for the turn, as a local one is: default traits would
                // read as "no approval needed" (D90)
                let Some(own) = guard_sync(ToolSeam::ToolSpec, || tool.traits()) else {
                    dropped += 1;
                    continue;
                };
                let traits = self.pin_traits(source_traits(&binding.trust, own), false);
                specs.push(spec.clone());
                entries.insert(
                    name,
                    ToolEntry::new(
                        spec,
                        traits,
                        ToolOrigin::Source {
                            prefix: binding.prefix.clone(),
                            trust: binding.trust.clone(),
                        },
                        tool,
                    ),
                );
            }
            if dropped > 0 {
                warnings.push(Warning::source_tools_dropped(
                    &binding.prefix,
                    u32::try_from(dropped).unwrap_or(u32::MAX),
                ));
            }
        }
        let toolkits = self.prepare_toolkits(cx, &mut entries, &mut hidden);
        Prepared {
            specs,
            entries: Arc::new(entries),
            warnings,
            hidden,
            toolkits,
        }
    }

    /// Pins the visible tools of every registered toolkit into `entries`, and not into `specs`: a toolkit tool
    /// is never part of the base offer, so an agent with no loaded toolkit offers what 0.1.3 offers (§3.4). A
    /// tool the policy hides goes to `hidden`, so a skill that needs it can say why it is hidden (D97).
    fn prepare_toolkits(
        &self,
        cx: &TurnContext<C>,
        entries: &mut BTreeMap<String, ToolEntry<C>>,
        hidden: &mut Vec<String>,
    ) -> Vec<PreparedToolkit> {
        let mut prepared = Vec::new();
        for kit in &self.toolkits {
            let mut info = kit.info();
            let mut names = Vec::new();
            let mut specs = Vec::new();
            for tool in kit.tools() {
                let Some((spec, traits)) =
                    guard_sync(ToolSeam::ToolSpec, || (tool.spec(), tool.traits()))
                else {
                    continue;
                };
                // the build refused a name used twice; a tool a source listed first keeps its name all the same
                if entries.contains_key(&spec.name) {
                    continue;
                }
                if !self.visible(&spec, cx) {
                    hidden.push(spec.name);
                    continue;
                }
                let Ok(name) = ToolName::new(spec.name.as_str()) else {
                    continue;
                };
                names.push(name);
                specs.push(spec.clone());
                entries.insert(
                    spec.name.clone(),
                    ToolEntry::new(
                        spec,
                        self.pin_traits(traits, false),
                        ToolOrigin::Toolkit {
                            name: kit.name().clone(),
                        },
                        Arc::clone(tool),
                    ),
                );
            }
            if names.is_empty() {
                continue;
            }
            info.tools = names;
            let catalogued =
                guard_sync(ToolSeam::Visible, || self.policy.toolkit_visible(&info, cx))
                    .unwrap_or(false);
            prepared.push(PreparedToolkit {
                info,
                specs,
                catalogued,
            });
        }
        prepared
    }

    /// Adds the skill loader after `prepare_all`: it passes `visible` like any tool, and its timeout and cap are
    /// exempt from the ceilings (D71). Nothing is added when the loader's name is taken (the build refuses that).
    fn add_loader_tool(
        &self,
        prepared: &mut Prepared<C>,
        tool: Arc<dyn Tool<C>>,
        cx: &TurnContext<C>,
    ) {
        let Some((spec, traits)) = guard_sync(ToolSeam::ToolSpec, || (tool.spec(), tool.traits()))
        else {
            return;
        };
        if prepared.entries.contains_key(&spec.name) {
            return;
        }
        if !self.visible(&spec, cx) {
            prepared.hidden.push(spec.name);
            return;
        }
        let entry = ToolEntry::new(
            spec.clone(),
            self.pin_traits(traits, true),
            ToolOrigin::Local,
            tool,
        );
        // Mid-turn (a fall-back after a fit) the step's `Offered` still holds the map, so it is copied then; the
        // step in flight keeps its own, and the next one offers the loader.
        Arc::make_mut(&mut prepared.entries).insert(spec.name.clone(), entry);
        prepared.specs.push(spec);
    }

    fn offered_set(
        &self,
        prepared: &Prepared<C>,
        active: &ActiveSkills,
        cx: &TurnContext<C>,
    ) -> Offered<C> {
        let specs = match &self.config.gating {
            ToolGating::SkillScoped { base } => {
                let mut allowed: HashSet<&str> = base.iter().map(ToolName::as_str).collect();
                allowed.insert(self.config.loader.as_str());
                allowed.insert(self.config.toolkit_loader.as_str());
                for loaded in &active.skills {
                    for required in &loaded.skill.required_tools {
                        let Some(entry) = prepared.entries.get(required.as_str()) else {
                            obs::skill_tool_missing(required);
                            continue;
                        };
                        let unlocked = match loaded.trust {
                            SkillTrust::Trusted => true,
                            _ => guard_sync(ToolSeam::SkillGate, || {
                                self.policy.unlock_for_skill(
                                    &loaded.skill,
                                    loaded.trust,
                                    &entry.spec,
                                    &entry.traits,
                                    cx,
                                )
                            })
                            .unwrap_or(false),
                        };
                        if unlocked {
                            allowed.insert(required.as_str());
                        }
                    }
                }
                prepared
                    .specs
                    .iter()
                    .filter(|spec| allowed.contains(spec.name.as_str()))
                    .cloned()
                    .collect()
            }
            // `Open`, and any gating a later version adds: everything visible
            _ => prepared.specs.clone(),
        };
        let mut specs = specs;
        // the tools of every loaded toolkit, in load order, each in registration order (D179). A toolkit's tools
        // are never part of the base list, so an agent with no loaded toolkit offers what 0.1.3 offers.
        for loaded in &active.toolkits {
            let Some(kit) = prepared
                .toolkits
                .iter()
                .find(|kit| kit.info.name == *loaded)
            else {
                continue;
            };
            for spec in &kit.specs {
                if !specs.iter().any(|offered| offered.name == spec.name) {
                    specs.push(spec.clone());
                }
            }
        }
        Offered {
            specs,
            entries: Arc::clone(&prepared.entries),
        }
    }

    /// Runs `fut` against the turn's cancel token. `None` when the turn was cancelled first.
    async fn unless_cancelled<T>(cancel: &CancelToken, fut: impl Future<Output = T>) -> Option<T> {
        tokio::select! {
            out = fut => Some(out),
            () = cancel.cancelled() => None,
        }
    }

    /// The `BeforeTool` checkpoint of every hook: the first stop wins; a panic stops the turn (D90).
    async fn checkpoint(&self, env: &Env<'_, C>) -> Option<(String, String)> {
        for hook in &self.hooks {
            let ran = Self::unless_cancelled(
                env.cx.cancel(),
                guarded(|| hook.checkpoint(Checkpoint::BeforeTool, env.cx)),
            )
            .await;
            match ran {
                // a cancelled turn is handled by the caller
                None => return None,
                Some(Some(HookAction::Stop { code, message })) => return Some((code, message)),
                Some(Some(_)) => {}
                Some(None) => {
                    obs::hook_panicked(HookPoint::BeforeTool);
                    return Some((HOOK_PANIC_CODE.to_owned(), HOOK_PANIC_MESSAGE.to_owned()));
                }
            }
        }
        None
    }

    /// `ToolPolicy::check`, failing closed on a panic (D90).
    async fn check(&self, call: &ToolCall, spec: &ToolSpec, cx: &TurnContext<C>) -> Verdict {
        guard_async(ToolSeam::Check, || self.policy.check(call, spec, cx))
            .await
            .unwrap_or_else(|| Verdict::deny("the policy failed"))
    }

    /// Whether the turn has used its approvals (D79).
    fn approval_limit_reached(&self, env: &Env<'_, C>) -> bool {
        self.approval_max(env)
            .is_some_and(|max| env.state.approvals.load(Ordering::SeqCst) >= max)
    }

    /// The approval limit that applies: this agent's, or an ancestor's when that is stricter (the counter is
    /// shared with them, so their limit is the one a child may not outrun).
    fn approval_max(&self, env: &Env<'_, C>) -> Option<u32> {
        stricter_limit(
            self.config.approval.max_approvals_per_turn,
            env.state.approval_max,
        )
    }

    /// Whether this turn scrubs content, and with what: the turn's own redactor (a sub-agent's turn has its
    /// parent's merged into it), or the agent's when the turn state carries none.
    fn scrubber<'a>(&'a self, state: &'a TurnState) -> (bool, &'a Redactor) {
        match &state.redaction {
            Some(redactor) => (state.redact_content, redactor),
            None => (self.config.redact_content, &self.redactor),
        }
    }

    /// Asks the approver (D79). `Err` is a call that is finished without running.
    #[allow(clippy::result_large_err)] // the `Err` is the finished exchange, built once per denied call
    async fn ask(
        &self,
        approver: &Arc<dyn Approver<C>>,
        call: &ToolCall,
        reason: &str,
        detail: Option<&AskDetail>,
        entry: &ToolEntry<C>,
        env: &Env<'_, C>,
    ) -> Result<(ApprovalDecision, ApprovalId), ToolExchange> {
        let approval = &self.config.approval;
        // check and count in one step: the counter is shared with the sub-agents, which ask in parallel
        if !env.state.try_count_approval(self.approval_max(env)) {
            return Err(unrun(call.clone(), DenyReason::ApprovalLimit));
        }
        let (scrub, redactor) = self.scrubber(env.state);
        let (shown_call, shown_reason) = if scrub {
            (
                ToolCall::new(
                    call.id.clone(),
                    call.name.clone(),
                    scrub_value(redactor, &call.arguments),
                ),
                redactor.scrub(reason).into_owned(),
            )
        } else {
            (call.clone(), reason.to_owned())
        };
        let mut request = ApprovalRequest::new(
            env.cx.turn_id().clone(),
            shown_call,
            entry.spec.clone(),
            &shown_reason,
        );
        // the approver sees the raw label and covers, which it needs to decide, and a scrubbed summary; the
        // event is the copy with all three scrubbed (P-SEC-H4)
        let mut event_request = request.clone();
        if let Some(detail) = detail {
            if scrub {
                request.detail = Some(detail.with_scrubbed_summary(redactor));
                event_request.detail = Some(detail.scrubbed(redactor));
            } else {
                request.detail = Some(detail.clone());
                event_request.detail = Some(detail.clone());
            }
        }
        let approval_id = request.approval_id.clone();
        env.sink.emit(AgentEvent::ApprovalRequested(event_request));
        let wait = shorter(approval.timeout, time_left(env.cx));
        let cancel = env.cx.cancel();
        let raced = tokio::select! {
            answer = guard_async(ToolSeam::Approver, || approver.decide(request, env.cx)) => Raced::Done(answer),
            () = sleep_or_never(wait) => Raced::TimedOut,
            () = cancel.cancelled() => Raced::Cancelled,
        };
        match raced {
            Raced::Done(Some(answer)) => Ok((answer, approval_id)),
            Raced::Done(None) => Err(unrun(call.clone(), DenyReason::ApproverFailed)),
            // the wait is already bounded by the remaining deadline, so a deadline is a timeout here
            Raced::TimedOut | Raced::Deadline => {
                Err(unrun(call.clone(), DenyReason::ApprovalTimedOut))
            }
            Raced::Cancelled => Err(unrun(call.clone(), DenyReason::policy(CANCELLED))),
        }
    }

    /// Admits one call: everything before execution (§4.9).
    async fn admit<'a>(&self, index: usize, call: ToolCall, env: &Env<'a, C>) -> Admission<'a, C> {
        env.sink
            .emit(AgentEvent::ToolStarted { call: call.clone() });
        let cx = env.cx;
        if cx.cancel().is_cancelled() {
            return Admission::Done(unrun(call, DenyReason::policy(CANCELLED)));
        }
        let Some(entry) = env.offered.entry(&call.name) else {
            // a visible tool of a catalogued toolkit that is not loaded gets its own text, and never runs (D181)
            if let Some(not_loaded) = env
                .state
                .toolkit_store()
                .and_then(|store| store.not_loaded(&call.name))
            {
                return Admission::Done(self.not_loaded_exchange(call, &not_loaded));
            }
            // unknown, hidden and gated-out tools get one text, listing what is offered (D26)
            let names: Vec<&str> = env.offered.specs.iter().map(|s| s.name.as_str()).collect();
            // when the search tool is offered in this step the text also points the model at it (D181)
            let error = if env.offered.contains(&self.config.toolkit_search) {
                ToolError::unknown_tool_with_search(&names, &self.config.toolkit_search)
            } else {
                ToolError::unknown_tool(&names)
            };
            return Admission::Done(ToolExchange::new(
                call,
                Decision::denied(DenyReason::Hidden),
                ToolResult::error(error),
                Duration::ZERO,
            ));
        };
        if env.stopped() {
            return Admission::Done(unrun(call, DenyReason::policy(STOPPED_BY_HOOK)));
        }
        let approval = &self.config.approval;
        let key = repeat_key(&call);
        let auto_deny = approval.repeat_denied == RepeatDenied::AutoDeny || env.state.auto_deny;
        if auto_deny && env.state.was_denied(&key) {
            return Admission::Done(unrun(call, DenyReason::RepeatDenied));
        }

        // §5 items 2-6: the floor (D78, D80), `check` with the live grants, `Granted`, the ask and what an
        // approval records
        let Cleared {
            decision,
            run_arguments,
            grants: admitting,
        } = match self.approve(&call, entry, &key, env).await {
            Ok(cleared) => cleared,
            Err(finished) => return Admission::Done(finished),
        };

        if let Some((code, message)) = self.checkpoint(env).await {
            env.stop_with(&code, &message);
            return Admission::Done(unrun(call, DenyReason::policy(STOPPED_BY_HOOK)));
        }
        if cx.cancel().is_cancelled() {
            return Admission::Done(unrun(call, DenyReason::policy(CANCELLED)));
        }
        if self.is_duplicate_load(entry, &call.id, env.state) {
            return Admission::Done(ToolExchange::new(
                call,
                decision,
                ToolResult::error(ToolError::invalid_arguments(INVALID_NAME)),
                Duration::ZERO,
            ));
        }
        let admission = CallAdmission::new(decision.clone(), admitting);
        // the last act of admission (D259): the load is checked and reserved in call order
        let reservation = self.reserve_load(entry, &run_arguments, &call.id, env.state);
        if let ToolOrigin::Toolkit { name } = &entry.origin
            && let Some(store) = env.state.toolkit_store()
        {
            store.mark_used(name);
        }
        Admission::Run(Job {
            index,
            call,
            run_arguments,
            decision,
            admission,
            reservation,
            entry,
        })
    }

    /// Whether this is a `load_toolkit` call whose id another load of this step already holds.
    fn is_duplicate_load(&self, entry: &ToolEntry<C>, call_id: &str, state: &TurnState) -> bool {
        matches!(entry.origin, ToolOrigin::Local)
            && entry.spec.name == self.config.toolkit_loader
            && state
                .toolkit_store()
                .is_some_and(|store| store.is_known(call_id))
    }

    /// Checks and reserves a `load_toolkit` call against the turn's limit and schema budget. `None` for any other
    /// call, and for a load that was refused (its text comes from the loader's `call`).
    fn reserve_load(
        &self,
        entry: &ToolEntry<C>,
        arguments: &serde_json::Value,
        call_id: &str,
        state: &TurnState,
    ) -> Option<ReservationGuard> {
        if !matches!(entry.origin, ToolOrigin::Local)
            || entry.spec.name != self.config.toolkit_loader
        {
            return None;
        }
        let store = state.toolkit_store()?;
        store.reserve(requested_name(arguments).as_deref(), call_id)
    }

    /// The exchange of a call to a tool of a toolkit that is not loaded: `Denied { Policy }` in the record, the
    /// text alone as a failure to the model (Δ2, C1). The call does not enter `RepeatDenied`, so it works after
    /// the load.
    fn not_loaded_exchange(&self, call: ToolCall, not_loaded: &NotLoaded) -> ToolExchange {
        obs::toolkit_not_loaded(not_loaded.same_step);
        let text = not_loaded_text(
            &self.config.notices,
            &self.config.toolkit_loader,
            &call.name,
            not_loaded,
        );
        ToolExchange::new(
            call,
            Decision::denied(DenyReason::policy(&text)),
            ToolResult::error(ToolError::failed(&text)),
            Duration::ZERO,
        )
    }

    /// Runs the tool under its timeout and the cancel grace (D53). A future dropped here is `Cancelled` (D84).
    async fn run_tool(
        &self,
        entry: &ToolEntry<C>,
        call: ToolCall,
        tcx: ToolContext<C>,
        call_cancel: &CancelToken,
        cancel: &CancelToken,
    ) -> Result<ToolOutput, ToolError> {
        let timeout = entry.traits.timeout;
        let remaining = time_left(tcx.turn());
        let started = Instant::now();
        let tool = &entry.tool;
        let fut = async {
            guard_async(ToolSeam::ToolCall, || tool.call(call, tcx))
                .await
                .unwrap_or_else(|| Err(ToolError::failed(TOOL_FAILED)))
        };
        tokio::pin!(fut);
        let timer = sleep_or_never(timeout);
        tokio::pin!(timer);
        let deadline = sleep_or_never(remaining);
        tokio::pin!(deadline);
        let raced = tokio::select! {
            out = &mut fut => Raced::Done(out),
            () = &mut timer => Raced::TimedOut,
            () = &mut deadline => Raced::Deadline,
            () = cancel.cancelled() => Raced::Cancelled,
        };
        match raced {
            Raced::Done(out) => out,
            // the turn's deadline passed: the future is dropped at once, without a grace period (D84)
            Raced::Deadline => {
                call_cancel.cancel();
                Err(ToolError::Cancelled)
            }
            Raced::TimedOut => {
                call_cancel.cancel();
                Err(ToolError::timeout(timeout.unwrap_or_default()))
            }
            Raced::Cancelled => {
                // the tool sees the cancel through its token; it may finish by itself within the grace
                // the grace never runs past the turn's deadline (D84)
                let grace = shorter(
                    Some(self.config.cancel_grace),
                    remaining.map(|left| left.saturating_sub(started.elapsed())),
                )
                .unwrap_or(self.config.cancel_grace);
                match tokio::time::timeout(grace, &mut fut).await {
                    Ok(out) => out,
                    Err(_) => Err(ToolError::Cancelled),
                }
            }
        }
    }

    /// The result of a finished tool: scrubbed when asked, capped, fenced when untrusted (D52, D55, D82).
    fn shape(
        &self,
        output: ToolOutput,
        entry: &ToolEntry<C>,
        name: &str,
        state: &TurnState,
    ) -> ToolResult {
        let (scrub, redactor) = self.scrubber(state);
        let output = if scrub {
            match output {
                ToolOutput::Text { text, .. } => {
                    ToolOutput::text(redactor.scrub(&text).into_owned())
                }
                ToolOutput::Json { value, .. } => ToolOutput::json(scrub_value(redactor, &value)),
                other => other,
            }
        } else {
            output
        };
        // an output that will be fenced loses its tags before the cap can serialize it: encoded JSON hides them
        let output = match output {
            ToolOutput::Json { value, .. } if entry.traits.untrusted_output => {
                ToolOutput::json(strip_json(&value, &self.config.notices.fences()))
            }
            other => other,
        };
        let cap = entry.traits.output_cap.unwrap_or(self.config.output_cap);
        let (output, truncated) = apply_cap(output, cap);
        let output = if entry.traits.untrusted_output {
            let fenced = fence_output(output, name, &self.config.notices);
            // the fence removes tags, which can join the two halves of a secret that a tag split: scrub the text
            // that goes back to the model once more, after the strip
            match fenced {
                ToolOutput::Text { text, .. } if scrub => {
                    ToolOutput::text(redactor.scrub(&text).into_owned())
                }
                other => other,
            }
        } else {
            output
        };
        ToolResult::Output { output, truncated }
    }

    /// The free text of a failure of an untrusted tool, inside the same fence as its output (D82): the text is
    /// the tool's, and it reaches the model.
    fn fence_error(&self, error: ToolError, name: &str, state: &TurnState) -> ToolError {
        let fenced = |text: String| match fence_output(
            ToolOutput::text(text.clone()),
            name,
            &self.config.notices,
        ) {
            ToolOutput::Text { text, .. } => text,
            _ => text,
        };
        let redactor = self.scrubber(state).1;
        match error {
            ToolError::Failed { mut message } => {
                trim_cut_secret(redactor, &mut message);
                ToolError::Failed {
                    message: fenced(message),
                }
            }
            ToolError::InvalidArguments { mut reason } => {
                trim_cut_secret(redactor, &mut reason);
                ToolError::InvalidArguments {
                    reason: fenced(reason),
                }
            }
            other => other,
        }
    }

    /// Scrubs the free text of a refusal or failure: always, redact_content or not (D55).
    ///
    /// The error constructors cap the text at 2,048 bytes before it gets here, so a secret that straddles the cut
    /// no longer matches; a text that ends in the cut mark therefore also loses a trailing start of a secret.
    fn scrub_errors(&self, exchange: &mut ToolExchange, state: &TurnState) {
        let redactor = self.scrubber(state).1;
        let clean = |text: &mut String| {
            if let std::borrow::Cow::Owned(scrubbed) = redactor.scrub(text) {
                *text = scrubbed;
            }
            trim_cut_secret(redactor, text);
        };
        let clean_reason = |reason: &mut DenyReason| match reason {
            DenyReason::Policy { message } | DenyReason::Approver { message } => clean(message),
            _ => {}
        };
        if let Decision::Denied { reason } = &mut exchange.decision {
            clean_reason(reason);
        }
        if let ToolResult::Error { error } = &mut exchange.result {
            match error {
                ToolError::Failed { message } => clean(message),
                ToolError::InvalidArguments { reason } => clean(reason),
                ToolError::Denied { reason } => clean_reason(reason),
                _ => {}
            }
        }
    }

    /// The end of every call, run or not: scrub, `after_tool`, then `ToolFinished` (D55).
    async fn finalize(&self, mut exchange: ToolExchange, env: &Env<'_, C>) -> ToolExchange {
        self.scrub_errors(&mut exchange, env.state);
        for hook in &self.hooks {
            match guarded(|| hook.after_tool(&mut exchange, env.cx)).await {
                Some(HookAction::Stop { code, message }) => {
                    env.stop_with(&code, &message);
                    break;
                }
                Some(_) => {}
                None => {
                    obs::hook_panicked(HookPoint::AfterTool);
                    env.stop_with(HOOK_PANIC_CODE, HOOK_PANIC_MESSAGE);
                    break;
                }
            }
        }
        let ok = matches!(exchange.result, ToolResult::Output { .. });
        // the name and the id are text the model chose: the name is logged only when the call named a tool that
        // was offered, and both go through the redactor first (a text that is changed no longer has the shape)
        let offered = env.offered.entry(&exchange.call.name).is_some();
        let (name, id) = logged_identity(self.scrubber(env.state).1, offered, &exchange.call);
        obs::tool_finished(name.as_ref(), id.as_ref(), ok, exchange.duration);
        env.sink.emit(AgentEvent::ToolFinished(exchange.clone()));
        exchange
    }

    /// Runs one admitted call and finishes it.
    async fn execute<'a>(&self, job: Job<'a, C>, env: &Env<'a, C>) -> (usize, ToolExchange) {
        let Job {
            index,
            call,
            run_arguments,
            decision,
            admission,
            reservation: _reservation,
            entry,
        } = job;
        // the widest scope among the grants that admitted the call: display data for the history (D243). A Once
        // grant is just this approval, so a plain approval stays unscoped (R04).
        let admitted_scope = admission
            .grants
            .iter()
            .map(Grant::scope)
            .filter(|scope| *scope != GrantScope::Once)
            .max();
        let cancel = env.cx.cancel();
        // a job queued in a parallel batch may have waited through a later call's approval: a cancel or a hook
        // stop in the meantime means it never starts
        if env.stopped() || cancel.is_cancelled() {
            let reason = if env.stopped() {
                STOPPED_BY_HOOK
            } else {
                CANCELLED
            };
            let exchange = unrun(call, DenyReason::policy(reason));
            return (index, self.finalize(exchange, env).await);
        }
        let call_cancel = cancel.child();
        let usage = Arc::new(Mutex::new(None));
        let progress_sink = env.sink.clone();
        let progress_id = call.id.clone();
        let mut tcx = ToolContext::new(
            env.cx.clone(),
            &call.id,
            call_cancel.clone(),
            Arc::clone(&self.config.notices),
        )
        .with_usage_slot(Arc::clone(&usage))
        .with_turn_state(Arc::clone(env.state))
        .with_admission(admission)
        .with_progress(Arc::new(move |update| {
            progress_sink.emit(AgentEvent::ToolUpdate {
                call_id: progress_id.clone(),
                update,
            });
        }));
        if let Some(approver) = env.cx.inherited_approver().or(self.approver.as_ref()) {
            tcx = tcx.with_approver(Arc::clone(approver));
        }
        // the live grants, read when the tool asks (a tool re-checks its admitting grants after its permit)
        if let Some(grants) = &self.grants {
            let (grants, state) = (Arc::clone(grants), Arc::clone(env.state));
            tcx = tcx.with_live_grants(Arc::new(move || {
                grants.live_view(state.session.get(), Some(&state.turn_grants))
            }));
        }
        // a source's tool knows its own name, not the prefixed one the model uses
        let native = match &entry.origin {
            ToolOrigin::Source { prefix, .. } => call
                .name
                .strip_prefix(prefix.as_str())
                .and_then(|rest| rest.strip_prefix("__"))
                .unwrap_or(&call.name)
                .to_owned(),
            _ => call.name.clone(),
        };
        let tool_call = ToolCall::new(call.id.clone(), native, run_arguments);
        let started = Instant::now();
        let outcome = self
            .run_tool(entry, tool_call, tcx, &call_cancel, cancel)
            .await;
        let elapsed = started.elapsed();
        let reported = usage.lock().unwrap_or_else(PoisonError::into_inner).take();
        // a tool that refuses the call itself (a sub-agent over its limit) is recorded as a denial
        let decision = match &outcome {
            Err(ToolError::Denied { reason }) => Decision::denied(reason.clone()),
            _ => decision,
        };
        let result = match outcome {
            Ok(output) => self.shape(output, entry, &call.name, env.state),
            Err(error) if entry.traits.untrusted_output => {
                ToolResult::error(self.fence_error(error, &call.name, env.state))
            }
            Err(error) => ToolResult::error(error),
        };
        let mut exchange = ToolExchange::new(call, decision, result, elapsed);
        exchange.usage = reported;
        exchange.scope = admitted_scope;
        (index, self.finalize(exchange, env).await)
    }

    /// Runs a batch of parallel-safe calls, at most `max` at once (D4).
    async fn run_batch<'a>(
        &self,
        jobs: Vec<Job<'a, C>>,
        max: usize,
        env: &Env<'a, C>,
        slots: &mut [Option<ToolExchange>],
    ) {
        let mut waiting = jobs.into_iter();
        let mut running = FuturesUnordered::new();
        loop {
            while running.len() < max.max(1) {
                match waiting.next() {
                    Some(job) => running.push(self.execute(job, env)),
                    None => break,
                }
            }
            match running.next().await {
                Some((index, exchange)) => {
                    if let Some(slot) = slots.get_mut(index) {
                        *slot = Some(exchange);
                    }
                }
                None => break,
            }
        }
    }

    async fn dispatch_all<'a>(
        &'a self,
        calls: Vec<ToolCall>,
        offered: &'a Offered<C>,
        cx: &'a TurnContext<C>,
        sink: &'a EventSink,
        state: &'a Arc<TurnState>,
    ) -> Dispatched {
        let env = Env {
            cx,
            sink,
            state,
            offered,
            stop: Mutex::new(None),
        };
        let parallel_max = match &self.config.execution {
            ToolExecution::Parallel { max, .. } => Some(max.get()),
            _ => None,
        };
        let mut slots: Vec<Option<ToolExchange>> = calls.iter().map(|_| None).collect();
        let mut batch: Vec<Job<'a, C>> = Vec::new();
        for (index, call) in calls.into_iter().enumerate() {
            let known = offered.entry(&call.name);
            let parallel = parallel_max.is_some() && known.is_some_and(|e| e.traits.parallel_safe);
            if !parallel && known.is_some() && !batch.is_empty() {
                // a call that is not parallel-safe is a barrier: the batch before it finishes first. An unknown
                // or hidden call never runs, so it is not one
                let jobs = std::mem::take(&mut batch);
                self.run_batch(jobs, parallel_max.unwrap_or(1), &env, &mut slots)
                    .await;
            }
            match self.admit(index, call, &env).await {
                Admission::Done(exchange) => {
                    let finished = self.finalize(exchange, &env).await;
                    if let Some(slot) = slots.get_mut(index) {
                        *slot = Some(finished);
                    }
                }
                Admission::Run(job) if parallel => batch.push(job),
                Admission::Run(job) => {
                    let (at, finished) = self.execute(job, &env).await;
                    if let Some(slot) = slots.get_mut(at) {
                        *slot = Some(finished);
                    }
                }
            }
        }
        if !batch.is_empty() {
            self.run_batch(batch, parallel_max.unwrap_or(1), &env, &mut slots)
                .await;
        }
        let stop = env
            .stop
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        Dispatched {
            exchanges: slots.into_iter().flatten().collect(),
            stop,
        }
    }
}

mod grants;
use grants::Cleared;

#[cfg(test)]
mod tests;

impl<C: Send + Sync + 'static> Dispatcher<C> for ToolDispatcher<C> {
    fn prepare<'a>(&'a self, cx: &'a TurnContext<C>) -> BoxFuture<'a, Prepared<C>> {
        Box::pin(self.prepare_all(cx))
    }

    fn offer(
        &self,
        prepared: &Prepared<C>,
        active: &ActiveSkills,
        cx: &TurnContext<C>,
    ) -> Offered<C> {
        self.offered_set(prepared, active, cx)
    }

    fn skill_visible(&self, skill: &Skill, trust: SkillTrust, cx: &TurnContext<C>) -> bool {
        ToolDispatcher::skill_visible(self, skill, trust, cx)
    }

    fn load_for_skill(
        &self,
        skill: &Skill,
        trust: SkillTrust,
        toolkit: &ToolkitInfo,
        cx: &TurnContext<C>,
    ) -> bool {
        guard_sync(ToolSeam::SkillGate, || {
            self.policy.load_for_skill(skill, trust, toolkit, cx)
        })
        .unwrap_or(false)
    }

    fn add_loader(&self, prepared: &mut Prepared<C>, tool: Arc<dyn Tool<C>>, cx: &TurnContext<C>) {
        self.add_loader_tool(prepared, tool, cx);
    }

    fn can_add_loader(
        &self,
        prepared: &Prepared<C>,
        tool: &Arc<dyn Tool<C>>,
        cx: &TurnContext<C>,
    ) -> bool {
        let Some((spec, _)) = guard_sync(ToolSeam::ToolSpec, || (tool.spec(), tool.traits()))
        else {
            return false;
        };
        !prepared.entries.contains_key(&spec.name) && self.visible(&spec, cx)
    }

    fn dispatch<'a>(
        &'a self,
        calls: Vec<ToolCall>,
        offered: &'a Offered<C>,
        cx: &'a TurnContext<C>,
        sink: &'a EventSink,
        state: &'a Arc<TurnState>,
    ) -> BoxFuture<'a, Dispatched> {
        Box::pin(self.dispatch_all(calls, offered, cx, sink, state))
    }
}

#[cfg(test)]
mod identity_tests {
    use serde_json::json;

    use super::*;

    const SECRET: &str = "hunter2-hunter2-hunter2";

    fn redactor() -> Redactor {
        Redactor::new().with_secret(SECRET).unwrap()
    }

    /// Security review L3: a name or an id the model chose can have the shape of a valid one and still be a
    /// secret it saw; it is never logged then, and a name that was not offered is never logged at all.
    #[test]
    fn a_name_or_an_id_with_a_secret_is_left_out_of_the_log_fields() {
        let redactor = redactor();
        let call = ToolCall::new("c1", SECRET, json!({}));
        assert_eq!(logged_identity(&redactor, true, &call).0, None, "scrubbed");
        assert_eq!(logged_identity(&redactor, false, &call).0, None);

        let call = ToolCall::new(SECRET, "echo", json!({}));
        assert_eq!(logged_identity(&redactor, true, &call).1, None, "the id");

        let call = ToolCall::new("c1", "echo", json!({}));
        let (name, id) = logged_identity(&redactor, true, &call);
        assert_eq!(name.as_ref().map(ToolName::as_str), Some("echo"));
        assert_eq!(id.as_ref().map(CallId::as_str), Some("c1"));
        assert_eq!(
            logged_identity(&redactor, false, &call).0,
            None,
            "an unknown name is not logged, whatever it looks like"
        );
    }
}
