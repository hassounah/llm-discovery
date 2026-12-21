//! The dispatcher interface (D111): what the loop (step 2.2) calls and the tools step (2.3) implements.
//!
//! `StubDispatcher` offers nothing and answers every call with the unknown-tool text, so the loop can be
//! tested before 2.3 lands. The module is crate-private; the types are not part of the API.

// The loop of step 2.2 and the dispatcher of step 2.3 use this interface; only tests do before that.
#![cfg_attr(not(test), allow(dead_code))]

use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::Duration;

use llm_discovery_client::{ToolCall, ToolSpec};

use crate::agent::TurnContext;
use crate::event::{AgentEvent, Warning};
use crate::ids::{BoxFuture, ToolkitName};
use crate::policy::grant::Digest;
use crate::policy::{Decision, DenyReason, Grant, ToolTrust};
use crate::session::Session;
use crate::skill::{Skill, SkillTrust};
use crate::tool::{SourceTrust, Tool, ToolError, ToolExchange, ToolResult, ToolTraits};
use crate::toolkit::ToolkitInfo;
use crate::toolkit::store::LoadStore;

/// Where a tool came from.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum ToolOrigin {
    /// Registered on the `ToolSet` itself.
    Local,
    /// Listed by a source, under `prefix__`.
    Source {
        /// The source's prefix (D80).
        prefix: String,
        /// How much the source is trusted.
        trust: SourceTrust,
    },
    /// Registered in a toolkit the model loaded (D171). It runs under the toolkit's own name for trust.
    Toolkit {
        /// The toolkit that holds the tool.
        name: ToolkitName,
    },
}

/// One tool, pinned for the turn (D80): the spec the model saw, the traits in force, where it came from and the
/// handle to call. A source's `get()` result is pinned here, so a later swap is not followed.
pub(crate) struct ToolEntry<C> {
    /// The spec the model sees, under its final (prefixed) name.
    pub(crate) spec: ToolSpec,
    /// The effective traits, after source trust and ceilings.
    pub(crate) traits: ToolTraits,
    /// Where the tool came from.
    pub(crate) origin: ToolOrigin,
    /// The tool to call.
    pub(crate) tool: Arc<dyn Tool<C>>,
    /// How far the tool's source is trusted, with the definition digest of an untrusted one. Computed once, when
    /// the entry is pinned, from this entry's own `spec`, so the key of a grant and the spec the approver sees
    /// come from the same definition (OD-17, D252, Y31i).
    pub(crate) trust: ToolTrust,
}

impl<C> ToolEntry<C> {
    /// A pinned tool; its trust and digest are worked out here, once.
    pub(crate) fn new(
        spec: ToolSpec,
        traits: ToolTraits,
        origin: ToolOrigin,
        tool: Arc<dyn Tool<C>>,
    ) -> Self {
        let trust = match &origin {
            ToolOrigin::Source {
                trust: SourceTrust::Untrusted,
                ..
            } => ToolTrust::Untrusted(Digest::of(&spec.name, &spec.description, &spec.parameters)),
            _ => ToolTrust::Trusted,
        };
        Self {
            spec,
            traits,
            origin,
            tool,
            trust,
        }
    }

    /// The source prefix and the bare tool name that a grant key is built from (D219, D252): a source's tools
    /// are listed under `prefix__name`, and the key holds `prefix` and `name` apart.
    pub(crate) fn key_parts(&self) -> (Option<&str>, &str) {
        match &self.origin {
            ToolOrigin::Source { prefix, .. } => {
                let bare = self
                    .spec
                    .name
                    .strip_prefix(prefix.as_str())
                    .and_then(|rest| rest.strip_prefix("__"))
                    .unwrap_or(&self.spec.name);
                (Some(prefix.as_str()), bare)
            }
            ToolOrigin::Local | ToolOrigin::Toolkit { .. } => (None, &self.spec.name),
        }
    }
}

impl<C> Clone for ToolEntry<C> {
    fn clone(&self) -> Self {
        Self {
            spec: self.spec.clone(),
            traits: self.traits.clone(),
            origin: self.origin.clone(),
            tool: Arc::clone(&self.tool),
            trust: self.trust.clone(),
        }
    }
}

impl<C> fmt::Debug for ToolEntry<C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ToolEntry")
            .field("name", &self.spec.name)
            .field("origin", &self.origin)
            .finish_non_exhaustive()
    }
}

/// Name to pinned entry.
pub(crate) type Entries<C> = Arc<BTreeMap<String, ToolEntry<C>>>;

/// The tools offered in one step, fixed before hooks run (D89). Built by [`Dispatcher::offer`].
pub(crate) struct Offered<C> {
    /// The specs the model sees.
    pub(crate) specs: Vec<ToolSpec>,
    /// Name to pinned spec, effective traits, origin and handle. May hold more than `specs`; a call is valid
    /// only when `contains` is true.
    pub(crate) entries: Entries<C>,
}

impl<C> Offered<C> {
    /// Whether `name` is offered.
    pub(crate) fn contains(&self, name: &str) -> bool {
        self.specs.iter().any(|spec| spec.name == name)
    }

    /// The pinned entry of an offered tool.
    pub(crate) fn entry(&self, name: &str) -> Option<&ToolEntry<C>> {
        if self.contains(name) {
            self.entries.get(name)
        } else {
            None
        }
    }
}

impl<C> Clone for Offered<C> {
    fn clone(&self) -> Self {
        Self {
            specs: self.specs.clone(),
            entries: Arc::clone(&self.entries),
        }
    }
}

impl<C> Default for Offered<C> {
    fn default() -> Self {
        Self {
            specs: Vec::new(),
            entries: Arc::default(),
        }
    }
}

impl<C> fmt::Debug for Offered<C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Offered")
            .field("specs", &self.specs.len())
            .finish_non_exhaustive()
    }
}

/// What turn setup produced: the visible tools, listed once (D80).
pub(crate) struct Prepared<C> {
    /// The visible specs, pinned for the turn.
    pub(crate) specs: Vec<ToolSpec>,
    /// Every visible tool, pinned.
    pub(crate) entries: Entries<C>,
    /// What setup found wrong (`SourceToolsDropped`, `SourceFailed`); the loop emits them before the first step.
    pub(crate) warnings: Vec<Warning>,
    /// The names of the tools the policy hid this turn, so a skill that needs one can say why it is hidden (D97).
    pub(crate) hidden: Vec<String>,
    /// Every registered toolkit with at least one visible tool, in registration order (§3.4). Their tools are in
    /// `entries` and not in `specs`: a toolkit tool is offered only when its toolkit is loaded (A2).
    pub(crate) toolkits: Vec<PreparedToolkit>,
}

/// One registered toolkit as `prepare` pinned it for the turn (§3.4).
#[derive(Debug, Clone)]
#[allow(dead_code)] // A2 reads it when it builds the catalogue and the offer
pub(crate) struct PreparedToolkit {
    /// The metadata, listing only the visible tools.
    pub(crate) info: ToolkitInfo,
    /// The pinned specs of the visible tools, in registration order.
    pub(crate) specs: Vec<ToolSpec>,
    /// Whether the policy lets the toolkit be catalogued: `toolkit_visible` is true.
    pub(crate) catalogued: bool,
}

impl<C> Prepared<C> {
    /// Whether `name` is offered to the model, hidden by the policy, or nothing provides it (D74, D97).
    pub(crate) fn status_of(&self, name: &str) -> ToolStatus {
        if self.entries.contains_key(name) {
            ToolStatus::Visible
        } else if self.hidden.iter().any(|hidden| hidden == name) {
            ToolStatus::Hidden
        } else {
            ToolStatus::Missing
        }
    }
}

impl<C> Prepared<C> {
    /// The registered toolkit that owns the visible tool `name`, if it is a toolkit's (D185).
    pub(crate) fn toolkit_of(&self, name: &str) -> Option<&PreparedToolkit> {
        self.toolkits
            .iter()
            .find(|kit| kit.info.tools.iter().any(|tool| tool.as_str() == name))
    }
}

/// What a skill's required tool is this turn (D74, D97).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ToolStatus {
    /// Listed and visible to the policy.
    Visible,
    /// Listed, and the policy hides it.
    Hidden,
    /// Neither registered nor listed by a source.
    Missing,
}

impl<C> Clone for Prepared<C> {
    fn clone(&self) -> Self {
        Self {
            specs: self.specs.clone(),
            entries: Arc::clone(&self.entries),
            warnings: self.warnings.clone(),
            hidden: self.hidden.clone(),
            toolkits: self.toolkits.clone(),
        }
    }
}

impl<C> Default for Prepared<C> {
    fn default() -> Self {
        Self {
            specs: Vec::new(),
            entries: Arc::default(),
            warnings: Vec::new(),
            hidden: Vec::new(),
            toolkits: Vec::new(),
        }
    }
}

impl<C> fmt::Debug for Prepared<C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Prepared")
            .field("specs", &self.specs.len())
            .field("warnings", &self.warnings.len())
            .finish_non_exhaustive()
    }
}

/// One skill loaded in the turn (D72, D95): the skill itself, so `unlock_for_skill` and `SkillScoped` can read
/// its `required_tools`.
#[derive(Debug, Clone)]
pub(crate) struct ActiveSkill {
    /// The skill.
    pub(crate) skill: Arc<Skill>,
    /// Its trust.
    pub(crate) trust: SkillTrust,
}

/// The names a turn has offered, in the order they first were (D179). Each step's list is the set the dispatcher
/// computed, in this order, so within a turn the list of step `n` is a prefix of the list of step `n + 1` as long
/// as the set only grows. That keeps the model's prompt cache valid for the tool block.
#[derive(Debug, Default)]
pub(crate) struct OfferLog {
    order: Vec<String>,
}

impl OfferLog {
    /// Appends the names of `specs` that the log has not seen, in their order, and returns `specs` in the log's
    /// order. A name that left the set is skipped, and keeps its place for when it returns.
    pub(crate) fn apply(&mut self, specs: Vec<ToolSpec>) -> Vec<ToolSpec> {
        for spec in &specs {
            if !self.order.contains(&spec.name) {
                self.order.push(spec.name.clone());
            }
        }
        let mut by_name: BTreeMap<String, ToolSpec> = specs
            .into_iter()
            .map(|spec| (spec.name.clone(), spec))
            .collect();
        self.order
            .iter()
            .filter_map(|name| by_name.remove(name))
            .collect()
    }
}

/// The skills loaded so far in the turn (D72, D95).
#[derive(Debug, Clone, Default)]
pub(crate) struct ActiveSkills {
    /// In load order.
    pub(crate) skills: Vec<ActiveSkill>,
    /// The toolkits that are loaded for this step, in load order: their tools are offered after the base and meta
    /// tools (D179). Loaded at turn start, or settled from an earlier step.
    pub(crate) toolkits: Vec<ToolkitName>,
}

/// State that lives as long as one turn and is shared by its tool calls: the loop creates it, dispatch and the
/// tools it runs (sub-agents included) read and write it.
#[derive(Debug, Default)]
pub(crate) struct TurnState {
    /// Approvals asked so far (D79). A limit per user turn: a child turn counts on its parent's counter, whether
    /// it inherits the approver or has its own.
    pub(crate) approvals: Arc<AtomicU32>,
    /// Keys of calls the policy or the approver denied, so a repeat is cut short (D79). The dispatcher defines
    /// the key. Shared with child turns, for the same reason as `approvals`.
    pub(crate) denied: Arc<Mutex<HashSet<String>>>,
    /// Sub-agent calls made so far, across every `AgentTool` and depth (D107). A child turn shares its
    /// parent's counter.
    pub(crate) sub_agent_calls: Arc<AtomicU32>,
    /// The most sub-agent calls (`max_subagent_calls_per_turn`); `None` is unlimited.
    pub(crate) sub_agent_limit: Option<u32>,
    /// What running children have reserved of this turn's budget (D107).
    pub(crate) reserved: Mutex<crate::sub::Ledger>,
    /// The redactor of this turn: its agent's, with every ancestor's merged in. It scrubs the text that is always
    /// scrubbed (failure text, hook stop text), and a sub-agent's turn inherits it, so a parent's secret never
    /// shows in the child's events whatever `redact_content` is. `None` before the loop sets it.
    pub(crate) redaction: Option<Arc<crate::redact::Redactor>>,
    /// Whether the turn scrubs content too (`redact_content`, or an ancestor's): kept apart from the redactor.
    pub(crate) redact_content: bool,
    /// The most approvals a turn may ask for that the turn's agent and its ancestors allow together: the
    /// stricter of theirs (D79). A child's dispatcher takes the stricter of this and its own.
    pub(crate) approval_max: Option<u32>,
    /// Whether the turn's agent or an ancestor auto-denies a repeat of a denied call (D79).
    pub(crate) auto_deny: bool,
    /// The Turn-scope grants of this turn (D246): a swap cell, so a reader clones the `Arc` under the lock and
    /// reads without it. A fresh empty cell by default. A child turn gets its own: a grant never crosses into a
    /// child (D247). AP1 and AP2 write it.
    pub(crate) turn_grants: Mutex<Arc<[Grant]>>,
    /// The `Session` object this turn runs in, when it has one: Session grants are held in its set (D246). Set
    /// once at turn start. A child turn has none, so it never sees or writes the parent's.
    pub(crate) session: OnceLock<Session>,
    /// The turn's loaded set, set once when the toolkits are set up (A2). A child turn has its own, or none.
    pub(crate) toolkits: OnceLock<Arc<LoadStore>>,
}

/// The stricter of two limits: the smaller one, where `None` is no limit.
pub(crate) fn stricter_limit(a: Option<u32>, b: Option<u32>) -> Option<u32> {
    match (a, b) {
        (Some(x), Some(y)) => Some(x.min(y)),
        (x, y) => x.or(y),
    }
}

impl TurnState {
    /// A fresh state.
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Sets the approval rules the turn applies: its agent's, made stricter by its ancestors'.
    #[must_use]
    pub(crate) fn with_approval_rules(mut self, max: Option<u32>, auto_deny: bool) -> Self {
        self.approval_max = max;
        self.auto_deny = auto_deny;
        self
    }

    /// Sets the redactor children inherit, and whether the turn scrubs content with it.
    #[must_use]
    pub(crate) fn with_redaction(
        mut self,
        redaction: Arc<crate::redact::Redactor>,
        redact_content: bool,
    ) -> Self {
        self.redaction = Some(redaction);
        self.redact_content = redact_content;
        self
    }

    /// Sets the sub-agent call limit.
    #[must_use]
    pub(crate) fn with_sub_agent_limit(mut self, limit: Option<u32>) -> Self {
        self.sub_agent_limit = limit;
        self
    }

    /// The state of a child turn: it counts sub-agent calls, approvals and denied calls on its parent's (all are
    /// limits per user turn), and its own reservations are of its own budget.
    #[must_use]
    pub(crate) fn child(&self) -> Self {
        Self {
            approvals: Arc::clone(&self.approvals),
            denied: Arc::clone(&self.denied),
            sub_agent_calls: Arc::clone(&self.sub_agent_calls),
            sub_agent_limit: self.sub_agent_limit,
            approval_max: self.approval_max,
            auto_deny: self.auto_deny,
            ..Self::default()
        }
    }

    /// The turn's loaded set, once the toolkits are set up.
    pub(crate) fn toolkit_store(&self) -> Option<&Arc<LoadStore>> {
        self.toolkits.get()
    }

    /// Counts one sub-agent call; false when it is over the limit.
    pub(crate) fn admit_sub_agent(&self) -> bool {
        let n = self.count_sub_agent();
        self.sub_agent_limit.is_none_or(|max| n <= max)
    }

    /// Counts one approval request unless `max` is already used, in one atomic step: parallel asks of the parent
    /// and of its children never pass the limit together. `None` is no limit.
    pub(crate) fn try_count_approval(&self, max: Option<u32>) -> bool {
        let mut used = self.approvals.load(Ordering::SeqCst);
        loop {
            if max.is_some_and(|max| used >= max) {
                return false;
            }
            match self.approvals.compare_exchange_weak(
                used,
                used.saturating_add(1),
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(_) => return true,
                Err(now) => used = now,
            }
        }
    }

    /// Counts one sub-agent call and returns the new total.
    pub(crate) fn count_sub_agent(&self) -> u32 {
        self.sub_agent_calls
            .fetch_add(1, Ordering::SeqCst)
            .saturating_add(1)
    }

    /// Remembers a denied call. True when it was new.
    pub(crate) fn remember_denied(&self, key: String) -> bool {
        self.denied
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(key)
    }

    /// Whether the call was denied before in this turn.
    pub(crate) fn was_denied(&self, key: &str) -> bool {
        self.denied
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .contains(key)
    }
}

/// Where dispatch sends events while it runs (approval requests, progress, tool events).
#[derive(Clone)]
pub(crate) struct EventSink {
    send: Arc<dyn Fn(AgentEvent) + Send + Sync>,
}

impl EventSink {
    /// A sink that calls `f` for every event.
    pub(crate) fn new(f: impl Fn(AgentEvent) + Send + Sync + 'static) -> Self {
        Self { send: Arc::new(f) }
    }

    /// A sink that drops every event.
    pub(crate) fn discard() -> Self {
        Self::new(|_| {})
    }

    /// Sends one event.
    pub(crate) fn emit(&self, event: AgentEvent) {
        (self.send)(event);
    }
}

/// What one step's dispatch returns: every call's exchange, and a hook's request to end the turn.
#[derive(Debug, Default)]
pub(crate) struct Dispatched {
    /// One exchange per call, in call order.
    pub(crate) exchanges: Vec<ToolExchange>,
    /// `(code, message)` when a `BeforeTool` checkpoint or `after_tool` stopped the turn. The loop finishes the
    /// step with these exchanges, then ends the turn with `StopReason::Hook`.
    pub(crate) stop: Option<(String, String)>,
}

/// The loop's view of tool handling.
pub(crate) trait Dispatcher<C>: Send + Sync {
    /// Turn setup: list sources once, apply visibility, source trust and ceilings (D80).
    fn prepare<'a>(&'a self, cx: &'a TurnContext<C>) -> BoxFuture<'a, Prepared<C>>;

    /// One step: the offered set under gating and active skills (D72, D96).
    fn offer(
        &self,
        prepared: &Prepared<C>,
        active: &ActiveSkills,
        cx: &TurnContext<C>,
    ) -> Offered<C>;

    /// Whether the policy lets `skill` be catalogued this turn; a panic gives `false` (D74, D90).
    fn skill_visible(&self, skill: &Skill, trust: SkillTrust, cx: &TurnContext<C>) -> bool {
        let _ = (skill, trust, cx);
        true
    }

    /// Whether loading `skill` may also load `toolkit`, which the skill's required tools need (D185); a panic
    /// gives `false`.
    fn load_for_skill(
        &self,
        skill: &Skill,
        trust: SkillTrust,
        toolkit: &ToolkitInfo,
        cx: &TurnContext<C>,
    ) -> bool {
        let _ = (skill, trust, toolkit, cx);
        false
    }

    /// Adds the skill loader to the turn's tools (D71). Like any tool it passes `ToolPolicy::visible`, so the
    /// app can hide it; its timeout and cap are exempt from the ceilings.
    fn add_loader(&self, prepared: &mut Prepared<C>, tool: Arc<dyn Tool<C>>, cx: &TurnContext<C>) {
        let _ = (prepared, tool, cx);
    }

    /// Whether `add_loader` would offer the loader: the policy shows it and its name is free. When it would not,
    /// the catalogue is left out of the prompt, because the model could not load what it lists.
    fn can_add_loader(
        &self,
        prepared: &Prepared<C>,
        tool: &Arc<dyn Tool<C>>,
        cx: &TurnContext<C>,
    ) -> bool {
        let _ = (prepared, tool, cx);
        false
    }

    /// One step's calls: policy, approval floor, hooks, execution, caps, `catch_unwind` (§4.9 order). `state` is
    /// the turn's, shared by every step.
    fn dispatch<'a>(
        &'a self,
        calls: Vec<ToolCall>,
        offered: &'a Offered<C>,
        cx: &'a TurnContext<C>,
        sink: &'a EventSink,
        state: &'a Arc<TurnState>,
    ) -> BoxFuture<'a, Dispatched>;
}

/// Offers nothing; every call is an unknown tool.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct StubDispatcher;

impl<C: Send + Sync + 'static> Dispatcher<C> for StubDispatcher {
    fn prepare<'a>(&'a self, _cx: &'a TurnContext<C>) -> BoxFuture<'a, Prepared<C>> {
        Box::pin(std::future::ready(Prepared::default()))
    }

    fn offer(
        &self,
        _prepared: &Prepared<C>,
        _active: &ActiveSkills,
        _cx: &TurnContext<C>,
    ) -> Offered<C> {
        Offered::default()
    }

    fn dispatch<'a>(
        &'a self,
        calls: Vec<ToolCall>,
        _offered: &'a Offered<C>,
        _cx: &'a TurnContext<C>,
        sink: &'a EventSink,
        _state: &'a Arc<TurnState>,
    ) -> BoxFuture<'a, Dispatched> {
        Box::pin(async move {
            let exchanges = calls
                .into_iter()
                .map(|call| {
                    sink.emit(AgentEvent::ToolStarted { call: call.clone() });
                    let exchange = ToolExchange::new(
                        call,
                        Decision::denied(DenyReason::Hidden),
                        ToolResult::error(ToolError::unknown_tool::<&str>(&[])),
                        Duration::ZERO,
                    );
                    sink.emit(AgentEvent::ToolFinished(exchange.clone()));
                    exchange
                })
                .collect();
            Dispatched {
                exchanges,
                stop: None,
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use llm_discovery_client::ToolOutput;

    use super::*;
    use crate::config::Notices;
    use crate::skill::SkillName;
    use crate::testing::turn_context;

    #[tokio::test]
    async fn the_stub_offers_nothing_and_answers_unknown_tool() {
        let cx = turn_context(());
        let stub = StubDispatcher;
        let prepared = Dispatcher::<()>::prepare(&stub, &cx).await;
        assert!(prepared.specs.is_empty() && prepared.warnings.is_empty());
        let offered = Dispatcher::<()>::offer(&stub, &prepared, &ActiveSkills::default(), &cx);
        assert!(offered.specs.is_empty() && !offered.contains("anything"));
        let seen = Arc::new(Mutex::new(Vec::new()));
        let sink_seen = Arc::clone(&seen);
        let sink = EventSink::new(move |event| sink_seen.lock().unwrap().push(event));
        let calls = vec![
            ToolCall::new("1", "ghost", serde_json::json!({})),
            ToolCall::new("2", "spook", serde_json::json!({})),
        ];
        let state = Arc::new(TurnState::new());
        let dispatched =
            Dispatcher::<()>::dispatch(&stub, calls, &offered, &cx, &sink, &state).await;
        let out = dispatched.exchanges;
        assert!(dispatched.stop.is_none());
        assert_eq!(out.len(), 2);
        assert_eq!(
            out[0].result,
            ToolResult::error(ToolError::unknown_tool::<&str>(&[]))
        );
        assert_eq!(out[0].decision, Decision::denied(DenyReason::Hidden));
        assert_eq!(out[1].call.id, "2");
        let events = seen.lock().unwrap();
        assert_eq!(events.len(), 4);
        assert!(matches!(events[0], AgentEvent::ToolStarted { .. }));
        assert!(matches!(events[1], AgentEvent::ToolFinished(_)));
        let message = out[0].result.to_message(&out[0].call, &Notices::default());
        let ToolOutput::Text { text, .. } = message.result else {
            unreachable!("text")
        };
        assert!(text.contains("ghost"));
        EventSink::discard().emit(AgentEvent::Warning(
            crate::event::Warning::tool_calls_dropped(1),
        ));
    }

    #[test]
    fn offered_finds_names_only_when_offered_and_pins_the_entry() {
        let spec = ToolSpec::new("a", "d", serde_json::json!({"type": "object"}));
        let tool: Arc<dyn Tool<()>> = Arc::new(crate::tool::FnTool::blocking(
            spec.clone(),
            |_args: serde_json::Value, _cx| Ok(ToolOutput::text("ok")),
        ));
        let mut map = BTreeMap::new();
        for name in ["a", "hidden"] {
            map.insert(
                name.to_owned(),
                ToolEntry::new(
                    spec.clone(),
                    ToolTraits::new(),
                    ToolOrigin::Local,
                    Arc::clone(&tool),
                ),
            );
        }
        let offered = Offered {
            specs: vec![spec],
            entries: Arc::new(map),
        };
        assert!(offered.contains("a") && !offered.contains("b"));
        assert!(offered.entry("a").is_some());
        assert!(
            offered.entry("hidden").is_none(),
            "a pinned entry that is not offered is not callable"
        );
        assert!(format!("{offered:?}").contains("Offered"));
        assert!(format!("{:?}", offered.entries["a"]).contains("ToolEntry"));
        let pinned = offered.entry("a").unwrap();
        assert_eq!(pinned.traits, ToolTraits::new());
        assert_eq!(pinned.tool.spec().name, "a");
        assert_eq!(offered.clone().specs.len(), 1);
        assert!(ActiveSkills::default().skills.is_empty());
    }

    #[test]
    fn a_tool_origin_names_its_source_and_trust() {
        let origin = ToolOrigin::Source {
            prefix: "srv".to_owned(),
            trust: SourceTrust::default(),
        };
        assert_ne!(origin, ToolOrigin::Local);
        assert!(format!("{origin:?}").contains("srv"));
    }

    #[test]
    fn active_skills_hold_the_skill_itself() {
        let skill = Arc::new(Skill::new(
            SkillName::new("review").unwrap(),
            "reviews",
            "body",
        ));
        let active = ActiveSkills {
            skills: vec![ActiveSkill {
                skill: Arc::clone(&skill),
                trust: SkillTrust::Trusted,
            }],
            toolkits: Vec::new(),
        };
        assert_eq!(active.skills[0].skill.name.as_str(), "review");
        assert_eq!(active.skills[0].trust, SkillTrust::Trusted);
    }

    #[test]
    fn turn_state_counts_and_remembers() {
        let state = TurnState::new();
        assert!(state.try_count_approval(Some(2)));
        assert!(state.try_count_approval(Some(2)));
        assert!(!state.try_count_approval(Some(2)), "the limit is used");
        assert!(state.try_count_approval(None), "no limit");
        assert_eq!(state.approvals.load(Ordering::SeqCst), 3);
        assert_eq!((state.count_sub_agent(), state.count_sub_agent()), (1, 2));
        assert!(!state.was_denied("k"));
        assert!(state.remember_denied("k".to_owned()));
        assert!(!state.remember_denied("k".to_owned()));
        assert!(state.was_denied("k"));
    }

    /// The parent and its children ask in parallel on one counter: the limit is never passed, and every slot
    /// below it is used.
    #[test]
    fn parallel_approvals_of_a_parent_and_its_children_never_pass_the_limit() {
        const LIMIT: u32 = 50;
        const ASKERS: usize = 8;
        for _ in 0..50 {
            let parent = Arc::new(TurnState::new());
            let barrier = Arc::new(std::sync::Barrier::new(ASKERS));
            let granted = Arc::new(AtomicU32::new(0));
            let handles: Vec<_> = (0..ASKERS)
                .map(|n| {
                    // half of the askers are children of the parent
                    let state = if n % 2 == 0 {
                        Arc::clone(&parent)
                    } else {
                        Arc::new(parent.child())
                    };
                    let (barrier, granted) = (Arc::clone(&barrier), Arc::clone(&granted));
                    std::thread::spawn(move || {
                        barrier.wait();
                        for _ in 0..20 {
                            if state.try_count_approval(Some(LIMIT)) {
                                granted.fetch_add(1, Ordering::SeqCst);
                            }
                        }
                    })
                })
                .collect();
            for handle in handles {
                handle.join().unwrap();
            }
            assert_eq!(granted.load(Ordering::SeqCst), LIMIT);
            assert_eq!(parent.approvals.load(Ordering::SeqCst), LIMIT);
        }
    }

    #[test]
    fn prepared_and_dispatched_default_empty() {
        let prepared = Prepared::<()>::default();
        assert!(
            prepared.clone().entries.is_empty() && format!("{prepared:?}").contains("Prepared")
        );
        let dispatched = Dispatched::default();
        assert!(dispatched.exchanges.is_empty() && dispatched.stop.is_none());
    }
}
