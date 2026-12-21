//! Grants: scopes, keys, the grants themselves and the live view a policy reads (TRD 3.18.2 to 3.18.5).
//!
//! agent-core holds grants in memory and nowhere else (OD-18). This file holds the data types; the sets, the
//! seeding rules and the sink driver are written in AP1.

#![allow(dead_code)] // STUB(0008): AP1 reads the state that the stubs hold.

use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use serde::{Deserialize, Serialize};

use super::ToolPolicy;
use super::detail::{DetailError, SubjectAction, SubjectKind, check_text, tidy};
use crate::error::echo;
use crate::ids::{BoxFuture, SessionId, ToolkitName, TurnId};
use crate::session::Session;

/// The longest sink failure reason, in bytes.
const MAX_SINK_REASON_BYTES: usize = 256;
/// The longest key owner or kind, in bytes.
const MAX_KEY_PART_BYTES: usize = 32;
/// The longest key value, in bytes.
const MAX_KEY_VALUE_BYTES: usize = 1024;
/// The longest grant label, in bytes.
const MAX_LABEL_BYTES: usize = 256;
/// The longest grant `tool` text (`<source>/<tool>`), in bytes.
const MAX_TOOL_BYTES: usize = 129;
/// The key owner that only the library may use in an ask (S-H1).
pub(crate) const AGENT_OWNER: &str = "agent";

/// How long an approval lasts. These are "approval scopes"; `fs_sandbox::GrantScope` holds the "sandbox grant
/// scopes", and the two names never meet in one sentence (UX-L2).
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::GrantScope;
///
/// assert_eq!(GrantScope::Turn.label(), "Rest of this turn");
/// assert!(GrantScope::Once < GrantScope::Always);
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GrantScope {
    /// This call only. Never kept past the call.
    Once,
    /// The rest of this turn, in memory.
    Turn,
    /// The life of this `Session` object, in memory (OD-18). Handed to the app's `GrantSink`, which decides
    /// whether to keep it and seeds it back at a later open.
    Session,
    /// The life of this `Agent`, in memory, after the app's `GrantSink` saved it (D216).
    Always,
}

impl GrantScope {
    /// The fixed label a renderer shows for this scope (D267): "This call", "Rest of this turn", "This session"
    /// and "Always (saved)". One source for every UI, so the words never drift.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Once => "This call",
            Self::Turn => "Rest of this turn",
            Self::Session => "This session",
            Self::Always => "Always (saved)",
        }
    }
}

/// `^[a-z][a-z0-9:_-]{0,31}$` when `colon`, else `^[a-z][a-z0-9_-]{0,31}$`.
fn is_key_part(s: &str, colon: bool) -> bool {
    let b = s.as_bytes();
    !b.is_empty()
        && b.len() <= MAX_KEY_PART_BYTES
        && b[0].is_ascii_lowercase()
        && b.iter().all(|c| {
            c.is_ascii_lowercase()
                || c.is_ascii_digit()
                || matches!(c, b'_' | b'-')
                || (colon && *c == b':')
        })
}

/// The key rules, shared by `new` and by deserialize. `agent` is refused only by `new`.
fn check_key(owner: &str, kind: &str, value: &str) -> Result<(), DetailError> {
    if !is_key_part(owner, true) {
        return Err(DetailError::new(
            "key owner: use a lowercase name of up to 32 characters",
        ));
    }
    if !is_key_part(kind, false) {
        return Err(DetailError::new(
            "key kind: use a lowercase name of up to 32 characters",
        ));
    }
    check_text(
        value,
        MAX_KEY_VALUE_BYTES,
        "key value: it is empty",
        "key value: it is over 1024 bytes",
        "key value: it holds a control or invisible character",
    )
}

/// The wire form of [`GrantKey`].
#[derive(Deserialize)]
struct GrantKeyWire {
    owner: String,
    kind: String,
    value: String,
}

impl TryFrom<GrantKeyWire> for GrantKey {
    type Error = DetailError;

    /// Deserialize also accepts `agent` keys, so an app can store and seed them (OD-19).
    fn try_from(wire: GrantKeyWire) -> Result<Self, DetailError> {
        check_key(&wire.owner, &wire.kind, &wire.value)?;
        Ok(Self {
            owner: wire.owner,
            kind: wire.kind,
            value: wire.value,
        })
    }
}

/// What a grant is recorded under. A policy defines the meaning of `value`; the library compares keys only for
/// equality, and only for its own `agent` owner (D221).
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::GrantKey;
///
/// let key = GrantKey::new("fs", "dir", "/srv/project").unwrap();
/// assert_eq!((key.owner(), key.kind(), key.value()), ("fs", "dir", "/srv/project"));
/// assert!(GrantKey::new("agent", "tool", "x").is_err());
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(try_from = "GrantKeyWire")]
pub struct GrantKey {
    owner: String,
    kind: String,
    value: String,
}

impl GrantKey {
    /// `owner` is `^[a-z][a-z0-9:_-]{0,31}$` (`fs`, `mcp:github`), `kind` is `^[a-z][a-z0-9_-]{0,31}$` (`dir`),
    /// and `value` is at most 1024 bytes of UTF-8 with no control and no format character (S-L1). A policy
    /// encodes anything else losslessly itself. The owner `agent` is refused here (S-H1).
    pub fn new(owner: &str, kind: &str, value: &str) -> Result<Self, DetailError> {
        if owner == AGENT_OWNER {
            return Err(DetailError::new("key owner: 'agent' is reserved"));
        }
        check_key(owner, kind, value)?;
        Ok(Self {
            owner: owner.to_owned(),
            kind: kind.to_owned(),
            value: value.to_owned(),
        })
    }

    /// The library's own key for a toolkit's load approval, for an app that seeds one (OD-19). Deserialize also
    /// accepts `agent` keys, so an app can store and seed them. Neither path lets a policy use one in an ask:
    /// admission drops such a detail.
    #[must_use]
    pub fn toolkit(name: &ToolkitName) -> Self {
        Self::agent("toolkit", name.as_str())
    }

    /// A key owned by the library. The caller passes a value that is valid by construction.
    pub(crate) fn agent(kind: &str, value: &str) -> Self {
        Self {
            owner: AGENT_OWNER.to_owned(),
            kind: kind.to_owned(),
            value: value.to_owned(),
        }
    }

    /// A key from parts that the caller has already made valid (the fs policy's lossless encoding). Debug builds
    /// check the rules; a release build keeps the parts, so a caller must never pass user text unencoded.
    pub(crate) fn raw(owner: &str, kind: &str, value: &str) -> Self {
        debug_assert!(check_key(owner, kind, value).is_ok());
        Self {
            owner: owner.to_owned(),
            kind: kind.to_owned(),
            value: value.to_owned(),
        }
    }

    /// Who defines what `value` means.
    #[must_use]
    pub fn owner(&self) -> &str {
        &self.owner
    }

    /// What `value` names (`dir`, `toolkit`).
    #[must_use]
    pub fn kind(&self) -> &str {
        &self.kind
    }

    /// The owner's own identifier for the subject.
    #[must_use]
    pub fn value(&self) -> &str {
        &self.value
    }
}

/// Unique within one `Agent` and process. Assigned by the library only, including on import (D247).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct GrantId(u64);

impl GrantId {
    /// An id the library assigned.
    pub(crate) const fn new(id: u64) -> Self {
        Self(id)
    }

    /// The number, for the library's own counters and logs.
    #[allow(dead_code)]
    pub(crate) const fn get(self) -> u64 {
        self.0
    }
}

/// The wire form of [`Grant`].
#[derive(Deserialize)]
struct GrantWire {
    #[serde(default = "no_id")]
    id: GrantId,
    key: GrantKey,
    action: SubjectAction,
    scope: GrantScope,
    label: String,
    kind: SubjectKind,
    #[serde(default)]
    tool: String,
    #[serde(default)]
    at_ms: u64,
}

fn no_id() -> GrantId {
    GrantId::new(0)
}

impl TryFrom<GrantWire> for Grant {
    type Error = DetailError;

    fn try_from(wire: GrantWire) -> Result<Self, DetailError> {
        check_text(
            &wire.label,
            MAX_LABEL_BYTES,
            "grant label: it is empty",
            "grant label: it is over 256 bytes",
            "grant label: it holds a control or invisible character",
        )?;
        if wire.tool.len() > MAX_TOOL_BYTES || wire.tool.chars().any(super::detail::is_hidden) {
            return Err(DetailError::new(
                "grant tool: it is too long or holds a control character",
            ));
        }
        let grant = Self {
            id: wire.id,
            key: wire.key,
            action: wire.action,
            scope: wire.scope,
            label: wire.label,
            kind: wire.kind,
            tool: wire.tool,
            at_ms: wire.at_ms,
        };
        grant.validate_kind()?;
        Ok(grant)
    }
}

/// One approved subject. The library never writes it anywhere (OD-18); its serde form is stable so that an app
/// can store and seed it in a format of its choice.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "GrantWire")]
pub struct Grant {
    id: GrantId,
    key: GrantKey,
    action: SubjectAction,
    scope: GrantScope,
    label: String,
    kind: SubjectKind,
    tool: String,
    at_ms: u64,
}

impl Grant {
    /// A grant for the app to seed (from its own store). The id is assigned at import; `tool` is empty, so a
    /// seeded grant never satisfies the D219 floor for a policy's `Granted` (only the library's own keys do).
    /// `label` is escaped and capped, never refused.
    #[must_use]
    pub fn seed(
        key: GrantKey,
        action: SubjectAction,
        scope: GrantScope,
        label: impl Into<String>,
        kind: SubjectKind,
    ) -> Self {
        let label = tidy(&label.into(), MAX_LABEL_BYTES).0;
        let label = if label.is_empty() {
            "?".to_owned()
        } else {
            label
        };
        Self {
            id: GrantId::new(0),
            key,
            action,
            scope,
            label,
            kind,
            tool: String::new(),
            at_ms: 0,
        }
    }

    /// The kind's own rules; the label and tool are checked by the caller.
    fn validate_kind(&self) -> Result<(), DetailError> {
        super::detail::Subject::new(
            self.kind.clone(),
            &self.label,
            self.action,
            self.key.clone(),
        )
        .map(|_| ())
    }

    /// The library's own constructor: a grant for an approved subject, with the tool and the time.
    #[allow(dead_code)]
    pub(crate) fn recorded(
        id: GrantId,
        subject: &super::detail::Subject,
        scope: GrantScope,
        tool: &str,
        at_ms: u64,
    ) -> Self {
        Self {
            id,
            key: subject.key().clone(),
            action: subject.action(),
            scope,
            label: subject.label().to_owned(),
            kind: subject.kind().clone(),
            tool: tool.to_owned(),
            at_ms,
        }
    }

    /// The same grant with a fresh id, set by the library at import (D247).
    #[allow(dead_code)]
    pub(crate) fn with_id(mut self, id: GrantId, at_ms: u64) -> Self {
        self.id = id;
        self.at_ms = at_ms;
        self
    }

    /// The id the library assigned.
    #[must_use]
    pub fn id(&self) -> GrantId {
        self.id
    }

    /// What the grant is recorded under.
    #[must_use]
    pub fn key(&self) -> &GrantKey {
        &self.key
    }

    /// What the approved call did to the subject.
    #[must_use]
    pub fn action(&self) -> SubjectAction {
        self.action
    }

    /// How long the grant lasts.
    #[must_use]
    pub fn scope(&self) -> GrantScope {
        self.scope
    }

    /// What a person read when they approved it. Escaped and capped.
    #[must_use]
    pub fn label(&self) -> &str {
        &self.label
    }

    /// What kind of subject it was.
    #[must_use]
    pub fn kind(&self) -> &SubjectKind {
        &self.kind
    }

    /// The tool whose call was approved (D219: the floor check uses it). Empty for a seeded grant.
    #[must_use]
    pub fn tool(&self) -> &str {
        &self.tool
    }

    /// When it was recorded or imported, in Unix milliseconds.
    #[must_use]
    pub fn at_ms(&self) -> u64 {
        self.at_ms
    }
}

/// A snapshot of the grants a policy may rely on in `check`: Turn, Session and Always. Never Once. A view that
/// was already obtained does not change; read `TurnContext::grants()` again for the live set.
#[derive(Debug, Clone, Default)]
pub struct GrantsView {
    grants: Arc<[Grant]>,
}

impl GrantsView {
    /// A view over `grants`, oldest first.
    #[allow(dead_code)]
    pub(crate) fn from_grants(grants: Arc<[Grant]>) -> Self {
        Self { grants }
    }

    /// Every grant in the view, oldest first.
    pub fn iter(&self) -> impl Iterator<Item = &Grant> {
        self.grants.iter()
    }

    /// Grants under `owner`, newest first.
    pub fn owned_by<'a>(&'a self, owner: &'a str) -> impl Iterator<Item = &'a Grant> + 'a {
        self.grants
            .iter()
            .rev()
            .filter(move |g| g.key.owner == owner)
    }

    /// An exact key whose action covers `action`, the widest scope first.
    #[must_use]
    pub fn find(&self, key: &GrantKey, action: SubjectAction) -> Option<&Grant> {
        // STUB(0008): AP1 writes the lookup. Fail closed: nothing is found.
        let _ = (key, action);
        None
    }
}

/// Why a grant could not be saved or removed at the app's store. The reason is sanitized and capped at 256 bytes.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("the grant could not be saved: {reason}")]
pub struct GrantSinkError {
    reason: String,
}

impl GrantSinkError {
    /// A failure with `reason`, sanitized and capped at 256 bytes.
    #[must_use]
    pub fn new(reason: &str) -> Self {
        let mut clean = echo(reason);
        if clean.len() > MAX_SINK_REASON_BYTES {
            let mut end = MAX_SINK_REASON_BYTES;
            while !clean.is_char_boundary(end) {
                end -= 1;
            }
            clean.truncate(end);
        }
        Self { reason: clean }
    }

    /// The sanitized reason, for a warning.
    #[allow(dead_code)]
    pub(crate) fn reason(&self) -> &str {
        &self.reason
    }
}

/// Where a grant came from, for the app to file it (a per-user store, a per-session file, `allowed-dirs.json`).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SinkContext {
    session: Option<SessionId>,
    turn: Option<TurnId>,
}

impl SinkContext {
    /// The context of a grant made in `session` during `turn`.
    #[allow(dead_code)]
    pub(crate) fn new(session: Option<SessionId>, turn: Option<TurnId>) -> Self {
        Self { session, turn }
    }

    /// The session the grant was made in, when there was one.
    #[must_use]
    pub fn session(&self) -> Option<&SessionId> {
        self.session.as_ref()
    }

    /// The turn the grant was made in, when there was one.
    #[must_use]
    pub fn turn(&self) -> Option<&TurnId> {
        self.turn.as_ref()
    }
}

/// The app's side of every Session and Always grant. The app decides whether and where to keep it.
pub trait GrantSink: Send + Sync {
    /// A new Session or Always grant (never Once or Turn).
    fn save<'a>(
        &'a self,
        grant: &'a Grant,
        cx: &'a SinkContext,
    ) -> BoxFuture<'a, Result<(), GrantSinkError>>;

    /// A Session or Always grant was removed: a revoke, a cap, or a re-key (D252). The default does nothing.
    fn revoke<'a>(
        &'a self,
        grant: &'a Grant,
        cx: &'a SinkContext,
    ) -> BoxFuture<'a, Result<(), GrantSinkError>> {
        let _ = (grant, cx);
        Box::pin(async { Ok(()) })
    }
}

impl<T: GrantSink + ?Sized> GrantSink for Arc<T> {
    fn save<'a>(
        &'a self,
        grant: &'a Grant,
        cx: &'a SinkContext,
    ) -> BoxFuture<'a, Result<(), GrantSinkError>> {
        (**self).save(grant, cx)
    }

    fn revoke<'a>(
        &'a self,
        grant: &'a Grant,
        cx: &'a SinkContext,
    ) -> BoxFuture<'a, Result<(), GrantSinkError>> {
        (**self).revoke(grant, cx)
    }
}

/// The outcome of a seed: what was accepted (with the fresh ids) and what was refused, and why.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GrantImport {
    /// The grants that are now held, with their new ids, in input order.
    pub accepted: Vec<Grant>,
    /// The grants that were not held.
    pub refused: Vec<RefusedGrant>,
}

/// A seed that was refused, and why.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct RefusedGrant {
    /// The grant as the app sent it.
    pub grant: Grant,
    /// Why it was refused.
    pub reason: GrantRefusal,
}

/// Why a seeded grant was refused.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GrantRefusal {
    /// Once or Turn (never seeded), or Always where Session is expected and the reverse.
    Scope,
    /// The owning policy's `accept_grant` refused it (for fs: an ineligible dir, D248).
    NotEligible,
    /// An `agent/toolkit` key for an unregistered toolkit, or an `agent/tool` key in the wrong form.
    UnknownSubject,
    /// The same key and action is already seeded.
    Duplicate,
    /// Past the scope's cap.
    OverCap,
}

/// Where Always grants are held (S-M6, D269).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StandingGrants {
    /// One standing set for the `Agent`: an Always grant covers every session of this agent (the default).
    #[default]
    Shared,
    /// An Always grant is held in the approving `Session` object's set only, and still goes to the sink as
    /// Always. For a server that runs one `Agent` for many users; the app seeds each user's grants per session.
    PerSession,
}

/// The agent's grant state: the standing set, the sink, the mode, the registered toolkit names that `agent`
/// keys are checked against, and the id counter. One per `Agent`; every grant method on `Agent` and
/// `AgentBuilder` delegates here (P-SEC-H1). `Debug` shows counts only, never a key, a label or an id.
pub(crate) struct GrantState {
    standing: Mutex<Arc<[Grant]>>,
    import: GrantImport,
    sink: Option<Arc<dyn GrantSink>>,
    mode: StandingGrants,
    registered: Vec<ToolkitName>,
    next_id: AtomicU64,
}

impl fmt::Debug for GrantState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GrantState")
            .field("standing", &self.standing_grants().len())
            .field("sink", &self.sink.is_some())
            .field("mode", &self.mode)
            .finish_non_exhaustive()
    }
}

impl GrantState {
    /// The state after `import_standing`: `standing` and `import` are its result.
    pub(crate) fn new(
        sink: Option<Arc<dyn GrantSink>>,
        mode: StandingGrants,
        standing: Vec<Grant>,
        import: GrantImport,
        registered: Vec<ToolkitName>,
    ) -> Self {
        Self {
            standing: Mutex::new(Arc::from(standing)),
            import,
            sink,
            mode,
            registered,
            next_id: AtomicU64::new(1),
        }
    }

    /// A fresh id. Ids are never reused within the process (D247).
    pub(crate) fn next_id(&self) -> GrantId {
        GrantId::new(self.next_id.fetch_add(1, Ordering::Relaxed))
    }

    /// The live standing grants, oldest first.
    pub(crate) fn standing_grants(&self) -> Vec<Grant> {
        self.standing
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .to_vec()
    }

    /// What `AgentBuilder::grants` imported at build.
    pub(crate) fn standing_import(&self) -> &GrantImport {
        &self.import
    }

    /// The sink, when the app set one.
    pub(crate) fn sink(&self) -> Option<&Arc<dyn GrantSink>> {
        self.sink.as_ref()
    }

    /// Where Always grants are held.
    pub(crate) fn mode(&self) -> StandingGrants {
        self.mode
    }

    /// The toolkit names that an `agent/toolkit` seed is checked against.
    pub(crate) fn registered(&self) -> &[ToolkitName] {
        &self.registered
    }

    /// Session-scope seeds for one `Session` object (D244). Validated like the standing seeds.
    pub(crate) fn import_session<C>(
        &self,
        policy: &Arc<dyn ToolPolicy<C>>,
        session: &Session,
        grants: Vec<Grant>,
    ) -> GrantImport {
        // STUB(0008): AP1 writes the validation and the set. Fail closed: every seed is refused.
        let _ = (policy, session);
        refuse_all(grants)
    }

    /// Removes one standing grant at once, then awaits the sink's `revoke` under `sink_timeout`.
    pub(crate) async fn revoke_standing(&self, id: GrantId) -> Result<bool, GrantSinkError> {
        // STUB(0008): AP1 writes the removal and the sink call. Fail closed: no such live grant.
        let _ = id;
        Ok(false)
    }

    /// Removes one Session grant of `session` at once, then awaits the sink's `revoke`.
    pub(crate) async fn revoke_session_grant(
        &self,
        session: &Session,
        id: GrantId,
    ) -> Result<bool, GrantSinkError> {
        // STUB(0008): AP1 writes the removal and the sink call. Fail closed: no such live grant.
        let _ = (session, id);
        Ok(false)
    }

    /// Removes every Session grant of `session` and returns how many there were.
    pub(crate) async fn clear_session_grants(
        &self,
        session: &Session,
    ) -> Result<usize, GrantSinkError> {
        // STUB(0008): AP1 writes the removal and the sink calls. Fail closed: nothing was held.
        let _ = session;
        Ok(0)
    }

    /// A sessionless run's seeds (`TurnInput::with_grants`), held for this run only.
    pub(crate) fn import_turn<C>(
        &self,
        policy: &Arc<dyn ToolPolicy<C>>,
        grants: Vec<Grant>,
    ) -> GrantImport {
        // STUB(0008): AP1 writes the validation and the set. Fail closed: every seed is refused.
        let _ = policy;
        refuse_all(grants)
    }
}

/// Validates the standing seeds from `AgentBuilder::grants` at `build()` (never a build error). Returns the
/// grants to hold, with their fresh ids, and the import report.
pub(crate) fn import_standing<C>(
    policy: &Arc<dyn ToolPolicy<C>>,
    registered: &[ToolkitName],
    seeds: Vec<Grant>,
) -> (Vec<Grant>, GrantImport) {
    // STUB(0008): AP1 writes the validation. Fail closed: every seed is refused and nothing is held.
    let _ = (policy, registered);
    (Vec::new(), refuse_all(seeds))
}

/// An import that refused every seed and holds nothing.
fn refuse_all(seeds: Vec<Grant>) -> GrantImport {
    GrantImport {
        accepted: Vec::new(),
        refused: seeds
            .into_iter()
            .map(|grant| RefusedGrant {
                grant,
                reason: GrantRefusal::NotEligible,
            })
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    mod rows {
        use super::*;

        #[test]
        fn g06_stub_imports_refuse_everything() {
            let policy: Arc<dyn ToolPolicy<()>> = Arc::new(crate::policy::AllowAll);
            let key = GrantKey::new("fs", "dir", "/a").unwrap();
            let seed = Grant::seed(
                key,
                SubjectAction::Read,
                GrantScope::Session,
                "p",
                SubjectKind::Path,
            );
            let (held, import) = import_standing(&policy, &[], vec![seed.clone()]);
            assert!(held.is_empty() && import.accepted.is_empty());
            assert_eq!(import.refused.len(), 1);
            let state = GrantState::new(None, StandingGrants::default(), held, import, Vec::new());
            let session = Session::transient();
            assert!(
                state
                    .import_session(&policy, &session, vec![seed.clone()])
                    .accepted
                    .is_empty()
            );
            assert!(state.import_turn(&policy, vec![seed]).accepted.is_empty());
            assert!(state.standing_grants().is_empty());
            assert_eq!(state.next_id(), GrantId::new(1));
            assert_eq!(state.next_id(), GrantId::new(2));
            assert!(format!("{state:?}").contains("GrantState"));
        }

        #[test]
        fn g07_sink_error_is_capped() {
            let error = GrantSinkError::new(&"x".repeat(1000));
            assert!(error.reason().len() <= 256);
            let sink: Arc<dyn GrantSink> = Arc::new(NoSink);
            let key = GrantKey::new("fs", "dir", "/a").unwrap();
            let grant = Grant::seed(
                key,
                SubjectAction::Read,
                GrantScope::Session,
                "p",
                SubjectKind::Path,
            );
            let cx = SinkContext::new(None, None);
            assert!(cx.session().is_none() && cx.turn().is_none());
            let done = futures_util::FutureExt::now_or_never(sink.revoke(&grant, &cx));
            assert_eq!(done, Some(Ok(())));
        }

        struct NoSink;
        impl GrantSink for NoSink {
            fn save<'a>(
                &'a self,
                _: &'a Grant,
                _: &'a SinkContext,
            ) -> BoxFuture<'a, Result<(), GrantSinkError>> {
                Box::pin(async { Ok(()) })
            }
        }

        #[test]
        fn g01_scope_labels_are_fixed() {
            let labels: Vec<&str> = [
                GrantScope::Once,
                GrantScope::Turn,
                GrantScope::Session,
                GrantScope::Always,
            ]
            .into_iter()
            .map(GrantScope::label)
            .collect();
            assert_eq!(
                labels,
                [
                    "This call",
                    "Rest of this turn",
                    "This session",
                    "Always (saved)"
                ]
            );
        }

        #[test]
        fn g02_key_rules() {
            assert!(GrantKey::new("fs", "dir", "/a").is_ok());
            assert!(GrantKey::new("mcp:github", "tool", "x").is_ok());
            assert!(GrantKey::new("agent", "tool", "x").is_err());
            assert!(GrantKey::new("Fs", "dir", "/a").is_err());
            assert!(GrantKey::new("fs", "d:ir", "/a").is_err());
            assert!(GrantKey::new("fs", "dir", "").is_err());
            assert!(GrantKey::new("fs", "dir", "a\u{200B}b").is_err());
            assert!(GrantKey::new("fs", "dir", &"x".repeat(1025)).is_err());
            assert!(GrantKey::new("fs", "dir", &"x".repeat(1024)).is_ok());
        }

        #[test]
        fn g03_agent_keys_round_trip_through_serde() {
            let name = ToolkitName::new("shell").unwrap();
            let key = GrantKey::toolkit(&name);
            assert_eq!(
                (key.owner(), key.kind(), key.value()),
                ("agent", "toolkit", "shell")
            );
            let json = serde_json::to_string(&key).unwrap();
            assert_eq!(serde_json::from_str::<GrantKey>(&json).unwrap(), key);
            assert!(
                serde_json::from_str::<GrantKey>(r#"{"owner":"Bad","kind":"k","value":"v"}"#)
                    .is_err()
            );
        }

        #[test]
        fn g04_seed_and_round_trip() {
            let key = GrantKey::new("fs", "dir", "/srv/p").unwrap();
            let grant = Grant::seed(
                key,
                SubjectAction::Read,
                GrantScope::Session,
                "a\nb",
                SubjectKind::Path,
            );
            assert_eq!(grant.label(), "a\\u{000A}b");
            assert_eq!(grant.tool(), "");
            assert_eq!(grant.id(), GrantId::new(0));
            let json = serde_json::to_string(&grant).unwrap();
            assert_eq!(serde_json::from_str::<Grant>(&json).unwrap(), grant);
            let bad = json.replace("a\\\\u{000A}b", "");
            assert!(serde_json::from_str::<Grant>(&bad).is_err());
        }

        #[test]
        fn g05_view_is_empty_by_default_and_find_fails_closed() {
            let view = GrantsView::default();
            assert_eq!(view.iter().count(), 0);
            let key = GrantKey::new("fs", "dir", "/a").unwrap();
            let grant = Grant::seed(
                key.clone(),
                SubjectAction::Read,
                GrantScope::Session,
                "p",
                SubjectKind::Path,
            );
            let view = GrantsView::from_grants(Arc::from(vec![grant]));
            assert_eq!(view.iter().count(), 1);
            assert_eq!(view.owned_by("fs").count(), 1);
            assert_eq!(view.owned_by("other").count(), 0);
            assert!(view.find(&key, SubjectAction::Read).is_none());
        }
    }
}
