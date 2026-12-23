//! Grants: scopes, keys, the grants themselves and the live view a policy reads (TRD 3.18.2 to 3.18.5).
//!
//! agent-core holds grants in memory and nowhere else (OD-18). This file holds the data types; the sets, the
//! seeding rules and the sink driver are written in AP1.

#![allow(dead_code)] // AP2 uses the crate-private calls that AP1 writes and tests here.

use std::fmt;
use std::panic::AssertUnwindSafe;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use futures_util::FutureExt;
use llm_discovery::CancelToken;
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

use super::detail::{
    DetailError, SubjectAction, SubjectKind, check_text, normalize_scopes, scrub_display, tidy,
};
use super::{ApprovalConfig, ToolPolicy};
use crate::ids::{BoxFuture, SessionId, Timestamp, ToolkitName, TurnId};
use crate::redact::Redactor;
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
#[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(try_from = "GrantKeyWire")]
pub struct GrantKey {
    owner: String,
    kind: String,
    value: String,
}

impl fmt::Debug for GrantKey {
    /// The value (a path, a host, a tool) is left out, so a logged key does not leak it.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GrantKey")
            .field("owner", &self.owner)
            .field("kind", &self.kind)
            .finish_non_exhaustive()
    }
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
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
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

impl fmt::Debug for Grant {
    /// No key value, no label and no tool: only what says what sort of grant it is.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Grant")
            .field("id", &self.id)
            .field("key", &self.key)
            .field("action", &self.action)
            .field("scope", &self.scope)
            .finish_non_exhaustive()
    }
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

    /// The same grant as the library holds it after an import: a fresh id and time (D247), whatever the app sent,
    /// and an empty `tool`, so a seeded grant never satisfies the D219 floor for a policy's `Granted`.
    pub(crate) fn into_held(mut self, id: GrantId, at_ms: u64) -> Self {
        self.id = id;
        self.at_ms = at_ms;
        self.tool = String::new();
        self
    }

    /// A copy for an event with the label scrubbed and tidied again. The key, the tool and the id stay: the key
    /// is never scrubbed (P-SEC-H4), and the label held in memory keeps its raw form.
    pub(crate) fn scrubbed(&self, redactor: &Redactor) -> Self {
        let mut copy = self.clone();
        let (label, _) = scrub_display(redactor, &self.label, MAX_LABEL_BYTES);
        copy.label = if label.is_empty() {
            "?".to_owned()
        } else {
            label
        };
        copy
    }

    /// The same grant under another scope (the Always to Session fallback of D216).
    pub(crate) fn with_scope(mut self, scope: GrantScope) -> Self {
        self.scope = scope;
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
#[derive(Clone, Default)]
pub struct GrantsView {
    grants: Arc<[Grant]>,
}

impl fmt::Debug for GrantsView {
    /// A count only.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GrantsView")
            .field("grants", &self.grants.len())
            .finish()
    }
}

impl GrantsView {
    /// A view over `grants`, oldest first.
    pub(crate) fn from_grants(grants: Arc<[Grant]>) -> Self {
        // A view never holds a Once grant, whichever way it was built, so `get`, `iter` and `find` agree (F4).
        if grants.iter().any(|g| g.scope == GrantScope::Once) {
            return Self {
                grants: grants
                    .iter()
                    .filter(|g| g.scope != GrantScope::Once)
                    .cloned()
                    .collect(),
            };
        }
        Self { grants }
    }

    /// A view over several sets, in order: the standing set, then the session's, then the turn's. A grant is
    /// listed once even when two sets hold it. A Once grant is never listed (F4).
    pub(crate) fn from_parts(parts: &[Arc<[Grant]>]) -> Self {
        let mut all: Vec<Grant> = Vec::new();
        for part in parts {
            for grant in part.iter() {
                if grant.scope != GrantScope::Once && all.iter().all(|g| g.id != grant.id) {
                    all.push(grant.clone());
                }
            }
        }
        Self {
            grants: Arc::from(all),
        }
    }

    /// The grant with this id, when it is in the view.
    pub(crate) fn get(&self, id: GrantId) -> Option<&Grant> {
        self.grants.iter().find(|g| g.id == id)
    }

    /// Whether a grant with this id **and** this key is live in the view: the check that a policy's
    /// `Verdict::granted` must pass at admission (D222, D247). A Once grant is never in a view.
    pub(crate) fn is_live(&self, id: GrantId, key: &GrantKey) -> bool {
        self.get(id).is_some_and(|g| g.key == *key)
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
        // The widest scope wins; among equals the newest does (the view is oldest first).
        self.grants
            .iter()
            .filter(|g| g.key == *key && g.action.covers(action) && g.scope != GrantScope::Once)
            .max_by_key(|g| g.scope)
    }
}

/// Why a grant could not be saved or removed at the app's store. The reason is sanitized and capped at 256 bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GrantSinkError {
    reason: String,
    removing: bool,
}

impl fmt::Display for GrantSinkError {
    /// Names the operation: "saved" for a save, "removed" when the library was removing a grant.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let what = if self.removing { "removed" } else { "saved" };
        write!(f, "the grant could not be {what}: {}", self.reason)
    }
}

impl std::error::Error for GrantSinkError {}

impl GrantSinkError {
    /// A failure with `reason`, sanitized and capped at 256 bytes.
    #[must_use]
    pub fn new(reason: &str) -> Self {
        let (clean, _) = tidy(reason, MAX_SINK_REASON_BYTES);
        Self {
            reason: clean,
            removing: false,
        }
    }

    /// The same failure, reported for a removal (a revoke or a clear).
    pub(crate) fn while_removing(mut self) -> Self {
        self.removing = true;
        self
    }

    /// The sanitized reason, for a warning.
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
    /// The scope is not one this call takes: standing seeds are Always, a session's are Session (and Always
    /// under `PerSession`). A run's seeds (`TurnInput::with_grants`) take any scope.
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

impl fmt::Display for GrantRefusal {
    /// A fixed text that names the field (UX-L6). It never quotes a key or a label.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Scope => "scope: this call takes only Session or Always grants",
            Self::NotEligible => "eligibility: the policy for this key owner refused the grant",
            Self::UnknownSubject => "subject: it names a toolkit or tool this agent does not have",
            Self::Duplicate => "key: a grant with this key and action is already held",
            Self::OverCap => "cap: the set already holds the most grants of this scope",
        })
    }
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
    standing: GrantCell,
    import: GrantImport,
    sink: Option<Arc<dyn GrantSink>>,
    mode: StandingGrants,
    registered: Vec<ToolkitName>,
    limits: GrantLimits,
}

/// One live set of grants: an `Arc<[Grant]>` swap cell (D246, P-BE-H5). A mutation happens under the mutex and
/// swaps in a new slice; a reader clones the `Arc` and reads without the lock. **No guard is ever held across an
/// `.await` or a sink call**: every function below takes the guard, finishes and returns owned copies.
pub(crate) type GrantCell = Mutex<Arc<[Grant]>>;

/// The caps of the three sets and the total time of one admission's sink calls (D211, D220).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct GrantLimits {
    pub(crate) turn: usize,
    pub(crate) session: usize,
    pub(crate) standing: usize,
    pub(crate) sink_timeout: Duration,
}

impl Default for GrantLimits {
    /// The `ApprovalConfig` defaults.
    fn default() -> Self {
        let config = ApprovalConfig::default();
        Self::from_config(&config)
    }
}

impl GrantLimits {
    /// The limits an `ApprovalConfig` sets.
    pub(crate) fn from_config(config: &ApprovalConfig) -> Self {
        Self {
            turn: config.max_turn_grants as usize,
            session: config.max_session_grants as usize,
            standing: config.max_standing_grants as usize,
            sink_timeout: config.sink_timeout,
        }
    }

    /// The cap of the set that holds grants of `scope`.
    fn cap(&self, scope: GrantScope) -> usize {
        match scope {
            GrantScope::Once | GrantScope::Turn => self.turn,
            GrantScope::Session => self.session,
            GrantScope::Always => self.standing,
        }
    }
}

/// A snapshot of a cell.
pub(crate) fn cell_snapshot(cell: &GrantCell) -> Arc<[Grant]> {
    Arc::clone(&cell.lock().unwrap_or_else(PoisonError::into_inner))
}

/// What adding a grant to a set did.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Added {
    /// The grant is held; these older grants of its scope went to make room (D211), for the sink and events.
    Held(Vec<Grant>),
    /// The grant is **not** held (a cap of 0, or no place for it). The caller treats the approval as `Once`;
    /// a grant is never held wider than asked.
    NotHeld,
}

impl Added {
    /// The grants that went to make room; none when the grant is not held.
    pub(crate) fn dropped(self) -> Vec<Grant> {
        match self {
            Self::Held(dropped) => dropped,
            Self::NotHeld => Vec::new(),
        }
    }

    /// Whether the grant is held.
    pub(crate) fn is_held(&self) -> bool {
        matches!(self, Self::Held(_))
    }
}

/// Adds `grant`. A grant of the same key, action and scope that the cell already holds is **replaced** (it leaves
/// first, so the cell keeps one grant per key in a scope and a repeated approval does not push other grants out);
/// then, when the cell holds `cap` grants of the scope, the oldest of that scope goes (D211). The grants that left
/// are returned, replaced ones first, so the caller can tell the sink and the event stream. A `cap` of 0 holds
/// nothing.
pub(crate) fn cell_add(cell: &GrantCell, grant: Grant, cap: usize) -> Added {
    if cap == 0 {
        return Added::NotHeld;
    }
    let mut guard = cell.lock().unwrap_or_else(PoisonError::into_inner);
    let mut all: Vec<Grant> = guard.to_vec();
    let mut dropped = Vec::new();
    let (same, rest): (Vec<Grant>, Vec<Grant>) = all.into_iter().partition(|held| {
        held.scope == grant.scope && held.key == grant.key && held.action == grant.action
    });
    dropped.extend(same);
    all = rest;
    while all.iter().filter(|g| g.scope == grant.scope).count() >= cap {
        match all.iter().position(|g| g.scope == grant.scope) {
            Some(oldest) => dropped.push(all.remove(oldest)),
            None => break,
        }
    }
    all.push(grant);
    *guard = Arc::from(all);
    Added::Held(dropped)
}

/// Removes the grant with `id`, and returns it.
pub(crate) fn cell_remove(cell: &GrantCell, id: GrantId) -> Option<Grant> {
    let mut guard = cell.lock().unwrap_or_else(PoisonError::into_inner);
    let mut all: Vec<Grant> = guard.to_vec();
    let at = all.iter().position(|g| g.id == id)?;
    let removed = all.remove(at);
    *guard = Arc::from(all);
    Some(removed)
}

/// Removes every grant of `scope`, and returns them oldest first.
pub(crate) fn cell_take_scope(cell: &GrantCell, scope: GrantScope) -> Vec<Grant> {
    let mut guard = cell.lock().unwrap_or_else(PoisonError::into_inner);
    let (taken, kept): (Vec<Grant>, Vec<Grant>) =
        guard.iter().cloned().partition(|g| g.scope == scope);
    *guard = Arc::from(kept);
    taken
}

/// Removes every grant of the cell, and returns them oldest first.
pub(crate) fn cell_take_all(cell: &GrantCell) -> Vec<Grant> {
    let mut guard = cell.lock().unwrap_or_else(PoisonError::into_inner);
    let taken = guard.to_vec();
    *guard = Arc::from(Vec::new());
    taken
}

/// Ids are process-wide and never reused, so a grant from one agent can never be mistaken for another's (D247).
static NEXT_GRANT_ID: AtomicU64 = AtomicU64::new(1);

/// A fresh grant id.
pub(crate) fn fresh_id() -> GrantId {
    GrantId::new(NEXT_GRANT_ID.fetch_add(1, Ordering::Relaxed))
}

/// The time to stamp on a held grant.
pub(crate) fn now_ms() -> u64 {
    Timestamp::now().as_millis()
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
            limits: GrantLimits::default(),
        }
    }

    /// The caps and the sink budget from the agent's `ApprovalConfig`. `AgentBuilder::build` calls it (AP2).
    #[must_use]
    pub(crate) fn with_limits(mut self, limits: GrantLimits) -> Self {
        self.limits = limits;
        self
    }

    /// The caps and the sink budget.
    pub(crate) fn limits(&self) -> GrantLimits {
        self.limits
    }

    /// Removes one standing grant from memory at once and returns it; the caller tells the sink (a re-key).
    pub(crate) fn remove_standing_now(&self, id: GrantId) -> Option<Grant> {
        cell_remove(&self.standing, id)
    }

    /// The live standing grants, oldest first.
    pub(crate) fn standing_grants(&self) -> Vec<Grant> {
        cell_snapshot(&self.standing).to_vec()
    }

    /// A snapshot of the standing set.
    pub(crate) fn standing_snapshot(&self) -> Arc<[Grant]> {
        cell_snapshot(&self.standing)
    }

    /// The grants a policy sees right now: the standing set, the session's set and the turn's set, read live
    /// (D246). `session` and `turn` are `None` for a sessionless run or a turn without a cell.
    pub(crate) fn live_view(
        &self,
        session: Option<&Session>,
        turn: Option<&GrantCell>,
    ) -> GrantsView {
        let mut parts = vec![cell_snapshot(&self.standing)];
        if let Some(session) = session {
            parts.push(cell_snapshot(session.grants_cell()));
        }
        if let Some(turn) = turn {
            parts.push(cell_snapshot(turn));
        }
        GrantsView::from_parts(&parts)
    }

    /// Holds `grant` in the standing set; the grants the cap dropped come back.
    pub(crate) fn hold_standing(&self, grant: Grant) -> Added {
        cell_add(&self.standing, grant, self.limits.standing)
    }

    /// Holds `grant` in `session`'s set; the grants the cap dropped come back.
    pub(crate) fn hold_session(&self, session: &Session, grant: Grant) -> Added {
        cell_add(session.grants_cell(), grant, self.limits.session)
    }

    /// Holds `grant` in a turn's cell; the grants the cap dropped come back.
    pub(crate) fn hold_turn(&self, turn: &GrantCell, grant: Grant) -> Added {
        cell_add(turn, grant, self.limits.turn)
    }

    /// The set an Always grant is held in (D269): the agent-wide standing set under `Shared`, and under
    /// `PerSession` the session's own set. Under `PerSession` with no session an Always grant has no place
    /// and is **not held** (`Added::NotHeld`; the caller treats the approval as Once). It never joins the
    /// agent-wide set, which would carry one user's approval to every other (S-M6).
    pub(crate) fn hold_always(&self, session: Option<&Session>, grant: Grant) -> Added {
        match (self.mode, session) {
            (StandingGrants::Shared, _) => self.hold_standing(grant),
            (StandingGrants::PerSession, Some(session)) => {
                cell_add(session.grants_cell(), grant, self.limits.standing)
            }
            (StandingGrants::PerSession, None) => Added::NotHeld,
        }
    }

    /// The scopes to offer for one ask (D212, S-M3): `offered` normalised by [`normalize_scopes`], keeping only
    /// a scope that the agent can hold. `Session` needs a session and a cap over 0; `Always` needs a sink, a
    /// cap over 0 and a place to live (a session under `PerSession`); `Turn` needs a cap over 0.
    pub(crate) fn offer_scopes(
        &self,
        offered: &[GrantScope],
        any_truncated: bool,
        has_session: bool,
        max_grant_scope: GrantScope,
    ) -> Vec<GrantScope> {
        normalize_scopes(
            offered,
            any_truncated,
            max_grant_scope,
            |scope| match scope {
                GrantScope::Once => true,
                GrantScope::Turn => self.limits.turn > 0,
                GrantScope::Session => has_session && self.limits.session > 0,
                GrantScope::Always => {
                    self.sink.is_some()
                        && self.limits.standing > 0
                        && (self.mode == StandingGrants::Shared || has_session)
                }
            },
        )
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
        let scopes: &[GrantScope] = match self.mode {
            StandingGrants::PerSession => &[GrantScope::Session, GrantScope::Always],
            StandingGrants::Shared => &[GrantScope::Session],
        };
        // The duplicate and cap checks and the insert happen under one lock per seed, so two imports at once
        // (or an import and a turn's save) cannot both pass the same check.
        import_grants(
            policy,
            &self.registered,
            scopes,
            &self.limits,
            Some(session.grants_cell()),
            None,
            grants,
        )
    }

    /// A sessionless run's seeds (`TurnInput::with_grants`), validated like the others. Any scope is accepted,
    /// Once included, and each accepted grant **keeps the scope it was sent with** (the owner's decision). The
    /// grants live in the run's own cell for this run only: they are never handed to the sink and never join a
    /// session or the standing set. A Once grant is held but never appears in a `GrantsView`. The caller holds
    /// the accepted grants.
    pub(crate) fn import_turn<C>(
        &self,
        policy: &Arc<dyn ToolPolicy<C>>,
        grants: Vec<Grant>,
    ) -> GrantImport {
        // Owner decision: a run's seeds may have ANY scope, Once included, and keep it as given. Nothing is
        // filtered by scope; eligibility and the other checks still apply.
        const ANY: [GrantScope; 4] = [
            GrantScope::Once,
            GrantScope::Turn,
            GrantScope::Session,
            GrantScope::Always,
        ];
        // The accepted grants are for this run only: the caller keeps them in the run's own cell, never in the
        // standing or a session set, and they are never handed to the sink.
        import_grants(
            policy,
            &self.registered,
            &ANY,
            &self.limits,
            None,
            None,
            grants,
        )
    }

    /// Saves a Session or Always `grant` with the app's sink, and says how it must be held (D216, research 5).
    ///
    /// - A grant of another scope (Once, Turn) has no sink call and is held as it is.
    /// - On success the grant is held as it is, `saved`.
    /// - On a failure (an `Err`, a timeout, a panic or a cancel), an Always grant is held as **Session** (or as
    ///   Turn when `has_session` is false) and a Session grant stays Session; either way `saved` is false and the
    ///   error comes back for `Warning::GrantNotSaved`. The call is never denied for it.
    /// - Without a sink nothing goes out: a Session grant is held, `saved` true (nothing failed); an Always
    ///   grant (which is not offered without a sink) is narrowed like a failure.
    ///
    /// The sink runs with no guard held, from this copy of the grant.
    pub(crate) async fn save_grant(
        &self,
        grant: Grant,
        has_session: bool,
        cx: &SinkContext,
        budget: &SinkBudget,
        cancel: Option<&CancelToken>,
    ) -> SaveOutcome {
        // A grant with no place to live is narrowed BEFORE any sink call, so the app never stores it (F2): a
        // Session grant with no session, and an Always grant under `PerSession` with no session (it has no set
        // and would otherwise be saved, then read back as a seed for another user). Both are held as Turn.
        let homeless = match grant.scope {
            GrantScope::Session => !has_session,
            GrantScope::Always => self.mode == StandingGrants::PerSession && !has_session,
            GrantScope::Once | GrantScope::Turn => false,
        };
        let grant = if homeless {
            grant.with_scope(GrantScope::Turn)
        } else {
            grant
        };
        if !matches!(grant.scope, GrantScope::Session | GrantScope::Always) {
            return SaveOutcome {
                grant,
                saved: true,
                error: None,
            };
        }
        let result = match &self.sink {
            Some(sink) => drive(sink.as_ref(), SinkCall::Save, &grant, cx, budget, cancel).await,
            None if grant.scope == GrantScope::Always => {
                Err(GrantSinkError::new("no sink is set for an Always grant"))
            }
            None => Ok(()),
        };
        match result {
            Ok(()) => SaveOutcome {
                grant,
                saved: true,
                error: None,
            },
            Err(error) => {
                let narrowed = match (grant.scope, has_session) {
                    (GrantScope::Always, false) => GrantScope::Turn,
                    (GrantScope::Always, true) => GrantScope::Session,
                    (GrantScope::Session, false) => GrantScope::Turn,
                    (scope, _) => scope,
                };
                SaveOutcome {
                    grant: grant.with_scope(narrowed),
                    saved: false,
                    error: Some(error),
                }
            }
        }
    }

    /// Tells the sink that a Session or Always `grant` was removed (a revoke, a cap, a re-key). No sink, or a
    /// grant of another scope, is `Ok`. The grant is already gone from memory when this runs.
    pub(crate) async fn unsave_grant(
        &self,
        grant: &Grant,
        cx: &SinkContext,
        budget: &SinkBudget,
        cancel: Option<&CancelToken>,
    ) -> Result<(), GrantSinkError> {
        let Some(sink) = &self.sink else {
            return Ok(());
        };
        if !matches!(grant.scope, GrantScope::Session | GrantScope::Always) {
            return Ok(());
        }
        drive(sink.as_ref(), SinkCall::Revoke, grant, cx, budget, cancel).await
    }

    /// Removes one standing grant at once, then awaits the sink's `revoke` under `sink_timeout`. `Ok(false)`:
    /// no such live grant. The grant is gone from memory whatever the sink answers.
    pub(crate) async fn revoke_standing(&self, id: GrantId) -> Result<bool, GrantSinkError> {
        let Some(grant) = cell_remove(&self.standing, id) else {
            return Ok(false);
        };
        let cx = SinkContext::new(None, None);
        let budget = SinkBudget::new(self.limits.sink_timeout);
        self.unsave_grant(&grant, &cx, &budget, None)
            .await
            .map(|()| true)
    }

    /// Removes one grant of `session`'s set at once (a Session grant, or an Always one under `PerSession`), then
    /// awaits the sink's `revoke`. `Ok(false)`: no such live grant.
    pub(crate) async fn revoke_session_grant(
        &self,
        session: &Session,
        id: GrantId,
    ) -> Result<bool, GrantSinkError> {
        let Some(grant) = cell_remove(session.grants_cell(), id) else {
            return Ok(false);
        };
        let cx = SinkContext::new(Some(session.id().clone()), None);
        let budget = SinkBudget::new(self.limits.sink_timeout);
        self.unsave_grant(&grant, &cx, &budget, None)
            .await
            .map(|()| true)
    }

    /// Removes every grant held in `session`'s own set at once (Session scope, and Always under `PerSession`),
    /// then tells the sink about each under one total budget, and returns how many there were. The first sink
    /// error is returned after every grant was tried.
    pub(crate) async fn clear_session_grants(
        &self,
        session: &Session,
    ) -> Result<usize, GrantSinkError> {
        let taken = cell_take_all(session.grants_cell());
        let cx = SinkContext::new(Some(session.id().clone()), None);
        let budget = SinkBudget::new(self.limits.sink_timeout);
        let mut first_error = None;
        for grant in &taken {
            if let Err(error) = self.unsave_grant(grant, &cx, &budget, None).await {
                first_error.get_or_insert(error);
            }
        }
        match first_error {
            Some(error) => Err(error),
            None => Ok(taken.len()),
        }
    }
}

/// The total time that one admission's sink calls may take (BE-M7). Every call of the admission draws on the
/// same deadline, so a slow sink cannot hold the turn for `calls x timeout`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SinkBudget {
    deadline: tokio::time::Instant,
}

impl SinkBudget {
    /// A budget of `total`, starting now.
    pub(crate) fn new(total: Duration) -> Self {
        Self {
            deadline: tokio::time::Instant::now() + total,
        }
    }
}

/// How a saved grant must be held.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SaveOutcome {
    /// The grant to hold, narrowed when the save failed.
    pub(crate) grant: Grant,
    /// Whether the app's sink took it (or no sink call was needed).
    pub(crate) saved: bool,
    /// Why the save failed, for `Warning::GrantNotSaved`.
    pub(crate) error: Option<GrantSinkError>,
}

/// Which sink method to call.
#[derive(Debug, Clone, Copy)]
enum SinkCall {
    Save,
    Revoke,
}

/// One sink call, under the shared deadline, the cancel token and `catch_unwind`. An error, a timeout, a cancel
/// and a panic all come back as a `GrantSinkError` with a fixed text, never the sink's own panic message.
async fn drive(
    sink: &dyn GrantSink,
    call: SinkCall,
    grant: &Grant,
    cx: &SinkContext,
    budget: &SinkBudget,
    cancel: Option<&CancelToken>,
) -> Result<(), GrantSinkError> {
    drive_call(sink, call, grant, cx, budget, cancel)
        .await
        .map_err(|error| match call {
            SinkCall::Save => error,
            SinkCall::Revoke => error.while_removing(),
        })
}

async fn drive_call(
    sink: &dyn GrantSink,
    call: SinkCall,
    grant: &Grant,
    cx: &SinkContext,
    budget: &SinkBudget,
    cancel: Option<&CancelToken>,
) -> Result<(), GrantSinkError> {
    let work = async {
        match call {
            SinkCall::Save => sink.save(grant, cx).await,
            SinkCall::Revoke => sink.revoke(grant, cx).await,
        }
    };
    let guarded = tokio::time::timeout_at(budget.deadline, AssertUnwindSafe(work).catch_unwind());
    let outcome = match cancel {
        Some(token) => tokio::select! {
            outcome = guarded => outcome,
            () = token.cancelled() => return Err(GrantSinkError::new("the turn was cancelled")),
        },
        None => guarded.await,
    };
    match outcome {
        Ok(Ok(result)) => result,
        Ok(Err(_panic)) => Err(GrantSinkError::new("the sink panicked")),
        Err(_elapsed) => Err(GrantSinkError::new("the sink did not answer in time")),
    }
}

/// Validates the standing seeds from `AgentBuilder::grants` at `build()` (never a build error), against the
/// final policy and the registered toolkit names. Returns the grants to hold, with their fresh ids, and the
/// import report. Only `Always` is accepted here.
pub(crate) fn import_standing<C>(
    policy: &Arc<dyn ToolPolicy<C>>,
    registered: &[ToolkitName],
    seeds: Vec<Grant>,
) -> (Vec<Grant>, GrantImport) {
    import_standing_with(policy, registered, seeds, &GrantLimits::default())
}

/// [`import_standing`] with the caps of the agent's `ApprovalConfig`.
pub(crate) fn import_standing_with<C>(
    policy: &Arc<dyn ToolPolicy<C>>,
    registered: &[ToolkitName],
    seeds: Vec<Grant>,
    limits: &GrantLimits,
) -> (Vec<Grant>, GrantImport) {
    let import = import_grants(
        policy,
        registered,
        &[GrantScope::Always],
        limits,
        None,
        None,
        seeds,
    );
    (import.accepted.clone(), import)
}

/// The one validation of every seed (S-H3, D244), in order, for each grant:
///
/// 1. the scope is one of `scopes`;
/// 2. the owner: `agent` keys are checked by the library itself (a toolkit must be registered, a tool key must
///    have the D219 form); every other owner by the policy's `accept_grant`;
/// 3. the key and action are not already held, and the set is not past its cap. With a `cell` (a session's
///    set) this check and the insert happen under one lock per seed, so concurrent imports cannot both pass
///    it. A seed over the cap is refused; nothing already held is dropped.
///
/// `hold_as`, when set, is the scope the accepted grants are held under instead of the one they were sent
/// with. No caller sets it now: every import keeps the scope as given.
/// The strict D211 rules (key, label) hold by construction: a `Grant` is built or decoded through them. Each
/// accepted grant gets a fresh id, a time and an empty `tool`; whatever the app sent is ignored (D247).
fn import_grants<C>(
    policy: &Arc<dyn ToolPolicy<C>>,
    registered: &[ToolkitName],
    scopes: &[GrantScope],
    limits: &GrantLimits,
    cell: Option<&GrantCell>,
    hold_as: Option<GrantScope>,
    seeds: Vec<Grant>,
) -> GrantImport {
    let mut import = GrantImport::default();
    for seed in seeds {
        let outcome = check_seed(policy, registered, scopes, &seed).and_then(|()| {
            let mut held = seed.clone().into_held(fresh_id(), now_ms());
            if let Some(scope) = hold_as {
                held = held.with_scope(scope);
            }
            match cell {
                Some(cell) => admit_into(cell, held, limits),
                None => admit_local(&import.accepted, held, limits),
            }
        });
        match outcome {
            Ok(held) => import.accepted.push(held),
            Err(reason) => import.refused.push(RefusedGrant {
                grant: seed,
                reason,
            }),
        }
    }
    import
}

/// Whether `held` repeats a key and action in `set`, or would pass the cap of its scope.
fn conflict(set: &[Grant], held: &Grant, limits: &GrantLimits) -> Option<GrantRefusal> {
    if set
        .iter()
        .any(|g| g.key == held.key && g.action == held.action)
    {
        return Some(GrantRefusal::Duplicate);
    }
    // Once and Turn share the turn's cap (a run's seeds keep their scope, and live in one cell).
    let class = |scope: GrantScope| match scope {
        GrantScope::Once | GrantScope::Turn => 0u8,
        GrantScope::Session => 1,
        GrantScope::Always => 2,
    };
    if set
        .iter()
        .filter(|g| class(g.scope) == class(held.scope))
        .count()
        >= limits.cap(held.scope)
    {
        return Some(GrantRefusal::OverCap);
    }
    None
}

/// The duplicate and cap check and the insert, under the cell's one lock. Only sync code runs under it.
fn admit_into(cell: &GrantCell, held: Grant, limits: &GrantLimits) -> Result<Grant, GrantRefusal> {
    let mut guard = cell.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(refusal) = conflict(&guard, &held, limits) {
        return Err(refusal);
    }
    let mut all: Vec<Grant> = guard.to_vec();
    all.push(held.clone());
    *guard = Arc::from(all);
    Ok(held)
}

/// The same check against the grants accepted so far in a local import (no shared set to lock).
fn admit_local(
    accepted: &[Grant],
    held: Grant,
    limits: &GrantLimits,
) -> Result<Grant, GrantRefusal> {
    match conflict(accepted, &held, limits) {
        Some(refusal) => Err(refusal),
        None => Ok(held),
    }
}

/// The checks that need no set: the scope and the owner. A policy that panics in `accept_grant` refuses the
/// seed (L4); the panic is not carried further.
fn check_seed<C>(
    policy: &Arc<dyn ToolPolicy<C>>,
    registered: &[ToolkitName],
    scopes: &[GrantScope],
    seed: &Grant,
) -> Result<(), GrantRefusal> {
    if !scopes.contains(&seed.scope) {
        return Err(GrantRefusal::Scope);
    }
    if seed.key.owner == AGENT_OWNER {
        return check_agent_key(seed, registered);
    }
    let accepted = std::panic::catch_unwind(AssertUnwindSafe(|| policy.accept_grant(seed)));
    if accepted.unwrap_or(false) {
        Ok(())
    } else {
        Err(GrantRefusal::NotEligible)
    }
}

/// The library's own keys (S-H1, D219): `agent/toolkit/<name>` must name a registered toolkit and be a
/// `Toolkit` subject, and `agent/tool/<value>` must have the form of [`tool_key_value`] and be a `Tool`
/// subject. Both have the action `Other`, as the library builds them (S-M3). Anything else is unknown.
fn check_agent_key(seed: &Grant, registered: &[ToolkitName]) -> Result<(), GrantRefusal> {
    let key = &seed.key;
    let ok = seed.action == SubjectAction::Other
        && match key.kind.as_str() {
            "toolkit" => {
                seed.kind == SubjectKind::Toolkit
                    && registered.iter().any(|name| name.as_str() == key.value)
            }
            "tool" => {
                matches!(seed.kind, SubjectKind::Tool { .. }) && is_tool_key_value(&key.value)
            }
            _ => false,
        };
    if ok {
        Ok(())
    } else {
        Err(GrantRefusal::UnknownSubject)
    }
}

/// `[A-Za-z0-9_-]{1,64}`.
fn is_name_part(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 64
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// 32 lowercase hex characters: 128 bits of a SHA-256. All zeros is refused: no real definition has it, and as
/// a key it would be shared by every definition of a tool (OD-17).
fn is_digest(s: &str) -> bool {
    s.len() == DIGEST_HEX_LEN
        && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        && s.bytes().any(|b| b != b'0')
}

/// Whether `value` has one of the three forms of an `agent/tool` key value (D219, D252): `<tool>`,
/// `<prefix>/<tool>`, or `<source>/<tool>#<digest>`. Every part is in the `ToolName` charset, so none holds
/// `/` or `#`, and the value is unambiguous (BE-L6).
pub(crate) fn is_tool_key_value(value: &str) -> bool {
    let (path, digest) = match value.split_once('#') {
        Some((path, digest)) => (path, Some(digest)),
        None => (value, None),
    };
    let parts: Vec<&str> = path.split('/').collect();
    match (parts.as_slice(), digest) {
        ([tool], None) => is_name_part(tool),
        ([source, tool], None) => is_name_part(source) && is_name_part(tool),
        ([source, tool], Some(digest)) => {
            is_name_part(source) && is_name_part(tool) && is_digest(digest)
        }
        _ => false,
    }
}

/// The key value of a tool (D219, D252): `<tool>` for a local tool, `<prefix>/<tool>` for a trusted
/// `ToolSource`, and `<source>/<tool>#<digest>` for an untrusted one, whose [`Digest`] is required by type.
///
/// An untrusted tool that has no digest, or no source, gets a value ending `#unhashed`. `is_tool_key_value`
/// refuses that form, so no held or seeded grant can ever equal it: it can never match the trusted or the local
/// grant of the same name, and the subject that carries it is offered Once only (see [`ToolTrust::grantable`]).
pub(crate) fn tool_key_value(source: Option<&str>, tool: &str, trust: &ToolTrust) -> String {
    // Both parts are `ToolName`s, so neither holds `/` or `#`: that is what keeps the value unambiguous (BE-L6).
    debug_assert!(
        is_name_part(tool) && source.is_none_or(is_name_part),
        "a tool key value is built from ToolName parts"
    );
    match (source, trust) {
        (Some(source), ToolTrust::Trusted) => format!("{source}/{tool}"),
        (None, ToolTrust::Trusted) => tool.to_owned(),
        (Some(source), ToolTrust::Untrusted(digest)) => {
            format!("{source}/{tool}#{}", digest.as_str())
        }
        (Some(source), ToolTrust::UntrustedUnhashed) => format!("{source}/{tool}#unhashed"),
        // an untrusted tool with no source has nowhere to be pinned: unhashed, never the local form
        (None, ToolTrust::Untrusted(_) | ToolTrust::UntrustedUnhashed) => {
            format!("{tool}#unhashed")
        }
    }
}

/// How far a tool's source is trusted, as the key and the subject need to know (OD-17, D252).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ToolTrust {
    /// A local tool or a trusted source: the key is `<tool>` or `<prefix>/<tool>`.
    Trusted,
    /// An untrusted source whose definition was hashed: the key carries the digest, so a changed definition is
    /// a new key and an old grant does not match it.
    Untrusted(Digest),
    /// An untrusted source whose definition could not be hashed. The subject is offered **Once only**: no key
    /// of this form is ever saved, so one approval cannot cover a later, different definition.
    UntrustedUnhashed,
}

impl ToolTrust {
    /// Whether a grant may cover this tool at all. `false` for an unhashed untrusted tool, and for an untrusted
    /// tool with no source: the floor lookup skips every grant for them, and the ask offers Once only.
    pub(crate) fn grantable(&self, source: Option<&str>) -> bool {
        match self {
            Self::Trusted => true,
            Self::Untrusted(_) => source.is_some(),
            Self::UntrustedUnhashed => false,
        }
    }
}

/// The first 128 bits of the SHA-256 of an untrusted tool's definition, as 32 lowercase hex characters. A
/// `Digest` cannot be all zeros: that value would be one key shared by every definition (OD-17).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Digest(String);

impl Digest {
    /// The digest of a definition (see [`definition_digest`]).
    pub(crate) fn of(name: &str, description: &str, parameters: &serde_json::Value) -> Self {
        let digest = definition_digest(name, description, parameters);
        // A SHA-256 of a definition is never all zeros; `is_digest` refuses that form as a key (OD-17).
        debug_assert!(is_digest(&digest), "a definition digest is never all zeros");
        Self(digest)
    }

    /// A digest read back from text, when it has the form of one.
    pub(crate) fn parse(text: &str) -> Option<Self> {
        is_digest(text).then(|| Self(text.to_owned()))
    }

    /// The 32 hex characters.
    pub(crate) fn as_str(&self) -> &str {
        &self.0
    }
}

/// The library's own subject for a tool that the D78/D80 floor lifted to an ask (D219, Y24): kind `Tool`, the
/// label `<source>/<tool>` or `<tool>`, the action `Other`, the `agent/tool/<value>` key, and `untrusted` set
/// when the source is. The label goes through the same escape and cap as any other. An untrusted tool with no
/// digest is marked truncated, so it is offered Once only.
pub(crate) fn floor_subject(
    source: Option<&str>,
    tool: &str,
    trust: &ToolTrust,
) -> super::detail::Subject {
    let key = GrantKey::agent("tool", &tool_key_value(source, tool, trust));
    let mut subject = super::detail::Subject::tool(source, tool, SubjectAction::Other, key);
    subject.set_untrusted(*trust != ToolTrust::Trusted);
    if !trust.grantable(source) {
        subject.set_truncated();
    }
    subject
}

/// The hex length of a definition digest: 128 bits.
const DIGEST_HEX_LEN: usize = 32;

/// The digest of an untrusted tool's definition (OD-17, D252): the first 32 lowercase hex characters of a
/// SHA-256 over the `name`, the `description` and the canonical `parameters`, each prefixed with its length as a
/// `u64` little-endian. A server that changes any of them gets another key, so an old grant no longer matches.
pub(crate) fn definition_digest(
    name: &str,
    description: &str,
    parameters: &serde_json::Value,
) -> String {
    let mut canonical = Vec::new();
    write_canonical(parameters, &mut canonical);
    let mut hasher = Sha256::new();
    for part in [name.as_bytes(), description.as_bytes(), &canonical] {
        hasher.update((part.len() as u64).to_le_bytes());
        hasher.update(part);
    }
    let sum = hasher.finalize();
    let mut hex = String::with_capacity(DIGEST_HEX_LEN);
    for byte in sum.iter().take(DIGEST_HEX_LEN / 2) {
        hex.push_str(&format!("{byte:02x}"));
    }
    hex
}

/// JSON with sorted object keys, no whitespace and full string escaping, so the bytes do not depend on
/// `serde_json`'s map order (a dependency may turn on `preserve_order`). A number is written as `serde_json`
/// writes the parsed `Number`: `1.0` and `1e0` read alike, and `1` differs from `1.0`.
fn write_canonical(value: &serde_json::Value, out: &mut Vec<u8>) {
    use serde_json::Value;
    match value {
        Value::Null => out.extend_from_slice(b"null"),
        Value::Bool(true) => out.extend_from_slice(b"true"),
        Value::Bool(false) => out.extend_from_slice(b"false"),
        Value::Number(n) => out.extend_from_slice(n.to_string().as_bytes()),
        Value::String(s) => write_string(s, out),
        Value::Array(items) => {
            out.push(b'[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                write_canonical(item, out);
            }
            out.push(b']');
        }
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            out.push(b'{');
            for (i, key) in keys.into_iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                write_string(key, out);
                out.push(b':');
                if let Some(item) = map.get(key) {
                    write_canonical(item, out);
                }
            }
            out.push(b'}');
        }
    }
}

/// A JSON string with every quote, backslash and control character escaped.
fn write_string(s: &str, out: &mut Vec<u8>) {
    out.push(b'"');
    for c in s.chars() {
        match c {
            '"' => out.extend_from_slice(b"\\\""),
            '\\' => out.extend_from_slice(b"\\\\"),
            c if u32::from(c) < 0x20 => {
                out.extend_from_slice(format!("\\u{:04x}", u32::from(c)).as_bytes());
            }
            c => {
                let mut buf = [0u8; 4];
                out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
            }
        }
    }
    out.push(b'"');
}

#[cfg(test)]
mod tests {
    use super::*;

    mod rows {
        use super::*;

        /// The label cap that the fs tools read from `detail` is the cap that a grant applies to its label (0009
        /// C1, SD-M1): the two private constants must not drift.
        #[test]
        fn the_label_cap_is_the_same_in_detail_and_grant() {
            assert_eq!(MAX_LABEL_BYTES, crate::policy::detail::MAX_LABEL_BYTES);
        }

        #[test]
        fn g06_imports_validate_and_hold_with_fresh_ids() {
            let policy: Arc<dyn ToolPolicy<()>> = Arc::new(crate::policy::AllowAll);
            let seed = |scope| {
                Grant::seed(
                    GrantKey::new("fs", "dir", "/a").unwrap(),
                    SubjectAction::Read,
                    scope,
                    "p",
                    SubjectKind::Path,
                )
            };
            // standing: Always only
            let (held, import) = import_standing(
                &policy,
                &[],
                vec![seed(GrantScope::Session), seed(GrantScope::Always)],
            );
            assert_eq!(held.len(), 1);
            assert_eq!(import.refused.len(), 1);
            assert_eq!(import.refused[0].reason, GrantRefusal::Scope);
            assert_ne!(held[0].id(), GrantId::new(0));
            assert!(held[0].at_ms() > 0 && held[0].tool().is_empty());
            let state = GrantState::new(None, StandingGrants::default(), held, import, Vec::new());
            assert_eq!(state.standing_grants().len(), 1);
            // session: Session only under Shared; a second copy is a duplicate
            let session = Session::transient();
            let done = state.import_session(
                &policy,
                &session,
                vec![
                    seed(GrantScope::Session),
                    seed(GrantScope::Session),
                    seed(GrantScope::Always),
                ],
            );
            assert_eq!(done.accepted.len(), 1);
            assert_eq!(done.refused[0].reason, GrantRefusal::Duplicate);
            assert_eq!(done.refused[1].reason, GrantRefusal::Scope);
            assert_eq!(session.grants().len(), 1);
            assert_ne!(session.grants()[0].id(), state.standing_grants()[0].id());
            // turn: any scope, nothing is held in the state
            let turn = state.import_turn(&policy, vec![seed(GrantScope::Turn)]);
            assert_eq!(turn.accepted.len(), 1);
            assert!(format!("{state:?}").contains("GrantState"));
        }

        #[test]
        fn y01_agent_keys_are_checked_by_the_library() {
            let policy: Arc<dyn ToolPolicy<()>> = Arc::new(crate::policy::AllowAll);
            let shell = ToolkitName::new("shell").unwrap();
            let seed = |kind: &str, value: &str| {
                Grant::seed(
                    serde_json::from_str::<GrantKey>(&format!(
                        r#"{{"owner":"agent","kind":"{kind}","value":"{value}"}}"#
                    ))
                    .unwrap(),
                    SubjectAction::Other,
                    GrantScope::Always,
                    "p",
                    if kind == "toolkit" {
                        SubjectKind::Toolkit
                    } else {
                        SubjectKind::Tool { source: None }
                    },
                )
            };
            let digest = "0123456789abcdef0123456789abcdef";
            let (held, import) = import_standing(
                &policy,
                std::slice::from_ref(&shell),
                vec![
                    seed("toolkit", "shell"),
                    seed("toolkit", "other"),
                    seed("tool", "read"),
                    seed("tool", "mcp/read"),
                    seed("tool", &format!("mcp/read#{digest}")),
                    seed("tool", "mcp/read#short"),
                    seed("tool", "a/b/c"),
                    seed("tool", "a#b"),
                    seed("mystery", "x"),
                ],
            );
            assert_eq!(held.len(), 4);
            assert_eq!(import.refused.len(), 5);
            assert!(
                import
                    .refused
                    .iter()
                    .all(|r| r.reason == GrantRefusal::UnknownSubject)
            );
        }

        #[test]
        fn y03_other_owners_go_through_accept_grant() {
            struct Deny;
            impl ToolPolicy<()> for Deny {
                fn check<'a>(
                    &'a self,
                    _: &'a llm_discovery_client::ToolCall,
                    _: &'a llm_discovery_client::ToolSpec,
                    _: &'a crate::agent::TurnContext<()>,
                ) -> BoxFuture<'a, crate::policy::Verdict> {
                    Box::pin(async { crate::policy::Verdict::Allow })
                }
                fn accept_grant(&self, _: &Grant) -> bool {
                    false
                }
            }
            let policy: Arc<dyn ToolPolicy<()>> = Arc::new(Deny);
            let seed = Grant::seed(
                GrantKey::new("fs", "dir", "/a").unwrap(),
                SubjectAction::Read,
                GrantScope::Always,
                "p",
                SubjectKind::Path,
            );
            let (held, import) = import_standing(&policy, &[], vec![seed]);
            assert!(held.is_empty());
            assert_eq!(import.refused[0].reason, GrantRefusal::NotEligible);
        }

        #[test]
        fn y08u_caps_drop_the_oldest_of_a_scope() {
            let cell: GrantCell = Mutex::new(Arc::from(Vec::new()));
            let make = |n: u64| {
                Grant::seed(
                    GrantKey::new("fs", "dir", &format!("/d{n}")).unwrap(),
                    SubjectAction::Read,
                    GrantScope::Session,
                    "p",
                    SubjectKind::Path,
                )
                .into_held(GrantId::new(n), 1)
            };
            assert!(cell_add(&cell, make(1), 2).dropped().is_empty());
            assert!(cell_add(&cell, make(2), 2).dropped().is_empty());
            let added = cell_add(&cell, make(3), 2);
            assert!(added.is_held());
            let dropped = added.dropped();
            assert_eq!(dropped.len(), 1);
            assert_eq!(dropped[0].id(), GrantId::new(1));
            let ids: Vec<u64> = cell_snapshot(&cell).iter().map(|g| g.id().get()).collect();
            assert_eq!(ids, [2, 3]);
            assert!(cell_remove(&cell, GrantId::new(2)).is_some());
            assert!(cell_remove(&cell, GrantId::new(2)).is_none());
            assert_eq!(cell_take_scope(&cell, GrantScope::Session).len(), 1);
            assert!(cell_snapshot(&cell).is_empty());
        }

        /// A grant of the same key, action and scope replaces the held one: one grant per key, the older id goes
        /// back to the caller, and nothing else is evicted for it.
        #[test]
        fn ap1_cell_add_replaces_same_key_and_evicts_nothing_else() {
            let cell: GrantCell = Mutex::new(Arc::from(Vec::new()));
            let make = |n: u64, dir: &str, scope: GrantScope, action: SubjectAction| {
                Grant::seed(
                    GrantKey::new("fs", "dir", dir).unwrap(),
                    action,
                    scope,
                    "p",
                    SubjectKind::Path,
                )
                .into_held(GrantId::new(n), 1)
            };
            let session = GrantScope::Session;
            let read = SubjectAction::Read;
            assert!(
                cell_add(&cell, make(1, "/a", session, read), 2)
                    .dropped()
                    .is_empty()
            );
            assert!(
                cell_add(&cell, make(2, "/b", session, read), 2)
                    .dropped()
                    .is_empty()
            );
            // the same key again, with the cell at its cap: /a is replaced, /b stays, no eviction
            let again = cell_add(&cell, make(3, "/a", session, read), 2).dropped();
            assert_eq!(again.len(), 1);
            assert_eq!(again[0].id(), GrantId::new(1));
            let ids: Vec<u64> = cell_snapshot(&cell).iter().map(|g| g.id().get()).collect();
            assert_eq!(
                ids,
                [2, 3],
                "one grant per key; the fresh one is the newest"
            );
            // another action, another scope: not the same grant
            let other_action = cell_add(&cell, make(4, "/a", session, SubjectAction::Write), 5);
            assert!(other_action.dropped().is_empty());
            let other_scope = cell_add(&cell, make(5, "/a", GrantScope::Always, read), 5);
            assert!(other_scope.dropped().is_empty());
            assert_eq!(cell_snapshot(&cell).len(), 4);
            // and the cap still evicts the oldest when the key is new
            let evicted = cell_add(&cell, make(6, "/c", session, read), 3).dropped();
            assert_eq!(evicted.len(), 1);
            assert_eq!(evicted[0].id(), GrantId::new(2));
        }

        #[test]
        fn y13_ids_are_fresh_and_never_reused() {
            let a = fresh_id();
            let b = fresh_id();
            assert!(b.get() > a.get());
        }

        #[test]
        fn y18_find_prefers_the_widest_scope_and_covering_action() {
            let key = GrantKey::new("fs", "dir", "/a").unwrap();
            let make = |n: u64, scope, action| {
                Grant::seed(key.clone(), action, scope, "p", SubjectKind::Path)
                    .into_held(GrantId::new(n), 1)
            };
            let view = GrantsView::from_grants(Arc::from(vec![
                make(1, GrantScope::Turn, SubjectAction::Read),
                make(2, GrantScope::Always, SubjectAction::Read),
                make(3, GrantScope::Session, SubjectAction::Write),
            ]));
            assert_eq!(
                view.find(&key, SubjectAction::Read).map(Grant::id),
                Some(GrantId::new(2))
            );
            assert!(view.find(&key, SubjectAction::Execute).is_none());
            let other = GrantKey::new("fs", "dir", "/b").unwrap();
            assert!(view.find(&other, SubjectAction::Read).is_none());
            assert!(view.is_live(GrantId::new(2), &key));
            assert!(!view.is_live(GrantId::new(2), &other));
            assert!(!view.is_live(GrantId::new(9), &key));
            let owned: Vec<u64> = view.owned_by("fs").map(|g| g.id().get()).collect();
            assert_eq!(owned, [3, 2, 1]);
        }

        #[test]
        fn y19_digest_is_stable_and_injective() {
            let params = serde_json::json!({"b": 1, "a": [1, 2.5, "x\"\n"]});
            let reordered = serde_json::json!({"a": [1, 2.5, "x\"\n"], "b": 1});
            let d = definition_digest("n", "d", &params);
            assert_eq!(d.len(), 32);
            assert!(is_digest(&d));
            assert_eq!(d, definition_digest("n", "d", &reordered));
            assert_ne!(d, definition_digest("n", "e", &params));
            assert_ne!(d, definition_digest("m", "d", &params));
            assert_ne!(d, definition_digest("n", "d", &serde_json::json!({"b": 2})));
            // the length prefix keeps the parts apart
            assert_ne!(
                definition_digest("ab", "c", &serde_json::Value::Null),
                definition_digest("a", "bc", &serde_json::Value::Null)
            );
            assert_ne!(
                definition_digest("n", "d", &serde_json::json!(1)),
                definition_digest("n", "d", &serde_json::json!(1.0))
            );
        }

        #[test]
        fn y22_tool_key_values_have_the_three_forms() {
            let digest = Digest::of("t", "", &serde_json::Value::Null);
            let trust = ToolTrust::Untrusted(digest.clone());
            assert_eq!(tool_key_value(None, "t", &ToolTrust::Trusted), "t");
            assert_eq!(tool_key_value(Some("s"), "t", &ToolTrust::Trusted), "s/t");
            let untrusted = tool_key_value(Some("s"), "t", &trust);
            assert_eq!(untrusted, format!("s/t#{}", digest.as_str()));
            assert!(is_tool_key_value(&untrusted));
            let subject = floor_subject(Some("s"), "t", &trust);
            assert_eq!(subject.key().value(), untrusted);
            assert_eq!(subject.key().owner(), "agent");
            assert!(subject.untrusted() && !subject.truncated());
        }

        #[test]
        fn y31u_no_digest_is_offered_once_only_and_shares_no_key() {
            let subject = floor_subject(Some("s"), "t", &ToolTrust::UntrustedUnhashed);
            assert!(subject.untrusted() && subject.truncated());
            assert_eq!(subject.key().value(), "s/t#unhashed");
            // the all-zero stand-in is gone: a key with it is not a valid tool key, and not a Digest
            assert!(Digest::parse(&"0".repeat(32)).is_none());
            assert!(!is_tool_key_value(&format!("s/t#{}", "0".repeat(32))));
            // Once only is what the scope normalisation makes of a truncated subject
            let kept = normalize_scopes(
                &[GrantScope::Session, GrantScope::Always],
                subject.truncated(),
                GrantScope::Always,
                |_| true,
            );
            assert_eq!(kept, [GrantScope::Once]);
        }

        #[test]
        fn y22_unhashed_no_match() {
            let trusted = floor_subject(Some("s"), "t", &ToolTrust::Trusted);
            let unhashed = floor_subject(Some("s"), "t", &ToolTrust::UntrustedUnhashed);
            assert_ne!(trusted.key(), unhashed.key());
            // grants held for the trusted `s/t`, in every scope, never admit the unhashed tool
            let held: Vec<Grant> = [GrantScope::Turn, GrantScope::Session, GrantScope::Always]
                .into_iter()
                .enumerate()
                .map(|(n, scope)| {
                    Grant::seed(
                        trusted.key().clone(),
                        SubjectAction::Other,
                        scope,
                        "p",
                        SubjectKind::Tool {
                            source: Some("s".into()),
                        },
                    )
                    .into_held(GrantId::new(n as u64 + 1), 1)
                })
                .collect();
            let view = GrantsView::from_grants(Arc::from(held));
            assert!(
                view.find(trusted.key(), SubjectAction::Other).is_some(),
                "the trusted tool is covered"
            );
            assert!(view.find(unhashed.key(), SubjectAction::Other).is_none());
            assert!(!ToolTrust::UntrustedUnhashed.grantable(Some("s")));
            // and no seed can carry the unhashed key
            assert!(!is_tool_key_value(unhashed.key().value()));
        }

        #[test]
        fn y22_untrusted_no_source() {
            let local = floor_subject(None, "t", &ToolTrust::Trusted);
            assert_eq!(local.key().value(), "t");
            let digest = Digest::of("t", "d", &serde_json::Value::Null);
            for trust in [ToolTrust::Untrusted(digest), ToolTrust::UntrustedUnhashed] {
                let subject = floor_subject(None, "t", &trust);
                assert_ne!(subject.key(), local.key());
                assert_eq!(subject.key().value(), "t#unhashed");
                assert!(subject.untrusted() && subject.truncated());
                assert!(!trust.grantable(None));
                assert!(!is_tool_key_value(subject.key().value()));
            }
            let held = plain_seed("/x", GrantScope::Always); // unrelated key: the view finds nothing
            let view = GrantsView::from_grants(Arc::from(vec![held]));
            assert!(view.find(local.key(), SubjectAction::Other).is_none());
        }

        #[test]
        fn x16_zero_digest_seed_is_refused() {
            let policy: Arc<dyn ToolPolicy<()>> = Arc::new(crate::policy::AllowAll);
            let zero = format!("s/t#{}", "0".repeat(32));
            let real = format!(
                "s/t#{}",
                Digest::of("t", "d", &serde_json::Value::Null).as_str()
            );
            let seed = |value: &str| {
                Grant::seed(
                    GrantKey::agent("tool", value),
                    SubjectAction::Other,
                    GrantScope::Always,
                    "p",
                    SubjectKind::Tool {
                        source: Some("s".into()),
                    },
                )
            };
            let (held, import) = import_standing(&policy, &[], vec![seed(&zero), seed(&real)]);
            assert_eq!(held.len(), 1);
            assert_eq!(import.refused[0].reason, GrantRefusal::UnknownSubject);
        }

        #[test]
        fn g08_cap_zero_holds_nothing_and_offers_nothing() {
            let cell: GrantCell = Mutex::new(Arc::from(Vec::new()));
            let grant = plain_seed("/a", GrantScope::Session).into_held(GrantId::new(1), 1);
            assert_eq!(cell_add(&cell, grant, 0), Added::NotHeld);
            assert!(cell_snapshot(&cell).is_empty());
            let state = bare_state().with_limits(GrantLimits {
                turn: 0,
                session: 0,
                standing: 0,
                ..GrantLimits::default()
            });
            let all = [GrantScope::Turn, GrantScope::Session, GrantScope::Always];
            assert_eq!(
                state.offer_scopes(&all, false, true, GrantScope::Always),
                [GrantScope::Once]
            );
        }

        #[test]
        fn y33b_per_session_without_a_session_never_touches_the_standing_set() {
            struct Sink;
            impl GrantSink for Sink {
                fn save<'a>(
                    &'a self,
                    _: &'a Grant,
                    _: &'a SinkContext,
                ) -> BoxFuture<'a, Result<(), GrantSinkError>> {
                    Box::pin(async { Ok(()) })
                }
            }
            let state = GrantState::new(
                Some(Arc::new(Sink)),
                StandingGrants::PerSession,
                Vec::new(),
                GrantImport::default(),
                Vec::new(),
            );
            let all = [GrantScope::Turn, GrantScope::Session, GrantScope::Always];
            // sessionless: Always is not offered, whatever the policy lists
            assert_eq!(
                state.offer_scopes(&all, false, false, GrantScope::Always),
                [GrantScope::Once, GrantScope::Turn]
            );
            // with a session it is
            assert!(
                state
                    .offer_scopes(&all, false, true, GrantScope::Always)
                    .contains(&GrantScope::Always)
            );
            // forced: it is not held, and the standing set stays empty
            let forced = plain_seed("/a", GrantScope::Always).into_held(GrantId::new(1), 1);
            assert_eq!(state.hold_always(None, forced.clone()), Added::NotHeld);
            assert!(state.standing_grants().is_empty());
            // with a session it lands in the session's own set, never in the standing set
            let session = Session::transient();
            assert!(state.hold_always(Some(&session), forced).is_held());
            assert_eq!(session.grants().len(), 1);
            assert!(state.standing_grants().is_empty());
            // Shared mode holds it in the standing set
            let shared = bare_state();
            let again = plain_seed("/b", GrantScope::Always).into_held(GrantId::new(2), 1);
            assert!(shared.hold_always(None, again).is_held());
            assert_eq!(shared.standing_grants().len(), 1);
        }

        #[test]
        fn y33b_a_session_scope_without_a_session_narrows_to_turn() {
            let state = bare_state();
            let cx = SinkContext::new(None, None);
            let budget = SinkBudget::new(Duration::from_secs(1));
            let grant = plain_seed("/a", GrantScope::Session).into_held(GrantId::new(1), 1);
            let out = futures_util::FutureExt::now_or_never(
                state.save_grant(grant, false, &cx, &budget, None),
            )
            .unwrap();
            // no sink: a Session grant "saves" trivially, but with no session it can only be held as Turn
            assert_eq!(out.grant.scope(), GrantScope::Turn);
        }

        #[test]
        fn uxl6_sink_error_names_the_operation() {
            let error = GrantSinkError::new("disk full");
            assert_eq!(error.to_string(), "the grant could not be saved: disk full");
            assert_eq!(
                error.while_removing().to_string(),
                "the grant could not be removed: disk full"
            );
        }

        #[test]
        fn uxl6_refusal_text_names_the_field() {
            for (reason, word) in [
                (GrantRefusal::Scope, "scope"),
                (GrantRefusal::NotEligible, "eligibility"),
                (GrantRefusal::UnknownSubject, "subject"),
                (GrantRefusal::Duplicate, "key"),
                (GrantRefusal::OverCap, "cap"),
            ] {
                assert!(reason.to_string().starts_with(word));
            }
        }

        #[tokio::test]
        async fn y24_save_falls_back_when_the_sink_fails() {
            struct Failing(bool);
            impl GrantSink for Failing {
                fn save<'a>(
                    &'a self,
                    _: &'a Grant,
                    _: &'a SinkContext,
                ) -> BoxFuture<'a, Result<(), GrantSinkError>> {
                    let panics = self.0;
                    Box::pin(async move {
                        if panics {
                            panic!("boom");
                        }
                        Err(GrantSinkError::new("disk full"))
                    })
                }
            }
            let key = GrantKey::new("fs", "dir", "/a").unwrap();
            let always = Grant::seed(
                key,
                SubjectAction::Read,
                GrantScope::Always,
                "p",
                SubjectKind::Path,
            );
            for sink in [Failing(false), Failing(true)] {
                let state = GrantState::new(
                    Some(Arc::new(sink)),
                    StandingGrants::default(),
                    Vec::new(),
                    GrantImport::default(),
                    Vec::new(),
                );
                let cx = SinkContext::new(None, None);
                let budget = SinkBudget::new(Duration::from_secs(5));
                let out = state
                    .save_grant(always.clone(), true, &cx, &budget, None)
                    .await;
                assert!(!out.saved && out.error.is_some());
                assert_eq!(out.grant.scope(), GrantScope::Session);
                let out = state
                    .save_grant(always.clone(), false, &cx, &budget, None)
                    .await;
                assert_eq!(out.grant.scope(), GrantScope::Turn);
            }
        }

        #[tokio::test]
        async fn y25_sink_timeout_is_one_total_budget() {
            struct Slow;
            impl GrantSink for Slow {
                fn save<'a>(
                    &'a self,
                    _: &'a Grant,
                    _: &'a SinkContext,
                ) -> BoxFuture<'a, Result<(), GrantSinkError>> {
                    Box::pin(async {
                        tokio::time::sleep(Duration::from_secs(60)).await;
                        Ok(())
                    })
                }
            }
            let grant = Grant::seed(
                GrantKey::new("fs", "dir", "/a").unwrap(),
                SubjectAction::Read,
                GrantScope::Session,
                "p",
                SubjectKind::Path,
            );
            let state = GrantState::new(
                Some(Arc::new(Slow)),
                StandingGrants::default(),
                Vec::new(),
                GrantImport::default(),
                Vec::new(),
            );
            let cx = SinkContext::new(None, None);
            let budget = SinkBudget::new(Duration::from_millis(30));
            let started = std::time::Instant::now();
            let out = state
                .save_grant(grant.clone(), true, &cx, &budget, None)
                .await;
            let again = state.save_grant(grant, true, &cx, &budget, None).await;
            assert!(!out.saved && !again.saved);
            assert!(started.elapsed() < Duration::from_secs(5));
            assert!(out.error.unwrap().reason().contains("in time"));
        }

        #[tokio::test]
        async fn y30_revoke_removes_first_then_tells_the_sink() {
            let state = GrantState::new(
                None,
                StandingGrants::default(),
                Vec::new(),
                GrantImport::default(),
                Vec::new(),
            );
            let policy: Arc<dyn ToolPolicy<()>> = Arc::new(crate::policy::AllowAll);
            let session = Session::transient();
            let seed = |value: &str| {
                Grant::seed(
                    GrantKey::new("fs", "dir", value).unwrap(),
                    SubjectAction::Read,
                    GrantScope::Session,
                    "p",
                    SubjectKind::Path,
                )
            };
            let done = state.import_session(&policy, &session, vec![seed("/a"), seed("/b")]);
            let first = done.accepted[0].id();
            assert!(state.revoke_session_grant(&session, first).await.unwrap());
            assert!(!state.revoke_session_grant(&session, first).await.unwrap());
            assert_eq!(state.clear_session_grants(&session).await.unwrap(), 1);
            assert!(session.grants().is_empty());
            assert!(!state.revoke_standing(GrantId::new(12345)).await.unwrap());
        }

        /// A sink that counts what it is asked to save and to revoke.
        #[derive(Default)]
        struct Counting {
            saves: std::sync::atomic::AtomicUsize,
            revokes: std::sync::atomic::AtomicUsize,
        }

        impl GrantSink for Counting {
            fn save<'a>(
                &'a self,
                _: &'a Grant,
                _: &'a SinkContext,
            ) -> BoxFuture<'a, Result<(), GrantSinkError>> {
                self.saves.fetch_add(1, Ordering::SeqCst);
                Box::pin(async { Ok(()) })
            }

            fn revoke<'a>(
                &'a self,
                _: &'a Grant,
                _: &'a SinkContext,
            ) -> BoxFuture<'a, Result<(), GrantSinkError>> {
                self.revokes.fetch_add(1, Ordering::SeqCst);
                Box::pin(async { Ok(()) })
            }
        }

        fn counting_state(mode: StandingGrants) -> (GrantState, Arc<Counting>) {
            let sink = Arc::new(Counting::default());
            let state = GrantState::new(
                Some(Arc::clone(&sink) as Arc<dyn GrantSink>),
                mode,
                Vec::new(),
                GrantImport::default(),
                Vec::new(),
            );
            (state, sink)
        }

        #[tokio::test]
        async fn y33c_sink_never_sees_sessionless_always_under_per_session() {
            let (state, sink) = counting_state(StandingGrants::PerSession);
            let cx = SinkContext::new(None, None);
            let budget = SinkBudget::new(Duration::from_secs(1));
            let always = plain_seed("/a", GrantScope::Always).into_held(GrantId::new(1), 1);
            let out = state.save_grant(always, false, &cx, &budget, None).await;
            // narrowed to Turn before any sink call: nothing was stored, so nothing can come back as a seed
            assert_eq!(out.grant.scope(), GrantScope::Turn);
            assert!(out.saved && out.error.is_none());
            assert_eq!(sink.saves.load(Ordering::SeqCst), 0);
            // a session gives it a place: the sink hears of it
            let again = plain_seed("/a", GrantScope::Always).into_held(GrantId::new(2), 1);
            let out = state.save_grant(again, true, &cx, &budget, None).await;
            assert_eq!(out.grant.scope(), GrantScope::Always);
            assert_eq!(sink.saves.load(Ordering::SeqCst), 1);
            // Shared mode keeps the agent-wide set, so a sessionless Always is saved as before
            let (shared, shared_sink) = counting_state(StandingGrants::Shared);
            let always = plain_seed("/b", GrantScope::Always).into_held(GrantId::new(3), 1);
            let out = shared.save_grant(always, false, &cx, &budget, None).await;
            assert_eq!(out.grant.scope(), GrantScope::Always);
            assert_eq!(shared_sink.saves.load(Ordering::SeqCst), 1);
        }

        #[tokio::test]
        async fn y30b_clear_per_session_always_removes_everything_held_in_the_session() {
            let (state, sink) = counting_state(StandingGrants::PerSession);
            let session = Session::transient();
            let session_grant = plain_seed("/s", GrantScope::Session).into_held(GrantId::new(1), 1);
            let always = plain_seed("/a", GrantScope::Always).into_held(GrantId::new(2), 1);
            assert!(state.hold_session(&session, session_grant).is_held());
            assert!(state.hold_always(Some(&session), always).is_held());
            assert_eq!(session.grants().len(), 2);
            assert_eq!(state.clear_session_grants(&session).await.unwrap(), 2);
            assert!(session.grants().is_empty());
            // each removal went to `revoke`
            assert_eq!(sink.revokes.load(Ordering::SeqCst), 2);
        }

        #[test]
        fn y33d_a_view_never_holds_a_once_grant() {
            let once = plain_seed("/o", GrantScope::Once).into_held(GrantId::new(1), 1);
            let turn = plain_seed("/t", GrantScope::Turn).into_held(GrantId::new(2), 1);
            let key = once.key().clone();
            let parts: Vec<Arc<[Grant]>> = vec![Arc::from(vec![once.clone(), turn.clone()])];
            for view in [
                GrantsView::from_parts(&parts),
                GrantsView::from_grants(Arc::clone(&parts[0])),
            ] {
                assert_eq!(view.iter().count(), 1);
                assert!(view.get(once.id()).is_none());
                assert!(!view.is_live(once.id(), &key));
                assert!(view.get(turn.id()).is_some());
                assert_eq!(view.owned_by("fs").count(), 1);
            }
        }

        #[test]
        fn y33e_once_and_turn_seeds_count_against_one_turn_cap() {
            let policy: Arc<dyn ToolPolicy<()>> = Arc::new(crate::policy::AllowAll);
            let state = bare_state().with_limits(GrantLimits {
                turn: 2,
                ..GrantLimits::default()
            });
            let seeds = vec![
                plain_seed("/1", GrantScope::Once),
                plain_seed("/2", GrantScope::Turn),
                plain_seed("/3", GrantScope::Once),
                plain_seed("/4", GrantScope::Turn),
            ];
            let done = state.import_turn(&policy, seeds);
            assert_eq!(done.accepted.len(), 2);
            assert!(
                done.refused
                    .iter()
                    .all(|r| r.reason == GrantRefusal::OverCap)
            );
            assert_eq!(done.refused.len(), 2);
        }

        #[test]
        fn x15_unregistered_toolkit_seed_is_unknown_subject() {
            let policy: Arc<dyn ToolPolicy<()>> = Arc::new(crate::policy::AllowAll);
            let shell = ToolkitName::new("shell").unwrap();
            let seed = |name: &str| {
                Grant::seed(
                    GrantKey::toolkit(&ToolkitName::new(name).unwrap()),
                    SubjectAction::Other,
                    GrantScope::Always,
                    "p",
                    SubjectKind::Toolkit,
                )
            };
            let (held, import) = import_standing(
                &policy,
                std::slice::from_ref(&shell),
                vec![seed("nope"), seed("shell")],
            );
            assert_eq!(held.len(), 1);
            assert_eq!(import.refused.len(), 1);
            assert_eq!(import.refused[0].reason, GrantRefusal::UnknownSubject);
        }

        fn plain_seed(value: &str, scope: GrantScope) -> Grant {
            Grant::seed(
                GrantKey::new("fs", "dir", value).unwrap(),
                SubjectAction::Read,
                scope,
                "p",
                SubjectKind::Path,
            )
        }

        fn bare_state() -> GrantState {
            GrantState::new(
                None,
                StandingGrants::default(),
                Vec::new(),
                GrantImport::default(),
                Vec::new(),
            )
        }

        #[test]
        fn y13_concurrent_import_never_holds_a_duplicate() {
            let policy: Arc<dyn ToolPolicy<()>> = Arc::new(crate::policy::AllowAll);
            let state = bare_state();
            let session = Session::transient();
            let accepted: usize = std::thread::scope(|s| {
                let runs: Vec<_> = (0..8)
                    .map(|_| {
                        s.spawn(|| {
                            state
                                .import_session(
                                    &policy,
                                    &session,
                                    vec![plain_seed("/a", GrantScope::Session)],
                                )
                                .accepted
                                .len()
                        })
                    })
                    .collect();
                runs.into_iter().map(|r| r.join().unwrap()).sum()
            });
            assert_eq!(accepted, 1);
            assert_eq!(session.grants().len(), 1);
        }

        #[test]
        fn y08u_an_import_over_the_cap_is_refused_and_drops_nothing() {
            let policy: Arc<dyn ToolPolicy<()>> = Arc::new(crate::policy::AllowAll);
            let state = bare_state().with_limits(GrantLimits {
                session: 2,
                ..GrantLimits::default()
            });
            let session = Session::transient();
            let done = state.import_session(
                &policy,
                &session,
                (0..3)
                    .map(|n| plain_seed(&format!("/d{n}"), GrantScope::Session))
                    .collect(),
            );
            assert_eq!(done.accepted.len(), 2);
            assert_eq!(done.refused[0].reason, GrantRefusal::OverCap);
            assert_eq!(session.grants().len(), 2);
        }

        #[test]
        fn y13_once_seed_held_for_run_only() {
            let policy: Arc<dyn ToolPolicy<()>> = Arc::new(crate::policy::AllowAll);
            let state = bare_state();
            let done = state.import_turn(
                &policy,
                vec![
                    plain_seed("/a", GrantScope::Always),
                    plain_seed("/b", GrantScope::Session),
                    plain_seed("/c", GrantScope::Once),
                    plain_seed("/d", GrantScope::Turn),
                ],
            );
            // every scope is accepted and kept as given
            let scopes: Vec<GrantScope> = done.accepted.iter().map(Grant::scope).collect();
            assert_eq!(
                scopes,
                [
                    GrantScope::Always,
                    GrantScope::Session,
                    GrantScope::Once,
                    GrantScope::Turn
                ]
            );
            assert!(done.refused.is_empty());
            // the run holds them in its own cell; no other set sees them
            let run_cell: GrantCell = Mutex::new(Arc::from(done.accepted.clone()));
            let session = Session::transient();
            assert!(state.standing_grants().is_empty() && session.grants().is_empty());
            assert_eq!(cell_snapshot(&run_cell).len(), 4);
            // gone after the run: the cell is dropped, and a fresh import starts from nothing
            drop(run_cell);
            let again = state.import_turn(&policy, vec![plain_seed("/c", GrantScope::Once)]);
            assert_eq!(again.accepted.len(), 1);
        }

        #[test]
        fn y01_agent_keys_need_the_matching_kind_and_action() {
            let policy: Arc<dyn ToolPolicy<()>> = Arc::new(crate::policy::AllowAll);
            let shell = ToolkitName::new("shell").unwrap();
            let key = GrantKey::toolkit(&shell);
            let seed =
                |kind, action| Grant::seed(key.clone(), action, GrantScope::Always, "p", kind);
            let (held, import) = import_standing(
                &policy,
                std::slice::from_ref(&shell),
                vec![
                    seed(SubjectKind::Toolkit, SubjectAction::Other),
                    seed(SubjectKind::Path, SubjectAction::Other),
                    seed(SubjectKind::Toolkit, SubjectAction::Write),
                ],
            );
            assert_eq!(held.len(), 1);
            assert_eq!(import.refused.len(), 2);
            assert!(
                import
                    .refused
                    .iter()
                    .all(|r| r.reason == GrantRefusal::UnknownSubject)
            );
        }

        #[test]
        fn y03_a_panicking_accept_grant_refuses_the_seed() {
            struct Panics;
            impl ToolPolicy<()> for Panics {
                fn check<'a>(
                    &'a self,
                    _: &'a llm_discovery_client::ToolCall,
                    _: &'a llm_discovery_client::ToolSpec,
                    _: &'a crate::agent::TurnContext<()>,
                ) -> BoxFuture<'a, crate::policy::Verdict> {
                    Box::pin(async { crate::policy::Verdict::Allow })
                }
                fn accept_grant(&self, _: &Grant) -> bool {
                    panic!("boom")
                }
            }
            let policy: Arc<dyn ToolPolicy<()>> = Arc::new(Panics);
            let (held, import) =
                import_standing(&policy, &[], vec![plain_seed("/a", GrantScope::Always)]);
            assert!(held.is_empty());
            assert_eq!(import.refused[0].reason, GrantRefusal::NotEligible);
        }

        #[test]
        fn y13_debug_shows_no_key_value_or_label() {
            let grant = plain_seed("/very/secret/dir", GrantScope::Session);
            let view = GrantsView::from_grants(Arc::from(vec![grant.clone()]));
            let shown = format!("{grant:?} {view:?} {:?}", grant.key());
            assert!(!shown.contains("secret") && !shown.contains("\"p\""));
        }

        #[test]
        fn y29u_sink_futures_are_send() {
            fn is_send<T: Send>(_: &T) {}
            let state = GrantState::new(
                None,
                StandingGrants::default(),
                Vec::new(),
                GrantImport::default(),
                Vec::new(),
            );
            let grant = Grant::seed(
                GrantKey::new("fs", "dir", "/a").unwrap(),
                SubjectAction::Read,
                GrantScope::Session,
                "p",
                SubjectKind::Path,
            );
            let cx = SinkContext::new(None, None);
            let budget = SinkBudget::new(Duration::from_secs(1));
            let save = state.save_grant(grant.clone(), true, &cx, &budget, None);
            is_send(&save);
            let unsave = state.unsave_grant(&grant, &cx, &budget, None);
            is_send(&unsave);
            is_send(&state.revoke_standing(GrantId::new(1)));
            is_send(&state.clear_session_grants(&Session::transient()));
        }

        #[test]
        fn y31u_scopes_are_normalised() {
            const ONCE: GrantScope = GrantScope::Once;
            const TURN: GrantScope = GrantScope::Turn;
            const SESSION: GrantScope = GrantScope::Session;
            const ALWAYS: GrantScope = GrantScope::Always;
            let n = |offered: &[GrantScope], truncated, max, usable: [bool; 3]| {
                normalize_scopes(offered, truncated, max, |s| match s {
                    GrantScope::Once => true,
                    GrantScope::Turn => usable[0],
                    GrantScope::Session => usable[1],
                    GrantScope::Always => usable[2],
                })
            };
            let all = [ALWAYS, SESSION, TURN];
            let yes = [true; 3];
            assert_eq!(n(&all, false, ALWAYS, yes), [ONCE, TURN, SESSION, ALWAYS]);
            assert_eq!(
                n(&all, false, ALWAYS, [true, false, true]),
                [ONCE, TURN, ALWAYS]
            );
            assert_eq!(
                n(&all, false, ALWAYS, [true, true, false]),
                [ONCE, TURN, SESSION]
            );
            assert_eq!(n(&all, false, TURN, yes), [ONCE, TURN]);
            assert_eq!(n(&all, true, ALWAYS, yes), [ONCE]);
            assert_eq!(n(&[], false, ALWAYS, yes), [ONCE]);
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
            assert!(view.find(&key, SubjectAction::Read).is_some());
            assert!(view.find(&key, SubjectAction::Network).is_none());
        }
    }
}
