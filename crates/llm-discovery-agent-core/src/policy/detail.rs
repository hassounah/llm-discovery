//! What a policy asks a person to approve (TRD 3.18.1, D211, D224, D242): the ask detail and its subjects.
//!
//! Every field is private. The builders are infallible and sanitizing (they escape and cap display text, and
//! never touch a key); the strict constructors refuse instead. A detail that is read from a wire form is
//! validated by the strict rules, so a hand-written one cannot carry what a builder would have cut.

#![allow(dead_code)] // STUB(0008): AP1 and AP2 use the crate-private setters.

use serde::{Deserialize, Serialize};

use super::grant::{GrantKey, GrantScope};
use crate::redact::Redactor;

/// The longest summary, in bytes.
const MAX_SUMMARY_BYTES: usize = 200;
/// The most subjects in one detail.
const MAX_SUBJECTS: usize = 8;
/// The longest label or `covers` text, in bytes.
const MAX_LABEL_BYTES: usize = 256;
/// The longest tool `source`, in bytes.
const MAX_SOURCE_BYTES: usize = 64;
/// The longest network host, in bytes.
const MAX_HOST_BYTES: usize = 253;
/// The longest custom subject kind, in bytes.
const MAX_CUSTOM_KIND_BYTES: usize = 32;
/// The summary shown when a builder is given an empty one.
const EMPTY_SUMMARY: &str = "approval needed";

/// A refused value. The text is fixed and names the field; it never quotes the value.
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::{AskDetail, DetailError};
///
/// let error: DetailError = AskDetail::new("", vec![]).unwrap_err();
/// assert!(error.to_string().starts_with("summary"));
/// ```
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{0}")]
pub struct DetailError(&'static str);

impl DetailError {
    /// A refusal with a fixed text that names the field.
    pub(crate) const fn new(text: &'static str) -> Self {
        Self(text)
    }
}

/// Whether `c` is a character that display text must not carry raw: `Cc`, the common `Cf` and bidi controls,
/// the line and paragraph separators and the default-ignorable invisibles (D224). A visible escape stands for it.
pub(crate) fn is_hidden(c: char) -> bool {
    c.is_control()
        || matches!(
            c,
            '\u{00AD}'
                | '\u{034F}'
                | '\u{061C}'
                | '\u{115F}'..='\u{1160}'
                | '\u{17B4}'..='\u{17B5}'
                | '\u{180B}'..='\u{180F}'
                | '\u{200B}'..='\u{200F}'
                | '\u{2028}'..='\u{202E}'
                | '\u{2060}'..='\u{206F}'
                | '\u{3164}'
                | '\u{FE00}'..='\u{FE0F}'
                | '\u{FEFF}'
                | '\u{FFA0}'
                | '\u{FFF0}'..='\u{FFFB}'
                | '\u{1BCA0}'..='\u{1BCA3}'
                | '\u{1D173}'..='\u{1D17A}'
                | '\u{E0000}'..='\u{E0FFF}'
        )
}

/// Whether `s` holds a character that [`is_hidden`] flags.
pub(crate) fn has_hidden(s: &str) -> bool {
    s.chars().any(is_hidden)
}

/// `s` with every hidden character replaced by a visible `\u{XXXX}` escape. One line by construction.
fn escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        if is_hidden(c) {
            out.push_str(&format!("\\u{{{:04X}}}", u32::from(c)));
        } else {
            out.push(c);
        }
    }
    out
}

/// `s` cut to at most `max` bytes on a character boundary, with a trailing `…` when it was cut.
fn cap(s: String, max: usize) -> (String, bool) {
    if s.len() <= max {
        return (s, false);
    }
    let mut end = max.saturating_sub('…'.len_utf8());
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    (format!("{}…", &s[..end]), true)
}

/// Escaped, then capped: the form every builder gives display text. The flag says the text was cut.
pub(crate) fn tidy(s: &str, max: usize) -> (String, bool) {
    cap(escape(s), max)
}

/// Display text for an event: scrubbed, then escaped and capped as the builders do, then the start of a secret
/// that the cap cut is dropped (the cut half no longer matches the secret). A trailing ` (and N more)` that
/// `AskDetail::many` appends is set aside first, so it does not hide the `…` of the cut. The flag says the text
/// was cut.
pub(crate) fn scrub_display(redactor: &Redactor, text: &str, max: usize) -> (String, bool) {
    let (body, suffix) = split_more_suffix(text);
    let scrubbed = redactor.scrub(body).into_owned();
    let (mut out, cut) = tidy(&scrubbed, max.saturating_sub(suffix.len()));
    redactor.trim_cut_secret(&mut out);
    out.push_str(suffix);
    (out, cut)
}

/// Splits a trailing ` (and N more)` from `text`.
fn split_more_suffix(text: &str) -> (&str, &str) {
    if let Some(inner) = text.strip_suffix(" more)")
        && let Some(at) = inner.rfind(" (and ")
        && !inner[at + 6..].is_empty()
        && inner[at + 6..].bytes().all(|b| b.is_ascii_digit())
    {
        return text.split_at(at);
    }
    (text, "")
}

/// The strict rule for display text: 1..=`max` bytes with no hidden character.
pub(crate) fn check_text(
    s: &str,
    max: usize,
    empty: &'static str,
    long: &'static str,
    hidden: &'static str,
) -> Result<(), DetailError> {
    if s.is_empty() {
        Err(DetailError::new(empty))
    } else if s.len() > max {
        Err(DetailError::new(long))
    } else if has_hidden(s) {
        Err(DetailError::new(hidden))
    } else {
        Ok(())
    }
}

/// `[A-Za-z0-9_-]{1,64}`, the `ToolName` charset.
fn is_source(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= MAX_SOURCE_BYTES
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// `s` in the `ToolName` charset: other characters become `_`, and it is cut at 64 bytes. The flag says it changed.
fn tool_part(s: &str) -> (String, bool) {
    let clean: String = s
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .take(MAX_SOURCE_BYTES)
        .collect();
    let changed = clean != s;
    (clean, changed)
}

/// `^[a-z][a-z0-9-]{0,31}$`.
fn is_custom_kind(s: &str) -> bool {
    let b = s.as_bytes();
    !b.is_empty()
        && b.len() <= MAX_CUSTOM_KIND_BYTES
        && b[0].is_ascii_lowercase()
        && b.iter()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || *c == b'-')
}

/// Lowercase ASCII or punycode, at most 253 bytes.
fn is_host(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= MAX_HOST_BYTES
        && s.bytes().all(|b| {
            b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'.' | b'-' | b'_')
        })
}

/// How serious an ask is. A hint for the renderer's emphasis; it never changes what is offered (UX-M10).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    /// Routine.
    Low,
    /// Worth a look.
    Medium,
    /// Changes something or reaches outside.
    High,
}

/// What kind of thing a [`Subject`] is.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SubjectKind {
    /// A file or folder.
    Path,
    /// A tool. `source` is the MCP server or `ToolSource` prefix, `None` for a local tool. At most 64 bytes.
    #[non_exhaustive]
    Tool {
        /// The tool's source, in the `ToolName` charset.
        source: Option<String>,
    },
    /// A toolkit.
    Toolkit,
    /// A network host.
    #[non_exhaustive]
    Network {
        /// At most 253 bytes, lowercase ASCII or punycode.
        host: String,
    },
    /// An app's own kind.
    #[non_exhaustive]
    Custom {
        /// `^[a-z][a-z0-9-]{0,31}$`.
        kind: String,
    },
}

impl SubjectKind {
    /// The strict rule for the kind's own text.
    fn validate(&self) -> Result<(), DetailError> {
        match self {
            Self::Tool { source: Some(s) } if !is_source(s) => Err(DetailError::new(
                "subject source: use 1 to 64 of A-Z, a-z, 0-9, _ and -",
            )),
            Self::Network { host } if !is_host(host) => Err(DetailError::new(
                "subject host: use 1 to 253 lowercase ASCII or punycode characters",
            )),
            Self::Custom { kind } if !is_custom_kind(kind) => Err(DetailError::new(
                "subject kind: use a lowercase name of up to 32 characters",
            )),
            _ => Ok(()),
        }
    }
}

/// What a subject does to its target.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SubjectAction {
    /// Read it.
    Read,
    /// Change it.
    Write,
    /// Run it.
    Execute,
    /// Reach it over the network.
    Network,
    /// Anything else.
    Other,
}

impl SubjectAction {
    /// Whether a grant for `self` admits a call that needs `need`: `Write` covers `Read`; every other action
    /// covers only itself.
    #[must_use]
    pub fn covers(self, need: SubjectAction) -> bool {
        self == need || (self == Self::Write && need == Self::Read)
    }
}

/// One thing an ask is about: a path, a tool, a toolkit, a host. Display text is escaped and capped; the key is
/// never shown and never sanitized.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Subject {
    kind: SubjectKind,
    label: String,
    action: SubjectAction,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    covers: Option<String>,
    key: GrantKey,
    #[serde(default)]
    untrusted: bool,
    #[serde(default)]
    truncated: bool,
    #[serde(default)]
    changed: bool,
}

impl Subject {
    /// The common core of every builder: `label` is tidied, and a cut marks the subject `truncated`.
    fn build(kind: SubjectKind, label: &str, action: SubjectAction, key: GrantKey) -> Self {
        let (label, cut) = tidy(label, MAX_LABEL_BYTES);
        let label = if label.is_empty() {
            "?".to_owned()
        } else {
            label
        };
        Self {
            kind,
            label,
            action,
            covers: None,
            key,
            untrusted: false,
            truncated: cut,
            changed: false,
        }
    }

    /// A path subject. `label` and `covers` are escaped and capped, never refused; `key` is taken as is (the fs
    /// policy passes `fs_tools::dir_key(dir)`). Infallible.
    #[must_use]
    pub fn path(label: impl Into<String>, action: SubjectAction, key: GrantKey) -> Self {
        Self::build(SubjectKind::Path, &label.into(), action, key)
    }

    /// A tool subject for a policy's own tool families (an MCP policy). The label is `source/name`, or `name`.
    /// A `source` or `name` outside the `ToolName` charset `[A-Za-z0-9_-]` (up to 64 bytes) is not dropped: each
    /// bad character becomes `_`, an empty source becomes `unknown`, and the subject is marked `truncated`, so it
    /// is offered Once only and never reads like a built-in tool. A `/` in `name` therefore cannot imitate the
    /// `source/name` form. The key is never touched. The library's floor subject is built by the library itself.
    #[must_use]
    pub fn tool(source: Option<&str>, name: &str, action: SubjectAction, key: GrantKey) -> Self {
        let (source, source_changed) = match source {
            Some(s) => {
                let (clean, changed) = tool_part(s);
                (
                    Some(if clean.is_empty() {
                        "unknown".to_owned()
                    } else {
                        clean
                    }),
                    changed || s.is_empty(),
                )
            }
            None => (None, false),
        };
        let (name, name_changed) = tool_part(name);
        let name = if name.is_empty() {
            "unknown".to_owned()
        } else {
            name
        };
        let label = match &source {
            Some(s) => format!("{s}/{name}"),
            None => name,
        };
        let mut subject = Self::build(SubjectKind::Tool { source }, &label, action, key);
        subject.truncated |= source_changed || name_changed;
        subject
    }

    /// A network subject. `host` is lowercased; characters outside the host charset become `_`, and the host is
    /// cut at 253 bytes.
    #[must_use]
    pub fn network(host: &str, action: SubjectAction, key: GrantKey) -> Self {
        let mut clean: String = host
            .to_ascii_lowercase()
            .chars()
            .map(|c| {
                if c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '.' | '-' | '_') {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        clean.truncate(MAX_HOST_BYTES);
        if clean.is_empty() {
            clean.push('_');
        }
        let label = clean.clone();
        Self::build(SubjectKind::Network { host: clean }, &label, action, key)
    }

    /// An app's own kind of subject. A `kind` outside `^[a-z][a-z0-9-]{0,31}$` becomes `custom`.
    #[must_use]
    pub fn custom(
        kind: &str,
        label: impl Into<String>,
        action: SubjectAction,
        key: GrantKey,
    ) -> Self {
        let kind = if is_custom_kind(kind) {
            kind.to_owned()
        } else {
            "custom".to_owned()
        };
        Self::build(SubjectKind::Custom { kind }, &label.into(), action, key)
    }

    /// What a Turn, Session or Always grant would cover, when that is wider than `label`. Escaped and capped; a
    /// cut marks the subject `truncated`, which limits it to Once.
    #[must_use]
    pub fn with_covers(mut self, covers: impl Into<String>) -> Self {
        let (text, cut) = tidy(&covers.into(), MAX_LABEL_BYTES);
        self.truncated |= cut;
        self.covers = (!text.is_empty()).then_some(text);
        self
    }

    /// Strict: refuses instead of sanitizing.
    pub fn new(
        kind: SubjectKind,
        label: &str,
        action: SubjectAction,
        key: GrantKey,
    ) -> Result<Self, DetailError> {
        let subject = Self {
            kind,
            label: label.to_owned(),
            action,
            covers: None,
            key,
            untrusted: false,
            truncated: false,
            changed: false,
        };
        subject.validate()?;
        Ok(subject)
    }

    /// The strict rules, run on every deserialize and again at admission.
    pub(crate) fn validate(&self) -> Result<(), DetailError> {
        self.kind.validate()?;
        check_text(
            &self.label,
            MAX_LABEL_BYTES,
            "subject label: it is empty",
            "subject label: it is over 256 bytes",
            "subject label: it holds a control or invisible character",
        )?;
        if let Some(covers) = &self.covers {
            check_text(
                covers,
                MAX_LABEL_BYTES,
                "subject covers: it is empty",
                "subject covers: it is over 256 bytes",
                "subject covers: it holds a control or invisible character",
            )?;
        }
        Ok(())
    }

    /// What kind of thing this is.
    #[must_use]
    pub fn kind(&self) -> &SubjectKind {
        &self.kind
    }

    /// What a person reads: a canonical path, `server/tool`, a host. One line, at most 256 bytes, escaped (D224).
    #[must_use]
    pub fn label(&self) -> &str {
        &self.label
    }

    /// What the call does to it.
    #[must_use]
    pub fn action(&self) -> SubjectAction {
        self.action
    }

    /// What a Turn, Session or Always grant would cover, when that is wider than `label`.
    #[must_use]
    pub fn covers(&self) -> Option<&str> {
        self.covers.as_deref()
    }

    /// What a grant is recorded under. A renderer never shows it (S-L1).
    #[must_use]
    pub fn key(&self) -> &GrantKey {
        &self.key
    }

    /// Set by the library, last, when the call's tool comes from an untrusted source (D80).
    #[must_use]
    pub fn untrusted(&self) -> bool {
        self.untrusted
    }

    /// The label or `covers` was cut at its cap, so a person cannot see all of it: this subject offers Once only
    /// (S-H1). Escaping alone does not set it, because an escape is visible.
    #[must_use]
    pub fn truncated(&self) -> bool {
        self.truncated
    }

    /// Set by the library: a grant exists for an earlier definition of this subject, which has changed since it
    /// was approved (OD-17, D252). A renderer says so.
    #[must_use]
    pub fn changed(&self) -> bool {
        self.changed
    }

    /// The library sets this, last, at admission.
    pub(crate) fn set_untrusted(&mut self, yes: bool) {
        self.untrusted = yes;
    }

    /// The library marks a subject it could not describe in full (no definition digest): Once only.
    pub(crate) fn set_truncated(&mut self) {
        self.truncated = true;
    }

    /// The library sets this, last, at admission.
    pub(crate) fn set_changed(&mut self, yes: bool) {
        self.changed = yes;
    }

    /// A copy whose label and covers went through `scrub`, tidied again so the builder's escaping holds after
    /// the scrub (P-SEC-H4). The key is never scrubbed: it is what a grant matches on.
    pub(crate) fn scrubbed(&self, redactor: &Redactor) -> Self {
        let mut copy = self.clone();
        let (label, cut) = scrub_display(redactor, &self.label, MAX_LABEL_BYTES);
        copy.label = if label.is_empty() {
            "?".to_owned()
        } else {
            label
        };
        copy.truncated |= cut;
        copy.covers = self.covers.as_deref().and_then(|covers| {
            let (text, cut) = scrub_display(redactor, covers, MAX_LABEL_BYTES);
            copy.truncated |= cut;
            (!text.is_empty()).then_some(text)
        });
        copy
    }

    /// A subject the library builds itself (the D219 floor and toolkit loads). Display text is tidied the same way.
    pub(crate) fn library(
        kind: SubjectKind,
        label: &str,
        action: SubjectAction,
        key: GrantKey,
    ) -> Self {
        Self::build(kind, label, action, key)
    }
}

/// The scopes the library offers for one ask (D212, S-M3, S-H1), from what a policy listed:
///
/// 1. `Once` is added when missing (an ask can always be approved for this call);
/// 2. a scope the agent cannot hold goes: `usable` says no for `Session` without a session, for `Always`
///    without a sink (or under `PerSession` without a session, where an Always grant has nowhere to live), and
///    for any scope whose cap is 0 (see `GrantState::offer_scopes`);
/// 3. every scope wider than the called tool's `max_grant_scope` goes;
/// 4. only `Once` stays when any subject is `truncated`: one answer covers every subject, and a person cannot
///    judge a wide grant on a label they cannot fully see;
/// 5. duplicates go, and the rest is sorted: Once, Turn, Session, Always.
pub(crate) fn normalize_scopes(
    offered: &[GrantScope],
    any_truncated: bool,
    max_grant_scope: GrantScope,
    usable: impl Fn(GrantScope) -> bool,
) -> Vec<GrantScope> {
    let mut scopes: Vec<GrantScope> = offered
        .iter()
        .copied()
        .filter(|s| *s == GrantScope::Once || usable(*s))
        .filter(|s| *s <= max_grant_scope)
        .filter(|s| !any_truncated || *s == GrantScope::Once)
        .collect();
    scopes.push(GrantScope::Once);
    scopes.sort_unstable();
    scopes.dedup();
    scopes
}

/// The wire form of [`AskDetail`], validated by the strict rules before it becomes one.
#[derive(Deserialize)]
struct AskDetailWire {
    summary: String,
    subjects: Vec<Subject>,
    #[serde(default = "once_only")]
    scopes: Vec<GrantScope>,
    #[serde(default)]
    severity: Option<Severity>,
}

fn once_only() -> Vec<GrantScope> {
    vec![GrantScope::Once]
}

impl TryFrom<AskDetailWire> for AskDetail {
    type Error = DetailError;

    fn try_from(wire: AskDetailWire) -> Result<Self, DetailError> {
        let mut scopes = wire.scopes;
        scopes.sort_unstable();
        scopes.dedup();
        let detail = Self {
            summary: wire.summary,
            subjects: wire.subjects,
            scopes,
            severity: wire.severity,
        };
        detail.validate()?;
        Ok(detail)
    }
}

/// What a policy asks the person to approve. Data only; display-safe by construction (D224).
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::{AskDetail, GrantKey, GrantScope, Subject, SubjectAction};
///
/// let key = GrantKey::new("fs", "dir", "/srv/project").unwrap();
/// let detail = AskDetail::single(
///     "read outside the allowed folders",
///     Subject::path("/srv/project/notes.md", SubjectAction::Read, key).with_covers("/srv/project"),
/// )
/// .with_scopes(&[GrantScope::Once, GrantScope::Session]);
/// assert_eq!(detail.subjects().len(), 1);
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "AskDetailWire")]
pub struct AskDetail {
    summary: String,
    subjects: Vec<Subject>,
    scopes: Vec<GrantScope>,
    severity: Option<Severity>,
}

impl AskDetail {
    /// The usual one-subject case. Sanitizes `summary` (escape, cap at 200 bytes, one line). Infallible. The
    /// scopes are `[Once]`.
    #[must_use]
    pub fn single(summary: impl Into<String>, subject: Subject) -> Self {
        Self::many(summary, vec![subject])
    }

    /// 1..=8 subjects; more are cut to 8 and the summary gains ` (and N more)`. Infallible. An empty list gives a
    /// detail that admission refuses, so the ask goes on as a string ask.
    #[must_use]
    pub fn many(summary: impl Into<String>, mut subjects: Vec<Subject>) -> Self {
        let extra = subjects.len().saturating_sub(MAX_SUBJECTS);
        subjects.truncate(MAX_SUBJECTS);
        let suffix = if extra > 0 {
            format!(" (and {extra} more)")
        } else {
            String::new()
        };
        let (mut summary, _) = tidy(&summary.into(), MAX_SUMMARY_BYTES - suffix.len());
        if summary.is_empty() {
            summary = EMPTY_SUMMARY.to_owned();
        }
        summary.push_str(&suffix);
        Self {
            summary,
            subjects,
            scopes: once_only(),
            severity: None,
        }
    }

    /// Strict: refuses instead of sanitizing.
    pub fn new(summary: &str, subjects: Vec<Subject>) -> Result<Self, DetailError> {
        let detail = Self {
            summary: summary.to_owned(),
            subjects,
            scopes: once_only(),
            severity: None,
        };
        detail.validate()?;
        Ok(detail)
    }

    /// The scopes the policy wants offered. The library normalises them before the approver sees them (D212).
    #[must_use]
    pub fn with_scopes(mut self, scopes: &[GrantScope]) -> Self {
        let mut scopes = scopes.to_vec();
        scopes.sort_unstable();
        scopes.dedup();
        self.scopes = scopes;
        self
    }

    /// An optional hint for the renderer's emphasis (UX-M10). Never changes what is offered.
    #[must_use]
    pub fn with_severity(mut self, severity: Severity) -> Self {
        self.severity = Some(severity);
        self
    }

    /// The strict rules. Run on deserialize, and again by the dispatcher at admission.
    pub(crate) fn validate(&self) -> Result<(), DetailError> {
        check_text(
            &self.summary,
            MAX_SUMMARY_BYTES,
            "summary: it is empty",
            "summary: it is over 200 bytes",
            "summary: it holds a control or invisible character",
        )?;
        if self.subjects.is_empty() || self.subjects.len() > MAX_SUBJECTS {
            return Err(DetailError::new("subjects: use 1 to 8"));
        }
        self.subjects.iter().try_for_each(Subject::validate)
    }

    /// One line, at most 200 bytes.
    #[must_use]
    pub fn summary(&self) -> &str {
        &self.summary
    }

    /// One to eight subjects.
    #[must_use]
    pub fn subjects(&self) -> &[Subject] {
        &self.subjects
    }

    /// After the library's normalisation (D212) when read from an `ApprovalRequest`.
    #[must_use]
    pub fn scopes(&self) -> &[GrantScope] {
        &self.scopes
    }

    /// The renderer's emphasis hint, when the policy set one.
    #[must_use]
    pub fn severity(&self) -> Option<Severity> {
        self.severity
    }

    /// The subjects, for the library to set `untrusted` and `changed` on, last.
    pub(crate) fn subjects_mut(&mut self) -> &mut [Subject] {
        &mut self.subjects
    }

    /// Adds a subject the library built, when there is room and no subject of that key yet. Returns whether it
    /// was added.
    pub(crate) fn push_library_subject(&mut self, subject: Subject) -> bool {
        if self.subjects.len() >= MAX_SUBJECTS
            || self.subjects.iter().any(|s| s.key() == subject.key())
        {
            return false;
        }
        self.subjects.push(subject);
        true
    }

    /// Replaces the scopes with the library's normalised list.
    pub(crate) fn set_scopes(&mut self, scopes: Vec<GrantScope>) {
        self.scopes = scopes;
    }

    /// Replaces the summary with text the library wrote.
    pub(crate) fn set_summary(&mut self, summary: &str) {
        self.summary = tidy(summary, MAX_SUMMARY_BYTES).0;
    }

    /// A copy with the summary scrubbed (and tidied again), the labels and covers kept as they are. The approver
    /// gets this copy: it needs the raw label to decide, and never the secret in a summary (P-SEC-H4).
    pub(crate) fn with_scrubbed_summary(&self, redactor: &Redactor) -> Self {
        let mut copy = self.clone();
        let (summary, _) = scrub_display(redactor, &self.summary, MAX_SUMMARY_BYTES);
        copy.summary = if summary.is_empty() {
            EMPTY_SUMMARY.to_owned()
        } else {
            summary
        };
        copy
    }

    /// A copy for an event: the summary, every label and every covers scrubbed, and tidied again.
    pub(crate) fn scrubbed(&self, redactor: &Redactor) -> Self {
        let mut copy = self.with_scrubbed_summary(redactor);
        copy.subjects = self.subjects.iter().map(|s| s.scrubbed(redactor)).collect();
        copy
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key() -> GrantKey {
        GrantKey::new("fs", "dir", "/srv/p").unwrap()
    }

    mod rows {
        use super::*;

        #[test]
        fn d01_builders_escape_and_cap() {
            let subject = Subject::path("a\nb\u{202E}c", SubjectAction::Read, key());
            assert_eq!(subject.label(), "a\\u{000A}b\\u{202E}c");
            assert!(!subject.truncated());
            let long = Subject::path("x".repeat(400), SubjectAction::Read, key());
            assert!(long.truncated());
            assert!(long.label().len() <= MAX_LABEL_BYTES);
            let detail = AskDetail::single("s".repeat(500), long);
            assert!(detail.summary().len() <= MAX_SUMMARY_BYTES);
            detail.validate().unwrap();
        }

        #[test]
        fn d02_many_cuts_to_eight() {
            let subjects: Vec<Subject> = (0..11)
                .map(|_| Subject::path("p", SubjectAction::Read, key()))
                .collect();
            let detail = AskDetail::many("read", subjects);
            assert_eq!(detail.subjects().len(), 8);
            assert!(detail.summary().ends_with(" (and 3 more)"));
        }

        /// A label, a covers text or a summary that the builder cut in the middle of a registered secret loses
        /// that start in the event copies, also with the ` (and N more)` suffix after the cut.
        #[test]
        fn s_red_cut_secret_in_label_and_summary() {
            let secret = "hunter2-hunter2-hunter2";
            let redactor = Redactor::new().with_secret(secret).unwrap();
            let long = format!("{}{secret}", "a".repeat(MAX_LABEL_BYTES - 9));
            let subject = Subject::path(long.clone(), SubjectAction::Read, key()).with_covers(long);
            assert!(subject.label().ends_with("hunter…"), "the builder cut it");
            let shown = subject.scrubbed(&redactor);
            assert!(!shown.label().contains("hunt"));
            assert!(shown.label().ends_with('…'));
            assert!(!shown.covers().unwrap().contains("hunt"));
            assert!(shown.truncated());

            let many: Vec<Subject> = (0..11)
                .map(|n| Subject::path(format!("p{n}"), SubjectAction::Read, key()))
                .collect();
            let summary = format!("{}{secret}", "b".repeat(MAX_SUMMARY_BYTES - 22));
            let detail = AskDetail::many(summary, many);
            assert!(
                detail.summary().ends_with("… (and 3 more)"),
                "{}",
                detail.summary()
            );
            for shown in [
                detail.with_scrubbed_summary(&redactor),
                detail.scrubbed(&redactor),
            ] {
                assert!(!shown.summary().contains("hunt"), "{}", shown.summary());
                assert!(shown.summary().ends_with("… (and 3 more)"));
            }
        }

        #[test]
        fn d03_strict_refuses() {
            assert!(AskDetail::new("", vec![]).is_err());
            let subject = Subject::path("p", SubjectAction::Read, key());
            assert!(AskDetail::new("a\nb", vec![subject.clone()]).is_err());
            assert!(AskDetail::new("ok", vec![]).is_err());
            assert!(AskDetail::new("ok", vec![subject.clone()]).is_ok());
            assert!(Subject::new(SubjectKind::Path, "", SubjectAction::Read, key()).is_err());
            assert!(Subject::new(SubjectKind::Path, "x\u{0}", SubjectAction::Read, key()).is_err());
            assert!(
                Subject::new(
                    SubjectKind::Tool {
                        source: Some("a/b".into())
                    },
                    "t",
                    SubjectAction::Read,
                    key()
                )
                .is_err()
            );
        }

        #[test]
        fn d04_deserialize_validates() {
            let detail = AskDetail::single("read", Subject::path("p", SubjectAction::Read, key()));
            let json = serde_json::to_string(&detail).unwrap();
            assert_eq!(serde_json::from_str::<AskDetail>(&json).unwrap(), detail);
            let bad = json.replace("\"read\"", "\"\"");
            assert!(serde_json::from_str::<AskDetail>(&bad).is_err());
        }

        #[test]
        fn d05_action_covers() {
            assert!(SubjectAction::Write.covers(SubjectAction::Read));
            assert!(!SubjectAction::Read.covers(SubjectAction::Write));
            assert!(SubjectAction::Execute.covers(SubjectAction::Execute));
            assert!(!SubjectAction::Execute.covers(SubjectAction::Read));
        }

        #[test]
        fn d06_builders_never_fail() {
            let net = Subject::network("Ex ample.COM", SubjectAction::Network, key());
            assert_eq!(
                net.kind(),
                &SubjectKind::Network {
                    host: "ex_ample.com".into()
                }
            );
            net.validate().unwrap();
            let custom = Subject::custom("Bad Kind", "l", SubjectAction::Other, key());
            assert_eq!(
                custom.kind(),
                &SubjectKind::Custom {
                    kind: "custom".into()
                }
            );
            let tool = Subject::tool(Some("a/b"), "t", SubjectAction::Other, key());
            assert_eq!(tool.label(), "a_b/t");
            let covered =
                Subject::path("p", SubjectAction::Read, key()).with_covers("y".repeat(300));
            assert!(covered.truncated());
        }

        #[test]
        fn d08_tool_subject_bad_source_is_visible_and_once_only() {
            let bad = Subject::tool(Some("evil server"), "t", SubjectAction::Other, key());
            assert_eq!(bad.label(), "evil_server/t");
            assert_eq!(
                bad.kind(),
                &SubjectKind::Tool {
                    source: Some("evil_server".into())
                }
            );
            assert!(bad.truncated());
            let empty = Subject::tool(Some(""), "t", SubjectAction::Other, key());
            assert_eq!(empty.label(), "unknown/t");
            assert!(empty.truncated());
            let good = Subject::tool(Some("srv"), "t", SubjectAction::Other, key());
            assert_eq!(good.label(), "srv/t");
            assert!(!good.truncated());
            assert!(!Subject::tool(None, "t", SubjectAction::Other, key()).truncated());
            bad.validate().unwrap();
        }

        #[test]
        fn d09_tool_name_with_slash_cannot_imitate_a_source() {
            let imitation = Subject::tool(None, "srv/t", SubjectAction::Other, key());
            assert_eq!(imitation.label(), "srv_t");
            assert!(imitation.truncated());
            assert_eq!(imitation.kind(), &SubjectKind::Tool { source: None });
            // the key is never touched
            assert_eq!(imitation.key(), &key());
            let long = Subject::tool(None, &"n".repeat(100), SubjectAction::Other, key());
            assert_eq!(long.label().len(), 64);
            assert!(long.truncated());
        }

        #[test]
        fn d07_detail_errors_name_their_field() {
            for error in [
                AskDetail::new("", vec![]).unwrap_err(),
                AskDetail::new("x", vec![]).unwrap_err(),
                Subject::new(SubjectKind::Path, "", SubjectAction::Read, key()).unwrap_err(),
            ] {
                let text = error.to_string();
                assert!(
                    text.starts_with("summary") || text.starts_with("subject"),
                    "{text}"
                );
            }
        }
    }
}
