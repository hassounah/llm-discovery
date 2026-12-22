//! Errors (TRD 4.16, D100): one `AgentError` for every builder and admission failure, `Clone` so that
//! `AgentEvent::Failed` and `outcome()` carry the same owned value.

use std::io;
use std::path::PathBuf;
use std::sync::Arc;

use llm_discovery::{EndpointUrlError, sanitize_display, sanitize_multiline};
use llm_discovery_client::ClientError;

use crate::ids::{NameError, SessionId};
use crate::redact::Redactor;
use crate::session::SkipReason;
use crate::skill::SkillError;
use crate::supervisor::AdmissionError;

/// The longest quoted input in an error message, in bytes, ellipsis included.
const ECHO_CAP: usize = 64;

/// Quotes an input value in an error message: sanitized (control, format and separator characters removed) and
/// capped at 64 bytes with a trailing `…`. Every message that quotes an input goes through this; secrets are
/// never passed to it (outcome 10).
pub(crate) fn echo(value: &str) -> String {
    let clean = sanitize_display(value);
    if clean.len() <= ECHO_CAP {
        return clean.into_owned();
    }
    let mut end = ECHO_CAP - '…'.len_utf8();
    while !clean.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}…", &clean[..end])
}

/// Sanitizes free text (keeping newlines and tabs) and caps it at `max_bytes` with a trailing `…` (D85).
pub(crate) fn cap_multiline(text: &str, max_bytes: usize) -> String {
    let clean = sanitize_multiline(text);
    if clean.len() <= max_bytes {
        return clean.into_owned();
    }
    let mut end = max_bytes.saturating_sub('…'.len_utf8());
    while !clean.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}…", &clean[..end])
}

/// A configuration value that was refused. Names the option, the limit and the fix.
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::ConfigError;
///
/// let error = ConfigError::new("redact", "a secret must be at least 8 bytes");
/// assert_eq!(error.to_string(), "invalid option redact: a secret must be at least 8 bytes");
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("invalid option {option}: {reason}")]
pub struct ConfigError {
    /// The option, such as `notices.fence_summary` or `skills`.
    pub option: &'static str,
    /// What is wrong and how to fix it. Never holds a secret.
    pub reason: String,
}

impl ConfigError {
    /// An error for `option`.
    pub fn new(option: &'static str, reason: impl Into<String>) -> Self {
        Self {
            option,
            reason: reason.into(),
        }
    }
}

/// What a store failure was.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoreErrorKind {
    /// An I/O failure.
    Io,
    /// A corrupt line.
    Corrupt,
    /// The session is open elsewhere.
    Locked,
    /// A record over the size limit.
    TooLarge,
    /// An unsafe path.
    Unsafe,
    /// A third-party backend failure.
    Backend,
}

/// A history store failure. `Clone`: the `io::Error` source is held in an `Arc`.
#[non_exhaustive]
#[derive(Debug, Clone, thiserror::Error)]
pub enum StoreError {
    /// A file operation failed.
    #[non_exhaustive]
    #[error("{op} {path:?} failed: {source}")]
    Io {
        /// What was attempted, such as `open`.
        op: &'static str,
        /// The path.
        path: PathBuf,
        /// The cause.
        #[source]
        source: Arc<io::Error>,
    },
    /// A line failed its checksum or did not parse.
    #[non_exhaustive]
    #[error(
        "{path:?} line {line} is corrupt ({why:?}); repair the file or restore it from a backup"
    )]
    Corrupt {
        /// The file.
        path: PathBuf,
        /// The line number.
        line: u64,
        /// Why the line was refused.
        why: SkipReason,
    },
    /// The session is held by another writer.
    #[non_exhaustive]
    #[error("session {id} is open elsewhere (another process, or another Session in this one)")]
    Locked {
        /// The session.
        id: SessionId,
    },
    /// A record over the limit.
    #[non_exhaustive]
    #[error("record of {bytes} bytes is over the {limit}-byte limit")]
    TooLarge {
        /// The record size.
        bytes: u64,
        /// The limit.
        limit: u64,
    },
    /// A symlink, wrong owner, wrong mode or extra link.
    #[non_exhaustive]
    #[error("{path:?} is unsafe: {why}")]
    Unsafe {
        /// The path.
        path: PathBuf,
        /// What is wrong.
        why: &'static str,
    },
    /// A failure of a third-party store.
    #[non_exhaustive]
    #[error("{reason}")]
    Backend {
        /// What happened.
        reason: String,
    },
}

impl StoreError {
    /// The class of this error.
    #[must_use]
    pub fn kind(&self) -> StoreErrorKind {
        match self {
            Self::Io { .. } => StoreErrorKind::Io,
            Self::Corrupt { .. } => StoreErrorKind::Corrupt,
            Self::Locked { .. } => StoreErrorKind::Locked,
            Self::TooLarge { .. } => StoreErrorKind::TooLarge,
            Self::Unsafe { .. } => StoreErrorKind::Unsafe,
            Self::Backend { .. } => StoreErrorKind::Backend,
        }
    }

    /// A file operation failed: `op` names what was attempted, such as `open`.
    #[must_use]
    pub fn io(op: &'static str, path: impl Into<PathBuf>, source: io::Error) -> Self {
        Self::Io {
            op,
            path: path.into(),
            source: Arc::new(source),
        }
    }

    /// A line failed its checksum or did not parse.
    #[must_use]
    pub fn corrupt(path: impl Into<PathBuf>, line: u64, why: SkipReason) -> Self {
        Self::Corrupt {
            path: path.into(),
            line,
            why,
        }
    }

    /// The session is held by another writer: what a store's `lock` returns when it cannot take the lock.
    #[must_use]
    pub fn locked(id: SessionId) -> Self {
        Self::Locked { id }
    }

    /// A record of `bytes` bytes is over the `limit`.
    #[must_use]
    pub fn too_large(bytes: u64, limit: u64) -> Self {
        Self::TooLarge { bytes, limit }
    }

    /// A path is unsafe: a symlink, the wrong owner or mode, or an extra link.
    #[must_use]
    pub fn unsafe_path(path: impl Into<PathBuf>, why: &'static str) -> Self {
        Self::Unsafe {
            path: path.into(),
            why,
        }
    }

    /// A failure of a third-party store, with a sanitized reason.
    pub fn backend(reason: impl Into<String>) -> Self {
        let reason = reason.into();
        Self::Backend {
            reason: sanitize_display(&reason).into_owned(),
        }
    }

    /// The error with a `Backend` reason scrubbed by the agent's redactor: a third-party store can put anything
    /// in a reason, such as a connection string with a password. Paths and the other variants stay as they are.
    pub(crate) fn scrubbed(self, redactor: &Redactor) -> Self {
        match self {
            Self::Backend { reason } => Self::Backend {
                reason: redactor.scrub(&reason).into_owned(),
            },
            other => other,
        }
    }
}

impl AgentError {
    /// The error with a store failure's `Backend` reason scrubbed (see [`StoreError::scrubbed`]).
    pub(crate) fn scrubbed(self, redactor: &Redactor) -> Self {
        match self {
            Self::Store(error) => Self::Store(error.scrubbed(redactor)),
            other => other,
        }
    }
}

/// The class of an [`AgentError`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AgentErrorKind {
    /// A store failure.
    Store,
    /// Admission was refused.
    Admission,
    /// No model fits the requirements.
    NoModel,
    /// A configuration error.
    Config,
    /// A name rule was broken.
    Name,
    /// A skill error.
    Skill,
    /// A client error.
    Client,
    /// An endpoint record error.
    Record,
    /// A bug in the library or a panic in a supervised task.
    Internal,
}

/// The one error type of the builders and of admission (D100). `Clone`, so that the event stream and
/// `outcome()` carry the same owned value.
#[non_exhaustive]
#[derive(Debug, Clone, thiserror::Error)]
pub enum AgentError {
    /// A history store failed. The `Display` text can include a store path (a file store names the file), so
    /// do not show it to an end user.
    #[error(transparent)]
    Store(#[from] StoreError),
    /// The supervisor or a session refused the turn.
    #[error(transparent)]
    Admission(#[from] AdmissionError),
    /// No model meets the requirements.
    #[non_exhaustive]
    #[error(
        "no model in the pool meets the requirements ({requirements}); add a record or relax them"
    )]
    NoSuitableModel {
        /// A sanitized summary of the requirements.
        requirements: String,
    },
    /// A configuration value was refused.
    #[error(transparent)]
    Config(#[from] ConfigError),
    /// A name rule was broken.
    #[error(transparent)]
    Name(#[from] NameError),
    /// A skill was refused.
    #[error(transparent)]
    Skill(#[from] SkillError),
    /// The client failed (for example while building a model for a record).
    #[error(transparent)]
    Client(Arc<ClientError>),
    /// An endpoint record was refused.
    #[error(transparent)]
    Record(#[from] EndpointUrlError),
    /// A supervised task panicked.
    #[non_exhaustive]
    #[error("internal error: {reason}; please report it")]
    Internal {
        /// What happened.
        reason: String,
    },
}

impl From<ClientError> for AgentError {
    fn from(error: ClientError) -> Self {
        Self::Client(Arc::new(error))
    }
}

impl AgentError {
    /// The class of this error.
    #[must_use]
    pub fn kind(&self) -> AgentErrorKind {
        match self {
            Self::Store(_) => AgentErrorKind::Store,
            Self::Admission(_) => AgentErrorKind::Admission,
            Self::NoSuitableModel { .. } => AgentErrorKind::NoModel,
            Self::Config(_) => AgentErrorKind::Config,
            Self::Name(_) => AgentErrorKind::Name,
            Self::Skill(_) => AgentErrorKind::Skill,
            Self::Client(_) => AgentErrorKind::Client,
            Self::Record(_) => AgentErrorKind::Record,
            Self::Internal { .. } => AgentErrorKind::Internal,
        }
    }

    /// Whether trying again later can succeed: a busy session, no free slot, a locked store, or a transient
    /// client error.
    #[must_use]
    pub fn is_retryable(&self) -> bool {
        match self {
            Self::Admission(AdmissionError::SessionBusy | AdmissionError::NoSlot) => true,
            Self::Store(error) => error.kind() == StoreErrorKind::Locked,
            Self::Client(error) => error.is_transient(),
            _ => false,
        }
    }

    /// An internal error with a sanitized reason.
    pub(crate) fn internal(reason: &str) -> Self {
        Self::Internal {
            reason: echo(reason),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ids::NameKind;

    /// The variant names of `pub enum {name}` in `source`, read from the source text. Nothing is listed by hand,
    /// so a variant added to an enum has no way to escape the check: a variant is a line at four spaces of
    /// indent that starts with a capital letter, between the enum's opening line and the `}` at column 0.
    fn variants_of(source: &str, name: &str) -> Vec<String> {
        let opening = format!("pub enum {name} {{");
        let mut lines = source.lines().skip_while(|line| *line != opening);
        assert!(lines.next().is_some(), "no `{opening}` in the source");
        lines
            .take_while(|line| *line != "}")
            .filter(|line| line.starts_with("    ") && !line.starts_with("     "))
            .filter(|line| {
                line.trim_start()
                    .starts_with(|c: char| c.is_ascii_uppercase())
            })
            .map(|line| {
                line.trim_start()
                    .chars()
                    .take_while(|c| c.is_alphanumeric() || *c == '_')
                    .collect()
            })
            .collect()
    }

    /// Whether an entry of the page starts with `` `Enum::Variant` ``: the first thing in a paragraph, a list item
    /// or a table row. A mention in the middle of a sentence does not count.
    fn has_entry(page: &str, enum_name: &str, variant: &str) -> bool {
        let start = format!("`{enum_name}::{variant}`");
        page.lines().any(|line| {
            line.trim_start_matches(['|', '-', '*', ' '])
                .starts_with(&start)
        })
    }

    /// Every public error and reason enum has an entry per variant in `docs/errors.md` (D100, D110, UM3).
    #[test]
    fn errors_md_has_an_entry_for_every_variant_of_every_error_and_reason_enum() {
        let page = include_str!("../docs/errors.md");
        let sources: [(&str, &str, &[&str]); 10] = [
            (
                include_str!("toolkit/mod.rs"),
                "toolkit/mod.rs",
                &["ToolkitError", "ToolkitDropReason", "DormantReason"],
            ),
            (
                include_str!("error.rs"),
                "error.rs",
                &["AgentError", "StoreError"],
            ),
            (
                include_str!("outcome.rs"),
                "outcome.rs",
                &[
                    "StopReason",
                    "CancelReason",
                    "BudgetKind",
                    "InputRejection",
                    "Seam",
                ],
            ),
            (
                include_str!("policy/approval.rs"),
                "policy/approval.rs",
                &["DenyReason"],
            ),
            (
                include_str!("supervisor.rs"),
                "supervisor.rs",
                &["AdmissionError"],
            ),
            (
                include_str!("event.rs"),
                "event.rs",
                &[
                    "Warning",
                    "SkillHiddenReason",
                    "ResetReason",
                    "RevokeReason",
                ],
            ),
            (
                include_str!("session/record.rs"),
                "session/record.rs",
                &["SkipReason"],
            ),
            (include_str!("ids.rs"), "ids.rs", &["NameKind"]),
            (
                include_str!("skill/mod.rs"),
                "skill/mod.rs",
                &["SkillError"],
            ),
            (
                include_str!("tool/traits.rs"),
                "tool/traits.rs",
                &["ToolError"],
            ),
        ];
        let mut checked = 0;
        for (source, file, enums) in sources {
            for enum_name in enums {
                let variants = variants_of(source, enum_name);
                assert!(
                    !variants.is_empty(),
                    "{file}: no variants read for {enum_name}"
                );
                for variant in &variants {
                    assert!(
                        has_entry(page, enum_name, variant),
                        "errors.md has no entry that starts with `{enum_name}::{variant}` ({file})"
                    );
                    checked += 1;
                }
            }
        }
        // the classes are mentioned by their own names, in the entries of the errors they classify
        for enum_name in ["AgentErrorKind", "StoreErrorKind"] {
            let variants = variants_of(include_str!("error.rs"), enum_name);
            assert!(!variants.is_empty());
            for variant in &variants {
                assert!(
                    page.contains(&format!("{enum_name}::{variant}")),
                    "errors.md does not name {enum_name}::{variant}"
                );
            }
        }
        // a guard that reads nothing guards nothing
        assert!(checked >= 90, "only {checked} variants were checked");
        // the client's classes are linked, not copied
        assert!(page.contains("`ErrorKind`") && page.contains("`llm-discovery-client` crate"));
        // the two ideas the page must explain
        assert!(page.contains("NoSuitableModel") && page.contains("ModelFailed"));
        assert!(page.contains("first event"));
    }

    /// The reader finds what it should: a planted enum, an attribute and a doc line that look like variants but
    /// are not, and a mention that is not an entry.
    #[test]
    fn the_variant_reader_reads_names_and_the_entry_check_wants_the_start_of_a_line() {
        let source = "/// docs\n#[non_exhaustive]\npub enum Planted {\n    /// A.\n    #[error(\"x\")]\n    A,\n    /// B.\n    B {\n        /// field\n        n: u32,\n    },\n    C(u8),\n}\nenum Other {\n    D,\n}\n";
        assert_eq!(variants_of(source, "Planted"), ["A", "B", "C"]);
        let page = "`Planted::A`. Explained.\n- `Planted::B`: explained\n| `Planted::C` | explained |\nSee also `Planted::D` later.\n";
        assert!(has_entry(page, "Planted", "A"));
        assert!(has_entry(page, "Planted", "B"));
        assert!(has_entry(page, "Planted", "C"));
        assert!(
            !has_entry(page, "Planted", "D"),
            "a mention is not an entry"
        );
    }

    #[test]
    fn echo_sanitizes_and_caps_at_64_bytes() {
        let hostile = format!("{}\u{1b}[31m\n\u{202e}", "y".repeat(200));
        let shown = echo(&hostile);
        assert!(shown.len() <= 64 && shown.ends_with('…'));
        assert!(!shown.contains('\u{1b}') && !shown.contains('\n') && !shown.contains('\u{202e}'));
        assert_eq!(echo("short"), "short");
        assert_eq!(echo(&"x".repeat(64)), "x".repeat(64));
        assert_eq!(echo(&"x".repeat(65)).len(), 64);
        let wide = "\u{e9}".repeat(100);
        let shown = echo(&wide);
        assert!(shown.len() <= 64 && shown.ends_with('…'));
        assert_eq!(echo(&shown), shown);
    }

    #[test]
    fn question_mark_converts_every_error_into_agent_error() {
        fn chain() -> Result<(), AgentError> {
            let name = NameError::new(NameKind::Tool, "x", "rule");
            let skill = SkillError::Duplicate {
                name: "s".to_owned(),
            };
            let endpoint = llm_discovery::DiscoveredModel::at("not a url", "m").unwrap_err();
            let store = StoreError::Locked {
                id: SessionId::new("s").unwrap(),
            };
            let config = ConfigError::new("o", "r");
            let client =
                llm_discovery_client::ToolCall::new("1", "t", serde_json::json!("not json"))
                    .arguments_as::<u32>()
                    .unwrap_err();
            let _ = (name.clone(), skill.clone());
            let results: [Result<(), AgentError>; 6] = [
                Err(name.into()),
                Err(skill.into()),
                Err(endpoint.into()),
                Err(store.into()),
                Err(config.into()),
                Err(client.into()),
            ];
            let mut kinds = Vec::new();
            for result in results {
                if let Err(error) = result {
                    kinds.push(error.kind());
                }
            }
            assert_eq!(
                kinds,
                [
                    AgentErrorKind::Name,
                    AgentErrorKind::Skill,
                    AgentErrorKind::Record,
                    AgentErrorKind::Store,
                    AgentErrorKind::Config,
                    AgentErrorKind::Client
                ]
            );
            Ok(())
        }
        chain().unwrap();
    }

    #[test]
    fn kind_table() {
        let cases: [(AgentError, AgentErrorKind); 5] = [
            (AdmissionError::Closed.into(), AgentErrorKind::Admission),
            (
                AgentError::NoSuitableModel {
                    requirements: "r".to_owned(),
                },
                AgentErrorKind::NoModel,
            ),
            (
                AgentError::Internal {
                    reason: "x".to_owned(),
                },
                AgentErrorKind::Internal,
            ),
            (StoreError::backend("b").into(), AgentErrorKind::Store),
            (ConfigError::new("o", "r").into(), AgentErrorKind::Config),
        ];
        for (error, kind) in cases {
            assert_eq!(error.kind(), kind);
        }
    }

    #[test]
    fn retryable_table() {
        assert!(AgentError::from(AdmissionError::SessionBusy).is_retryable());
        assert!(AgentError::from(AdmissionError::NoSlot).is_retryable());
        assert!(!AgentError::from(AdmissionError::Closed).is_retryable());
        assert!(
            AgentError::from(StoreError::Locked {
                id: SessionId::new("s").unwrap()
            })
            .is_retryable()
        );
        assert!(!AgentError::from(StoreError::backend("b")).is_retryable());
        assert!(!AgentError::from(ConfigError::new("o", "r")).is_retryable());
        assert!(
            !AgentError::NoSuitableModel {
                requirements: String::new()
            }
            .is_retryable()
        );
        assert!(
            !AgentError::Internal {
                reason: String::new()
            }
            .is_retryable()
        );
        assert!(!AgentError::from(NameError::new(NameKind::Tool, "x", "r")).is_retryable());
    }

    #[test]
    fn store_error_kinds_and_backend_sanitizing() {
        assert_eq!(StoreError::backend("x\u{1b}[0m y").to_string(), "x[0m y");
        let io_error = StoreError::Io {
            op: "open",
            path: PathBuf::from("/tmp/x"),
            source: Arc::new(io::Error::other("boom")),
        };
        assert_eq!(io_error.kind(), StoreErrorKind::Io);
        assert!(io_error.to_string().contains("open"));
        assert!(std::error::Error::source(&io_error).is_some());
        let kinds = [
            StoreError::Corrupt {
                path: PathBuf::from("p"),
                line: 3,
                why: SkipReason::Checksum,
            }
            .kind(),
            StoreError::TooLarge { bytes: 2, limit: 1 }.kind(),
            StoreError::Unsafe {
                path: PathBuf::from("p"),
                why: "symlink",
            }
            .kind(),
        ];
        assert_eq!(
            kinds,
            [
                StoreErrorKind::Corrupt,
                StoreErrorKind::TooLarge,
                StoreErrorKind::Unsafe
            ]
        );
    }

    #[test]
    fn display_snapshots() {
        let errors: Vec<String> = vec![
            StoreError::Io {
                op: "open",
                path: PathBuf::from("/s/a.jsonl"),
                source: Arc::new(io::Error::other("disk gone")),
            }
            .to_string(),
            StoreError::Corrupt {
                path: PathBuf::from("/s/a.jsonl"),
                line: 7,
                why: SkipReason::Checksum,
            }
            .to_string(),
            StoreError::Locked {
                id: SessionId::new("demo").unwrap(),
            }
            .to_string(),
            StoreError::TooLarge {
                bytes: 2_000_000,
                limit: 1_048_576,
            }
            .to_string(),
            StoreError::Unsafe {
                path: PathBuf::from("/s"),
                why: "it is a symlink",
            }
            .to_string(),
            StoreError::backend("the database is down").to_string(),
            AgentError::NoSuitableModel {
                requirements: "features: tools".to_owned(),
            }
            .to_string(),
            AgentError::Internal {
                reason: "a task panicked".to_owned(),
            }
            .to_string(),
            AdmissionError::SessionBusy.to_string(),
            AdmissionError::NoSlot.to_string(),
            AdmissionError::Closed.to_string(),
            ConfigError::new(
                "notices.fence_summary",
                "the template needs exactly one '{text}' slot",
            )
            .to_string(),
        ];
        insta::assert_json_snapshot!("error_display", errors);
    }

    #[test]
    fn errors_are_clone_send_sync() {
        static_assertions::assert_impl_all!(AgentError: Clone, Send, Sync, std::error::Error);
        static_assertions::assert_impl_all!(StoreError: Clone, Send, Sync, std::error::Error);
        static_assertions::assert_impl_all!(ConfigError: Clone, Send, Sync, std::error::Error);
    }
}
