//! Identifiers and time (TRD 4.2): validated name newtypes, generated ids and the millisecond [`Timestamp`].

use std::borrow::Borrow;
use std::collections::hash_map::RandomState;
use std::fmt;
use std::future::Future;
use std::hash::BuildHasher;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::error::echo;

/// A boxed, sendable future, the return type of every async seam trait (D20).
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// The longest `SessionId` and `ToolName`, in bytes.
const MAX_NAME_BYTES: usize = 64;
/// The longest `IdempotencyKey`, in bytes.
const MAX_KEY_BYTES: usize = 128;
/// The longest `ToolkitName`, in bytes.
const MAX_TOOLKIT_NAME_BYTES: usize = 32;

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn next_counter() -> u64 {
    COUNTER.fetch_add(1, Ordering::Relaxed)
}

/// A random 64-bit value from the standard library's per-process random hash keys.
fn random_u64(salt: u64) -> u64 {
    RandomState::new().hash_one(salt)
}

/// What kind of name a [`NameError`] is about.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NameKind {
    /// A [`SessionId`].
    Session,
    /// A [`ToolName`].
    Tool,
    /// A `SkillName`.
    Skill,
    /// An [`IdempotencyKey`].
    IdempotencyKey,
    /// A tool-source prefix.
    SourcePrefix,
    /// A [`ToolkitName`].
    Toolkit,
}

impl fmt::Display for NameKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Session => "session",
            Self::Tool => "tool",
            Self::Skill => "skill",
            Self::IdempotencyKey => "idempotency key",
            Self::SourcePrefix => "source prefix",
            Self::Toolkit => "toolkit",
        })
    }
}

/// One error for every name rule (D100). `value` is sanitized and capped (64 bytes) at construction.
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::{NameKind, SessionId};
///
/// let error = SessionId::new("../etc").unwrap_err();
/// assert_eq!(error.kind, NameKind::Session);
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("invalid {kind} name '{value}': {rule}")]
pub struct NameError {
    /// Which kind of name was refused.
    pub kind: NameKind,
    /// The refused value, sanitized and capped.
    pub value: String,
    /// The rule it broke, with the fix.
    pub rule: &'static str,
}

impl NameError {
    /// An error for `value`, which is sanitized and capped here.
    pub fn new(kind: NameKind, value: &str, rule: &'static str) -> Self {
        Self {
            kind,
            value: echo(value),
            rule,
        }
    }
}

const SESSION_RULE: &str = "use 1 to 64 characters from A-Z, a-z, 0-9, '_' and '-'";
const TOOL_RULE: &str = "use 1 to 64 characters from A-Z, a-z, 0-9, '_' and '-'";
const TOOLKIT_RULE: &str =
    "use 1 to 32 characters from a-z, 0-9, '_' and '-', starting with a lowercase letter";
const KEY_RULE: &str = "use 1 to 128 visible ASCII characters (no spaces or control characters)";

const DEVICE_RULE: &str = "'CON', 'PRN', 'AUX', 'NUL', 'COM1'-'COM9' and 'LPT1'-'LPT9' are reserved file names on Windows; pick another id";

/// Whether `name` is a Windows device name (case-insensitive). Ids cannot contain `.`, so the stem is the whole id.
fn is_device_name(name: &str) -> bool {
    let upper = name.to_ascii_uppercase();
    matches!(upper.as_str(), "CON" | "PRN" | "AUX" | "NUL")
        || ["COM", "LPT"].iter().any(|prefix| {
            upper
                .strip_prefix(prefix)
                .is_some_and(|digit| matches!(digit.as_bytes(), [b'1'..=b'9']))
        })
}

fn is_name_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'-'
}

fn check_name(kind: NameKind, value: &str, rule: &'static str) -> Result<(), NameError> {
    let ok = !value.is_empty() && value.len() <= MAX_NAME_BYTES && value.bytes().all(is_name_char);
    if ok {
        Ok(())
    } else {
        Err(NameError::new(kind, value, rule))
    }
}

/// Identifies a session. `[A-Za-z0-9_-]{1,64}`; it is also a file-name stem, so it cannot traverse paths.
/// Not a secret (D106).
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::SessionId;
///
/// let id = SessionId::new("demo")?;
/// assert_eq!(id.as_str(), "demo");
/// assert_eq!(SessionId::generate().as_str().len(), 22);
/// # Ok::<(), llm_discovery_agent_core::NameError>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct SessionId(String);

impl SessionId {
    /// Validates `id` against `[A-Za-z0-9_-]{1,64}`, and refuses the file names Windows reserves (`CON`, `PRN`,
    /// `AUX`, `NUL`, `COM1`-`COM9`, `LPT1`-`LPT9`, in any case), because the id is also a file-name stem.
    pub fn new(id: impl Into<String>) -> Result<Self, NameError> {
        let id = id.into();
        check_name(NameKind::Session, &id, SESSION_RULE)?;
        if is_device_name(&id) {
            return Err(NameError::new(NameKind::Session, &id, DEVICE_RULE));
        }
        Ok(Self(id))
    }

    /// A fresh 22-character id from the clock, a counter and the standard library's random keys.
    #[must_use]
    pub fn generate() -> Self {
        const ALPHABET: &[u8; 62] =
            b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
        let now = Timestamp::now().as_millis();
        let counter = next_counter();
        let mut state = [
            random_u64(now ^ counter.rotate_left(32)),
            random_u64(counter ^ now.rotate_left(17)),
        ];
        let mut out = String::with_capacity(22);
        for i in 0..22 {
            let word = &mut state[i % 2];
            let digit = usize::try_from(*word % 62).unwrap_or(0);
            *word /= 62;
            if *word == 0 {
                *word = random_u64(now.wrapping_add(i as u64));
            }
            out.push(char::from(ALPHABET[digit]));
        }
        Self(out)
    }

    /// The id as text.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for SessionId {
    type Error = NameError;
    fn try_from(value: String) -> Result<Self, NameError> {
        Self::new(value)
    }
}

impl From<SessionId> for String {
    fn from(id: SessionId) -> String {
        id.0
    }
}

impl fmt::Display for SessionId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// The name of a tool. `[A-Za-z0-9_-]{1,64}`, the common function-name rule.
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::ToolName;
///
/// let name = ToolName::new("weather")?;
/// assert!(name == *"weather");
/// assert_eq!(name.to_string(), "weather");
/// # Ok::<(), llm_discovery_agent_core::NameError>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct ToolName(String);

impl ToolName {
    /// Validates `name` against `[A-Za-z0-9_-]{1,64}`.
    pub fn new(name: impl Into<String>) -> Result<Self, NameError> {
        let name = name.into();
        check_name(NameKind::Tool, &name, TOOL_RULE)?;
        Ok(Self(name))
    }

    /// The name as text.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for ToolName {
    type Error = NameError;
    fn try_from(value: String) -> Result<Self, NameError> {
        Self::new(value)
    }
}

impl From<ToolName> for String {
    fn from(name: ToolName) -> String {
        name.0
    }
}

impl AsRef<str> for ToolName {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl Borrow<str> for ToolName {
    fn borrow(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ToolName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Names a [`Toolkit`](crate::Toolkit): `^[a-z][a-z0-9_-]{0,31}$`. It is lowercase, so a word search matches it
/// exactly (D172).
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::ToolkitName;
///
/// assert!(ToolkitName::new("fs").is_ok());
/// assert!(ToolkitName::new("Fs").is_err());
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct ToolkitName(String);

impl ToolkitName {
    /// Validates `name` against `^[a-z][a-z0-9_-]{0,31}$`.
    pub fn new(name: impl Into<String>) -> Result<Self, NameError> {
        let name = name.into();
        let bytes = name.as_bytes();
        let ok = !bytes.is_empty()
            && bytes.len() <= MAX_TOOLKIT_NAME_BYTES
            && bytes[0].is_ascii_lowercase()
            && bytes
                .iter()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'_' || *b == b'-');
        if ok {
            Ok(Self(name))
        } else {
            Err(NameError::new(NameKind::Toolkit, &name, TOOLKIT_RULE))
        }
    }

    /// The name as text.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for ToolkitName {
    type Error = NameError;
    fn try_from(value: String) -> Result<Self, NameError> {
        Self::new(value)
    }
}

impl From<ToolkitName> for String {
    fn from(name: ToolkitName) -> String {
        name.0
    }
}

impl fmt::Display for ToolkitName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl PartialEq<str> for ToolName {
    fn eq(&self, other: &str) -> bool {
        self.0 == other
    }
}

impl PartialEq<&str> for ToolName {
    fn eq(&self, other: &&str) -> bool {
        self.0 == *other
    }
}

/// Identifies one turn. Generated as `t_<ms>_<counter>`.
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::TurnId;
///
/// assert!(TurnId::generate().as_str().starts_with("t_"));
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TurnId(String);

impl TurnId {
    /// A fresh id.
    #[must_use]
    pub fn generate() -> Self {
        Self(format!(
            "t_{}_{}",
            Timestamp::now().as_millis(),
            next_counter()
        ))
    }

    /// An id from stored text (a record read back from a store).
    #[must_use]
    pub fn from_string(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    /// The id as text.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for TurnId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Identifies one approval request. Generated as `ap_<counter>_<random>`, unique per process (D79).
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::ApprovalId;
///
/// assert_ne!(ApprovalId::generate(), ApprovalId::generate());
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ApprovalId(String);

impl ApprovalId {
    /// A fresh id.
    #[must_use]
    pub fn generate() -> Self {
        let counter = next_counter();
        Self(format!("ap_{counter}_{:016x}", random_u64(counter)))
    }

    /// The id as text.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ApprovalId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// A record's sequence number: strictly increasing within a session, gaps allowed (D86).
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::Seq;
///
/// assert!(Seq(2) > Seq(1));
/// ```
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default, Serialize, Deserialize,
)]
pub struct Seq(pub u64);

/// A tool call's id as a log field: only a short id made of letters, digits and `_ - . :` is accepted, so a
/// model cannot put text of its own into a log line through it. Anything else is not logged (`CallId::of` is
/// `None`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CallId(String);

impl CallId {
    /// The id, or `None` when it is empty, over 64 bytes or holds any other character.
    pub(crate) fn of(id: &str) -> Option<Self> {
        let fine = !id.is_empty()
            && id.len() <= MAX_NAME_BYTES
            && id
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | ':'));
        fine.then(|| Self(id.to_owned()))
    }

    /// The id.
    pub(crate) fn as_str(&self) -> &str {
        &self.0
    }
}

/// A caller-chosen key that makes a turn input idempotent: 1 to 128 visible ASCII characters.
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::IdempotencyKey;
///
/// let key = IdempotencyKey::new("msg-42")?;
/// assert_eq!(key.as_str(), "msg-42");
/// # Ok::<(), llm_discovery_agent_core::NameError>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct IdempotencyKey(String);

impl IdempotencyKey {
    /// Validates `key`: 1 to 128 characters in `!`..`~`.
    pub fn new(key: impl Into<String>) -> Result<Self, NameError> {
        let key = key.into();
        let ok = !key.is_empty()
            && key.len() <= MAX_KEY_BYTES
            && key.bytes().all(|b| b.is_ascii_graphic());
        if ok {
            Ok(Self(key))
        } else {
            Err(NameError::new(NameKind::IdempotencyKey, &key, KEY_RULE))
        }
    }

    /// The key as text.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for IdempotencyKey {
    type Error = NameError;
    fn try_from(value: String) -> Result<Self, NameError> {
        Self::new(value)
    }
}

impl From<IdempotencyKey> for String {
    fn from(key: IdempotencyKey) -> String {
        key.0
    }
}

/// A point in time as Unix milliseconds. `Display` is RFC 3339 UTC (D19).
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::Timestamp;
///
/// assert_eq!(Timestamp::from_millis(0).to_string(), "1970-01-01T00:00:00.000Z");
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Timestamp(u64);

impl Timestamp {
    /// The current time. A clock before 1970 gives 0.
    #[must_use]
    pub fn now() -> Self {
        Self::from(SystemTime::now())
    }

    /// From Unix milliseconds.
    #[must_use]
    pub fn from_millis(ms: u64) -> Self {
        Self(ms)
    }

    /// The Unix milliseconds.
    #[must_use]
    pub fn as_millis(self) -> u64 {
        self.0
    }

    /// As a [`SystemTime`].
    #[must_use]
    pub fn to_system_time(self) -> SystemTime {
        UNIX_EPOCH + Duration::from_millis(self.0)
    }
}

impl From<SystemTime> for Timestamp {
    fn from(time: SystemTime) -> Self {
        let ms = time.duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis());
        Self(u64::try_from(ms).unwrap_or(u64::MAX))
    }
}

/// Days since 1970-01-01 to a civil (year, month, day), by Howard Hinnant's algorithm.
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = u32::try_from(doy - (153 * mp + 2) / 5 + 1).unwrap_or(1);
    let month = u32::try_from(if mp < 10 { mp + 3 } else { mp - 9 }).unwrap_or(1);
    (if month <= 2 { year + 1 } else { year }, month, day)
}

impl fmt::Display for Timestamp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let total_secs = self.0 / 1_000;
        let millis = self.0 % 1_000;
        let days = i64::try_from(total_secs / 86_400).unwrap_or(i64::MAX / 86_400);
        let secs_of_day = total_secs % 86_400;
        let (year, month, day) = civil_from_days(days);
        write!(
            f,
            "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}.{millis:03}Z",
            secs_of_day / 3_600,
            secs_of_day % 3_600 / 60,
            secs_of_day % 60
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn session_id_rejections_name_the_kind() {
        let long = "a".repeat(65);
        let bad = [
            "..",
            "../x",
            "a/b",
            "a\\b",
            ".",
            "",
            long.as_str(),
            "a\0b",
            "\u{ff41}",
            "\u{430}",
        ];
        for value in bad {
            let error = SessionId::new(value).unwrap_err();
            assert_eq!(error.kind, NameKind::Session, "{value:?}");
            assert!(SessionId::try_from(value.to_string()).is_err());
            let json = serde_json::to_string(value).unwrap();
            assert!(
                serde_json::from_str::<SessionId>(&json).is_err(),
                "{value:?}"
            );
        }
        assert!(SessionId::new("a".repeat(64)).is_ok());
        assert!(SessionId::new("Az09_-").is_ok());
    }

    #[test]
    fn windows_device_names_are_refused_in_any_case() {
        for value in [
            "CON", "con", "Prn", "AUX", "nul", "COM1", "com9", "LPT1", "lpt9", "Lpt5",
        ] {
            let error = SessionId::new(value).unwrap_err();
            assert_eq!(error.kind, NameKind::Session, "{value:?}");
            assert!(error.rule.contains("Windows"), "{value:?}");
            let json = serde_json::to_string(value).unwrap();
            assert!(serde_json::from_str::<SessionId>(&json).is_err());
        }
        for value in [
            "COM0", "COM10", "LPT", "COM", "CONSOLE", "con1", "aux-1", "nul_", "my-con",
        ] {
            assert!(SessionId::new(value).is_ok(), "{value:?}");
        }
    }

    #[test]
    fn tool_name_follows_the_same_rule_and_traits() {
        assert!(ToolName::new("a".repeat(65)).is_err());
        assert!(ToolName::new("has space").is_err());
        let name = ToolName::new("weather").unwrap();
        assert_eq!(name.as_str(), "weather");
        assert_eq!(name.as_ref() as &str, "weather");
        let borrowed: &str = std::borrow::Borrow::borrow(&name);
        assert_eq!(borrowed, "weather");
        assert_eq!(name.to_string(), "weather");
        assert!(name == *"weather");
        assert!(name != *"other");
        assert!(name == "weather");
        assert_eq!(serde_json::to_string(&name).unwrap(), "\"weather\"");
        assert_eq!(String::from(name), "weather");
    }

    #[test]
    fn idempotency_key_takes_visible_ascii() {
        assert!(IdempotencyKey::new("a".repeat(128)).is_ok());
        assert_eq!(
            IdempotencyKey::new("a".repeat(129)).unwrap_err().kind,
            NameKind::IdempotencyKey
        );
        assert!(IdempotencyKey::new("").is_err());
        assert!(IdempotencyKey::new("has space").is_err());
        assert!(IdempotencyKey::new("tab\t").is_err());
        assert!(IdempotencyKey::new("\u{e9}").is_err());
        assert!(IdempotencyKey::new("!~").is_ok());
        assert!(serde_json::from_str::<IdempotencyKey>("\"a b\"").is_err());
    }

    #[test]
    fn generated_ids_have_their_shapes() {
        let id = SessionId::generate();
        assert_eq!(id.as_str().len(), 22);
        assert!(SessionId::new(id.as_str()).is_ok());
        assert_ne!(SessionId::generate(), SessionId::generate());
        let turn = TurnId::generate();
        assert!(turn.as_str().starts_with("t_"));
        assert_ne!(turn, TurnId::generate());
        let approval = ApprovalId::generate();
        assert!(approval.as_str().starts_with("ap_"));
        assert_ne!(approval, ApprovalId::generate());
        assert_eq!(TurnId::from_string("t_1_2").to_string(), "t_1_2");
    }

    #[test]
    fn timestamp_display_matches_known_dates() {
        let table: [(u64, &str); 6] = [
            (0, "1970-01-01T00:00:00.000Z"),
            (951_782_400_000, "2000-02-29T00:00:00.000Z"),
            (1_000_000_000_123, "2001-09-09T01:46:40.123Z"),
            (1_709_251_199_999, "2024-02-29T23:59:59.999Z"),
            (1_735_689_600_000, "2025-01-01T00:00:00.000Z"),
            (4_102_444_800_000, "2100-01-01T00:00:00.000Z"),
        ];
        for (ms, text) in table {
            assert_eq!(Timestamp::from_millis(ms).to_string(), text);
        }
    }

    #[test]
    fn timestamp_converts_to_and_from_system_time() {
        let ts = Timestamp::from_millis(1_500);
        assert_eq!(ts.as_millis(), 1_500);
        assert_eq!(Timestamp::from(ts.to_system_time()), ts);
        assert!(Timestamp::now().as_millis() > 1_700_000_000_000);
        assert_eq!(
            Timestamp::from(UNIX_EPOCH - Duration::from_secs(1)).as_millis(),
            0
        );
        assert_eq!(serde_json::to_string(&ts).unwrap(), "1500");
    }

    #[test]
    fn name_error_display_is_sanitized_and_capped() {
        let long = format!("{}\u{1b}[31m\n\u{202e}", "x".repeat(200));
        let error = SessionId::new(long).unwrap_err();
        let shown = error.to_string();
        assert!(!shown.contains('\u{1b}') && !shown.contains('\n') && !shown.contains('\u{202e}'));
        assert!(error.value.len() <= 64 && error.value.ends_with('…'));
        assert!(shown.contains("session") && shown.contains("A-Z"));
    }
}
