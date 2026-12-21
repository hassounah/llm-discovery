//! Session records and load reports (TRD 4.12). **Format v1 is frozen here**: every serialized shape is pinned
//! by insta snapshots.

use llm_discovery_client::Message;
use serde::{Deserialize, Serialize};

use crate::ids::{IdempotencyKey, Seq, SessionId, Timestamp, TurnId};
use crate::outcome::{StopReason, UsageTotals};
use crate::run::Provenance;
use crate::skill::SkillName;
use crate::toolkit::LoadedToolkit;

/// How a stored message ended abnormally (D85, D92).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecordFinish {
    /// The reply was cut off by a cancel, a deadline or a stalled consumer.
    Interrupted,
    /// The turn ended on the step limit.
    StepLimit,
    /// The reply hit the token limit.
    LengthLimit,
    /// The reply was cut to fit the record cap.
    Truncated,
    /// A marker this version does not know, read from a record a newer version wrote.
    #[serde(other)]
    Unknown,
}

/// What a compaction did.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct CompactionStats {
    /// Records folded into the summary.
    pub records_folded: u32,
    /// Estimated tokens before.
    pub tokens_before: u64,
    /// Estimated tokens after.
    pub tokens_after: u64,
}

impl CompactionStats {
    /// Stats for a compaction.
    #[must_use]
    pub fn new(records_folded: u32, tokens_before: u64, tokens_after: u64) -> Self {
        Self {
            records_folded,
            tokens_before,
            tokens_after,
        }
    }
}

/// One stored record. `Debug` prints content: do not log it at levels you ship (D105).
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::{Record, Seq};
///
/// let record: Record = serde_json::from_str(r#"{"type":"reset","seq":3,"at_ms":0}"#).unwrap();
/// assert_eq!(record.seq(), Seq(3));
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Record {
    /// A message of the conversation.
    #[non_exhaustive]
    Message {
        /// The sequence number.
        seq: Seq,
        /// When it was stored.
        #[serde(rename = "at_ms")]
        at: Timestamp,
        /// The turn it belongs to.
        turn: TurnId,
        /// The message.
        message: Message,
        /// Who produced the input.
        #[serde(default)]
        provenance: Provenance,
        /// The caller's idempotency key.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        idempotency_key: Option<IdempotencyKey>,
        /// How the message ended abnormally.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        finish: Option<RecordFinish>,
        /// The skill, when this is a loaded body (D75).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        skill: Option<SkillName>,
        /// Set on the first record of a turn that retried the human message at this `seq`: the replies after
        /// that message are superseded, and the projection leaves them out.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        retry_of: Option<Seq>,
    },
    /// A summary that replaces older records (D87).
    #[non_exhaustive]
    Compaction {
        /// The sequence number.
        seq: Seq,
        /// When it was stored.
        #[serde(rename = "at_ms")]
        at: Timestamp,
        /// The summary text.
        summary: String,
        /// The first record that stays.
        kept_from: Seq,
        /// What it did.
        stats: CompactionStats,
        /// The loaded toolkits at this point (D177). Absent for an agent with no toolkits and in files written
        /// before toolkits. Read leniently: see `lenient_toolkits`.
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            deserialize_with = "lenient_toolkits"
        )]
        toolkits: Option<Vec<LoadedToolkit>>,
    },
    /// The end of a turn.
    #[non_exhaustive]
    TurnEnd {
        /// The sequence number.
        seq: Seq,
        /// When it was stored.
        #[serde(rename = "at_ms")]
        at: Timestamp,
        /// The turn.
        turn: TurnId,
        /// Why it ended.
        stop: StopReason,
        /// What it used.
        usage: UsageTotals,
        /// Whether the end was written by recovery (D84).
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        recovered: bool,
        /// The loaded toolkits at the end of the turn (D177). Absent for an agent with no toolkits and in files
        /// written before toolkits. Read leniently: see `lenient_toolkits`.
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            deserialize_with = "lenient_toolkits"
        )]
        toolkits: Option<Vec<LoadedToolkit>>,
    },
    /// Hides everything before it from the model (D87).
    #[non_exhaustive]
    Reset {
        /// The sequence number.
        seq: Seq,
        /// When it was stored.
        #[serde(rename = "at_ms")]
        at: Timestamp,
    },
}

impl Record {
    /// The sequence number.
    #[must_use]
    pub fn seq(&self) -> Seq {
        match self {
            Self::Message { seq, .. }
            | Self::Compaction { seq, .. }
            | Self::TurnEnd { seq, .. }
            | Self::Reset { seq, .. } => *seq,
        }
    }

    /// When it was stored.
    #[must_use]
    pub fn at(&self) -> Timestamp {
        match self {
            Self::Message { at, .. }
            | Self::Compaction { at, .. }
            | Self::TurnEnd { at, .. }
            | Self::Reset { at, .. } => *at,
        }
    }
}

/// The most loaded toolkits a record keeps.
pub(crate) const MAX_RECORD_TOOLKITS: usize = 64;

/// Reads the `toolkits` field of a record without ever failing the record (D177, P-SEC-M5). The field is data
/// from a file, so it is not trusted: an entry that does not decode as a `LoadedToolkit` (a bad name, a wrong
/// type) is dropped; the first occurrence of each name wins; at most 64 are kept. A value that is not a list
/// reads as absent.
fn lenient_toolkits<'de, D>(deserializer: D) -> Result<Option<Vec<LoadedToolkit>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    deserializer.deserialize_any(ToolkitsVisitor)
}

/// Reads the list one entry at a time and stops decoding at [`MAX_RECORD_TOOLKITS`] kept entries (the rest is
/// skipped without being built), so a hostile list of any length costs a bounded amount of memory.
struct ToolkitsVisitor;

impl<'de> serde::de::Visitor<'de> for ToolkitsVisitor {
    type Value = Option<Vec<LoadedToolkit>>;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a list of loaded toolkits")
    }

    fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
    where
        A: serde::de::SeqAccess<'de>,
    {
        let mut kept: Vec<LoadedToolkit> = Vec::new();
        let mut any_entry = false;
        while kept.len() < MAX_RECORD_TOOLKITS {
            let Some(item) = seq.next_element::<serde_json::Value>()? else {
                break;
            };
            any_entry = true;
            let Ok(entry) = serde_json::from_value::<LoadedToolkit>(item) else {
                continue;
            };
            if kept.iter().all(|seen| seen.name != entry.name) {
                kept.push(entry);
            }
        }
        while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {}
        // a list with entries of which none could be read is damaged data, not "recorded as empty": it reads as
        // absent, so the restore falls back to the snapshot before it instead of unloading everything
        if any_entry && kept.is_empty() {
            return Ok(None);
        }
        Ok(Some(kept))
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: serde::de::MapAccess<'de>,
    {
        while map
            .next_entry::<serde::de::IgnoredAny, serde::de::IgnoredAny>()?
            .is_some()
        {}
        Ok(None)
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
        Ok(None)
    }
}

/// The `type` tags of the record kinds this version reads. A stored line with another tag is
/// `SkipReason::UnknownType`; a line with one of these tags that does not parse is `SkipReason::Parse`, and its
/// `seq` still counts, so a damaged record is not mistaken for a gap (H2).
#[cfg_attr(not(feature = "file-store"), allow(dead_code))] // read by the file store
pub(crate) const RECORD_TYPES: [&str; 4] = ["message", "compaction", "turn_end", "reset"];

/// Whether `tag` names a record kind this version reads.
#[cfg_attr(not(feature = "file-store"), allow(dead_code))] // used by the file store
pub(crate) fn is_known_record_type(tag: &str) -> bool {
    RECORD_TYPES.contains(&tag)
}

/// What a caller appends; the store assigns `seq` and `at`. Appending `Reset` or `Compaction` is atomic (D87).
/// `Debug` prints content (D105).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum NewRecord {
    /// A message.
    #[non_exhaustive]
    Message {
        /// The turn.
        turn: TurnId,
        /// The message.
        message: Message,
        /// Who produced the input.
        provenance: Provenance,
        /// The idempotency key.
        idempotency_key: Option<IdempotencyKey>,
        /// How it ended abnormally.
        finish: Option<RecordFinish>,
        /// The skill, for a loaded body.
        skill: Option<SkillName>,
        /// The human message this turn retries.
        retry_of: Option<Seq>,
    },
    /// A compaction.
    #[non_exhaustive]
    Compaction {
        /// The summary.
        summary: String,
        /// The first record that stays.
        kept_from: Seq,
        /// What it did.
        stats: CompactionStats,
        /// The loaded toolkits, when the agent has toolkits.
        toolkits: Option<Vec<LoadedToolkit>>,
    },
    /// The end of a turn.
    #[non_exhaustive]
    TurnEnd {
        /// The turn.
        turn: TurnId,
        /// Why it ended.
        stop: StopReason,
        /// What it used.
        usage: UsageTotals,
        /// Whether recovery wrote it.
        recovered: bool,
        /// The loaded toolkits, when the agent has toolkits.
        toolkits: Option<Vec<LoadedToolkit>>,
    },
    /// A reset.
    Reset,
}

impl NewRecord {
    /// A plain message of `turn`.
    #[must_use]
    pub fn message(turn: TurnId, message: Message) -> Self {
        Self::Message {
            turn,
            message,
            provenance: Provenance::User,
            idempotency_key: None,
            finish: None,
            skill: None,
            retry_of: None,
        }
    }

    /// Marks a message record as the first of a turn that retries the human message at `of`; other kinds are
    /// returned unchanged.
    #[must_use]
    pub fn with_retry_of(mut self, of: Seq) -> Self {
        if let Self::Message { retry_of, .. } = &mut self {
            *retry_of = Some(of);
        }
        self
    }

    /// A turn end that was written in the normal course.
    #[must_use]
    pub fn turn_end(turn: TurnId, stop: StopReason, usage: UsageTotals) -> Self {
        Self::TurnEnd {
            turn,
            stop,
            usage,
            recovered: false,
            toolkits: None,
        }
    }

    /// A compaction record.
    #[must_use]
    pub fn compaction(summary: impl Into<String>, kept_from: Seq, stats: CompactionStats) -> Self {
        Self::Compaction {
            summary: summary.into(),
            kept_from,
            stats,
            toolkits: None,
        }
    }

    /// Sets the loaded toolkits of a turn end or a compaction; other kinds are returned unchanged. `Some`, even
    /// when empty, says the agent has toolkits and none is loaded.
    #[must_use]
    pub fn with_toolkits(mut self, loaded: Vec<LoadedToolkit>) -> Self {
        if let Self::TurnEnd { toolkits, .. } | Self::Compaction { toolkits, .. } = &mut self {
            *toolkits = Some(loaded);
        }
        self
    }

    /// Sets the provenance of a message record; other kinds are returned unchanged.
    #[must_use]
    pub fn with_provenance(mut self, value: Provenance) -> Self {
        if let Self::Message { provenance, .. } = &mut self {
            *provenance = value;
        }
        self
    }

    /// Sets the idempotency key of a message record; other kinds are returned unchanged.
    #[must_use]
    pub fn with_idempotency_key(mut self, value: IdempotencyKey) -> Self {
        if let Self::Message {
            idempotency_key, ..
        } = &mut self
        {
            *idempotency_key = Some(value);
        }
        self
    }

    /// Sets the finish marker of a message record; other kinds are returned unchanged.
    #[must_use]
    pub fn with_finish(mut self, value: RecordFinish) -> Self {
        if let Self::Message { finish, .. } = &mut self {
            *finish = Some(value);
        }
        self
    }

    /// Marks a message record as a loaded skill body; other kinds are returned unchanged.
    #[must_use]
    pub fn with_skill(mut self, value: SkillName) -> Self {
        if let Self::Message { skill, .. } = &mut self {
            *skill = Some(value);
        }
        self
    }

    /// Marks a turn end as written by recovery; other kinds are returned unchanged.
    #[must_use]
    pub fn with_recovered(mut self, value: bool) -> Self {
        if let Self::TurnEnd { recovered, .. } = &mut self {
            *recovered = value;
        }
        self
    }

    /// The stored form, with the sequence number and time a store assigns.
    #[must_use]
    pub fn into_record(self, seq: Seq, at: Timestamp) -> Record {
        match self {
            Self::Message {
                turn,
                message,
                provenance,
                idempotency_key,
                finish,
                skill,
                retry_of,
            } => Record::Message {
                seq,
                at,
                turn,
                message,
                provenance,
                idempotency_key,
                finish,
                skill,
                retry_of,
            },
            Self::Compaction {
                summary,
                kept_from,
                stats,
                toolkits,
            } => Record::Compaction {
                seq,
                at,
                summary,
                kept_from,
                stats,
                toolkits,
            },
            Self::TurnEnd {
                turn,
                stop,
                usage,
                recovered,
                toolkits,
            } => Record::TurnEnd {
                seq,
                at,
                turn,
                stop,
                usage,
                recovered,
                toolkits,
            },
            Self::Reset => Record::Reset { seq, at },
        }
    }
}

/// The live window of a session. `Debug` prints content (D105).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct SessionState {
    /// The session, once known.
    pub id: Option<SessionId>,
    /// The live window: the current generation, from `kept_from`.
    pub records: Vec<Record>,
    /// The rolling summary, when there is one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
    /// The highest sequence number.
    pub last_seq: Seq,
    /// The generation (D87); 0 for stores without generations.
    pub generation: u32,
    /// The sum of every `TurnEnd` in the current generation.
    pub usage: UsageTotals,
}

impl SessionState {
    /// An empty state for `id`.
    #[must_use]
    pub fn new(id: SessionId) -> Self {
        Self {
            id: Some(id),
            usage: UsageTotals::new(),
            ..Self::default()
        }
    }

    /// The snapshot of loaded toolkits that the next turn restores (§3.8): the last `toolkits` field of a turn
    /// end or compaction in the live window. Empty when there is none.
    #[must_use]
    pub fn loaded_toolkits(&self) -> Vec<LoadedToolkit> {
        super::project::loaded_toolkits(self)
    }
}

/// Why a stored line was skipped (D45, D86, D87).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SkipReason {
    /// The checksum did not match.
    Checksum,
    /// The line did not parse.
    Parse,
    /// The sequence number did not rise.
    SeqOutOfOrder,
    /// A record type from a newer version.
    UnknownType,
    /// The line was over the cap.
    TooLong,
    /// The last line was cut short.
    TornTail,
    /// The head named a generation that is missing.
    MissingGeneration,
    /// The head was missing or invalid.
    Head,
}

/// One skipped line.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SkippedLine {
    /// The line number.
    pub line: u64,
    /// Its sequence number, when it could be read.
    #[serde(default)]
    pub seq: Option<Seq>,
    /// Why it was skipped.
    pub why: SkipReason,
}

impl SkippedLine {
    /// A skipped line.
    #[must_use]
    pub fn new(line: u64, seq: Option<Seq>, why: SkipReason) -> Self {
        Self { line, seq, why }
    }
}

/// A jump in the sequence numbers (D86).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SeqGap {
    /// The last number before the jump.
    pub after: Seq,
    /// The number after it.
    pub next: Seq,
}

impl SeqGap {
    /// A gap between two numbers.
    #[must_use]
    pub fn new(after: Seq, next: Seq) -> Self {
        Self { after, next }
    }
}

/// What a load found and repaired.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct LoadReport {
    /// Whether the last line was cut short.
    pub torn_tail: bool,
    /// Skipped lines.
    pub skipped: Vec<SkippedLine>,
    /// Jumps in the sequence numbers (D86).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gaps: Vec<SeqGap>,
    /// Deleted orphan generations (D87).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub orphans: Vec<u32>,
    /// Whether the head was rebuilt (D87).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub head_recovered: bool,
    /// Whether the window ends in an open turn, which the next turn closes (D84). A turn that ended mid-way (a
    /// dropped run, a crash) is ordinary, so this alone is not logged as damage.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub closed_open_turn: bool,
}

impl LoadReport {
    /// A clean report.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether nothing was skipped, rebuilt or closed. A gap in the numbers alone is informational (D86) and
    /// does not make a report unclean.
    ///
    /// A report describes one load, and it is not updated afterwards: `closed_open_turn` stays set on the report
    /// of the load that found the open turn, even after the next run has closed it (a later load reports it
    /// false). An app that only wants to know about damage uses it through `Opened::into_session`, which logs
    /// damage and ignores an open last turn.
    #[must_use]
    pub fn is_clean(&self) -> bool {
        !self.torn_tail
            && self.skipped.is_empty()
            && self.orphans.is_empty()
            && !self.head_recovered
            && !self.closed_open_turn
    }

    /// Whether the load found damage: a torn tail, skipped or orphan records, or a rebuilt head. An open last
    /// turn is not damage.
    pub(crate) fn is_damaged(&self) -> bool {
        self.torn_tail
            || !self.skipped.is_empty()
            || !self.orphans.is_empty()
            || self.head_recovered
    }
}

#[cfg(test)]
mod tests {
    use llm_discovery_client::{AiMessage, HumanMessage};

    use super::*;
    use crate::ids::ToolkitName;

    fn at() -> Timestamp {
        Timestamp::from_millis(1_700_000_000_000)
    }

    fn turn() -> TurnId {
        TurnId::from_string("t_1_1")
    }

    /// The `turn_end` record of 0.1.3, as a fixture type: it has no `toolkits` field and ignores what it does not
    /// know, as a 0.1.3 reader does.
    #[derive(Debug, serde::Deserialize)]
    #[serde(tag = "type", rename_all = "snake_case")]
    enum Record013 {
        TurnEnd {
            seq: u64,
            at_ms: u64,
            turn: String,
            usage: UsageTotals,
        },
        #[serde(other)]
        Other,
    }

    fn turn_end_json(toolkits: serde_json::Value) -> serde_json::Value {
        serde_json::json!({
            "type": "turn_end", "seq": 9, "at_ms": 1, "turn": "t_1_1",
            "stop": {"type": "completed"},
            "usage": {"input_tokens": 3, "output_tokens": 4, "reasoning_tokens": 0, "model_calls": 1,
                      "tool_calls": 0, "complete": true},
            "toolkits": toolkits
        })
    }

    mod rows {
        use super::*;

        /// S02: a turn end that carries `toolkits` is read by the 0.1.3 shape: it parses, with the same seq and
        /// usage.
        #[test]
        fn s02_a_013_reader_parses_a_turn_end_with_toolkits() {
            let ours = Record::TurnEnd {
                seq: Seq(9),
                at: at(),
                turn: turn(),
                stop: StopReason::Completed,
                usage: UsageTotals::new(),
                recovered: false,
                toolkits: Some(vec![LoadedToolkit::new(ToolkitName::new("fs").unwrap())]),
            };
            let json = serde_json::to_value(&ours).unwrap();
            assert_eq!(json["toolkits"][0]["name"], "fs");
            let Record013::TurnEnd {
                seq,
                at_ms,
                turn: t,
                usage,
            } = serde_json::from_value(json).unwrap()
            else {
                unreachable!("a turn end")
            };
            assert_eq!((seq, at_ms, t.as_str()), (9, 1_700_000_000_000, "t_1_1"));
            assert_eq!(usage, UsageTotals::new());
            // an agent with no toolkits writes the 0.1.3 bytes: no `toolkits` key
            let plain = Record::TurnEnd {
                seq: Seq(9),
                at: at(),
                turn: turn(),
                stop: StopReason::Completed,
                usage: UsageTotals::new(),
                recovered: false,
                toolkits: None,
            };
            assert!(
                serde_json::to_value(&plain)
                    .unwrap()
                    .get("toolkits")
                    .is_none()
            );
            assert!(matches!(
                serde_json::from_value::<Record013>(serde_json::json!({"type": "x"})).unwrap(),
                Record013::Other
            ));
        }

        /// S03: the decoder keeps what is valid and never fails the record.
        #[test]
        fn s03_the_toolkits_decoder_is_lenient() {
            let read = |value: serde_json::Value| -> Option<Vec<String>> {
                let Record::TurnEnd { toolkits, .. } =
                    serde_json::from_value(turn_end_json(value)).unwrap()
                else {
                    unreachable!("a turn end")
                };
                toolkits.map(|v| v.iter().map(|t| t.name.as_str().to_owned()).collect())
            };
            // a bad name and a value of the wrong type are dropped
            assert_eq!(
                read(serde_json::json!([{"name": "BAD"}, {"name": "fs"}, 7])),
                Some(vec!["fs".to_owned()])
            );
            // the first occurrence of each name wins, in order
            assert_eq!(
                read(serde_json::json!([{"name": "fs"}, {"name": "fs"}, {"name": "git"}])),
                Some(vec!["fs".to_owned(), "git".to_owned()])
            );
            // a count too big for `u32` is clamped, not a reason to drop the entry
            let Record::TurnEnd { toolkits, .. } = serde_json::from_value(turn_end_json(
                serde_json::json!([{"name": "fs", "idle_turns": 99_999_999_999_u64}]),
            ))
            .unwrap() else {
                unreachable!("a turn end")
            };
            assert_eq!(toolkits.unwrap()[0].idle_turns, u32::MAX);
            // not a list, or a list of which nothing could be read: absent (the snapshot before it is used)
            assert_eq!(read(serde_json::json!([{"name": "BAD"}, 7])), None);
            assert_eq!(read(serde_json::json!("fs")), None);
            assert_eq!(read(serde_json::Value::Null), None);
            // an empty list is kept: the agent has toolkits and none is loaded
            assert_eq!(read(serde_json::json!([])), Some(Vec::new()));
        }

        /// S03, cap: 10,000 valid distinct names keep 64, the record parses, and no line is skipped.
        #[test]
        fn s03_the_toolkits_decoder_keeps_at_most_64() {
            let many: Vec<serde_json::Value> = (0..10_000)
                .map(|i| serde_json::json!({"name": format!("k{i}")}))
                .collect();
            let record: Record =
                serde_json::from_value(turn_end_json(serde_json::Value::Array(many))).unwrap();
            let Record::TurnEnd { toolkits, .. } = record else {
                unreachable!("a turn end")
            };
            let kept = toolkits.unwrap();
            assert_eq!(kept.len(), MAX_RECORD_TOOLKITS);
            assert_eq!(kept[0].name.as_str(), "k0");
            assert_eq!(kept[63].name.as_str(), "k63");
        }
    }

    fn message(skill: Option<&str>, key: Option<&str>, finish: Option<RecordFinish>) -> Record {
        Record::Message {
            seq: Seq(2),
            at: at(),
            turn: turn(),
            message: Message::Ai(AiMessage::new("hello")),
            provenance: Provenance::External {
                producer: "webhook".to_owned(),
            },
            idempotency_key: key.map(|k| IdempotencyKey::new(k).unwrap()),
            finish,
            skill: skill.map(|s| SkillName::new(s).unwrap()),
            retry_of: None,
        }
    }

    fn every_record() -> Vec<Record> {
        vec![
            Record::Message {
                seq: Seq(1),
                at: at(),
                turn: turn(),
                message: Message::Human(HumanMessage::new(vec![
                    llm_discovery_client::ContentPart::text("hi"),
                ])),
                provenance: Provenance::User,
                idempotency_key: None,
                finish: None,
                skill: None,
                retry_of: None,
            },
            message(None, None, None),
            message(
                Some("forecast"),
                Some("msg-1"),
                Some(RecordFinish::Truncated),
            ),
            Record::Compaction {
                seq: Seq(5),
                at: at(),
                summary: "earlier".to_owned(),
                kept_from: Seq(3),
                stats: CompactionStats::new(4, 900, 200),
                toolkits: None,
            },
            Record::TurnEnd {
                seq: Seq(6),
                at: at(),
                turn: turn(),
                stop: StopReason::Completed,
                usage: UsageTotals::new(),
                recovered: false,
                toolkits: None,
            },
            Record::TurnEnd {
                seq: Seq(7),
                at: at(),
                turn: turn(),
                stop: StopReason::Cancelled {
                    reason: crate::outcome::CancelReason::Interrupted,
                },
                usage: UsageTotals::default(),
                recovered: true,
                toolkits: None,
            },
            Record::Reset {
                seq: Seq(8),
                at: at(),
            },
        ]
    }

    /// The records the first snapshot does not reach: tool calls and reasoning, a tool result, and the
    /// `TurnEnd` shapes that carry nested data (M6).
    fn richer_records() -> Vec<Record> {
        let call = llm_discovery_client::ToolCall::new(
            "call_1",
            "weather",
            serde_json::json!({"city": "Oslo"}),
        );
        let mut ai = AiMessage::new("checking").with_reasoning("the user wants the weather");
        ai.tool_calls = vec![call.clone()];
        let mut model = llm_discovery_client::ModelInfo::new("llama3");
        model.origin = Some(llm_discovery_client::Url::parse("http://127.0.0.1:11434/").unwrap());
        model.protocol = Some(llm_discovery_client::Protocol::OpenAiCompatible);
        let failure = crate::outcome::ModelFailure::new(
            llm_discovery_client::ErrorKind::Server,
            true,
            "the server answered 503",
            model,
        )
        .with_status(503)
        .with_retry_after_ms(1500);
        let end = |seq: u64, stop: StopReason| Record::TurnEnd {
            seq: Seq(seq),
            at: at(),
            turn: turn(),
            stop,
            usage: UsageTotals::new(),
            recovered: false,
            toolkits: None,
        };
        vec![
            Record::Message {
                seq: Seq(1),
                at: at(),
                turn: turn(),
                message: Message::Ai(ai),
                provenance: Provenance::User,
                idempotency_key: None,
                finish: None,
                skill: None,
                retry_of: None,
            },
            Record::Message {
                seq: Seq(2),
                at: at(),
                turn: turn(),
                message: Message::tool(
                    &call,
                    llm_discovery_client::ToolOutput::json(serde_json::json!({"temp": 3})),
                ),
                provenance: Provenance::User,
                idempotency_key: None,
                finish: None,
                skill: None,
                retry_of: None,
            },
            end(3, StopReason::ModelFailed { failure }),
            end(
                4,
                StopReason::ContextOverflow {
                    tokens: 9000,
                    limit: 8192,
                    exact: false,
                    window_source: Some(crate::context::WindowSource::Assumed),
                },
            ),
            end(
                5,
                StopReason::Hook {
                    code: "revoked".to_owned(),
                    message: "access was revoked".to_owned(),
                },
            ),
        ]
    }

    #[test]
    fn richer_record_snapshots() {
        insta::assert_json_snapshot!("format_v1_richer_records", richer_records());
        for record in richer_records() {
            let json = serde_json::to_string(&record).unwrap();
            assert_eq!(serde_json::from_str::<Record>(&json).unwrap(), record);
        }
    }

    #[test]
    fn record_types_name_every_variant_and_nothing_else() {
        let mut seen: Vec<String> = every_record()
            .iter()
            .map(|r| {
                serde_json::to_value(r).unwrap()["type"]
                    .as_str()
                    .unwrap()
                    .to_owned()
            })
            .collect();
        seen.sort();
        seen.dedup();
        let mut known: Vec<String> = RECORD_TYPES.iter().map(|s| (*s).to_owned()).collect();
        known.sort();
        assert_eq!(seen, known);
        assert!(is_known_record_type("turn_end") && !is_known_record_type("audit"));
    }

    #[test]
    fn an_unknown_record_type_is_rejected_and_a_known_one_with_bad_fields_is_a_parse_error() {
        let unknown = serde_json::json!({"type": "audit", "seq": 4, "at_ms": 1});
        assert!(serde_json::from_value::<Record>(unknown).is_err());
        // a known type that does not parse: the line is `Parse`, not `UnknownType`, and its seq is readable
        let broken = serde_json::json!({"type": "turn_end", "seq": 5, "at_ms": 1, "turn": 7});
        assert!(serde_json::from_value::<Record>(broken.clone()).is_err());
        assert!(is_known_record_type(broken["type"].as_str().unwrap()));
        assert_eq!(broken["seq"], 5);
    }

    #[test]
    fn a_value_a_newer_version_wrote_reads_as_unknown_and_the_turn_stays_closed() {
        use crate::context::WindowSource;
        use crate::outcome::{BudgetKind, CancelReason, InputRejection, Seam};

        let stop: StopReason =
            serde_json::from_str(r#"{"type":"from_the_future","detail":{"x":1}}"#).unwrap();
        assert_eq!(stop, StopReason::Unknown);
        let end = serde_json::json!({
            "type": "turn_end", "seq": 9, "at_ms": 1, "turn": "t_1_1",
            "stop": {"type": "from_the_future"},
            "usage": {"input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0, "model_calls": 0,
                      "tool_calls": 0, "complete": true}
        });
        let Record::TurnEnd { stop, .. } = serde_json::from_value(end).unwrap() else {
            unreachable!("a turn end")
        };
        assert_eq!(stop, StopReason::Unknown);

        assert_eq!(
            serde_json::from_str::<CancelReason>(r#"{"type":"gone"}"#).unwrap(),
            CancelReason::Unknown
        );
        assert_eq!(
            serde_json::from_str::<InputRejection>(r#"{"type":"gone"}"#).unwrap(),
            InputRejection::Unknown
        );
        assert_eq!(
            serde_json::from_str::<Provenance>(r#"{"type":"gone"}"#).unwrap(),
            Provenance::Unknown
        );
        assert_eq!(
            serde_json::from_str::<BudgetKind>(r#""gone""#).unwrap(),
            BudgetKind::Unknown
        );
        assert_eq!(
            serde_json::from_str::<Seam>(r#""gone""#).unwrap(),
            Seam::Unknown
        );
        assert_eq!(
            serde_json::from_str::<RecordFinish>(r#""gone""#).unwrap(),
            RecordFinish::Unknown
        );
        assert_eq!(
            serde_json::from_str::<WindowSource>(r#""gone""#).unwrap(),
            WindowSource::Unknown
        );
        // the known values still read as themselves
        assert_eq!(
            serde_json::from_str::<CancelReason>(r#"{"type":"user"}"#).unwrap(),
            CancelReason::User
        );
    }

    #[test]
    fn every_record_variant_round_trips() {
        for record in every_record() {
            let json = serde_json::to_string(&record).unwrap();
            assert_eq!(
                serde_json::from_str::<Record>(&json).unwrap(),
                record,
                "{json}"
            );
        }
    }

    #[test]
    fn format_v1_record_snapshots() {
        insta::assert_json_snapshot!("format_v1_records", every_record());
    }

    #[test]
    fn optional_fields_are_skipped_and_default_on_read() {
        let json = serde_json::to_value(message(None, None, None)).unwrap();
        for key in ["idempotency_key", "finish", "skill", "retry_of"] {
            assert!(json.get(key).is_none(), "{key}");
        }
        assert_eq!(json["at_ms"], 1_700_000_000_000_u64);
        let minimal = serde_json::json!({
            "type": "message", "seq": 1, "at_ms": 5, "turn": "t_1_1",
            "message": {"role": "ai", "text": "x"}
        });
        let Record::Message {
            provenance, skill, ..
        } = serde_json::from_value(minimal).unwrap()
        else {
            unreachable!("a message record")
        };
        assert_eq!(provenance, Provenance::User);
        assert!(skill.is_none());
        let end = serde_json::to_value(&every_record()[4]).unwrap();
        assert!(end.get("recovered").is_none());
    }

    #[test]
    fn unknown_fields_are_ignored() {
        let json = serde_json::json!({"type": "reset", "seq": 1, "at_ms": 5, "future_field": true});
        assert!(matches!(
            serde_json::from_value::<Record>(json).unwrap(),
            Record::Reset { .. }
        ));
    }

    #[test]
    fn new_record_converts_with_seq_and_time() {
        let new = NewRecord::message(turn(), Message::Ai(AiMessage::new("x")))
            .with_provenance(Provenance::External {
                producer: "p".to_owned(),
            })
            .with_idempotency_key(IdempotencyKey::new("k").unwrap())
            .with_finish(RecordFinish::LengthLimit)
            .with_skill(SkillName::new("s").unwrap());
        let record = new.into_record(Seq(9), at());
        assert_eq!((record.seq(), record.at()), (Seq(9), at()));
        let Record::Message {
            finish,
            skill,
            idempotency_key,
            ..
        } = record
        else {
            unreachable!("a message")
        };
        assert_eq!(finish, Some(RecordFinish::LengthLimit));
        assert_eq!(skill.unwrap().as_str(), "s");
        assert_eq!(idempotency_key.unwrap().as_str(), "k");
        let end = NewRecord::turn_end(turn(), StopReason::Completed, UsageTotals::new())
            .with_recovered(true);
        assert!(matches!(
            end.into_record(Seq(1), at()),
            Record::TurnEnd {
                recovered: true,
                ..
            }
        ));
        assert!(matches!(
            NewRecord::Reset.into_record(Seq(1), at()),
            Record::Reset { .. }
        ));
        let c = NewRecord::compaction("s", Seq(1), CompactionStats::default());
        assert!(matches!(
            c.into_record(Seq(2), at()),
            Record::Compaction {
                kept_from: Seq(1),
                ..
            }
        ));
        let unchanged = NewRecord::Reset
            .with_finish(RecordFinish::Interrupted)
            .with_recovered(true);
        assert_eq!(unchanged, NewRecord::Reset);
    }

    #[test]
    fn load_report_cleanliness() {
        assert!(LoadReport::new().is_clean());
        let gap = LoadReport {
            gaps: vec![SeqGap::new(Seq(1), Seq(5))],
            ..LoadReport::default()
        };
        assert!(gap.is_clean());
        let dirty = [
            LoadReport {
                torn_tail: true,
                ..LoadReport::default()
            },
            LoadReport {
                skipped: vec![SkippedLine::new(3, None, SkipReason::Parse)],
                ..LoadReport::default()
            },
            LoadReport {
                orphans: vec![2],
                ..LoadReport::default()
            },
            LoadReport {
                head_recovered: true,
                ..LoadReport::default()
            },
            LoadReport {
                closed_open_turn: true,
                ..LoadReport::default()
            },
        ];
        for report in dirty {
            assert!(!report.is_clean(), "{report:?}");
        }
    }

    #[test]
    fn an_open_last_turn_is_not_damage() {
        let open = LoadReport {
            closed_open_turn: true,
            ..LoadReport::default()
        };
        assert!(!open.is_clean() && !open.is_damaged());
        for damaged in [
            LoadReport {
                torn_tail: true,
                ..LoadReport::default()
            },
            LoadReport {
                skipped: vec![SkippedLine::new(2, None, SkipReason::UnknownType)],
                ..LoadReport::default()
            },
            LoadReport {
                orphans: vec![2],
                ..LoadReport::default()
            },
            LoadReport {
                head_recovered: true,
                ..LoadReport::default()
            },
        ] {
            assert!(damaged.is_damaged(), "{damaged:?}");
        }
        assert!(!LoadReport::new().is_damaged());
    }

    #[test]
    fn report_and_state_round_trip() {
        let report = LoadReport {
            torn_tail: true,
            skipped: vec![SkippedLine::new(2, Some(Seq(7)), SkipReason::UnknownType)],
            gaps: vec![SeqGap::new(Seq(1), Seq(4))],
            orphans: vec![3],
            head_recovered: true,
            closed_open_turn: true,
        };
        let json = serde_json::to_string(&report).unwrap();
        assert_eq!(serde_json::from_str::<LoadReport>(&json).unwrap(), report);
        insta::assert_json_snapshot!("format_v1_load_report", report);
        let mut state = SessionState::new(SessionId::new("s").unwrap());
        state.records = every_record();
        state.summary = Some("sum".to_owned());
        state.last_seq = Seq(8);
        state.generation = 2;
        let json = serde_json::to_string(&state).unwrap();
        assert_eq!(serde_json::from_str::<SessionState>(&json).unwrap(), state);
    }

    #[test]
    fn skip_reasons_serialize_as_snake_case() {
        let all = [
            SkipReason::Checksum,
            SkipReason::Parse,
            SkipReason::SeqOutOfOrder,
            SkipReason::UnknownType,
            SkipReason::TooLong,
            SkipReason::TornTail,
            SkipReason::MissingGeneration,
            SkipReason::Head,
        ];
        let json = serde_json::to_string(&all).unwrap();
        assert_eq!(
            json,
            r#"["checksum","parse","seq_out_of_order","unknown_type","too_long","torn_tail","missing_generation","head"]"#
        );
    }
}
