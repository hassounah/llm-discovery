//! Session records and load reports (TRD 4.12). **Format v1 is frozen here**: every serialized shape is pinned
//! by insta snapshots.

use llm_discovery_client::Message;
use serde::{Deserialize, Serialize};

use crate::ids::{IdempotencyKey, Seq, SessionId, Timestamp, TurnId};
use crate::outcome::{StopReason, UsageTotals};
use crate::run::Provenance;
use crate::skill::SkillName;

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
        }
    }

    /// A turn end that was written in the normal course.
    #[must_use]
    pub fn turn_end(turn: TurnId, stop: StopReason, usage: UsageTotals) -> Self {
        Self::TurnEnd {
            turn,
            stop,
            usage,
            recovered: false,
        }
    }

    /// A compaction record.
    #[must_use]
    pub fn compaction(summary: impl Into<String>, kept_from: Seq, stats: CompactionStats) -> Self {
        Self::Compaction {
            summary: summary.into(),
            kept_from,
            stats,
        }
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
            } => Record::Message {
                seq,
                at,
                turn,
                message,
                provenance,
                idempotency_key,
                finish,
                skill,
            },
            Self::Compaction {
                summary,
                kept_from,
                stats,
            } => Record::Compaction {
                seq,
                at,
                summary,
                kept_from,
                stats,
            },
            Self::TurnEnd {
                turn,
                stop,
                usage,
                recovered,
            } => Record::TurnEnd {
                seq,
                at,
                turn,
                stop,
                usage,
                recovered,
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
    /// Whether an open turn was closed (D84).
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
    #[must_use]
    pub fn is_clean(&self) -> bool {
        !self.torn_tail
            && self.skipped.is_empty()
            && self.orphans.is_empty()
            && !self.head_recovered
            && !self.closed_open_turn
    }
}

#[cfg(test)]
mod tests {
    use llm_discovery_client::{AiMessage, HumanMessage};

    use super::*;

    fn at() -> Timestamp {
        Timestamp::from_millis(1_700_000_000_000)
    }

    fn turn() -> TurnId {
        TurnId::from_string("t_1_1")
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
            },
            Record::TurnEnd {
                seq: Seq(6),
                at: at(),
                turn: turn(),
                stop: StopReason::Completed,
                usage: UsageTotals::new(),
                recovered: false,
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
            },
            Record::Reset {
                seq: Seq(8),
                at: at(),
            },
        ]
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
        for key in ["idempotency_key", "finish", "skill"] {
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
