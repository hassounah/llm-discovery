//! Recovery on open (D45, D86, D87): which generation is current, what its lines say, and what was repaired.
//! Nothing is ever truncated in place.

use std::io::{self, BufReader};
use std::path::Path;

use super::envelope::{Decoded, LineReader, MAX_LINE_BYTES, Next, decode};
use super::generation::{
    GenerationHeader, Head, gen_name, head_name, head_tmp_name, list_generations, new_incarnation,
    read_head, write_head,
};
use super::{OpenHow, Recovery, Retention, Root, is_not_found};
use crate::error::StoreError;
use crate::ids::{Seq, SessionId};
use crate::obs;
use crate::session::{LoadReport, Record, SeqGap, SkipReason, SkippedLine};

/// The highest seq a line may carry and still be believed: 2^53, the largest integer JSON readers keep exactly.
pub(super) const MAX_TRUSTED_SEQ: u64 = 1 << 53;

/// What one generation file held.
#[derive(Debug)]
pub(super) struct Scanned {
    /// The accepted records, in file order.
    pub records: Vec<Record>,
    /// The highest seq of any line whose checksum passed, and of the previous generation (D86).
    pub max_seq: u64,
    /// Whether the last line had no newline.
    pub torn_tail: bool,
    pub skipped: Vec<SkippedLine>,
    pub gaps: Vec<SeqGap>,
}

struct Scan<'a> {
    strict: bool,
    path: &'a Path,
    out: Scanned,
    /// The highest seq that was accepted, or that was a readable line of a kind that is skipped.
    baseline: Option<u64>,
    line: u64,
}

impl Scan<'_> {
    fn skip(&mut self, why: SkipReason, seq: Option<u64>) -> Result<(), StoreError> {
        if self.strict && why != SkipReason::TornTail {
            return Err(StoreError::corrupt(self.path, self.line, why));
        }
        self.out
            .skipped
            .push(SkippedLine::new(self.line, seq.map(Seq), why));
        Ok(())
    }

    fn is_regression(&self, seq: u64) -> bool {
        self.baseline.is_some_and(|base| seq <= base)
    }

    /// A line with a trusted seq above the baseline: records a jump (D86) and raises the baseline.
    fn advance(&mut self, seq: u64) {
        if let Some(base) = self.baseline
            && seq > base.saturating_add(1)
        {
            self.out.gaps.push(SeqGap::new(Seq(base), Seq(seq)));
        }
        self.baseline = Some(seq);
        self.out.max_seq = self.out.max_seq.max(seq);
    }

    fn handle(&mut self, bytes: &[u8], terminated: bool) -> Result<(), StoreError> {
        let mut decoded = decode(bytes);
        // A seq above the bound is not believed, even with a good checksum: it would otherwise stop every later
        // append (the next seq would not fit) or hide every real record behind it (L1).
        let absurd = match &decoded {
            Decoded::Record(record) => record.seq().0 > MAX_TRUSTED_SEQ,
            Decoded::Skip { seq: Some(seq), .. } => *seq > MAX_TRUSTED_SEQ,
            Decoded::Skip { seq: None, .. } => false,
        };
        if absurd {
            decoded = Decoded::Skip {
                why: SkipReason::SeqOutOfOrder,
                seq: None,
            };
        }
        if !terminated {
            self.out.torn_tail = true;
            // A last line cut short is skipped. One whose checksum and content are intact (only the newline
            // was lost) is a whole record, and is kept: the repair ends the line, so a later load would read
            // it anyway, and the two loads should agree.
            if !matches!(decoded, Decoded::Record(_)) {
                if let Decoded::Skip { seq: Some(seq), .. } = &decoded {
                    // a trusted seq is never reused
                    self.out.max_seq = self.out.max_seq.max(*seq);
                }
                return self.skip(SkipReason::TornTail, None);
            }
        }
        match decoded {
            Decoded::Record(record) => {
                let seq = record.seq().0;
                if self.is_regression(seq) {
                    return self.skip(SkipReason::SeqOutOfOrder, Some(seq));
                }
                self.advance(seq);
                self.out.records.push(*record);
                Ok(())
            }
            Decoded::Skip { why, seq: None } => self.skip(why, None),
            Decoded::Skip {
                why,
                seq: Some(seq),
            } => {
                if self.is_regression(seq) {
                    return self.skip(SkipReason::SeqOutOfOrder, Some(seq));
                }
                self.advance(seq);
                self.skip(why, Some(seq))
            }
        }
    }
}

/// Reads generation `generation`. `None` when the file is missing or its header is torn or unreadable. A header
/// that reads but belongs to another generation, session or format is a hard error: falling back from it could
/// bring back history a reset removed.
pub(super) fn scan_generation(
    root: &Root,
    id: &SessionId,
    generation: u32,
    recovery: Recovery,
) -> Result<Option<Scanned>, StoreError> {
    let name = gen_name(id, generation);
    let path = root.file_path(&name);
    let file = match root.open_file(&name, OpenHow::Read) {
        Ok(file) => file,
        Err(error) if is_not_found(&error) => return Ok(None),
        Err(error) => return Err(error),
    };
    let io_err = |e: io::Error| StoreError::io("read", &path, e);
    let mut reader = LineReader::new(BufReader::new(file), MAX_LINE_BYTES);
    let header = match reader.next_line().map_err(io_err)? {
        Next::Line { bytes, .. } => match serde_json::from_slice::<GenerationHeader>(&bytes) {
            Ok(header) => header,
            Err(_) => return Ok(None),
        },
        Next::Eof | Next::TooLong { .. } => return Ok(None),
    };
    if !header.matches(id, generation) {
        return Err(StoreError::corrupt(&path, 1, SkipReason::MissingGeneration));
    }
    if header.prev_last_seq > MAX_TRUSTED_SEQ {
        return Err(StoreError::corrupt(&path, 1, SkipReason::SeqOutOfOrder));
    }
    let mut scan = Scan {
        strict: recovery == Recovery::Strict,
        path: &path,
        baseline: None,
        line: 1,
        out: Scanned {
            max_seq: header.prev_last_seq,
            records: Vec::new(),
            torn_tail: false,
            skipped: Vec::new(),
            gaps: Vec::new(),
        },
    };
    loop {
        match reader.next_line().map_err(io_err)? {
            Next::Eof => break,
            Next::Line { bytes, terminated } => {
                scan.line += 1;
                scan.handle(&bytes, terminated)?;
            }
            Next::TooLong { terminated } => {
                scan.line += 1;
                scan.out.torn_tail |= !terminated;
                scan.skip(SkipReason::TooLong, None)?;
            }
        }
    }
    Ok(Some(scan.out))
}

/// The live window of a generation's records (D87): everything from the last `Reset`, or what a `Compaction`
/// keeps (its `kept_from` and later) plus the compaction itself and what follows it.
pub(super) fn window_of(records: &[Record]) -> Vec<Record> {
    let Some(cut) = records
        .iter()
        .rposition(|r| matches!(r, Record::Reset { .. } | Record::Compaction { .. }))
    else {
        return records.to_vec();
    };
    match &records[cut] {
        Record::Compaction { kept_from, .. } => records
            .iter()
            .enumerate()
            .filter(|(at, record)| *at >= cut || record.seq() >= *kept_from)
            .map(|(_, record)| record.clone())
            .collect(),
        _ => records[cut..].to_vec(),
    }
}

/// What opening a session found.
#[derive(Debug)]
pub(super) enum Found {
    /// Nothing there, or a finished removal.
    Absent,
    /// A current generation. `report` holds orphans and `head_recovered`; the caller adds the scan's findings.
    Present {
        generation: u32,
        /// The session's incarnation token, from the head (none for a head an older version wrote).
        incarnation: Option<u64>,
        scanned: Scanned,
        report: LoadReport,
    },
}

/// Deletes every generation, the head temp file and the head of `id` (the last step of `remove`, D87). The lock
/// file is never touched.
pub(super) fn finish_removal(root: &Root, id: &SessionId) -> Result<(), StoreError> {
    for generation in list_generations(root, id)? {
        root.remove(&gen_name(id, generation))?;
    }
    // The deletions are durable before the head goes: a crash cannot leave a session with no head over
    // generation files that came back (L-2).
    root.sync_dir()?;
    root.remove(&head_tmp_name(id))?;
    root.remove(&head_name(id))?;
    root.sync_dir()
}

fn remove_orphans(
    root: &Root,
    id: &SessionId,
    orphans: &[u32],
    report: &mut LoadReport,
) -> Result<(), StoreError> {
    if orphans.is_empty() {
        return Ok(());
    }
    for generation in orphans {
        root.remove(&gen_name(id, *generation))?;
    }
    root.sync_dir()?;
    report.orphans.extend_from_slice(orphans);
    Ok(())
}

/// Whether generation `generation` is an empty file: provably nothing, so it cannot hide history.
fn is_empty_generation(root: &Root, id: &SessionId, generation: u32) -> Result<bool, StoreError> {
    let name = gen_name(id, generation);
    match root.open_file(&name, OpenHow::Read) {
        Ok(file) => file
            .metadata()
            .map(|meta| meta.len() == 0)
            .map_err(|e| StoreError::io("inspect", root.file_path(&name), e)),
        Err(error) if is_not_found(&error) => Ok(true),
        Err(error) => Err(error),
    }
}

/// Finds the current generation of `id` and, when `repair` is set, repairs the directory around it (D87).
///
/// `repair` is true only while the caller holds the session lock. Without it nothing is deleted, renamed or
/// written: a second store reading a session that another one is switching must not break that switch.
/// With `Retention::Current`, a valid head also deletes every generation below it.
pub(super) fn recover(
    root: &Root,
    id: &SessionId,
    recovery: Recovery,
    retention: Retention,
    repair: bool,
) -> Result<Found, StoreError> {
    let head = read_head(root, id)?;
    if repair {
        root.remove(&head_tmp_name(id))?;
    }
    let mut report = LoadReport::new();
    let head_path = || root.file_path(&head_name(id));
    match head {
        // `read_head` has turned this into an error; this arm keeps the match whole
        Head::CaseClash => Err(StoreError::corrupt(head_path(), 1, SkipReason::Head)),
        Head::Valid { removed: true, .. } => {
            if repair {
                finish_removal(root, id)?;
            }
            Ok(Found::Absent)
        }
        Head::Valid {
            generation,
            incarnation,
            ..
        } => {
            if repair {
                let generations = list_generations(root, id)?;
                let orphans: Vec<u32> = generations
                    .iter()
                    .copied()
                    .filter(|n| *n > generation)
                    .collect();
                remove_orphans(root, id, &orphans, &mut report)?;
                // Nothing below the head is deleted unless the head's own generation can be opened (L-1): a
                // missing or unreadable current generation must not cost the older ones.
                let head_openable = root
                    .open_file(&gen_name(id, generation), OpenHow::Read)
                    .is_ok();
                if retention == Retention::Current && head_openable {
                    let mut removed = false;
                    for old in generations.iter().filter(|n| **n < generation) {
                        match root.remove(&gen_name(id, *old)) {
                            Ok(()) => removed = true,
                            Err(_) => obs::store_cleanup_failed(*old),
                        }
                    }
                    if removed {
                        root.sync_dir()?;
                    }
                }
            }
            let scanned = scan_generation(root, id, generation, recovery)?.ok_or_else(|| {
                StoreError::corrupt(
                    root.file_path(&gen_name(id, generation)),
                    0,
                    SkipReason::MissingGeneration,
                )
            })?;
            Ok(Found::Present {
                generation,
                incarnation,
                scanned,
                report,
            })
        }
        Head::Missing | Head::Invalid => {
            let generations = list_generations(root, id)?;
            if head == Head::Invalid && recovery == Recovery::Strict {
                return Err(StoreError::corrupt(head_path(), 1, SkipReason::Head));
            }
            if generations.is_empty() {
                return Ok(Found::Absent);
            }
            if recovery == Recovery::Strict {
                return Err(StoreError::corrupt(head_path(), 0, SkipReason::Head));
            }
            // The highest generation wins: newer is the privacy-safe direction. A higher file whose header
            // cannot be read is skipped only when it is empty (a creation that died at once). Anything else
            // might be the reset that hid older history, so falling back below it would undo the reset.
            let mut chosen = None;
            let mut unreadable = false;
            for generation in generations.iter().rev() {
                match scan_generation(root, id, *generation, recovery)? {
                    Some(scanned) => {
                        chosen = Some((*generation, scanned));
                        break;
                    }
                    None => {
                        if !is_empty_generation(root, id, *generation)? {
                            unreadable = true;
                        }
                    }
                }
            }
            let highest = generations[generations.len() - 1];
            let Some((generation, scanned)) = chosen else {
                if head == Head::Missing {
                    // No head and no readable header: the first generation was being created when the
                    // process died, and nothing was acknowledged. The next append replaces the debris.
                    return Ok(Found::Absent);
                }
                return Err(StoreError::corrupt(
                    root.file_path(&gen_name(id, highest)),
                    1,
                    SkipReason::MissingGeneration,
                ));
            };
            if unreadable {
                return Err(StoreError::corrupt(
                    root.file_path(&gen_name(id, highest)),
                    1,
                    SkipReason::MissingGeneration,
                ));
            }
            // A head written again from the files is a new token: a store that cached a writer under the old
            // head sees the change and opens the session again.
            let incarnation = repair.then(new_incarnation);
            if repair {
                write_head(root, id, generation, false, incarnation)?;
            }
            report.head_recovered = true;
            Ok(Found::Present {
                generation,
                incarnation,
                scanned,
                report,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use llm_discovery_client::Message;

    use super::*;
    use crate::ids::{Timestamp, TurnId};
    use crate::session::{CompactionStats, NewRecord};

    fn message(seq: u64) -> Record {
        NewRecord::message(TurnId::from_string("t"), Message::human("x"))
            .into_record(Seq(seq), Timestamp::from_millis(1))
    }

    fn reset(seq: u64) -> Record {
        NewRecord::Reset.into_record(Seq(seq), Timestamp::from_millis(1))
    }

    fn compaction(seq: u64, kept_from: u64) -> Record {
        NewRecord::compaction("s", Seq(kept_from), CompactionStats::new(1, 2, 1))
            .into_record(Seq(seq), Timestamp::from_millis(1))
    }

    fn seqs(records: &[Record]) -> Vec<u64> {
        records.iter().map(|r| r.seq().0).collect()
    }

    #[test]
    fn a_window_without_a_cut_is_everything() {
        let all = vec![message(1), message(2)];
        assert_eq!(window_of(&all), all);
        assert!(window_of(&[]).is_empty());
    }

    #[test]
    fn a_window_starts_at_the_last_reset() {
        let all = vec![message(1), reset(2), message(3), reset(4), message(5)];
        assert_eq!(seqs(&window_of(&all)), vec![4, 5]);
    }

    #[test]
    fn a_window_keeps_what_a_compaction_keeps() {
        let all = vec![
            message(1),
            message(2),
            message(3),
            compaction(4, 3),
            message(5),
        ];
        assert_eq!(seqs(&window_of(&all)), vec![3, 4, 5]);
    }
}
