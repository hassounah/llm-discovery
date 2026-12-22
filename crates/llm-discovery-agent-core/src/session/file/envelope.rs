//! The per-record CRC-32 envelope and the bounded line reader (D44, D48, D86, D106).
//!
//! A record line is `{"crc32":"<8 hex>","rec":{...}}` and a newline. The CRC covers the exact bytes of `rec`.

use std::io::{self, BufRead, Read};

use serde::Deserialize;
use serde_json::value::RawValue;

use crate::error::StoreError;
use crate::session::SkipReason;
use crate::session::record::{Record, is_known_record_type};

/// The most bytes one serialized record may take (D48).
pub(super) const MAX_RECORD_BYTES: usize = 1 << 20;

/// The most bytes one line may take (D48, D106).
pub(super) const MAX_LINE_BYTES: usize = 4 << 20;

/// Lowercase hex of the CRC-32 (IEEE) of `bytes`.
pub(super) fn crc_hex(bytes: &[u8]) -> String {
    format!("{:08x}", crc32fast::hash(bytes))
}

/// Frames `record` as one line, newline included. Refuses a record over the cap before anything is written.
#[cfg(test)]
pub(super) fn encode(record: &Record) -> Result<Vec<u8>, StoreError> {
    encode_within(record, MAX_RECORD_BYTES)
}

/// `encode` with the cap given: a store holds its own, which a row can shrink (the cap is never read from
/// anywhere but the store).
pub(super) fn encode_within(record: &Record, cap: usize) -> Result<Vec<u8>, StoreError> {
    let rec = serde_json::to_string(record)
        .map_err(|_| StoreError::backend("a record could not be serialized"))?;
    if rec.len() > cap {
        return Err(StoreError::too_large(rec.len() as u64, cap as u64));
    }
    let mut line = String::with_capacity(rec.len() + 32);
    line.push_str(r#"{"crc32":""#);
    line.push_str(&crc_hex(rec.as_bytes()));
    line.push_str(r#"","rec":"#);
    line.push_str(&rec);
    line.push_str("}\n");
    Ok(line.into_bytes())
}

/// Frames hand-written record JSON as one valid line, newline included: the checksum is right, so the line is
/// accepted as written by a store. For rows that forge a record a program would never write.
#[cfg(test)]
pub(super) fn forged_line(rec: &serde_json::Value) -> Vec<u8> {
    let rec = rec.to_string();
    format!(r#"{{"crc32":"{}","rec":{rec}}}"#, crc_hex(rec.as_bytes()))
        .into_bytes()
        .into_iter()
        .chain(std::iter::once(b'\n'))
        .collect()
}

#[derive(Deserialize)]
struct Envelope<'a> {
    crc32: &'a str,
    #[serde(borrow)]
    rec: &'a RawValue,
}

/// The two fields read from every intact line, whatever else the record holds (D86).
#[derive(Deserialize)]
struct Prefix {
    seq: u64,
    #[serde(rename = "type")]
    kind: Option<String>,
}

/// What one line is.
#[derive(Debug)]
pub(super) enum Decoded {
    /// A record this version reads.
    Record(Box<Record>),
    /// A line that is skipped. `seq` is set only when the checksum passed, so it can be trusted.
    Skip { why: SkipReason, seq: Option<u64> },
}

/// Decodes one line, without its newline.
pub(super) fn decode(line: &[u8]) -> Decoded {
    let skip = |why| Decoded::Skip { why, seq: None };
    let Ok(text) = std::str::from_utf8(line) else {
        return skip(SkipReason::Parse);
    };
    let Ok(envelope) = serde_json::from_str::<Envelope<'_>>(text) else {
        return skip(SkipReason::Parse);
    };
    if envelope.crc32 != crc_hex(envelope.rec.get().as_bytes()) {
        return skip(SkipReason::Checksum);
    }
    let Ok(prefix) = serde_json::from_str::<Prefix>(envelope.rec.get()) else {
        return skip(SkipReason::Parse);
    };
    let known = prefix.kind.as_deref().map(is_known_record_type);
    let with_seq = |why| Decoded::Skip {
        why,
        seq: Some(prefix.seq),
    };
    match known {
        None => with_seq(SkipReason::Parse),
        Some(false) => with_seq(SkipReason::UnknownType),
        Some(true) => match serde_json::from_str::<Record>(envelope.rec.get()) {
            Ok(record) => Decoded::Record(Box::new(record)),
            Err(_) => with_seq(SkipReason::Parse),
        },
    }
}

/// One step of the line reader.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Next {
    /// The end of the file.
    Eof,
    /// A line within the cap, without its newline. `terminated` is false only for the last line of a torn file.
    Line { bytes: Vec<u8>, terminated: bool },
    /// A line over the cap, skipped to its newline without being buffered.
    TooLong { terminated: bool },
}

/// Reads lines through a bounded buffer (D106): a line is read through `take(cap + 1)`, and one that is longer
/// is skipped to the next newline without being held in memory.
pub(super) struct LineReader<R> {
    inner: R,
    cap: usize,
    high_water: usize,
}

impl<R: BufRead> LineReader<R> {
    pub(super) fn new(inner: R, cap: usize) -> Self {
        Self {
            inner,
            cap,
            high_water: 0,
        }
    }

    /// The most bytes any single line held in memory.
    #[cfg(test)]
    pub(super) fn high_water(&self) -> usize {
        self.high_water
    }

    pub(super) fn next_line(&mut self) -> io::Result<Next> {
        let mut buf = Vec::new();
        let read = (&mut self.inner)
            .take(self.cap as u64 + 1)
            .read_until(b'\n', &mut buf)?;
        self.high_water = self.high_water.max(buf.len());
        if read == 0 {
            return Ok(Next::Eof);
        }
        if buf.last() == Some(&b'\n') {
            buf.pop();
            return Ok(Next::Line {
                bytes: buf,
                terminated: true,
            });
        }
        if buf.len() <= self.cap {
            return Ok(Next::Line {
                bytes: buf,
                terminated: false,
            });
        }
        drop(buf);
        loop {
            let chunk = self.inner.fill_buf()?;
            if chunk.is_empty() {
                return Ok(Next::TooLong { terminated: false });
            }
            if let Some(at) = chunk.iter().position(|b| *b == b'\n') {
                self.inner.consume(at + 1);
                return Ok(Next::TooLong { terminated: true });
            }
            let all = chunk.len();
            self.inner.consume(all);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::{BufReader, Cursor};

    use llm_discovery_client::Message;

    use super::*;
    use crate::ids::{Seq, Timestamp, TurnId};
    use crate::session::NewRecord;

    fn record(seq: u64, text: &str) -> Record {
        NewRecord::message(TurnId::from_string("t1"), Message::human(text))
            .into_record(Seq(seq), Timestamp::from_millis(7))
    }

    fn line_of(record: &Record) -> Vec<u8> {
        let mut line = encode(record).unwrap();
        assert_eq!(line.pop(), Some(b'\n'));
        line
    }

    #[test]
    fn a_record_round_trips_through_its_line() {
        let r = record(3, "hello \"world\"");
        match decode(&line_of(&r)) {
            Decoded::Record(back) => assert_eq!(*back, r),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn the_crc_covers_the_exact_rec_bytes() {
        let r = record(1, "x");
        let line = String::from_utf8(line_of(&r)).unwrap();
        let rec = serde_json::to_string(&r).unwrap();
        assert_eq!(
            line,
            format!(r#"{{"crc32":"{}","rec":{rec}}}"#, crc_hex(rec.as_bytes()))
        );
    }

    #[test]
    fn a_flipped_byte_is_a_checksum_failure_without_a_trusted_seq() {
        let mut line = line_of(&record(1, "abc"));
        let at = line.windows(3).position(|w| w == b"abc").unwrap();
        line[at] = b'z';
        assert!(matches!(
            decode(&line),
            Decoded::Skip {
                why: SkipReason::Checksum,
                seq: None
            }
        ));
    }

    #[test]
    fn garbage_is_a_parse_failure() {
        for bad in [&b"not json"[..], b"{}", b"\xff\xfe", b""] {
            assert!(
                matches!(
                    decode(bad),
                    Decoded::Skip {
                        why: SkipReason::Parse,
                        seq: None
                    }
                ),
                "{bad:?}"
            );
        }
    }

    fn framed(rec: &str) -> Vec<u8> {
        format!(r#"{{"crc32":"{}","rec":{rec}}}"#, crc_hex(rec.as_bytes())).into_bytes()
    }

    #[test]
    fn an_unknown_type_keeps_its_seq() {
        let line = framed(r#"{"type":"hologram","seq":9,"at_ms":1}"#);
        assert!(matches!(
            decode(&line),
            Decoded::Skip {
                why: SkipReason::UnknownType,
                seq: Some(9)
            }
        ));
    }

    #[test]
    fn a_known_type_that_does_not_parse_keeps_its_seq() {
        let line = framed(r#"{"type":"message","seq":4,"at_ms":1}"#);
        assert!(matches!(
            decode(&line),
            Decoded::Skip {
                why: SkipReason::Parse,
                seq: Some(4)
            }
        ));
    }

    #[test]
    fn a_record_without_a_type_or_seq_is_a_parse_failure() {
        let no_type = framed(r#"{"seq":4}"#);
        assert!(matches!(
            decode(&no_type),
            Decoded::Skip {
                why: SkipReason::Parse,
                seq: Some(4)
            }
        ));
        let no_seq = framed(r#"{"type":"reset"}"#);
        assert!(matches!(
            decode(&no_seq),
            Decoded::Skip {
                why: SkipReason::Parse,
                seq: None
            }
        ));
    }

    #[test]
    fn a_record_over_one_mebibyte_is_too_large_and_one_just_under_is_not() {
        let big = record(1, &"a".repeat(MAX_RECORD_BYTES));
        let error = encode(&big).unwrap_err();
        assert!(matches!(
            error,
            StoreError::TooLarge { limit, bytes } if limit == MAX_RECORD_BYTES as u64 && bytes > limit
        ));
        assert!(encode(&record(1, &"a".repeat(MAX_RECORD_BYTES - 1024))).is_ok());
    }

    fn reader(data: &[u8], cap: usize) -> LineReader<BufReader<Cursor<Vec<u8>>>> {
        LineReader::new(
            BufReader::with_capacity(16, Cursor::new(data.to_vec())),
            cap,
        )
    }

    #[test]
    fn lines_are_read_with_and_without_a_final_newline() {
        let mut r = reader(b"one\ntwo\n\nthree", 100);
        let mut got = Vec::new();
        loop {
            match r.next_line().unwrap() {
                Next::Eof => break,
                other => got.push(other),
            }
        }
        assert_eq!(
            got,
            vec![
                Next::Line {
                    bytes: b"one".to_vec(),
                    terminated: true
                },
                Next::Line {
                    bytes: b"two".to_vec(),
                    terminated: true
                },
                Next::Line {
                    bytes: Vec::new(),
                    terminated: true
                },
                Next::Line {
                    bytes: b"three".to_vec(),
                    terminated: false
                },
            ]
        );
    }

    #[test]
    fn a_line_of_exactly_the_cap_is_kept_and_one_byte_more_is_skipped() {
        let mut data = vec![b'a'; 10];
        data.push(b'\n');
        data.extend(vec![b'b'; 11]);
        data.push(b'\n');
        data.extend(b"ok\n");
        let mut r = reader(&data, 10);
        assert_eq!(
            r.next_line().unwrap(),
            Next::Line {
                bytes: vec![b'a'; 10],
                terminated: true
            }
        );
        assert_eq!(r.next_line().unwrap(), Next::TooLong { terminated: true });
        assert_eq!(
            r.next_line().unwrap(),
            Next::Line {
                bytes: b"ok".to_vec(),
                terminated: true
            }
        );
        assert_eq!(r.next_line().unwrap(), Next::Eof);
    }

    #[test]
    fn a_huge_line_is_never_buffered_past_the_cap_plus_one() {
        let mut data = vec![b'x'; 8 << 20];
        data.push(b'\n');
        data.extend(b"after\n");
        let mut r = reader(&data, MAX_LINE_BYTES);
        assert_eq!(r.next_line().unwrap(), Next::TooLong { terminated: true });
        assert!(r.high_water() <= MAX_LINE_BYTES + 1);
        assert_eq!(
            r.next_line().unwrap(),
            Next::Line {
                bytes: b"after".to_vec(),
                terminated: true
            }
        );
    }

    #[test]
    fn a_huge_line_with_no_newline_is_too_long_and_unterminated() {
        let mut r = reader(&[b'x'; 100], 10);
        assert_eq!(r.next_line().unwrap(), Next::TooLong { terminated: false });
        assert_eq!(r.next_line().unwrap(), Next::Eof);
    }
}
