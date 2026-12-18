//! Generation files, the head and the atomic switch (D87).
//!
//! A session is `<id>.head`, `<id>.lock` and one or more `<id>.g<NNNNNN>.jsonl`. A generation exists only once
//! the head names it.

use std::collections::hash_map::RandomState;
use std::fs::File;
use std::hash::BuildHasher;
use std::io::{Read, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use super::envelope::crc_hex;
use super::{OpenHow, Root, is_not_found};
use crate::error::StoreError;
use crate::ids::SessionId;
use crate::session::SkipReason;

pub(super) const SESSION_FORMAT: &str = "llm-discovery-agent/session";
pub(super) const HEAD_FORMAT: &str = "llm-discovery-agent/head";
pub(super) const FORMAT_VERSION: u32 = 1;

/// The longest head line read; a real one is under 200 bytes.
const MAX_HEAD_BYTES: u64 = 4096;

/// The tail of a head line: `,"crc32":"` + eight hex digits + `"}`.
const HEAD_TAIL_LEN: usize = 20;

pub(super) fn gen_name(id: &SessionId, generation: u32) -> String {
    format!("{}.g{generation:06}.jsonl", id.as_str())
}

pub(super) fn head_name(id: &SessionId) -> String {
    format!("{}.head", id.as_str())
}

pub(super) fn head_tmp_name(id: &SessionId) -> String {
    format!("{}.head.tmp", id.as_str())
}

pub(super) fn lock_name(id: &SessionId) -> String {
    format!("{}.lock", id.as_str())
}

/// The generation number in `name`, when `name` is a generation file of session `id`. Ids hold no `.`, so a
/// prefix match cannot confuse two sessions.
pub(super) fn parse_gen_name(id: &SessionId, name: &str) -> Option<u32> {
    let rest = name.strip_prefix(id.as_str())?.strip_prefix(".g")?;
    let digits = rest.strip_suffix(".jsonl")?;
    if digits.len() < 6 || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    // Only the exact name `gen_name` writes counts: `g0000001` is not a generation file.
    let number: u32 = digits.parse().ok()?;
    // Generations start at 1: `g000000` is not one (a head never names generation 0).
    (number > 0 && gen_name(id, number) == name).then_some(number)
}

/// The session id in a head file name.
pub(super) fn parse_head_name(name: &str) -> Option<SessionId> {
    SessionId::new(name.strip_suffix(".head")?).ok()
}

/// Why a generation was started.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Cause {
    Create,
    Reset,
    Compaction,
}

/// Line 1 of a generation file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct GenerationHeader {
    pub format: String,
    pub version: u32,
    pub session: String,
    pub generation: u32,
    pub cause: Cause,
    pub prev_last_seq: u64,
    pub created_ms: u64,
}

impl GenerationHeader {
    pub(super) fn new(
        id: &SessionId,
        generation: u32,
        cause: Cause,
        prev_last_seq: u64,
        created_ms: u64,
    ) -> Self {
        Self {
            format: SESSION_FORMAT.to_owned(),
            version: FORMAT_VERSION,
            session: id.as_str().to_owned(),
            generation,
            cause,
            prev_last_seq,
            created_ms,
        }
    }

    /// Whether this header belongs to generation `generation` of session `id`, in a format this version reads.
    pub(super) fn matches(&self, id: &SessionId, generation: u32) -> bool {
        self.format == SESSION_FORMAT
            && self.version == FORMAT_VERSION
            && self.session == id.as_str()
            && self.generation == generation
    }

    pub(super) fn line(&self) -> Result<Vec<u8>, StoreError> {
        let mut line = serde_json::to_vec(self)
            .map_err(|_| StoreError::backend("a generation header could not be serialized"))?;
        line.push(b'\n');
        Ok(line)
    }
}

/// What the head file says.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Head {
    /// There is no head file.
    Missing,
    /// There is one, and it does not check out.
    Invalid,
    /// There is one, valid, and it names a session whose id differs from this one only by ASCII case: the
    /// filesystem does not tell the two apart. `read_head` turns it into an error.
    CaseClash,
    /// A valid head. `removed` marks a tombstone. `incarnation` is the session's token (none in a head written
    /// by a version that had no token, and in a tombstone).
    Valid {
        generation: u32,
        removed: bool,
        incarnation: Option<u64>,
    },
}

#[derive(Deserialize)]
struct HeadFile {
    format: String,
    version: u32,
    session: String,
    generation: u32,
    #[serde(default)]
    removed: bool,
    /// 16 hex digits. Optional: a head from an older version has none, and an older reader ignores it.
    #[serde(default)]
    incarnation: Option<String>,
}

/// A fresh incarnation token: 64 bits from the clock, a counter and the standard library's random hash keys. It
/// tells one creation of a session from another (a removed and created again session), so a store that cached
/// a writer of the first never writes through it. It is not a secret and is never logged.
pub(super) fn new_incarnation() -> u64 {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| u64::try_from(since.as_nanos()).unwrap_or(0));
    let salt = nanos ^ COUNTER.fetch_add(1, Ordering::Relaxed).rotate_left(40);
    RandomState::new().hash_one(salt)
}

/// The head line for `generation` (or a tombstone), with its newline. The CRC covers every byte before
/// `,"crc32"`, as written. `incarnation` is left out of a tombstone.
pub(super) fn head_line(
    id: &SessionId,
    generation: u32,
    removed: bool,
    incarnation: Option<u64>,
) -> Vec<u8> {
    let mut body = format!(
        r#"{{"format":"{HEAD_FORMAT}","version":{FORMAT_VERSION},"session":"{}","generation":{}"#,
        id.as_str(),
        if removed { 0 } else { generation },
    );
    if let (Some(token), false) = (incarnation, removed) {
        body.push_str(&format!(r#","incarnation":"{token:016x}""#));
    }
    if removed {
        body.push_str(r#","removed":true"#);
    }
    let crc = crc_hex(body.as_bytes());
    format!("{body},\"crc32\":\"{crc}\"}}\n").into_bytes()
}

/// Checks a head line (without its newline).
pub(super) fn parse_head(id: &SessionId, line: &[u8]) -> Head {
    let Ok(text) = std::str::from_utf8(line) else {
        return Head::Invalid;
    };
    let text = text.trim_end_matches(['\n', '\r']);
    let Some(split) = text.len().checked_sub(HEAD_TAIL_LEN) else {
        return Head::Invalid;
    };
    if !text.is_char_boundary(split) {
        return Head::Invalid;
    }
    let (body, tail) = text.split_at(split);
    let Some(crc) = tail
        .strip_prefix(",\"crc32\":\"")
        .and_then(|rest| rest.strip_suffix("\"}"))
    else {
        return Head::Invalid;
    };
    if crc != crc_hex(body.as_bytes()) {
        return Head::Invalid;
    }
    let Ok(parsed) = serde_json::from_str::<HeadFile>(&format!("{body}}}")) else {
        return Head::Invalid;
    };
    if parsed.format != HEAD_FORMAT || parsed.version != FORMAT_VERSION {
        return Head::Invalid;
    }
    if parsed.session != id.as_str() {
        // a head of another session that this id reached through a case-insensitive filesystem is not debris to
        // recover from: the files belong to the session that differs only by case
        return if parsed.session.eq_ignore_ascii_case(id.as_str()) {
            Head::CaseClash
        } else {
            Head::Invalid
        };
    }
    if parsed.removed {
        return Head::Valid {
            generation: 0,
            removed: true,
            incarnation: None,
        };
    }
    if parsed.generation == 0 {
        return Head::Invalid;
    }
    let incarnation = match parsed.incarnation.as_deref() {
        None => None,
        // exactly the 16 lowercase hex digits this version writes; anything else is not a head of ours
        Some(hex) if hex.len() == 16 && hex.bytes().all(|b| b.is_ascii_hexdigit()) => {
            match u64::from_str_radix(hex, 16) {
                Ok(token) => Some(token),
                Err(_) => return Head::Invalid,
            }
        }
        Some(_) => return Head::Invalid,
    };
    Head::Valid {
        generation: parsed.generation,
        removed: false,
        incarnation,
    }
}

/// Reads the head of `id`.
pub(super) fn read_head(root: &Root, id: &SessionId) -> Result<Head, StoreError> {
    let name = head_name(id);
    let file = match root.open_file(&name, OpenHow::Read) {
        Ok(file) => file,
        Err(error) if is_not_found(&error) => return Ok(Head::Missing),
        Err(error) => return Err(error),
    };
    let mut bytes = Vec::new();
    file.take(MAX_HEAD_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| StoreError::io("read", root.file_path(&name), e))?;
    if bytes.len() as u64 > MAX_HEAD_BYTES {
        return Ok(Head::Invalid);
    }
    match parse_head(id, &bytes) {
        // in every recovery mode: reading on as a missing or invalid head would write over the other session
        Head::CaseClash => Err(StoreError::corrupt(
            root.file_path(&name),
            1,
            SkipReason::Head,
        )),
        head => Ok(head),
    }
}

/// Points the head at `generation` (or writes a tombstone): a temporary file, `fsync`, rename over the head,
/// then `fsync` of the directory. The rename is the commit point.
pub(super) fn write_head(
    root: &Root,
    id: &SessionId,
    generation: u32,
    removed: bool,
    incarnation: Option<u64>,
) -> Result<(), StoreError> {
    let tmp = head_tmp_name(id);
    root.remove(&tmp)?;
    let mut file = root.open_file(&tmp, OpenHow::CreateNew)?;
    let path = root.file_path(&tmp);
    file.write_all(&head_line(id, generation, removed, incarnation))
        .map_err(|e| StoreError::io("write", &path, e))?;
    file.sync_all()
        .map_err(|e| StoreError::io("sync", &path, e))?;
    drop(file);
    root.rename(&tmp, &head_name(id))?;
    root.sync_dir()
}

/// The generation numbers of `id` that exist on disk, ascending.
pub(super) fn list_generations(root: &Root, id: &SessionId) -> Result<Vec<u32>, StoreError> {
    let mut found: Vec<u32> = root
        .names()?
        .iter()
        .filter_map(|name| parse_gen_name(id, name))
        .collect();
    found.sort_unstable();
    found.dedup();
    Ok(found)
}

/// Creates generation `generation`: removes a leftover orphan, creates the file exclusively, writes the header
/// and `lines`, and `fsync`s it. Returns the file, ready for appends.
pub(super) fn create_generation(
    root: &Root,
    id: &SessionId,
    generation: u32,
    header: &GenerationHeader,
    lines: &[Vec<u8>],
) -> Result<File, StoreError> {
    let name = gen_name(id, generation);
    root.remove(&name)?;
    let mut file = root.open_file(&name, OpenHow::CreateNew)?;
    let path = root.file_path(&name);
    let mut bytes = header.line()?;
    for line in lines {
        bytes.extend_from_slice(line);
    }
    file.write_all(&bytes)
        .map_err(|e| StoreError::io("write", &path, e))?;
    file.sync_all()
        .map_err(|e| StoreError::io("sync", &path, e))?;
    Ok(file)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn id(name: &str) -> SessionId {
        SessionId::new(name).unwrap()
    }

    #[test]
    fn names_are_stems_of_the_id() {
        let s = id("demo");
        assert_eq!(gen_name(&s, 1), "demo.g000001.jsonl");
        assert_eq!(gen_name(&s, 1_234_567), "demo.g1234567.jsonl");
        assert_eq!(head_name(&s), "demo.head");
        assert_eq!(head_tmp_name(&s), "demo.head.tmp");
        assert_eq!(lock_name(&s), "demo.lock");
    }

    #[test]
    fn a_generation_name_parses_only_for_its_own_session() {
        let s = id("a");
        assert_eq!(parse_gen_name(&s, "a.g000002.jsonl"), Some(2));
        assert_eq!(parse_gen_name(&s, "a.g1234567.jsonl"), Some(1_234_567));
        assert_eq!(parse_gen_name(&s, "a-b.g000002.jsonl"), None);
        assert_eq!(parse_gen_name(&s, "ab.g000002.jsonl"), None);
        assert_eq!(parse_gen_name(&s, "a.g00002.jsonl"), None);
        assert_eq!(parse_gen_name(&s, "a.g00000x.jsonl"), None);
        assert_eq!(parse_gen_name(&s, "a.g000002.jsonl.tmp"), None);
        assert_eq!(parse_gen_name(&s, "a.head"), None);
        assert_eq!(parse_head_name("a-b.head").unwrap().as_str(), "a-b");
        assert!(parse_head_name("a.head.tmp").is_none());
        assert!(parse_head_name("bad name.head").is_none());
    }

    #[test]
    fn a_head_line_has_the_documented_shape_and_checks_out() {
        let s = id("demo");
        // a head with no incarnation is what an older version wrote: it still reads
        let line = String::from_utf8(head_line(&s, 2, false, None)).unwrap();
        assert!(line.starts_with(
            r#"{"format":"llm-discovery-agent/head","version":1,"session":"demo","generation":2,"crc32":""#
        ));
        assert!(line.ends_with("\"}\n"));
        assert_eq!(
            parse_head(&s, line.as_bytes()),
            Head::Valid {
                generation: 2,
                removed: false,
                incarnation: None
            }
        );
    }

    #[test]
    fn an_incarnation_token_round_trips_and_is_checked_by_the_crc() {
        let s = id("demo");
        let line = String::from_utf8(head_line(&s, 3, false, Some(0x00ab_cdef_0123_4567))).unwrap();
        assert!(line.contains(r#""generation":3,"incarnation":"00abcdef01234567","crc32""#));
        assert_eq!(
            parse_head(&s, line.as_bytes()),
            Head::Valid {
                generation: 3,
                removed: false,
                incarnation: Some(0x00ab_cdef_0123_4567)
            }
        );
        // a token changed on disk breaks the CRC; a token that is not 16 hex digits is not a head of ours
        let forged = line.replace("00abcdef01234567", "00abcdef01234568");
        assert_eq!(parse_head(&s, forged.as_bytes()), Head::Invalid);
        let body = r#"{"format":"llm-discovery-agent/head","version":1,"session":"demo","generation":3,"incarnation":"xyz""#;
        let bad = format!("{body},\"crc32\":\"{}\"}}", crc_hex(body.as_bytes()));
        assert_eq!(parse_head(&s, bad.as_bytes()), Head::Invalid);
    }

    #[test]
    fn a_new_token_differs_from_the_last_and_a_tombstone_carries_none() {
        assert_ne!(new_incarnation(), new_incarnation());
        let s = id("demo");
        let line = String::from_utf8(head_line(&s, 7, true, Some(5))).unwrap();
        assert!(!line.contains("incarnation"));
    }

    #[test]
    fn a_tombstone_has_generation_zero_and_removed() {
        let s = id("demo");
        let line = String::from_utf8(head_line(&s, 7, true, None)).unwrap();
        assert!(line.contains(r#""generation":0,"removed":true,"crc32""#));
        assert_eq!(
            parse_head(&s, line.as_bytes()),
            Head::Valid {
                generation: 0,
                removed: true,
                incarnation: None
            }
        );
    }

    #[test]
    fn a_damaged_head_is_invalid() {
        let s = id("demo");
        let good = String::from_utf8(head_line(&s, 2, false, None)).unwrap();
        let flipped = good.replace("\"generation\":2", "\"generation\":3");
        let other_session = String::from_utf8(head_line(&id("other"), 2, false, None)).unwrap();
        let wrong_version = {
            let body = r#"{"format":"llm-discovery-agent/head","version":2,"session":"demo","generation":2"#;
            format!("{body},\"crc32\":\"{}\"}}", crc_hex(body.as_bytes()))
        };
        let zero = {
            let body = r#"{"format":"llm-discovery-agent/head","version":1,"session":"demo","generation":0"#;
            format!("{body},\"crc32\":\"{}\"}}", crc_hex(body.as_bytes()))
        };
        for bad in [
            flipped.as_str(),
            other_session.as_str(),
            wrong_version.as_str(),
            zero.as_str(),
            "",
            "{}",
            "not a head line at all, long enough to pass the length check",
            &good[..good.len() - 5],
        ] {
            assert_eq!(parse_head(&s, bad.as_bytes()), Head::Invalid, "{bad}");
        }
        assert_eq!(parse_head(&s, b"\xff\xfe"), Head::Invalid);
    }

    #[test]
    fn a_header_names_its_generation_and_session() {
        let s = id("demo");
        let header = GenerationHeader::new(&s, 2, Cause::Compaction, 41, 1_765_612_800_000);
        let line = String::from_utf8(header.line().unwrap()).unwrap();
        assert_eq!(
            line,
            "{\"format\":\"llm-discovery-agent/session\",\"version\":1,\"session\":\"demo\",\"generation\":2,\"cause\":\"compaction\",\"prev_last_seq\":41,\"created_ms\":1765612800000}\n"
        );
        assert!(header.matches(&s, 2));
        assert!(!header.matches(&s, 3));
        assert!(!header.matches(&id("other"), 2));
        let mut newer = header.clone();
        newer.version = 2;
        assert!(!newer.matches(&s, 2));
    }
}
