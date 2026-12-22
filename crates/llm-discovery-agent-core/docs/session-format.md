# Session format

This page describes **format v1**, the files that `FileStore` writes and reads. The format is
plain text: you can read it with `cat`, filter it with `grep`, and take the records out with `jq -c .rec`.

## Layout

One directory (the *root*) holds every session. A session `<id>` is these files, all in the root:

| File | What it is |
|---|---|
| `<id>.head` | One line that names the current generation. |
| `<id>.g<NNNNNN>.jsonl` | A generation file: `000001`, `000002`, and so on. |
| `<id>.lock` | Empty. An advisory lock lives on it. It is never deleted. |
| `<id>.head.tmp` | Only while the head is being replaced. |

A session id is 1 to 64 characters from `A-Z`, `a-z`, `0-9`, `_` and `-`. It has no `.`, so the file names cannot
be confused with each other. Session ids are **not secrets**: do not use one as an access token.

A **generation** is one stretch of a conversation. A session starts in generation 1. Each `Reset` and each
`Compaction` starts a new generation file, so a session opens by reading one generation only, and replay is bounded
by the records since the last reset or compaction. The head says which generation is current. A generation exists
only once the head names it.

## The head

```json
{"format":"llm-discovery-agent/head","version":1,"session":"demo","generation":2,"incarnation":"a9f426b903d5c67a","crc32":"e2e4fe15"}
```

The `crc32` covers the exact bytes of the line before `,"crc32"`, as written. A removed session leaves a
**tombstone** until its files are gone: `"generation":0,"removed":true`.

`incarnation` is an optional field of 16 hex digits: a random token that tells one creation of a session from
another. A session gets a token when it is created, and again when it is created after a `remove`; new generations
(a `Reset` or a `Compaction`) carry it on unchanged, and a head rewritten by recovery gets a new one. A store checks
it, together with the generation, the file and its size, before it writes through a cached writer, so a session that
another store removed and created again is never written through the old file, on any platform. It is not a secret
and is not logged. A head with no `incarnation` (written by a version that had none) is valid, and is judged by the
other checks alone; a reader that does not know the field ignores it, so the head's `version` stays 1.

## A generation file

Line 1 is the header:

```json
{"format":"llm-discovery-agent/session","version":1,"session":"demo","generation":2,"cause":"compaction","prev_last_seq":41,"created_ms":1765612800000}
```

`cause` is `create`, `reset` or `compaction`. `prev_last_seq` is the highest sequence number of the previous
generation. Then come the records, one per line:

```json
{"crc32":"1c291ca3","rec":{"type":"message","seq":1,"at_ms":1765612800123,"turn":"t_1","message":{"role":"human","content":[{"type":"text","text":"Weather in Oslo?"}]}}}
```

- `crc32` is CRC-32 (IEEE) as eight lowercase hex digits, over the exact UTF-8 bytes of the `rec` value as written.
- `rec` is a [`Record`](crate::Record): `message`, `compaction`, `turn_end` or `reset`. A tool result that loaded a
  skill carries `"skill":"<name>"`.
- The first message of a turn that retried a human message carries `"retry_of":<seq>` (the retried record). The
  replies written after that record are superseded, and a reader leaves them out of the model's view.
- A human message is stored as its `content` parts. Text parts, and documents whose source is text, are scrubbed
  with the store's redactor when content scrubbing is on; URLs and encoded media are stored as they came.
  Provenance, an idempotency key and the finish reason sit beside the message.
- A message a caller seeded (`Session::seed`) with the system or tool role carries an external provenance, so
  the model sees it in the external fence.
- A `turn_end` or `compaction` of an agent with toolkits carries `"toolkits":[{"name":"fs","idle_turns":0}]`, the
  loaded set in load order, dormant entries last. A record without the field is one written before toolkits, or by
  an agent with none; `[]` says that toolkits exist and none was loaded. The field is read leniently: an entry
  with a bad name or the wrong type is dropped, the first of a repeated name wins, at most 64 are kept, and a
  list of which nothing could be read counts as absent. No grant is ever stored in a record.
- The loaded set of a session is the field of the newest `turn_end` or `compaction` in the live window that has
  one; a `reset` ends the search with nothing loaded, and a recovered `turn_end` (written when a crashed turn was
  closed) has none, so the one before it is used.
- A record is at most 1 MiB and a line at most 4 MiB. A `turn_end` or `compaction` that would pass the cap with
  its `toolkits` is written without them, and the turn reports `Warning::SnapshotDropped`.
- A generation made by a `Compaction` holds copies of the records the compaction keeps (`kept_from` and later), with
  their original sequence numbers, and then the compaction record. A generation made by a `Reset` holds the reset
  record. New records follow. Sequence numbers keep rising across generations.

## Writing

An append takes the session's writer slot, scrubs the record's strings with the store's
[`Redactor`](crate::Redactor) when there is one, serializes the record, and checks the 1 MiB cap. Then it writes the
line with one `write_all` in append mode, on the blocking pool, and (with `Durability::Fsync`, the default)
`fsync`s the file. The write finishes even if the caller drops the future, and the next append waits for it.

`Reset` and `Compaction` run an **atomic switch**: remove any leftover `<id>.g<N+1>.jsonl`, create it exclusively,
write the header, the kept records and the cause record, and `fsync` it; write `<id>.head.tmp`, `fsync` it, rename
it over `<id>.head`, and `fsync` the directory (unix; on Windows the rename is the commit point). `append` returns
only after the rename, so after `Ok` no load returns a replaced record. The switch `fsync`s even under
`Durability::Flush`, because the head must never name a file that is not on disk.

`Retention::All` (the default) keeps older generations: a reset hides history from the model, and only
`FileStore::remove` deletes it. `Retention::Current` deletes them once the new generation is current, and an open
deletes every generation below the head. A failed delete after a committed switch is a warning, not an error: the
file stays and the next open tries again.

An append first takes the session's lock for its own length (or uses the one a `Session` holds), then checks that the
head still names the generation and the incarnation its cached writer holds. If another process or store switched
generations, or removed the session and created it again, the writer is dropped and recovery runs again.

## Reading and recovery

1. The head is read. A tombstone finishes a removal and gives an empty session.
2. The head is valid and names N: only generation N is read. Generation files above N are **orphans** of an
   interrupted switch. They are deleted and listed in `LoadReport.orphans`.
   Repairs (deleting orphans, removing the head temp file, ending a torn tail, writing a head) happen only while the
   store holds the session's lock. A load that finds the lock held by someone else reads only and repairs nothing.
3. Generation N is missing, or its header is torn, or it names another generation, session or format, or a
   `version` above 1: the open fails with `StoreError::Corrupt` and `SkipReason::MissingGeneration`, in both
   recovery modes. It **never** falls back to an older generation, because that would bring back history that a
   reset removed.
4. The head is missing or invalid, but generation files exist: `Recovery::Tolerant` takes the **highest**
   generation (newer is the safe direction for privacy), rewrites the head and sets `LoadReport.head_recovered`.
   A higher generation that is empty is a creation that died at once and is skipped. A higher one that is not
   empty but has no readable header might be a reset, so the open fails with `StoreError::Corrupt` and
   `SkipReason::MissingGeneration` and deletes nothing. `Recovery::Strict` fails with `SkipReason::Head`. When the head
   is missing and no generation has a readable header, the session is empty.
5. A last line with no newline is a **torn tail**. A newline is added, `fsync`ed, and `LoadReport.torn_tail` is
   set. The cut line is skipped as `TornTail`; a last line that is whole and only lacks its newline is kept.
   Nothing is ever truncated in place.
6. Each line is checked in turn. A bad checksum is `Checksum`, a line that does not parse is `Parse`, a line over
   4 MiB is `TooLong` (skipped to its newline without being held in memory), a `type` this version does not know is
   `UnknownType`, and a `seq` at or below the highest accepted one is `SeqOutOfOrder`.
7. A `seq` that jumps is accepted and reported as a `SeqGap`. The next append gets the highest `seq` of every line
   whose checksum passed, plus 1, so the number of an intact line is never reused. The number of a line whose
   checksum failed is not trusted and may be reused. A `seq` above 2^53 is not believed even with a good checksum:
   the line is skipped as `SeqOutOfOrder`.

Only the exact generation name the store writes (`<id>.g` plus six or more digits, no extra leading zeros) counts as
a generation file; other names are ignored and never deleted.

`Recovery::Strict` makes every skip except a torn tail a `StoreError::Corrupt`; gaps stay acceptable.

The live window is the current generation, from the last `Reset` or from a `Compaction`'s `kept_from`. `usage`
sums the generation's `TurnEnd` records, and an open last turn is reported in `closed_open_turn`.

## Compatibility

- New record types are additive: an older reader skips them as `UnknownType` and still counts their `seq`.
- A change to the framing bumps `version`. A reader refuses a file with a `version` above its own.

## Locks and removal

`<id>.lock` takes an exclusive, **advisory** lock (`File::try_lock`) while a [`Session`](crate::Session) is open. A
second holder, in this process or another, gets `StoreError::Locked` at once; there is no wait. The lock is
advisory on unix and mandatory on Windows. It is unsupported on Solaris and unreliable on network filesystems, so do
not share a session directory over one.

Two `FileStore` values on one directory, in one process or two, are safe because every append runs under the session
lock (a `Session` holds it; otherwise the append takes it for its own length, and a second writer gets
`StoreError::Locked` rather than interleaving). A store keeps its writer open between appends, and under the lock it
checks before each append that the head still names the writer's generation, that the path is still the file the
writer holds, and that the file has the size its own last write left. If another store appended, switched generation,
or removed and recreated the session, the writer is dropped and the session is read again, so no record is written
to a stale view and none is lost.

`FileStore::remove` takes the lock, writes the tombstone head, deletes every generation file and the head temp file,
deletes the head, and `fsync`s the directory. It never deletes the lock file. A removal that was interrupted is
finished by the next open.

## Safety

- New files are created with mode **0600** and new directories with mode **0700**.
- On unix the root must be a real directory, owned by the user, and not writable by its group or by everyone. Every
  file is opened relative to the root with `O_NOFOLLOW`, and must be a regular file, owned by the user, with no
  group or world permission bits and a single link. A symbolic link, a hard link, a file of another owner or mode, or
  a FIFO is refused with `StoreError::Unsafe`.
- On other platforms these checks are **best-effort**: the store refuses a symbolic link and a file that is not
  regular before it opens one, which is not race-free, and it does not check the owner or the mode. On Windows the
  session files inherit the ACL of the directory, so choose the directory with care.
- The checksum guards against crashes, not against **tampering**. Anyone who can write the directory can write a
  line with a valid checksum. Protect the directory.
- The files hold the conversation in **plain text**. Use `AgentBuilder::redact` and `redact_content(true)`, and give
  the store the agent's redactor (`FileStore::builder(dir).redactor(agent.redactor())`), to keep secrets out of
  them. The store scrubs every string of a record except `type`, `seq` and `at_ms` (the message, summary and
  provenance, and also the stop text of a `TurnEnd` and an origin's user info) before it serializes it, so JSON
  escaping cannot hide a secret. Only string values and object keys are scrubbed; a number is never changed, so a
  secret that is a bare number of 8 or more digits is not caught (keep such values out of records). A store built
  without a redactor writes the text as it is.
- The file names and the lock reveal the session ids.

## Limits

These are known and not handled in this version:

- There is no cap on the size of a generation file or on the number of records in it. A load reads the whole file.
- `FileStore::list` and every recovery list the whole directory, so opening many sessions in a directory with many
  sessions costs time that grows with the square of their number.
- A `FileStore` keeps at most 128 files open for appends: the session that has gone longest unused loses its writer
  when another opens one, and its next use runs recovery again (a scan of its current generation). The slot of a
  session with no writer is dropped when no task is on it. The `.lock` file of a session is never removed, so a
  program that opens an unbounded number of different session ids still grows the directory without bound.
- A compaction copies only the records it can read and understand into the new generation (`kept_from` and later).
  A damaged line, or a record type this version does not know, in the part being kept is not carried over; the
  old generation is the only place it was, and `Retention::Current` deletes that.
- On a case-insensitive filesystem `Demo` and `demo` name the same files but get separate slots. A head that names
  the other id (the two differ only by ASCII case) is refused in every recovery mode: a load, an append and a remove
  of the second one fail with `StoreError::Corrupt` and leave the first untouched. Use ids that differ by more than
  case, or only lowercase ids, when the directory may be on such a filesystem. If no session of the other id exists,
  the filesystem treats both as one name and the first to write owns it.
