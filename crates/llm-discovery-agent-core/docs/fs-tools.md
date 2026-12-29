# The fs toolkit

The `fs` toolkit gives a model six tools to look at and change files inside a `Sandbox`: `list_files`,
`find_files`, `search_text`, `read_file`, `write_file` and `edit_file`. It needs the `fs-tools` feature. A second
toolkit, `fs_manage`, adds `delete_file` and `move_file` when the app opts in.

```
use llm_discovery_agent_core::fs_sandbox::{Access, Sandbox};
use llm_discovery_agent_core::fs_tools::{FsAccess, FsLimits};

# fn main() -> Result<(), Box<dyn std::error::Error>> {
let dir = tempfile::tempdir()?;
let sandbox = Sandbox::for_dir(dir.path(), Access::ReadWrite)?;
let access = FsAccess::new(sandbox).with_limits(FsLimits::new().with_max_concurrent(2));
let toolkit = access.toolkit::<()>();
assert_eq!(toolkit.name().as_str(), "fs");
assert!(toolkit.validate().is_ok());
# Ok(())
# }
```

Every tool takes a `path` that is relative to the working folder or absolute, refuses `~`, `..` and links, and
never follows a link or runs anything. A tool's work runs on the blocking pool while it holds one of
`FsLimits::max_concurrent` permits, and it stops within one entry of a cancel or a timeout.

| Toolkit | Tool | Does | Needs |
|---|---|---|---|
| `fs` | `list_files`, `find_files`, `search_text`, `read_file` | looks | read |
| `fs` | `write_file`, `edit_file` | changes the content of a file | write |
| `fs_manage` | `delete_file` | deletes a file, a link or an empty folder | write |
| `fs_manage` | `move_file` | moves or renames a file, a link or a folder | write on both paths |

`fs_manage` is off unless the app opts in; see [Delete and move are opt-in](#delete-and-move-are-opt-in).

## Delete and move are opt-in

The two tools of `fs_manage` exist only after `FsAccess::with_delete_and_move(true)`. Without it nothing changes:
the toolkit is not registered, the policy does not claim the names, and an app that has its own tools called
`delete_file` or `move_file` keeps them and their policy exactly as before.

```
use llm_discovery_agent_core::fs_sandbox::{Access, Sandbox};
use llm_discovery_agent_core::fs_tools::FsAccess;

# fn main() -> Result<(), Box<dyn std::error::Error>> {
let dir = tempfile::tempdir()?;
let access = FsAccess::new(Sandbox::for_dir(dir.path(), Access::ReadWrite)?).with_delete_and_move(true);
assert!(access.delete_and_move());
assert_eq!(access.manage_toolkit::<()>().name().as_str(), "fs_manage");
# Ok(())
# }
```

`AgentBuilder::fs_tools(access)` then registers `fs_manage` beside `fs`. The toolkit is listed in the catalogue
with a description that names delete and move, so a model can load it when it needs it; an app that preloads both
(`ToolkitConfig::with_preload`) pays for both toolkits' schemas in every request, and `ToolkitCost` says how much.

What the model can do to your files, with each tool and what asks:

| Tool | Inside a read+write folder | Elsewhere (outside every folder, or a write in a read-only one) |
|---|---|---|
| `read_file`, `list_files`, `find_files`, `search_text` | allowed (also in a read-only folder) | asked outside every folder |
| `write_file`, `edit_file` | allowed | asked; "this turn", "this session" and "always" may be offered |
| `delete_file` | allowed, nothing asked, and **there is no trash** | asked, unless a "this turn", "this session" or "always" answer to a write or edit covers the folder; "this call" only |
| `move_file` | allowed, nothing asked | asked on each side that is not in a read+write folder; "this call", or "this turn" for a file move that replaces nothing |

A delete or move is asked outside a read+write folder, unless an earlier "this turn", "this session" or "always"
answer to a write or edit covers the folder; it is never asked inside a read+write folder unless
`FsAccess::with_ask_writes(true)` is on. A move's "this turn" never covers a delete. An approval summary is text
for the person only: an app must not echo it to the model.

A delete is final. A read+write folder therefore lets the model change, move and delete files in it without
asking; give that mode only to folders you could restore. Neither tool is ever offered "this session" or "always".

### `delete_file`

Deletes a file, a symbolic link (the link only, never what it points to) or an empty folder. A folder with
anything in it is refused with the next step spelled out in the text.

```text
deleted a/b.txt (3 bytes).
deleted the empty folder a/old.
deleted the link a/latest (not what it pointed to).
```

A name with other hard links adds ` It had other names, which keep its content.` Windows does not report the
link count, so the note is not added there.

### `move_file`

Moves or renames a file, a link or a folder, with `from`, `to` (the full new path), and two flags that default to
false. `overwrite` replaces a **file** at `to`, and only a file; `create_dirs` makes the missing folders, like
`write_file`.

```text
moved a/b.txt to c/b.txt.
moved the folder a to b, with everything in it.
moved a.txt to b.txt, replacing the old file (5 bytes).
renamed a.txt to A.txt.
```

An existing `to` without `overwrite` is refused with a hint that fits the call (to replace a file, to choose
another name, or to give the full path when `to` is a folder). When the old name of a file cannot be removed on
Windows (an editor holds it), the text says that the file now has both names. A call that times out before its
worker started says that nothing was changed; one that timed out after it started says that it may still have been
deleted or moved, and to check with `list_files` (a move names both paths).

**Outputs echo the input.** Every text uses the paths the model typed, never a canonical path, so an app can show
a result without leaking a location. For a move the error text names the side: `from "<input>": ...` or
`to "<input>": ...`.

**Calls do not overlap.** Both tools are `parallel_safe(false)`. The model's other calls in the same step, reads
included, wait behind a running delete or move, and the result order is kept.

## What each tool prints

The model reads the text below. Paths are printed the way the model typed its `path`, so a line can be passed back
to another tool unchanged. A name that starts with `~` at the top of the working folder prints as `./~name`.

### `list_files`

One folder, a few levels deep, breadth-first, so the top of the folder comes first. Folders end in `/`, files show a
size, links are marked and never followed.

```text
README.md (2 B)
link -> (link, not followed)
src/
src/main.rs (4.1 KB)
```

It stops at `limit` entries (default 200, at most 500), at `FsLimits::list_max_visited` names, and holds at most
`FsLimits::max_open_dirs` folders open at once. Each stop ends with one line:

```text
[truncated: the limit of 10 entries was reached, so there may be more; list a sub-folder, or use find_files]
[stopped descending: too many folders at once; list a sub-folder, or use find_files]
```

### `find_files`

Paths that match a glob. A glob without `/` matches names at any depth; a glob with `/` matches from the folder.
`type` is `file` (default), `dir` or `any`. A link is listed for every `type`, as `path -> (link, not followed)`,
because it is never followed and so its target's type is unknown. A summary line ends the answer.

### `search_text`

Lines that contain a text, like `grep`. The pattern is plain text unless `regex: true`. The `output` argument picks
what comes back, and a summary ends the answer.

| `output` | One line per | Form | `limit` counts (default) |
|---|---|---|---|
| `lines` (default) | matching line | `path:line: text`, the text cut at 200 bytes on a character boundary | lines (50) |
| `files` | file with a match | `path` | files (200) |
| `count` | file with a match | `path: N lines` | files (200) |

Files with no match are not listed. A wide search is best surveyed first with `count` or `files`, then narrowed with
`path` or `glob`. Results come in the walk's order, bytewise per folder.

```text
src/a/b.rs:1: let needle = 1;
[searched 1 file]
```

`limit` is at most 200 in every mode. In `count` mode the summary also totals the matches:
`[searched 40 files; 312 matching lines in 12 files]`. When a `[truncated: ...]` or `[stopped: ...]` line is present,
the total covers only the files listed: `312 matching lines in the 12 files listed`.

**Skipped files.** The summary counts, by reason, the files it could not search, and leaves out a reason with none:
`[searched 12 files; skipped: 2 binary, 1 too large, 1 unreadable]`. `binary` has a NUL in the first 8 KiB, `too large`
is over `FsLimits::search_text_max_file_bytes` (`read_file` may still read such a file, up to its own limit), and
`unreadable` could not be opened or read. A file cut by the call's total byte limit ends the search with a
`[stopped: ...]` line instead. A folder the walk could not read adds `; 2 folders could not be read` (`1 folder`
for one). Binary files have no include option: their bytes are noise to a model, and `read_file` refuses them too.

**`glob`.** It works as in `find_files`, with the same rules. A glob without `/` matches names at any depth
(`"*.rs"`); a glob with `/` matches the path from the searched folder (`"src/**/*.rs"`). The path is relative to
`path`, so `path: "src"` with `glob: "src/*.rs"` matches nothing. When a path glob lets no file through, the answer
says how it is matched, as `find_files` does, and suggests the glob to write instead when it can (`"*.rs"` here).

**Regular expressions** use the `regex` crate's syntax: linear time, no lookaround, no backreferences. A pattern
that does not compile is refused with one fixed text per class, which never repeats the pattern. The compiled
program may take at most 1 MiB. A Unicode class such as `\w` is large once compiled, so a count on it stops early:

| Pattern | Largest `n` that compiles at 1 MiB |
|---|---|
| `\w{n}` and `\w{1,n}` | 20 |
| `\d{1,n}` | 202 |
| `[\s\S]{n}` | 1,087 |
| `(?-u:\w){1,n}` (ASCII `\w`) | 7,708 |
| `[a-z]{1,n}` | 9,360 |

A pattern over the limit is refused with a text that names the ASCII class as the way out. A line over 64 KiB is
searched in windows of 64 KiB that overlap by 4 KiB, so a match longer than 4 KiB that crosses a window edge may be
missed; the summary says when a line was searched in parts. A search that spends `FsLimits::regex_time_budget` of
matching ends with a `[stopped: the pattern is too slow on this input; ...]` line.

### `read_file`

A text file, 400 lines at a time (up to 2,000), with no line-number prefixes: a model that copies them into
`edit_file` would never match. The header gives the range.

```text
[f.txt: lines 10-12 of 50]
line 10
line 11
line 12
```

A file over `FsLimits::read_max_bytes` reads as `of at least N`. A line over 2,000 characters is cut with `… [line cut]`.
Invalid UTF-8 is shown as U+FFFD with a note, and a binary file is refused. A file with several hard links reads
as any other, and the run reports the link count as a progress note (the model's text has no note).

### `write_file`

Creates a file or replaces a whole one, atomically, up to `FsLimits::write_max_bytes` (256 KiB). A replaced file keeps
its execute bit and the text says so.

```text
created a/b.txt (3 bytes). 1 new folder(s) were created.
replaced a/b.txt (3 -> 5 bytes).
```

### `edit_file`

Replaces an exact piece of text. It must match once, unless `replace_all` is set. The file is written back only if
it is still the file that was read; otherwise the call fails and the other change stays. The first line of the answer
names the line where each replacement starts; the lines that follow show the first change with the line before and
the line after, without numbers.

```text
edited f.rs: 1 replacement at line 2
fn a() {}
let x = 2;
fn b() {}
```

With `replace_all` the header counts the replacements and lists up to 5 lines: `edited f.rs: 7 replacements at
lines 3, 9, 14, 20, 31 and 2 more lines`. A number is the line in the edited file where the replacement starts,
counted by `\n` as `read_file` does. It is where the match begins, so an `old` that starts with a newline names the
line before the visible change, and a deletion at the end of the file names a line the file no longer has.

The file and the result may be up to 2 MiB (`FsLimits::edit_max_file_bytes`). The failure texts are fixed and never
repeat what the model sent: the text was not found (with a hint when the file uses `\r\n` line ends), or it appears
N times.

## Approvals

`AllowListPolicy` decides each call of the six tools from the sandbox's own check; every other call goes to its
fallback.

| Where the path is | Verdict |
|---|---|
| inside an entry that covers the need | allowed, nothing asked (with `FsAccess::with_ask_writes(true)`, a write is asked) |
| a write inside a read-only entry, or any path in no entry | asked, unless a live grant covers it |
| in no entry, and a link leads into an entry | refused with the entry-relative name to use instead; never asked |
| a secret, a start-up file, this app's settings, the session store | refused with the sandbox's own text; no grant lifts it |

With `with_delete_and_move(true)` the same policy decides `delete_file` and `move_file`; the approvals guide
says what each ask offers and what an earlier grant covers.

The ask names the folder that a grant would cover: the target itself when it is a folder, else its parent. It
offers `Once` always, and `Turn`, `Session` and `Always` only where `wide_grant_eligible` holds. That is false for
`/`, home and its parents, `~/bin`, protected and system folders, a name with unusual characters, a path too long to
show whole, and anything under `/etc`, `/usr`, `/var`, `/bin`, `/sbin`, `/lib`, `/lib64`, `/opt`, `/boot`, `/srv`,
`/tmp`, `/mnt`, `/media`, `/run`, `/nix`, `/snap`, `/root`, `/cores`, `/private/{etc,var,tmp}`, `/System`,
`/Library`, `/Applications`, or `C:\Windows`, `C:\Program Files`, `C:\Program Files (x86)`, `C:\ProgramData`, and on
Windows the temp folders: `%TEMP%` (as given and canonicalized) and `<home>\AppData\Local\Temp`. It is also false
for a folder that sits above one of those (`/private`, `<home>\AppData`, `<home>\AppData\Local`), because a
recursive tool started there would walk into it. A wide grant also covers a call only when the call's own folder
passes the same rule. One
function decides the offer, the check, the tool's own search and the seeds, so a wider grant on such a folder never
covers a call, however it arrived, and a seed of one is refused with `GrantRefusal::NotEligible`. A `Once` seed given
to a run (`TurnInput::with_grants`) covers its folder for the whole run, not one call: seeds come from the app, never
from the model, and the app chose to give it.

A grant is an `fs/dir` key: the folder's canonical path, with `%`, control characters and bytes that are not UTF-8
written as `%XX`. `dir_key` builds one and `entry_of` reads one back, as the folder and `Access::Read` (or
`ReadWrite` for a Write grant), for a `GrantSink` that keeps `allowed-dirs.json`.

```
use llm_discovery_agent_core::fs_sandbox::CanonicalDir;
use llm_discovery_agent_core::fs_tools::{dir_key, entry_of};
use llm_discovery_agent_core::{Grant, GrantScope, SubjectAction, SubjectKind};

# fn main() -> Result<(), Box<dyn std::error::Error>> {
let dir = CanonicalDir::new(std::env::temp_dir())?;
let key = dir_key(&dir);
let grant = Grant::seed(key, SubjectAction::Write, GrantScope::Always, dir.display(), SubjectKind::Path);
let (path, _access) = entry_of(&grant).ok_or("not an fs grant")?;
// the key spells the shown form, which has no Windows `\\?\` prefix
assert_eq!(path, std::path::Path::new(dir.display()));
# Ok(())
# }
```

The tool checks its path again when it runs, so a folder swapped for a link after the approval is refused, and a
grant covers only the folder it was approved for (a `Once` grant, only that one). A call under a wide grant whose
own folder cannot carry one is refused with "this folder needs its own approval" and asked again. A wide grant
covers a path only when it is written below the folder: a path that goes through a link in its parent needs `Once`.
The ask and the grant never reach the model or the session files.

### Naming the working folder

`FsAccess::with_anchor_asks(true)` (off by default) makes an ask for a call **below the anchor** (the working folder)
name the anchor, so one answer covers the project. The ask then has the key `dir_key(anchor)`, covers the anchor, and
shows the file's path as its label. It applies only when all of these hold: the flag is on; the path is outside every
entry, or needs a write in a read-only entry; the call's folder is strictly below the anchor; that folder can carry a
wide grant itself (`wide_grant_eligible`, and the folder exists, so a write that creates folders keeps today's ask); the
anchor passes `wide_grant_eligible`; and, for a write in a read-only entry, that entry is the anchor or above it. In
every other case the ask is as before: the folder the call needs, with its own key.

An answer of "this call" to such an ask runs the call only if the path is still the one that was approved: the
tool compares the path it now resolves to with the approved label, and refuses with the "path changed" text
when they differ, when the label was cut by its length cap, or when the grant came from a seed. A grant covers
what its ask named: an app that saves an approval as an allowed folder covers more than the grant would, because
saved entries are not held to the wide-grant rule on the folders below them.

### Why a folder cannot carry a wide grant

`wide_grant_refusal(&sandbox, dir)` returns `None` when `wide_grant_eligible` holds, and otherwise the first rule
that fails, as a `WideRefusal`. Log `WideRefusal::describe()`, never the `Debug` form: `SystemOrTemp` holds a path.

| `WideRefusal` | The folder |
|---|---|
| `Root` | `/` or a drive root |
| `Home` | the home folder itself |
| `AboveHome` | a folder above home |
| `UnknownHome` | home is not known and the folder is too shallow to tell |
| `HomeBin` | `~/bin` or below |
| `SystemOrTemp { folder }` | on or under a system or temp folder; `folder` is that folder |
| `AboveSystem` | above a system or temp folder |
| `Protected` | in or under a protected, secret or auto-run folder |
| `UnusualName` | unusual characters, a display too long to show, or a path too long for a key |
| `Network` | a network path, or one with no drive letter (Windows only) |
| `NotCanonical` | not a canonical absolute path |

## Install and the session store

```
use llm_discovery_agent_core::AgentBuilder;
use llm_discovery_agent_core::fs_tools::FsAccess;

fn install(builder: AgentBuilder<()>, access: FsAccess) -> AgentBuilder<()> {
    // after `policy(..)`: the policy set so far becomes the fallback
    builder.fs_tools(access)
}
```

`AgentBuilder::fs_tools(access)` registers the toolkit, wraps the policy set so far as the fallback of
`AllowListPolicy`, and protects the session store at the start of every turn. A `policy(..)` call after it replaces
the wrap, and `build()` then fails with `ToolkitError::PolicyMissing`. Installing twice is the duplicate-toolkit
error. A tool of any other source that is named like an fs tool is a duplicate-tool error, so the policy's names
can only be the toolkit's own.

**A harness MUST keep the session store out of the model's reach.** The records hold the conversation, and a model
that could write them could plant fake results or messages for the next turn. The install protects the folder that
`HistoryStore::location()` reports (`FileStore` reports its root). A store with its own files returns that path from
`location()`, or the app calls `FsAccess::protect` itself. With no location the library logs `fs_store_unprotected`
once. If the folder cannot be protected, every fs call, reads included, is refused with a fixed text until a later
turn protects it.

## Build cost of `fs-tools`

The feature adds `regex`, `regex-automata` and `regex-syntax` (minimal features) to the target build. Measured on
2026-12-21 at commit `ceb2afc`, rustc 1.100.1, Linux x86_64, release profile without strip, each build in its own
target dir.

| What | Command | Result |
| --- | --- | --- |
| Binary without `fs-tools` | `cargo build --release --locked -p llm-discovery-agent --example chat --features file-store` | 14,077,624 bytes (text 10,238,186) |
| Binary with `fs-tools` | `cargo build --release --locked -p llm-discovery-agent --example fs_tools --features fs-tools` | 15,792,040 bytes (text 11,268,800) |
| Regex share of that binary | `nm -S -t d -C fs_tools`, summed over the `regex`, `regex_automata` and `regex_syntax` symbols | 416,097 bytes (0.40 MiB); the same sum for `chat` is 0 |
| Cold cost of the regex crates | `cargo build --locked --timings -p llm-discovery-agent-core --features fs-tools` after a default build in the same dev target dir | `regex-syntax` 1.58 s, `regex-automata` 1.82 s, `regex` 0.40 s (3.8 s of CPU); the whole step took 12.7 s wall with `llm-discovery-agent-core` itself at 10.3 s |

The two binaries are different programs, so the 1.63 MiB difference is the whole fs toolkit plus the example, not the
regex path alone; the symbol sum is the regex path. The timing reports are in `target/`, not in the repository.

## See also

How asks, scopes, grants and seeds work in general is in [`approvals_guide`](crate::approvals_guide). The facade
crate's `fs_tools` example wires a terminal approver and a printing grant sink around the install above.
