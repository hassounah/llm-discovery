# The fs toolkit

The `fs` toolkit gives a model six tools to look at and change files inside a `Sandbox`: `list_files`,
`find_files`, `search_text`, `read_file`, `write_file` and `edit_file`. It needs the `fs-tools` feature.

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

Lines that contain a text, like `grep`. The pattern is plain text unless `regex: true`. Each match is
`path:line: text`, the text cut at 200 bytes on a character boundary, and a summary ends the answer.

```text
src/a/b.rs:1: let needle = 1;
[searched 1 files; 0 skipped as binary or too large]
```

Files over `FsLimits::search_text_max_file_bytes`, binary files (a NUL in the first 8 KiB) and files that cannot be
opened are skipped and counted. A `glob` without `/` matches names at any depth; a glob with `/` matches from the
searched folder.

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
it is still the file that was read; otherwise the call fails and the other change stays. The answer shows the line
of the first change with the line before and the line after.

```text
edited f.rs: 1 replacement(s)
fn a() {}
let x = 2;
fn b() {}
```

The file and the result may be up to 2 MiB (`FsLimits::edit_max_file_bytes`). The failure texts are fixed and never
repeat what the model sent: the text was not found (with a hint when the file uses `\r\n` line ends), or it appears
N times.
