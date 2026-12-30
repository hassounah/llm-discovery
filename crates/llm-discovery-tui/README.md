# llm-discovery-tui

A terminal UI demo for [`llm-discovery`](https://crates.io/crates/llm-discovery): scan localhost or a network range for
self-hosted LLM providers and browse the models they serve.

- MSRV: Rust 1.97.1 (`cargo install --locked llm-discovery-tui`). The library `llm-discovery` itself needs 1.85.

## Install and run

```text
cargo install --locked llm-discovery-tui
llm-discovery-tui                       # loopback plus every network this machine is attached to
llm-discovery-tui 192.168.1.0/24,gpu1   # scan a range and a host name
llm-discovery-tui --list-providers      # ids, names and default ports
```

Targets are hosts, ranges or names, never URLs or `host:port`. Public addresses are refused unless
you pass `--allow-public`; only scan networks you are allowed to scan. Run `llm-discovery-tui
--help` for every option, and see the
[troubleshooting guide](https://github.com/hassounah/llm-discovery/blob/main/crates/llm-discovery/docs/troubleshooting.md)
when nothing shows up.

## Features

| Feature | Default | What it does |
|---|---|---|
| `chat` | yes | Press Enter on a model to chat with it, through [`llm-discovery-agent`](https://crates.io/crates/llm-discovery-agent), with file tools for models that support them. It adds an HTTP, TLS and JSON client stack to the binary, so the binary is noticeably larger. |

Install without it for a scan-and-browse binary: `cargo install --locked llm-discovery-tui --no-default-features`.
With the feature off, Enter on a model opens no pane and shows "chat is not built in; reinstall with `cargo install llm-discovery-tui`".

## Credentials

Servers that want a key are listed with no models until you offer one. Export
`LLM_DISCOVERY_TOKEN_<ID>` (for example `LLM_DISCOVERY_TOKEN_SGLANG`) for one provider, or
`LLM_DISCOVERY_TOKEN` for every provider, before starting. Some servers (SGLang started with
`--api-key`, for example) answer 401 on every path, so only their port suggests what they are and
the screen says "probably SGLang (auth required)". Setting `LLM_DISCOVERY_TOKEN_<ID>` also offers
that key to such a server: one in the scan's scope, on that provider's ports, that asks for
authentication. A key for another provider is never offered to it. A key is never shown, copied or saved,
and a cached hint never receives one. If the port sweep also finds the same endpoint open, the
sweep's result is used instead, and it follows the normal credential rules (a key goes only to a
server that asks for it). Servers whose certificate does not verify need
`--ca-file PATH` (or `--insecure` on a network you trust).

## Privacy

The terminal UI keeps a hint cache so a later scan can look at the servers it found before. It is a
map of your network: the address and port of each server found, the provider, the model ids it
served, and when it was last seen. Entries older than 30 days are dropped. It holds no keys.

- The cache lives in your user cache directory (`$XDG_CACHE_HOME` or `~/.cache` on Linux,
  `~/Library/Caches` on macOS, `%LOCALAPPDATA%` on Windows), in a directory only you can read. The
  help modal (`?`) shows the exact path.
- `--no-cache` neither reads nor writes it for that run.
- `--clear-cache` deletes it, and the last copied JSON, and exits.
- If the clipboard is unavailable, the `c` key writes the JSON to `last-copied.json` next to the
  cache (also private to you), and the footer says where.

## Headless mode

`--json` (or standard output not being a terminal) runs the scan without the interface. It reads no
cache and writes none.

| Option | Standard output |
|---|---|
| `--json` or `--json=events` | One JSON event per line (NDJSON), the library's `ScanEvent` shapes. `Progress` events are left out unless you pass `--progress`. |
| `--json=models` | One JSON array of models, written when the scan ends. |

The format needs the `=`, so that `--json 192.168.1.0/24` is the flag followed by a target.

When you did not pass `--json` and output is piped, a one-line `note: stdout is not a terminal ...`
goes to standard error so the format is not a surprise. When you gave no targets, a line
`note: no targets given; scanning loopback and every network this host is attached to` says what the
scan covers.

Standard error carries one sanitized line per diagnostic, as `error[<code>]: <message>` or
`warning[<kind>]: <message>`. The `<code>` is the library's stable error code, each explained in the
[troubleshooting guide](https://github.com/hassounah/llm-discovery/blob/main/crates/llm-discovery/docs/troubleshooting.md).

| Exit code | Meaning |
|---|---|
| 0 | The scan completed, including with zero models. |
| 1 | A runtime error (`http_client`, `no_runtime`), a scan deadline that passed, a cancelled scan, SIGINT, or output that could not be written. |
| 2 | A usage error: bad arguments, the token rule below, or `options`, `target`, `no_hosts`, `out_of_scope`, `too_many_hosts`, `identify_required`. |

A scan the library rejects before it starts (for example `out_of_scope` or `no_hosts`) still ends
with a final `finished` event whose `error` field has the `code` and `message`, so a script reading
only standard output sees why. Argument errors (`usage`) and output that cannot be written (`io`)
are reported on standard error only.

On SIGINT (Ctrl-C) the scan is cancelled and what was found is still written: the remaining events
and a final `finished` event with `"cancelled": true`, or the partial array. Standard error says
`scan cancelled` and the exit code is 1.

**Schema.** Every model object has a `schema_version` field (currently `1`). Fields are only added
within a version, so ignore ones you do not know.

**The `--yes` rule.** If any `LLM_DISCOVERY_TOKEN*` variable is set and you give no targets, the scan
would offer the key to servers on every local network, so headless mode refuses with exit code 2.
Name the targets, or pass `--yes` if you mean it.

```text
# The ids of every model found on a range
llm-discovery-tui 192.168.1.0/24 --json=models | jq -r '.[].card.id'

# The address of each server as it is identified, while the scan runs
llm-discovery-tui 192.168.1.0/24 --json | jq -r 'select(.event == "provider_identified") | .endpoint.base_url'
```

## Keys

In the text modes (editing targets, editing the filter) every key is literal text, global keys are
suppressed, Enter commits, and Esc cancels. Ctrl-C quits in every mode.

### Normal mode

| Key | Action |
|---|---|
| Tab / Shift-Tab | Cycle focus |
| p | Toggle the left overlay (narrow layout) |
| ↑/↓ k/j, PgUp/PgDn, Home/End | Move |
| Enter / → / ← | Expand or collapse the endpoint group |
| Space | Toggle a provider or capability checkbox |
| a / n (Providers) | All / none |
| e (Targets) | Edit the targets |
| 1 / 2 / 3 / 4 | Preset Quick / Standard / All / Custom |
| s | Start scan (Enrich without Identify shows the error inline) |
| x | Cancel the scan |
| c | Copy the selection as pretty JSON (the only copy key; cached rows are refused) |
| / | Edit the filter |
| w / ? | Warnings / help window (↑/↓ PgUp/PgDn scroll) |
| q | Quit (cancels the scan and restores the terminal) |

In the warnings and help windows, Up/Down (or k/j), PgUp/PgDn and Home/End scroll, and Esc, q or
Enter closes. End shows the last line, including how many warnings were not kept.

### Chat mode

Enter on a model opens a chat with it. Keys come from the environment (`LLM_DISCOVERY_TOKEN…`); there is
no key prompt. A key is sent only to the server the scan sent it to, and never over a connection whose
certificate was not verified (the pane says so; pass `--ca-file PATH` to trust that server, then reopen
the chat). `--insecure` accepts an unverified certificate only for servers the scan could not verify, and
never lets a key go with it.

The chat runs on [`llm-discovery-agent`](https://crates.io/crates/llm-discovery-agent). The conversation is
never written to disk, and closing the program ends it. Closing a chat with Ctrl-D keeps its conversation,
so reopening it carries on.

**File tools.** A model that reports tool support can read, search and edit files in folders you allow. Quick start:

```sh
llm-discovery-tui --allow-dir .
```

Then press Enter on a model.

- **Folders.** `--allow-dir PATH` lets the tools read PATH and change, move and delete files in it,
  `--allow-dir-read-only PATH` only read it
  (both repeatable; your shell expands `~`). A folder that is missing, is a file, or cannot be allowed whole
  (your home folder, `/`, a system or temp folder) stops the start with exit code 2, so `--allow-dir ~` is
  refused. `/dirs` (or Alt-W) in the chat lists the folders and edits them. `--no-tools` offers no tools at all.
- **Approvals.** A read or write outside the folders you allowed asks first; inside a folder allowed with
  `--allow-dir` the tools read, change, move and delete files without asking. A write into a folder allowed with
  `--allow-dir-read-only` asks first, like one outside the folders. The prompt keys are
  `o` or Enter (this call only), `t` (this turn), `s` (this session), `a` then `y` (always), `n` or Esc (deny)
  and `x` (deny and stop). The approve keys count only after one second with no key pressed (every key
  restarts the wait, and the title says "keys ready in 1 s"); `n`, Esc and `x` always work, so a key you were
  already typing cannot approve anything. At a prompt Esc denies the call and does not stop the reply (the
  Esc row of the key table below is for when no prompt is open); `x` denies and stops.
  A turn asks at most 10 times; more are denied and the model is told. The chat needs a window of at least
  80x24; on a smaller screen an open prompt can only be denied.
- **What the model can do to your files.** In a folder allowed with read+write the model can change, move and
  delete files without asking. There is no trash: a delete is final, so allow read+write only for folders you
  could restore (version control helps).

  | Action | In a read+write folder | Outside the folders, or in a read-only folder |
  |---|---|---|
  | read, list, search | no ask | asks outside the folders; a read-only folder allows reads |
  | write, edit | no ask | asks; this call, this turn, this session or always |
  | delete | no ask, no trash | asks, unless a "this turn", "this session" or "always" answer to a write or edit covers the folder; this call only |
  | move or rename | no ask | asks for each side that is not in a read+write folder; this call, or this turn for a file that replaces nothing |

  A delete or move is asked outside a read+write folder, unless an earlier "this turn", "this session" or "always"
  answer to a write or edit covers the folder; it is never asked inside a read+write folder unless ask-writes is
  on. A move that replaces a file and a move of a folder are asked one at a time. A "this turn" answer
  to a move lets the model change and replace files in the covered folders for the rest of the turn, but never
  delete them. Neither a delete nor a move is offered "this session" or "always".
- **Always.** An "always" answer is saved as a folder in `allowed-dirs.json`, in the `llm-discovery` folder of
  your config directory (`$XDG_CONFIG_HOME` or `~/.config` on Linux, `~/Library/Application Support` on macOS,
  `%APPDATA%` on Windows). A saved folder covers the whole folder and what is under it, which is more than the
  single call you approved would have; remove it in `/dirs`. Folders such as your home folder or `/tmp` are
  offered "this call" only.
- **Privacy.** Tool results, including file text, are sent to the model's server like any message. Over X11
  the clipboard is readable by other programs, so copy with care.
- **Tools are off?** The status line names the reason: the model does not report tool support, you turned them
  off, its context window is too small for the tools (set `--context-length`), or the working folder cannot be
  read. If the server can do tools but does not report them, start it with tool parsing first (SGLang:
  `--tool-call-parser <name>`; llama.cpp: `--jinja`), then rescan. `/tools` is the override for a server you
  know supports them.
- **`/tools`.** Typed as the whole line (there is no key), it turns the file tools on or off for the current
  model until you quit; nothing is saved. It can turn them on for a model whose server does not report tool
  support (the server may then reject the request, and the pane says how to turn them off again), and off for
  one that does. It applies from your next message, never to a reply that is running. Approvals work as
  before: a use outside the allowed folders asks first, and inside them it does not. It cannot override
  `--no-tools` or a context window that is too small for the tools. If the server's identity or certificate
  check changes during the session, the chat restarts and a choice to turn tools on is dropped (a choice to
  turn them off is kept).

- **Context window.** Older messages are left out of a request when the conversation outgrows the model's
  window, and the pane says so in a note the first time. A server that does not report its window is
  assumed to have 4096 tokens, so a long chat with such a model starts leaving things out early. Start the
  TUI with `--context-length TOKENS` to set the size (at least 1); it replaces the size the server
  reports, so set it no larger than the server really serves.
- **Reasoning.** Text a model writes between `<think>` and `</think>` is shown as reasoning, which is hidden
  until you press Alt-S.
- **Retries.** A failed request is tried up to three times in all, with a note before each new try ("trying
  again in 2s (attempt 2 of 3)"). A model that is still loading gets up to ten minutes per try to start its
  reply, so a model that never answers holds the pane for up to about half an hour; Esc stops it at any time. Alt-A asks the same question again, and the model sees it once, without the
  replies it replaces.

Plain keys are typed text; commands are Ctrl-D, Esc and exactly-Alt chords. Alt chords need the terminal to
send Alt as Meta/Esc (macOS: enable "Use Option as Meta key" or "Esc+"); otherwise type `/help`.

| Key | Action |
|---|---|
| Enter | Send the message |
| Esc | Stop the reply (does nothing when idle) |
| Ctrl-D | Close the chat on an empty input (the transcript is kept); otherwise delete a character |
| Alt-S | Show or hide the reasoning |
| Alt-A | Retry the last message |
| Alt-X | New conversation (asks first) |
| Alt-H | This help |
| Alt-W | The folders the model may use (/dirs) |
| PgUp/PgDn, End | Scroll the transcript; End follows the newest text |
| Backspace, Delete, ←/→, Home | Edit the message |

### /dirs modal

`/dirs` (or Alt-W) lists the folders the model may use. Edits are staged, and nothing changes until you apply them.

| Key | Action |
|---|---|
| ↑/↓ k/j | Select a folder |
| d | Remove the selected folder (staged until s) |
| m | Switch the selected folder between read and read+write, where the model can change, move and delete files without asking (staged until s) |
| s | Apply the staged changes (a second s confirms what else would be removed) |
| y, n | Answer the question that is open |
| Esc | Close (asks first when changes are staged) |

Pressing d or m a second time on the same row un-stages it. Each row ends with tags that say what is wrong with it:

- `[missing]`: the folder is not on disk now.
- `[changed since saved]`: it is not the folder that was approved (moved, replaced, or now refused), so it is not used.
- `[active at next start]`: it is saved, but not live in this run.

While an apply runs, Esc shows a note and the apply goes on. Applying stops a running reply, and removes the same
folders' session grants from your other chats. When the saved file cannot be written, changes last for this run
only and the Always prompt says so.

## Packaging

The published `.crate` holds the sources and licences only. It leaves out `tests/` (the pty smoke
tests and the headless tests) and the render snapshots, so `cargo test` cannot run the full test
suite from the unpacked tarball. `cargo build` and `cargo test --no-run` work. Distro packagers
should build from the git tag for the release they are packaging (`v<version>`) when they want to
run the tests.
