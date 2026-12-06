# llm-discovery-tui

A terminal UI demo for [`llm-discovery`](../llm-discovery): scan localhost or a network range for
self-hosted LLM providers and browse the models they serve.

- MSRV: Rust 1.88 (`cargo install --locked llm-discovery-tui`). The library itself needs 1.85.

> Status: early development.

## Install and run

```text
cargo install --locked llm-discovery-tui
llm-discovery-tui                       # scan this machine's networks
llm-discovery-tui 192.168.1.0/24,gpu1   # scan a range and a host name
llm-discovery-tui --list-providers      # ids, names and default ports
```

Targets are hosts, ranges or names, never URLs or `host:port`. Public addresses are refused unless
you pass `--allow-public`; only scan networks you are allowed to scan. Run `llm-discovery-tui
--help` for every option, and see the
[troubleshooting guide](https://github.com/hassounah/llm-discovery/blob/main/crates/llm-discovery/docs/troubleshooting.md)
when nothing shows up.

## Credentials

Servers that want a key are listed with no models until you offer one. Export
`LLM_DISCOVERY_TOKEN_<ID>` (for example `LLM_DISCOVERY_TOKEN_SGLANG`) for one provider, or
`LLM_DISCOVERY_TOKEN` for every provider, before starting. A key is never shown, copied or saved,
and a cached hint never receives one. Servers whose certificate does not verify need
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

## Keys

In the text modes (editing targets, editing the filter) every key is literal text, global keys are
suppressed, Enter commits, and Esc cancels. Ctrl-C quits in every mode.

### Normal mode

| Key | Action |
|---|---|
| Tab / Shift-Tab, p | Cycle focus / toggle the left overlay (narrow layout) |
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
| w / ? | Warnings modal / help modal |
| q | Quit (cancels the scan and restores the terminal) |
