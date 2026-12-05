# llm-discovery-tui

A terminal UI demo for [`llm-discovery`](../llm-discovery): scan localhost or a network range for
self-hosted LLM providers and browse the models they serve.

- MSRV: Rust 1.88 (`cargo install --locked llm-discovery-tui`). The library itself needs 1.85.

> Status: early development.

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
