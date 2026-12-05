# Contributing

This file is a skeleton and is completed in a later step.

## Development

- Toolchain: stable Rust. The library supports Rust 1.85 and the TUI supports Rust 1.88.
- Before opening a pull request run `cargo fmt --check`, `cargo clippy --workspace --all-targets
  --all-features -- -D warnings` and `cargo test --workspace`.
- Tests use loopback listeners only. Never point tests at a real network.

## Terminal smoke tests

`cargo test -p llm-discovery-tui --test pty_smoke` runs the real binary in a pseudo-terminal on
Linux and macOS (CI runs it on both). The forced-panic case uses `LLM_DISCOVERY_TUI_TEST_PANIC=1`,
which exists only in debug builds, so run these tests without `--release`.

### Windows smoke checklist (run by hand before a release)

The pty test does not run on Windows. In Windows Terminal, and once more in the legacy console host
(`conhost`), with a debug build of `llm-discovery-tui`:

- [ ] It starts, draws the three left panels and the results pane, and shows no stray characters.
- [ ] `?` opens the help modal, `Esc` closes it, and `q` quits with the prompt back and the cursor
      visible.
- [ ] `e` then typing `q` types a letter and does not quit; `Ctrl-C` then quits and restores the
      terminal.
- [ ] Resizing the window below 80x24 shows "terminal too small", and enlarging it redraws.
- [ ] `set LLM_DISCOVERY_TUI_TEST_PANIC=1` then running it prints the panic message on the normal
      screen, with the prompt usable afterwards (type a command to check that input is not hidden).
- [ ] `NO_COLOR=1` draws no colour, and the selected row is still marked with `>` and reverse video.

## Recording fixtures

Fixtures under `crates/llm-discovery/tests/fixtures/<provider>/<label>/manifest.json` are either
synthetic or recorded from a server you run yourself, never from one you do not control.

```text
cargo xtask record --url http://HOST:PORT --provider <id> --label <tag> [--token-env VAR]
```

The recorder is plain http only, follows no redirects, ignores proxy settings, sends the token (if
any) only to that origin, and refuses to overwrite an existing label. It scrubs every body and
header, runs a self-check, and writes nothing if the self-check fails. The scrubber cannot know a
secret that has no recognisable shape (a bare word in a `Server` header, a free-text note), so the
review below is the backstop.

Checklist before you commit a recorded fixture:

- [ ] Read the whole `manifest.json`, not only the redaction summary. Search it for your host name,
      user name, project names, internal URLs, model paths and anything you would not post publicly.
- [ ] Confirm `expected_provider` and `expected_confidence` (the recorder writes `Confirmed`).
- [ ] The server was started by you, with no real credentials in its configuration. Rotate the
      token you used for the recording if it protected anything real.
- [ ] `gitleaks git --config .gitleaks.toml --redact .` is clean on your branch (CI runs it over the
      full history on every pull request).
- [ ] No request headers are stored, and the body of each entry is at most 64 KiB.
- [ ] If the server was not an official release, say so in the pull request.
