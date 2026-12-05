# Contributing

This file is a skeleton and is completed in a later step.

## Development

- Toolchain: stable Rust. The library supports Rust 1.85 and the TUI supports Rust 1.88.
- Before opening a pull request run `cargo fmt --check`, `cargo clippy --workspace --all-targets
  --all-features -- -D warnings` and `cargo test --workspace`.
- Tests use loopback listeners only. Never point tests at a real network.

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
