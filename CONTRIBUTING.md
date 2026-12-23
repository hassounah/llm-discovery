# Contributing

## Getting started

Clone the repository and run `cargo test --workspace --all-features --locked`. Tests use loopback
listeners only; never point a test at a real network.

### Toolchains

- **Stable** (pinned in `rust-toolchain.toml`) for everyday work.
- **1.85**, the core library's minimum Rust version: `rustup toolchain install 1.85`.
- **1.97.1**, the minimum Rust version of the client's, the agent's and the TUI's: `rustup toolchain install 1.97.1`.
- **The pinned nightly** named in `.github/workflows/ci.yml` (search for `nightly-`), used only by
  the docs.rs build check and the public API scan.

### Tools

| Tool | Install | Used for |
|---|---|---|
| cargo-insta | `cargo install --locked cargo-insta` | reviewing snapshot changes |
| cargo-hack | `cargo install --locked --version 0.6.47 cargo-hack` | the feature powerset check |
| cargo-deny | `cargo install --locked --version 0.22.3 cargo-deny` | licences, bans, sources, advisories |
| cargo-semver-checks | `cargo install --locked --version 0.52.0 cargo-semver-checks` | API compatibility against the latest `llm-discovery` on crates.io |
| gitleaks | see its releases page | the secret scan CI runs over the full history |

### Running each CI job locally

| Job | Command |
|---|---|
| fmt | `cargo fmt --check` |
| clippy | `cargo clippy --workspace --all-targets --all-features --locked -- -D warnings` |
| test | `cargo test --workspace --all-features --locked` |
| test (no default features) | `cargo test -p llm-discovery --no-default-features --locked` |
| doctest | `cargo test --doc --workspace --all-features --locked` |
| msrv-lib | `cargo +1.85 check -p llm-discovery --all-features --locked` |
| msrv-tui | `cargo +1.97.1 check -p llm-discovery-tui --all-features --locked` |
| msrv-client | `cargo +1.97.1 check -p llm-discovery-client --all-features --locked` (and `--no-default-features`) |
| msrv-agent | `cargo +1.97.1 check -p llm-discovery-agent-core -p llm-discovery-agent --all-features --locked` (and `--no-default-features`) |
| check-diagnostics | `cargo xtask check-diagnostics` (the agent's `on_unimplemented` messages and error texts) |
| examples | `cargo build -p llm-discovery-client -p llm-discovery-agent --examples --all-features --locked`; each example run with no arguments prints its usage and exits with 2 (except `mock`, which needs no arguments and exits 0) |
| dep-floors | `cargo xtask check-floors` (blocking only on a release PR) |
| release-set | `shellcheck .github/scripts/release-set.sh && bash .github/scripts/release-set.sh --self-test` |
| deny | `cargo deny check bans sources licenses` (and `cargo deny check advisories`) |
| check-deps, check-actions | `cargo xtask check-deps`, `cargo xtask check-actions` |
| gitleaks | `gitleaks git --config .gitleaks.toml --redact .` |
| hack | `cargo hack --feature-powerset --no-dev-deps -p llm-discovery check` (the same for `llm-discovery-client`, and for `llm-discovery-agent-core` with `--exclude-features __test-support`) |
| docs-stable | `cargo doc --no-deps --workspace --locked` |
| docs-nightly | `cargo +<pinned nightly> doc --no-deps -p llm-discovery --all-features --locked` |
| package | `cargo package -p llm-discovery -p llm-discovery-tui -p llm-discovery-client -p llm-discovery-agent-core -p llm-discovery-agent --locked && cargo xtask check-package` (commit first: it refuses a dirty tree) |
| api-scan | `cargo xtask api-scan` |
| docs | `cargo xtask docs --check` (`cargo xtask docs` rewrites the generated provider table) |
| semver | `cargo semver-checks --package llm-discovery --default-features --features blocking`, and the same for `llm-discovery-client`, `llm-discovery-agent-core` and `llm-discovery-agent` with `--features blocking,schemars` (it needs a published version to compare against, so a crate with no version on crates.io is skipped) |
| pr-title | `bash .github/scripts/check-pr-title.sh "<title>"` (and `--self-test` for the script's own table) |

Live tests (ignored by default) run a crate against a real server: `LLM_DISCOVERY_<CRATE>_LIVE=<base-url> LLM_DISCOVERY_<CRATE>_LIVE_MODEL=<id> cargo test -p <crate> --test live -- --ignored`, where `<CRATE>` is `CLIENT` or `AGENT` and `<crate>` is `llm-discovery-client` or `llm-discovery-agent-core`.

Set `CARGO_INCREMENTAL=0` if disk space is tight: incremental caches grow to many gigabytes.

### Snapshots

Snapshot tests use [insta](https://insta.rs). When one fails because the output changed on
purpose, run `cargo insta review`, read each diff, and accept only the ones you meant. Commit the
`.snap` files with the change that caused them.

### The `docs/` directory

`docs/` at the repository root is gitignored: it holds planning notes that are not part of the
project. The documentation that ships is under `crates/llm-discovery/docs/` (the troubleshooting
guide and the generated provider table) and in the READMEs.

### Pull requests

Keep a change focused, add tests, and make sure every CI job above is green. A new public item needs
a doc comment. Library code does not use `unwrap`, `expect` or `unsafe`.

### PR titles

Pull requests are squash-merged, and **only the PR title counts**: it becomes the commit message on
`main`, and the commit messages inside your branch and the PR description are dropped. release-plz
reads the title to choose the next version and to write the changelog, so the title must be a
[Conventional Commit](https://www.conventionalcommits.org/): `<type>[(scope)][!]: <description>`,
for example `fix(tui): keep the cursor in view` or `feat!: remove the old API`.

| Type | Changelog section | Version bump while the crates are 0.x |
|---|---|---|
| `feat` | Added | patch |
| `fix` | Fixed | patch |
| `security` | Security | patch |
| `perf`, `refactor`, `revert` | Changed | patch |
| `docs` | Documentation | patch |
| `test`, `ci`, `build`, `style`, `chore` | not listed | none on their own |
| any type with `!` (for example `feat!:`) | the type's section, marked **breaking** | minor |

A release happens only when a change touches a packaged file. While the crates are 0.x, a `!` bumps
the minor version and everything else bumps the patch version. A `BREAKING CHANGE` footer does not
work, because only the title reaches `main`: use the `!`.

Rules the `pr-title` check enforces (`.github/scripts/check-pr-title.sh`, run it locally with
`bash .github/scripts/check-pr-title.sh "<title>"`):

- the type is one of the lowercase types above;
- an optional scope in parentheses is lowercase letters, digits, `.`, `_`, `/` or `-`, and starts
  with a letter or digit, for example `fix(tui)`;
- an optional `!`, then a colon and **one** space, then a description that starts with a non-space
  character.

To fix a failing title, open the PR, click **Edit** next to the title, change it and save. The
check re-runs by itself; you do not need to push.

Write the title as text for users: it is copied into `CHANGELOG.md` and the GitHub release notes
unchanged, so say what changed for a user (`fix(tui): keep the cursor in view when the list
scrolls`), not what you did (`fix stuff`), and do not put links or `@` mentions in it.

### Breaking changes

If your change breaks the public API of `llm-discovery`, `llm-discovery-client` or an agent crate (the two agent crates are bumped together, and the facade's pin on `llm-discovery-agent-core` stays exact), the `semver` job fails, and the bump is
yours: release-plz's own semver check is off. In the same pull request, use a `!` title and bump the
version to the next minor, with every edit in this list together, because Cargo rejects a path
dependency whose requirement no longer matches:

1. the crate's version: `[workspace.package] version` in the root `Cargo.toml` for `llm-discovery`, or `version` in `crates/llm-discovery-client/Cargo.toml` for the client (a breaking `llm-discovery` release is a breaking client release too, so bump both);
2. the `version = "..."` requirement on the bumped crate in the crates that depend on it (the TUI, the client and `xtask`);
3. `Cargo.lock`, with `cargo update --workspace`;
4. for the agent group only, the facade's exact `=` pin on `llm-discovery-agent-core`, which moves with the group.

Or change only item 1 and run `release-plz update`, which rewrites items 2 to 4. If two pull
requests that break the API are open at the same time, the second to merge must rebase onto `main`
and drop its own version bump (the first one already moved the version); otherwise the edits
conflict or skip a minor.

Do not edit `CHANGELOG.md` outside the release PR: release-plz writes it there (see
[RELEASING.md](RELEASING.md)).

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
- [ ] In a chat with a tool-capable model, started without `--allow-dir` in a project folder under
      your profile, a write is asked about. The keys do nothing for the first second, then `o`
      approves it (open the details with `v` first if the path does not fit) and the file is written.
- [ ] Answering `a` then `y` to a later ask creates `%APPDATA%\llm-discovery\allowed-dirs.json`, and
      `/dirs` (or Alt-W) lists that folder.
- [ ] A chat starts, `Esc` stops a reply and leaves the prompt usable, and quitting restores the
      terminal.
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
