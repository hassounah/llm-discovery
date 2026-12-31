# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project adheres to
[Semantic Versioning](https://semver.org/).

**0.x policy:** while the version is 0.x, minor releases may contain breaking changes. Changes to the
JSON output shape and to the built-in provider table are treated as behavioural changes and are
listed here.

## [Unreleased]

## [0.1.9](https://github.com/hassounah/llm-discovery/compare/v0.1.8...v0.1.9) - 2026-12-30

### Added

- Delete_file and move_file in agent-core's fs toolkit; TUI chat opts in ([#49](https://github.com/hassounah/llm-discovery/pull/49))

## [0.1.8](https://github.com/hassounah/llm-discovery/compare/v0.1.7...v0.1.8) - 2026-12-27

### Added

- Tool detection for SGLang and llama.cpp, and a /tools toggle in the chat ([#45](https://github.com/hassounah/llm-discovery/pull/45))

## [0.1.7](https://github.com/hassounah/llm-discovery/compare/v0.1.6...v0.1.7) - 2026-12-24

### Added

- *(tui)* File tools in the chat, with approvals, allowed folders and /dirs ([#43](https://github.com/hassounah/llm-discovery/pull/43))

## [0.1.6](https://github.com/hassounah/llm-discovery/compare/v0.1.4...v0.1.6) - 2026-12-21

### Fixed

- *(release)* Release test job mounts the fs_sandbox fixture; next patch for the unpublished release ([#38](https://github.com/hassounah/llm-discovery/pull/38))

## [0.1.4](https://github.com/hassounah/llm-discovery/compare/v0.1.3...v0.1.4) - 2026-12-19

### Added

- *(tui)* Chat runs on llm-discovery-agent, with no tools ([#34](https://github.com/hassounah/llm-discovery/pull/34))

## [0.1.3](https://github.com/hassounah/llm-discovery/compare/v0.1.2...v0.1.3) - 2026-12-18

### Added

- The agent loop (llm-discovery-agent-core and llm-discovery-agent) ([#28](https://github.com/hassounah/llm-discovery/pull/28))

## [0.1.2](https://github.com/hassounah/llm-discovery/compare/v0.1.1...v0.1.2) - 2026-12-12

### Added

- Llm-discovery-client crate, TUI chat pane, and release tooling for a third crate ([#22](https://github.com/hassounah/llm-discovery/pull/22))

## [0.1.1] - 2026-12-09

### Fixed

- Moved off the yanked serde 1.0.229, so `cargo install --locked llm-discovery-tui` no longer warns.

### Documentation

- Removed the "early development" status line from the READMEs.
- Added `SECURITY.md` with private vulnerability reporting.
- Releases are now prepared by release-plz and published to crates.io through trusted publishing.

## [0.1.0] - 2026-12-08

The first release. `llm-discovery` and `llm-discovery-tui` share this version. Pre-releases
(`v0.1.0-alpha.1`, `v0.1.0-beta`, `v0.1.0-beta.2`, `v0.1.0-beta.3`) were git tags only and were never published.

### Added

`llm-discovery` (library, MSRV 1.85):

- `scan`, `scan_with`, `scan_stream`, `scan_stream_with` and `probe`, with a `blocking` feature that
  mirrors them for synchronous callers.
- Targets: a single IP, a CIDR block, a range, a hostname or IPv6, or the machine's local subnets
  (feature `local-subnets`). A target is required; the library never scans by default. Public
  addresses are refused unless `allow_public_targets` is set.
- Composable scan capabilities run in a fixed order: `Hints`, `HostAlive` (unprivileged ICMP with a
  TCP fallback, feature `ping`), `PortSweep`, `Identify` and `Enrich`. Presets `QUICK`, `STANDARD`
  (the default) and `ALL`.
- Eleven built-in providers (Ollama, vLLM, SGLang, llama.cpp, LM Studio, KoboldCpp, TabbyAPI,
  LocalAI, Xinference, Text Generation Inference, LiteLLM) and a generic OpenAI-compatible
  fallback, described by a declarative table. `Providers::without` and
  `ProviderDef::openai_compatible` customise it; the provider DSL is behind
  `unstable-provider-dsl` and is outside the semver promise.
- Enriched model cards: context length, capabilities, quantisation, loaded state and whether the
  server requires authentication.
- Credentials in five tiers (endpoint, host, network, provider and global). Keys are sent only after
  a server answers 401 or 403, only to that origin, and never across a redirect. Over `http://` they
  cross the network in cleartext, to whichever device answered. Global and provider keys go only to
  hosts inside your targets, and not over unverified TLS unless you opt in. Keys you attach to an
  endpoint, host or network go wherever that matcher matches, including hints outside your targets.
  No key is ever sent to a cached hint the port sweep did not find itself (one it finds is treated
  as in a scan with no cache), a cloud-metadata address, or a public address
  you did not allow.
- TLS through rustls with the `ring` provider: HTTP first with an HTTPS fallback, verification on by
  default, `ca_pem` for private CAs and an explicit opt-in to accept invalid certificates.
- Safe defaults: a bounded request pool, response size, time and memory budgets, redirects not
  followed, DNS answers pinned per request, and sanitised server text.
- `ScanStream` for event-by-event results, `ModelAccumulator` and `StageStats` for diagnostics.
- Examples (`scan_local_networks`, `scan_cidr_stream`, `probe`, `custom_provider`, `harness_openai`,
  `blocking`, `bench_sweep`) and a troubleshooting guide.

`llm-discovery-tui` (binary, MSRV 1.88):

- A terminal UI that scans, groups models by provider and shows each card; `c` copies the selected
  card as JSON.
- Headless mode (`--json events|models`, or whenever stdout is not a terminal) that writes
  NDJSON events or a models array, with documented exit codes (0 completed; 1 runtime error,
  deadline, cancellation or unwritable output; 2 usage).
- A hint cache, `--clear-cache`, `--no-cache`, `--list-providers` and `--add-port`.
- A token-safety rule: when `LLM_DISCOVERY_TOKEN*` variables are set, the TUI does not auto-start
  and headless mode needs `--yes`.
- In the TUI, setting `LLM_DISCOVERY_TOKEN_<ID>` also offers that key to a server on that provider's
  ports that answers 401 on every path and so is only a port guess (SGLang with `--api-key`). It is
  sent only to in-scope servers that ask for authentication. The library's default is unchanged:
  `Credentials::allow_provider_key_on_port_guess` is still opt-in.

### Packaging

- The published tarballs of both crates exclude `tests/` and the test fixtures and snapshots, so the
  full test suite cannot run from an unpacked `.crate`. Packagers should build from the git tag.
  `cargo build` and `cargo test --no-run` still work from the tarball: the TUI's test data lives in
  `src/test_data/`.

### Behaviour that is part of the 0.1 contract

- The shape of the JSON output (the model card and the event types) and the built-in provider
  table. Changes to either are listed here.
