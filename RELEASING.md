# Releasing

This is the procedure for publishing `llm-discovery` (the library) and `llm-discovery-tui` (the
demo binary) to crates.io. Both crates share one version and are released together. The workflow
is `.github/workflows/release.yml`.

Pre-release tags (`v0.1.0-alpha.1`, `v0.1.0-beta`, `v0.1.0-beta.2`, `v0.1.0-beta.3`, `-rc.N`) are git tags only. They do not match the
workflow's tag pattern, so they never publish. Only a tag of the form `vX.Y.Z` does.

## One-time setup (the first release, `v0.1.0`)

These are repository-owner actions. Nothing in the repository can do them.

1. **crates.io token.** Create a token on crates.io with the **publish-new** scope only, limited to
   the crate names `llm-discovery` and `llm-discovery-tui`. Add it as the secret
   `CARGO_REGISTRY_TOKEN` on the GitHub **environment `release`**, not as a repository secret.
2. **Environment `release`.** It requires a reviewer and restricts deployments to tags matching
   `v[0-9]*.[0-9]*.[0-9]*`.
3. **Tag ruleset.** `v*` tags are protected: no deletion, no force-push or move, and only an admin
   can create them.
4. After `v0.1.0` is published, set up trusted publishing and revoke the token (below).

## Procedure

1. **Start from a green `main`.** The feature branch has been merged by PR, and CI is green on the
   merge commit. The tag commit must be an ancestor of `origin/main`; the workflow checks this
   twice and fails otherwise.
2. **Prepare the release commit.**
   - Check that `version` is the same in `crates/llm-discovery/Cargo.toml` and
     `crates/llm-discovery-tui/Cargo.toml`, and that the TUI's dependency on `llm-discovery` names
     the same version. The workflow fails when the tag does not match both.
   - In `CHANGELOG.md`, replace `unreleased` in the version heading with the release date, add a
     fresh empty `## [Unreleased]` section above it, and read the entry against `git log` since the
     previous tag. Changes to the JSON output shape and to the provider table must be listed.
   - `cargo xtask docs` and commit any change to the generated provider table.
3. **Dry run locally**, from a clean tree, on the toolchain pinned in `rust-toolchain.toml`:
   ```sh
   cargo publish --dry-run -p llm-discovery --locked
   cargo package -p llm-discovery -p llm-discovery-tui --locked
   cargo xtask check-package
   cargo deny --locked check advisories bans sources licenses
   cargo semver-checks --package llm-discovery --baseline-rev v0.1.0-beta.3 --default-features --features blocking
   ```
   The TUI cannot be dry-run on its own before the library is on crates.io: its dependency does not
   resolve yet. Packaging both crates in one command (workspace packaging, available on the pinned
   toolchain) builds the TUI against the library tarball. If a future toolchain cannot do this, use
   `cargo package -p llm-discovery-tui --no-verify --list` and inspect the file list instead.
4. **Tag.** Create a signed or annotated tag on the merge commit on `main` and push it:
   ```sh
   git tag -a v0.1.0 -m "v0.1.0" <commit>
   git push origin v0.1.0
   ```
5. **Approve.** Three jobs run without secrets. `digest` only packages both crates (no compilation)
   and prints a content digest of each (a hash of the path and content of every file inside it, not of
   the tarball) in the job summary; it is the only job with an output. `verify` checks the tag is on
   `main`, the versions, advisories, `check-deps`, `check-actions`, semver-checks and packaging with a
   build. `test` runs `cargo test --workspace --all-features --locked` on the tagged commit. `verify`
   and `test` compile and run third-party code, so they have no outputs: a build script cannot forge
   the digests. `verify` also compares the tarballs it built with the `digest` job's digests and fails
   on a difference; because that job runs third-party code, the comparison is evidence for you, not a
   security boundary. The rule for edits to `release.yml`: no job whose outputs `publish` consumes may run
   cargo build, test, install or xtask. The `publish` job needs all three, then waits for the reviewer
   of the `release` environment. Approve it only after reading their output. Only one release
   workflow runs at a time (`concurrency: release`).
6. **Publish.** The job first re-packages both crates and compares their content digests with the
   `digest` job's (`.github/scripts/package-digest.sh`; CI proves it does not change with file times);
   any difference stops the release, and the job log lists every file's hash to show which differs.
   It then publishes `llm-discovery`, then
   `llm-discovery-tui`. A crate that is already on crates.io counts as done (only the "already exists"
   error is accepted, nothing else), so if the first publish succeeded and the second failed, fix the
   cause and **re-run the failed jobs** of the same workflow run. Never re-tag. Both publish commands use
   `--no-verify` on purpose: the verify build would run dependency build scripts with
   `CARGO_REGISTRY_TOKEN` in the environment. The token-less `verify` job has already built both
   packages from the same commit and found their contents equal to the `digest` job's, and `publish`
   found its own equal too. That shows the file contents are the same across three packagings of one
   commit. It does not cover the last `cargo package` that `cargo publish` runs, nor the compiled
   result, and it is not a signature. Do the same if you publish by hand: run the dry run first, then `cargo publish --no-verify`.
7. **Verify.** Check both crates pages and the docs.rs build (default features plus `blocking`), then
   `cargo install --locked llm-discovery-tui` in a clean directory and run it with `--version`.
8. **Announce.** Create a GitHub release from the tag with the changelog entry.

cargo-semver-checks 0.52 does not flag parameter type changes (for example `u16` to `u32`), so
**review every public signature change by hand** (`cargo xtask api-scan` and a `git diff` of the
public items since the previous tag) before each release, whatever semver-checks says.

semver-checks compares against the `v0.1.0-beta.3` tag with the default features plus `blocking`. It
never covers `unstable-provider-dsl` or the test hooks, which are outside the semver promise. After
`v0.1.0` is out, change the baseline to the previous release tag in both `ci.yml` and `release.yml`.

## Trusted publishing (after `v0.1.0`)

1. On crates.io, for each crate, add a trusted publisher: repository `hassounah/llm-discovery`,
   workflow `release.yml`, environment `release`.
2. In `release.yml`, give **only the `publish` job** `permissions: id-token: write` (keep
   `contents: read`), and add this step before the publish steps, pinned by commit SHA:
   ```yaml
   - uses: rust-lang/crates-io-auth-action@3268eb413133e2960fa4ae0e963ca76380c54cd9 # v1.0.6
     id: auth
   ```
   Then set `CARGO_REGISTRY_TOKEN: ${{ steps.auth.outputs.token }}` on the two publish steps.
   `cargo xtask check-actions` checks the pin against the tag. Re-check the tag and SHA with
   `git ls-remote https://github.com/rust-lang/crates-io-auth-action` when you make this change.
3. Release once with it, then **revoke the publish-new token** on crates.io and delete the
   `CARGO_REGISTRY_TOKEN` secret from the `release` environment.

## Problems after a release

Triggers for acting: a misidentification regression, a security issue (a credential leak, a
terminal or prompt-injection vector, unbounded memory or time), or a build break on a tier-1 OS.

- **Prefer a revert in a patch release.** Revert the change on `main`, bump both versions to the
  next patch, and release as above. Built-in provider table fixes ship as patch releases.
- **`cargo yank` is reserved for security issues and build breaks.** A yanked version stays
  resolvable for existing lockfiles. Yank `llm-discovery-tui` as well when the library is yanked,
  and say why in the changelog and in a GitHub release note.
- **Workaround to give users at once for a bad built-in provider definition:** remove it and add
  a replacement, for example `Providers::builtin().without(ProviderId::OLLAMA)?` and then `.with(...)`
  a definition from `ProviderDef::openai_compatible(...)`, or a custom definition through the
  provider DSL (feature `unstable-provider-dsl`).
- **Data:** the library stores nothing. The TUI cache can be deleted at any time
  (`--clear-cache`), and a corrupt cache file is ignored.

## Fuzzing

Fuzz targets (the `Expect` evaluator, `FieldMap` extraction, target parsing and hint and cache
parsing) are deferred and are listed in Appendix B of the technical requirements document. They are
not part of the release gate. Add them before 1.0.
