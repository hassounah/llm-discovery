# Releasing

This is the procedure for publishing `llm-discovery` (the library) and `llm-discovery-tui` (the
demo binary) to crates.io. Both crates share one version and are released together. Two workflows
do the work: `.github/workflows/release-plz.yml` prepares the release and creates the tag, and
`.github/workflows/release.yml` publishes.

Pre-release tags (`v0.1.0-alpha.1`, `v0.1.0-beta`, `-rc.N` and so on) are git tags only. They do
not match the publish workflow's tag pattern, so they never publish. Only a tag of the form
`vX.Y.Z` does.

## Overview

```
PR (conventional title, `pr-title` check) --squash--> main
   └─ release-plz.yml (push to main)
        ├─ job release     : acts only if HEAD is a merged release PR
        │                    → creates the tag vX.Y.Z and the GitHub release, never publishes
        └─ job release-pr  : skipped if `release` created a release, or vX.Y.Z is tagged but not
                             yet on crates.io
                             → opens or updates the release PR "chore: release vX.Y.Z"
maintainer reviews and edits the CHANGELOG entry and version in the release PR → merge (= approval)
tag push vX.Y.Z (by the release-plz GitHub App) → release.yml:
   digest → verify + test → publish [environment `release`, reviewer approval] → trusted publishing
```

Both crates take their version from `[workspace.package]` in the root `Cargo.toml`
(`version.workspace = true`), and release-plz bumps them together (`version_group`). There is one
tag per release, `vX.Y.Z`, created for `llm-discovery` only. The release PR is the only place the
version and `CHANGELOG.md` change: never edit `CHANGELOG.md` by hand for a release (`[Unreleased]`
stays empty on `main`; release-plz writes the new entry from the commit history).

## One-time setup

These are repository-owner actions. Nothing in the repository can do them. Check each one off
before relying on the automation.

- [ ] **GitHub App** (for example `llm-discovery-release-plz`), installed on this repository only,
      with Contents (read and write) and Pull requests (read and write). Webhook off. No
      Administration, Workflows or Issues permission.
- [ ] **Repository variable** `RELEASE_PLZ_CLIENT_ID` (the App's Client ID) and **repository
      secret** `RELEASE_PLZ_PRIVATE_KEY` (the App's private key), both at repository level and not on
      the `release` environment.
- [ ] **Tag ruleset** for `v*`: no deletion, no force-push or move. The App is on the bypass list
      ("Always allow") so it can create tags, and admins keep their bypass. The `main` ruleset
      needs no App bypass: the App only pushes `release-plz-*` branches and opens pull requests.
- [ ] **Environment `release`**: it requires a reviewer and restricts deployments to tags matching
      `v[0-9]*.[0-9]*.[0-9]*`.
- [ ] **Pull requests**: squash merging is allowed, and the default squash commit message is the
      pull request title, so the title the `pr-title` check validates is the commit subject.
- [ ] **Private vulnerability reporting** is on (`SECURITY.md` points reporters to it).
- [ ] **crates.io trusted publishers**, on each crate (`llm-discovery`, `llm-discovery-tui`):
      repository owner `hassounah`, repository `llm-discovery`, workflow `release.yml`,
      environment `release`.
- [ ] **Required check**: after the `pr-title` check has run once, add `pr-title` to the required
      status checks of the `main` ruleset.

## Procedure

1. **Merge work with Conventional Commit PR titles.** The PR title becomes the squash commit
   subject, and release-plz reads it to pick the bump and the changelog group. The `pr-title`
   check enforces the form (see `CONTRIBUTING.md`). `feat` is listed under Added, `fix` under
   Fixed, `security` under Security, `docs` under Documentation, and `perf`, `refactor` and
   `revert` under Changed. `test`, `ci`, `build`, `style` and `chore` commits are left out of the
   changelog. A `feat!` title or a `BREAKING CHANGE` footer is a breaking change, which bumps the
   minor version while the crate is 0.x.
2. **Review the release PR.** After a push to `main`, release-plz opens or updates the PR titled
   `chore: release vX.Y.Z`. CI and `pr-title` run on it.
   - Check the version and the `CHANGELOG.md` entry against `git log` since the previous tag.
     Changes to the JSON output shape and to the provider table must be listed, even if their
     commits were not titled so that release-plz lists them.
   - cargo-semver-checks 0.52 does not flag parameter type changes (for example `u16` to `u32`), so
     **review every public signature change by hand** before each release, whatever semver-checks
     says: run `cargo xtask api-scan` and read a `git diff` of the public items since the previous
     tag.
   - Optionally dry-run the release locally, from a clean tree, on the toolchain pinned in
     `rust-toolchain.toml`:
     ```sh
     cargo package -p llm-discovery -p llm-discovery-tui --locked
     cargo xtask check-package
     cargo deny --locked check advisories bans sources licenses
     cargo semver-checks --package llm-discovery --default-features --features blocking
     ```
     The TUI cannot be packaged on its own before the library is on crates.io, because its
     dependency does not resolve yet. Packaging both crates in one command builds the TUI against
     the library tarball. If a future toolchain cannot do this, use
     `cargo package -p llm-discovery-tui --no-verify --list` and inspect the file list instead.
3. **Make any edits just before merging.** Edit the release PR branch (the changelog wording, or the
   version with `release-plz set-version`). release-plz replaces or closes the PR when `main`
   moves, so edit last.
4. **Merge the release PR. This is the approval of the release.** (UI step.)
5. **release-plz tags.** The `release` job of `release-plz.yml` creates the tag `vX.Y.Z` and the
   GitHub release, and the tag push starts `release.yml`. It does not publish.
6. **Approve.** Three jobs run without secrets. `digest` only packages both crates (no compilation)
   and prints a content digest of each (a hash of the path and content of every file inside it, not of
   the tarball) in the job summary; it is the only job with an output. `verify` checks the tag is on
   `main`, that both crate versions equal the tag, advisories, `check-deps`, `check-actions`,
   semver-checks and packaging with a build. `test` runs `cargo test --workspace --all-features
   --locked` on the tagged commit. `verify` and `test` compile and run third-party code, so they
   have no outputs: a build script cannot forge the digests. `verify` also compares the tarballs it
   built with the `digest` job's digests and fails on a difference; because that job runs
   third-party code, the comparison is evidence for you, not a security boundary. The rule for edits
   to `release.yml`: no job whose outputs `publish` consumes may run cargo build, test, install or
   xtask. The `publish` job needs all three, then waits for the reviewer of the `release`
   environment. Approve it only after reading their output. (UI step.) Only one release workflow
   runs at a time (`concurrency: release`).
7. **Publish.** The `publish` job first re-packages both crates and compares their content digests
   with the `digest` job's (`.github/scripts/package-digest.sh`; CI proves it does not change with
   file times); any difference stops the release, and the job log lists every file's hash to show
   which differs. It then exchanges the job's OIDC token for a short-lived crates.io token
   (trusted publishing, `rust-lang/crates-io-auth-action`), and publishes `llm-discovery`, then
   `llm-discovery-tui`. Only the `publish` job may request an OIDC token. A crate that is already
   on crates.io counts as done (only the "already exists" error is accepted, nothing else), so if
   the first publish succeeded and the second failed, fix the cause and **re-run the failed jobs**
   of the same workflow run. Never re-tag. Both publish commands use `--no-verify` on purpose: the
   verify build would run dependency build scripts with the registry token in the environment. The
   token-less `verify` job has already built both packages from the same commit and found their
   contents equal to the `digest` job's, and `publish` found its own equal too. That shows the file
   contents are the same across three packagings of one commit. It does not cover the last
   `cargo package` that `cargo publish` runs, nor the compiled result, and it is not a signature.
8. **Open the next release PR.** While a tagged version is not yet on crates.io, `release-pr` skips
   so it cannot rewrite the tagged version's changelog entry. After the publish succeeds, run the
   Release-plz workflow by hand (Actions → Release-plz → Run workflow, which is `workflow_dispatch`),
   or wait for the next push to `main`. (UI step.)
9. **Verify.** Check both crates pages and the docs.rs build (default features plus `blocking`),
   then run this in a clean directory and run the binary with `--version`:
   ```sh
   cargo install --locked llm-discovery-tui --version X.Y.Z
   ```

## Breaking changes

A change that breaks the public API of `llm-discovery` fails the `semver` job in CI, because on a
pull request the manifest still has the released version. Bump `[workspace.package] version` in
`Cargo.toml` to the next minor (while 0.x) in that same pull request, and use a `feat!:` or
`fix!:` title. release-plz keeps a version that is already bumped and unpublished. You can also
choose the version in the release PR with `release-plz set-version`.

## The semver baseline

semver-checks compares against the previous version of `llm-discovery` on crates.io, with the
default features plus `blocking`, in CI, in `release.yml` and in release-plz. No per-release edit is
needed. It never covers `unstable-provider-dsl` or the test hooks, which are outside the semver
promise.

## Trusted publishing

`release.yml` publishes with crates.io trusted publishing. There is no stored registry token.

- Configuration, on both crates: owner `hassounah`, repository `llm-discovery`, workflow
  `release.yml`, environment `release`.
- Only the `publish` job has `permissions: id-token: write`. The `crates-io-auth-action` step is
  pinned by commit SHA, and `cargo xtask check-actions` checks the pin against its tag. Re-check
  the tag and SHA with `git ls-remote https://github.com/rust-lang/crates-io-auth-action` when you
  change it.

### Post-migration checklist (after 0.1.1 is published through OIDC)

- [ ] On crates.io, enable "require trusted publishing" on **both** crates.
- [ ] Revoke the publish-new API token on crates.io.
- [ ] Delete the `CARGO_REGISTRY_TOKEN` secret from the `release` environment.
- [ ] Add `pr-title` to the required status checks of the `main` ruleset, if you have not yet.

## Re-runs and failures

- Re-run failed jobs in the same `release.yml` run. Never re-tag.
- If publishing is rejected, the GitHub release already exists: mark it as a pre-release or delete
  it, keep the tag, and fix forward with the next patch.
- **Fallback when the GitHub App is unavailable:** an admin tags the merge commit of the release PR
  by hand and pushes the tag, which starts `release.yml` as before:
  ```sh
  git tag -a vX.Y.Z -m "vX.Y.Z" <commit>
  git push origin vX.Y.Z
  ```
  The tag commit must be an ancestor of `origin/main`; the workflow checks this twice.

## Problems after a release

Triggers for acting: a misidentification regression, a security issue (a credential leak, a
terminal or prompt-injection vector, unbounded memory or time), or a build break on a tier-1 OS.

- **Prefer a revert in a patch release.** Revert the change on `main` and let release-plz propose
  the next patch in the release PR. Built-in provider table fixes ship as patch releases.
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
