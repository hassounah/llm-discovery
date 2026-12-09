# Releasing

How `llm-discovery` (the library) and `llm-discovery-tui` (the demo binary) are published to
crates.io. Both crates share one version and are released together.

Pre-release tags (`v0.1.0-beta`, `-rc.N` and so on) are git tags only. They do not match the publish
workflow's tag pattern, so they never publish. Only a tag of the form `vX.Y.Z` does.

## How releases work

Pull requests are squash-merged with a Conventional Commit title. release-plz reads those commits
and keeps one release PR (`chore: release vX.Y.Z`) up to date. Merging that PR is the approval of
the release. Nothing publishes until a reviewer approves the `release` environment.

```
PR (conventional title) --squash--> main --> release-plz opens or updates the release PR
release PR merged --> release-plz creates the tag vX.Y.Z and the GitHub release (it never publishes)
tag push --> release.yml: digest -> verify + test -> publish [environment `release`, reviewer approval]
```

Both crates take their version from `[workspace.package]` in the root `Cargo.toml`, and release-plz
bumps them together. There is one tag per release, `vX.Y.Z`. The version and `CHANGELOG.md` change
only in the release PR (or in a pull request that makes a breaking change): never edit
`CHANGELOG.md` outside the release PR. `[Unreleased]` stays empty on `main`.

## Cutting a release

1. Open the release PR after the last change has merged. CI, `pr-title` and `release-pr-guard` run
   on it. The guard checks that the branch is in this repository, that the PR was opened by the
   release-plz App, that every commit on it is the App's or the repository owner's, that only `Cargo.toml`,
   `crates/*/Cargo.toml`, `xtask/Cargo.toml`, `Cargo.lock` and `CHANGELOG.md` changed, that the
   manifests changed only in version strings, and that `Cargo.lock` changed only in the two crates'
   versions.
2. Read it anyway. In **Files changed**, each `Cargo.toml` diff must be version numbers only. Check
   the version and the changelog entry against `git log` since the previous tag. JSON-shape and
   provider-table changes must be listed. The changelog lines are copied from PR titles, so remove
   links and `@` mentions. cargo-semver-checks does not flag parameter type changes (for example
   `u16` to `u32`), so review every public signature change by hand: run `cargo xtask api-scan` and
   read a `git diff` of the public items since the previous tag.
3. Edit the changelog entry or the version on the release PR branch if needed, as the repository
   owner (web editor or `gh pr checkout`). The guard allows only the App's commits and the owner's.
   Then squash-merge, with nothing else merged to `main` in between: release-plz regenerates the PR
   whenever `main` moves, so edit last.
4. release-plz tags `vX.Y.Z` and creates the GitHub release. The tag starts `release.yml`.
5. Open the **Release** run for that tag and check that its commit is the squash-merge commit of the
   release PR (the `digest` summary shows the commit and subject), that `digest`, `verify` and
   `test` are green, and that both crates are at `X.Y.Z`. Then approve the `release` deployment
   (**Review deployments**). To refuse, reject it.
6. Verify: https://crates.io/crates/llm-discovery/X.Y.Z, https://crates.io/crates/llm-discovery-tui/X.Y.Z
   and the docs.rs build (default features plus `blocking`), then in a clean directory run
   `cargo install --locked llm-discovery-tui --version X.Y.Z` and `llm-discovery-tui --version`.
7. If something was merged to `main` while the publish was pending, the release-plz run for it
   skipped (it will not rewrite a tagged version's entry). Run **Release-plz** by hand
   (Actions, Run workflow, branch `main`) to open the next release PR. Otherwise the next push does.

### What release.yml does

`digest` packages both crates (no compilation) and prints a content digest of each in the job
summary. `verify` checks that the tag is on `main`, that both crate versions equal the tag,
advisories, `check-deps`, `check-actions`, semver-checks and a packaging build. `test` runs the
workspace tests on the tagged commit. `verify` and `test` run third-party code, so they have no
outputs: a build script cannot forge the digests. `publish` needs all three, then waits for the
`release` reviewer. It re-packages both crates, compares digests with `digest`, exchanges the job's
OIDC token for a short-lived crates.io token (trusted publishing), and publishes `llm-discovery`
then `llm-discovery-tui` with `--no-verify`, because a verify build would run dependency build
scripts with the token in the environment. A crate already on crates.io counts as done. The rule for
editing `release.yml`: no job whose outputs `publish` consumes may run cargo build, test, install
or xtask. Only `publish` may request an OIDC token.

## Breaking changes

A change that breaks the public API of `llm-discovery` fails the `semver` job in CI. release-plz's
own semver check is off, so the bump is yours. In the same pull request, use a `feat!:` or `fix!:`
title and bump to the next minor (while 0.x). Change all three together, because Cargo rejects a
path dependency whose version requirement no longer matches:

1. `[workspace.package] version` in the root `Cargo.toml`.
2. The `version = "..."` requirement on `llm-discovery` in `crates/llm-discovery-tui/Cargo.toml` and
   `xtask/Cargo.toml`.
3. `Cargo.lock`, with `cargo update --workspace`.

Or change only item 1 and run `release-plz update`, which rewrites items 2 and 3 and adds the
changelog entry. Do not use `release-plz set-version`: with the inherited version it writes a
literal version into one crate's manifest and leaves the workspace version and the other crate
behind.

## Semver checks

cargo-semver-checks compares `llm-discovery` against the previous version on crates.io, with the
default features plus `blocking`, in the CI `semver` job (a required check) and in `release.yml`. No
per-release edit is needed. It never covers `unstable-provider-dsl` or the test hooks.

## Repository setup (reference)

These live in GitHub and crates.io settings, not in the repository. The one-time steps are in the
owner notes for the PR that introduced them.

- GitHub App for release-plz: installed on this repository only, Contents and Pull requests write,
  no webhook. Its Client ID is the variable `RELEASE_PLZ_CLIENT_ID`. Its numeric id is hard-coded in
  `release-pr-guard.yml`, so update it there if the App is ever recreated.
- Environment `release-plz`: deployments limited to `main`, no reviewers, holds the secret
  `RELEASE_PLZ_PRIVATE_KEY`. Both release-plz jobs run in it.
- Environment `release`: required reviewer, deployments limited to tags `v[0-9]*.[0-9]*.[0-9]*`.
- crates.io trusted publisher on both crates: owner `hassounah`, repository `llm-discovery`,
  workflow `release.yml`, environment `release`, with "require trusted publishing" on.
- `main` ruleset: pull request required, squash merge only, required checks including `semver`,
  `pr-title` and `release-pr-guard`. The repository's default squash message is the PR title.
- Tag rulesets on `v*`: one lets the App and admins create tags; a second lets only admins update,
  delete or force-push them.
- Private vulnerability reporting is on (`SECURITY.md` points to it).

To rotate the App key: generate a new key in the App settings, update the `RELEASE_PLZ_PRIVATE_KEY`
environment secret, run Release-plz by hand to confirm it works, then delete the old key.

## When something fails

Re-run **failed jobs** in the same `release.yml` run, never **Re-run all jobs** after a partial
publish, and never re-tag a published version.

| Symptom | Likely cause | What to do |
|---|---|---|
| Publish rejected, or `verify` or `digest` fails after the tag exists (for example a new advisory). | The tag and GitHub release are created before any `release.yml` gate, so a late failure leaves a tag for an unpublished version, and `release-pr` skips for good. | Keep the tag. Fix the cause on `main`. Hand-bump to the next patch in a normal `fix:` pull request, with the three edits under "Breaking changes". Then `gh release delete vX.Y.Z` (without `--cleanup-tag`) or mark the release as a pre-release. |
| `verify` or `digest` fails and the publish waits for approval. | A real problem in the tagged commit or a dependency. | Do not approve. Reject the deployment, read the log, then follow the row above. |
| The release PR was merged but there is no tag or GitHub release. | The Release-plz run for the merge commit was cancelled by a later push (the workflow keeps one pending run). | Re-run the cancelled run (Actions, Release-plz). Otherwise an admin tags the merge commit: `git tag -a vX.Y.Z -m vX.Y.Z <commit>`, `git push origin vX.Y.Z`, then `gh release create vX.Y.Z --verify-tag --title vX.Y.Z --notes-file <entry>`. |
| The `release` job is red. | Usually the App token: the `RELEASE_PLZ_CLIENT_ID` variable, the `RELEASE_PLZ_PRIVATE_KEY` secret, the App installation, or the environment not allowing `main`. | Fix the setting and re-run failed jobs. Then check that the tag exists. |
| The tag exists but there is no GitHub release. | The release API call failed after the tag was created. A re-run will not create it. | `gh release create vX.Y.Z --verify-tag --title vX.Y.Z --notes-file <entry>`. |
| The tag exists but `release.yml` did not start. | The tag was not pushed with the App token, or the workflow is disabled. | Check that neither crate shows `X.Y.Z` on crates.io. Only then an admin removes and pushes the same tag at the same commit: `git push origin :refs/tags/vX.Y.Z`, then `git push origin vX.Y.Z`. |
| `release-pr` skipped with a notice, or its pending check is red. | The notice means a tagged version is not yet on crates.io (pending, rejected, or only one crate out). Any other answer from crates.io fails the step rather than skip. | Pending: approve or wait. Rejected: first row. One crate missing: re-run failed jobs of the `release.yml` run. HTTP error: re-run failed jobs. |
| `llm-discovery` is on crates.io and `llm-discovery-tui` is not. | The second publish failed after the first succeeded. | Fix the cause, re-run failed jobs of the same run. |
| `release-pr-guard` is red on the release PR. | The log says which check failed: a file outside the allowed list; `Cargo.lock` changes more than the two versions; `<manifest> changes more than version strings:` (with a diff) or `<manifest> is new in the release PR`; the author is not the App (the log shows the author type and app id); `commits not made by ...` (SHA and login of each commit by anyone but the App or the owner) or `the release PR has no commits`; or the branch is from a fork. | Do not merge. Read the log. Close the PR and delete its `release-plz-...` branch (the next push to `main` creates a fresh one). If the log shows commits or changes you did not make, treat the App key as possibly exposed and rotate it. |
| The commit-author step fails on a genuine release PR (the App's commits come back with no login, or a login that differs from the PR author). | The guard's assumption about how GitHub attributes the App's commits is wrong. This could not be tested before the first real release PR. | Do not bypass the guard. Tell the maintainer, who adjusts the guard in a `fix(ci)` pull request. |

## Problems after a release

Triggers for acting: a misidentification regression, a security issue (a credential leak, a
terminal or prompt-injection vector, unbounded memory or time), or a build break on a tier-1 OS.

- Prefer a revert in a patch release. Revert the change on `main` and let release-plz propose the
  next patch in the release PR. Built-in provider table fixes ship as patch releases.
- `cargo yank` is reserved for security issues and build breaks. A yanked version stays resolvable
  for existing lockfiles. Yank `llm-discovery-tui` as well when the library is yanked, and say why
  in the changelog and in a GitHub release note.
- Workaround to give users at once for a bad built-in provider definition: remove it and add a
  replacement, for example `Providers::builtin().without(ProviderId::OLLAMA)?` and then `.with(...)`
  a definition from `ProviderDef::openai_compatible(...)`, or a custom definition through the
  provider DSL (feature `unstable-provider-dsl`).
- Data: the library stores nothing. The TUI cache can be deleted at any time (`--clear-cache`), and a
  corrupt cache file is ignored.

## Fuzzing

Fuzz targets (the `Expect` evaluator, `FieldMap` extraction, target parsing and hint and cache
parsing) are deferred and are listed in Appendix B of the technical requirements document. They are
not part of the release gate. Add them before 1.0.
