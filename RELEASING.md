# Releasing

How `llm-discovery` (the library), `llm-discovery-client` (the client library), `llm-discovery-tui`
(the demo binary) and the two agent crates, `llm-discovery-agent-core` and `llm-discovery-agent` (the
facade), are published to crates.io.

| Crates | Version | Tag |
|---|---|---|
| `llm-discovery`, `llm-discovery-tui` | one shared version | `vX.Y.Z` |
| `llm-discovery-client` | its own | `llm-discovery-client-vX.Y.Z` |
| `llm-discovery-agent-core`, `llm-discovery-agent` | one shared version (the `agent` group) | `llm-discovery-agent-vX.Y.Z` |

The agent group has one tag and one GitHub release, both on the facade. There is no `-core` tag.

Pre-release tags (`vX.Y.Z-beta`, `-rc.N` and so on) are git tags only. They do not match the publish
workflow's tag patterns, so they never publish. Only a tag of one of the three forms above does.

## How releases work

Pull requests are squash-merged with a Conventional Commit title. release-plz reads those commits
and keeps one release PR (`chore: release vX.Y.Z`) up to date. Merging that PR is the approval of
the release.

```
PR (conventional title) --squash--> main --> release-plz opens or updates the release PR
release PR merged --> release-plz creates the tags and the GitHub releases (it never publishes)
tag push --> release.yml: digest -> verify + test -> publish [environment `release`, reviewer approval]
```

The library and the demo binary take their version from `[workspace.package]` in the root
`Cargo.toml`, and release-plz bumps them together. The client's and each agent crate's version is in
its own manifest. The versions and the changelogs (`CHANGELOG.md` and one `CHANGELOG.md` in each of
the client and the two agent crates) change only in the release PR (or in a pull request that makes a breaking change). `[Unreleased]` stays empty on
`main`.

## Cutting a release

1. Open the release PR after the last change has merged. CI, `pr-title` and `release-pr-guard` run
   on it. The guard checks that the branch is in this repository, that the PR was opened by the
   release-plz App, that every commit on it is the App's or the repository owner's, that only
   `Cargo.toml`, `crates/*/Cargo.toml`, `xtask/Cargo.toml`, `Cargo.lock` and the changelogs
   changed, that the manifests changed only in version strings (a dependency's `=` and a trailing
   `# floor:` comment must be unchanged), and that `Cargo.lock` changed only in the five crates'
   versions.
2. Read it anyway: each `Cargo.toml` diff must be version numbers only, and the version and the
   changelog entry must match `git log` since the previous tag. JSON-shape and provider-table
   changes must be listed. The changelog lines are copied from PR titles, so remove links and `@`
   mentions. cargo-semver-checks does not flag parameter type changes (for example `u16` to `u32`),
   so review every public signature change by hand: run `cargo xtask api-scan` and read a `git diff`
   of the public items since the previous tag.
3. To fix changelog wording or the version, push a commit to the release PR branch before merging;
   the guard accepts commits from the repository owner, and the manifest and lock checks still
   apply. Then squash-merge, with nothing else merged to `main` in between: release-plz regenerates
   the PR whenever `main` moves, so edit last.
4. release-plz tags each crate group that is being released (`vX.Y.Z`, `llm-discovery-client-vX.Y.Z`,
   `llm-discovery-agent-vX.Y.Z`) and
   creates the GitHub releases; each tag starts a `release.yml` run. After tagging, check the
   Actions run list: the concurrency group keeps one running and one pending run, so a third queued
   run can be dropped. Re-run any tag that has no run.
5. Open the **Release** run for that tag. The approver checks that the commit is on `main` and is the
   squash-merge commit of the release PR: run `git branch -r --contains <sha>` or compare it with
   the PR's merge commit, because the `digest` summary line is not proof. Check that `digest`,
   `verify` and `test` are green, and that the release set lists the crates and versions you expect.
   Then approve the `release` deployment (**Review deployments**). To refuse, reject it.
6. Verify each crate that was released: https://crates.io/crates/llm-discovery/X.Y.Z,
   https://crates.io/crates/llm-discovery-client/X.Y.Z,
   https://crates.io/crates/llm-discovery-tui/X.Y.Z,
   https://crates.io/crates/llm-discovery-agent-core/X.Y.Z and
   https://crates.io/crates/llm-discovery-agent/X.Y.Z, and the docs.rs builds (the features each
   crate's `[package.metadata.docs.rs]` names), then in a clean directory run
   `cargo install --locked llm-discovery-tui --version X.Y.Z` and `llm-discovery-tui --version`.
7. If something was merged to `main` while the publish was pending, the release-plz run for it
   skipped (it will not rewrite a tagged version's entry). Run **Release-plz** by hand
   (Actions, Run workflow, branch `main`) to open the next release PR. Otherwise the next push does.

### What release.yml does

A release run publishes the crates of the tagged commit that are not on crates.io yet, and verifies
the digest and owners of any that are. The order is the library, the client,
`llm-discovery-agent-core`, `llm-discovery-agent`, then the demo binary. A crate is always published
after the crates it depends on, so `llm-discovery-agent-core` is on crates.io before the facade that
pins it, and the facade before the demo binary that uses it.

`digest` works out that release set, packages its crates (no compilation) and prints a content
digest of each in the job summary. `verify` checks that the tag is on `main`, that the release set
matches `digest`'s, advisories, `check-deps`, `check-actions`, `dep-floors`, semver-checks and a
packaging build. `test` runs the workspace tests on the tagged commit. `verify` and `test` run
third-party code, so they have no outputs: a build script cannot forge the digests. `publish` needs
all three, then waits for the `release` reviewer. It re-packages the crates, compares digests with
`digest`, exchanges the job's OIDC token for a short-lived crates.io token (trusted publishing), and
publishes each crate with `--no-verify`, because a verify build would run dependency build scripts
with the token in the environment. A crate already on crates.io is checked and skipped, so a re-run
after a partial publish is safe: only the missing crates are published. The rule for editing
`release.yml`: no job whose outputs `publish` consumes may run cargo build, test, install or xtask.
Only `publish` may request an OIDC token.

## Breaking changes

A change that breaks the public API of `llm-discovery`, `llm-discovery-client` or an agent crate
fails the `semver` job in CI. release-plz's own semver check is off, so the bump is yours. In the same pull request, use
a `feat!:` or `fix!:` title and bump that crate to the next minor (while 0.x). A breaking release of
`llm-discovery` is also a breaking release of `llm-discovery-client`, because the client exposes the
library's types: bump both. The agent group moves together: a breaking change in either agent crate
bumps both to the same next minor, and the facade's requirement on `llm-discovery-agent-core` is an
exact pin (`=X.Y.Z`) that moves with them and keeps its `=`. Cargo rejects a path dependency whose version requirement no longer
matches, so change these together:

1. The version: `[workspace.package] version` in the root `Cargo.toml` for the library (and the demo
   binary), the `version` in `crates/llm-discovery-client/Cargo.toml` for the client.
2. Every `version = "..."` requirement on the bumped crate:

   | Bumped crate | Manifests with a requirement on it |
   |---|---|
   | `llm-discovery` | the client (both entries), `llm-discovery-agent-core`, `llm-discovery-agent`, `llm-discovery-tui`, `xtask` |
   | `llm-discovery-client` | `llm-discovery-agent-core` (both entries) |
   | `llm-discovery-agent` | `llm-discovery-tui` |

   `grep -rn '^llm-discovery[a-z-]* = {' --include=Cargo.toml crates xtask` lists them, including any
   added since.
3. `Cargo.lock`, with `cargo update --workspace`.
4. For the agent group only, the facade's exact `=` pin on `llm-discovery-agent-core`, which moves with the
   group.

Do not edit the changelogs in that pull request. When the bumped version is not on crates.io,
release-plz only writes its changelog entry, so it opens a release PR only if that entry is missing.
Merging the release PR is what creates the tags. A pull request that adds the entry leaves no release
PR and no tags.

Alternatively, change only item 1 and run `release-plz update`, which rewrites items 2 to 4. It also
adds changelog entries: revert those before you commit. Do not use `release-plz set-version`: with the inherited version it
writes a literal version into one crate's manifest and leaves the workspace version and the other
crate behind.

The agent crates' requirements on `llm-discovery` and `llm-discovery-client`, and the TUI's
requirement on `llm-discovery-agent`, carry a trailing `# floor: X.Y.Z (...)` marker naming the
version that first has the API or fix the dependent needs. The local versions of those crates are
not hand-bumped, so the numeric requirement cannot go above the local version until a release moves
it. A TUI marker above the published agent version therefore means the agent group's release has to
come in the same release PR as the TUI's, or before it. Two rules apply, both checked by `cargo xtask check-deps`,
which runs on every PR. Before a release (the dependency's local version is below the marker), the
requirement may not exceed the marker. Once the local version reaches the marker, the requirement
must be at or above it, so the release PR raises it to the marker (release-plz does this when it
bumps the crate; otherwise do it by hand). `dep-floors` is the second line: it blocks the release PR
until the lower bound builds. A requirement above the marker is accepted after the release, so
markers stay in place.

Requirements between the crates are `major.minor` (for example `"0.2"`) unless a newer patch is
needed. The `dep-floors` job builds every lower bound, so a requirement that is too low fails there
(it blocks on a release PR). If `dep-floors` fails on a release PR, raise the requirement it names in
the same PR.

`dep-floors` builds each crate against the published lower bound of its dependency, with the other
workspace crates taken from this tree. It can also report that a published crate needs a sibling
version this tree no longer accepts: for example, `llm-discovery-client` 0.1.0 needs
`llm-discovery` `^0.1.2` and the library moves to 0.2. The fix goes in the same release PR: bump the
client and raise every dependent's requirement on it (here the TUI's) to the new version. Releasing
the client separately cannot pass, and `verify` takes only tags on `main`, so there is no side
branch either. release-plz documents that it bumps a local dependency's version "if needed"; make
sure the release PR raises each dependent's requirement.

## Semver checks

cargo-semver-checks compares `llm-discovery` (default features plus `blocking`) and
`llm-discovery-client` and both agent crates (default features plus `blocking` and `schemars`)
against their previous versions on crates.io, in the CI `semver` job (a required check) and in
`release.yml`. The check covers every library crate. A crate that has no version on crates.io yet is
skipped. It never covers `unstable-provider-dsl` or the test
hooks.

## Repository setup (reference)

These live in GitHub and crates.io settings, not in the repository.

- GitHub App for release-plz: installed on this repository only, Contents and Pull requests write,
  no webhook. Its Client ID is the variable `RELEASE_PLZ_CLIENT_ID`. Its bot account's login and user id are
  hard-coded in `release-pr-guard.yml`, so update them there if the App is ever recreated.
- Environment `release-plz`: deployments limited to `main`, no reviewers, holds the secret
  `RELEASE_PLZ_PRIVATE_KEY`. Both release-plz jobs run in it.
- Environment `release`: required reviewer, deployments limited to the tag patterns `v[0-9]*.[0-9]*.[0-9]*`, `llm-discovery-client-v[0-9]*.[0-9]*.[0-9]*` and `llm-discovery-agent-v[0-9]*.[0-9]*.[0-9]*`.
- crates.io trusted publisher on all five crates: owner `hassounah`, repository `llm-discovery`,
  workflow `release.yml`, environment `release`, with "require trusted publishing" on.
- `main` ruleset: pull request required, squash merge only, required checks including `semver`,
  `pr-title` and `release-pr-guard`. The repository's default squash message is the PR title.
- Tag rulesets on `v*`, `llm-discovery-client-v*` and `llm-discovery-agent-v*`: one lets the App and admins create tags; a second lets only admins update,
  delete or force-push them.
- Private vulnerability reporting is on (`SECURITY.md` points to it).

To rotate the App key: generate a new key in the App settings, update the `RELEASE_PLZ_PRIVATE_KEY`
environment secret, run Release-plz by hand to confirm it works, then delete the old key.

## When something fails

Re-run **failed jobs** in the same `release.yml` run, never **Re-run all jobs** after a partial
publish, and never re-tag a published version.

| Symptom | Likely cause | What to do |
|---|---|---|
| Publish rejected, or `verify` or `digest` fails after the tag exists (for example a new advisory). | The tag and GitHub release are created before any `release.yml` gate, so a late failure leaves a tag for an unpublished version, and `release-pr` skips for good. | Keep the tag. Fix the cause on `main`. Hand-bump to the next patch in a normal `fix:` pull request, with the four edits under "Breaking changes" and no changelog edits. After it merges, release-plz opens the release PR, and merging that creates the new tags. Then `gh release delete <tag>` (without `--cleanup-tag`; the tag is `vX.Y.Z`, `llm-discovery-client-vX.Y.Z` or `llm-discovery-agent-vX.Y.Z`) or mark the release as a pre-release. |
| `verify` or `digest` fails and the publish waits for approval. | A real problem in the tagged commit or a dependency. | Do not approve. Reject the deployment, read the log, then follow the row above. |
| The release PR was merged but there is no tag or GitHub release. | The Release-plz run for the merge commit was cancelled by a later push (the workflow keeps one pending run). | Re-run the cancelled run (Actions, Release-plz). Otherwise an admin tags the merge commit: `git tag -a vX.Y.Z -m vX.Y.Z <commit>`, `git push origin vX.Y.Z`, then `gh release create vX.Y.Z --verify-tag --title vX.Y.Z --notes-file <entry>`. |
| The `release` job is red. | Usually the App token: the `RELEASE_PLZ_CLIENT_ID` variable, the `RELEASE_PLZ_PRIVATE_KEY` secret, the App installation, or the environment not allowing `main`. | Fix the setting and re-run failed jobs. Then check that the tag exists. |
| The tag exists but there is no GitHub release. | The release API call failed after the tag was created. A re-run will not create it. | `gh release create <tag> --verify-tag --title <title> --notes-file <entry>`, where `<tag>` is `vX.Y.Z` (title `vX.Y.Z`) or `llm-discovery-client-vX.Y.Z` (title `llm-discovery-client vX.Y.Z`). |
| The tag exists but `release.yml` did not start. | The tag was not pushed with the App token, or the workflow is disabled. | Check that no crate the tag releases shows `X.Y.Z` on crates.io (`vX.Y.Z` releases `llm-discovery` and `llm-discovery-tui`; the client tag releases `llm-discovery-client`). Only then an admin removes and pushes the same tag at the same commit: `git push origin :refs/tags/<tag>`, then `git push origin <tag>`. |
| `release-pr` skipped with a notice, or its pending check is red. | The notice means a tagged version is not yet on crates.io (pending, rejected, or only one crate out). Any other answer from crates.io fails the step rather than skip. | Pending: approve or wait. Rejected: first row. One crate missing: re-run failed jobs of the `release.yml` run. HTTP error: re-run failed jobs. |
| One crate of the release set is on crates.io and a later one is not (for example `llm-discovery` but not `llm-discovery-tui`). | A later publish failed after an earlier one succeeded. | Fix the cause, re-run failed jobs of the same run: the published crates are verified and skipped, and only the missing ones are published. |
| `release-pr-guard` is red on the release PR. | The log says which check failed: a file outside the allowed list; `Cargo.lock` changes more than the three versions; `<manifest> changes more than version strings:` (with a diff) or `<manifest> is new in the release PR`; the author is not the App's bot account (the log shows the login and id); `commits not made by ...` (SHA and login of each commit by anyone but the App or the owner) or `the release PR has no commits`; or the branch is from a fork. | Do not merge. Read the log. Close the PR and delete its `release-plz-...` branch (the next push to `main` creates a fresh one). If the log shows commits or changes you did not make, treat the App key as possibly exposed and rotate it. |
| The commit-author step fails on a genuine release PR (the App's commits come back with no login, or a login that differs from the PR author). | The guard's assumption about how GitHub attributes the App's commits is wrong. This could not be tested before the first real release PR. | Do not bypass the guard. Tell the maintainer, who adjusts the guard in a `ci:` pull request (not `fix`, which would add a user-facing changelog line). |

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
