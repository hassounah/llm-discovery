# Releasing

This is the procedure for publishing `llm-discovery` (the library) and `llm-discovery-tui` (the
demo binary) to crates.io. Both crates share one version and are released together. Two workflows
do the work: `.github/workflows/release-plz.yml` prepares the release and creates the tag, and
`.github/workflows/release.yml` publishes.

Pre-release tags (`v0.1.0-alpha.1`, `v0.1.0-beta`, `-rc.N` and so on) are git tags only. They do
not match the publish workflow's tag pattern, so they never publish. Only a tag of the form
`vX.Y.Z` does.

Contents:

- [First release (0.1.1): your checklist](#first-release-011-your-checklist)
- [Overview](#overview)
- [One-time setup](#one-time-setup)
- [Procedure](#procedure)
- [Breaking changes](#breaking-changes)
- [The semver baseline](#the-semver-baseline)
- [Trusted publishing](#trusted-publishing)
- [Re-runs and failures](#re-runs-and-failures)
- [Problems after a release](#problems-after-a-release)
- [Fuzzing](#fuzzing)

Direct links used below, for `hassounah/llm-discovery`:

| Page | URL |
|---|---|
| Environments | https://github.com/hassounah/llm-discovery/settings/environments |
| Rulesets | https://github.com/hassounah/llm-discovery/settings/rules |
| Repository settings (merge methods) | https://github.com/hassounah/llm-discovery/settings |
| Actions secrets and variables | https://github.com/hassounah/llm-discovery/settings/secrets/actions |
| Code security (private vulnerability reporting) | https://github.com/hassounah/llm-discovery/settings/security_analysis |
| Actions runs | https://github.com/hassounah/llm-discovery/actions |
| Pull requests | https://github.com/hassounah/llm-discovery/pulls |
| New GitHub App | https://github.com/settings/apps/new |
| crates.io API tokens | https://crates.io/settings/tokens |

## First release (0.1.1): your checklist

This is the one place that lists everything you do, in order, for the first automated release.
Each step points to the section that has the details. Tick them off as you go.

### A. Before you merge PR #19

- [ ] **The App and its variable exist.** One-time setup steps 1 and 2 (GitHub App, then the
      Client ID variable and the key). If you already created the App and put the key in a
      repository-level secret, do the next item to move it.
- [ ] **Move the App key into the `release-plz` environment.**
      1. Open https://github.com/hassounah/llm-discovery/settings/environments and click
         **New environment**. Name it `release-plz` and click **Configure environment**.
      2. Leave **Required reviewers** and **Wait timer** off, so the release-plz jobs run
         unattended.
      3. Under **Deployment branches and tags**, open the dropdown and choose **Selected branches
         and tags**, click **Add deployment branch or tag rule**, set **Ref type** to **Branch**,
         **Name pattern** to `main`, and click **Add rule**.
      4. Under **Environment secrets**, click **Add environment secret**: name
         `RELEASE_PLZ_PRIVATE_KEY`, value the full contents of the App's `.pem` file, including the
         `-----BEGIN` and `-----END` lines. Click **Add secret**.
      5. Delete the old repository-level secret: open
         https://github.com/hassounah/llm-discovery/settings/secrets/actions, **Repository
         secrets**, click the trash icon next to `RELEASE_PLZ_PRIVATE_KEY`, then **Yes, delete this
         secret**. The variable `RELEASE_PLZ_CLIENT_ID` stays a repository variable.
- [ ] **Split the tag ruleset.** One-time setup step 3 (the existing `protect-release-tags` keeps
      only "Restrict creations", and a new ruleset makes the tags immutable).
- [ ] **Allow squash merging only.** One-time setup step 4 (the repository settings and the `main`
      ruleset's allowed merge methods).
- [ ] **Private vulnerability reporting is on.** One-time setup step 5.
- [ ] **crates.io trusted publishers** are set on both crates. One-time setup step 6.
- [ ] **Environment `release`** is verified. One-time setup step 7. Keep its
      `CARGO_REGISTRY_TOKEN` secret until section G.

### B. Merge PR #19

- [ ] Open the PR, check that CI, `pr-title` and the other checks are green, and click **Squash and
      merge**. The PR title must be a Conventional Commit (the `pr-title` check enforces it).

### C. After the merge

- [ ] Open https://github.com/hassounah/llm-discovery/actions. The **Release-plz** run on `main`
      must succeed. The `release` job does nothing (no release PR was merged), and `release-pr`
      opens a pull request titled `chore: release v0.1.1`. If it is red, see "Re-runs and
      failures".
- [ ] **Add the required checks.** One-time setup step 8: `pr-title` and `release-pr-guard`, right
      after the merge. Both run on every pull request (the guard passes at once for a branch that is
      not `release-plz-*`), so both are already listed.

### D. The release PR

- [ ] Open https://github.com/hassounah/llm-discovery/pulls and the PR `chore: release v0.1.1`.
- [ ] Review it as in Procedure step 2: the version is 0.1.1 in both crates, **Files changed**
      lists only `Cargo.toml`, `crates/llm-discovery/Cargo.toml`,
      `crates/llm-discovery-tui/Cargo.toml`, `xtask/Cargo.toml`, `Cargo.lock` and `CHANGELOG.md`,
      the author is the App's `[bot]` account, the compare link `v0.1.0...v0.1.1` opens, and the
      entry lists the 0.1.1 changes.
- [ ] Edit the changelog wording if needed (Procedure step 3), with no other merge to `main` in
      between.
- [ ] Wait for CI, `pr-title` and `release-pr-guard` to be green, then click **Squash and merge**.
      This is your approval of the release.

### E. Approve the publish

- [ ] Open https://github.com/hassounah/llm-discovery/actions and the **Release** run for tag
      `v0.1.1`. Go through the approve checklist in Procedure step 6, then **Review
      deployments**, tick `release`, **Approve and deploy**.

### F. Verify

- [ ] Procedure step 9: both crates pages, docs.rs, and `cargo install` plus
      `llm-discovery-tui --version`.

### G. Post-migration (right after F)

- [ ] The "Post-migration checklist" under "Trusted publishing": require trusted publishing on both
      crates, revoke the old API token, delete the `CARGO_REGISTRY_TOKEN` environment secret.
      Do it now: until then the old token is still reachable from the `release` environment.

## Overview

```
PR (conventional title, `pr-title` check) --squash--> main
   └─ release-plz.yml (push to main)
        ├─ job release     : acts only if HEAD is a merged release PR
        │                    → creates the tag vX.Y.Z and the GitHub release, never publishes
        └─ job release-pr  : skipped if `release` created a release, or vX.Y.Z is tagged but not
                             yet on crates.io
                             → opens or updates the release PR "chore: release vX.Y.Z"
release PR: CI, `pr-title` and `release-pr-guard` run on it. You review it, edit the changelog
entry if needed, and merge it. The merge is your approval of the release.
tag push vX.Y.Z (by the release-plz GitHub App) → release.yml:
   digest → verify + test → publish [environment `release`, reviewer approval] → trusted publishing
```

Both crates take their version from `[workspace.package]` in the root `Cargo.toml`
(`version.workspace = true`), and release-plz bumps them together (`version_group`). There is one
tag per release, `vX.Y.Z`, created for `llm-discovery` only. The version and `CHANGELOG.md` change
only in the release PR (or in a pull request that makes a breaking change, see "Breaking
changes"): never edit `CHANGELOG.md` outside the release PR (`[Unreleased]` stays empty on `main`;
release-plz writes the new entry from the commit history).

release-plz's own semver check is off (`semver_check = false`). The required CI `semver` check
catches a breaking change, and you then bump the version by hand (see "Breaking changes"). The
release-plz job that holds the App token therefore compiles no third-party code.

## One-time setup

These are repository-owner actions. Nothing in the repository can do them. Do steps 1 to 7
**before** merging the pull request that introduces the automation, and check each one off before
relying on it. Step 8 comes after the merge. Never commit the App's `.pem` private key or paste it
anywhere except the environment secret in step 2.

1. - [ ] **Create the GitHub App.** Open https://github.com/settings/apps/new (GitHub, your avatar,
      Settings, Developer settings, GitHub Apps, **New GitHub App**).
      - GitHub App name: for example `llm-discovery-release-plz`. The name must be unique across
        all of GitHub; if it is taken, add a suffix. The name decides the bot's login, which is
        `<name>[bot]`; the release PR author must show that login.
      - Homepage URL: `https://github.com/hassounah/llm-discovery`.
      - Callback URL: leave empty. Untick **Request user authorization (OAuth) during
        installation** and **Enable Device Flow**.
      - Webhook: untick **Active**.
      - Repository permissions: **Contents** = Read and write, **Pull requests** = Read and
        write. Metadata (read) is added automatically. Grant nothing else: no Administration, no
        Workflows, no Issues. No organization or account permissions.
      - Where can this GitHub App be installed: **Only on this account**. Click **Create GitHub
        App**.
      - On the App's settings page, under **Private keys**, click **Generate a private key**. A
        `.pem` file downloads. Keep it in your password manager. After step 2, delete the
        downloaded file.
      - In the left menu click **Install App**, then **Install** next to your account, choose
        **Only select repositories**, pick `hassounah/llm-discovery`, and click **Install**.
      - Copy the **Client ID** from the App's settings page (About section). Also note the numeric
        **App ID** shown there: `.github/workflows/release-pr-guard.yml` hard-codes it as `APP_ID`
        and rejects a release PR opened by any other App. If you ever recreate the App, update
        that value in a normal pull request, or the guard fails every release PR.
2. - [ ] **Add the variable and the key.**
      - The variable, at repository level: open
        https://github.com/hassounah/llm-discovery/settings/secrets/actions, tab **Variables**,
        **New repository variable**: name `RELEASE_PLZ_CLIENT_ID`, value the Client ID. It is not
        secret.
      - The key, in an environment that only `main` can use: create the environment
        `release-plz` and add the secret exactly as in "First release", section A, "Move the App
        key into the `release-plz` environment" (new environment, deployment branch `main`, then
        the environment secret `RELEASE_PLZ_PRIVATE_KEY`). Do **not** also add it as a repository
        secret: a repository secret can be read by a workflow run on any branch.
      - **To rotate the key** (when it may have leaked, or on a schedule): App settings, **Private
        keys**, **Generate a private key**; update the `RELEASE_PLZ_PRIVATE_KEY` environment
        secret (Environments, `release-plz`, the pencil icon next to the secret, paste the new
        file, **Update secret**); run Actions, **Release-plz**, **Run workflow** on `main` and check
        that it is green; then delete the old key in the App settings (**Delete** next to it).
        Delete the downloaded `.pem` file afterwards.
3. - [ ] **Protect the tags in two rulesets.** The App may only create tags. Only an admin may move
      or delete one.
      - Open https://github.com/hassounah/llm-discovery/settings/rules and click the existing
        ruleset `protect-release-tags`. Under **Rules**, leave only **Restrict creations** ticked
        and untick **Restrict updates**, **Restrict deletions** and **Block force pushes**. Under
        **Bypass list** keep both the **Repository admin** role and the App, mode **Always
        allow**. The target stays `refs/tags/v*`. Click **Save changes**.
      - Click **New ruleset**, then **New tag ruleset**. Name: `protect-release-tags-immutable`.
        **Enforcement status**: **Active**. **Bypass list**, **Add bypass**: only the **Repository
        admin** role, mode **Always allow** (not the App). **Target tags**, **Add target**,
        **Include by pattern**: `v*`. Under **Rules** tick **Restrict updates**, **Restrict
        deletions** and **Block force pushes**. Click **Create**.
      - The `main` ruleset needs no App bypass: the App only pushes `release-plz-*` branches and
        opens pull requests.
4. - [ ] **Squash merging only, with the PR title.** The squash commit message is what release-plz
      reads, and a merge commit or a rebase would put unchecked messages on `main`.
      - Open https://github.com/hassounah/llm-discovery/settings, section **Pull Requests**. Tick
        **Allow squash merging** and set **Default commit message** to **Pull request title**. Untick
        **Allow merge commits** and **Allow rebase merging**.
      - Open https://github.com/hassounah/llm-discovery/settings/rules, click the `main` ruleset,
        under **Rules** tick **Require a pull request before merging** if it is not ticked, set
        **Allowed merge methods** to **Squash** only (untick **Merge** and **Rebase**), and click
        **Save changes**.
5. - [ ] **Private vulnerability reporting.** Open
      https://github.com/hassounah/llm-discovery/settings/security_analysis (Settings, Code
      security), find **Private vulnerability reporting**, and click **Enable**. `SECURITY.md`
      points reporters to it.
6. - [ ] **crates.io trusted publishers**, on each crate (`llm-discovery`, then
      `llm-discovery-tui`). On crates.io, open the crate's page, **Settings**, **Trusted
      Publishing**, add a GitHub publisher: owner `hassounah`, repository `llm-discovery`, workflow
      filename `release.yml`, environment `release`. Save.
7. - [ ] **Environment `release`** (it gates the publish). Open
      https://github.com/hassounah/llm-discovery/settings/environments and click `release`. Check:
      - **Required reviewers** is ticked and lists you.
      - **Deployment branches and tags** is **Selected branches and tags**, with one rule: Ref
        type **Tag**, pattern `v[0-9]*.[0-9]*.[0-9]*`.
      - Under **Environment secrets**, `CARGO_REGISTRY_TOKEN` is still there. Nothing references
        it any more. It only stays until the post-migration checklist deletes it, so do that
        checklist right after 0.1.1 has published.
8. - [ ] **Required checks**, after PR #19 has merged. A check is listed only after it has run at
      least once; `pr-title` and `release-pr-guard` both ran on PR #19, and both report on every
      pull request. Open https://github.com/hassounah/llm-discovery/settings/rules, click the
      `main` ruleset, under **Rules** tick **Require status checks to pass**, click **Add
      checks**, and choose `pr-title` and `release-pr-guard` (the "Release PR guard").
      `semver` is already required. Click **Save changes**.

## Procedure

1. **Merge work with Conventional Commit PR titles.** The PR title becomes the squash commit
   subject, and release-plz reads it to pick the bump and the changelog group (see "PR titles" in
   `CONTRIBUTING.md` for the table). Only a `!` in the title makes a change breaking: the squash
   message is the title alone, so a `BREAKING CHANGE` footer never reaches `main`.
2. **Review the release PR.** After a push to `main`, release-plz opens or updates the PR titled
   `chore: release vX.Y.Z`. CI, `pr-title` and `release-pr-guard` run on it.
   - Open **Files changed**. It must list only `Cargo.toml`, `crates/llm-discovery/Cargo.toml`,
     `crates/llm-discovery-tui/Cargo.toml`, `xtask/Cargo.toml`, `Cargo.lock` and `CHANGELOG.md`.
     Any other file (source, `build.rs`, `.cargo/`, `.github/`) means do not merge: close the PR
     and see "Re-runs and failures". The PR author must be the App's `[bot]` account.
     `release-pr-guard` enforces the file list, the App as author, a branch in this repository, and
     that `Cargo.lock` changes only the two crates' versions. It does **not** read the manifests'
     content, so also open each `Cargo.toml` diff: it must contain nothing but version numbers (the
     crate version and the `version = "..."` requirement on `llm-discovery`).
   - Check the version and the `CHANGELOG.md` entry against `git log` since the previous tag.
     Changes to the JSON output shape and to the provider table must be listed, even if their
     commits were not titled so that release-plz lists them.
   - The changelog lines are copied from PR titles unchanged. Remove anything that is not plain
     text: links you did not write, `@` mentions (they notify the person), and markup.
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
3. **Make any edits just before merging.** release-plz replaces or closes the PR when `main`
   moves, so edit last. The guard allows edits to the release PR's allowed files only.
   - Web: open the release PR, **Files changed**, the `...` menu on the `CHANGELOG.md` file header,
     **Edit file**, change the wording, then **Commit changes** and keep **Commit directly to the
     `release-plz-...` branch**.
   - Or with the GitHub CLI: `gh pr checkout <number>`, edit, `git commit -am "..."`, `git push`.
   - To change the version itself, edit the same three places as under "Breaking changes" on the PR
     branch by hand and fix the `## [X.Y.Z]` heading of the new `CHANGELOG.md` entry.
4. **Merge the release PR. This is the approval of the release.** (UI step.) Repository, Pull
   requests, open `chore: release vX.Y.Z`, confirm the title is unchanged and the checks are
   green, and click **Squash and merge**. Merge nothing else to `main` between your last edit and
   this click, or release-plz regenerates the PR.
5. **release-plz tags.** The `release` job of `release-plz.yml` creates the tag `vX.Y.Z` and the
   GitHub release, and the tag push starts `release.yml`. It does not publish. If no tag appears
   within a few minutes, see "Re-runs and failures", the row "The release PR was merged, but there
   is no tag".
6. **Approve.**
   - **Reference.** Three jobs run without secrets. `digest` only packages both crates (no
     compilation) and prints a content digest of each (a hash of the path and content of every file
     inside it, not of the tarball) in the job summary; it is the only job with an output. `verify`
     checks the tag is on `main`, that both crate versions equal the tag, advisories, `check-deps`,
     `check-actions`, semver-checks and packaging with a build. `test` runs `cargo test --workspace
     --all-features --locked` on the tagged commit. `verify` and `test` compile and run third-party
     code, so they have no outputs: a build script cannot forge the digests. `verify` also compares
     the tarballs it built with the `digest` job's digests and fails on a difference; because that
     job runs third-party code, the comparison is evidence for you, not a security boundary. The
     rule for edits to `release.yml`: no job whose outputs `publish` consumes may run cargo build,
     test, install or xtask. The `publish` job needs all three, then waits for the reviewer of the
     `release` environment. Only one release workflow runs at a time (`concurrency: release`).
   - **Approve checklist.** (UI step.) Repository, Actions, the **Release** run started by the
     tag. Tick each before approving:
     - [ ] The run is for the tag `vX.Y.Z` you expect, and its commit (shown under the run title,
           and in the `digest` job summary) is the squash-merge commit of the release PR, with the
           subject `chore: release vX.Y.Z (#<PR number>)`. If it is any other commit, **reject** and see
           "Re-runs and failures".
     - [ ] `digest`, `verify` and `test` are all green, and you have read their logs for anything
           unexpected.
     - [ ] The `digest` summary lists both crates at `X.Y.Z`.
     - [ ] You are the one approving: nobody asked you to approve in a hurry.

     Then click **Review deployments**, tick `release`, and click **Approve and deploy**. To
     refuse, click **Reject**.
7. **Publish.** The `publish` job first re-packages both crates and compares their content digests
   with the `digest` job's (`.github/scripts/package-digest.sh`; CI proves it does not change with
   file times); any difference stops the release, and the job log lists every file's hash to show
   which differs. It then exchanges the job's OIDC token for a short-lived crates.io token
   (trusted publishing, `rust-lang/crates-io-auth-action`), and publishes `llm-discovery`, then
   `llm-discovery-tui`. Only the `publish` job may request an OIDC token. A crate that is already
   on crates.io counts as done (only the "already exists" error is accepted, nothing else), so if
   the first publish succeeded and the second failed, fix the cause and **re-run the failed jobs**
   of the same workflow run (never **Re-run all jobs**). Never re-tag. Both publish commands use
   `--no-verify` on purpose: the verify build would run dependency build scripts with the registry
   token in the environment. The token-less `verify` job has already built both packages from the
   same commit and found their contents equal to the `digest` job's, and `publish` found its own
   equal too. That shows the file contents are the same across three packagings of one commit. It
   does not cover the last `cargo package` that `cargo publish` runs, nor the compiled result, and
   it is not a signature.
8. **Open the next release PR, only if needed.** Every push to `main` already runs the Release-plz
   workflow, so the next release PR appears by itself. While a tagged version is not yet on
   crates.io, `release-pr` skips so it cannot rewrite the tagged version's changelog entry. If
   something was merged to `main` while the publish was pending, that run skipped. After the
   publish succeeds, run it by hand (UI step): Repository, Actions, **Release-plz**, **Run
   workflow**, branch `main`, **Run workflow**. If nothing was merged during the wait, skip this
   step: a manual run on the release merge commit does nothing.
9. **Verify.** Open https://crates.io/crates/llm-discovery/X.Y.Z and
   https://crates.io/crates/llm-discovery-tui/X.Y.Z, and check that the docs.rs build succeeded
   (default features plus `blocking`): https://docs.rs/llm-discovery/X.Y.Z. Then, in a clean
   directory:
   ```sh
   cargo install --locked llm-discovery-tui --version X.Y.Z
   llm-discovery-tui --version
   ```
   The second command must print `X.Y.Z`.

## Breaking changes

A change that breaks the public API of `llm-discovery` fails the `semver` job in CI, because on a
pull request the manifest still has the released version. release-plz's own semver check is off, so
the bump is yours: in that same pull request, bump the version to the next minor (while 0.x) and use
a `feat!:` or `fix!:` title. release-plz keeps a version that is already bumped and unpublished.
Change all of these together, because Cargo rejects a path dependency whose version requirement no
longer matches (`cargo metadata` fails with "failed to select a version for the requirement"):

1. `[workspace.package] version` in the root `Cargo.toml`.
2. The `version = "..."` requirement on the `llm-discovery` dependency in
   `crates/llm-discovery-tui/Cargo.toml` and in `xtask/Cargo.toml`.
3. `Cargo.lock`, refreshed with `cargo update --workspace`.

A shortcut: change only item 1, then run `release-plz update`, which rewrites items 2 and 3 and
adds the changelog entry.

Do not use `release-plz set-version` for this or to change a release PR's version: with the
inherited version it rewrites `version.workspace = true` in `crates/llm-discovery/Cargo.toml` to a
literal, leaves the workspace version and the TUI at the old number, and can rewrite the released
changelog heading.

## The semver baseline

semver-checks compares against the previous version of `llm-discovery` on crates.io, with the
default features plus `blocking`, in CI and in `release.yml`. No per-release edit is needed. It
never covers `unstable-provider-dsl` or the test hooks, which are outside the semver promise.

## Trusted publishing

`release.yml` publishes with crates.io trusted publishing. There is no stored registry token.

- Configuration, on both crates: owner `hassounah`, repository `llm-discovery`, workflow
  `release.yml`, environment `release`.
- Only the `publish` job has `permissions: id-token: write`. The `crates-io-auth-action` step is
  pinned by commit SHA, and `cargo xtask check-actions` checks the pin against its tag. Re-check
  the tag and SHA with `git ls-remote https://github.com/rust-lang/crates-io-auth-action` when you
  change it.

### Post-migration checklist (after 0.1.1 is published through OIDC)

Do these in order, right after 0.1.1 has published.

1. [ ] **Confirm it worked.** The `publish` job log of that run shows the "Get a crates.io token"
   step succeeding. In a checkout of `main`, run:
   ```sh
   grep -rn CARGO_REGISTRY_TOKEN .github/
   ```
   It must print only the `release.yml` line `CARGO_REGISTRY_TOKEN: ${{ steps.auth.outputs.token }}`
   (and comments), and no `secrets.` reference. Only then continue.
2. [ ] **Require trusted publishing** on **both** crates. For each of `llm-discovery` and
   `llm-discovery-tui`: crates.io, the crate's page, **Settings**, **Trusted Publishing**, tick
   **Require trusted publishing for all new versions**, click **Save**.
3. [ ] **Revoke the old publishing token.** Open https://crates.io/settings/tokens and click
   **Revoke** next to the API token that was used to publish (the one whose scope allows
   `publish-new`, that you created for the 0.1.0 release and stored as `CARGO_REGISTRY_TOKEN`).
   If you are not sure which one, check the **Last used** column and revoke every token that is not
   in use elsewhere.
4. [ ] **Delete the environment secret.** Open
   https://github.com/hassounah/llm-discovery/settings/environments, click `release`, under
   **Environment secrets** click the trash icon next to `CARGO_REGISTRY_TOKEN`, and confirm.
5. [ ] **Add the required checks** if you have not yet (One-time setup, step 8).

## Re-runs and failures

General rules: re-run **failed jobs** in the same `release.yml` run, never **Re-run all jobs** after
a partial publish, and never re-tag a version that has been published. Find your symptom below.

| Symptom | Likely cause | What to do |
|---|---|---|
| Publish is rejected, or `verify` or `digest` fails **after the tag exists** (for example a fresh RustSec advisory). | The tag and the GitHub release are created before any `release.yml` gate, so a late failure leaves a tag for an unpublished version. The guard then skips `release-pr` for good, because the version is tagged but not on crates.io. | Keep the tag. Fix the cause on `main`. Then move to the next patch by hand in a normal `fix:` pull request: make the three edits under "Breaking changes" to version `X.Y.(Z+1)` (or run only the root bump and `release-plz update`). Once that merges, the guard sees an untagged version and `release-pr` proposes `X.Y.(Z+1)`. Clean up the orphaned release: `gh release delete vX.Y.Z` (without `--cleanup-tag`, so the tag stays), or open the release on GitHub, **Edit**, tick **Set as a pre-release**, **Update release**. |
| `verify` or `digest` fails and the publish is waiting for approval. | A real problem in the tagged commit, or in a dependency. | **Do not approve.** Click **Review deployments**, tick `release`, **Reject**. Read the failing log, then follow the row above. |
| The release PR was merged, but there is no tag and no GitHub release. | The Release-plz run for the merge commit was cancelled: the workflow keeps only one pending run, so a push to `main` right after the merge cancelled the queued run. release-plz then saw a non-release commit and did nothing, silently. | Actions, **Release-plz**, find the run for the release PR's merge commit (status **Cancelled**), **Re-run all jobs**. Its commit is the merge commit, so it tags correctly. If that is not possible, an admin tags by hand and creates the release (the tag push starts `release.yml`): `git tag -a vX.Y.Z -m "vX.Y.Z" <merge-commit>`, `git push origin vX.Y.Z`, then `gh release create vX.Y.Z --verify-tag --title vX.Y.Z --notes-file <file with the changelog entry>`. The tag commit must be an ancestor of `origin/main`; the workflow checks this twice. |
| The `release` job of Release-plz is red. | Usually the App token: a wrong or missing `RELEASE_PLZ_CLIENT_ID` variable or `RELEASE_PLZ_PRIVATE_KEY` environment secret, the App not installed on the repository, or an environment that does not allow `main`. | Read the failing step's log. Fix the setting (One-time setup, steps 1 and 2), then **Re-run failed jobs**. If the run was for the release PR's merge commit, check afterwards that the tag exists; if it does not, use the row above. |
| The tag exists, but there is no GitHub release. | The tag was created, then the release API call failed. A re-run does not create the release, because the tag exists. | Create it by hand: `gh release create vX.Y.Z --verify-tag --title vX.Y.Z --notes-file <file with the changelog entry>`. |
| The tag exists, but `release.yml` did not start. | The tag was not pushed with the App token, or the workflow was disabled. | First check that nothing was published: neither `llm-discovery` nor `llm-discovery-tui` shows `X.Y.Z` on crates.io. Check that Actions, **Release**, is enabled. Only if nothing was published, an admin removes and pushes the same tag at the same commit (the immutable-tags ruleset lets admins): `git push origin :refs/tags/vX.Y.Z`, then `git push origin vX.Y.Z`. |
| `release-pr` skipped with a notice, or the guard step is red. | The notice means a tagged version is not yet on crates.io: the publish is pending, was rejected, or only one crate went out. Anything else (an HTTP error from crates.io) fails the job so that it does not skip silently. | If the publish is pending, approve or wait. If it was rejected, follow the first row. If a crate is missing (see the last row), re-run the failed jobs of the `release.yml` run. For an HTTP error, **Re-run failed jobs**. |
| The `release-pr-guard` check is red on the release PR. | One of these, each with its own log message: a file outside the allowed list; `Cargo.lock` changes more than the two crates' versions; a `Cargo.toml` changes more than version strings (`<manifest> changes more than version strings:` with a diff, or `<manifest> is new in the release PR`; only the root `[workspace.package]` version and the `llm-discovery` requirement in the TUI and xtask manifests may change); the author is not the App's `[bot]` (the log shows the author type and app id); `commits not made by <pr-author-login> (SHA and login):` with one line per offending commit, or `the release PR has no commits` (someone pushed to the App's branch); or the branch comes from a fork. | **Do not merge.** Read the check's log for the exact reason. Close the PR and delete its `release-plz-...` branch (the next push to `main` creates a fresh one). If the log shows commits that you did not make, or any change you cannot explain, treat the App key as possibly exposed and rotate it (One-time setup, step 2). |
| A partial publish: `llm-discovery` is on crates.io, `llm-discovery-tui` is not. | The second `cargo publish` failed after the first succeeded. | Fix the cause (often a crates.io outage or the index not yet showing the library). **Re-run failed jobs** of the same `release.yml` run, not re-run all. The already-published crate counts as done. Never re-tag. |

Other notes:

- If publishing is rejected for good, the GitHub release already exists: see the first row.
- **Fallback when the GitHub App is unavailable:** an admin tags the merge commit of the release PR
  by hand and creates the release, as in the "no tag" row. The old `CARGO_REGISTRY_TOKEN` is not a
  fallback: nothing in the workflows reads it.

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
