#!/usr/bin/env bash
# Check that a PR title is a Conventional Commit. The title becomes the squash commit message,
# and release-plz reads it to choose the version bump and the changelog entry.
#
# Usage:
#   check-pr-title.sh "<title>"   exit 0 if valid, 1 if not
#   check-pr-title.sh --self-test run the built-in table of good and bad titles
set -euo pipefail

readonly PATTERN='^(feat|fix|perf|refactor|revert|docs|test|build|ci|chore|style|security)(\([a-z0-9][a-z0-9._/-]*\))?!?: [^[:space:]].*$'

is_valid() {
  [[ "$1" =~ $PATTERN ]]
}

check() {
  local title="$1"
  if is_valid "$title"; then
    echo "ok: PR title is a Conventional Commit"
    return 0
  fi
  {
    echo "error: PR title is not a Conventional Commit."
    echo "Expected: <type>[(scope)][!]: <description>"
    echo "Types: feat, fix, perf, refactor, revert, docs, test, build, ci, chore, style, security"
    echo "Examples: 'feat: add a provider', 'fix(tui): keep the cursor in view', 'feat!: remove X'"
  } >&2
  return 1
}

self_test() {
  local failures=0 title
  local -a good=(
    "feat: add a provider"
    "fix(tui): keep the cursor in view"
    "feat!: remove the old API"
    "feat(core)!: remove the old API"
    "chore: release v0.1.1"
    "ci: Bump actions/checkout from 6.0.1 to 7.0.1"
    "ci: release PRs with release-plz, trusted publishing; 0.1.1 docs and test fixes"
    "docs: fix a typo"
    "test: name leaked needles by label, not value"
    "build: inherit the crate version from the workspace"
    "security: reject redirects to metadata addresses"
    "revert: undo the change"
    "refactor(a.b/c-d_e): tidy"
  )
  local -a bad=(
    "Update README"
    "Update stuff"
    "feat:x"
    "feat : x"
    "feat:  leading space"
    "feat: "
    "feat:"
    "Feat: capitalised type"
    "unknown: not a type"
    "feat(): empty scope"
    "feat(Scope): uppercase scope"
    "feat(-x): scope starts with a dash"
    "feat!!: two bangs"
    " feat: leading space before the type"
    ""
  )
  for title in "${good[@]}"; do
    if ! is_valid "$title"; then
      echo "self-test FAIL (should pass): '$title'" >&2
      failures=$((failures + 1))
    fi
  done
  for title in "${bad[@]}"; do
    if is_valid "$title"; then
      echo "self-test FAIL (should fail): '$title'" >&2
      failures=$((failures + 1))
    fi
  done
  if [[ "$failures" -ne 0 ]]; then
    echo "self-test: $failures failure(s)" >&2
    return 1
  fi
  echo "self-test: ${#good[@]} good and ${#bad[@]} bad titles behaved as expected"
}

main() {
  if [[ $# -ne 1 ]]; then
    echo "usage: $0 \"<title>\" | --self-test" >&2
    return 2
  fi
  if [[ "$1" == "--self-test" ]]; then
    self_test
  else
    check "$1"
  fi
}

main "$@"
