#!/usr/bin/env bash
# Check that a PR title is a Conventional Commit. The title becomes the squash commit message,
# and release-plz reads it to choose the version bump and the changelog entry.
#
# Usage:
#   check-pr-title.sh "<title>"   exit 0 if valid, 1 if not
#   check-pr-title.sh --self-test run the built-in table of good and bad titles
set -euo pipefail

readonly TYPES='feat|fix|perf|refactor|revert|docs|test|build|ci|chore|style|security'
readonly PATTERN="^($TYPES)(\([a-z0-9][a-z0-9._/-]*\))?!?: [^[:space:]].*\$"
readonly SCOPE_PATTERN='^[a-z0-9][a-z0-9._/-]*$'

is_valid() {
  [[ "$1" =~ $PATTERN ]]
}

# One targeted hint for an invalid title. The checks run in the order a person reads the title:
# type, scope, then the colon and the description.
hint() {
  local title="$1" type rest scope after
  if [[ -z "${title//[[:space:]]/}" ]]; then
    echo "the title is empty"
    return
  fi
  if [[ "$title" == [[:space:]]* ]]; then
    echo "the title starts with a space; it must start with the type"
    return
  fi
  if [[ "$title" != *:* ]]; then
    echo "there is no ': ' after the type; write it as <type>: <description>"
    return
  fi

  type="${title%%[(!:]*}"
  rest="${title#"$type"}"
  if [[ -z "$type" ]]; then
    echo "the title has no type before the colon; start with a type such as feat or fix"
    return
  fi
  if [[ "$type" =~ ^($TYPES)[[:space:]]+$ ]]; then
    echo "remove the space before the colon (or the parenthesis or '!')"
    return
  fi
  if [[ ! "$type" =~ ^($TYPES)$ ]]; then
    if [[ "$type" != "${type,,}" && "${type,,}" =~ ^($TYPES)$ ]]; then
      echo "the type must be lowercase (for example '${type,,}')"
    else
      echo "unknown type; use one of: ${TYPES//|/, }"
    fi
    return
  fi

  if [[ "$rest" == "("* ]]; then
    if [[ "$rest" != *")"* ]]; then
      echo "the scope has no closing parenthesis"
      return
    fi
    scope="${rest#\(}"
    scope="${scope%%)*}"
    if [[ -z "$scope" ]]; then
      echo "the scope is empty; remove the parentheses or name a scope"
      return
    fi
    if [[ ! "$scope" =~ $SCOPE_PATTERN ]]; then
      if [[ "$scope" != "${scope,,}" ]]; then
        echo "the scope must be lowercase"
      else
        echo "the scope may only hold lowercase letters, digits and . _ / - (and must start with a letter or digit)"
      fi
      return
    fi
    rest="${rest#*)}"
  fi

  rest="${rest#!}"
  if [[ "$rest" != :* ]]; then
    echo "after the type (and scope, and optional '!') comes ': ' (a colon, then a space)"
    return
  fi
  after="${rest#:}"
  if [[ "$after" != " "* ]]; then
    echo "add a space after the colon"
    return
  fi
  if [[ -z "${after//[[:space:]]/}" ]]; then
    echo "the description after the colon is empty"
    return
  fi
  if [[ "${after# }" == [[:space:]]* ]]; then
    echo "there is more than one space after the colon; use exactly one"
    return
  fi
  echo "the title does not match <type>[(scope)][!]: <description>"
}

check() {
  local title="$1"
  if is_valid "$title"; then
    echo "ok: PR title is a Conventional Commit"
    return 0
  fi
  {
    # The workflow annotation is fixed text: the title is untrusted and stays out of it.
    echo "::error title=PR title::Not a Conventional Commit. See the log for the reason and the fix."
    echo "error: PR title is not a Conventional Commit."
    echo "Got: '$title'"
    echo "Problem: $(hint "$title")"
    echo "Expected: <type>[(scope)][!]: <description>"
    echo "Types: ${TYPES//|/, }"
    echo "Examples: 'feat: add a provider', 'fix(tui): keep the cursor in view', 'feat!: remove X'"
    echo "To fix it: edit the title at the top of the pull request page. This check runs again by itself."
    echo "More: CONTRIBUTING.md#pr-titles"
  } >&2
  return 1
}

self_test() {
  local failures=0 title expected got i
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
  # Each bad title is paired with a fragment its hint must contain.
  local -a bad_titles=(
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
    "feat(x: no closing parenthesis"
    "feat!!: two bangs"
    " feat: leading space before the type"
    ": no type"
    ""
  )
  local -a bad_hints=(
    "there is no ': ' after the type"
    "there is no ': ' after the type"
    "add a space after the colon"
    "remove the space before the colon"
    "more than one space"
    "description after the colon is empty"
    "add a space after the colon"
    "the type must be lowercase (for example 'feat')"
    "unknown type"
    "the scope is empty"
    "the scope must be lowercase"
    "the scope may only hold"
    "no closing parenthesis"
    "comes ': '"
    "starts with a space"
    "no type before the colon"
    "the title is empty"
  )
  for title in "${good[@]}"; do
    if ! is_valid "$title"; then
      echo "self-test FAIL (should pass): '$title'" >&2
      failures=$((failures + 1))
    fi
  done
  for i in "${!bad_titles[@]}"; do
    title="${bad_titles[$i]}"
    expected="${bad_hints[$i]}"
    if is_valid "$title"; then
      echo "self-test FAIL (should fail): '$title'" >&2
      failures=$((failures + 1))
      continue
    fi
    got="$(hint "$title")"
    if [[ "$got" != *"$expected"* ]]; then
      echo "self-test FAIL (hint for '$title'): expected it to contain '$expected', got '$got'" >&2
      failures=$((failures + 1))
    fi
  done
  if [[ "$failures" -ne 0 ]]; then
    echo "self-test: $failures failure(s)" >&2
    return 1
  fi
  echo "self-test: ${#good[@]} good and ${#bad_titles[@]} bad titles behaved as expected"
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
