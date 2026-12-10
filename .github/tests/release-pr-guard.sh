#!/usr/bin/env bash
# Tests the manifest normalisation of release-pr-guard.yml. The logic lives inline in the workflow (the
# release-plz App can edit scripts but not workflows), so this test extracts `normalize()` from the
# workflow and feeds it manifests as they are in the repository, with and without a release-plz bump.
# Usage: .github/tests/release-pr-guard.sh   (from anywhere in the repository)
# The cases build manifests with sed on purpose: they edit whole lines of a real file.
# shellcheck disable=SC2001
set -u

root=$(git rev-parse --show-toplevel)
workflow="$root/.github/workflows/release-pr-guard.yml"
body=$(awk '/^          normalize\(\) \{/ { f = 1 } f { line = $0; sub(/^          /, ""); print } f && line == "          }" { exit }' "$workflow")
if [ -z "$body" ]; then
  echo "could not find normalize() in $workflow" >&2
  exit 2
fi
eval "$body"

failures=0
# expect <name> <same|differ> <manifest path> <old text> <new text>
expect() {
  local name=$1 want=$2 manifest=$3 old=$4 new=$5 got=differ
  if diff <(normalize "$manifest" <<<"$old") <(normalize "$manifest" <<<"$new") > /dev/null; then
    got=same
  fi
  if [ "$got" = "$want" ]; then
    echo "ok   $name"
  else
    echo "FAIL $name (wanted $want, got $got)"
    failures=$((failures + 1))
  fi
}

client=crates/llm-discovery-client/Cargo.toml
old=$(cat "$root/$client")

# What release-plz does on a release: the package version, and the requirement on both llm-discovery lines.
bumped=$(sed -e '0,/^version = "[^"]*"/s//version = "0.1.1"/' \
  -e 's|^\(llm-discovery = { path = "../llm-discovery", version = \)"[^"]*"|\1"0.1.2"|' <<<"$old")
[ "$(grep -c '^llm-discovery = .*version = "0.1.2"' <<<"$bumped")" = 2 ] \
  || { echo "fixture error: both llm-discovery lines should carry the bump"; exit 2; }
expect "client: package version and both llm-discovery requirements bumped" same "$client" "$old" "$bumped"

# The same bump with something else changed on the dev-dependency line must fail.
expect "client: dev-dependency gains a feature" differ "$client" "$old" \
  "$(sed '/^\[dev-dependencies\]/,/^\[\[example/s|^\(llm-discovery = .*\)features = \["blocking"\]|\1features = ["blocking", "x"]|' <<<"$bumped")"
expect "client: dev-dependency path changed" differ "$client" "$old" \
  "$(sed '/^\[dev-dependencies\]/,/^\[\[example/s|path = "../llm-discovery"|path = "../elsewhere"|' <<<"$bumped")"
expect "client: dependency loses default-features = false" differ "$client" "$old" \
  "$(sed '/^\[dependencies\]/,/^\[dev-dependencies\]/s|, default-features = false||' <<<"$bumped")"
expect "client: another dependency bumped" differ "$client" "$old" \
  "$(sed 's|^rig-core = { version = "[^"]*"|rig-core = { version = "9.9.9"|' <<<"$bumped")"
expect "client: a build script added" differ "$client" "$old" \
  "$(sed 's|^edition.workspace = true|edition.workspace = true\nbuild = "evil.rs"|' <<<"$bumped")"
expect "client: a version line in another table" differ "$client" "$old" \
  "$(sed 's|^\[package.metadata.docs.rs\]|[package.metadata.docs.rs]\nversion = "9.9.9"|' <<<"$bumped")"

tui=crates/llm-discovery-tui/Cargo.toml
tui_old='[dependencies]
llm-discovery = { path = "../llm-discovery", version = "0.1.1" }
llm-discovery-client = { path = "../llm-discovery-client", version = "0.1", optional = true }'
expect "tui: both requirements bumped" same "$tui" "$tui_old" \
  "$(sed -e 's|"0.1.1"|"0.1.2"|' -e 's|version = "0.1"|version = "0.2"|' <<<"$tui_old")"
expect "tui: the client line loses optional" differ "$tui" "$tui_old" "${tui_old/optional = true/optional = false}"

if [ "$failures" -ne 0 ]; then
  echo "$failures failure(s)"
  exit 1
fi
echo "all release-pr-guard cases passed"
