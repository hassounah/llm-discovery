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
llm-discovery-agent = { path = "../llm-discovery-agent", version = "0.1", optional = true }'
expect "tui: both requirements bumped" same "$tui" "$tui_old" \
  "$(sed -e 's|"0.1.1"|"0.1.2"|' -e 's|version = "0.1"|version = "0.2"|' <<<"$tui_old")"
expect "tui: the agent line loses optional" differ "$tui" "$tui_old" "${tui_old/optional = true/optional = false}"
# The agent line carries a `# floor:` marker (D130); a bump keeps it, a changed marker is a difference.
tui_floor="${tui_old/optional = true \}/optional = true \} # floor: 0.1.0 (D130)}"
expect "tui: a bump keeps the floor marker" same "$tui" "$tui_floor" \
  "$(sed -e 's|version = "0.1"|version = "0.2"|' <<<"$tui_floor")"
expect "tui: a changed floor marker" differ "$tui" "$tui_floor" "${tui_floor/floor: 0.1.0/floor: 0.1.1}"

# The operator is part of the normalized text (SM1): an `=` added to the client's own core requirement is a
# difference, in the existing client case too.
expect "client: an = added to the core requirement" differ "$client" "$old" \
  "$(sed 's|^\(llm-discovery = { path = "../llm-discovery", version = \)"\([^"]*\)"|\1"=\2"|' <<<"$bumped")"

# agent-core: the package version and the requirement on both library lines, in both tables, with the
# `# floor:` comments kept as they are.
core=crates/llm-discovery-agent-core/Cargo.toml
core_old=$(cat "$root/$core")
core_bumped=$(sed -e '0,/^version = "[^"]*"/s//version = "0.1.1"/' \
  -e 's|^\(llm-discovery = { path = "../llm-discovery", version = \)"[^"]*"|\1"0.1.3"|' \
  -e 's|^\(llm-discovery-client = { path = "../llm-discovery-client", version = \)"[^"]*"|\1"0.1.1"|' <<<"$core_old")
[ "$(grep -c '^llm-discovery-client = .*version = "0.1.1"' <<<"$core_bumped")" = 2 ] \
  || { echo "fixture error: both llm-discovery-client lines should carry the bump"; exit 2; }
expect "agent-core: package version and the requirements bumped" same "$core" "$core_old" "$core_bumped"
expect "agent-core: a feature added" differ "$core" "$core_old" \
  "$(sed 's|^\(llm-discovery = {.*default-features = false\) }|\1, features = ["x"] }|' <<<"$core_bumped")"
expect "agent-core: an = added to the client requirement" differ "$core" "$core_old" \
  "$(sed 's|^\(llm-discovery-client = { path = "../llm-discovery-client", version = \)"\([^"]*\)"|\1"=\2"|' <<<"$core_bumped")"
expect "agent-core: a floor marker changed" differ "$core" "$core_old" \
  "$(sed 's|# floor: 0.1.3|# floor: 0.1.4|' <<<"$core_bumped")"
expect "agent-core: another dependency bumped" differ "$core" "$core_old" \
  "$(sed 's|^serde_json = { version = "[^"]*"|serde_json = { version = "9.9.9"|' <<<"$core_bumped")"
expect "agent-core: a build script added" differ "$core" "$core_old" \
  "$(sed 's|^edition.workspace = true|edition.workspace = true\nbuild = "evil.rs"|' <<<"$core_bumped")"

# The facade: the package version, its exact pin on agent-core (the `=` is kept) and the dev `llm-discovery`.
# The patterns match any current version: on a release branch the manifest already carries the bump.
facade=crates/llm-discovery-agent/Cargo.toml
facade_old=$(cat "$root/$facade")
facade_bumped=$(sed -e '0,/^version = "[^"]*"/s//version = "0.1.1"/' \
  -e 's|^\(llm-discovery-agent-core = {.*version = \)"=[^"]*"|\1"=0.1.1"|' \
  -e 's|^\(llm-discovery = { path = "../llm-discovery", version = \)"[^"]*"|\1"0.1.3"|' <<<"$facade_old")
[ "$(grep -c '^llm-discovery-agent-core = .*version = "=0.1.1"' <<<"$facade_bumped")" = 1 ] \
  || { echo "fixture error: the facade pin should carry the bump"; exit 2; }
expect "facade: package version, the = pin and the dev requirement bumped" same "$facade" "$facade_old" "$facade_bumped"
expect "facade: the = dropped from the pin" differ "$facade" "$facade_old" \
  "$(sed 's|version = "=0.1.1"|version = "0.1.1"|' <<<"$facade_bumped")"
expect "facade: the pin is already without = and stays so" same "$facade" \
  "$(sed 's|version = "=\([^"]*\)"|version = "\1"|' <<<"$facade_old")" \
  "$(sed 's|version = "=0.1.1"|version = "0.1.1"|' <<<"$facade_bumped")"
expect "facade: a feature added to the pin line" differ "$facade" "$facade_old" \
  "$(sed 's|default-features = false }|default-features = false, features = ["x"] }|' <<<"$facade_bumped")"
expect "facade: another dev-dependency bumped" differ "$facade" "$facade_old" \
  "$(sed 's|^serde_json = "[^"]*"|serde_json = "9.9.9"|' <<<"$facade_bumped")"
expect "facade: a feature forwards somewhere else" differ "$facade" "$facade_old" \
  "$(sed 's|^context = \["llm-discovery-agent-core/context"\]|context = []|' <<<"$facade_bumped")"

if [ "$failures" -ne 0 ]; then
  echo "$failures failure(s)"
  exit 1
fi
echo "all release-pr-guard cases passed"
