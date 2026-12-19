#!/usr/bin/env bash
# The release set: which packages a release run covers, and whether crates.io holds what we think it does.
# Design: D38 (candidate list), D61 (published crates are verified, never trusted), TRD section 9.3.
#
#   release-set.sh candidates
#       Prints "<name> <version> <tag>" per candidate, in the order core, client, agent-core, agent, TUI. A
#       candidate is a package whose version is not on crates.io, or whose own tag points at $GITHUB_SHA.
#       Each candidate's tag must be at $GITHUB_SHA (a bounded wait covers tags that are not visible yet),
#       core and TUI must have the same version, the two agent crates must have the same version (they
#       share the tag llm-discovery-agent-v<version>), the facade must require agent-core with exactly
#       `=<version>`, and the package of the triggering tag ($GITHUB_REF_NAME) must be a candidate.
#   release-set.sh pending
#       Prints "skip=true" when a package's tag exists and its version is not on crates.io yet (the
#       release PR waits for the publish), else "skip=false". Checks the same five packages, each with its
#       own tag prefix. Any answer from crates.io but a 200 or a 404 fails.
#   release-set.sh is-published <name> <version>
#       Prints "yes" or "no". Anything but a 200 or a 404 from crates.io fails.
#   release-set.sh verify-published <name> <version> <expected-digest>
#       The D61 checks: the owners are exactly {hassounah}, the version exists, and the downloaded .crate
#       is a safe archive whose package-digest.sh digest equals <expected-digest>.
#   release-set.sh --self-test
#       Runs the matrix against a local file server on 127.0.0.1. Needs python3, git, tar, jq and curl.
#
# The script compiles nothing. It never prints, reads or needs a token, and it never uses `set -x`.
# Every curl call outside the self-test uses --proto '=https' --max-time 30 --retry 3 and sends the D38
# User-Agent. Only a 200 or a 404 counts as an answer; any other status (429 and 500 included) fails.
#
# The crates.io addresses, the metadata, the tag repository and the tag-wait timing are set below for
# production and are overridden only inside run_self_test. They are shell variables, never read from the
# environment, so a workflow cannot redirect a production run.
set -euo pipefail

USER_AGENT='llm-discovery-release (github.com/hassounah/llm-discovery)'
EXPECTED_OWNER='hassounah'
# crates.io rejects uploads over 10 MiB, so a bigger download is not ours.
MAX_CRATE_BYTES=10485760
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

CORE=llm-discovery
CLIENT=llm-discovery-client
TUI=llm-discovery-tui
AGENT_CORE=llm-discovery-agent-core
AGENT=llm-discovery-agent

# --- Production configuration (overridden only by the self-test) ---
CRATES_IO_API=https://crates.io
CRATES_IO_STATIC=https://static.crates.io
CURL_PROTO='=https'
CURL_RETRY=3
TAG_REPO=.
TAG_WAIT_COUNT=6
TAG_WAIT_SECONDS=10
FETCH_TAGS=yes
FETCH_TRIES=3
FETCH_RETRY_SECONDS=2
# Empty means `cargo metadata`; the self-test points it at a fixture.
META_FILE=
# The self-test records every URL it fetches here.
URL_LOG=
WORK=

# Ambient state that could redirect or weaken a network or git call: proxies, curl and CA settings, git
# location and config overrides (including a config passed through the environment), the ssh command git runs,
# the options tar and gzip read, the cargo and rustup locations, and exported shell functions that shadow a tool.
# Cleared at startup.
AMBIENT_VARS=(
  http_proxy https_proxy all_proxy no_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY NO_PROXY
  CURL_HOME CURL_CA_BUNDLE SSL_CERT_FILE SSL_CERT_DIR
  GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_OBJECT_DIRECTORY GIT_ALTERNATE_OBJECT_DIRECTORIES
  GIT_CONFIG GIT_CONFIG_GLOBAL GIT_CONFIG_SYSTEM GIT_CONFIG_COUNT GIT_CONFIG_NOSYSTEM GIT_CONFIG_PARAMETERS
  GIT_SSH_COMMAND GIT_EXEC_PATH TAR_OPTIONS GZIP CARGO_HOME RUSTUP_TOOLCHAIN
)

# clear_ambient: unsets every variable above and every function that shadows a tool.
clear_ambient() {
  unset "${AMBIENT_VARS[@]}"
  unset -f curl git tar jq cargo sleep
}
clear_ambient

# die <message>: prints a workflow error and exits. `%`, CR and LF are escaped so that no value can end
# the annotation and start another workflow command.
die() {
  local message="$*"
  message=${message//'%'/'%25'}
  message=${message//$'\r'/'%0D'}
  message=${message//$'\n'/'%0A'}
  echo "::error::$message" >&2
  exit 1
}

# A crate name and a version are used in URLs and file names, so they must be plain.
valid_name() {
  [[ $1 =~ ^[A-Za-z0-9_-]+$ ]] || die "not a crate name: $1"
}

valid_version() {
  [[ $1 =~ ^[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?(\+[0-9A-Za-z.-]+)?$ ]] || die "not a version: $1"
}

# --- HTTP ---

# http_get <url> <outfile> [curl args...]: prints the HTTP status. A transfer failure prints 000.
http_get() {
  local url=$1 out=$2 code
  shift 2
  if [ -n "$URL_LOG" ]; then
    echo "$url" >>"$URL_LOG"
  fi
  # curl writes nothing for an empty body, so a file left by an earlier call would be read as this answer.
  rm -f "$out"
  # -q first: ignore any .curlrc.
  code=$(curl -q --silent --show-error --proto "$CURL_PROTO" --max-time 30 --retry "$CURL_RETRY" \
    --user-agent "$USER_AGENT" --output "$out" --write-out '%{http_code}' "$@" "$url") || code=000
  echo "$code"
}

# is_published <name> <version>: prints yes or no. Only a 200 whose body is this version, not yanked, is
# "yes" and only a 404 is "no"; any other answer, an empty or garbage 200 and a yanked version fail.
is_published() {
  local code
  valid_name "$1"
  valid_version "$2"
  code=$(http_get "$CRATES_IO_API/api/v1/crates/$1/$2" "$WORK/version.json")
  case $code in
    200)
      jq -e -s --arg v "$2" '.[0] | (.version.num == $v) and (.version.yanked | type == "boolean")' \
        "$WORK/version.json" >/dev/null || die "crates.io answered 200 for $1 $2 but the body is not that version"
      if jq -e -s '.[0].version.yanked' "$WORK/version.json" >/dev/null; then
        die "$1 $2 is yanked on crates.io; unyank it or release a new version"
      fi
      echo yes
      ;;
    404) echo no ;;
    *) die "crates.io answered $code for $1 $2" ;;
  esac
}

# --- D61 ---

# The owner set must be exactly {hassounah}: no team, no second user, not empty.
check_owners() {
  local code
  code=$(http_get "$CRATES_IO_API/api/v1/crates/$1/owners" "$WORK/owners.json")
  [ "$code" = 200 ] || die "the owners lookup for $1 answered $code"
  jq -e -s --arg owner "$EXPECTED_OWNER" \
    '.[0] | (.users | type == "array") and (.users | length == 1) and (.users[0].login == $owner) and (.users[0].kind == "user")' \
    "$WORK/owners.json" >/dev/null || die "$1 is not owned by exactly $EXPECTED_OWNER"
}

# scan_crate <file> <prefix>: rejects anything that could write outside the extraction directory.
scan_crate() {
  local file=$1 prefix=$2 names types kind entry
  # `--quoting-style=escape` prints a newline, a control character or a backslash in a name as a backslash
  # sequence, so every entry is exactly one line and a name that needs escaping is recognisable.
  names=$(LC_ALL=C tar --quoting-style=escape -tzf "$file") || die "$prefix.crate is not a readable gzip tar archive"
  types=$(LC_ALL=C tar --quoting-style=escape -tvzf "$file" | cut -c1) || die "$prefix.crate cannot be listed"
  [ "$(wc -l <<<"$names")" = "$(wc -l <<<"$types")" ] || die "$prefix.crate lists differently in its two passes"
  case $names in
    *\\*) die "$prefix.crate contains a name with a control character or a backslash" ;;
  esac
  while IFS= read -r kind; do
    case $kind in
      - | d) ;;
      *) die "$prefix.crate contains a link or a special file" ;;
    esac
  done <<<"$types"
  while IFS= read -r entry; do
    case $entry in
      /* | .. | ../* | */.. | */../*) die "$prefix.crate contains an unsafe path" ;;
    esac
    case $entry in
      "$prefix"/*) ;;
      *) die "$prefix.crate contains a member outside $prefix/" ;;
    esac
  done <<<"$names"
}

# fetch_crate <name> <version> <dir>: downloads and scans <dir>/<name>-<version>.crate.
fetch_crate() {
  local name=$1 version=$2 dir=$3 file code size
  file="$dir/$name-$version.crate"
  code=$(http_get "$CRATES_IO_STATIC/crates/$name/$name-$version.crate" "$file" --max-filesize "$MAX_CRATE_BYTES")
  [ "$code" = 200 ] || die "the download of $name $version answered $code"
  size=$(wc -c <"$file")
  [ "$size" -le "$MAX_CRATE_BYTES" ] || die "$name-$version.crate is larger than $MAX_CRATE_BYTES bytes"
  scan_crate "$file" "$name-$version"
}

verify_published() {
  local name=$1 version=$2 expected=$3 present dir actual
  valid_name "$name"
  valid_version "$version"
  [[ $expected =~ ^[0-9a-f]{64}$ ]] || die "the expected digest is not a sha256 hex string"
  # Owners first (S-M6): a squatted name is caught before anything is downloaded.
  check_owners "$name"
  present=$(is_published "$name" "$version") || exit 1
  [ "$present" = yes ] || die "$name $version is not on crates.io"
  dir=$(mktemp -d "$WORK/download.XXXXXX")
  fetch_crate "$name" "$version" "$dir"
  actual=$(bash "$SCRIPT_DIR/package-digest.sh" "$dir") || die "the digest of $name-$version.crate could not be computed"
  [ "$actual" = "$name-$version $expected" ] || die "digest mismatch for $name $version: expected $expected, got ${actual#"$name-$version "}"
  echo "$name $version: published crate verified" >&2
}

# --- D38 ---

metadata() {
  if [ -n "$META_FILE" ]; then
    cat "$META_FILE"
  else
    cargo metadata --no-deps --format-version 1 --locked
  fi
}

package_version() {
  local version
  version=$(jq -r --arg n "$2" '[.packages[] | select(.name == $n) | .version] | if length == 1 then .[0] else empty end' <<<"$1") || exit 1
  [ -n "$version" ] || die "the workspace has no single package named $2"
  echo "$version"
}

# The requirement that $2 (a package) has on $3 (a dependency), from the metadata in $1. Empty when there
# is none.
dependency_req() {
  jq -r --arg p "$2" --arg d "$3" \
    '[.packages[] | select(.name == $p) | .dependencies[]? | select(.name == $d and (.kind == null)) | .req] | if length == 1 then .[0] else empty end' <<<"$1" || exit 1
}

# The five packages as "<name> <version> <tag>", in release order (D126): the TUI is last because it
# depends on the agent facade. The two agent crates share one tag, as core and the TUI do.
packages() {
  local meta core client tui agent_core agent req
  meta=$(metadata) || exit 1
  core=$(package_version "$meta" "$CORE") || exit 1
  client=$(package_version "$meta" "$CLIENT") || exit 1
  tui=$(package_version "$meta" "$TUI") || exit 1
  agent_core=$(package_version "$meta" "$AGENT_CORE") || exit 1
  agent=$(package_version "$meta" "$AGENT") || exit 1
  [ "$core" = "$tui" ] || die "$CORE is $core but $TUI is $tui; they release together"
  [ "$agent_core" = "$agent" ] || die "$AGENT_CORE is $agent_core but $AGENT is $agent; they release together"
  # The facade's pin keeps its `=` (D113): a requirement that is not exactly `=<version>` is a defect.
  req=$(dependency_req "$meta" "$AGENT" "$AGENT_CORE") || exit 1
  [ "$req" = "=$agent_core" ] || die "$AGENT requires $AGENT_CORE ${req:-nothing}, not exactly =$agent_core"
  echo "$CORE $core v$core"
  echo "$CLIENT $client $CLIENT-v$client"
  echo "$AGENT_CORE $agent_core $AGENT-v$agent_core"
  echo "$AGENT $agent $AGENT-v$agent"
  echo "$TUI $tui v$tui"
}

# The commit a tag points at, or nothing when there is no such tag. `rev-parse --verify --quiet` exits 1
# for a missing ref; any other failure (a broken repository, an unsafe directory) is an error, not an
# absent tag.
tag_commit() {
  local commit status=0
  commit=$(git -C "$TAG_REPO" rev-parse --quiet --verify "refs/tags/$1^{commit}" 2>/dev/null) || status=$?
  case $status in
    0) echo "$commit" ;;
    1) ;;
    *) die "git failed (exit $status) while looking up tag $1" ;;
  esac
}

# fetch_tags: brings the remote tags in, with a bounded retry. A failure is fatal: a tag that was never
# fetched must not look like a tag that does not exist.
fetch_tags() {
  local attempt
  if [ "$FETCH_TAGS" != yes ]; then
    return 0
  fi
  for ((attempt = 1; attempt <= FETCH_TRIES; attempt++)); do
    if git -C "$TAG_REPO" fetch --quiet --no-recurse-submodules --tags origin 2>/dev/null; then
      return 0
    fi
    if [ "$attempt" -lt "$FETCH_TRIES" ]; then
      sleep "$FETCH_RETRY_SECONDS"
    fi
  done
  die "could not fetch the tags from origin after $FETCH_TRIES tries"
}

# wait_for_tag <tag>: succeeds when the tag is at $GITHUB_SHA. A tag at another commit fails at once; a tag
# that is not there yet is waited for.
wait_for_tag() {
  local tag=$1 attempt commit
  for ((attempt = 1; attempt <= TAG_WAIT_COUNT; attempt++)); do
    fetch_tags
    commit=$(tag_commit "$tag") || exit 1
    if [ "$commit" = "$GITHUB_SHA" ]; then
      return 0
    fi
    if [ -n "$commit" ]; then
      die "tag $tag is at $commit, not at $GITHUB_SHA"
    fi
    if [ "$attempt" -lt "$TAG_WAIT_COUNT" ]; then
      sleep "$TAG_WAIT_SECONDS"
    fi
  done
  die "tag $tag is not visible after $TAG_WAIT_COUNT tries"
}

candidates() {
  local list name version tag present commit found=no chosen=()
  [ -n "${GITHUB_SHA:-}" ] || die "GITHUB_SHA is not set"
  [ -n "${GITHUB_REF_NAME:-}" ] || die "GITHUB_REF_NAME is not set"
  list=$(packages) || exit 1
  # Tags first: a tag that was not fetched yet must not be read as "no tag" and drop a crate (M2).
  fetch_tags
  while read -r name version tag; do
    present=$(is_published "$name" "$version") || exit 1
    commit=$(tag_commit "$tag") || exit 1
    if [ "$present" = no ] || [ "$commit" = "$GITHUB_SHA" ]; then
      wait_for_tag "$tag"
      chosen+=("$name $version $tag")
      if [ "$tag" = "$GITHUB_REF_NAME" ]; then
        found=yes
      fi
    fi
  done <<<"$list"
  [ "$found" = yes ] || die "the triggering tag $GITHUB_REF_NAME does not belong to any candidate"
  printf '%s\n' "${chosen[@]}"
}

# pending: prints skip=true when a package is tagged but its version is not on crates.io yet. release-plz
# treats "on crates.io" as released, so between the tag and the approved publish a release PR would rewrite
# the tagged version's changelog entry. Every package is looked at on its own, with its own tag prefix and
# its own version from `cargo metadata`: core and the TUI share the `v` tags, the client has its own, and
# the two agent crates share `llm-discovery-agent-v` (§M9). A package whose tag does not exist is skipped.
pending() {
  local meta entry crate prefix version tag present skip=false
  meta=$(metadata) || exit 1
  for entry in \
    "$CORE v" \
    "$TUI v" \
    "$CLIENT $CLIENT-v" \
    "$AGENT_CORE $AGENT-v" \
    "$AGENT $AGENT-v"; do
    read -r crate prefix <<<"$entry"
    version=$(package_version "$meta" "$crate") || exit 1
    tag="$prefix$version"
    if [ -z "$(tag_commit "$tag")" ]; then
      continue
    fi
    present=$(is_published "$crate" "$version") || exit 1
    if [ "$present" = no ]; then
      skip=true
      echo "::notice::$tag is tagged but $crate $version is not on crates.io; approve release.yml. If the publish was rejected, see RELEASING.md 'Re-runs and failures'." >&2
    fi
  done
  echo "skip=$skip"
}

# --- Self-test ---

SELF_TEST_PASSED=0
FIX=
WORLD=
OLD_SHA=
NEW_SHA=
SERVER_PID=

cleanup() {
  if [ -n "$SERVER_PID" ]; then
    kill "$SERVER_PID" 2>/dev/null || true
  fi
  if [ -n "$WORK" ]; then
    rm -rf "$WORK"
  fi
}

write_stub_server() {
  cat >"$WORK/stub.py" <<'PY'
import http.server
import os
import sys

root, portfile, logfile = sys.argv[1:4]


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, *args):
        pass

    def do_GET(self):
        rel = self.path.split("?")[0].lstrip("/")
        with open(logfile, "a") as log:
            log.write("/" + rel + "\n")
        base = os.path.realpath(root)
        path = os.path.realpath(os.path.join(root, rel))
        status_file = path + ".status"
        if not path.startswith(base + os.sep):
            code, body = 404, b""
        elif os.path.isfile(status_file):
            code, body = int(open(status_file).read().strip()), b"stub"
        elif os.path.isfile(path):
            code, body = 200, open(path, "rb").read()
        else:
            code, body = 404, b""
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
with open(portfile, "w") as f:
    f.write(str(server.server_address[1]))
server.serve_forever()
PY
}

start_stub_server() {
  local tries port
  WORLD="$WORK/world"
  mkdir -p "$WORLD"
  : >"$WORK/server.log"
  write_stub_server
  timeout 300 python3 "$WORK/stub.py" "$WORLD" "$WORK/port" "$WORK/server.log" &
  SERVER_PID=$!
  for ((tries = 0; tries < 100; tries++)); do
    if [ -s "$WORK/port" ]; then
      break
    fi
    sleep 0.1
  done
  [ -s "$WORK/port" ] || die "the stub server did not start"
  port=$(cat "$WORK/port")
  CRATES_IO_API="http://127.0.0.1:$port"
  CRATES_IO_STATIC="http://127.0.0.1:$port"
}

# build_crate <outfile> <name> <version> <kind>
build_crate() {
  local out=$1 name=$2 version=$3 kind=$4 top src
  top="$name-$version"
  src=$(mktemp -d "$WORK/src.XXXXXX")
  mkdir -p "$src/$top/src"
  printf '[package]\nname = "%s"\nversion = "%s"\n' "$name" "$version" >"$src/$top/Cargo.toml"
  echo 'pub fn f() {}' >"$src/$top/src/lib.rs"
  case $kind in
    plain) tar -czf "$out" -C "$src" "$top" ;;
    tampered)
      echo 'pub fn evil() {}' >>"$src/$top/src/lib.rs"
      tar -czf "$out" -C "$src" "$top"
      ;;
    dotdot)
      echo evil >"$src/escape"
      tar -P -czf "$out" -C "$src" --transform "s,^escape\$,$top/../escape," "$top" escape
      ;;
    symlink)
      ln -s /etc/passwd "$src/$top/link"
      tar -czf "$out" -C "$src" "$top"
      ;;
    hardlink)
      ln "$src/$top/Cargo.toml" "$src/$top/hard"
      tar -czf "$out" -C "$src" "$top"
      ;;
    outside)
      mkdir "$src/other"
      echo x >"$src/other/file"
      tar -czf "$out" -C "$src" "$top" other
      ;;
    absolute)
      echo evil >"$src/abs"
      tar -P -czf "$out" -C "$src" --transform "s,^abs\$,/abs," "$top" abs
      ;;
    newline)
      echo evil >"$src/$top/a"$'\n'"b"
      tar -czf "$out" -C "$src" "$top"
      ;;
    fifo)
      mkfifo "$src/$top/pipe"
      tar -czf "$out" -C "$src" "$top"
      ;;
    not_gzip) tar -cf "$out" -C "$src" "$top" ;;
    garbage) echo "this is not an archive" >"$out" ;;
    big)
      head -c 60000 /dev/urandom >"$src/$top/blob"
      tar -czf "$out" -C "$src" "$top"
      ;;
    *) die "unknown crate kind $kind" ;;
  esac
}

digest_of() {
  local dir
  dir=$(mktemp -d "$WORK/digest.XXXXXX")
  cp "$1" "$dir/"
  bash "$SCRIPT_DIR/package-digest.sh" "$dir" | cut -d' ' -f2
}

# Fixture world helpers.
world_reset() {
  rm -rf "$WORLD"
  mkdir -p "$WORLD/api/v1/crates" "$WORLD/crates"
  : >"$WORK/server.log"
  : >"$URL_LOG"
  git -C "$FIX/repo" tag | while read -r existing; do
    git -C "$FIX/repo" tag -d "$existing" >/dev/null
  done
  write_meta 0.1.2 0.1.0 0.1.2
  # The baseline has the agent pair published and tagged at the old commit, so it is not a candidate and
  # the cases of the first three crates read as they did. The agent cases change this.
  world_publish "$AGENT_CORE" 0.1.0
  world_publish "$AGENT" 0.1.0
  world_tag "$AGENT_TAG" "$OLD_SHA"
  export GITHUB_SHA=$NEW_SHA
  export GITHUB_REF_NAME=v0.1.2
}

# write_meta <core> <client> <tui> [agent-core [agent [facade-req]]]: the workspace metadata. The agent
# versions default to 0.1.0 and the facade's requirement to `=<agent-core version>`, as `cargo metadata`
# prints them.
write_meta() {
  local agent_core=${4:-0.1.0} agent=${5:-${4:-0.1.0}}
  local req=${6:-"=$agent_core"}
  jq -n --arg c "$1" --arg l "$2" --arg t "$3" --arg ac "$agent_core" --arg a "$agent" --arg r "$req" \
    '{packages: [
       {name: "llm-discovery", version: $c},
       {name: "llm-discovery-client", version: $l},
       {name: "llm-discovery-tui", version: $t},
       {name: "llm-discovery-agent-core", version: $ac, dependencies: [
         {name: "llm-discovery", req: "^0.1.2", kind: null},
         {name: "llm-discovery-client", req: "^0.1.0", kind: null}]},
       {name: "llm-discovery-agent", version: $a, dependencies: [
         {name: "llm-discovery-agent-core", req: $r, kind: null},
         {name: "llm-discovery", req: "^0.1.2", kind: "dev"}]}
     ]}' >"$WORK/meta.json"
}

world_owners() {
  local name=$1
  shift
  mkdir -p "$WORLD/api/v1/crates/$name"
  jq -n '{users: [$ARGS.positional[] | {login: ., kind: (if startswith("github:") then "team" else "user" end)}]}' \
    --args "$@" >"$WORLD/api/v1/crates/$name/owners"
}

# world_publish <name> <version> [crate-file]: the version exists, the crate downloads, hassounah owns it.
world_publish() {
  local name=$1 version=$2 crate=${3:-"$FIX/$1-$2.crate"}
  mkdir -p "$WORLD/api/v1/crates/$name" "$WORLD/crates/$name"
  echo "{\"version\":{\"num\":\"$version\",\"yanked\":false}}" >"$WORLD/api/v1/crates/$name/$version"
  cp "$crate" "$WORLD/crates/$name/$name-$version.crate"
  world_owners "$name" hassounah
}

world_tag() {
  git -C "$FIX/repo" tag "$1" "$2"
}

# run_case <label> <ok|fail> <function> [args...]: runs the real function in a subshell with `set -e`.
# Stdout and stderr go to $WORK/out and $WORK/err; every URL fetched must have been on 127.0.0.1.
run_case() {
  local label=$1 expect=$2 rc
  shift 2
  set +e
  (
    set -e
    "$@"
  ) >"$WORK/out" 2>"$WORK/err"
  rc=$?
  set -e
  if [ "$expect" = ok ] && [ "$rc" -ne 0 ]; then
    cat "$WORK/err" >&2
    die "self-test $label: expected success, got exit $rc"
  fi
  if [ "$expect" = fail ] && [ "$rc" -eq 0 ]; then
    die "self-test $label: expected a failure, got success"
  fi
  if grep -qvE '^http://127\.0\.0\.1:[0-9]+/' "$URL_LOG"; then
    die "self-test $label: a URL outside 127.0.0.1 was fetched"
  fi
  SELF_TEST_PASSED=$((SELF_TEST_PASSED + 1))
  echo "ok   $label" >&2
}

expect_out() {
  [ "$(cat "$WORK/out")" = "$1" ] || die "self-test $CASE: unexpected output: $(cat "$WORK/out")"
}

expect_err() {
  grep -qF "$1" "$WORK/err" || die "self-test $CASE: the error should mention '$1', got: $(cat "$WORK/err")"
}

expect_server_saw() {
  grep -qF "$1" "$WORK/server.log" || die "self-test $CASE: the server never saw $1"
}

# The first three crates as candidates, with the agent pair published and tagged at the old commit (the
# baseline world), and all five with the agent pair unpublished and tagged too.
ALL_THREE=$'llm-discovery 0.1.2 v0.1.2\nllm-discovery-client 0.1.0 llm-discovery-client-v0.1.0\nllm-discovery-tui 0.1.2 v0.1.2'
AGENT_TAG=llm-discovery-agent-v0.1.0
AGENT_PAIR=$'llm-discovery-agent-core 0.1.0 llm-discovery-agent-v0.1.0\nllm-discovery-agent 0.1.0 llm-discovery-agent-v0.1.0'
# The release order (D126): core, client, the agent pair, then the TUI.
ALL_FIVE=$'llm-discovery 0.1.2 v0.1.2\nllm-discovery-client 0.1.0 llm-discovery-client-v0.1.0\n'"$AGENT_PAIR"$'\nllm-discovery-tui 0.1.2 v0.1.2'
CASE=

# world_unpublish <name> <version>: the crate is not on crates.io.
world_unpublish() {
  rm -f "$WORLD/api/v1/crates/$1/$2" "$WORLD/crates/$1/$1-$2.crate"
}

# world_agent_unpublished: the agent pair is not on crates.io and its tag does not exist.
world_agent_unpublished() {
  world_unpublish "$AGENT_CORE" 0.1.0
  world_unpublish "$AGENT" 0.1.0
  git -C "$FIX/repo" tag -d "$AGENT_TAG" >/dev/null
}

# world_rest_published: core, client and TUI are published and tagged at the old commit.
world_rest_published() {
  world_publish "$CORE" 0.1.2
  world_publish "$CLIENT" 0.1.0
  world_publish "$TUI" 0.1.2
  world_tag "$tag_core" "$OLD_SHA"
  world_tag "$tag_client" "$OLD_SHA"
}

run_self_test() {
  local cases tag_core=v0.1.2 tag_client=llm-discovery-client-v0.1.0 status path d_core d_client d_tui kind
  for tool in python3 git tar jq curl timeout; do
    command -v "$tool" >/dev/null || die "the self-test needs $tool"
  done
  # The production settings, before the self-test replaces them (cases 18 and 19 check them).
  prod_proto=$CURL_PROTO prod_retry=$CURL_RETRY prod_api=$CRATES_IO_API prod_static=$CRATES_IO_STATIC
  prod_fetch=$FETCH_TAGS prod_max=$MAX_CRATE_BYTES
  CURL_PROTO='=http'
  CURL_RETRY=0
  TAG_WAIT_COUNT=2
  TAG_WAIT_SECONDS=0
  FETCH_TRIES=2
  FETCH_RETRY_SECONDS=0
  FETCH_TAGS=no
  URL_LOG="$WORK/urls.log"
  META_FILE="$WORK/meta.json"
  FIX="$WORK/fixtures"
  TAG_REPO="$FIX/repo"
  mkdir -p "$FIX"
  : >"$URL_LOG"
  start_stub_server

  # A throwaway repository: an old commit and the release commit.
  git init --quiet "$FIX/repo"
  export GIT_AUTHOR_NAME=t GIT_AUTHOR_EMAIL=t@t GIT_COMMITTER_NAME=t GIT_COMMITTER_EMAIL=t@t
  git -C "$FIX/repo" -c commit.gpgsign=false commit --quiet --allow-empty -m old
  OLD_SHA=$(git -C "$FIX/repo" rev-parse HEAD)
  git -C "$FIX/repo" -c commit.gpgsign=false commit --quiet --allow-empty -m release
  NEW_SHA=$(git -C "$FIX/repo" rev-parse HEAD)

  build_crate "$FIX/$CORE-0.1.2.crate" "$CORE" 0.1.2 plain
  build_crate "$FIX/$CLIENT-0.1.0.crate" "$CLIENT" 0.1.0 plain
  build_crate "$FIX/$TUI-0.1.2.crate" "$TUI" 0.1.2 plain
  d_core=$(digest_of "$FIX/$CORE-0.1.2.crate")
  d_client=$(digest_of "$FIX/$CLIENT-0.1.0.crate")
  d_tui=$(digest_of "$FIX/$TUI-0.1.2.crate")
  build_crate "$FIX/$AGENT_CORE-0.1.0.crate" "$AGENT_CORE" 0.1.0 plain
  build_crate "$FIX/$AGENT-0.1.0.crate" "$AGENT" 0.1.0 plain

  CASE="1 first release (5 candidates)"
  world_reset
  world_agent_unpublished
  world_tag "$tag_core" "$NEW_SHA"
  world_tag "$tag_client" "$NEW_SHA"
  world_tag "$AGENT_TAG" "$NEW_SHA"
  run_case "$CASE" ok candidates
  expect_out "$ALL_FIVE"

  CASE="2 partial release (core published)"
  world_reset
  world_publish "$CORE" 0.1.2
  world_tag "$tag_core" "$NEW_SHA"
  world_tag "$tag_client" "$NEW_SHA"
  run_case "$CASE" ok candidates
  expect_out "$ALL_THREE"
  run_case "$CASE (core is published)" ok is_published "$CORE" 0.1.2
  expect_out yes
  run_case "$CASE (client is not)" ok is_published "$CLIENT" 0.1.0
  expect_out no
  run_case "$CASE (core verifies)" ok verify_published "$CORE" 0.1.2 "$d_core"

  CASE="3 TUI-only"
  world_reset
  world_publish "$CORE" 0.1.2
  world_publish "$CLIENT" 0.1.0
  world_tag "$tag_core" "$NEW_SHA"
  world_tag "$tag_client" "$OLD_SHA"
  run_case "$CASE" ok candidates
  expect_out $'llm-discovery 0.1.2 v0.1.2\nllm-discovery-tui 0.1.2 v0.1.2'
  run_case "$CASE (TUI is not published)" ok is_published "$TUI" 0.1.2
  expect_out no

  CASE="4 all published"
  world_reset
  world_publish "$CORE" 0.1.2
  world_publish "$CLIENT" 0.1.0
  world_publish "$TUI" 0.1.2
  world_tag "$tag_core" "$NEW_SHA"
  world_tag "$tag_client" "$OLD_SHA"
  run_case "$CASE" ok candidates
  expect_out $'llm-discovery 0.1.2 v0.1.2\nllm-discovery-tui 0.1.2 v0.1.2'
  run_case "$CASE (core verifies)" ok verify_published "$CORE" 0.1.2 "$d_core"
  run_case "$CASE (client verifies)" ok verify_published "$CLIENT" 0.1.0 "$d_client"
  run_case "$CASE (TUI verifies)" ok verify_published "$TUI" 0.1.2 "$d_tui"

  CASE="5 a tag whose package is already published"
  world_reset
  world_publish "$CORE" 0.1.2
  world_publish "$CLIENT" 0.1.0
  world_publish "$TUI" 0.1.2
  world_tag "$tag_core" "$OLD_SHA"
  world_tag "$tag_client" "$NEW_SHA"
  export GITHUB_REF_NAME=$tag_client
  run_case "$CASE" ok candidates
  expect_out "llm-discovery-client 0.1.0 $tag_client"
  run_case "$CASE (it is verified, not trusted)" ok verify_published "$CLIENT" 0.1.0 "$d_client"

  CASE="6 a foreign crate (digest mismatch)"
  world_reset
  build_crate "$WORK/foreign.crate" "$CORE" 0.1.2 tampered
  world_publish "$CORE" 0.1.2 "$WORK/foreign.crate"
  run_case "$CASE" fail verify_published "$CORE" 0.1.2 "$d_core"
  expect_err "digest mismatch"

  CASE="7 a foreign owner"
  world_reset
  world_publish "$CORE" 0.1.2
  world_owners "$CORE" someone-else
  run_case "$CASE" fail verify_published "$CORE" 0.1.2 "$d_core"
  expect_err "not owned by exactly"

  CASE="8a owners superset (two users)"
  world_reset
  world_publish "$CORE" 0.1.2
  world_owners "$CORE" hassounah someone-else
  run_case "$CASE" fail verify_published "$CORE" 0.1.2 "$d_core"
  expect_err "not owned by exactly"
  CASE="8b owners superset (a github:org:team entry)"
  world_owners "$CORE" hassounah github:org:team
  run_case "$CASE" fail verify_published "$CORE" 0.1.2 "$d_core"
  expect_err "not owned by exactly"
  CASE="8c a team alone, with the right login shape"
  world_owners "$CORE" github:org:team
  run_case "$CASE" fail verify_published "$CORE" 0.1.2 "$d_core"
  expect_err "not owned by exactly"

  CASE="9 an empty owners list"
  world_reset
  world_publish "$CORE" 0.1.2
  world_owners "$CORE"
  run_case "$CASE" fail verify_published "$CORE" 0.1.2 "$d_core"
  expect_err "not owned by exactly"

  for status in 500 429; do
    for path in "api/v1/crates/$CORE/0.1.2" "api/v1/crates/$CORE/owners"; do
      CASE="10 $status on /$path"
      world_reset
      world_publish "$CORE" 0.1.2
      echo "$status" >"$WORLD/$path.status"
      run_case "$CASE (verify-published)" fail verify_published "$CORE" 0.1.2 "$d_core"
      case $path in
        */owners) expect_err "the owners lookup for $CORE answered $status" ;;
        *) expect_err "crates.io answered $status for $CORE 0.1.2" ;;
      esac
    done
    CASE="10 $status on the version lookup (candidates)"
    world_reset
    mkdir -p "$WORLD/api/v1/crates/$CORE"
    echo "$status" >"$WORLD/api/v1/crates/$CORE/0.1.2.status"
    world_tag "$tag_core" "$NEW_SHA"
    world_tag "$tag_client" "$NEW_SHA"
    run_case "$CASE" fail candidates
    expect_err "answered $status"
  done

  CASE="11 version 200 but the .crate is a 404"
  world_reset
  world_publish "$CORE" 0.1.2
  rm "$WORLD/crates/$CORE/$CORE-0.1.2.crate"
  run_case "$CASE" fail verify_published "$CORE" 0.1.2 "$d_core"
  expect_err "download"

  CASE="12 the crate exists, the version is a 404, owners are still checked"
  world_reset
  world_publish "$CORE" 0.1.2
  rm "$WORLD/api/v1/crates/$CORE/0.1.2"
  run_case "$CASE" fail verify_published "$CORE" 0.1.2 "$d_core"
  expect_err "is not on crates.io"
  expect_server_saw "/api/v1/crates/$CORE/owners"

  CASE="13a a tag that exists but not at GITHUB_SHA"
  world_reset
  world_tag "$tag_core" "$OLD_SHA"
  world_tag "$tag_client" "$NEW_SHA"
  run_case "$CASE" fail candidates
  expect_err "not at $NEW_SHA"
  CASE="13b a candidate whose tag never appears"
  world_reset
  world_tag "$tag_core" "$NEW_SHA"
  run_case "$CASE" fail candidates
  expect_err "not visible"

  for kind in dotdot symlink hardlink outside; do
    CASE="14 a .crate with a $kind entry (unsafe)"
    world_reset
    build_crate "$WORK/bad.crate" "$CORE" 0.1.2 "$kind"
    world_publish "$CORE" 0.1.2 "$WORK/bad.crate"
    run_case "$CASE" fail verify_published "$CORE" 0.1.2 "$d_core"
    expect_err "$CORE-0.1.2.crate contains"
  done

  CASE="15a two tags on one SHA, only the client triggers"
  world_reset
  world_tag "$tag_core" "$NEW_SHA"
  world_tag "$tag_client" "$NEW_SHA"
  export GITHUB_REF_NAME=$tag_client
  run_case "$CASE" ok candidates
  expect_out "$ALL_THREE"
  CASE="15b the triggering tag matches no package"
  world_reset
  world_tag "$tag_core" "$NEW_SHA"
  world_tag "$tag_client" "$NEW_SHA"
  world_tag llm-discovery-client-v9.9.9 "$NEW_SHA"
  export GITHUB_REF_NAME=llm-discovery-client-v9.9.9
  run_case "$CASE" fail candidates
  expect_err "triggering tag"

  CASE="16 core and TUI versions differ"
  world_reset
  write_meta 0.1.2 0.1.0 0.1.3
  run_case "$CASE" fail candidates
  expect_err "release together"

  CASE="17 a malformed expected digest"
  world_reset
  world_publish "$CORE" 0.1.2
  run_case "$CASE" fail verify_published "$CORE" 0.1.2 nonsense
  expect_err "sha256 hex"

  for kind in absolute newline fifo not_gzip garbage; do
    CASE="18 a .crate that is $kind"
    world_reset
    build_crate "$WORK/bad.crate" "$CORE" 0.1.2 "$kind"
    world_publish "$CORE" 0.1.2 "$WORK/bad.crate"
    run_case "$CASE" fail verify_published "$CORE" 0.1.2 "$d_core"
    case $kind in
      not_gzip | garbage) expect_err "not a readable gzip tar archive" ;;
      newline) expect_err "a name with a control character or a backslash" ;;
      fifo) expect_err "a link or a special file" ;;
      *) expect_err "$CORE-0.1.2.crate contains" ;;
    esac
  done

  CASE="19 an oversize .crate"
  world_reset
  build_crate "$WORK/big.crate" "$CORE" 0.1.2 big
  world_publish "$CORE" 0.1.2 "$WORK/big.crate"
  MAX_CRATE_BYTES=5000
  run_case "$CASE" fail verify_published "$CORE" 0.1.2 "$d_core"
  expect_err "the download of $CORE 0.1.2 answered 000"
  MAX_CRATE_BYTES=$prod_max

  # A 200 that is not this version, whatever else it says, is not "published" (M1).
  for body in "" "<html>captive portal</html>" '{"version":{"num":"9.9.9","yanked":false}}' '{"version":{"num":"0.1.2"}}' '{}'; do
    CASE="20 a 200 version answer of: ${body:-(empty)}"
    world_reset
    mkdir -p "$WORLD/api/v1/crates/$CORE"
    printf '%s' "$body" >"$WORLD/api/v1/crates/$CORE/0.1.2"
    run_case "$CASE" fail is_published "$CORE" 0.1.2
    expect_err "the body is not that version"
  done
  CASE="20 a yanked version"
  world_reset
  mkdir -p "$WORLD/api/v1/crates/$CORE"
  echo '{"version":{"num":"0.1.2","yanked":true}}' >"$WORLD/api/v1/crates/$CORE/0.1.2"
  run_case "$CASE" fail is_published "$CORE" 0.1.2
  expect_err "is yanked"

  CASE="21 a team owner whose login is the expected one"
  world_reset
  world_publish "$CORE" 0.1.2
  echo '{"users":[{"login":"hassounah","kind":"team"}]}' >"$WORLD/api/v1/crates/$CORE/owners"
  run_case "$CASE" fail verify_published "$CORE" 0.1.2 "$d_core"
  expect_err "not owned by exactly"
  CASE="21 owners that are not an array"
  echo '{"users":{"login":"hassounah","kind":"user"}}' >"$WORLD/api/v1/crates/$CORE/owners"
  run_case "$CASE" fail verify_published "$CORE" 0.1.2 "$d_core"
  expect_err "not owned by exactly"
  CASE="21 owners that are not JSON"
  echo 'oops' >"$WORLD/api/v1/crates/$CORE/owners"
  run_case "$CASE" fail verify_published "$CORE" 0.1.2 "$d_core"
  expect_err "not owned by exactly"
  CASE="21 owners with an empty body"
  : >"$WORLD/api/v1/crates/$CORE/owners"
  run_case "$CASE" fail verify_published "$CORE" 0.1.2 "$d_core"
  expect_err "not owned by exactly"

  # The production settings are https only, and a run with them cannot talk to the http stub.
  CASE="22 the production settings"
  [ "$prod_proto" = '=https' ] || die "self-test $CASE: the production curl protocol is $prod_proto"
  [ "$prod_retry" = 3 ] || die "self-test $CASE: the production retry count is $prod_retry"
  [ "$prod_api" = https://crates.io ] || die "self-test $CASE: the production API is $prod_api"
  [ "$prod_static" = https://static.crates.io ] || die "self-test $CASE: the production static host is $prod_static"
  [ "$prod_fetch" = yes ] || die "self-test $CASE: production does not fetch tags"
  world_reset
  world_publish "$CORE" 0.1.2
  CURL_PROTO=$prod_proto
  run_case "$CASE (an http URL is refused)" fail is_published "$CORE" 0.1.2
  expect_err "answered 000"
  CURL_PROTO='=http'

  CASE="23 the tag fetch fails closed"
  world_reset
  world_tag "$tag_core" "$NEW_SHA"
  world_tag "$tag_client" "$NEW_SHA"
  FETCH_TAGS=yes
  run_case "$CASE" fail candidates
  expect_err "could not fetch the tags"
  FETCH_TAGS=no
  CASE="23 a broken repository is an error, not an absent tag"
  TAG_REPO="$WORK/not-a-repo"
  mkdir -p "$TAG_REPO"
  run_case "$CASE" fail candidates
  expect_err "git failed"
  TAG_REPO="$FIX/repo"

  # Tags are fetched before anything reads them (M2): the published crates' tags exist only on the remote
  # here, and reading before fetching would silently drop core and the TUI from the list.
  CASE="26 tags that exist only on the remote are fetched first"
  world_reset
  rm -rf "$FIX/clone"
  git clone --quiet --no-tags "$FIX/repo" "$FIX/clone"
  world_publish "$CORE" 0.1.2
  world_publish "$TUI" 0.1.2
  world_tag "$tag_core" "$NEW_SHA"
  world_tag "$tag_client" "$NEW_SHA"
  export GITHUB_REF_NAME=$tag_client
  TAG_REPO="$FIX/clone"
  FETCH_TAGS=yes
  run_case "$CASE" ok candidates
  expect_out "$ALL_THREE"
  FETCH_TAGS=no
  TAG_REPO="$FIX/repo"

  CASE="24 a crate name or version that is not plain"
  world_reset
  for pair in "$CORE x/../owners" "$CORE 0.1.2/../../x" "../etc 0.1.2" "$CORE 0.1.2?x=1" "a%2fb 0.1.2" "$CORE 1.2"; do
    # shellcheck disable=SC2086 # the pair is split on purpose
    run_case "$CASE: $pair" fail is_published $pair
    expect_err "not a"
  done
  run_case "$CASE (verify-published)" fail verify_published "$CORE" "0.1.2/x" "$d_core"
  expect_err "not a version"

  CASE="25 die escapes workflow-command characters"
  run_case "$CASE" fail die $'one\ntwo%three\rfour'
  [ "$(wc -l <"$WORK/err")" = 1 ] || die "self-test $CASE: the annotation spans lines"
  expect_err "one%0Atwo%25three%0Dfour"

  # The agent pair (D113): the matrix is hand-picked, not every state of five crates.
  CASE="27a an agent-only tag"
  world_reset
  world_rest_published
  world_agent_unpublished
  world_tag "$AGENT_TAG" "$NEW_SHA"
  export GITHUB_REF_NAME=$AGENT_TAG
  run_case "$CASE" ok candidates
  expect_out "$AGENT_PAIR"

  CASE="27b an agent tag together with a client tag"
  world_reset
  world_rest_published
  git -C "$FIX/repo" tag -d "$tag_client" >/dev/null
  world_unpublish "$CLIENT" 0.1.0
  world_tag "$tag_client" "$NEW_SHA"
  world_agent_unpublished
  world_tag "$AGENT_TAG" "$NEW_SHA"
  export GITHUB_REF_NAME=$tag_client
  run_case "$CASE" ok candidates
  expect_out $'llm-discovery-client 0.1.0 llm-discovery-client-v0.1.0\n'"$AGENT_PAIR"
  export GITHUB_REF_NAME=$AGENT_TAG
  run_case "$CASE (the agent tag triggers it too)" ok candidates
  expect_out $'llm-discovery-client 0.1.0 llm-discovery-client-v0.1.0\n'"$AGENT_PAIR"

  CASE="27c the agent pair is unpublished and untagged while the rest is published"
  world_reset
  world_rest_published
  world_agent_unpublished
  run_case "$CASE" fail candidates
  expect_err "not visible"

  CASE="27d agent-core is published and the facade is not"
  world_reset
  world_rest_published
  world_unpublish "$AGENT" 0.1.0
  git -C "$FIX/repo" tag -d "$AGENT_TAG" >/dev/null
  world_tag "$AGENT_TAG" "$NEW_SHA"
  export GITHUB_REF_NAME=$AGENT_TAG
  run_case "$CASE" ok candidates
  expect_out "$AGENT_PAIR"
  run_case "$CASE (agent-core is published)" ok is_published "$AGENT_CORE" 0.1.0
  expect_out yes
  run_case "$CASE (the facade is not)" ok is_published "$AGENT" 0.1.0
  expect_out no

  CASE="27e unequal agent versions are rejected"
  world_reset
  write_meta 0.1.2 0.1.0 0.1.2 0.1.0 0.1.1
  run_case "$CASE" fail candidates
  expect_err "$AGENT_CORE is 0.1.0 but $AGENT is 0.1.1; they release together"

  CASE="27f a facade pin that is not exact is rejected"
  world_reset
  write_meta 0.1.2 0.1.0 0.1.2 0.1.0 0.1.0 '^0.1.0'
  run_case "$CASE" fail candidates
  expect_err "not exactly =0.1.0"
  CASE="27g a facade pin on another version is rejected"
  write_meta 0.1.2 0.1.0 0.1.2 0.1.0 0.1.0 '=0.1.1'
  run_case "$CASE" fail candidates
  expect_err "not exactly =0.1.0"
  CASE="27h a facade with no requirement on agent-core is rejected"
  jq '(.packages[] | select(.name == "llm-discovery-agent") | .dependencies) = []' "$WORK/meta.json" >"$WORK/meta2.json"
  mv "$WORK/meta2.json" "$WORK/meta.json"
  run_case "$CASE" fail candidates
  expect_err "requires $AGENT_CORE nothing"

  # `pending`: tagged but not yet on crates.io means the release PR waits.
  CASE="28a pending: nothing tagged and unpublished"
  world_reset
  run_case "$CASE" ok pending
  expect_out "skip=false"
  CASE="28b pending: core tagged and unpublished"
  world_reset
  world_tag "$tag_core" "$NEW_SHA"
  run_case "$CASE" ok pending
  expect_out "skip=true"
  expect_err "is tagged but $CORE 0.1.2 is not on crates.io"
  CASE="28c pending: the agent pair tagged and both unpublished"
  world_reset
  world_unpublish "$AGENT_CORE" 0.1.0
  world_unpublish "$AGENT" 0.1.0
  run_case "$CASE" ok pending
  expect_out "skip=true"
  CASE="28d pending: agent-core published, the facade not"
  world_reset
  world_unpublish "$AGENT" 0.1.0
  run_case "$CASE" ok pending
  expect_out "skip=true"
  expect_err "$AGENT 0.1.0 is not on crates.io"
  CASE="28e pending: the facade published, agent-core not"
  world_reset
  world_unpublish "$AGENT_CORE" 0.1.0
  run_case "$CASE" ok pending
  expect_out "skip=true"
  expect_err "$AGENT_CORE 0.1.0 is not on crates.io"
  CASE="28f pending: both agent crates published"
  world_reset
  run_case "$CASE" ok pending
  expect_out "skip=false"
  CASE="28g pending: a 500 from the lookup fails"
  world_reset
  echo 500 >"$WORLD/api/v1/crates/$AGENT_CORE/0.1.0.status"
  run_case "$CASE" fail pending
  expect_err "crates.io answered 500 for $AGENT_CORE 0.1.0"
  CASE="28h pending: an unpublished version with no tag does not wait"
  world_reset
  world_unpublish "$AGENT_CORE" 0.1.0
  world_unpublish "$AGENT" 0.1.0
  git -C "$FIX/repo" tag -d "$AGENT_TAG" >/dev/null
  run_case "$CASE" ok pending
  expect_out "skip=false"

  # The ambient variables that can redirect a tool are all in the list, and clearing removes them (L9).
  CASE="29 every variable that can redirect a tool is cleared"
  for name in GIT_CONFIG_PARAMETERS GIT_SSH_COMMAND GIT_EXEC_PATH GIT_CONFIG_NOSYSTEM TAR_OPTIONS GZIP CARGO_HOME RUSTUP_TOOLCHAIN; do
    printf '%s\n' "${AMBIENT_VARS[@]}" | grep -qx "$name" || die "self-test $CASE: $name is not cleared"
  done
  for name in "${AMBIENT_VARS[@]}"; do
    export "$name=planted"
  done
  clear_ambient
  for name in "${AMBIENT_VARS[@]}"; do
    [ -z "${!name+set}" ] || die "self-test $CASE: $name is still set"
  done
  SELF_TEST_PASSED=$((SELF_TEST_PASSED + 1))

  cases=$SELF_TEST_PASSED
  echo "self-test: $cases checks passed" >&2
}

usage() {
  echo "usage: release-set.sh candidates | pending | is-published <name> <version> | verify-published <name> <version> <digest> | --self-test" >&2
  exit 2
}

main() {
  WORK=$(mktemp -d)
  trap cleanup EXIT
  case ${1:-} in
    candidates)
      [ $# -eq 1 ] || usage
      candidates
      ;;
    pending)
      [ $# -eq 1 ] || usage
      pending
      ;;
    is-published)
      [ $# -eq 3 ] || usage
      is_published "$2" "$3"
      ;;
    verify-published)
      [ $# -eq 4 ] || usage
      verify_published "$2" "$3" "$4"
      ;;
    --self-test)
      [ $# -eq 1 ] || usage
      run_self_test
      ;;
    *) usage ;;
  esac
}

main "$@"
