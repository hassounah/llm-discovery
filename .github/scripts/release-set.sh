#!/usr/bin/env bash
# The release set: which packages a release run covers, and whether crates.io holds what we think it does.
# Design: D38 (candidate list), D61 (published crates are verified, never trusted), TRD section 9.3.
#
#   release-set.sh candidates
#       Prints "<name> <version> <tag>" per candidate, in the order core, client, TUI. A candidate is a
#       package whose version is not on crates.io, or whose own tag points at $GITHUB_SHA. Each candidate's
#       tag must be at $GITHUB_SHA (a bounded wait covers tags that are not visible yet), core and TUI must
#       have the same version, and the package of the triggering tag ($GITHUB_REF_NAME) must be a candidate.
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

# --- Production configuration (overridden only by the self-test) ---
CRATES_IO_API=https://crates.io
CRATES_IO_STATIC=https://static.crates.io
CURL_PROTO='=https'
CURL_RETRY=3
TAG_REPO=.
TAG_WAIT_COUNT=6
TAG_WAIT_SECONDS=10
FETCH_TAGS=yes
# Empty means `cargo metadata`; the self-test points it at a fixture.
META_FILE=
# The self-test records every URL it fetches here.
URL_LOG=
WORK=

die() {
  echo "::error::$*" >&2
  exit 1
}

# --- HTTP ---

# http_get <url> <outfile> [curl args...]: prints the HTTP status. A transfer failure prints 000.
http_get() {
  local url=$1 out=$2 code
  shift 2
  if [ -n "$URL_LOG" ]; then
    echo "$url" >>"$URL_LOG"
  fi
  code=$(curl --silent --show-error --proto "$CURL_PROTO" --max-time 30 --retry "$CURL_RETRY" \
    --user-agent "$USER_AGENT" --output "$out" --write-out '%{http_code}' "$@" "$url") || code=000
  echo "$code"
}

# is_published <name> <version>: prints yes or no; any other answer fails.
is_published() {
  local code
  code=$(http_get "$CRATES_IO_API/api/v1/crates/$1/$2" "$WORK/version.json")
  case $code in
    200) echo yes ;;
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
  jq -e --arg owner "$EXPECTED_OWNER" \
    '(.users | type == "array") and (.users | length == 1) and (.users[0].login == $owner) and (.users[0].kind == "user")' \
    "$WORK/owners.json" >/dev/null || die "$1 is not owned by exactly $EXPECTED_OWNER"
}

# scan_crate <file> <prefix>: rejects anything that could write outside the extraction directory.
scan_crate() {
  local file=$1 prefix=$2 names types kind entry
  names=$(tar -tzf "$file") || die "$prefix.crate is not a readable gzip tar archive"
  types=$(tar -tvzf "$file" | cut -c1) || die "$prefix.crate cannot be listed"
  [ "$(wc -l <<<"$names")" = "$(wc -l <<<"$types")" ] || die "$prefix.crate has an entry name that spans lines"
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

# The three packages as "<name> <version> <tag>", in release order.
packages() {
  local meta core client tui
  meta=$(metadata) || exit 1
  core=$(package_version "$meta" "$CORE") || exit 1
  client=$(package_version "$meta" "$CLIENT") || exit 1
  tui=$(package_version "$meta" "$TUI") || exit 1
  [ "$core" = "$tui" ] || die "$CORE is $core but $TUI is $tui; they release together"
  echo "$CORE $core v$core"
  echo "$CLIENT $client $CLIENT-v$client"
  echo "$TUI $tui v$tui"
}

# The commit a tag points at, or nothing.
tag_commit() {
  git -C "$TAG_REPO" rev-parse --quiet --verify "refs/tags/$1^{commit}" 2>/dev/null || true
}

# wait_for_tag <tag>: succeeds when the tag is at $GITHUB_SHA. A tag at another commit fails at once; a tag
# that is not there yet is waited for.
wait_for_tag() {
  local tag=$1 attempt commit
  for ((attempt = 1; attempt <= TAG_WAIT_COUNT; attempt++)); do
    if [ "$FETCH_TAGS" = yes ]; then
      git -C "$TAG_REPO" fetch --quiet --no-recurse-submodules --tags origin 2>/dev/null || true
    fi
    commit=$(tag_commit "$tag")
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
  while read -r name version tag; do
    present=$(is_published "$name" "$version") || exit 1
    commit=$(tag_commit "$tag")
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
  export GITHUB_SHA=$NEW_SHA
  export GITHUB_REF_NAME=v0.1.2
}

write_meta() {
  jq -n --arg c "$1" --arg l "$2" --arg t "$3" \
    '{packages: [{name: "llm-discovery", version: $c}, {name: "llm-discovery-client", version: $l}, {name: "llm-discovery-tui", version: $t}]}' \
    >"$WORK/meta.json"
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
  echo "{\"version\":{\"num\":\"$version\"}}" >"$WORLD/api/v1/crates/$name/$version"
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

ALL_THREE=$'llm-discovery 0.1.2 v0.1.2\nllm-discovery-client 0.1.0 llm-discovery-client-v0.1.0\nllm-discovery-tui 0.1.2 v0.1.2'
CASE=

run_self_test() {
  local cases tag_core=v0.1.2 tag_client=llm-discovery-client-v0.1.0 status path d_core d_client d_tui kind
  for tool in python3 git tar jq curl timeout; do
    command -v "$tool" >/dev/null || die "the self-test needs $tool"
  done
  CURL_PROTO='=http'
  CURL_RETRY=0
  TAG_WAIT_COUNT=2
  TAG_WAIT_SECONDS=0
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

  CASE="1 first release (3 candidates)"
  world_reset
  world_tag "$tag_core" "$NEW_SHA"
  world_tag "$tag_client" "$NEW_SHA"
  run_case "$CASE" ok candidates
  expect_out "$ALL_THREE"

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

  cases=$SELF_TEST_PASSED
  echo "self-test: $cases checks passed" >&2
}

usage() {
  echo "usage: release-set.sh candidates | is-published <name> <version> | verify-published <name> <version> <digest> | --self-test" >&2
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
