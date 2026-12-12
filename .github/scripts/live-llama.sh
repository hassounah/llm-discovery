#!/usr/bin/env bash
# A pinned llama-server and a tiny pinned model for the nightly live suite (D63, T18).
#
#   live-llama.sh fetch <cache-dir>
#       Makes sure <cache-dir> holds exactly the two pinned files, with the pinned sha256. Whatever is there
#       (a restored cache included) is checked first and replaced if it does not match; a download that does
#       not match fails.
#   live-llama.sh start <cache-dir> <work-dir>
#       Unpacks the server into <work-dir> and starts two servers on 127.0.0.1: chat on 18081 and
#       embeddings on 18082, from the same tiny model. Waits for both to answer /health.
#   live-llama.sh stop <work-dir>
#       Stops them.
#
# It needs no token and sends none. It never uses `set -x`.
set -euo pipefail

# The release binary (ggml-org/llama.cpp) and the model (ggml-org/models on Hugging Face, at a commit).
LLAMA_TAG=b13171
LLAMA_ASSET=llama-b13171-bin-ubuntu-x64.tar.gz
LLAMA_SHA256=9dfd06783e12d2d03db426fa77497f380acea847b8b3ce1c24b9d6b11b401e9b
LLAMA_URL="https://github.com/ggml-org/llama.cpp/releases/download/$LLAMA_TAG/$LLAMA_ASSET"
MODEL_REV=499bc8821c6b12b4e53c5bffcb21ec206f212d81
MODEL_FILE=stories260K.gguf
MODEL_SHA256=270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d
MODEL_URL="https://huggingface.co/ggml-org/models/resolve/$MODEL_REV/tinyllamas/$MODEL_FILE"

CHAT_PORT=18081
EMBED_PORT=18082

die() {
  echo "::error::$*" >&2
  exit 1
}

# sha_ok <file> <sha256>
sha_ok() {
  [ -f "$1" ] && [ "$(sha256sum "$1" | cut -d' ' -f1)" = "$2" ]
}

# ensure <dir> <file> <url> <sha256>
ensure() {
  local dir=$1 file=$2 url=$3 sha=$4
  if sha_ok "$dir/$file" "$sha"; then
    echo "$file: sha256 verified"
    return 0
  fi
  rm -f "$dir/$file"
  curl -sS --proto '=https' --tlsv1.2 --max-time 300 --retry 3 -L -o "$dir/$file" "$url" || die "could not download $file"
  sha_ok "$dir/$file" "$sha" || die "$file does not match its pinned sha256"
  echo "$file: downloaded and verified"
}

fetch() {
  local dir=$1
  mkdir -p "$dir"
  # The directory holds only the two pinned files: anything else a restored cache brought is removed.
  find "$dir" -mindepth 1 -maxdepth 1 ! -name "$LLAMA_ASSET" ! -name "$MODEL_FILE" -exec rm -rf {} +
  ensure "$dir" "$LLAMA_ASSET" "$LLAMA_URL" "$LLAMA_SHA256"
  ensure "$dir" "$MODEL_FILE" "$MODEL_URL" "$MODEL_SHA256"
}

# wait_for <port>
wait_for() {
  for _ in $(seq 1 60); do
    if curl -sS --max-time 2 "http://127.0.0.1:$1/health" 2>/dev/null | grep -q '"ok"'; then
      return 0
    fi
    sleep 1
  done
  return 1
}

start() {
  local dir=$1 work=$2 server
  # Checked again here: the files are what runs.
  sha_ok "$dir/$LLAMA_ASSET" "$LLAMA_SHA256" || die "$LLAMA_ASSET does not match its pinned sha256"
  sha_ok "$dir/$MODEL_FILE" "$MODEL_SHA256" || die "$MODEL_FILE does not match its pinned sha256"
  rm -rf "$work"
  mkdir -p "$work"
  tar -xzf "$dir/$LLAMA_ASSET" -C "$work"
  server=$(find "$work" -name llama-server -type f | head -n 1)
  [ -n "$server" ] || die "llama-server is not in $LLAMA_ASSET"
  export LD_LIBRARY_PATH
  LD_LIBRARY_PATH=$(dirname "$server")
  # `--jinja` turns tools on. Both servers run from the one tiny model; the second pools embeddings.
  "$server" -m "$dir/$MODEL_FILE" --host 127.0.0.1 --port "$CHAT_PORT" --jinja -c 512 >"$work/chat.log" 2>&1 &
  echo $! >"$work/chat.pid"
  "$server" -m "$dir/$MODEL_FILE" --host 127.0.0.1 --port "$EMBED_PORT" --embeddings --pooling mean -c 512 >"$work/embed.log" 2>&1 &
  echo $! >"$work/embed.pid"
  wait_for "$CHAT_PORT" || { tail -n 20 "$work/chat.log" >&2; die "the chat server did not become healthy"; }
  wait_for "$EMBED_PORT" || { tail -n 20 "$work/embed.log" >&2; die "the embedding server did not become healthy"; }
  echo "llama-server $LLAMA_TAG is up on ports $CHAT_PORT and $EMBED_PORT"
}

stop() {
  local work=$1 name
  for name in chat embed; do
    if [ -f "$work/$name.pid" ]; then
      kill "$(cat "$work/$name.pid")" 2>/dev/null || true
    fi
  done
}

usage() {
  echo "usage: live-llama.sh fetch <cache-dir> | start <cache-dir> <work-dir> | stop <work-dir>" >&2
  exit 2
}

case ${1:-} in
  fetch)
    [ $# -eq 2 ] || usage
    fetch "$2"
    ;;
  start)
    [ $# -eq 3 ] || usage
    start "$2" "$3"
    ;;
  stop)
    [ $# -eq 2 ] || usage
    stop "$2"
    ;;
  *) usage ;;
esac
