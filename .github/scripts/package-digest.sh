#!/usr/bin/env bash
# Prints one line per package in target/package: "<name> <digest>".
#
# The digest covers the path and the content of every file inside the .crate, not the bytes of the
# tarball, so it does not change with tar timestamps, ownership or gzip details. The release workflow
# compares it between the `digest` job and the `verify` and `publish` jobs, and CI proves it is stable (see the `package`
# job). Set DIGEST_VERBOSE=1 to print every file's hash to stderr when a digest needs explaining.
set -euo pipefail

dir="${1:-target/package}"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

shopt -s nullglob
crates=("$dir"/*.crate)
if [ "${#crates[@]}" -eq 0 ]; then
  echo "no .crate files in $dir" >&2
  exit 1
fi

for crate in "${crates[@]}"; do
  name=$(basename "$crate" .crate)
  mkdir "$tmp/$name"
  tar -xzf "$crate" -C "$tmp/$name"
  listing=$(cd "$tmp/$name" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum)
  if [ -n "${DIGEST_VERBOSE:-}" ]; then
    echo "$listing" >&2
  fi
  digest=$(printf '%s\n' "$listing" | sha256sum | cut -d' ' -f1)
  echo "$name $digest"
done | LC_ALL=C sort
