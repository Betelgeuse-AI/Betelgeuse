#!/bin/sh
# Betelgeuse installer entry point. The maintained installer lives in
# scripts/release/install.sh; this shim delegates to it (locally or from the
# latest GitHub release) so both URLs keep working.
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
if [ -f "$here/release/install.sh" ]; then
    exec sh "$here/release/install.sh" "$@"
fi
tmp=$(mktemp -d "${TMPDIR:-/tmp}/betelgeuse-install.XXXXXX")
trap 'rm -rf "$tmp"' EXIT HUP INT TERM
curl -fsSL --connect-timeout 15 --max-time 120 \
    https://github.com/Betelgeuse-AI/Betelgeuse/releases/latest/download/install.sh \
    -o "$tmp/install.sh"
exec sh "$tmp/install.sh" "$@"
