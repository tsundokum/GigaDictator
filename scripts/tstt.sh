#!/bin/sh
set -eu
src=$1
rev=${src##*-}
hash=bc0f64260a8d3edf7e8d8e89b8edf8c311a09602a5b7cb73307d8fcd18e685f0
mkdir -p .deps
archive=$src.tar.gz
if ! printf '%s  %s\n' "$hash" "$archive" | sha256sum --check --status 2>/dev/null; then
    tmp=$(mktemp .deps/tstt.XXXXXX)
    trap 'rm -f "$tmp"' EXIT
    curl -fSL --retry 3 --proto '=https' --proto-redir '=https' \
        "https://codeload.github.com/spelabs-ai/tstt/tar.gz/$rev" -o "$tmp"
    printf '%s  %s\n' "$hash" "$tmp" | sha256sum --check
    mv "$tmp" "$archive"
fi
tar -xzf "$archive" -C .deps
