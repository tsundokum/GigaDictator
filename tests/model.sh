#!/bin/sh
set -eu
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
test -r "$1" || { echo "Missing weights. Run make model." >&2; exit 1; }
engine=$2
check=$3
for failure in missing corrupt; do
    if [ "$failure" = corrupt ]; then printf damaged > "$dir/model"; fi
    if .build/offline "$check" "$dir/model" > "$dir/log" 2>&1; then exit 1; fi
    grep -q 'make model' "$dir/log"
    if [ "$engine" = Whisper ]; then grep -q 'make model MODEL=whisper' "$dir/log"; fi
done
.build/offline "$check" "$1" 2> "$dir/log" || { cat "$dir/log"; exit 1; }
test "$(grep -Fc "$engine CPU ready" "$dir/log")" -eq 1
