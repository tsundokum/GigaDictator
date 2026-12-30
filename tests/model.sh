#!/bin/sh
set -eu
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
test -r "$1" || { echo "Missing weights. Run make model." >&2; exit 1; }
check=${2:-.build/recognition}
for failure in missing corrupt; do
    if [ "$failure" = corrupt ]; then printf damaged > "$dir/model"; fi
    if .build/offline "$check" "$dir/model" > "$dir/log" 2>&1; then exit 1; fi
    grep -q 'make model' "$dir/log"
done
.build/offline "$check" "$1" 2> "$dir/log" || { cat "$dir/log"; exit 1; }
test "$(grep -c 'CPU ready' "$dir/log")" -eq 1
if [ "${MODEL:-fp16}" = parakeet ]; then
    grep -Fxq 'Parakeet v3 INT8 CPU ready (6 threads, 256c88e0)' "$dir/log" || { cat "$dir/log"; exit 1; }
else
    grep -Fq 'GigaAM-v4 CPU ready' "$dir/log"
fi
