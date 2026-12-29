#!/bin/sh
set -eu
base=https://huggingface.co/eschmidbauer/GigaAM-v4-c/resolve/059e50d16c301048fc3a113d530942824a12c170
dir=${XDG_DATA_HOME:-"$HOME/.local/share"}/gigadictator
case ${1:-fp16} in
  fp16) name=gigaam-v4-rnnt.gigaam; hash=a5376cd78124f01cb578939db07444cc4d912219dbce3e4b73e466678816e18c ;;
  int8) name=gigaam-v4-rnnt-int8.gigaam; hash=805ce4e333f58ef478a316ff4967ff97aed418a69a48b58ccbeece45b379d830 ;;
  *) echo "Expected fp16 or int8" >&2; exit 2 ;;
esac
mkdir -p "$dir"
cd "$dir"
if ! printf '%s  %s\n' "$hash" "$name" | sha256sum --check --status 2>/dev/null; then
    tmp=$(mktemp .model.XXXXXX)
    trap 'rm -f "$tmp"' EXIT
    curl -fSL --retry 3 --proto '=https' --proto-redir '=https' "$base/$name" -o "$tmp"
    printf '%s  %s\n' "$hash" "$tmp" | sha256sum --check
    mv "$tmp" "$name"
fi
echo "Verified $dir/$name"
