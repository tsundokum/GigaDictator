#!/bin/sh
# In a disposable build, leave the success status intact but omit restoration.
set -eu
ulimit -c 0
tmp=$(mktemp -d .build/fault.XXXXXX)
trap 'rm -rf "$tmp"' EXIT
sed 's/!b->restore(i)/false/' clipboard/clipboard.c > "$tmp/broken.c"
"${CC:-cc}" -Iclipboard $(pkg-config --cflags gio-2.0) "$tmp/broken.c" \
    .build/tests/test_clipboard.o .build/clipboard/x11.o \
    -lXt -lXtst -lXRes -lX11 $(pkg-config --libs gio-2.0) -o "$tmp/broken"
if "$tmp/broken" > "$tmp/log" 2>&1; then
    echo "A broken clipboard passed!" >&2
    exit 1
fi
echo "Expected fault in disposable clipboard build:"
grep -m1 'restores == 2.*0 == 2' "$tmp/log" || { cat "$tmp/log"; exit 1; }
.build/clipboard-test
