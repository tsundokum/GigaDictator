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

if [ "$#" -gt 0 ]; then
    # S24. Accidentally reuse a partial transcript after the speaker resumes.
    weights=$1
    src=$2
    shift 2
    sed '/if (!quiet_frames) d->ready = false;/d' decoder_whisper.c > "$tmp/stale.c"
    "${CC:-cc}" -std=c11 -I. -I"$src/include" -I"$src/ggml/include" \
        $(pkg-config --cflags glib-2.0) "$tmp/stale.c" .build/tests/recognition.o \
        .build/speech.o "$@" -lstdc++ -lm -pthread $(pkg-config --libs glib-2.0) -o "$tmp/stale"
    if .build/offline "$tmp/stale" "$weights" > "$tmp/log" 2>&1; then
        echo "A stale Whisper result passed!" >&2
        exit 1
    fi
    grep -q 'assertion failed (resumed ==' "$tmp/log" || { cat "$tmp/log"; exit 1; }
    echo "Expected failure on resumed speech in disposable Whisper build (S24)"
    sh tests/model.sh "$weights" Whisper .build/recognition-whisper
fi
