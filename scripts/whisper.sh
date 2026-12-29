#!/bin/sh
# Fetch the pinned upstream source once, then build only its CPU libraries.
set -eu
version=1.9.6
hash=7ab15dc88022d2425ad94dcffd8abbf1b6d7018089b4e48d6b40780738e0b445
mkdir -p .deps
cd .deps
src=whisper.cpp-$version
archive=$src.tar.gz
if ! printf '%s  %s\n' "$hash" "$archive" | sha256sum --check --status 2>/dev/null; then
    tmp=$(mktemp .whisper.XXXXXX)
    trap 'rm -f "$tmp"' EXIT
    curl -fSL --retry 3 --proto '=https' --proto-redir '=https' \
        "https://codeload.github.com/ggml-org/whisper.cpp/tar.gz/refs/tags/v$version" -o "$tmp"
    printf '%s  %s\n' "$hash" "$tmp" | sha256sum --check
    mv "$tmp" "$archive"
fi
tar -xzf "$archive"
cmake -S "$src" -B whisper-cpu -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
    -DWHISPER_BUILD_TESTS=OFF -DWHISPER_BUILD_EXAMPLES=OFF -DWHISPER_BUILD_SERVER=OFF \
    -DGGML_CUDA=OFF -DGGML_OPENMP=OFF -DGGML_CCACHE=OFF \
    -DCMAKE_ARCHIVE_OUTPUT_DIRECTORY="$PWD/whisper-cpu/lib"
cmake --build whisper-cpu --target whisper --parallel "${JOBS:-4}"
