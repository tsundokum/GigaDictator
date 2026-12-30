#!/bin/bash
set -euo pipefail
# Run ONLY through the isolated Make target.
: "${ISOLATED_X11:?use make test-x11}"
bin=$PWD/$1
mode=${2:-normal}
weights=${3:-}
dir=$(mktemp -d)
export XDG_CONFIG_HOME="$dir/config" XDG_SESSION_TYPE=x11 ALSA_CONFIG_PATH="$dir/alsa"
mkdir -p "$XDG_CONFIG_HOME/gigadictator"
cfg="$XDG_CONFIG_HOME/gigadictator/config"
cleanup() {
    if [ "$?" != 0 ]; then cat "$dir/log" "$dir/read" >&2 || :; fi
    for pid in $(jobs -pr); do kill "$pid" 2>/dev/null || :; done
    rm -rf "$dir"
}
trap cleanup EXIT
cat > "$ALSA_CONFIG_PATH" <<CONF
pcm.!default { type file slave.pcm { type null } file "/dev/null"
  infile "$dir/audio" format "raw" }
CONF
# Exactly the configured number of seconds. The ALSA null slave runs unpaced.
fixture() {
    cat "$1" > "$dir/audio"
    truncate -s "$((32000 * $2))" "$dir/audio"
}
wait_for() {
    for _ in {1..500}; do
        if "$@"; then return; fi
        sleep .01
    done
    echo "Timed out: $*" >&2; return 1
}
start() {
    if [[ -n $weights ]]; then
        if [[ ${MODEL:-} == parakeet && -z ${daemon:-} ]]; then
            # S27. First launch uses the default data directory, then an override.
            export XDG_DATA_HOME="$(dirname "$(dirname "$weights")")"
        else
            printf "\nmodel_path = %s\n" "$weights" >> "$cfg"
        fi
    fi
    if [[ $mode == privacy ]]; then
        strace -D -f -e trace=open,openat,creat,socket -o "$dir/trace" .build/offline "$bin" > "$dir/log" 2>&1 &
    else
        .build/offline "$bin" > "$dir/log" 2>&1 &
    fi
    daemon=$!
    wait_for grep -q 'ready (X11)' "$dir/log"
}
stop() {
    kill "$daemon"; wait "$daemon"
    if [[ $mode == privacy ]]; then
        grep -qF "$weights" "$dir/trace"
        if [[ ${MODEL:-} == parakeet ]]; then
            count 'Parakeet v3 INT8 CPU ready (6 threads, 256c88e0)' 1
            if grep -Eq '\.gigaam|/dev/(nvidia|dri/)|lib(cuda|python|onnxruntime)' "$dir/trace"; then
                echo 'S27: unexpected runtime or weights' >&2; exit 1
            fi
        fi
        if grep -E "O_WRONLY|O_RDWR|O_CREAT|creat\(" "$dir/trace" | grep -v /dev/null; then
            echo "Unexpected writable descriptor" >&2; exit 1
        fi
    fi
    if grep -Eq 'Сегодня|Hello world|fake transcript' "$dir/log"; then
        echo 'Transcript leaked to logs' >&2; exit 1
    fi
}
count() { test "$(grep -c "$1" "$dir/log" || :)" -eq "$2"; }
record() {
    local n
    n=$(grep -c 'capture limit' "$dir/log" || :)
    xdotool keydown "$1"
    wait_for count 'capture limit' "$((n+1))"
    sleep .16
    xdotool keyup "$1"
}
readclip() { xclip -selection "$1" -o -target "${2:-UTF8_STRING}" 2>/dev/null; }
equals() { test "$(readclip "$1")" = "$2"; }
put() { printf %s "$2" | xclip -selection "$1"; }
.build/receiver > "$dir/read" &
receiver=$!
wait_for grep -q ready "$dir/read"
phrase='Сегодня хорошая погода.'
if [[ $1 == *fake* ]]; then phrase='fake transcript'; fi
text="$phrase "
put clipboard previous
if [[ $1 == *fake* ]]; then fixture tests/fixtures/ru.pcm 300; else echo max_duration=10 > "$cfg"; fixture tests/fixtures/ru.pcm 10; fi
start
if timeout 10 "$bin" > "$dir/conflict" 2>&1; then exit 1; fi
grep -q 'already grabbed' "$dir/conflict"
xdotool keydown F1
wait_for count 'capture limit' 1
sleep .16
equals clipboard previous
xdotool keyup F1
wait_for equals clipboard "$text"
wait_for equals primary "$text"
put clipboard old
record shift+F1
wait_for count "paste complete" 1
test "$(sed -n '2s/^[0-9]* //p' "$dir/read")" = "$text"
equals clipboard old
stop

printf 'speech2text_key = XF86Launch6\nspeech2text_paste_key = XF86Launch7\nnotify = false\nmax_duration = 10\n' > "$cfg"
start
put clipboard untouched
fixture /dev/null 10
record XF86Launch6
wait_for count canceled 1
equals clipboard untouched
fixture tests/fixtures/ru.pcm 10
record XF86Launch6
wait_for equals clipboard "$text"
put primary separate
head -c 2097152 /dev/urandom > "$dir/data"
xclip -selection clipboard -target application/octet-stream < "$dir/data"
record XF86Launch7

wait_for count 'paste complete' 1
test "$(sed -n '3s/^[0-9]* //p' "$dir/read")" = "$text"
readclip clipboard application/octet-stream | cmp - "$dir/data"
equals primary separate
.build/owner UTF8_STRING application/vnd.portal.filetransfer > "$dir/owned" &
wait_for grep -q ready "$dir/owned"
record XF86Launch7
wait_for count 'SIGUSR1' 1
equals clipboard 'original Ж'
kill -USR1 "$daemon"
wait_for equals clipboard "$text"
test "$(wc -l < "$dir/read")" = 3
stop
if [[ $1 == *fake* ]]; then
    export TEST_GATE="$dir/block"
    touch "$TEST_GATE"
    start
    for n in {1..7}; do record XF86Launch7; done
    record XF86Launch6
    xdotool key XF86Launch7
    wait_for count 'queue full' 1
    count 'capture limit' 8
    rm "$TEST_GATE"
    wait_for equals clipboard 'result 8 '
    for n in {1..7}; do printf 'result %d \n' "$n"; done > "$dir/expected"
    tail -n +4 "$dir/read" | cut -d' ' -f2- | cmp - "$dir/expected"
    stop
fi

source tests/regressions.sh
