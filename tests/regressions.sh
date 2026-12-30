# S13-S20 and S29. Sourced only by desktop.sh inside Xvfb.
unset TEST_GATE
printf 'notify=false\nmax_duration=10\n' > "$cfg"
fixture tests/fixtures/ru.pcm 10
put clipboard previous
put primary separate
start
published() { readclip clipboard TARGETS | grep -Fxq TEXT; }
slow_editor() {
    kill -STOP "$receiver"
    trap 'kill -CONT "$receiver" 2>/dev/null || true' ERR
    record shift+F1
    wait_for published
    sleep .05
    equals clipboard "$text"
}
slow_editor
sleep .45
kill -CONT "$receiver"
trap - ERR
wait_for count 'paste complete' 1
test "$(tail -1 "$dir/read" | cut -d' ' -f2-)" = "$text"
equals clipboard previous
equals primary separate

# The same background read must not confirm a transfer on its own.
slow_editor
wait_for count 'Paste unconfirmed' 1
kill -KILL "$receiver"
wait "$receiver" 2>/dev/null || :
trap - ERR
equals clipboard previous
equals primary separate
kill -USR1 "$daemon"
wait_for equals clipboard "$text"
if [[ $mode == privacy ]]; then
    for gap in silent noisy; do
        {
            cat tests/fixtures/ru.pcm
            if [[ $gap == silent ]]; then head -c 96000 /dev/zero; else .build/gap; fi
            cat tests/fixtures/ru.pcm
        } > "$dir/input"
        fixture "$dir/input" 10
        put clipboard previous
        record F1
        wait_for equals clipboard "$phrase $phrase "
    done
fi
stop

fixture tests/fixtures/ru.pcm 10
# S29. Verify receipt independently of the daemon's confirmation.
.build/receiver --separate > "$dir/split-read" &
receiver=$!
wait_for grep -q ready "$dir/split-read"
put clipboard previous
put primary separate
start
record shift+F1
wait_for grep -q '^[0-9]' "$dir/split-read"
test "$(sed -n '2s/^[0-9]* //p' "$dir/split-read")" = "$text"
timeout 2 bash -c 'until grep -q "paste complete" "$1"; do sleep .01; done' sh "$dir/log" ||
    { echo 'S29: text received but paste unconfirmed' >&2; exit 1; }
count 'paste complete' 1
count 'Paste unconfirmed' 0
kill -USR1 "$daemon"
wait_for count 'No pending result' 1
test "$(wc -l < "$dir/split-read")" = 2
equals clipboard previous
equals primary separate
stop
kill "$receiver"
wait "$receiver" 2>/dev/null || :

if [[ $1 == *fake* ]]; then
    # S16. Check the entire entry, not just the selection bytes.
    start
    DBUS_SESSION_BUS_ADDRESS="unix:path=$dir/missing" GDK_BACKEND=x11 GSK_RENDERER=cairo \
      GTK_A11Y=none GIO_USE_VFS=local GSETTINGS_BACKEND=memory \
      timeout 15 zenity --entry --title=DictationTest --entry-text=xyz > "$dir/entry" &
    editor=$!
    win=$(timeout 5 xdotool search --sync --onlyvisible --name DictationTest | head -1)
    xdotool windowfocus "$win" sleep .2 key ctrl+a
    wait_for equals primary xyz
    record shift+F1
    wait_for count 'paste complete' 1
    # S18. Leave the cursor in place and dictate again without typing.
    record shift+F1
    wait_for count 'paste complete' 2
    xdotool key Return
    wait "$editor"
    printf '%s %s \n' "$phrase" "$phrase" | cmp - "$dir/entry"
    stop
    source tests/terminal.sh
fi

.build/receiver > "$dir/read" &
wait_for grep -q ready "$dir/read"
if [[ $1 == *fake* ]]; then
    # S15. Unblock the first recognition while the next grab is active.
    export TEST_GATE="$dir/block"
    touch "$TEST_GATE"
    start
    record shift+F1
    xdotool keydown shift+F1
    wait_for count 'capture limit' 2
    rm "$TEST_GATE"
    sleep .5
    xdotool keyup shift+F1
    wait_for count 'paste complete' 2
    diff -u <(printf 'result 1 \nresult 2 \n') <(tail -n +2 "$dir/read" | cut -d' ' -f2-)
    stop
    unset TEST_GATE
fi

# S17. The isolated session leader is our only signal target.
put clipboard previous
put primary separate
setsid env --default-signal=INT .build/offline "$bin" > "$dir/group-log" 2>&1 &
daemon=$!
wait_for grep -q 'ready (X11)' "$dir/group-log"
xdotool keydown shift+F1
wait_for grep -q 'capture limit' "$dir/group-log"
sleep .16
xdotool keyup shift+F1
wait_for grep -q 'paste complete' "$dir/group-log"
equals clipboard previous
equals primary separate
[[ $(ps -o pgid= -p "$daemon" | tr -d ' ') == "$daemon" ]]
kill -INT -- "-$daemon"
wait "$daemon"
equals clipboard previous
equals primary separate
helper=
for pid in $(pgrep -u "$UID" -f '^gigadictator --clipboard-helper paste$'); do
    if [[ $(readlink "/proc/$pid/fd/2") == "$dir/group-log" ]]; then helper=$pid; fi
done
test -n "$helper"
put clipboard new
put primary newer
wait_for test ! -d "/proc/$helper"
