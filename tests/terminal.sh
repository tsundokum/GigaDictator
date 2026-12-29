# S19 and S20. Same Xvfb, private session bus and auto setting as S16.
: "${ISOLATED_X11:?use make test-x11}"
app=org.gnome.Terminal.GigaDictatorTest
terminal_env=(env -u WAYLAND_DISPLAY HOME="$dir" XDG_RUNTIME_DIR="$dir"
    GDK_BACKEND=x11 GSETTINGS_BACKEND=memory GIO_USE_VFS=local NO_AT_BRIDGE=1 GTK_A11Y=none)
"${terminal_env[@]}" /usr/libexec/gnome-terminal-server --app-id="$app" &
server=$!
timeout 5 gdbus wait --session "$app"
# The child consumes raw bytes. Pasted input never reaches a shell prompt.
"${terminal_env[@]}" gnome-terminal.real --app-id="$app" --title=DictationTerminal -- \
    /bin/sh -c 'stty raw -echo && printf ORIGINAL && exec cat > "$1"' sh "$dir/input-bytes"
win=$(timeout 5 xdotool search --sync --onlyvisible --name DictationTerminal | head -1)
xdotool windowfocus "$win" sleep .35
put clipboard previous
put primary separate
start

# S20. The first paste may still be in its grace period on the second press.
record shift+F1
wait_for test -s "$dir/input-bytes"
record shift+F1
printf '%s%s' "$text" "$text" > "$dir/want"
timeout 1 bash -c 'until cmp -s "$1" "$2"; do sleep .01; done' sh "$dir/want" "$dir/input-bytes"
wait_for count 'paste complete' 2
cmp "$dir/want" "$dir/input-bytes"
equals clipboard previous
equals primary separate
kill -USR1 "$daemon"
wait_for count 'No pending result' 1

# S19. Double-click the first word and verify the precondition independently.
xdotool mousemove --window "$win" 25 60 click --repeat 2 --delay 40 1
wait_for equals primary ORIGINAL
record shift+F1
wait_for count 'paste complete' 3
printf '%s' "$text" >> "$dir/want"
cmp "$dir/want" "$dir/input-bytes"
equals clipboard previous
equals primary ORIGINAL
count 'Paste unconfirmed' 0
stop
kill "$server"
wait "$server" || :
