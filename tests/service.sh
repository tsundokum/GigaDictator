#!/bin/bash
# Optional desktop-session check. No changes to installed units or real hotkeys.
set -euo pipefail
: "${ISOLATED_X11:?use make test-service}"
dir=$(mktemp -d)
unit=gigadictator-isolated-$$.service
cleanup() {
    systemctl --user stop "$unit" 2>/dev/null || :
    if [[ -n ${rx:-} ]]; then kill "$rx" 2>/dev/null || :; fi
    rm -rf "$dir"
}
trap cleanup EXIT
mkdir -p "$dir/gigadictator"
printf 'notify=false\nmax_duration=10\nmodel_path=%s\n' "$1" > "$dir/gigadictator/config"
cat > "$dir/alsa" <<CONF
pcm.!default { type file slave.pcm { type null } file "/dev/null"
 infile "$dir/audio" format "raw" }
CONF
cp tests/fixtures/ru.pcm "$dir/audio"
truncate -s 320000 "$dir/audio"
.build/receiver > "$dir/read" &
rx=$!
printf previous | xclip -selection clipboard
printf separate | xclip -selection primary
props=()
while read -r line; do
    case "$line" in
        Environment=*|RestrictAddressFamilies=*|NoNewPrivileges=*|LimitCORE=*|KillMode=*)
            props+=("--property=$line");;
    esac
done < gigadictator.service
systemd-run --user --quiet --unit="$unit" "${props[@]}" \
    --setenv="XDG_CONFIG_HOME=$dir" --setenv="ALSA_CONFIG_PATH=$dir/alsa" \
    --setenv="XDG_SESSION_TYPE=x11" --setenv="DISPLAY=$DISPLAY" \
    --setenv="XAUTHORITY=$XAUTHORITY" -- "$PWD/.build/offline" "$PWD/gigadictator"

wait_log() {
    local invocation
    invocation=$(systemctl --user show -p InvocationID --value "$unit")
    for i in {1..100}; do
        if journalctl --user --no-pager "_SYSTEMD_INVOCATION_ID=$invocation" | grep -F "$1" >/dev/null; then return; fi
        sleep .05
    done
    journalctl --user -u "$unit" --no-pager
    exit 1
}
originals() {
    [[ $(xclip -selection clipboard -o) == previous ]]
    [[ $(xclip -selection primary -o) == separate ]]
}
wait_log 'ready (X11)'
xdotool keydown shift+F1
wait_log 'capture limit'
xdotool keyup shift+F1
wait_log 'paste complete'
grep -q 'Сегодня хорошая погода' "$dir/read"
originals
systemctl --user restart "$unit"
wait_log 'ready (X11)'
originals
