#!/bin/bash
set -euo pipefail
: "${ISOLATED_X11:?use make bench}"
dir=$(mktemp -d)
cleanup() {
    if [ "$?" != 0 ]; then cat "$dir/log" "$dir/read" >&2 || :; fi
    for pid in $(jobs -pr); do kill "$pid" 2>/dev/null || :; done
    rm -rf "$dir"
}
trap cleanup EXIT
export XDG_CONFIG_HOME="$dir" ALSA_CONFIG_PATH="$dir/alsa" XDG_SESSION_TYPE=x11
mkdir "$dir/gigadictator"
printf 'model_path = %s\nnotify = false\n' "$1" > "$dir/gigadictator/config"
mkfifo "$dir/pcm"
cat > "$ALSA_CONFIG_PATH" <<CONF
pcm.!default { type file slave.pcm { type null } file "/dev/null"
  infile "$dir/pcm" format "raw" }
CONF
.build/receiver > "$dir/read" &
.build/offline "./$2" > "$dir/log" 2>&1 &
daemon=$!
for i in {1..500}; do
    if grep -q 'ready (X11)' "$dir/log" && grep -q ready "$dir/read"; then break; fi
    sleep .02
done
grep -q 'ready (X11)' "$dir/log"
grep 'CPU ready' "$dir/log"
idle=$(awk '{print $14+$15}' "/proc/$daemon/stat")
sleep 1
ticks=$(( $(awk '{print $14+$15}' "/proc/$daemon/stat") - idle ))
echo "Idle CPU ticks in one second: $ticks"
(( ticks <= 5 ))
runs=${RUNS:-20}
for ((i=1;i<=runs;i++)); do
    release=$(timeout 12 .build/pace "$dir/pcm" < tests/fixtures/ru.pcm)
    for j in {1..300}; do
        if [[ $(grep -c 'paste complete' "$dir/log" || :) == "$i" ]]; then break; fi
        sleep .01
    done
    [[ $(wc -l < "$dir/read") -eq $((i+1)) ]]
    line=$(tail -1 "$dir/read")
    received=${line%% *}
    text=${line#* }
    [[ $text == *Сегодня* ]]
    if [[ ${MODEL:-} == parakeet ]]; then
        [[ $text == 'Сегодня хорошая погода. Сегодня хорошая погода. Сегодня хорошая погода. ' ]]
    fi
    echo "$((received-release))" >> "$dir/times"
    printf 'release -> X11 receiver %d us\n' "$((received-release))"
done
grep -E 'VmHWM|VmRSS' "/proc/$daemon/status"
sort -n "$dir/times" | awk '
    { a[NR]=$1/1000 }
    END {
        med=(a[int((NR+1)/2)] + a[int((NR+2)/2)])/2
        p95=a[int((NR*95+99)/100)]
        printf "n=%d median=%.2f ms p95=%.2f ms\n", NR, med, p95
        exit (a[1] <= 0 || med >= 150 || p95 >= 250)
    }'
