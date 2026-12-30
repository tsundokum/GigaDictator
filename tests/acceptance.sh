#!/bin/sh
set -eu
export RUNS=20
mkdir -p .build
report=.build/acceptance.txt
spec=$(awk -F' *[|] *' -v model="${MODEL:-fp16}" '
    /^\| S[0-9]+ / && (model == "parakeet" || $3 !~ /ASR-05/) {print $2, $3, $7}
' TESTING.md)
targets='test test-x11 test-model test-offline red-proof bench'
[ -n "$spec" ] || { echo "Missing acceptance scenarios"; exit 1; }
{
    date -u
    git describe --always --dirty 2>/dev/null || echo "Unversioned working tree"
    uname -smr
    grep -m1 'model name' /proc/cpuinfo
    echo "MODEL=${MODEL:-fp16}"
    echo "$spec"
    for t in $targets; do echo "$t UNRUN"; done
} > "$report"
status=0
# A scenario must map to a known runnable target in the specification.
echo "$spec" | awk -v targets=" $targets " '
    !/ test| bench| red-proof/ {exit 1}
    {for (i=3;i<=NF;i++) if ($i ~ /^[a-z]/ && !index(targets," "$i" ")) exit 1}
' || { echo "Unmapped scenario" | tee -a "$report"; exit 1; }
for t in $targets; do
    log=.build/"$t".log
    rm -f "$log"
    if ! grep -q "^$t:" Makefile || ! echo "$spec" | grep -Eq " $t( |$)"; then
        result=MISSING
    elif make -s "$t" > "$log" 2>&1; then
        result=PASS
    else
        result=FAIL
    fi
    if [ -f "$log" ]; then
        cat "$log"
        if grep -q "^SKIP " "$log"; then result=SKIPPED; fi
    fi
    echo "$t $result"
    sed -i "s/^$t UNRUN/$t $result/" "$report"
    [ "$result" = PASS ] || status=1
done
echo "Report: $report"
exit "$status"
