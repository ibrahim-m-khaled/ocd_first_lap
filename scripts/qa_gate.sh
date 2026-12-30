#!/usr/bin/env bash
# QA gate: native build, unit tests, Shanghai determinism (2 runs), baseline, vendor = pin + patches.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
FAILS=(); RESULTS=()
record() { if [ "$2" -eq 0 ]; then RESULTS+=("PASS  $1"); else RESULTS+=("FAIL  $1"); FAILS+=("$1"); fi; }

echo "== [0] native build"
rc=0; scripts/build.sh > "$TMP/build.log" 2>&1 || { rc=$?; tail -20 "$TMP/build.log"; }
record "scripts/build.sh" $rc

echo "== [a] unit tests"
rc=0; $PY -m unittest discover -s tests -v || rc=$?; record "unit tests" $rc

echo "== [b] Shanghai lap x2 (determinism)"
for i in 1 2; do
  rc=0; $PY first_lap.py --track Shanghai > "$TMP/run$i.log" 2>&1 || rc=$?
  record "Shanghai lap run $i (exit $rc)" $rc
  cp results/Shanghai/summary.json "$TMP/summary$i.json" 2>/dev/null || true
  cp results/Shanghai/lap.csv "$TMP/lap$i.csv" 2>/dev/null || true
done
rc=0; $PY - "$TMP" <<'EOF' || rc=$?
import json, sys
t = sys.argv[1]; a, b = (json.load(open(f'{t}/summary{i}.json')) for i in (1, 2))
bad = [k for k in ('status', 'lap_time_s', 'max_deviation_m', 'safe_line_sha256') if a.get(k) != b.get(k)]
for k in ('lap_time_s', 'max_deviation_m'): print(f'  {k}: {a[k]!r} vs {b[k]!r}')
sys.exit(f'  summary mismatch: {bad}' if bad else 0)
EOF
record "summary.json bit-identical (lap_time_s, max_deviation_m)" $rc
sha() { shasum -a 256 "$1" 2>/dev/null | cut -d' ' -f1 || true; }
h1=$(sha "$TMP/lap1.csv"); h2=$(sha "$TMP/lap2.csv")
echo "  lap.csv sha256: $h1 / $h2"
rc=0; [ -n "$h1" ] && [ "$h1" = "$h2" ] || rc=1; record "lap.csv byte-identical" $rc

echo "== [c] Shanghai vs Stage 0 baseline"
rc=0; $PY scripts/check_baseline.py Shanghai || rc=$?; record "Shanghai baseline tolerances" $rc

echo "== [d] vendor/Open-Car-Dynamics = pin + patches/*.patch"
V=vendor/Open-Car-Dynamics; PIN=$(grep -o 'OCD_PIN=[0-9a-f]\{40\}' scripts/bootstrap.sh | cut -d= -f2)
shopt -s nullglob; PATCHES=(patches/*.patch); shopt -u nullglob
echo "  pin $PIN, HEAD $(git -C $V rev-parse HEAD), branch $(git -C $V branch --show-current)"
echo "  status --porcelain:"; git -C $V status --porcelain | sed 's/^/    /'
rc=0; [ -z "$(git -C $V status --porcelain)" ] || rc=1; record "vendor OCD clean" $rc
rc=0; [ "$(git -C $V branch --show-current)" = ocd-first-lap ] || rc=1; record "vendor HEAD on branch ocd-first-lap" $rc
n=$(git -C $V rev-list --count "$PIN..HEAD" 2>/dev/null || echo none)
rc=0; [ "$n" = "${#PATCHES[@]}" ] || rc=1; record "commits pin..HEAD ($n) == patches (${#PATCHES[@]})" $rc
# Apply the patches to the pin in a throwaway index (no checkout) and compare trees with HEAD.
rc=0; export GIT_INDEX_FILE="$TMP/ocd.index"
git -C $V read-tree "$PIN" && for p in "${PATCHES[@]}"; do git -C $V apply --cached "$PWD/$p" || rc=1; done
t=$(git -C $V write-tree) || t=none; unset GIT_INDEX_FILE
echo "  pin+patches tree $t, HEAD tree $(git -C $V rev-parse 'HEAD^{tree}')"
[ "$t" = "$(git -C $V rev-parse 'HEAD^{tree}')" ] || rc=1; record "pin + patches reproduce HEAD tree" $rc

echo "== SUMMARY"; printf '%s\n' "${RESULTS[@]}"
if [ ${#FAILS[@]} -eq 0 ]; then echo "QA GATE: PASS"; else echo "QA GATE: FAIL (${#FAILS[@]})"; exit 1; fi
