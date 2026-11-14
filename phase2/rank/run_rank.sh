#!/bin/bash
# #91: truncate the round-1 input before the cut, prepare it as the venue build does, run eval_rank.py.
#   bash phase2/rank/run_rank.sh [INPUT_DIR] [WORK_DIR]
#   SPLIT=B (default): fit before 8 Jan 00:00 UTC (PREREG.md)
#   SPLIT=A N_PERM=20: fit the first 80 % of events by (timestamp, event_id), 20-draw control (PREREG_CONFIRM.md)
# Needs numpy, pandas, polars, pyarrow, lightgbm (the venue image has them). Writes only to WORK_DIR.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
IN="${1:-$REPO/data/round-1/phase-2-round-1-input}"
SPLIT="${SPLIT:-B}"
W="${2:-$HOME/ta-work/r91$SPLIT}"
PY="${PY:-python3}"
T="${N_THREADS:-8}"     # every thread pool capped: OpenMP / BLAS / polars spin badly when cores are shared
export OMP_NUM_THREADS="$T" OPENBLAS_NUM_THREADS="$T" MKL_NUM_THREADS="$T" POLARS_MAX_THREADS="$T" N_THREADS="$T" PYTHONUNBUFFERED=1
rm -rf "$W"; mkdir -p "$W/trunc"
cp "$IN"/catalog.* "$IN"/x_pred.* "$W/trunc/"
CUT=$("$PY" - "$IN/feedback.jsonl" "$W/trunc/feedback.jsonl" "$SPLIT" <<'EOF'
import json, sys
src, dst, split = sys.argv[1:4]
lines = open(src, encoding="utf-8").read().splitlines(True)
ev = [json.loads(l) for l in lines]
if split == "A":
    o = sorted(ev, key=lambda d: (d["timestamp"], str(d["event_id"])))
    cut = int(o[int(0.8 * len(o))]["timestamp"])
elif split == "B":
    cut = 1736294400
else:
    sys.exit(f"SPLIT must be A or B, not {split!r}")
k = 0
with open(dst, "w", encoding="utf-8") as g:
    for l, d in zip(lines, ev):
        if d["timestamp"] < cut:
            g.write(l); k += 1
print(f"split {split}: cut {cut}; truncated feedback {k:,} of {len(ev):,} events", file=sys.stderr)
print(cut)
EOF
)
export CUT N_PERM="${N_PERM:-0}" STACK="${STACK:-0}"
"$PY" "$REPO/venue/solution/prepare.py" "$W/trunc" "$W/market" "$W/extras" | tail -1 | cut -c1-200
"$PY" "$HERE/eval_rank.py" "$IN" "$W/market" "$W/extras" "${SEEDS:-0,1,2}" 2>&1 | grep --line-buffered -vE '^\[(offer|gbdt)\]|UserWarning|_log_warning|Pandas4Warning|pd.read_json'
