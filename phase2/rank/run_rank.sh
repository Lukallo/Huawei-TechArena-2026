#!/bin/bash
# #91: truncate the round-1 input before CUT, prepare it as the venue build does, run eval_rank.py.
#   bash phase2/rank/run_rank.sh [INPUT_DIR] [WORK_DIR]
# Needs numpy, pandas, polars, pyarrow, lightgbm (the venue image has them). Writes only to WORK_DIR.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
IN="${1:-$REPO/data/round-1/phase-2-round-1-input}"
W="${2:-$HOME/ta-work/r91}"
PY="${PY:-python3}"
T="${N_THREADS:-8}"     # every thread pool capped: OpenMP / BLAS / polars spin badly when cores are shared
export OMP_NUM_THREADS="$T" OPENBLAS_NUM_THREADS="$T" MKL_NUM_THREADS="$T" POLARS_MAX_THREADS="$T" N_THREADS="$T" PYTHONUNBUFFERED=1
CUT=1736294400
rm -rf "$W"; mkdir -p "$W/trunc"
cp "$IN"/catalog.* "$IN"/x_pred.* "$W/trunc/"
"$PY" - "$IN/feedback.jsonl" "$W/trunc/feedback.jsonl" "$CUT" <<'EOF'
import json, sys
src, dst, cut = sys.argv[1], sys.argv[2], int(sys.argv[3])
n = k = 0
with open(src, encoding="utf-8") as f, open(dst, "w", encoding="utf-8") as g:
    for line in f:
        n += 1
        if json.loads(line)["timestamp"] < cut:
            g.write(line); k += 1
print(f"truncated feedback: {k:,} of {n:,} events before {cut}")
EOF
"$PY" "$REPO/venue/solution/prepare.py" "$W/trunc" "$W/market" "$W/extras" | tail -1 | cut -c1-200
"$PY" "$HERE/eval_rank.py" "$IN" "$W/market" "$W/extras" "${SEEDS:-0,1,2}" 2>&1 | grep --line-buffered -vE '^\[(offer|gbdt)\]|UserWarning|_log_warning'
