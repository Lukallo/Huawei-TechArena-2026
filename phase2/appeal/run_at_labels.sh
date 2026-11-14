#!/usr/bin/env bash
# marsellus's round-2 decisions from the round-1 labels, one command (laptop/cloud only; agents never touch the VM).
#   bash phase2/appeal/run_at_labels.sh LABELS.csv [OURS.csv] [WORK_DIR]
#   OURS.csv = r1_ours.csv from the exact submitted zip (Nihal's step 1); used to confirm our rebuild is pick-identical.
# Rules: phase2/appeal/DECIDE_R2.md (+ #112 amendment), COLD_R2.md, phase2/pooled/PREREG.md.
set -u
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$REPO"
LAB="$1"; OURS="${2:-}"; W="${3:-${TMPDIR:-/tmp}/r2_decide}"
R1=data/round-1/phase-2-round-1-input; [ -d venue_data/round-1/phase-2-round-1-input ] && R1=venue_data/round-1/phase-2-round-1-input
export PYTHONWARNINGS=ignore N_THREADS=${N_THREADS:-4} VENUE_WORK="$W/vw"
mkdir -p "$W" "$VENUE_WORK"; t0=$(date +%s)
echo "== 1. round-1 model with today's code (defaults = the submitted picks)"
[ -f "$W/r1.zip" ] || bash venue/solution/build_zip.sh "$R1" - --out "$W/r1.zip" > "$W/build.log" 2>&1 || { echo "BUILD FAILED, see $W/build.log"; exit 1; }
rm -rf "$W/sub" && mkdir -p "$W/sub" && (cd "$W/sub" && unzip -q ../r1.zip)
python nihal/dump_preds.py "$W/sub" "$R1" "$W/A.csv" 2>/dev/null | tail -1
SOLUTION_APPEAL_ALPHA=1.0 python nihal/dump_preds.py "$W/sub" "$R1" "$W/B.csv" 2>/dev/null | tail -1
python - "$W/A.csv" "$W/B.csv" "$OURS" <<'PY'
import sys, pandas as pd
a, b = (pd.read_csv(f, dtype=str).set_index("rowid").itemID for f in sys.argv[1:3])
print(f"   A rows {len(a)}, distinct {a.nunique()} | B (alpha 1) distinct {b.nunique()}, rows changed {(a != b.reindex(a.index)).mean():.3f}")
if sys.argv[3]:
    o = pd.read_csv(sys.argv[3], dtype=str).set_index("rowid").itemID
    same = (o.reindex(a.index) == a).mean()
    print(f"   rebuild vs submitted (OURS): identical on {same:.4f} of rows" + ("" if same > 0.999 else "  !! NOT identical: use OURS as A"))
PY
[ -n "$OURS" ] && A="$OURS" || A="$W/A.csv"
echo "== 2. alpha / cold / past clicks / late items (decide_r2.py, with the null control)"
python phase2/appeal/decide_r2.py "$R1" "$LAB" A="$A" B="$W/B.csv" --null 2>&1 | tee "$W/decide_r2.txt"
echo "== 3. pooled league for never-seen users (phase2/pooled/league.py)"
python phase2/pooled/league.py "$R1" "$LAB" 2>&1 | tee "$W/league.txt"
echo "== 4. lane A training regime on 8 days (eval_regime.py)"
python phase2/appeal/labels_to_jsonl.py "$LAB" "$W/r1lab.jsonl" && cat "$R1/feedback.jsonl" "$W/r1lab.jsonl" > "$W/all.jsonl"
env -u VENUE_TRAIN_DAYS python phase2/appeal/eval_regime.py "$W/all.jsonl" 0,1 2>&1 | grep -v '^\[' | tee "$W/regime.txt"
echo "== done in $(( $(date +%s) - t0 )) s; outputs in $W"
