#!/usr/bin/env bash
# Overnight twin runs (issue #23, docs/PROBE_TRANSFORMER.md section 7).
# Phase 1, for every beta: build the twin (twin_ceiling.py) and run our pipeline on it in VAL_DAY=4 mode. Compared with
#   the same pipeline on the REAL data (run first, identical flags), this pins beta.
# Phase 2: final mode on each twin (scores our bagged pipeline on the twin's eval events, the board's scale), starting
#   with the twins whose validation AUC is closest to the real one, so the important runs finish first.
# Ends with twin_margin.py, which prints the decision table. Rerunning skips every finished step.
#
#   bash run_twin_overnight.sh
#   BETAS="6 7.5" bash run_twin_overnight.sh
set -u
cd "$(dirname "$0")"
REPO="$(pwd)"
PY="${PY:-$HOME/.venvs/techarena/Scripts/python.exe}"
BETAS="${BETAS:-4.7 6 7 8 9 10.5 12}"
LOGDIR="$REPO/data/twin_logs"; mkdir -p "$LOGDIR"
MODEL="PSKIP=1 UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 K_SVD=14 SPH=1 MF=1 FT=1 EV=1"
say () { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOGDIR/overnight.txt"; }
val_auc () { grep -ho "VAL LightGBM AUC: [0-9.]*" "$1" 2>/dev/null | tail -1 | awk '{print $4}'; }

run_val () {     # $1 = data dir, $2 = log; writes $1/ovn_{Xva,yva,Rva,pva_lgb}.npy and $1/run/best_iter.txt
  mkdir -p "$1/run"
  # run inside a scratch dir so best_iter.txt / valpred_*.npz never overwrite the repo's own files
  ( cd "$1/run" && env $MODEL VAL_DAY=4 CACHE_X=1 CACHE_PRE=ovn_ DATA_DIR="$1" "$PY" "$REPO/pipeline.py" val ) > "$2" 2>&1
  rm -f "$1/ovn_Xtr.npy"   # 0.7 GB; only the validation cache is used afterwards
}
run_final () {   # $1 = data dir, $2 = log; writes $1/run/submission.csv for the twin's eval rows
  # same bagged + backbone LightGBM as the best submission (v22 minus the SlateNet blend)
  ( cd "$1/run" && env $MODEL BAG=1 BACKBONE=1 BB_COL=postU_pclick DATA_DIR="$1" "$PY" "$REPO/pipeline.py" final ) > "$2" 2>&1
}

[ -f "$REPO/data/cols.txt" ] && [ ! -f "$REPO/data/cols.txt.bak" ] && cp "$REPO/data/cols.txt" "$REPO/data/cols.txt.bak"
say "real-data reference run (val, same flags)"
[ -n "$(val_auc "$LOGDIR/pipeline_real.txt")" ] || run_val "$REPO/data" "$LOGDIR/pipeline_real.txt"
REAL=$(val_auc "$LOGDIR/pipeline_real.txt"); say "real LightGBM val AUC: ${REAL:-FAILED}"

for b in $BETAS; do                                                     # phase 1
  d="$REPO/data/twin_b$b"
  if [ ! -f "$d/ceiling.json" ]; then
    say "beta $b: build twin"
    "$PY" "$REPO/twin_ceiling.py" "$b" > "$LOGDIR/twin_b$b.txt" 2>&1 || { say "twin FAILED for beta $b"; continue; }
  fi
  if [ -z "$(val_auc "$LOGDIR/pipeline_b$b.txt")" ]; then
    say "beta $b: pipeline val"; run_val "$d" "$LOGDIR/pipeline_b$b.txt"
  fi
  say "beta $b: twin LightGBM val AUC $(val_auc "$LOGDIR/pipeline_b$b.txt") (real ${REAL:-?})"
done

ORDER=$(for b in $BETAS; do a=$(val_auc "$LOGDIR/pipeline_b$b.txt"); [ -n "$a" ] && [ -n "$REAL" ] && \
        awk -v a="$a" -v r="$REAL" -v b="$b" 'BEGIN{d=a-r; if(d<0)d=-d; print d, b}'; done | sort -g | awk '{print $2}')
[ "${SKIP_FINAL:-0}" = 1 ] && ORDER=""                                 # SKIP_FINAL=1: phase 1 only
for b in $ORDER; do                                                     # phase 2, closest to reality first
  d="$REPO/data/twin_b$b"
  [ -f "$d/run/submission.csv" ] && continue
  say "beta $b: pipeline final"; run_final "$d" "$LOGDIR/final_b$b.txt"
  [ -f "$d/run/submission.csv" ] || say "final FAILED for beta $b (see $LOGDIR/final_b$b.txt)"
done
say "all runs done"
"$PY" "$REPO/twin_margin.py" 2>&1 | tee -a "$LOGDIR/overnight.txt"
