#!/usr/bin/env bash
# loop-magpie B15 + B16 (docs/LOOP_magpie/QUEUE.md B15/B16, AUDIT.md F2/F3/F5/F6/F9) on box2's J18 frame.
#   b15  : J18 as shipped (control, must reproduce 0.81678 within 1e-4 or STOP) + the production config pair
#          (family.py:34-35) without / with the backbone init_score, every arm read at 600 rounds, at the full-val n* and
#          at a NESTED n* (chosen on one event half, applied to the other); paired deltas vs control (NSEED 2).
#   b16  : prune the twin columns (_rk / _evmax+_evmean / exd*) at feature_fraction 0.5 and 0.8 on the B15 best config.
#   pick : best arm over B15 + B16; SINGLE PASS = >= +0.0005 over control (nested) with bootstrap CI low > 0.
#   gate : (from $BOX) house refit vs pool + kept with every kept *j18* left out, REPLACING J18 (box2_j18n6x):
#          PASS >= +0.00010 with 4/4. Run whenever the pick is >= +0.0002 (for the record).
#   final: the picked arm in final mode at n* x 1.42, ONLY when pick = PASS and gate = PASS (FINAL=1 forces, 0 skips).
#
# Run INSIDE J18's worktree on box2 (loop-magpie@d874297, holds mg_head.py, data_l15/l1l14 column files,
# box/work/l15/expoBg5_{val,final}.npz, box/work/l15/box2_j18n6x_va.npy + box2_j18n6_Rva.npy, .venv, data/), with
# mg_b15_j18arms.py and this file copied in. BOX = box2's main repo (box/work/k24 caches, box/gate.py, box/kept.json,
# adx/pool_rg/). Nothing in the worktree or $BOX is edited; outputs go to box/work/b15[_smoke] and box/logs/b15_*.
#   BOX=/path/to/box bash mg_b15_driver.sh dry      # inputs, mg_head.py == d874297, compile, SELFTEST_OK -> DRY_OK
#   BOX=/path/to/box bash mg_b15_driver.sh smoke    # every step on 10 % of the training events, NMAX 100 -> SMOKE_OK
#   BOX=/path/to/box nohup bash mg_b15_driver.sh run > box/logs/b15_driver.out 2>&1 &
#   BOX=/path/to/box bash mg_b15_driver.sh final    # final for best.json by hand (e.g. after a manual ARM=... pick)
# Env: CACHE ($BOX/box/work/k24), XF (expoBg5 = J18 as shipped; expoBg6 -> J18_REF 0.81687), NT (48), NMAX (1200),
#      CSEEDS (1,2), ARMS16 (rk,rkev,rkevx), FFS16 (0.5,0.8), PRUNE_LIN (0), J18VA / J18RVA (J18's val file + rows),
#      KEPT (box/kept.json, relative to $BOX), SIB (j18), GJOBS (16), NAME (box2_j18b15), FINAL (pass|1|0).
# Resumable: member grids box/work/b15/grid_*.npy are reused when their tag matches; b15/b16 steps re-read them.
set -euo pipefail
cd "$(dirname "$0")"; ROOT=$(pwd -P)
MODE=${1:-dry}; BOX=${BOX:?set BOX to box2 main repo root}; BOX=$(cd "$BOX" && pwd -P)
export CACHE=${CACHE:-$BOX/box/work/k24} XF=${XF:-expoBg5} NT=${NT:-48}
export W=${W:-$ROOT/box/work/b15}
export J18VA=${J18VA:-$ROOT/box/work/l15/box2_j18n6x_va.npy} J18RVA=${J18RVA:-$ROOT/box/work/l15/box2_j18n6_Rva.npy}
if [ "$XF" = expoBg6 ]; then export J18_REF=${J18_REF:-0.81687}; fi
FINAL=${FINAL:-pass}; PY=$ROOT/.venv/bin/python; L=box/logs; S=$L/b15_summary.txt
mkdir -p $L "$W"
TIME=""; [ -x /usr/bin/time ] && TIME="/usr/bin/time -v"

check() {
  local bad=0
  for f in mg_head.py mg_b15_j18arms.py data/train.npz data/eval.npz "$PY" "$J18VA" "$J18RVA" \
           "$BOX/box/gate.py" "$BOX/box/${KEPT:-kept.json}" "$BOX/adx/pool_rg/pool_r6_rg.npz" "$BOX/adx/pool_rg/pool_r6_rg.json"; do
    [ -e "$f" ] || { echo "MISSING $f"; bad=1; }
  done
  for f in v_Xtr.npy v_ytr.npy v_Rtr.npy v_Xva.npy v_Rva.npy v_yva.npy v_cols.txt expo_val.npz; do
    [ -e "$CACHE/$f" ] || { echo "MISSING $CACHE/$f"; bad=1; }
  done
  for d in 1 2 3 4; do [ -e data_l15/l1l14/mg_head_l1l14_val_c$d.npz ] || { echo "MISSING val column file c$d"; bad=1; }; done
  [ -e box/work/l15/${XF}_val.npz ] || { echo "MISSING box/work/l15/${XF}_val.npz"; bad=1; }
  local fm=""
  for f in final_Xtr.npy final_ytr.npy final_Rtr.npy final_Xev.npy final_Rev.npy final_cols.txt expo_final.npz; do
    [ -e "$CACHE/$f" ] || fm="$fm $CACHE/$f"; done
  for d in 1 2 3 4 5 6 7; do [ -e data_l15/l1l14/mg_head_l1l14_final_c$d.npz ] || fm="$fm final_c$d"; done
  [ -e box/work/l15/${XF}_final.npz ] || fm="$fm ${XF}_final.npz"
  if [ -n "$fm" ]; then echo "note: final inputs missing (the final step needs them):$fm"; fi
  git rev-parse --verify -q d874297 > /dev/null || { echo "commit d874297 not in this repo"; bad=1; }
  git diff --quiet d874297 -- mg_head.py || { echo "mg_head.py differs from d874297 (J18's trainer): STOP"; bad=1; }
  grep -qx postU_pclick "$CACHE/v_cols.txt" || { echo "postU_pclick not in $CACHE/v_cols.txt (init arms need it)"; bad=1; }
  grep -Eq '^(pool_cos|cooc_cos)_all' "$CACHE/v_cols.txt" && { echo "F9: SLATE leak columns in the cache: STOP"; bad=1; }
  "$PY" -m py_compile mg_b15_j18arms.py || bad=1
  "$PY" -c "import numpy, scipy, sklearn, lightgbm, pandas; print('lightgbm', lightgbm.__version__)" || bad=1
  "$PY" mg_b15_j18arms.py selftest > $L/b15_selftest.log 2>&1 && grep -h SELFTEST_OK $L/b15_selftest.log \
    || { tail -20 $L/b15_selftest.log; echo "SELFTEST failed"; bad=1; }
  local jl; jl=$(ls box/logs/box2_*j18n6*_val.log 2>/dev/null | head -1 || true)
  if [ -n "$jl" ]; then echo "J18 val log $jl:"; grep -h "extra exposure block\|frame:\|VAL box2_j18n6x" "$jl" | cut -c1-200 || true; fi
  echo "kept ($BOX/box/${KEPT:-kept.json}): $(grep -o '"name": "[^"]*"' "$BOX/box/${KEPT:-kept.json}" | cut -d'"' -f4 | tr '\n' ' ')"
  echo "left out of the gate base (SIB ${SIB:-j18}): $(grep -o '"name": "[^"]*"' "$BOX/box/${KEPT:-kept.json}" | cut -d'"' -f4 | grep -E "${SIB:-j18}" | tr '\n' ' ')"
  echo "worktree HEAD $(git rev-parse --short HEAD), XF $XF, CACHE $CACHE, disk free $(df -h . | awk 'NR==2{print $4}'), nproc $(nproc), free $(free -g | awk 'NR==2{print $7}') GB"
  [ $bad = 0 ] && echo DRY_OK || { echo DRY_FAILED; exit 1; }
}

py() {   # $1 = step, log box/logs/b15_<tag>_<step>.log
  local tag=$2; $TIME "$PY" -u mg_b15_j18arms.py $1 > $L/b15_${tag}_$1.log 2>&1
}

gate() {   # from $BOX (box/gate.py reads relative paths)
  local tag=$1; (cd "$BOX" && $TIME "$PY" -u "$ROOT/mg_b15_j18arms.py" gate) > $L/b15_${tag}_gate.log 2>&1
}

wd() { [ "${SMOKE:-0}" = 1 ] && echo "${W}_smoke" || echo "$W"; }

pipeline() {   # $1 = tag (run | smoke)
  local tag=$1 rc=0
  py b15 $tag || rc=$?
  if [ $rc = 3 ]; then grep -h "CONTROL\|STOP" $L/b15_${tag}_b15.log | tee -a $S; echo "B15 STOPPED (control does not reproduce J18)"; exit 3; fi
  [ $rc = 0 ] || { tail -30 $L/b15_${tag}_b15.log; echo "b15 step failed"; exit 1; }
  grep -h "CONTROL\|shipped J18\|^.*ARM \|VERDICT\|WARN" $L/b15_${tag}_b15.log | tee -a $S || true
  py b16 $tag || { tail -30 $L/b15_${tag}_b16.log; echo "b16 step failed"; exit 1; }
  grep -h "B16 prune\|^.*ARM \|VERDICT\|WARN" $L/b15_${tag}_b16.log | cut -c1-400 | tee -a $S || true
  py pick $tag || { tail -20 $L/b15_${tag}_pick.log; echo "pick failed"; exit 1; }
  grep -h VERDICT $L/b15_${tag}_pick.log | tee -a $S || true
  local single; single=$(grep -o '"single": "[A-Z_]*"' "$(wd)/best.json" | cut -d'"' -f4)
  local g=NONE
  if [ "$single" != DEAD ] || [ $tag = smoke ]; then
    gate $tag || { tail -30 $L/b15_${tag}_gate.log; echo "gate failed"; exit 1; }
    grep -h "gate:\|house\|weight\|GATE" $L/b15_${tag}_gate.log | tee -a $S || true
    g=$(grep -o '"verdict": "[A-Z]*"' "$(wd)/gate.json" | cut -d'"' -f4)
  fi
  if [ $tag = smoke ] || [ "$FINAL" = 1 ] || { [ "$FINAL" = pass ] && [ "$single" = PASS ] && [ "$g" = PASS ]; }; then
    py final $tag || { tail -30 $L/b15_${tag}_final.log; echo "final failed"; exit 1; }
    grep -h "wrote\|final" $L/b15_${tag}_final.log | tail -12 | tee -a $S || true
  else
    echo "final skipped: pick $single, gate $g (finals only for single PASS + gate PASS)" | tee -a $S || true
  fi
  grep -h "Maximum resident\|Elapsed" $L/b15_${tag}_*.log 2>/dev/null | tee -a $S || true
}

case $MODE in
  dry) check ;;
  smoke)
    check > $L/b15_smoke_dry.log 2>&1 || { cat $L/b15_smoke_dry.log; exit 1; }
    export SMOKE=1; S=$L/b15_smoke_summary.txt; : > $S
    pipeline smoke
    for f in b15.json b16.json best.json gate.json Rva.npy; do [ -s "$(wd)/$f" ] || { echo "SMOKE: missing $(wd)/$f"; exit 1; }; done
    ls "$(wd)"/l1/*_smoke*x_ev.npy > /dev/null || { echo "SMOKE: no final ev file"; exit 1; }
    echo SMOKE_OK ;;
  run)
    check > $L/b15_run_dry.log 2>&1 || { cat $L/b15_run_dry.log; exit 1; }
    : > $S; echo "B15/B16 run $(date -u '+%F %H:%M') UTC, XF $XF, NT $NT, worktree $(git rev-parse --short HEAD)" | tee -a $S || true
    pipeline run
    echo "B15_DONE (summary $S; upload it + box/work/b15/{b15,b16,best,gate}.json; on a final also the NAME x_va/x_ev/R files)" ;;
  final)
    py final run || { tail -30 $L/b15_run_final.log; exit 1; }
    grep -h "wrote" $L/b15_run_final.log ;;
  *) echo "usage: BOX=... bash mg_b15_driver.sh dry|smoke|run|final"; exit 2 ;;
esac
