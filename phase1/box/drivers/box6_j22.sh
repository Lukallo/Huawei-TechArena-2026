#!/usr/bin/env bash
# box6 J22: box2's J18 recipe (box/drivers/box2_J18_RECIPE.md, loop-magpie@d874297) with G6, seeds SEED0.. (default 11,12,13).
#   bash box/drivers/box6_j22.sh WORKTREE CACHE_DIR NAME      e.g. ../box6_jobs/j18k24 box/work/k24 box6_j18k24g6
# Run after `mg_l15_driver.sh run` was started in WORKTREE on CACHE_DIR (it builds data_l15/l1l14 + box/work/l15/expoB_*).
# Waits for its val outputs, builds G6 val, trains the head (NR 600, MNL=0), gates vs pool + kept; on PASS (or FINAL=all)
# waits for the final outputs, builds G6 final and the final head (NR 850). Markers box/logs/NAME_{val,final}.{done,failed}.
set -uo pipefail
BOXR=$(cd "$(dirname "$0")/../.." && pwd -P); WT=$(cd "$1" && pwd -P); C=$(cd "$BOXR" && cd "$2" && pwd -P); N=$3
NSEED=${NSEED:-3}; SEED0=${SEED0:-11}; PEAK=$BOXR/box/drivers/box6_peak.py
cd "$WT"; PY=.venv/bin/python; L=$BOXR/box/logs; export POOL=$BOXR/adx/pool_rg/pool_r6_rg.npz
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
ready() { m=$1; n=$([ $m = val ] && echo 4 || echo 7); [ -f box/work/l15/expoB_$m.npz ] || return 1
  for d in $(seq 1 $n); do [ -f data_l15/l1l14/mg_head_l1l14_${m}_c$d.npz ] || return 1; done; }
part() {
  m=$1; NR=$2; PRE=$([ $m = val ] && echo v_ || echo final_)
  until ready $m; do sleep 60; done; sleep 30; say "$m inputs ready"
  [ -f box/work/l15/expoBg6_$m.npz ] || $PY $PEAK env G6=1 MODE=$m CACHE=$C PRE=$PRE MERGE=box/work/l15/expoB_$m.npz \
      OUT=box/work/l15/expoBg6_$m.npz DATA_DIR=data $PY -u $BOXR/box/box3_g5_extra.py > $L/${N}_g6_$m.log 2>&1 \
      || { say "G6 $m FAILED"; return 1; }
  say "G6 $m: $(tail -n 1 $L/${N}_g6_$m.log)"
  $PY $PEAK env STEP=head HMODE=$m CACHE=$C PRE=$PRE LIN=l1l14 CD=data_l15/l1l14 XCOLS='.' EXPO=$C/expo_$m.npz \
      EXPO_EXTRA=box/work/l15/expoBg6_$m.npz MNL=0 NSEED=$NSEED SEED0=$SEED0 NR=$NR NT=${NT:-24} OUT=box/work/l15 NAME=$N \
      $PY -u mg_head.py > $L/${N}_$m.log 2>&1 || { say "head $m FAILED"; return 1; }
  say "head $m: $(grep -E 'VAL |wrote' $L/${N}_$m.log | tail -2 | tr '\n' ' ') $(tail -n 1 $L/${N}_$m.log)"
}
if [ -f $L/${N}_val.done ]; then say "val already done"; else
  part val 600 && touch $L/${N}_val.done || { touch $L/${N}_val.failed; exit 1; }; fi
(cd "$BOXR" && .venv/bin/python box/gate.py gate --name ${N}x --val "$WT/box/work/l15/${N}x_va.npy" --val-rows "$WT/box/work/l15/${N}_Rva.npy") \
  > $L/${N}_GATED 2>&1; cat $L/${N}_GATED
if [ "${FINAL:-pass}" = all ] || grep -q PASS $L/${N}_GATED; then
  part final 850 && touch $L/${N}_final.done || touch $L/${N}_final.failed
else say "no PASS: no final (FINAL=all forces it)"; fi
say "J22 $N end"
