#!/usr/bin/env bash
# box1 (laptop 10:57, R40 idle-box job): magpie's l15 heads (mg_head.py, arms l15_l1 from jobs/m15 and l15_l14 from jobs/m22) rerun with
# CACHE = box1's R25 K24 cache (box/work/i2c_r25gb1, rows == k24), the L1/L14 col files and expo caches reused unchanged (vector-free).
# Names l15_l1r25 / l15_l14r25 (x, xm, m variants as mg_head writes); val -> gate -> final -> upload xm to box-results.
set -u; B=/home/dcvetkovic/work/nesto/Huawei-TechArena-2026; C=$B/box/work/i2c_r25gb1; J=/home/dcvetkovic/work/nesto/jobs
export POOL=$B/adx/pool_rg/pool_r6_rg.npz
say() { echo "$(date -u '+%F %T') UTC $*"; }
arm() { # arm JOB LIN NAME
  cd $J/$1; O=box/work/l15r25; mkdir -p $O; N=$3
  if [ ! -f $O/${N}_VAL_DONE ]; then
    env LIN=$2 STEP=head HMODE=val CACHE=$C PRE=v_ CD=data_l15/$2 EXPO=$B/box/work/k24/expo_val.npz OUT=$O NAME=$N NT=16 OMP_NUM_THREADS=16 \
      $B/.venv/bin/python -u mg_head.py > $O/${N}_val.log 2>&1 || { say "$N val FAILED"; return 1; }
  fi
  grep -E "VAL |POOL |SANITY" $O/${N}_val.log | tail -3
  (cd $B && .venv/bin/python box/gate.py gate --name ${N}xm --val $J/$1/$O/${N}xm_va.npy --val-rows $J/$1/$O/${N}_Rva.npy) > $O/${N}_GATED_xm 2>&1
  (cd $B && .venv/bin/python box/pretest.py --name ${N}xm_c10b4 --val $J/$1/$O/${N}xm_va.npy --val-rows $J/$1/$O/${N}_Rva.npy) > $O/${N}_PRETEST 2>&1
  say "$N: $(grep -h '^GATE' $O/${N}_GATED_xm) | $(grep -h '^PRETEST' $O/${N}_PRETEST)"
  for f in ${N}xm_va ${N}_Rva; do cp $O/$f.npy $B/box/work/l15r25_up/box1_$f.npy; (cd $B && .venv/bin/python box/ghrel.py upload box-results box/work/l15r25_up/box1_$f.npy); done
  until [ -f $C/FINAL_CACHE_DONE ] && [ -e $C/final_Xev.npy ]; do sleep 30; done
  [ -f $O/${N}_FINAL_DONE ] || env LIN=$2 STEP=head HMODE=final CACHE=$C PRE=final_ CD=data_l15/$2 EXPO=$J/m15/box/work/l15/expo_final.npz OUT=$O NAME=$N \
      NT=16 OMP_NUM_THREADS=16 $B/.venv/bin/python -u mg_head.py > $O/${N}_final.log 2>&1 || { say "$N final FAILED"; return 1; }
  ls $O/l1/ | grep "^${N}" ; cp $O/l1/${N}xm_ev.npy $B/box/work/l15r25_up/box1_${N}xm_ev.npy; cp $O/${N}_Rev.npy $B/box/work/l15r25_up/box1_${N}_Rev.npy 2>/dev/null || cp $C/final_Rev.npy $B/box/work/l15r25_up/box1_${N}_Rev.npy
  for f in ${N}xm_ev ${N}_Rev; do (cd $B && .venv/bin/python box/ghrel.py upload box-results box/work/l15r25_up/box1_$f.npy); done
  say "$N final uploaded"
}
mkdir -p $B/box/work/l15r25_up
arm m15 l1 l15_l1r25 > $B/box/logs/l15r25_l1.log 2>&1 &
arm m22 l14 l15_l14r25 > $B/box/logs/l15r25_l14.log 2>&1 &
wait; say done
