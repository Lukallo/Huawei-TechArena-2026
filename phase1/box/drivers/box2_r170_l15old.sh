#!/usr/bin/env bash
# box2 R170: l15_l1xm / l15_l14xm at C3 = the l15 driver's arms l15_l1 (LIN=l1) / l15_l14 (LIN=l14), mg_head defaults (NSEED 4, NR 900,
# MNL_SEEDS 1), EXPO = the K24 expo block, no EXPO_EXTRA; at C4 this code reproduces the shipped files (AUC 0.80159 / 0.81332 vs 0.80156 / 0.81333)
set -euo pipefail; cd "$(dirname "$0")"
B=/home/dcvetkovic/work/perftest/Huawei-TechArena-2026; C=$B/box/work/k24; PY=.venv/bin/python; W=box/work/l15c3; CD=data_c3
export POOL=$B/adx/pool_rg/pool_r6_rg.npz VCD=3
ready() { [ -s $C/expo_val_c3_.npz ] || return 1; for l in l1 l14; do for d in 1 2 3; do [ -f $CD/$l/mg_head_${l}_val_c$d.npz ] || return 1; done; done; }
until ready; do sleep 30; done
sleep 30; echo "$(date -u +%T) cols + expo ready"
for a in l1 l14; do
  env STEP=head HMODE=val CACHE=$C PRE=c3_ LIN=$a CD=$CD/$a EXPO=$C/expo_val_c3_.npz NT=24 OMP_NUM_THREADS=24 OUT=$W NAME=l15_$a \
    $PY -u mg_head.py > box/logs/box2_r170_l15_$a.log 2>&1 &
done; wait; echo "$(date -u +%T) R170_L15OLD_DONE"
