#!/usr/bin/env bash
# box2 J20: arm l15_l14hg = JOB-magpie-25's l15_l14h head (L14 b0 cols, NSEED=6 MNL_SEEDS=3, GBDT+MNL xm) with EXPO_EXTRA = expoB + G5
# usage: bash box2_j20_head.sh val|final
cd "$(dirname "$0")"; M=$1
BOXR=/home/dcvetkovic/work/perftest/Huawei-TechArena-2026; C=$BOXR/box/work/k24
PRE=$([ $M = val ] && echo v_ || echo final_)
export POOL=$BOXR/adx/pool_rg/pool_r6_rg.npz
/usr/bin/time -v env STEP=head HMODE=$M CACHE=$C PRE=$PRE LIN=l14 CD=data_l15/l14 EXPO=$C/expo_$M.npz \
  EXPO_EXTRA=box/work/l15/${XF:-expoBg5}_$M.npz NSEED=6 MNL_SEEDS=3 NT=${NT:-24} OUT=box/work/l15 NAME=${ARM:-l15_l14hg} \
  .venv/bin/python -u mg_head.py > box/logs/box2_${ARM:-l15_l14hg}_$M.log 2>&1
echo "EXIT $?" > box/logs/box2_${ARM:-l15_l14hg}_$M.done
