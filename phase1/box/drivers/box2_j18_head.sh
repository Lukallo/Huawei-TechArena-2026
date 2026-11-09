#!/usr/bin/env bash
# box2 J18: ONE LightGBM with all column blocks (production cache cols via XCOLS=. + L1/L14 + expo Q11/Q23 + L28 expoB)
# usage: bash box2_j18_head.sh val|final NAME [extra env...]
cd "$(dirname "$0")"; M=$1; N=$2; shift 2
BOXR=/home/dcvetkovic/work/perftest/Huawei-TechArena-2026; C=$BOXR/box/work/k24
PRE=$([ $M = val ] && echo v_ || echo final_)
export POOL=$BOXR/adx/pool_rg/pool_r6_rg.npz
/usr/bin/time -v env STEP=head HMODE=$M CACHE=$C PRE=$PRE LIN=l1l14 CD=data_l15/l1l14 XCOLS='.' \
  EXPO=$C/expo_$M.npz EXPO_EXTRA=box/work/l15/expoB_$M.npz MNL=0 NSEED=${NSEED:-4} NR=${NR:-1500} NT=${NT:-24} \
  OUT=box/work/l15 NAME=$N "$@" .venv/bin/python -u mg_head.py > box/logs/box2_${N}_$M.log 2>&1
echo "EXIT $?" > box/logs/box2_${N}_$M.done
