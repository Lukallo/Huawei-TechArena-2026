#!/usr/bin/env bash
# box2 R171: box2_j18g6x + box2_l15_l14hg6 (+ l15_l1 / l15_l14) rebuilt at the C6 origin, shipped recipes (box2_J18_RECIPE.md), only the cut moves (VCD=6).
# Outputs in C6-only dirs (data_c6/, box/work/l15c6/) so nothing shipped is touched. Run in job_j18 (loop-magpie@d874297 + VCD patch).
set -euo pipefail; cd "$(dirname "$0")"
B=/home/dcvetkovic/work/perftest/Huawei-TechArena-2026; C=$B/box/work/k24; PY=.venv/bin/python; W=box/work/l15c6; CD=data_c6
export POOL=$B/adx/pool_rg/pool_r6_rg.npz VCD=6; mkdir -p $W $CD/l1 $CD/l14 $CD/l1l14 box/logs
L1CFG="K=16 INIT=svd WS=0.1 LAM=3 SW=20 A=0.3 BIAS=0"
L14CFG="MG_ADAPTERS=mg_l9_adapters K=24 SPH=8 SPH_MODE=end W0=0 ANC=0.3 WSNC=0.1 INIT=svd WS=0.1 LAM=3 SW=20 A=0.3 BIAS=0 IVAR=1 SKAGG=mean"
say() { echo "$(date -u +%T) $*"; }
# 0) the K24 VAL_DAY=6 cache (built by box2 at $C, prefix d6_)
until [ -s $C/d6_Xva.npy ] && [ -s $C/d6_Rva.npy ] && ! pgrep -f "CACHE_PRE=d6_" >/dev/null && [ -z "$(for p in $(pgrep -f 'pipeline.py val'); do tr '\0' '\n' < /proc/$p/environ 2>/dev/null | grep -x CACHE_PRE=d6_; done)" ]; do sleep 30; done
sleep 60; say "d6 cache ready: Rtr $(md5sum < $C/d6_Rtr.npy | cut -c1-8) Rva $(md5sum < $C/d6_Rva.npy | cut -c1-8)"
# 1) exposure block at c_te = C6 (family.py VAL_CDAY=6) and the L1 / L14 columns for days 1..6 (training blocks 1..5 + test cut 6), in parallel
[ -s $C/expo_val_d6_.npz ] || (cd $B && MODE=val DIR=$C NAME=box2_r171_expo PRE=d6_ VAL_CDAY=6 EXPO_ONLY=1 N_THREADS=32 .venv/bin/python -u box/family.py > box/logs/box2_r171_expo.log 2>&1) &
for l in l1 l14; do cf=$([ $l = l1 ] && echo "$L1CFG" || echo "$L14CFG"); for d in 1 2 3 4 5 6; do
  [ -f $CD/$l/mg_head_${l}_val_c$d.npz ] || env $cf STEP=cols LIN=$l HMODE=val DAY=$d CACHE=$C PRE=d6_ CD=$CD/$l OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
     MKL_NUM_THREADS=4 $PY -u mg_head.py > box/logs/box2_r171_cols_${l}_d$d.log 2>&1 &
done; done; wait
for l in l1 l14; do for d in 1 2 3 4 5 6; do [ -f $CD/$l/mg_head_${l}_val_c$d.npz ] || { say "COLS_FAILED $l d$d"; exit 1; }; done; done
[ -s $C/expo_val_d6_.npz ] || { say EXPO_FAILED; exit 1; }; say "cols + expo done"
# 2) L1+L14 pack, expoB (L28) at C6, then G6 extras merged (box3_g5_extra.py VAL_DAY=6 PRE=d6_)
[ -f $CD/l1l14/mg_head_l1l14_val_c6.npz ] || PACK_MODE=val PACK_SRC="l1=$CD/l1 l14=$CD/l14" PACK_OUT=$CD/l1l14 PACK_NAME=l1l14 $PY -u mg_l9_adapters.py pack > box/logs/box2_r171_pack.log 2>&1
[ -s $W/expoB_val.npz ] || MODE=val CACHE=$C PRE=d6_ EXPO=$C/expo_val_d6_.npz OUT=$W/expoB_val.npz LEAKTEST=0 OMP_NUM_THREADS=24 OPENBLAS_NUM_THREADS=24 MKL_NUM_THREADS=24 $PY -u mg_l28_expoB.py > box/logs/box2_r171_expoB.log 2>&1
[ -s $W/expoBg6_val.npz ] || G6=1 MODE=val CACHE=$C PRE=d6_ VAL_DAY=6 MERGE=$W/expoB_val.npz OUT=$W/expoBg6_val.npz DATA_DIR=data $PY -u $B/box/box3_g5_extra.py > box/logs/box2_r171_g6.log 2>&1
say "pack + expoB + G6 done"
# 3) the two heads, shipped settings, in parallel (j18g6: NSEED 4 NR 600 MNL=0; l15_l14hg6: NSEED 6 MNL_SEEDS 3, NR default 900)
env STEP=head HMODE=val CACHE=$C PRE=d6_ LIN=l1l14 CD=$CD/l1l14 XCOLS='.' EXPO=$C/expo_val_d6_.npz EXPO_EXTRA=$W/expoBg6_val.npz MNL=0 NSEED=4 NR=600 NT=24 \
  OUT=$W NAME=box2_j18g6 $PY -u mg_head.py > box/logs/box2_r171_j18g6.log 2>&1 &
env STEP=head HMODE=val CACHE=$C PRE=d6_ LIN=l14 CD=$CD/l14 EXPO=$C/expo_val_d6_.npz EXPO_EXTRA=$W/expoBg6_val.npz NSEED=6 MNL_SEEDS=3 NT=24 \
  OUT=$W NAME=l15_l14hg6 $PY -u mg_head.py > box/logs/box2_r171_l14hg6.log 2>&1 &
for a in l1 l14; do env STEP=head HMODE=val CACHE=$C PRE=d6_ LIN=$a CD=$CD/$a EXPO=$C/expo_val_d6_.npz NT=20 OMP_NUM_THREADS=20 OUT=$W NAME=l15_$a \
  $PY -u mg_head.py > box/logs/box2_r171_l15_$a.log 2>&1 & done
wait; say "R171_L15_DONE: $(ls $W/*_va.npy | tr '\n' ' ')"
