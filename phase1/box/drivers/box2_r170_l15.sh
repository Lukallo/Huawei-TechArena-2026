#!/usr/bin/env bash
# box2 R170: box2_j18g6x + box2_l15_l14hg6 rebuilt at the C3 origin, shipped recipes (box2_J18_RECIPE.md), only the cut moves (VCD=3).
# Outputs in C3-only dirs (data_c3/, box/work/l15c3/) so nothing shipped is touched. Run in job_j18 (loop-magpie@d874297 + VCD patch).
set -euo pipefail; cd "$(dirname "$0")"
B=/home/dcvetkovic/work/perftest/Huawei-TechArena-2026; C=$B/box/work/k24; PY=.venv/bin/python; W=box/work/l15c3; CD=data_c3
export POOL=$B/adx/pool_rg/pool_r6_rg.npz VCD=3; mkdir -p $W $CD/l1 $CD/l14 $CD/l1l14 box/logs
L1CFG="K=16 INIT=svd WS=0.1 LAM=3 SW=20 A=0.3 BIAS=0"
L14CFG="MG_ADAPTERS=mg_l9_adapters K=24 SPH=8 SPH_MODE=end W0=0 ANC=0.3 WSNC=0.1 INIT=svd WS=0.1 LAM=3 SW=20 A=0.3 BIAS=0 IVAR=1 SKAGG=mean"
say() { echo "$(date -u +%T) $*"; }
# 0) the K24 VAL_DAY=3 cache (built by box2 at $C, prefix c3_)
until [ -s $C/c3_Xva.npy ] && [ -s $C/c3_Rva.npy ] && ! pgrep -f "CACHE_PRE=c3_" >/dev/null && [ -z "$(for p in $(pgrep -f 'pipeline.py val'); do tr '\0' '\n' < /proc/$p/environ 2>/dev/null | grep -x CACHE_PRE=c3_; done)" ]; do sleep 30; done
sleep 60; say "c3 cache ready: Rtr $(md5sum < $C/c3_Rtr.npy | cut -c1-8) Rva $(md5sum < $C/c3_Rva.npy | cut -c1-8) (box4: c6198141 / dbf86ff5)"
# 1) exposure block at c_te = C3 (family.py's own knob) and the L1 / L14 columns for days 1..3, in parallel
[ -s $C/expo_val_c3_.npz ] || (cd $B && MODE=val DIR=$C NAME=box2_r170_expo PRE=c3_ VAL_CDAY=3 EXPO_ONLY=1 N_THREADS=32 .venv/bin/python -u box/family.py > box/logs/box2_r170_expo.log 2>&1) &
for l in l1 l14; do cf=$([ $l = l1 ] && echo "$L1CFG" || echo "$L14CFG"); for d in 1 2 3; do
  [ -f $CD/$l/mg_head_${l}_val_c$d.npz ] || env $cf STEP=cols LIN=$l HMODE=val DAY=$d CACHE=$C PRE=c3_ CD=$CD/$l OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
     MKL_NUM_THREADS=4 $PY -u mg_head.py > box/logs/box2_r170_cols_${l}_d$d.log 2>&1 &
done; done; wait
for l in l1 l14; do for d in 1 2 3; do [ -f $CD/$l/mg_head_${l}_val_c$d.npz ] || { say "COLS_FAILED $l d$d"; exit 1; }; done; done
[ -s $C/expo_val_c3_.npz ] || { say EXPO_FAILED; exit 1; }; say "cols + expo done"
# 2) L1+L14 pack, expoB (L28) at C3, then G6 extras merged (box3_g5_extra.py VAL_DAY=3 PRE=c3_)
[ -f $CD/l1l14/mg_head_l1l14_val_c3.npz ] || PACK_MODE=val PACK_SRC="l1=$CD/l1 l14=$CD/l14" PACK_OUT=$CD/l1l14 PACK_NAME=l1l14 $PY -u mg_l9_adapters.py pack > box/logs/box2_r170_pack.log 2>&1
[ -s $W/expoB_val.npz ] || MODE=val CACHE=$C PRE=c3_ EXPO=$C/expo_val_c3_.npz OUT=$W/expoB_val.npz LEAKTEST=0 OMP_NUM_THREADS=24 OPENBLAS_NUM_THREADS=24 MKL_NUM_THREADS=24 $PY -u mg_l28_expoB.py > box/logs/box2_r170_expoB.log 2>&1
[ -s $W/expoBg6_val.npz ] || G6=1 MODE=val CACHE=$C PRE=c3_ VAL_DAY=3 MERGE=$W/expoB_val.npz OUT=$W/expoBg6_val.npz DATA_DIR=data $PY -u $B/box/box3_g5_extra.py > box/logs/box2_r170_g6.log 2>&1
say "pack + expoB + G6 done"
# 3) the two heads, shipped settings, in parallel (j18g6: NSEED 4 NR 600 MNL=0; l15_l14hg6: NSEED 6 MNL_SEEDS 3, NR default 900)
env STEP=head HMODE=val CACHE=$C PRE=c3_ LIN=l1l14 CD=$CD/l1l14 XCOLS='.' EXPO=$C/expo_val_c3_.npz EXPO_EXTRA=$W/expoBg6_val.npz MNL=0 NSEED=4 NR=600 NT=44 \
  OUT=$W NAME=box2_j18g6 $PY -u mg_head.py > box/logs/box2_r170_j18g6.log 2>&1 &
env STEP=head HMODE=val CACHE=$C PRE=c3_ LIN=l14 CD=$CD/l14 EXPO=$C/expo_val_c3_.npz EXPO_EXTRA=$W/expoBg6_val.npz NSEED=6 MNL_SEEDS=3 NT=44 \
  OUT=$W NAME=l15_l14hg6 $PY -u mg_head.py > box/logs/box2_r170_l14hg6.log 2>&1 &
wait; say "R170_L15_DONE: $(ls $W/*_va.npy | tr '\n' ' ')"
