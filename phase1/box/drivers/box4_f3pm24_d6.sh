#!/bin/bash
# box4 (Marsellus 05:15): leak-safe d6 FORWARD read for F3PM24 vs its k24g control. Same fam2 BASE env, VAL_DAY=6 caches (CACHE_PRE=d6_),
# then family.py MODE=val PRE=d6_ VAL_CDAY=6 (asserts: training targets < C6, test rows == box5_d6_rows, zero event overlap).
set -e
cd /home/dcvetkovic/work/perftest/Huawei-TechArena-2026; . .venv/bin/activate
FT="FT_LOGW=0.3 FT_EPOCHS=16"
BASE="PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 SPH=1 BAG=1 MF=1 FT=1 EV=1 CACHE_X=1 TARGETS=all SPHFIT=1 PIPE_SEED=3 $FT"
D6=../box4_r98/d6/box5_d6_rows.npy
run() {   # DIR NAME EXTRA
  [ -f $1/d6_Xva.npy ] || env $BASE $3 K_SVD=24 VAL_DAY=6 CACHE_PRE=d6_ N_THREADS=8 OMP_NUM_THREADS=8 DATA_DIR=$1 python pipeline.py val > $1/d6_val.log 2>&1
  env MODE=val PRE=d6_ VAL_CDAY=6 D6ROWS=$D6 DIR=$1 NAME=$2_d6 SEEDS=1,2 N_THREADS=16 OMP_NUM_THREADS=16 python box/family.py > box/logs/box4_fam_$2_d6.log 2>&1
  echo "$2 d6 done $(date -u +%H:%M): $(grep -h 'VAL ' box/logs/box4_fam_$2_d6.log | tail -1)"
}
run box/work/f3pm24 f3pm24 "SPHFIT_TAG=_f3lw1" &
run box/work/k24 k24ctl "" &
wait; echo "F3PM24_D6_DONE"
