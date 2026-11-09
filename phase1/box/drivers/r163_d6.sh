#!/usr/bin/env bash
# box1 R163 day-6 forward caches: K24 production recipe at VAL_DAY=6 (frames < C6, scored rows = first events in [C6, C7) = box5_d6_rows),
# 24-h steps (DATA_DIR k24, prefix d6_) and 12-h steps (k24s12, FLOOR_VEC=1, prefix d6_). CACHE_ONLY: no LightGBM here.
cd "$(dirname "$0")/../.."; . .venv/bin/activate
FT="FT_LOGW=0.3 FT_EPOCHS=16"
BASE="PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 SPH=1 BAG=1 MF=1 FT=1 EV=1 CACHE_X=1 TARGETS=all SPHFIT=1 PIPE_SEED=3 $FT"
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
env $BASE CACHE_ONLY=1 K_SVD=24 VAL_DAY=6 CACHE_PRE=d6_ N_THREADS=24 DATA_DIR=box/work/k24 python pipeline.py val > box/logs/r163_d6_s24.log 2>&1 &
env $BASE CACHE_ONLY=1 STEP_H=12 FLOOR_VEC=1 K_SVD=24 VAL_DAY=6 CACHE_PRE=d6_ N_THREADS=24 DATA_DIR=box/work/k24s12 python pipeline.py val > box/logs/r163_d6_s12.log 2>&1 &
wait; echo R163_D6_CACHES_DONE
