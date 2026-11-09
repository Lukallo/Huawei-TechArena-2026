#!/usr/bin/env bash
# box1 R170: K24 production recipe cache at VAL_DAY=3 (frames d1, d2; targets < C3; scored rows = first events in [C3, C7), subset later)
cd /home/dcvetkovic/work/nesto/Huawei-TechArena-2026; . .venv/bin/activate
FT="FT_LOGW=0.3 FT_EPOCHS=16"
BASE="PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 SPH=1 BAG=1 MF=1 FT=1 EV=1 CACHE_X=1 TARGETS=all SPHFIT=1 PIPE_SEED=3 $FT"
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
env $BASE CACHE_ONLY=1 K_SVD=24 VAL_DAY=3 CACHE_PRE=c3_ N_THREADS=32 DATA_DIR=box/work/k24 python pipeline.py val > box/logs/r170_k24c3.log 2>&1 && echo R170_K24C3_DONE
