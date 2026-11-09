#!/usr/bin/env bash
# Gate for SLATE=1 (co-show slate features): VAL_DAY=4 bag of the K24 full recipe with vs without (s4sf_k24_: 0.81253).
BASE="PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 SPH=1 BAG=1 MF=1 FT=1 EV=1 CACHE_X=1 TARGETS=all SPHFIT=1 PIPE_SEED=3 FT_LOGW=0.3 FT_EPOCHS=16 N_THREADS=12"
echo "=== slate gate k24 $(date +%H:%M)"
env $BASE SLATE=1 K_SVD=24 VAL_DAY=4 CACHE_PRE=s4sl_k24_ python pipeline.py val 2>&1 | grep -E "VAL (LightGBM|bag)|built|Error|Traceback|pool_cos|cooc_cos"
echo SLATE_GATE_DONE $(date +%H:%M)
