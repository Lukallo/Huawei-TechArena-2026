#!/usr/bin/env bash
# box1 R82: K24 production VAL cache with every training/val event's history truncated at its block cutoff (HIST_CUT=1),
# matching the official eval histories (0 history clicks after C7). Same BASE flags as fam2.sh, STEP 24 h.
cd "$(dirname "$0")/../.."; . .venv/bin/activate
W=box/work/k24hc; FT="FT_LOGW=0.3 FT_EPOCHS=16"
BASE="PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 SPH=1 BAG=1 MF=1 FT=1 EV=1 CACHE_X=1 TARGETS=all SPHFIT=1 PIPE_SEED=3 $FT"
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
env $BASE HIST_CUT=1 K_SVD=24 VAL_DAY=4 CACHE_PRE=v_ N_THREADS=32 DATA_DIR=$W python pipeline.py val > $W/val.log 2>&1
[ -f $W/v_Xva.npy ] && touch $W/VAL_CACHE_DONE
