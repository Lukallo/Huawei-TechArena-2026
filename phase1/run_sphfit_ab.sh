#!/usr/bin/env bash
# A/B for SPHFIT on the VAL_DAY=4 split, same flags as s4lw (FT_LOGW=0.3, first-event targets): compare with s4lw bag 0.81056.
set -e
for d in 1 2 3; do
  c=$((1737331200 + d * 86400))
  [ -f data/sphfit_c${c}_k14_lw.npy ] || VAL_DAY=$d K_SVD=14 FT_LOGW=0.3 FT_EPOCHS=16 N_THREADS=4 python sphfit.py 2>&1 | grep -E "best|saved"
done
env PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 K_SVD=14 SPH=1 BAG=1 MF=1 FT=1 EV=1 CACHE_X=1 FT_LOGW=0.3 FT_EPOCHS=16 SPHFIT=1 VAL_DAY=4 CACHE_PRE=s4lwsf_ N_THREADS=6 python pipeline.py val 2>&1 | grep -E "VAL (LightGBM|bag)"
rm -f data/s4lwsf_Xtr.npy
echo ABDONE
