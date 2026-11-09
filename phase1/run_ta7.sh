#!/usr/bin/env bash
# The 7 v39 GBDT configs rebuilt with TARGETS=all (train on every event in each day window, not only first events;
# VAL_DAY=4 +0.00028) and a fresh bag realization (PIPE_SEED=1), so they can be blended with the original v39 parts.
# Outputs: submission_ta_<tag>.csv and data/l1/ta_<tag>_ev.npy (aligned with data/final_Rev.npy).
set -e
BASE="PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 SPH=1 BAG=1 MF=1 FT=1 EV=1 CACHE_X=1 TARGETS=all PIPE_SEED=1"
for cfg in "k14:K_SVD=14" "k16:K_SVD=16" "k12:K_SVD=12" "k20:K_SVD=20" "k18:K_SVD=18" "k24:K_SVD=24" "svd55:K_SVD=14 SVD_ROW=0.5 SVD_COL=0.5"; do
  tag=${cfg%%:*}; kv=${cfg#*:}
  [ -f submission_ta_$tag.csv ] && { echo "=== $tag done, skipping"; continue; }
  echo "=== $tag ($kv) $(date +%H:%M)"
  env $BASE $kv PRED_OUT=data/l1/ta_${tag}_ev.npy python pipeline.py final
  cp submission.csv submission_ta_$tag.csv
done
echo ALLDONE
