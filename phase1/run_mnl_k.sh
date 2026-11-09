#!/usr/bin/env bash
# MNL SlateNet counterparts of the v39 components: for each feature config, build the final feature cache only
# (CACHE_ONLY, no LightGBM) and train 2 MNL seeds on it. Outputs data/mnl_<tag>_ev_seed*.npy (aligned with final_Rev).
set -e
BASE="PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 SPH=1 BAG=1 MF=1 FT=1 EV=1 CACHE_X=1 CACHE_ONLY=1 N_THREADS=8"
for cfg in "k12:K_SVD=12" "k16:K_SVD=16" "k18:K_SVD=18" "k20:K_SVD=20" "k24:K_SVD=24" "svd55:K_SVD=14 SVD_ROW=0.5 SVD_COL=0.5"; do
  tag=${cfg%%:*}; kv=${cfg#*:}
  [ -f data/mnl_${tag}_ev_seed1.npy ] && { echo "=== $tag done, skipping"; continue; }
  echo "=== $tag ($kv) $(date +%H:%M)"
  env $BASE $kv python pipeline.py final
  for s in 0 1; do LOSS=mnl SEED=$s TAG=mnl_$tag N_THREADS=8 python slatenet.py final; done
done
echo ALLDONE
