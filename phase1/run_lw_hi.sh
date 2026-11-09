#!/usr/bin/env bash
# run_lw7.sh for the higher-K configs only (board: the lw K14 family adds diversity to the SPHFIT families; lower K dilutes). The 7 v39 configs with the click-log item fine-tune (FT_LOGW=0.3, 16 epochs; VAL_DAY=4 bag +0.00071 [+0.00039, +0.00106])
# and TARGETS=all, fresh bag seed (PIPE_SEED=2). Each GBDT final is followed by 2 MNL SlateNet seeds on the same cache.
# Outputs: data/l1/lw_<tag>_ev.npy, submission_lw_<tag>.csv, data/mnllw_<tag>_ev_seed*.npy (all aligned with final_Rev).
set -e
BASE="PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 SPH=1 BAG=1 MF=1 FT=1 EV=1 CACHE_X=1 TARGETS=all PIPE_SEED=2 FT_LOGW=0.3 FT_EPOCHS=16 N_THREADS=10"
for cfg in ${CFGS:-"k20:K_SVD=20" "k24:K_SVD=24"}; do
  tag=${cfg%%:*}; kv=${cfg#*:}
  if [ ! -f submission_lw_$tag.csv ]; then
    echo "=== $tag GBDT ($kv) $(date +%H:%M)"
    env $BASE $kv PRED_OUT=data/l1/lw_${tag}_ev.npy python pipeline.py final
    cp submission.csv submission_lw_$tag.csv
  fi
  for s in 0 1; do
    [ -f data/mnllw_${tag}_ev_seed$s.npy ] && continue
    echo "=== $tag MNL seed $s $(date +%H:%M)"
    LOSS=mnl SEED=$s TAG=mnllw_$tag N_THREADS=10 python slatenet.py final
  done
done
echo ALLDONE
