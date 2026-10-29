#!/usr/bin/env bash
# VAL_DAY=4 counterparts of the run_lw_hi.sh families (lw K20/K24), for greedy.py: GBDT bag (data/s4lw2_<tag>_pva_bag.npy) and one MNL
# seed on the same cache (data/s4lw2_<tag>_mnllw_va_seed0.npy). Waits for the overnight chain first (one heavy job at a time).
set -e
while ps -ef | grep -qE "[r]un_after_sf.sh|[r]un_mnllw_val.sh"; do sleep 120; done
BASE="PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 SPH=1 BAG=1 MF=1 FT=1 EV=1 CACHE_X=1 TARGETS=all PIPE_SEED=2 FT_LOGW=0.3 FT_EPOCHS=16 N_THREADS=10 VAL_DAY=4"
for cfg in ${CFGS:-"k20:K_SVD=20" "k24:K_SVD=24"}; do
  tag=${cfg%%:*}; kv=${cfg#*:}; pre=s4lw2_${tag}_
  if [ ! -f data/${pre}pva_bag.npy ]; then
    echo "=== $tag val GBDT $(date +%H:%M)"
    env $BASE $kv CACHE_PRE=$pre python pipeline.py val | grep -E "VAL (LightGBM|bag)"
  fi
  if [ ! -f data/${pre}mnllw_va_seed0.npy ]; then
    echo "=== $tag val MNL $(date +%H:%M)"
    LOSS=mnl SEED=0 TAG=mnllw CACHE_PRE=$pre N_THREADS=10 python slatenet.py val | tail -n 2
  fi
  rm -f data/${pre}Xtr.npy
done
echo VALDONE
