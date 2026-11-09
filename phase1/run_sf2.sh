#!/usr/bin/env bash
# run_sf.sh with KS and PIPE_SEED as parameters (PS=3 reproduces its naming). Full recipe per K_SVD: click-log item fine-tune (FT_LOGW) at every daily cutoff -> sphere refit (sphfit.py) ->
# final GBDT bag with SPHFIT=1 TARGETS=all -> 2 MNL seeds on its cache. Then VAL_DAY=4 counterparts for greedy.py.
# SPHFIT A/B (VAL_DAY=4 K14 bag): 0.81056 -> 0.81119, +0.00063 [+0.00044, +0.00085].
# Resumable: every step skips outputs that exist. One heavy job at a time (pipeline peaks ~6.6 GB).
set -e
KS="${KS:-28}"
PS="${PS:-3}"   # PIPE_SEED; families from another seed are named sf{PS}_k*, so they rank-average with sf_k* in a recipe
NM=$([ "$PS" = 3 ] && echo sf || echo sf$PS)
FT="FT_LOGW=0.3 FT_EPOCHS=16"
BASE="PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 SPH=1 BAG=1 MF=1 FT=1 EV=1 CACHE_X=1 TARGETS=all SPHFIT=1 PIPE_SEED=$PS $FT N_THREADS=12"
prep() {  # $1 = K, $2.. = days
  k=$1; shift
  for d in "$@"; do
    c=$((1737331200 + d * 86400))
    [ -f data/ft_c${c}_k${k}_r0.4_c0.35_e16_lw0.3.npz ] || env K_SVD=$k $FT N_THREADS=12 python build_ft.py $d > /dev/null 2>&1
    [ -f data/sphfit_c${c}_k${k}_lw.npy ] || env VAL_DAY=$d K_SVD=$k $FT N_THREADS=12 python sphfit.py 2>&1 | grep "best dev" | sed "s/^/  k$k day$d /"
  done
}
for k in $KS; do
  echo "=== k$k final $(date +%H:%M)"
  prep $k 1 2 3 4 5 6 7
  if [ ! -f submission_${NM}_k$k.csv ]; then
    env $BASE K_SVD=$k PRED_OUT=data/l1/${NM}_k${k}_ev.npy python pipeline.py final > logs_${NM}_k${k}_final.txt 2>&1
    cp submission.csv submission_${NM}_k$k.csv
  fi
  for s in $((2 * (PS - 3))) $((2 * (PS - 3) + 1)); do
    [ -f data/mnl${NM}_k${k}_ev_seed$s.npy ] || LOSS=mnl SEED=$s TAG=mnl${NM}_k$k N_THREADS=12 python slatenet.py final > /dev/null 2>&1
  done
  echo "  done k$k $(date +%H:%M)"
done
echo FINALS_DONE $(date +%H:%M)
for k in $KS; do
  pre=s4${NM}_k${k}_
  echo "=== k$k val $(date +%H:%M)"
  [ -f data/${pre}pva_bag.npy ] || env $BASE K_SVD=$k VAL_DAY=4 CACHE_PRE=$pre python pipeline.py val 2>&1 | grep -E "VAL (LightGBM|bag)"
  [ -f data/${pre}mnl${NM}_va_seed0.npy ] || LOSS=mnl SEED=0 TAG=mnl${NM} CACHE_PRE=$pre N_THREADS=12 python slatenet.py val 2>&1 | grep -iE "auc" | tail -n 1
  rm -f data/${pre}Xtr.npy
done
echo ALLDONE $(date +%H:%M)
