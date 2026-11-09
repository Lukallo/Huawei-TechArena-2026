#!/bin/bash
# box4 S1 per-click drop (pre-reg 7e2f4067; copy of box4_l1_cache.sh on box/work/s1): K24 caches on the history-cropping twins, fam2 BASE flags (box4_fam2_notime.sh) on DATA_DIR = twin:
# fam.sh prep per day (build_ft + sphfit on the twin) then pipeline FULL val (leg 4: VAL_DAY 4 v_, leg 6: VAL_DAY 6 d6_) or final (leg 7).
# Scored frames contain real events only (asserted after, box4_l1_bag.py). pipeline.py's early-stopped single LightGBM output is IGNORED.
cd /home/dcvetkovic/work/perftest/Huawei-TechArena-2026; . .venv/bin/activate
FT="FT_LOGW=0.3 FT_EPOCHS=16"; K=24
BASE="PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 SPH=1 BAG=1 MF=1 FT=1 EV=1 CACHE_X=1 TARGETS=all SPHFIT=1 PIPE_SEED=3 $FT"
leg() { L=$1; W=box/work/s1/tw$L; ND=$L; pids=""
  for d in $(seq 1 $ND); do c=$((1737331200 + d * 86400))
    ( export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 DATA_DIR=$W
      ls $W/ft_c${c}_k${K}_*lw0.3.npz >/dev/null 2>&1 || env K_SVD=$K $FT N_THREADS=3 python build_ft.py $d > $W/prep_ft_d$d.log 2>&1
      [ -f $W/sphfit_c${c}_k${K}_lw.npy ] || env VAL_DAY=$d K_SVD=$K $FT N_THREADS=3 python sphfit.py > $W/prep_sph_d$d.log 2>&1 ) & pids="$pids $!"; done
  for p in $pids; do wait $p; done; echo "$(date -u +%T) leg $L prep done"
  export OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12 MKL_NUM_THREADS=12 DATA_DIR=$W
  if [ $L = 7 ]; then env $BASE K_SVD=$K N_THREADS=12 CACHE_ONLY=1 python pipeline.py final > $W/cache.log 2>&1
  else env $BASE CACHE_ONLY=1 K_SVD=$K VAL_DAY=$L CACHE_PRE=$([ $L = 4 ] && echo v_ || echo d6_) N_THREADS=12 python pipeline.py val > $W/cache.log 2>&1; fi
  grep -h "train matrix\|Traceback\|Error" $W/cache.log | head -3; echo "$(date -u +%T) leg $L cache done"; }
leg 4 & leg 6 & leg 7 & wait; echo S1_CACHES_DONE $(date -u +%T)
