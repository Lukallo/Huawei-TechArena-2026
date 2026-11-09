#!/usr/bin/env bash
# box1 R172b: leg 6 only (restarted per marla 15:53 split: box1 builds ALL twin caches)
cd /home/dcvetkovic/work/nesto/Huawei-TechArena-2026; . .venv/bin/activate; H=$(pwd)
FT="FT_LOGW=0.3 FT_EPOCHS=16"; K=24
BASE="PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 SPH=1 BAG=1 MF=1 FT=1 EV=1 CACHE_X=1 TARGETS=all SPHFIT=1 PIPE_SEED=3 $FT"
leg() { L=$1; TW=$2; W=box/work/r172b/k24_tw$L; mkdir -p $W
  ln -sfn $H/box/work/r172b/tw/$TW $W/train.npz; ln -sfn $H/data/eval.npz $W/eval.npz; ln -sfn $H/data/meta.npz $W/meta.npz
  ND=$L; pids=""
  for d in $(seq 1 $ND); do c=$((1737331200 + d * 86400))
    ( export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 DATA_DIR=$W
      ls $W/ft_c${c}_k${K}_*lw0.3.npz >/dev/null 2>&1 || env K_SVD=$K $FT N_THREADS=4 python build_ft.py $d > $W/prep_ft_d$d.log 2>&1
      [ -f $W/sphfit_c${c}_k${K}_lw.npy ] || env VAL_DAY=$d K_SVD=$K $FT N_THREADS=4 python sphfit.py > $W/prep_sph_d$d.log 2>&1 ) & pids="$pids $!"; done
  for p in $pids; do wait $p; done; echo "$(date -u +%T) leg $L prep done"
  export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 DATA_DIR=$W
  if [ $L = 7 ]; then env $BASE TRAIN_ONLY=1 K_SVD=$K N_THREADS=16 python pipeline.py final > $W/twin_cache.log 2>&1
  else env $BASE TRAIN_ONLY=1 K_SVD=$K VAL_DAY=$L CACHE_PRE=$([ $L = 4 ] && echo v_ || echo d6_) N_THREADS=16 python pipeline.py val > $W/twin_cache.log 2>&1; fi
  grep -h "TRAIN_ONLY\|Traceback\|Error" $W/twin_cache.log | head -3; echo "$(date -u +%T) leg $L cache done"; }
leg 6 r172fix_c6_s7_train.npz; echo R172B_LEG6_DONE
