#!/usr/bin/env bash
# box1 R172b: pipeline step only (FT / sphfit cached, twin-only), DUMMY eval.npz per marla 15:52 / Marsellus 16:08 rulings
cd /home/dcvetkovic/work/nesto/Huawei-TechArena-2026; . .venv/bin/activate
FT="FT_LOGW=0.3 FT_EPOCHS=16"; K=24
BASE="PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 SPH=1 BAG=1 MF=1 FT=1 EV=1 CACHE_X=1 TARGETS=all SPHFIT=1 PIPE_SEED=3 $FT"
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
run() { L=$1; W=box/work/r172b/k24_tw$L
  python -c "import numpy as np; e=np.load('$W/eval.npz'); assert len(e['e_ts'])==1 and str(e['r_rowid'][0])=='dummy0', 'not the dummy eval'"  || exit 1
  if [ $L = 7 ]; then env $BASE TRAIN_ONLY=1 K_SVD=$K N_THREADS=16 DATA_DIR=$W python pipeline.py final > $W/twin_cache.log 2>&1
  else env $BASE TRAIN_ONLY=1 K_SVD=$K VAL_DAY=$L CACHE_PRE=$([ $L = 4 ] && echo v_ || echo d6_) N_THREADS=16 DATA_DIR=$W python pipeline.py val > $W/twin_cache.log 2>&1; fi
  grep -h "TRAIN_ONLY\|Traceback" $W/twin_cache.log | head -2; echo "$(date -u +%T) leg $L cache done"; }
run 4 & run 6 & run 7 & wait; echo R172B_PIPE_DONE
