#!/usr/bin/env bash
# 28 Oct: second bag realisation (PIPE_SEED=1) of the best tsf configs, for blend diversity. Waits for run_tsf_more.sh.
# Sphere fits and warm fine-tunes are reused; every step skips output that already exists.
set -u; cd "$(dirname "$0")"
PY="${PY:-$HOME/AppData/Local/Python/pythoncore-3.14-64/python.exe}"
R="$PWD"
until grep -q "TSF_MORE_DONE" logs_pt2/tsf_more.out 2>/dev/null; do sleep 60; done
PROD="PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 SPH=1 BAG=1 MF=1 FT=1 EV=1 WARM=1 WARM_W=0.5 TARGETS=all SPHFIT=1 PIPE_SEED=1 N_THREADS=8"
for k in 20 24; do
  echo "=== tsfs_k$k $(date +%H:%M)"
  mkdir -p "logs_pt2/run_v_tsfs_k$k" "logs_pt2/run_f_tsfs_k$k"
  if [ ! -f "data/pt2tsfs${k}_pva_bag.npy" ]; then
    ( cd "logs_pt2/run_v_tsfs_k$k" && env $PROD K_SVD=$k VAL_DAY=4 CACHE_X=1 CACHE_PRE=pt2tsfs${k}_ DATA_DIR="$R/data" "$PY" "$R/pipeline.py" val ) > "logs_pt2/val_tsfs_k$k.log" 2>&1
    rm -f "data/pt2tsfs${k}_Xtr.npy"
  fi
  [ -f "data/l1/tsfs_k${k}_ev.npy" ] || ( cd "logs_pt2/run_f_tsfs_k$k" && env $PROD K_SVD=$k PRED_OUT="$R/data/l1/tsfs_k${k}_ev.npy" DATA_DIR="$R/data" "$PY" "$R/pipeline.py" final ) > "logs_pt2/final_tsfs_k$k.log" 2>&1
  echo "  done tsfs_k$k $(date +%H:%M)"
done
"$PY" super_v2.py > logs_pt2/super_v2_seed.log 2>&1
echo "TSF_SEED_DONE $(date +%H:%M)"
