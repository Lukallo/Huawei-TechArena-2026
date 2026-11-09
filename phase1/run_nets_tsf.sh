#!/usr/bin/env bash
# SlateNets on WARM+TARGETS=all+SPHFIT K18 features (issue #23 pt2). Needs the shared final_* caches, so it waits for
# run_pt2_overnight.sh and the first family wave. Validation cache kept (pt2n18_) for the nets' validation runs.
set -u; cd "$(dirname "$0")"
PY="${PY:-$HOME/AppData/Local/Python/pythoncore-3.14-64/python.exe}"; R="$PWD"
until grep -q "OVERNIGHT_DONE" logs_pt2/overnight.out 2>/dev/null && grep -q "FAMILIES_DONE" logs_pt2/families.out 2>/dev/null; do sleep 60; done
F="PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 SPH=1 MF=1 FT=1 EV=1 WARM=1 WARM_W=0.5 TARGETS=all SPHFIT=1 K_SVD=18"
mkdir -p logs_pt2/run_nets_v logs_pt2/run_nets_f
echo "=== caches $(date +%H:%M)"
( cd logs_pt2/run_nets_v && env $F VAL_DAY=4 CACHE_X=1 CACHE_PRE=pt2n18_ DATA_DIR="$R/data" "$PY" "$R/pipeline.py" val ) > logs_pt2/val_nets18.log 2>&1
( cd logs_pt2/run_nets_f && env $F CACHE_X=1 CACHE_ONLY=1 DATA_DIR="$R/data" "$PY" "$R/pipeline.py" final ) > logs_pt2/cache_nets18.log 2>&1
for m in "bce 0" "bce 1" "bce 2" "mnl 0" "mnl 1"; do set -- $m
  LOSS=$1 SEED=$2 TAG=${1}_tsf18 CACHE_PRE=pt2n18_ "$PY" slatenet.py val > logs_pt2/nn_val_${1}_tsf18_s$2.log 2>&1
  LOSS=$1 SEED=$2 TAG=${1}_tsf18 "$PY" slatenet.py final > logs_pt2/nn_final_${1}_tsf18_s$2.log 2>&1
  echo "  $1 seed $2: $(grep -iE 'val AUC' logs_pt2/nn_val_${1}_tsf18_s$2.log | tail -1)"
done
rm -f data/pt2n18_Xtr.npy
echo NETS_DONE $(date +%H:%M)
