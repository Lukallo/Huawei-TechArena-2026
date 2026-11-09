#!/usr/bin/env bash
# Issue #23 pt2 production runs: confound check, then the WARM=1 raw submission, then level-1 families for the stack.
#   bash run_pt2.sh            (logs in logs_pt2/, eval predictions in data/l1/, validation predictions in data/)
set -u
cd "$(dirname "$0")"
PY="${PY:-$HOME/AppData/Local/Python/pythoncore-3.14-64/python.exe}"
R="$PWD"; mkdir -p logs_pt2 data/l1
PROD="PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 SPH=1 BAG=1 MF=1 FT=1 EV=1"
SINGLE="PSKIP=1 UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 K_SVD=14 SPH=1 MF=1 FT=1 EV=1"
W="WARM=1 WARM_W=0.5"
step () { echo "=== $1 $(date +%H:%M)"; }
val () {   # $1 = cache prefix, rest = env; runs in its own folder so best_iter.txt and outputs do not collide
  mkdir -p "logs_pt2/run_$1"; ( cd "logs_pt2/run_$1" && env "${@:2}" CACHE_X=1 CACHE_PRE=$1 DATA_DIR="$R/data" "$PY" "$R/pipeline.py" val ) > "logs_pt2/val_$1.log" 2>&1
  grep "best iteration" -A1 "logs_pt2/val_$1.log" | tail -1
}
final () { # $1 = tag, rest = env; writes data/l1/<tag>_ev.npy and logs_pt2/submission_<tag>.csv
  mkdir -p "logs_pt2/run_f_$1"; ( cd "logs_pt2/run_f_$1" && env "${@:2}" CACHE_X=1 PRED_OUT="$R/data/l1/$1_ev.npy" DATA_DIR="$R/data" "$PY" "$R/pipeline.py" final ) > "logs_pt2/final_$1.log" 2>&1
  cp "logs_pt2/run_f_$1/submission.csv" "logs_pt2/submission_$1.csv" && echo "wrote logs_pt2/submission_$1.csv"
}
nets () {  # $1 = tag of the final cache just written, $2 = val prefix; BCE seed 0 and MNL seeds 0,1 on both
  for m in "bce 0" "mnl 0" "mnl 1"; do set -- "$1" "$2" $m
    LOSS=$3 SEED=$4 TAG=${3}_$1 CACHE_PRE=$2 "$PY" slatenet.py val > "logs_pt2/nn_val_${3}_$1_s$4.log" 2>&1
    LOSS=$3 SEED=$4 TAG=${3}_$1 "$PY" slatenet.py final > "logs_pt2/nn_final_${3}_$1_s$4.log" 2>&1
    echo "  slatenet $3 seed $4: $(grep -iE 'val auc|AUC' logs_pt2/nn_val_${3}_$1_s$4.log | tail -1)"
  done
}

step "confound: full stack at VAL_DAY=6, base vs warm (single LightGBM)"
val pt2d6b_ $SINGLE VAL_DAY=6 WARM=0
val pt2d6w_ $SINGLE VAL_DAY=6 $W

step "raw: production bag, WARM=1, K_SVD=14 (final)"
final warm_k14 $PROD K_SVD=14 $W
step "validation bag for the same family (VAL_DAY=4)"
val pt2wb_ $PROD K_SVD=14 VAL_DAY=4 $W
step "SlateNet families on the warm_k14 caches"
nets warm_k14 pt2wb_

for k in 18 24; do
  step "family warm_k$k (validation then final)"
  val pt2wk${k}_ $PROD K_SVD=$k VAL_DAY=4 $W
  final warm_k$k $PROD K_SVD=$k $W
done
echo ALLDONE $(date +%H:%M)
