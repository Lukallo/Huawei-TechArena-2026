#!/usr/bin/env bash
# Overnight (issue #23 pt2): warm-up (WARM=1) versions of the remaining v39 configs, each with a VAL_DAY=4 bag,
# a final bag and 2 MNL SlateNet seeds on its own final cache. With run_pt2.sh (K14/K18/K24) this completes a
# warm v39. Waits for run_pt2.sh to finish first.
#   bash run_pt2_overnight.sh
set -u
cd "$(dirname "$0")"
PY="${PY:-$HOME/AppData/Local/Python/pythoncore-3.14-64/python.exe}"
R="$PWD"; mkdir -p logs_pt2 data/l1
until grep -q "ALLDONE" logs_pt2/run_pt2.out 2>/dev/null; do sleep 60; done
PROD="PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 SPH=1 BAG=1 MF=1 FT=1 EV=1"
W="WARM=1 WARM_W=0.5"
for cfg in "k12:K_SVD=12" "k16:K_SVD=16" "k20:K_SVD=20" "svd55:K_SVD=14 SVD_ROW=0.5 SVD_COL=0.5" "k18:K_SVD=18" "k24:K_SVD=24"; do
  tag=${cfg%%:*}; kv=${cfg#*:}
  echo "=== warm_$tag ($kv) $(date +%H:%M)"
  if [ ! -f "data/l1/warm_${tag}_ev.npy" ]; then
    mkdir -p "logs_pt2/run_v_$tag" "logs_pt2/run_f_warm_$tag"
    ( cd "logs_pt2/run_v_$tag" && env $PROD $kv $W VAL_DAY=4 CACHE_X=1 CACHE_PRE=pt2w${tag}_ DATA_DIR="$R/data" "$PY" "$R/pipeline.py" val ) > "logs_pt2/val_warm_$tag.log" 2>&1
    ( cd "logs_pt2/run_f_warm_$tag" && env $PROD $kv $W CACHE_X=1 PRED_OUT="$R/data/l1/warm_${tag}_ev.npy" DATA_DIR="$R/data" "$PY" "$R/pipeline.py" final ) > "logs_pt2/final_warm_$tag.log" 2>&1
  else
    # family already built by run_pt2.sh: rebuild only its final cache for the nets
    ( cd "logs_pt2/run_f_warm_$tag" && env $PROD $kv $W CACHE_X=1 CACHE_ONLY=1 DATA_DIR="$R/data" "$PY" "$R/pipeline.py" final ) > "logs_pt2/cache_warm_$tag.log" 2>&1
  fi
  for s in 0 1; do
    LOSS=mnl SEED=$s TAG=mnl_warm_$tag CACHE_PRE=pt2w${tag}_ "$PY" slatenet.py val > "logs_pt2/nn_val_mnl_warm_${tag}_s$s.log" 2>&1
    LOSS=mnl SEED=$s TAG=mnl_warm_$tag "$PY" slatenet.py final > "logs_pt2/nn_final_mnl_warm_${tag}_s$s.log" 2>&1
  done
  rm -f "data/pt2w${tag}_Xtr.npy"   # 0.7 GB; only the validation predictions are used afterwards
  echo "  done warm_$tag $(date +%H:%M)"
done
echo OVERNIGHT_DONE $(date +%H:%M)
