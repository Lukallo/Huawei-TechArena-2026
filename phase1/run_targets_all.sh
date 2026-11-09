#!/usr/bin/env bash
# After run_pt2_overnight.sh: warm families trained on every labelled event (TARGETS=all), VAL_DAY=4 bag + final bag.
#   bash run_targets_all.sh
set -u
cd "$(dirname "$0")"
PY="${PY:-$HOME/AppData/Local/Python/pythoncore-3.14-64/python.exe}"
R="$PWD"
until grep -q "OVERNIGHT_DONE" logs_pt2/overnight.out 2>/dev/null; do sleep 60; done
PROD="PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 SPH=1 BAG=1 MF=1 FT=1 EV=1 WARM=1 WARM_W=0.5 TARGETS=all"
for cfg in "k14:K_SVD=14" "k18:K_SVD=18" "k24:K_SVD=24"; do
  tag=${cfg%%:*}; kv=${cfg#*:}
  echo "=== tall_$tag $(date +%H:%M)"
  mkdir -p "logs_pt2/run_v_tall_$tag" "logs_pt2/run_f_tall_$tag"
  ( cd "logs_pt2/run_v_tall_$tag" && env $PROD $kv VAL_DAY=4 CACHE_X=1 CACHE_PRE=pt2ta${tag}_ DATA_DIR="$R/data" "$PY" "$R/pipeline.py" val ) > "logs_pt2/val_tall_$tag.log" 2>&1
  rm -f "data/pt2ta${tag}_Xtr.npy"
  ( cd "logs_pt2/run_f_tall_$tag" && env $PROD $kv PRED_OUT="$R/data/l1/tall_${tag}_ev.npy" DATA_DIR="$R/data" "$PY" "$R/pipeline.py" final ) > "logs_pt2/final_tall_$tag.log" 2>&1
  echo "  done tall_$tag $(date +%H:%M)"
done
echo TALL_DONE $(date +%H:%M)
