#!/usr/bin/env bash
# 28 Oct: extend the tsf trend (k14 0.8119 -> k20 0.8130) to K_SVD 24 and 28, then super_v2. One heavy pipeline at a time.
# Every step skips work whose output already exists, so a rerun after a reap resumes.
set -u; cd "$(dirname "$0")"
PY="${PY:-$HOME/AppData/Local/Python/pythoncore-3.14-64/python.exe}"
R="$PWD"
PROD="PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 SPH=1 BAG=1 MF=1 FT=1 EV=1"
bash run_final_families.sh 24
tag=k28
echo "=== warm_$tag $(date +%H:%M)"
mkdir -p "logs_pt2/run_v_$tag" "logs_pt2/run_f_warm_$tag"
[ -f "data/pt2w${tag}_pva_bag.npy" ] || ( cd "logs_pt2/run_v_$tag" && env $PROD K_SVD=28 WARM=1 WARM_W=0.5 VAL_DAY=4 CACHE_X=1 CACHE_PRE=pt2w${tag}_ DATA_DIR="$R/data" "$PY" "$R/pipeline.py" val ) > "logs_pt2/val_warm_$tag.log" 2>&1
rm -f "data/pt2w${tag}_Xtr.npy"
[ -f "data/l1/warm_${tag}_ev.npy" ] || ( cd "logs_pt2/run_f_warm_$tag" && env $PROD K_SVD=28 WARM=1 WARM_W=0.5 PRED_OUT="$R/data/l1/warm_${tag}_ev.npy" DATA_DIR="$R/data" "$PY" "$R/pipeline.py" final ) > "logs_pt2/final_warm_$tag.log" 2>&1
echo "  done warm_$tag $(date +%H:%M)"
bash run_final_families.sh 28
"$PY" super_v2.py > logs_pt2/super_v2_k28.log 2>&1
echo "TSF_MORE_DONE $(date +%H:%M)"
