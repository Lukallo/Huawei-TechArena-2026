#!/usr/bin/env bash
# After the k16 family (families4.out): rebuild warm k20 (its run was stopped for RAM on 27 Oct), then the
# k20 WARM+TARGETS=all+SPHFIT family, then super_v2. One heavy pipeline at a time.
set -u; cd "$(dirname "$0")"
PY="${PY:-$HOME/AppData/Local/Python/pythoncore-3.14-64/python.exe}"
R="$PWD"; tag=k20
until grep -q "FAMILIES_DONE" logs_pt2/families4.out 2>/dev/null; do sleep 60; done
PROD="PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 SPH=1 BAG=1 MF=1 FT=1 EV=1"
echo "=== warm_$tag $(date +%H:%M)"
mkdir -p "logs_pt2/run_v_$tag" "logs_pt2/run_f_warm_$tag"
( cd "logs_pt2/run_v_$tag" && env $PROD K_SVD=20 WARM=1 WARM_W=0.5 VAL_DAY=4 CACHE_X=1 CACHE_PRE=pt2w${tag}_ DATA_DIR="$R/data" "$PY" "$R/pipeline.py" val ) > "logs_pt2/val_warm_$tag.log" 2>&1
rm -f "data/pt2w${tag}_Xtr.npy"
( cd "logs_pt2/run_f_warm_$tag" && env $PROD K_SVD=20 WARM=1 WARM_W=0.5 PRED_OUT="$R/data/l1/warm_${tag}_ev.npy" DATA_DIR="$R/data" "$PY" "$R/pipeline.py" final ) > "logs_pt2/final_warm_$tag.log" 2>&1
echo "  done warm_$tag $(date +%H:%M)"
bash run_final_families.sh 20
"$PY" super_v2.py > logs_pt2/super_v2.log 2>&1
echo "CHAIN_DONE $(date +%H:%M)"
