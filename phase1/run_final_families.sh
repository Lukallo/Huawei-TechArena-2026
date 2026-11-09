#!/usr/bin/env bash
# Morning families (issue #23 pt2): WARM=1 + TARGETS=all + SPHFIT=1, VAL_DAY=4 bag + final bag, per K_SVD config.
# Runs alongside run_pt2_overnight.sh: no CACHE_X in final mode, so the shared final_* caches are never touched.
# Sphere fits for a config are made right before its pipeline runs (existing fits are reused).
#   bash run_final_families.sh 18 14 24
set -u
cd "$(dirname "$0")"
PY="${PY:-$HOME/AppData/Local/Python/pythoncore-3.14-64/python.exe}"
R="$PWD"; mkdir -p data/l1
PROD="PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 SPH=1 BAG=1 MF=1 FT=1 EV=1 WARM=1 WARM_W=0.5 TARGETS=all SPHFIT=1 N_THREADS=8"
for k in "$@"; do
  for d in 1 2 3 4 5 6 7; do
    c=$((1737331200 + d * 86400))
    [ -f "data/sphfit_c${c}_k${k}_prod.npy" ] && continue
    [ -f "data/ft_c${c}_k${k}_r0.4_c0.35_e8_w0.5s1t0.npz" ] || { echo "missing warm fine-tune k$k day $d"; continue 2; }
    VAL_DAY=$d K_SVD=$k N_THREADS=4 "$PY" sphere_fit.py --lr 0.001 --dev random --patience 3 --epochs 40 --tag _prod 2>&1 \
      | grep -v -i "warn\|detach\|say(f" > "logs_pt2/sphfit_prod_k${k}_d$d.log"
    echo "sphfit k$k day $d: $(grep 'best dev' logs_pt2/sphfit_prod_k${k}_d$d.log | sed -E 's/.*val within ([0-9.n]+) .*vs start ([0-9.n]+).*/val \1 start \2/')"
  done
  echo "=== tsf_k$k $(date +%H:%M)"
  mkdir -p "logs_pt2/run_v_tsf_k$k" "logs_pt2/run_f_tsf_k$k"
  if [ ! -f "data/pt2tsf${k}_pva_bag.npy" ]; then
    ( cd "logs_pt2/run_v_tsf_k$k" && env $PROD K_SVD=$k VAL_DAY=4 CACHE_X=1 CACHE_PRE=pt2tsf${k}_ DATA_DIR="$R/data" "$PY" "$R/pipeline.py" val ) > "logs_pt2/val_tsf_k$k.log" 2>&1
    rm -f "data/pt2tsf${k}_Xtr.npy"
  fi
  echo "  val: $(grep 'VAL LightGBM\|best iteration' -A1 logs_pt2/val_tsf_k$k.log | tail -1)"
  [ -f "data/l1/tsf_k${k}_ev.npy" ] || ( cd "logs_pt2/run_f_tsf_k$k" && env $PROD K_SVD=$k PRED_OUT="$R/data/l1/tsf_k${k}_ev.npy" DATA_DIR="$R/data" "$PY" "$R/pipeline.py" final ) > "logs_pt2/final_tsf_k$k.log" 2>&1
  echo "  done tsf_k$k $(date +%H:%M)"
done
echo FAMILIES_DONE $(date +%H:%M)
