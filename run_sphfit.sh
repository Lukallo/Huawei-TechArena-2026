#!/usr/bin/env bash
# Sphere fits at every daily cutoff for the given K_SVD configs (sphere_fit.py, leave-one-event-out users, lr 0.001,
# random 15% dev, early stopping), then the VAL_DAY=4 single-LightGBM gate with SPHFIT=1 for the first config.
#   bash run_sphfit.sh 14 18 ...
set -u
cd "$(dirname "$0")"
PY="${PY:-$HOME/AppData/Local/Python/pythoncore-3.14-64/python.exe}"
R="$PWD"
for k in "$@"; do
  for d in 1 2 3 4 5 6 7; do
    c=$((1737331200 + d * 86400))
    [ -f "data/sphfit_c${c}_k${k}_prod.npy" ] && continue
    VAL_DAY=$d K_SVD=$k N_THREADS=${N_THREADS:-4} "$PY" sphere_fit.py --lr 0.001 --dev random --patience 3 --epochs 40 --tag _prod 2>&1 \
      | grep -v -i "warn\|detach\|say(f" > "logs_pt2/sphfit_prod_k${k}_d$d.log"
    echo "k$k day $d: $(grep 'best dev' logs_pt2/sphfit_prod_k${k}_d$d.log)"
  done
done
k=$1
mkdir -p "logs_pt2/run_v_sphfit_k$k"
( cd "logs_pt2/run_v_sphfit_k$k" && env PSKIP=1 UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 K_SVD=$k SPH=1 MF=1 FT=1 EV=1 \
  WARM=1 WARM_W=0.5 SPHFIT=1 VAL_DAY=4 CACHE_X=1 CACHE_PRE=pt2sf${k}_ DATA_DIR="$R/data" "$PY" "$R/pipeline.py" val ) > "logs_pt2/val_sphfit_k$k.log" 2>&1
rm -f "data/pt2sf${k}_Xtr.npy"
echo "gate k$k: $(grep 'VAL LightGBM' logs_pt2/val_sphfit_k$k.log | tail -1)  (warm baseline single LightGBM 0.81068)"
echo SPHFIT_DONE
