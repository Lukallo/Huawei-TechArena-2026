#!/usr/bin/env bash
# Item fine-tune (build_ft.py, FT_LOGW=0.3, 16 epochs) + leak-free sphere refit (sphfit.py) for every (K, day),
# P jobs in parallel. Days 1-4 serve VAL_DAY=4 caches; days 1-7 serve finals.
#   KS="24 16" DAYS="1 2 3 4 5 6 7" P=8 DATA_DIR=data bash box/drivers/prep.sh
# Extra env (e.g. SVD_ROW=0.5 SVD_COL=0.5) passes through; the sphfit file name has no r/c, so variants with other
# SVD_ROW/SVD_COL need their own DATA_DIR (data_r05/ made with box/mkdata.sh-style links to the three .npz only).
cd "$(git rev-parse --show-toplevel)"; . .venv/bin/activate; mkdir -p box/logs
KS=${KS:-24}; DAYS=${DAYS:-"1 2 3 4 5 6 7"}; P=${P:-8}; export DATA_DIR=${DATA_DIR:-data}
one() {
  k=$1; d=$2; c=$((1737331200 + d * 86400)); L=box/logs/prep_${DATA_DIR//\//_}_k${k}_d$d.log
  [ -f "$DATA_DIR/sphfit_c${c}_k${k}_lw.npy" ] && return 0
  env K_SVD=$k FT_LOGW=0.3 FT_EPOCHS=16 N_THREADS=4 python build_ft.py $d > $L 2>&1 &&
  env VAL_DAY=$d K_SVD=$k FT_LOGW=0.3 FT_EPOCHS=16 N_THREADS=4 python sphfit.py >> $L 2>&1 &&
  echo "$(date +%T) prep k$k day$d done" || echo "$(date +%T) prep k$k day$d FAILED (see $L)"
}
export -f one
for k in $KS; do for d in $DAYS; do echo "$k $d"; done; done | xargs -P "$P" -n 2 bash -c 'one "$0" "$1"'
echo "$(date +%T) PREP finished"
