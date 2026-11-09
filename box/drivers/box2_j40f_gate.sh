#!/usr/bin/env bash
# box2 J40f stage gate: sphfit at the VAL cutoff (day 4, K24, production FT env) for control / SF_ISCALE=30 / SF_BU=0.3
cd "$(git rev-parse --show-toplevel)"; . .venv/bin/activate
FT="FT_LOGW=0.3 FT_EPOCHS=16"
run() { a=$1; shift; D=box/work/k24sf_$a
  /usr/bin/time -v env DATA_DIR=$D VAL_DAY=4 K_SVD=24 $FT N_THREADS=8 OMP_NUM_THREADS=8 "$@" python -u sphfit.py > box/logs/box2_j40f_$a.log 2>&1
  echo "EXIT $?" > box/logs/box2_j40f_$a.done; }
run ctl & run is30 SF_ISCALE=30 & run bu03 SF_BU=0.3 & wait
