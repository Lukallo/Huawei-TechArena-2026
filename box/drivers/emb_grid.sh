#!/usr/bin/env bash
# A1/A2/A4 decorrelation grid on top of box/drivers/emb.sh (needs its ref cache). Done marker box/work/emb/EMB_GRID_DONE
cd "$(dirname "$0")/../.."; . .venv/bin/activate; W=box/work/emb
export DATA_DIR=$W K_SVD=14 FT_LOGW=0.3 FT_EPOCHS=16 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
for v in oo pw cat; do
  for cfg in "INIT=rand EP=40 TAG=_rand40" "INIT=svd EP=48 TAG=_e48" "INIT=svdrot EP=24 TAG=_rot24" "INIT=rand EP=40 LW=0 TAG=_rand40nolog"; do
    t=$(echo $cfg | grep -o 'TAG=[^ ]*' | cut -d= -f2)
    [ -f $W/embtest_${v}${t}_k14.json ] || (env VARIANT=$v $cfg python box/embtest.py > $W/embtest_${v}${t}_k14.log 2>&1) &
  done
done
wait; grep -h EMBTEST $W/embtest_*_k14.log | grep -o "'variant'.*'pass'[^}]*"; touch $W/EMB_GRID_DONE
