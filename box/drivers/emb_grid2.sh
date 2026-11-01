#!/usr/bin/env bash
# A1 follow-up: outside option + r0.5c0.5 init and/or more epochs. Done marker box/work/emb/EMB_GRID2_DONE
cd "$(dirname "$0")/../.."; . .venv/bin/activate; W=box/work/emb
export DATA_DIR=$W K_SVD=14 FT_LOGW=0.3 FT_EPOCHS=16 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
for cfg in "INIT=svdrot EP=32 TAG=_rot32" "INIT=svdrot EP=48 TAG=_rot48" "INIT=svd EP=32 TAG=_e32" "INIT=svdrot EP=40 LW=0.6 TAG=_rot40lw6"; do
  t=$(echo $cfg | grep -o 'TAG=[^ ]*' | cut -d= -f2)
  [ -f $W/embtest_oo${t}_k14.json ] || (env VARIANT=oo $cfg python box/embtest.py > $W/embtest_oo${t}_k14.log 2>&1) &
done
wait; grep -h EMBTEST $W/embtest_oo_{rot32,rot48,e32,rot40lw6}_k14.log | grep -o "'variant'.*"; touch $W/EMB_GRID2_DONE
