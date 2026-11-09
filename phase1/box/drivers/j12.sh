#!/bin/bash
# QUEUE J12 (box1): rgl1 / rgxl1 columns per rg4 frame -> r7_rg_lgbx val (seeds 0,1,2) -> map. Markers in ../jobs/j8/J12_*.
R=/home/dcvetkovic/work/nesto/Huawei-TechArena-2026; W=/home/dcvetkovic/work/nesto/jobs/j8; L=$R/box/logs; F=data/rg/repo/data/feat
export POOL=$R/adx/pool_rg/pool_r6_rg.npz OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 POLARS_MAX_THREADS=4
cd $R
MODES=${MODES:-val}
for m in $MODES; do
  if [ $m = val ]; then cuts="1737417600 1737504000 1737590400 1737676800"; else cuts="1737676800 1737763200 1737849600 1737936000"; fi
  for c in $cuts; do /usr/bin/time -v .venv/bin/python -u box/rgl1_frames.py $m $c > $L/j12_rgl1_${m}_$c.log 2>&1 & done; wait
  .venv/bin/python -u box/rgl1_frames.py merge $m > $L/j12_merge_$m.log 2>&1 || { echo "merge $m failed"; exit 1; }
done
touch $W/J12_FRAMES_${MODES// /_}_DONE
