#!/bin/bash
# box4 TA-BAG build (filler; no read): 8 partition seeds x {val (v_ cache, C4), final} taste-block columns on the K24 cache.
cd /home/dcvetkovic/work/perftest/Huawei-TechArena-2026; . .venv/bin/activate
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
for m in val final; do
  for s in 0 1 2 3 4 5 6 7; do
    o=box/work/tabag/ta_${m}_s$s.npz
    [ -s $o ] || SEED=$s MODE=$m CACHE=box/work/k24 OUT=$o python box/box4_tabag_build.py > box/logs/tabag_${m}_s$s.log 2>&1 &
  done; wait
done; echo TABAG_BUILD_DONE $(date -u +%T)
