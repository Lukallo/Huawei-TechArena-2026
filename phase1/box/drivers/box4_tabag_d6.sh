#!/bin/bash
# box4 R184 TA-BAG: the d6 (C6) taste-block builds, 8 partition seeds, on the K24 d6_ cache (VAL_DAY=6; test rows = box5_d6_rows).
cd /home/dcvetkovic/work/perftest/Huawei-TechArena-2026; . .venv/bin/activate
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
for s in 0 1 2 3 4 5 6 7; do
  o=box/work/tabag/ta_d6_s$s.npz
  [ -s $o ] || SEED=$s MODE=val PRE=d6_ VAL_DAY=6 CACHE=box/work/k24 OUT=$o python box/box4_tabag_build.py > box/logs/tabag_d6_s$s.log 2>&1 &
done; wait; echo TABAG_D6_DONE $(date -u +%T)
