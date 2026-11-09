#!/usr/bin/env bash
# box1: rgxg6 frames at score cut C6 for the R84d PLR day-6 leg (Marsellus 09:44): rgx (exposure) -> rgg6/rgxg6 -> r84_export (score_/train_ naming)
R=/home/dcvetkovic/work/nesto/Huawei-TechArena-2026; J8=/home/dcvetkovic/work/nesto/jobs/j8; PY=$R/.venv/bin/python; L=$R/box/logs; O=$R/box/work/r84/ready_d6
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 POLARS_MAX_THREADS=16 POOL=$R/adx/pool_rg/pool_r6_rg.npz
cd $J8 || exit 1
echo "$(date -u +%T) rgx d6"; $PY -u $R/box/box1_r7_expo_frames_d6.py d6 > $L/r84d6_rgx.log 2>&1 || { echo RGX_FAIL; exit 1; }
echo "$(date -u +%T) rgg6/rgxg6 d6"; $PY -u $R/box/box1_rgg6_frames_d6.py d6 > $L/r84d6_g6.log 2>&1 || { echo G6_FAIL; exit 1; }
echo "$(date -u +%T) export"; SCUT=1737849600 $PY -u $R/box/box1_r84_export_d6.py val $O rgxg6 > $L/r84d6_export.log 2>&1 || { echo EXPORT_FAIL; exit 1; }
echo "$(date -u +%T) R84D6_FRAMES_DONE"
