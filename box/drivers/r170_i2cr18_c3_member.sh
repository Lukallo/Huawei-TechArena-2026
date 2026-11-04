#!/usr/bin/env bash
# box1 R170 for box3: box3_i2c_r18gb1_g6s4 at C3 = item2cols step 3 (box3_famx.py + G6 FEXTRA), SEEDS 1-4, PRE=c3_, VAL_CDAY=3,
# n* FIXED from the C4 member (box3 03 Nov 11:09: finals 682 / 824 rounds = n* 480 / 580 x 1.42) via NSTAR_FROM (no C3-label selection)
cd /home/dcvetkovic/work/nesto/Huawei-TechArena-2026; . .venv/bin/activate; W=box/work/i2c_r18gb1
until grep -q R170_I2CR18_C3_CACHE_DONE box/logs/r170_i2cr18_c3_driver.log || grep -q FAIL box/logs/r170_i2cr18_c3_driver.log; do sleep 20; done
grep -q FAIL box/logs/r170_i2cr18_c3_driver.log && exit 1
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
MODE=val CACHE=$W PRE=c3_ VAL_DAY=3 G6=1 OUT=$W/g6x_c3.npz python -u box/box3_g5_extra.py > box/logs/r170_i2cr18_g6x.log 2>&1 || { echo G6X_FAIL; exit 1; }
echo "$(date -u +%T) g6x done"
FEXTRA=$W/g6x_c3.npz MODE=val DIR=$W NAME=box3_i2c_r18gb1_g6s4_c3 PRE=c3_ VAL_CDAY=3 SEEDS=1,2,3,4 NSTAR_FROM=$W/c4_nstar_from_box3.json N_THREADS=48 \
  python -u box/box3_famx.py > box/logs/r170_i2cr18_fam.log 2>&1 || { echo FAM_FAIL; exit 1; }
echo "$(date -u +%T) R170_I2CR18_MEMBER_DONE"
