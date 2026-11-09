#!/bin/bash
# box4 (oldboy 11:49 / mia 11:50 / 12:00): the EXACT commands run at 11:5x to rebuild box4_k24g6 at C3 and C6 with the shipped C4 member's n*
# (NSTAR_FROM = box/work/k24/fam_box4_k24g6_nstar.json, md5 5aebc741, {0: 460, 1: 540}); everything else identical to box4_r170.sh / box4_r171.sh.
# family.py:248-249 then logs 'n* fixed from <json>' and does NOT pick n* on the scored rows' labels.
cd /home/dcvetkovic/work/perftest/Huawei-TechArena-2026
NJ=box/work/k24/fam_box4_k24g6_nstar.json
env VAL_CDAY=3 PRE=c3_ FEXTRA=box/work/box4_g6x_c3.npz NSTAR_FROM=$NJ MODE=val DIR=box/work/k24 NAME=box4_k24g6_c3n SEEDS=5,6 N_THREADS=16 OMP_NUM_THREADS=16 \
  .venv/bin/python -u box/box3_famx.py > box/logs/box4_r170_k24g6_nfix.log 2>&1 &
env VAL_CDAY=6 PRE=d6_ D6ROWS=../box4_r98/d6/box5_d6_rows.npy FEXTRA=box/work/box4_g6x_d6.npz NSTAR_FROM=$NJ MODE=val DIR=box/work/k24 NAME=box4_k24g6_d6n SEEDS=5,6 \
  N_THREADS=16 OMP_NUM_THREADS=16 .venv/bin/python -u box/box3_famx.py > box/logs/box4_r171_k24g6_nfix.log 2>&1 &
wait
# box4_r171.sh's own k24g6 line (no NSTAR_FROM) produced box4_k24g6_d6 = NOT used; the R171 k24g6 file is mapped from fam_box4_k24g6_d6n.
