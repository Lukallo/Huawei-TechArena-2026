#!/bin/bash
# box4: JOB-adarsh-r8-1 F3PM24 (posterior-mean sphere items -> production K24 family), exactly the job's recipe.
set -e
cd /home/dcvetkovic/work/perftest/Huawei-TechArena-2026
W=box/work/f3pm24; mkdir -p $W
for f in train eval meta; do [ -e $W/$f.npz ] || ln -s ../../../data/$f.npz $W/$f.npz; done
for f in box/work/k24/ft_c*_k24_*.npz box/work/k24/sphfit_c*_k24_lw.npy box/work/k24/prep_*.log; do [ -e $W/$(basename $f) ] || ln -s ../k24/$(basename $f) $W/; done
for d in 1 2 3 4 5 6 7; do OMP_NUM_THREADS=2 .venv/bin/python -u fable3_pmitems.py DAY=$d DATA=$W INIT=_k24_lw OUTTAG=_f3lw ITERS=1 > $W/f3pm_d$d.log 2>&1 & done; wait
BAD=$(grep -L PMITEMS_OK $W/f3pm_d*.log || true); [ -z "$BAD" ] || { echo "PMITEMS FAILED: $BAD"; exit 1; }
echo "PMITEMS_ALL_OK $(date -u +%H:%M)"
bash box/drivers/fam2.sh f3pm24 24 "SPHFIT_TAG=_f3lw1" > box/logs/fam_f3pm24.log 2>&1
echo "FAM2_DONE $(date -u +%H:%M)"
