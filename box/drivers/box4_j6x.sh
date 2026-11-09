#!/bin/bash
# box4 J6x: 3 arms (b14 / r25 / avg, Rocchio centre) x va / ev / d6 x 16 IS seeds, 20 parallel x 4 threads.
cd /home/dcvetkovic/work/perftest/Huawei-TechArena-2026
for v in b14 r25 avg; do for m in va ev d6; do for s in $(seq 0 15); do echo "$v $m $s"; done; done; done | \
  xargs -P 20 -L 1 bash -c 'f=box/work/j6x/jclraw_${0}_rocchio_b12_bua0.45$([ $2 -gt 0 ] && echo _s$2)_$1.npy; [ -s $f ] || VSRC=$0 MODE=$1 SEED=$2 BETA=12 BUA=0.45 NT=4 .venv/bin/python -u box/box4_j6x.py > box/logs/j6x_${0}_$1_s$2.log 2>&1'
echo J6X_BUILT $(date -u +%H:%M)
