#!/bin/bash
# box4 J6y arm (2) (jules 09:12): Lee 19 defensive-mixture IS (a 0.25, cap 4) vs the J6-n16 baseline (joint-b14 V, joint-MAP centre), 16 seeds x va/ev/d6
cd /home/dcvetkovic/work/perftest/Huawei-TechArena-2026
for a in "0 0" "0.25 4"; do for m in va ev d6; do for s in $(seq 0 15); do echo "$a $m $s"; done; done; done | \
  xargs -P 16 -L 1 bash -c 'MIXA=$0 CAP=$1 MODE=$2 SEED=$3 VSRC=b14 CENTRE=joint BETA=12 BUA=0.45 NT=4 .venv/bin/python -u box/box4_j6x.py > box/logs/j6mix_m$0_$2_s$3.log 2>&1'
echo J6MIX_BUILT $(date -u +%H:%M)
