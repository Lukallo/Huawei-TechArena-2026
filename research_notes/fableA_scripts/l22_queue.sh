#!/bin/bash
# build queue: seeds 0-4, (KS,G) in (20,20),(50,40), modes va d6 ev; 2 jobs at a time
cd /tmp/claude-0/-home-user-Huawei-TechArena-2026/9d8605b1-4a6e-58f5-a4b1-5fa67d14a9d3/scratchpad
jobs=()
for s in 0 1 2 3 4; do for m in va d6 ev; do jobs+=("$m $s 20 20 imp"); jobs+=("$m $s 50 40 imp"); done; done
i=0
for j in "${jobs[@]}"; do
  set -- $j
  if [ "$1" = "va" ] && [ "$2" = "0" ] && [ "$3" = "20" ]; then continue; fi
  OMP_NUM_THREADS=2 python3 work/l22_build.py $j > work/l22q_$1_s$2_k$3_g$4.out 2>&1 &
  i=$((i+1)); if [ $((i % 2)) -eq 0 ]; then wait; fi
done
wait; echo QUEUE DONE
