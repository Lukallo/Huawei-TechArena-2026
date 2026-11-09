#!/usr/bin/env bash
# R141 knob sweep: RecSim NG generator (box3_r141_recsim.py) over a grid, then fid.py on each; 12 in parallel.
cd /home/dcvetkovic/work/perftest/Huawei-TechArena-2026; D=box/work/r141/sw; mkdir -p $D
run() { n=$1; shift; [ -f $D/$n.npz ] || (. box/work/r141/rv/bin/activate && env "$@" OUT=$D/$n.npz OMP_NUM_THREADS=4 TF_NUM_INTRAOP_THREADS=4 python box/box3_r141_recsim.py > $D/$n.log 2>&1)
  . .venv/bin/activate && python box/work/r141/fid.py $D/$n.npz 2>/dev/null | grep "dist" > $D/$n.fid; }
jobs=0
for ncm in 0.3 0.6 1.0; do for st in 0.05 0.2; do for qs in 1 3; do for tk in 50 500; do
  n=ncm${ncm}_st${st}_qs${qs}_tk${tk}; run $n NCM=$ncm STEP=$st QSCALE=$qs TASTEK=$tk & jobs=$((jobs+1)); [ $jobs -ge 12 ] && { wait -n; jobs=$((jobs-1)); }
done; done; done; done; wait
cat $D/*.fid | sort -t' ' -k3 -n > $D/SUMMARY.txt; echo "SWEEP DONE"; head -5 $D/SUMMARY.txt
