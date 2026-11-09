#!/usr/bin/env bash
# box1 J6y: ARM (D sphfit / E F3PM24) x MODE (va d6 ev) x 16 IS seeds, 24 in parallel at NT 4
cd "$(dirname "$0")/../.."; ARM=$1; VFILE=$2
jobs_list=(); for m in va d6 ev; do for s in $(seq 0 15); do jobs_list+=("$m $s"); done; done
run() { set -- $1; MODE=$1 SEED=$2 ARM=$ARM VFILE="$VFILE" BETA=12 BUA=0.45 NT=4 .venv/bin/python -u box/box1_j6y_cl.py > box/logs/j6y_${ARM}_$1_s$2.log 2>&1; }
i=0; for j in "${jobs_list[@]}"; do run "$j" & i=$((i+1)); [ $((i % 24)) -eq 0 ] && wait; done; wait; echo J6Y_${ARM}_DONE
