#!/usr/bin/env bash
# coordinator 2 Nov (Nihal C): A2 seed stability: joint MAP b14 OUTER 2, start V = sphfit + 0.1 N(0,1) renormalised, seeds 1-4
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
. tools/loop/fm_ramgate.sh
S=docs/LOOP_feinmaster/diag/fm_a2b_joint.py
for s in 1 2 3 4; do run_bg a2s_b14_s$s docs/LOOP_feinmaster/diag/fm_a2s_b14_s$s.out 2 N_THREADS=3 python3 fm_peak.py python3 -u $S 14 2 $s 0.1; done
wait; echo "$(date +%T) DRIVER_A2S finished"
