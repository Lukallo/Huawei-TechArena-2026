#!/usr/bin/env bash
# coordinator A2b stage 2: random restarts of the joint MAP at the best beta (14; b18 +0.000278, b24 +0.000259 < b14 +0.000289), start V = sphfit + 0.3 N(0,1), renormalised; seeds 1-4
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
. tools/loop/fm_ramgate.sh
S=docs/LOOP_feinmaster/diag/fm_a2b_joint.py
for s in 1 2 3 4; do run_bg a2b_b14_s$s docs/LOOP_feinmaster/diag/fm_a2b_b14_s$s.out 2 N_THREADS=3 python3 fm_peak.py python3 -u $S 14 2 $s 0.3; done
wait; echo "$(date +%T) DRIVER_A2B2 finished"
