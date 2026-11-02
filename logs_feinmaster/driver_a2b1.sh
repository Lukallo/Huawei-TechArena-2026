#!/usr/bin/env bash
# coordinator A2b stage 1: joint MAP at beta 18 and 24 (sphfit start, OUTER 2 as the A2 val fit), plus b14 rerun through this copy (reference, same TAG format).
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
. tools/loop/fm_ramgate.sh
S=docs/LOOP_feinmaster/diag/fm_a2b_joint.py
run_bg a2b_b18 docs/LOOP_feinmaster/diag/fm_a2b_b18.out 2 N_THREADS=4 python3 fm_peak.py python3 -u $S 18 2 0 0
run_bg a2b_b24 docs/LOOP_feinmaster/diag/fm_a2b_b24.out 2 N_THREADS=4 python3 fm_peak.py python3 -u $S 24 2 0 0
run_bg a2b_b14 docs/LOOP_feinmaster/diag/fm_a2b_b14.out 2 N_THREADS=4 python3 fm_peak.py python3 -u $S 14 2 0 0
wait; echo "$(date +%T) DRIVER_A2B1 finished"
