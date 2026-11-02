#!/usr/bin/env bash
# fm-executor F6 (replaces driver_f6c/f6d, stopped by me): C4 scores (pool rows), C1 scores, then the gate
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
. tools/loop/fm_ramgate.sh
run f6_scores_c4e logs_feinmaster/fm_f6_scores_c4.log 4 N_THREADS=6 "$PY" fm_peak.py "$PY" -u fm_f6_scores.py 4 || exit 1
run f6_scores_c1 logs_feinmaster/fm_f6_scores_c1.log 4 N_THREADS=8 "$PY" fm_peak.py "$PY" -u fm_f6_scores.py 1 || exit 1
run f6_gate logs_feinmaster/fm_f6_gate.log 3 "$PY" fm_peak.py "$PY" -u fm_f6_gate.py || exit 1
echo "$(date +%T) DRIVER f6e finished"
